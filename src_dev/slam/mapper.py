# slam/mapper.py
# Version 1.1 (02.01.2027) – Karte und Blackboard aus Pose + Perzeption.  # PORTABLE
# V1.2: update(integrate=False) – Pose setzen, aber Karte und Tracks nicht anfassen (VO verloren).
# V1.1: Disparität vor dem Punktraster mit Median 5×5 glätten (smooth_px); ohne das wurde Rauschen
#       auf dem Boden bei SLARC-Basis zu Phantomhindernissen (synthetisch, siehe README).
#
# Eingang je Bild: Pose T_c0_c (Stereo-VO), Disparität (480 × 640, Vollbild-px), Segmentierung
# (120 × 160, Klassen wie SEG_CLASS_NAMES, 255 = keine), Detektionen (N × 6: x1 y1 x2 y2 score klasse).
# Ausgang: Blackboard BB 0.2 (brain/blackboard.py) – Pose, Belegungskarte 10 cm, Detektionen in
# Weltkoordinaten, Objekt-Tracks (brain/nav/tracker.py), Grenzen (brain/nav/layers.py).
#
# Welt-Frame (REP-103): X vorn beim Start, Y links, Z oben, Ursprung auf dem Boden unter der Kamera.
# Die Lage der Kamera zum Boden (Höhe, Neigung) schätzt init_ground() aus dem ersten Bild (RANSAC-Ebene
# auf dem unteren Bildteil). Später ersetzt die IMU (ICM20948) die Neigung; die Höhe bleibt aus dem Bild.
#
# 2D-Karte: Aus den Punkten ein Fächer wie ein Laserscan (1°-Sektoren): je Sektor das nächste Hindernis
# (Höhe im Band obst_band über dem Boden) als Treffer, sonst der fernste Bodenpunkt als freie Strecke.
# Eintrag über GridMap.integrate_scan (Log-Odds). Reichweite begrenzt, wo die Tiefe zu ungenau wird:
# σz = Z² · σd / fB, Grenze σz ≤ max_sigma_m.

from __future__ import annotations

import math
import os
import sys
from dataclasses import dataclass
from typing import Optional

import numpy as np

from .geometry import inv_T, make_T

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "ai"))
from brain.blackboard import Blackboard, Detection, Pose  # noqa: E402
from brain.nav.gridmap import GridMap  # noqa: E402
from brain.nav.tracker import ObjectTracker  # noqa: E402

SEG_NAMES = ["WALKABLE", "STEP", "WALL", "OBSTACLE", "VOID", "TERRAIN"]    # deploy_v5/fused_hexapod_v5.py
SEG_FLOOR = (0, 5)             # WALKABLE, TERRAIN
SEG_BLOCK = (2, 3)             # WALL, OBSTACLE
SEG_NONE = 255


@dataclass
class MapConfig:
    size_m: float = 40.0           # Karte size × size, Start in der Mitte
    res: float = 0.1
    step_px: int = 4               # Punktraster (4 → 160 × 120, passt zur Seg auf s4)
    sigma_d_px: float = 0.43       # Rauigkeit der Disparität auf Ebenen (V5.4A quantisiert, Stand-Doku)
    max_sigma_m: float = 0.15
    max_range_m: float = 6.0
    obst_band: tuple = (0.10, 0.60)   # Höhe über Boden, die als Hindernis zählt (SLARC ≈ 0,3 m hoch; TG-Kamera höher)
    floor_tol_m: float = 0.05
    sector_deg: float = 1.0
    det_conf: float = 0.40
    det_max_m: float = 5.0
    default_height_m: float = 0.6  # falls die Bodenebene im ersten Bild nicht gefunden wird
    use_seg: bool = True
    smooth_px: int = 5             # Median über smooth × smooth px vor dem Raster (0 = aus; cv2 float32: 3 oder 5)


def class_names() -> list:
    """Ausgabe-Index der Detektion → Name im Brain (perception_classes, deutsch)."""
    from brain.perception_classes import DET_CLASSES
    return [c.de for c in sorted(DET_CLASSES, key=lambda c: c.idx)]


class Mapper:
    def __init__(self, fx: float, fy: float, cx: float, cy: float, fB: float, cfg: MapConfig | None = None,
                 bb: Blackboard | None = None):
        self.fx, self.fy, self.cx, self.cy, self.fB = fx, fy, cx, cy, fB
        self.cfg = c = cfg or MapConfig()
        half = c.size_m / 2
        self.bb = bb or Blackboard(GridMap(c.size_m, c.size_m, c.res, (-half, -half)), Pose(0.0, 0.0, 0.0, 0.0))
        self.tracker = ObjectTracker()
        self.names = class_names()
        self.T_w_c0: Optional[np.ndarray] = None
        self.cam_height = None
        self.ground_info: dict = {}
        self.layers = None
        # Reichweite aus der Tiefengenauigkeit
        self.range_m = min(c.max_range_m, math.sqrt(c.max_sigma_m * fB / c.sigma_d_px))
        h, w = 480, 640
        s = c.step_px
        self.vv, self.uu = np.mgrid[s // 2:h:s, s // 2:w:s]
        self.hfov = 2 * math.atan(w / 2 / fx)

    # ---------------------------------------------------------------- Punkte
    def points_cam(self, disp: np.ndarray):
        """3D-Punkte (optisch) auf dem Raster; Maske gültig; Zeilen/Spalten im Seg-Raster."""
        if self.cfg.smooth_px in (3, 5):
            import cv2
            disp = cv2.medianBlur(np.ascontiguousarray(disp, np.float32), self.cfg.smooth_px)
        d = disp[self.vv, self.uu].astype(np.float32)
        ok = np.isfinite(d) & (d > 0.5)
        z = self.fB / np.maximum(d, 1e-3)
        ok &= z < self.range_m / 0.8
        x = (self.uu - self.cx) * z / self.fx
        y = (self.vv - self.cy) * z / self.fy
        return np.stack([x, y, z], -1), ok

    # ---------------------------------------------------------------- Boden
    def init_ground(self, disp: np.ndarray, seg: Optional[np.ndarray] = None, rng_seed: int = 0) -> dict:
        """Bodenebene im ersten Bild: RANSAC auf Punkten der unteren Bildhälfte (bei Seg: nur Boden).
        Legt den Welt-Frame fest: Z = Ebenennormale nach oben, X = Blickrichtung projiziert."""
        P, ok = self.points_cam(disp)
        sel = ok & (self.vv > 480 * 0.55)
        if self.cfg.use_seg and seg is not None and seg.shape == self.vv.shape:
            fl = np.isin(seg, SEG_FLOOR)
            if (sel & fl).sum() > 200:
                sel &= fl
        pts = P[sel]
        pts = pts[pts[:, 2] < 4.0]
        best = None
        if len(pts) >= 50:
            rng = np.random.default_rng(rng_seed)
            for _ in range(200):
                a, b, c = pts[rng.choice(len(pts), 3, replace=False)]
                n = np.cross(b - a, c - a)
                nn = np.linalg.norm(n)
                if nn < 1e-6:
                    continue
                n /= nn
                if n[1] > 0:                       # Normale nach oben = optisch −y
                    n = -n
                if n[1] > -0.7:                    # Boden: höchstens ~45° geneigt
                    continue
                dist = np.abs((pts - a) @ n)
                inl = dist < 0.03
                if best is None or inl.sum() > best[1].sum():
                    best = (n, inl)
        if best is not None and best[1].sum() >= 0.3 * len(pts):
            q = pts[best[1]]
            ctr = q.mean(0)                       # Ebene mit SVD auf den Inliern verfeinern
            _, _, vt = np.linalg.svd(q - ctr)
            n = vt[2] if vt[2][1] < 0 else -vt[2]
            h = float(-(ctr @ n))                 # Abstand Kamera–Ebene (Kamera über dem Boden: n·ctr < 0)
            info = {"ok": True, "height_m": round(h, 3), "inliers": int(best[1].sum()),
                    "pitch_deg": round(-math.degrees(math.asin(max(-1, min(1, n[2])))), 2),   # + = nach unten
                    "roll_deg": round(math.degrees(math.atan2(n[0], -n[1])), 2)}
        else:
            n = np.array([0.0, -1.0, 0.0])
            h = self.cfg.default_height_m
            info = {"ok": False, "height_m": h, "inliers": 0 if best is None else int(best[1].sum())}
        up = n                                    # in optischen Koordinaten
        fwd = np.array([0.0, 0.0, 1.0]) - up * up[2]
        fwd /= np.linalg.norm(fwd)
        left = np.cross(up, fwd)
        R_c_w = np.stack([fwd, left, up], 1)      # Spalten: Weltachsen in Kamerakoordinaten
        self.T_w_c0 = make_T(R_c_w.T, (0.0, 0.0, h))
        self.cam_height = h
        self.ground_info = info
        return info

    # ---------------------------------------------------------------- ein Bild
    def world_T(self, T_c0_c: np.ndarray) -> np.ndarray:
        return self.T_w_c0 @ T_c0_c

    def update(self, T_c0_c: np.ndarray, disp: np.ndarray, seg: Optional[np.ndarray], dets: Optional[np.ndarray],
               t: float, integrate: bool = True) -> dict:
        if self.T_w_c0 is None:
            self.init_ground(disp, seg)
        c = self.cfg
        bb = self.bb
        T = self.world_T(T_c0_c)
        cam = T[:3, 3]
        fwd = T[:3, 2]
        yaw = math.atan2(fwd[1], fwd[0])
        bb.t = t
        bb.pose = Pose(float(cam[0]), float(cam[1]), yaw, t)
        if not integrate:                          # [V1.2] Pose unsicher: nichts in Karte und Tracks schreiben
            bb.detections = []
            return {"floor": 0, "obst": 0, "hits": 0, "events": [], "yaw": yaw, "skipped": True}

        P, ok = self.points_cam(disp)
        Pw = P @ T[:3, :3].T + cam
        z = Pw[..., 2]
        dx, dy = Pw[..., 0] - cam[0], Pw[..., 1] - cam[1]
        rg = np.hypot(dx, dy)
        sig = (P[..., 2] ** 2) * c.sigma_d_px / self.fB
        tol = np.maximum(c.floor_tol_m, 2 * sig)
        ok &= rg < self.range_m
        floor = ok & (np.abs(z) < tol)
        obst = ok & (z > c.obst_band[0] + tol * 0.5) & (z < c.obst_band[1])
        if c.use_seg and seg is not None and seg.shape == self.vv.shape:
            s_floor = np.isin(seg, SEG_FLOOR)
            s_block = np.isin(seg, SEG_BLOCK)
            floor |= ok & s_floor & (np.abs(z) < 2 * tol)          # Seg Boden: etwas großzügiger
            floor &= ~(s_block & (z > c.obst_band[0]))
            obst &= ~(s_floor & (z < c.obst_band[0] + 2 * tol))     # Seg Boden: Rauschen nicht als Hindernis
            obst |= ok & s_block & (z > c.obst_band[0]) & (z < c.obst_band[1])
        # Fächer
        ang = np.arctan2(dy, dx) - yaw
        ang = (ang + math.pi) % (2 * math.pi) - math.pi
        nb = int(math.ceil(math.degrees(self.hfov) / c.sector_deg)) + 2
        half = nb * c.sector_deg / 2
        b = ((np.degrees(ang) + half) / c.sector_deg).astype(int)
        inside = (b >= 0) & (b < nb)
        r_obs = np.full(nb, np.inf)
        r_free = np.zeros(nb)
        bo, ro = b[obst & inside], rg[obst & inside]
        np.minimum.at(r_obs, bo, ro)
        bf, rf = b[floor & inside], rg[floor & inside]
        np.maximum.at(r_free, bf, rf)
        hit = np.isfinite(r_obs)
        ranges = np.where(hit, r_obs, r_free)
        use = ranges > 0.15
        angles = np.radians((np.arange(nb) + 0.5) * c.sector_deg - half)
        if use.any():
            bb.map.integrate_scan(float(cam[0]), float(cam[1]), yaw, angles[use], ranges[use].astype(np.float32),
                                  hit[use])

        events = self._detections(dets, disp, T, t) if dets is not None and len(dets) else \
            self.tracker.update(bb.objects, [], t, self._visible_fn(T), bb.area_at)
        for kind, tid in events:
            bb.event(kind, tid)
        if self.layers is None:
            from brain.nav.layers import MapLayers
            self.layers = MapLayers(bb)
        self.layers.refresh()
        return {"floor": int(floor.sum()), "obst": int(obst.sum()), "hits": int(hit.sum()), "events": events,
                "yaw": yaw}

    # ---------------------------------------------------------------- Objekte
    def _visible_fn(self, T: np.ndarray):
        Ti = inv_T(T)
        cam = T[:3, 3]
        m = self.bb.map

        def vis(x: float, y: float) -> bool:
            p = Ti @ np.array([x, y, 0.3, 1.0])
            if p[2] < 0.3 or p[2] > min(4.0, self.range_m):
                return False
            if abs(math.atan2(p[0], p[2])) > self.hfov / 2 - math.radians(5):
                return False
            return m.line_clear(float(cam[0]), float(cam[1]), x, y)
        return vis

    def _detections(self, dets: np.ndarray, disp: np.ndarray, T: np.ndarray, t: float) -> list:
        c = self.cfg
        out = []
        h, w = disp.shape
        for x1, y1, x2, y2, score, cls in dets:
            if score < c.det_conf:
                continue
            k = int(cls)
            name = self.names[k] if 0 <= k < len(self.names) else "unbekannt"
            bw, bh = x2 - x1, y2 - y1
            xa, xb = int(max(0, x1 + bw * 0.25)), int(min(w, x2 - bw * 0.25))
            ya, yb = int(max(0, y1 + bh * 0.25)), int(min(h, y2 - bh * 0.25))
            win = disp[ya:yb, xa:xb]
            win = win[np.isfinite(win) & (win > 0.5)]
            if win.size < 4:
                continue
            d = float(np.median(win))
            zc = self.fB / d
            if zc > c.det_max_m:
                continue
            u, v = (x1 + x2) / 2, (y1 + y2) / 2
            p = np.array([(u - self.cx) * zc / self.fx, (v - self.cy) * zc / self.fy, zc, 1.0])
            pw = T @ p
            out.append(Detection(name, float(pw[0]), float(pw[1]), float(score), t,
                                 box=(float(x1), float(y1), float(bw), float(bh))))
        self.bb.detections = out
        return self.tracker.update(self.bb.objects, out, t, self._visible_fn(T), self.bb.area_at)
