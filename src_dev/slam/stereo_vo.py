# slam/stereo_vo.py
# Version 1.4 (02.01.2027) – Visuelle Odometrie aus linkem Bild + Disparität der Perzeption.  # PORTABLE
# V1.1: Kantenprüfung der Disparität robust gegen Rauschen (7 von 9 Werten nahe am Median).
# V1.2: Verloren: nur im ersten Bild mit der letzten Bewegung weiterrechnen, danach Pose halten. Vorher
#       lief die Pose bei langen Verlusten mit konstanter Geschwindigkeit davon (Pi, TartanGround, 26 m).
# V1.3: Tiefengrenze der Keyframe-Punkte 8 m → 40 m. In Hallen liegt die mittlere Merkmalstiefe bei 15–22 m;
#       mit 8 m blieben 0–150 Punkte und 0–26 PnP-Inlier, mit 30 m 50–250 (CarWelding P1003, GT-Disparität).
#       Ferne Punkte stützen vor allem die Drehung; ihr Tiefenfehler wirkt bei kleinem Schritt kaum auf die
#       Reprojektion. Die untere Grenze setzt min_disp (SLARC fB 23: ab 23 m ohnehin verworfen).
# V1.4: optional Gyro (R_gyro = Drehung seit dem letzten Bild, optischer Frame): Startwert der Drehung für
#       PnP statt der Drehung des letzten Bildes; ist die VO verloren, dreht die Pose mit dem Gyro weiter
#       (Ort wird gehalten wie in V1.2).
#
# Ablauf je Bild:
#   1. ORB-Merkmale im linken Bild (gleichmäßig über ein Raster verteilt).
#   2. Abgleich mit dem aktuellen Keyframe (Hamming, Verhältnistest).
#   3. 3D-Punkte des Keyframes aus dessen Disparität (Z = fB / d), nur wo die Disparität ringsum
#      glatt ist (an Tiefenkanten liegt das Netz oft zwischen Vorder- und Hintergrund).
#   4. PnP mit RANSAC (Keyframe-Punkte → Bildpunkte jetzt), dann Verfeinerung auf den Inliern.
#      Startwert: Bewegung des letzten Bildes (konstante Geschwindigkeit).
#   5. Neuer Keyframe, wenn die Inlier knapp werden oder der Abstand zum Keyframe groß ist.
# Ergebnis: T_c0_c (aktuelle Kamera im Frame der ersten Kamera, optische Achsen, Meter).
#
# Warum Keyframe statt Bild-zu-Bild: Der Fehler wächst nur mit der Zahl der Keyframe-Wechsel,
# nicht mit jedem Bild. Kein Loop-Closing, keine Bündelausgleichung: Die Bahn driftet (siehe README).
# Bewusst nur OpenCV + numpy, damit es auf der Pi-CPU läuft (Ziel < 20 ms je Bild).

from __future__ import annotations

import math
from dataclasses import dataclass, field

import cv2
import numpy as np

from .geometry import inv_T, make_T, rot_angle_deg


@dataclass
class VOConfig:
    n_features: int = 1200
    grid: tuple = (4, 6)              # Zeilen × Spalten für die Verteilung der Merkmale
    fast_threshold: int = 12
    ratio: float = 0.8                # Verhältnistest beim Abgleich
    min_disp: float = 1.0             # kleiner: zu weit weg (bei fB 90: 90 m; bei SLARC fB 23: 23 m)
    max_depth_m: float = 40.0         # [V1.3] vorher 8.0
    edge_rel: float = 0.08            # Disparität im 5×5-Fenster: Abweichung vom Median höchstens edge_rel·d + edge_px
    edge_px: float = 1.0
    reproj_px: float = 2.0
    ransac_iters: int = 200
    min_inliers: int = 25             # darunter gilt das Bild als verloren
    kf_inliers: int = 120             # darunter neuer Keyframe
    kf_dist_m: float = 0.6
    kf_rot_deg: float = 15.0


@dataclass
class VOResult:
    T: np.ndarray                      # T_c0_c
    ok: bool
    inliers: int
    matches: int
    keyframe: bool
    ms: float = 0.0
    info: dict = field(default_factory=dict)


class StereoVO:
    def __init__(self, fx: float, fy: float, cx: float, cy: float, fB: float, cfg: VOConfig | None = None):
        self.K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], np.float64)
        self.fx, self.fy, self.cx, self.cy, self.fB = fx, fy, cx, cy, fB
        self.cfg = cfg or VOConfig()
        self.orb = cv2.ORB_create(nfeatures=self.cfg.n_features * 2, fastThreshold=self.cfg.fast_threshold)
        self.bf = cv2.BFMatcher(cv2.NORM_HAMMING)
        self.T = np.eye(4)                 # T_c0_c
        self.kf = None                     # dict: T (T_c0_kf), pts3 (N×3 im KF), des
        self.T_prev_rel = np.eye(4)        # Bewegung des letzten Bildes (T_prev_cur)
        self.n_frames = 0
        self.n_lost = 0

    # ---------------------------------------------------------------- Merkmale
    def _detect(self, img: np.ndarray):
        """ORB je Rasterzelle, damit nicht alle Merkmale in einer texturreichen Ecke liegen."""
        gr, gc = self.cfg.grid
        h, w = img.shape
        per = max(8, self.cfg.n_features // (gr * gc))
        allk = self.orb.detect(img, None)                  # einmal über das ganze Bild, dann je Zelle die besten
        cells: dict = {}
        for k in allk:
            c = (min(gr - 1, int(k.pt[1] * gr / h)), min(gc - 1, int(k.pt[0] * gc / w)))
            cells.setdefault(c, []).append(k)
        kps = []
        for lst in cells.values():
            lst.sort(key=lambda p: -p.response)
            kps.extend(lst[:per])
        kps, des = self.orb.compute(img, kps)
        if des is None:
            return [], None, np.zeros((0, 2), np.float32)
        pts = np.array([k.pt for k in kps], np.float32)
        return kps, des, pts

    def _lift(self, pts: np.ndarray, disp: np.ndarray):
        """3D-Punkte (optisch) für Bildpunkte aus der Disparität; Maske der gültigen."""
        h, w = disp.shape
        u = np.clip(np.round(pts[:, 0]).astype(int), 2, w - 3)
        v = np.clip(np.round(pts[:, 1]).astype(int), 2, h - 3)
        win = np.stack([disp[v + dy, u + dx] for dy in (-2, 0, 2) for dx in (-2, 0, 2)], 1)
        d = np.median(win, 1)
        # [V1.1] Kante = Werte ringsum weichen stark vom Median ab. Robust gegen Rauschen: 7 von 9 müssen
        # innerhalb der Toleranz liegen (vorher max − min, das verwarf bei 0,8 px Rauschen fast alle Punkte).
        tol = self.cfg.edge_rel * d + self.cfg.edge_px
        near = (np.abs(win - d[:, None]) < tol[:, None]).sum(1)
        ok = (d > self.cfg.min_disp) & (near >= 7) & np.isfinite(d)
        z = self.fB / np.maximum(d, 1e-3)
        ok &= z < self.cfg.max_depth_m
        x = (pts[:, 0] - self.cx) * z / self.fx
        y = (pts[:, 1] - self.cy) * z / self.fy
        return np.stack([x, y, z], 1), ok

    def _make_kf(self, des, pts, disp, T):
        p3, ok = self._lift(pts, disp)
        self.kf = {"T": T.copy(), "pts3": p3[ok], "des": des[ok], "uv": pts[ok]}

    # ---------------------------------------------------------------- ein Bild
    def process(self, img: np.ndarray, disp: np.ndarray, R_gyro: np.ndarray | None = None) -> VOResult:
        t0 = cv2.getTickCount()
        self.n_frames += 1
        kps, des, pts = self._detect(img)
        if self.kf is None and des is None:                      # [V1.4] erstes Bild ohne Merkmale
            return VOResult(self.T.copy(), False, 0, 0, False, self._ms(t0), {"lost": "leer"})
        if self.kf is None:
            self._make_kf(des, pts, disp, self.T)
            return VOResult(self.T.copy(), True, len(self.kf["pts3"]), 0, True, self._ms(t0), {"init": True})
        self._R_gyro = R_gyro
        if des is None or len(self.kf["des"]) < 8:
            return self._lost(des, pts, disp, t0, 0)
        raw = self.bf.knnMatch(self.kf["des"], des, k=2)
        good = [m[0] for m in raw if len(m) == 2 and m[0].distance < self.cfg.ratio * m[1].distance]
        if len(good) < self.cfg.min_inliers:
            return self._lost(des, pts, disp, t0, len(good))
        obj = self.kf["pts3"][[m.queryIdx for m in good]].astype(np.float64)
        imgp = pts[[m.trainIdx for m in good]].astype(np.float64)
        # Startwert: letzte Pose relativ zum KF plus Bewegung des letzten Bildes
        guess = self.T_prev_rel.copy()
        if R_gyro is not None:                                   # [V1.4] Drehung aus dem Gyro
            guess[:3, :3] = R_gyro
        T_kf_guess = inv_T(self.kf["T"]) @ self.T @ guess
        T_c_kf = inv_T(T_kf_guess)
        rv, _ = cv2.Rodrigues(T_c_kf[:3, :3])
        tv = T_c_kf[:3, 3].reshape(3, 1).copy()
        ok, rv, tv, inl = cv2.solvePnPRansac(obj, imgp, self.K, None, rvec=rv, tvec=tv, useExtrinsicGuess=True,
                                             iterationsCount=self.cfg.ransac_iters,
                                             reprojectionError=self.cfg.reproj_px, confidence=0.999,
                                             flags=cv2.SOLVEPNP_ITERATIVE)
        n_in = 0 if inl is None else len(inl)
        if not ok or n_in < self.cfg.min_inliers:
            return self._lost(des, pts, disp, t0, len(good))
        idx = inl.reshape(-1)
        rv, tv = cv2.solvePnPRefineLM(obj[idx], imgp[idx], self.K, None, rv, tv)
        R, _ = cv2.Rodrigues(rv)
        T_c_kf = make_T(R, tv.reshape(3))
        T_new = self.kf["T"] @ inv_T(T_c_kf)                 # T_c0_c
        # Plausibilität: ein Bild darf nicht weit springen (TartanGround ≈ 0,1 m, SLARC ≈ 0,03 m je Bild)
        step = inv_T(self.T) @ T_new
        if np.linalg.norm(step[:3, 3]) > 1.0 or rot_angle_deg(step[:3, :3]) > 30:
            return self._lost(des, pts, disp, t0, len(good), reason="sprung")
        self.T_prev_rel = step
        self.T = T_new
        rel = inv_T(T_c_kf)
        new_kf = (n_in < self.cfg.kf_inliers or np.linalg.norm(rel[:3, 3]) > self.cfg.kf_dist_m
                  or rot_angle_deg(rel[:3, :3]) > self.cfg.kf_rot_deg)
        if new_kf:
            self._make_kf(des, pts, disp, self.T)
        self.n_lost = 0
        return VOResult(self.T.copy(), True, n_in, len(good), new_kf, self._ms(t0))

    def _lost(self, des, pts, disp, t0, n_match, reason="wenig"):
        """Verloren: im ersten verlorenen Bild mit der letzten Bewegung weiterrechnen, danach Ort halten
        (ohne Messung ist Stillstand die kleinere Annahme), mit Gyro weiterdrehen. Das Bild wird Keyframe."""
        self.n_lost += 1
        R_g = getattr(self, "_R_gyro", None)
        if self.n_lost == 1:
            step = self.T_prev_rel.copy()
            if R_g is not None:
                step[:3, :3] = R_g
            self.T = self.T @ step
        elif R_g is not None:                                    # [V1.4] Ort halten, Drehung aus dem Gyro
            self.T = self.T @ make_T(R_g, (0, 0, 0))
        self.T_prev_rel = np.eye(4)
        if des is not None:
            self._make_kf(des, pts, disp, self.T)
        return VOResult(self.T.copy(), False, 0, n_match, True, self._ms(t0), {"lost": reason})

    @staticmethod
    def _ms(t0) -> float:
        return (cv2.getTickCount() - t0) / cv2.getTickFrequency() * 1000.0


def yaw_rate_deg(step: np.ndarray) -> float:
    """Drehung um die Hochachse (optisch −y) eines Schritts, Grad."""
    R = step[:3, :3]
    return math.degrees(math.atan2(R[0, 2], R[2, 2]))
