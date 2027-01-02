# slam/core.py
# Version 1.3 (02.01.2027) – Ein Schritt SLAM: Stereo-VO → Karte/Blackboard → Aufzeichnung.
# V1.3: Variante imu = Perzeption + VO mit Gyro (R_gyro je Bild, siehe imu.py); Session.step(..., gyro=).
# V1.2: Bilder mit verlorener VO gehen nicht in Karte und Tracks (Pose unbekannt).
#
# Gemeinsam für slam_main.py (Shared Memory, Pi) und run_offline.py (ein Prozess, PC/Tests).
# pose_mode "vo": Karte mit der eigenen Pose; "gt": mit der Wahrheit (nur zum Eingrenzen von Fehlern).
# Die GT-Pose dient sonst nur dem Vergleich (ATE, Drift) und der Anzeige.  # SIM ONLY
#
# [V1.1] Session: mehrere Läufe über denselben Bildstrom, eine Aufzeichnung (Viewer-Format 2):
#   real  Perzeption wie auf dem Roboter (Hailo bzw. gewähltes Backend) + eigene VO
#   gt    Tiefe der Wahrheit + eigene VO (Obergrenze der VO, trennt VO-Fehler von Tiefenfehlern)
#   ref   Tiefe und Pose der Wahrheit (Referenzkarte; keine VO)
# Dazu je Bild Tiefenfehler real gegen GT, kleine Vorschaubilder und am Ende ein Kartenvergleich
# gegen ref (übersehene Hindernisse, Phantomhindernisse).

from __future__ import annotations

import json
import os
import time
from typing import Optional

import numpy as np

from .geometry import trajectory_errors, yaw_of_world
from .mapper import MapConfig, Mapper
from .stereo_vo import StereoVO, VOConfig, VOResult

HERE = os.path.dirname(os.path.abspath(__file__))
FRAME_EVERY = 1            # jedes n-te Bild in die Aufzeichnung


class SlamCore:
    def __init__(self, fx: float, fy: float, cx: float, cy: float, fB: float, pose_mode: str = "vo",
                 map_cfg: MapConfig | None = None, vo_cfg: VOConfig | None = None, meta: Optional[dict] = None):
        assert pose_mode in ("vo", "gt")
        self.pose_mode = pose_mode
        self.vo = StereoVO(fx, fy, cx, cy, fB, vo_cfg)
        self.mapper = Mapper(fx, fy, cx, cy, fB, map_cfg)
        self.est: list = []
        self.gt: list = []
        self.n = 0
        self.lost = 0
        self.t_vo: list = []
        self.t_map: list = []
        self.rec = Recorder(self.mapper, meta or {})

    def step(self, fid: int, img: np.ndarray, disp: np.ndarray, seg: Optional[np.ndarray],
             dets: Optional[np.ndarray], t: float, gt_T: Optional[np.ndarray] = None,
             R_gyro: Optional[np.ndarray] = None) -> dict:
        if self.pose_mode == "gt" and gt_T is not None:          # [V1.1] Referenz: keine VO nötig
            r = VOResult(gt_T.copy(), True, 0, 0, False, 0.0)
        else:
            r = self.vo.process(img, disp, R_gyro)
        self.t_vo.append(r.ms)
        self.lost += 0 if r.ok else 1
        T_use = gt_T if (self.pose_mode == "gt" and gt_T is not None) else r.T
        t0 = time.perf_counter()
        integrate = r.ok or self.pose_mode == "gt"          # [V1.2] verlorene VO-Bilder nicht in die Karte
        info = self.mapper.update(T_use, disp, seg, dets, t, integrate=integrate)
        self.t_map.append((time.perf_counter() - t0) * 1000)
        self.est.append(r.T)
        if gt_T is not None:
            self.gt.append(gt_T)
        self.n += 1
        if self.n % FRAME_EVERY == 0 or self.n == 1:
            self.rec.frame(fid, t, r, gt_T, info)
        return {"vo": r, "map": info}

    def summary(self) -> dict:
        s = {"frames": self.n, "lost": self.lost, "pose_mode": self.pose_mode,
             "vo_ms_median": round(float(np.median(self.t_vo)), 1) if self.t_vo else None,
             "map_ms_median": round(float(np.median(self.t_map)), 1) if self.t_map else None,
             "ground": self.mapper.ground_info, "range_m": round(self.mapper.range_m, 2),
             "objects": len(self.mapper.bb.objects),
             "free_m2": round(float((self.mapper.bb.map.states() == 1).sum()) * self.mapper.bb.map.res ** 2, 1),
             "occ_m2": round(float((self.mapper.bb.map.states() == 2).sum()) * self.mapper.bb.map.res ** 2, 1)}
        if self.gt and len(self.gt) == len(self.est) and self.pose_mode == "vo":
            s["errors"] = trajectory_errors(self.est, self.gt)
        if self.pose_mode == "gt":
            s["vo_ms_median"] = None
        return s


class Recorder:
    """Aufzeichnung für den Viewer: Kartendiffs, Posen (VO und GT), Objekte, Kennzahlen je Bild."""

    def __init__(self, mapper: Mapper, meta: dict):
        self.m = mapper
        bbm = mapper.bb.map
        self.codes = np.zeros(bbm.w * bbm.h, np.int8)
        self.objs: dict = {}
        self.frames: list = []
        self.data = {"meta": {**meta, "map": {"res": bbm.res, "w": bbm.w, "h": bbm.h, "origin": [bbm.ox, bbm.oy]},
                              "blackboard": mapper.bb.version},
                     "frames": self.frames}

    def frame(self, fid: int, t: float, vo, gt_T, info: dict) -> None:
        m, bb = self.m, self.m.bb
        st = bb.map.states().reshape(-1)
        idx = np.flatnonzero(st != self.codes)
        self.codes = st.copy()
        objs = []
        for o in bb.objects.values():
            row = [o.track_id, o.cls, round(o.x, 2), round(o.y, 2), o.state, int(o.moved), o.n_seen]
            if self.objs.get(o.track_id) != row:
                self.objs[o.track_id] = row
                objs.append(row)
        Tw = m.world_T(vo.T)
        g = None
        if gt_T is not None:
            Tg = m.world_T(gt_T)
            g = [round(float(Tg[0, 3]), 3), round(float(Tg[1, 3]), 3), round(yaw_of_world(Tg), 3)]
        self.frames.append({
            "id": int(fid), "t": round(t, 2),
            "p": [round(float(Tw[0, 3]), 3), round(float(Tw[1, 3]), 3), round(yaw_of_world(Tw), 3)],
            "bp": [round(bb.pose.x, 3), round(bb.pose.y, 3), round(bb.pose.theta, 3)],
            "g": g, "ok": int(vo.ok), "kf": int(vo.keyframe), "inl": vo.inliers, "ms": round(vo.ms, 1),
            "map": [[int(i), int(st[i])] for i in idx],
            "obj": objs,
            "det": [[d.cls, round(d.x, 2), round(d.y, 2), round(d.conf, 2)] for d in bb.detections],
            "fr": [[f.fid, round(f.x, 2), round(f.y, 2), f.size, int(f.reachable)] for f in bb.frontiers],
            "ev": [[k, tid] for k, tid in info.get("events", [])],
        })

    def finish(self, summary: dict) -> dict:
        self.data["summary"] = summary
        self.data["blackboard"] = self.m.bb.to_dict()
        return self.data


VARIANTS = {          # Name: (Anzeige, Posenquelle)
    "real": ("Perzeption", "vo"),
    "imu": ("Perzeption + Gyro", "vo"),          # [V1.3]
    "gt": ("GT-Tiefe + VO", "vo"),
    "ref": ("Referenz (GT-Tiefe + GT-Pose)", "gt"),
}


class Session:
    """Ein oder mehrere Läufe (VARIANTS) über denselben Bildstrom, gemeinsame Aufzeichnung."""

    def __init__(self, fx: float, fy: float, cx: float, cy: float, fB: float, names=("real",),
                 meta: Optional[dict] = None, map_cfg: MapConfig | None = None, vo_cfg: VOConfig | None = None,
                 snap_every: int = 10, real_label: str = "", real_pose: str = "vo"):
        self.fB = fB
        pose = {n: (real_pose if n == "real" else VARIANTS[n][1]) for n in names}
        self.cores = {n: SlamCore(fx, fy, cx, cy, fB, pose[n], map_cfg, vo_cfg) for n in names}
        self.labels = {n: VARIANTS[n][0] for n in names}
        if real_label and "real" in self.labels:
            self.labels["real"] = real_label
        if "real" in self.labels and real_pose == "gt":
            self.labels["real"] += " + GT-Pose"
        self.meta = dict(meta or {})
        self.snap_every = snap_every
        self.depth: list = []              # je Bild: [i, id, EPE, bad3, EPE im Kartenbereich, bad3 dort]
        self.snaps: list = []
        self.n = 0
        self._vmax = None

    @property
    def main(self) -> SlamCore:
        """Der Lauf, der das Blackboard für den Roboter stellt (real, sonst der erste)."""
        return self.cores.get("real") or next(iter(self.cores.values()))

    def step(self, fid: int, img: np.ndarray, t: float, gt_T: Optional[np.ndarray] = None,
             real: Optional[tuple] = None, gt_disp: Optional[np.ndarray] = None,
             gyro: Optional[np.ndarray] = None) -> dict:
        """real = (disp, seg, dets) der Perzeption; gt_disp = Disparität der Wahrheit (für gt/ref);
        gyro = R_prev_cur aus dem Gyro (nur Variante imu)."""
        out = {}
        for name, core in self.cores.items():
            if name in ("real", "imu"):
                if real is None:
                    continue
                out[name] = core.step(fid, img, real[0], real[1], real[2], t, gt_T,
                                      R_gyro=gyro if name == "imu" else None)
            elif gt_disp is not None:
                out[name] = core.step(fid, img, gt_disp, None, None, t, gt_T)
        if real is not None and gt_disp is not None:
            self._depth(fid, img, real[0], gt_disp)
        self.n += 1
        return out

    # ---------------------------------------------------------------- Tiefe real gegen GT
    def _depth(self, fid, img, d, g) -> None:
        ok = np.isfinite(d) & (g > 0.5)
        if ok.sum() < 100:
            return
        e = np.abs(d - g)
        m = ok & (g > self.fB / self.main.mapper.range_m)          # nur was die Karte benutzt
        row = [self.n, int(fid), round(float(e[ok].mean()), 3), round(float((e[ok] > 3).mean() * 100), 2)]
        row += [round(float(e[m].mean()), 3), round(float((e[m] > 3).mean() * 100), 2)] if m.sum() > 100 else [None, None]
        self.depth.append(row)
        if self.snap_every and self.n % self.snap_every == 0:
            self.snaps.append(self._snap(fid, img, d, g, ok, e))

    def _snap(self, fid, img, d, g, ok, e) -> dict:
        import base64
        import cv2
        if self._vmax is None:
            self._vmax = max(8.0, float(np.percentile(g[ok], 99)))
        cmap = getattr(cv2, "COLORMAP_TURBO", cv2.COLORMAP_JET)

        def jpg(a):
            a = cv2.resize(a, (160, 120), interpolation=cv2.INTER_AREA)
            return "data:image/jpeg;base64," + base64.b64encode(
                cv2.imencode(".jpg", a, [cv2.IMWRITE_JPEG_QUALITY, 70])[1].tobytes()).decode()

        def col(x):
            u8 = np.clip(np.nan_to_num(x) / self._vmax * 255, 0, 255).astype(np.uint8)
            return cv2.applyColorMap(u8, cmap)
        gd = col(g)
        gd[g <= 0.5] = 0
        err = cv2.applyColorMap(np.clip(np.nan_to_num(e) / 4.0 * 255, 0, 255).astype(np.uint8), cv2.COLORMAP_HOT)
        err[~ok] = (60, 60, 60)
        return {"i": self.n, "id": int(fid), "img": jpg(img), "real": jpg(col(d)), "gt": jpg(gd), "err": jpg(err)}

    # ---------------------------------------------------------------- Ende
    def finish(self) -> dict:
        runs = []
        for name, core in self.cores.items():
            s = core.summary()
            s["label"] = self.labels[name]
            runs.append({"name": name, "label": self.labels[name], "frames": core.rec.frames, "summary": s,
                         "blackboard": core.mapper.bb.to_dict()})
        cmp_ = {}
        if "ref" in self.cores:
            ref = self.cores["ref"].mapper.bb.map.states()
            for name, core in self.cores.items():
                if name != "ref":
                    cmp_[name] = compare_maps(core.mapper.bb.map.states(), ref, core.mapper.bb.map.res)
        depth_sum = {}
        if self.depth:
            a = np.array([[r[2], r[3]] for r in self.depth], float)
            depth_sum = {"epe_mean": round(float(a[:, 0].mean()), 3), "bad3_mean": round(float(a[:, 1].mean()), 2)}
            b = [r for r in self.depth if r[4] is not None]
            if b:
                depth_sum["epe_map_mean"] = round(float(np.mean([r[4] for r in b])), 3)
                depth_sum["bad3_map_mean"] = round(float(np.mean([r[5] for r in b])), 2)
        bbm = self.main.mapper.bb.map
        meta = {**self.meta, "format": 2, "fB": self.fB, "range_m": round(self.main.mapper.range_m, 2),
                "map": {"res": bbm.res, "w": bbm.w, "h": bbm.h, "origin": [bbm.ox, bbm.oy]},
                "blackboard": self.main.mapper.bb.version, "vmax_px": self._vmax}
        return {"meta": meta, "runs": runs, "compare": cmp_, "depth": self.depth, "depth_summary": depth_sum,
                "snaps": self.snaps}

    def summary(self) -> dict:
        """Kurzfassung für die Konsole."""
        out = {}
        for name, core in self.cores.items():
            s = core.summary()
            out[name] = {k: s[k] for k in ("frames", "lost", "vo_ms_median", "map_ms_median", "free_m2", "occ_m2",
                                           "objects") if k in s}
            if "errors" in s:
                e = s["errors"]
                out[name].update({k: e.get(k) for k in ("length_m", "ate_m", "drift_pct", "rot_end_deg")})
        return out


def _dilate(a: np.ndarray) -> np.ndarray:
    p = np.pad(a, 1)
    out = np.zeros_like(a)
    for dy in (0, 1, 2):
        for dx in (0, 1, 2):
            out |= p[dy:dy + a.shape[0], dx:dx + a.shape[1]]
    return out


def compare_maps(st: np.ndarray, ref: np.ndarray, res: float) -> dict:
    """Karte gegen Referenz, Zellen 0 unbekannt / 1 frei / 2 belegt, Toleranz 1 Zelle.
    gefunden: Anteil der Referenz-Hindernisse, die die Karte (±1 Zelle) auch hat
    treffsicher: Anteil der Karten-Hindernisse, die in der Referenz (±1 Zelle) stehen
    phantom_m2: Karte belegt, Referenz frei (und kein Hindernis daneben) – SLARC weicht unnötig aus
    uebersehen_m2: Referenz belegt, Karte frei (und kein Hindernis daneben) – gefährlich
    frei_iou: Schnitt/Vereinigung der freien Fläche"""
    o, ro = st == 2, ref == 2
    f, rf = st == 1, ref == 1
    od, rod = _dilate(o), _dilate(ro)
    a = res * res
    return {
        "gefunden_pct": round(float((ro & od).sum() / max(1, ro.sum()) * 100), 1),
        "treffsicher_pct": round(float((o & rod).sum() / max(1, o.sum()) * 100), 1),
        "phantom_m2": round(float((o & rf & ~rod).sum() * a), 2),
        "uebersehen_m2": round(float((ro & f & ~od).sum() * a), 2),
        "frei_iou_pct": round(float((f & rf).sum() / max(1, (f | rf).sum()) * 100), 1),
        "frei_m2": round(float(f.sum() * a), 1), "ref_frei_m2": round(float(rf.sum() * a), 1),
    }


def write_html(data: dict, path: str) -> str:
    with open(os.path.join(HERE, "viewer.html"), encoding="utf-8") as f:
        tpl = f.read()
    payload = json.dumps(data, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
    with open(path, "w", encoding="utf-8") as f:
        f.write(tpl.replace("/*__SLAM_DATA__*/null", payload))
    return path


def default_out(tag: str) -> str:
    d = os.path.join(HERE, "ergebnisse", time.strftime("%Y-%m-%d"))
    os.makedirs(d, exist_ok=True)
    return os.path.join(d, f"slam_{tag}_{time.strftime('%H%M')}.html")
