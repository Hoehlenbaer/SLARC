# slam/core.py
# Version 1.0 (02.01.2027) – Ein Schritt SLAM: Stereo-VO → Karte/Blackboard → Aufzeichnung.
#
# Gemeinsam für slam_main.py (Shared Memory, Pi) und run_offline.py (ein Prozess, PC/Tests).
# pose_mode "vo": Karte mit der eigenen Pose; "gt": mit der Wahrheit (nur zum Eingrenzen von Fehlern).
# Die GT-Pose dient sonst nur dem Vergleich (ATE, Drift) und der Anzeige.  # SIM ONLY

from __future__ import annotations

import json
import os
import time
from typing import Optional

import numpy as np

from .geometry import trajectory_errors, yaw_of_world
from .mapper import MapConfig, Mapper
from .stereo_vo import StereoVO, VOConfig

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
             dets: Optional[np.ndarray], t: float, gt_T: Optional[np.ndarray] = None) -> dict:
        r = self.vo.process(img, disp)
        self.t_vo.append(r.ms)
        self.lost += 0 if r.ok else 1
        T_use = gt_T if (self.pose_mode == "gt" and gt_T is not None) else r.T
        t0 = time.perf_counter()
        info = self.mapper.update(T_use, disp, seg, dets, t)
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
        if self.gt and len(self.gt) == len(self.est):
            s["errors"] = trajectory_errors(self.est, self.gt)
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
