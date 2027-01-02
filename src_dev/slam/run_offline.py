"""
run_offline.py — SLAM-Kette in einem Prozess über einen Replay-Ordner (PC, Tests, schnelle Auswertung)
Version 1.0 (02.01.2027)

Dieselben Bausteine wie auf dem Pi (stereo_vo, mapper, core), aber ohne Shared Memory und ohne Hailo:
Die Disparität kommt aus der Wahrheit (gt_disp) oder aus einem Ordner mit gespeicherten Ausgaben der
Perzeption (--percep-dir, .npz je Bild wie ai_worker --dump sie schreibt). Damit lässt sich die VO
getrennt vom Netz prüfen: GT-Disparität = Obergrenze, Netz-Disparität = echter Fall.

    cd ~/SLARC/src_dev        (Pi: ~/projects/SLARC/src_dev)
    python -m slam.run_offline --replay ~/replay/hospital_p0 [--count 300] [--pose gt] [--noise 0.43]
    python -m slam.run_offline --replay ~/replay/hospital_p0 --percep-dir ~/replay/hospital_p0/percep_hef

Ausgabe: Kennzahlen (ATE, Drift, Zeiten) und ein HTML-Viewer unter slam/ergebnisse/<Datum>/.
--noise σ: normalverteiltes Rauschen in px auf die GT-Disparität (V5.4A quantisiert: 0,43 px auf Ebenen).
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from slam.core import SlamCore, default_out, write_html  # noqa: E402
from slam.mapper import MapConfig  # noqa: E402
from slam.replay import Replay, stem  # noqa: E402


def load_percep(d: str, fid: int):
    p = os.path.join(d, stem(fid) + ".npz")
    if not os.path.exists(p):
        return None
    z = np.load(p)
    return (z["disp"].astype(np.float32), z["seg"] if "seg" in z else None,
            z["dets"] if "dets" in z else np.zeros((0, 6), np.float32))


def run(replay: str, count: int = 0, start: int = 0, pose: str = "vo", noise: float = 0.0,
        percep_dir: str | None = None, band: tuple | None = None, out: str | None = None, quiet: bool = False) -> dict:
    r = Replay(replay)
    cfg = MapConfig()
    if band:
        cfg.obst_band = band
    meta = {"replay": r.root, "traj": r.meta.get("traj", r.meta.get("source", "")), "fps": r.fps,
            "backend": "percep-dir" if percep_dir else "gt", "noise_px": noise, "fB": r.fB}
    core = SlamCore(r.fx, r.fy, r.cx, r.cy, r.fB, pose_mode=pose, map_cfg=cfg, meta=meta)
    frames = r.frames[start:start + count] if count else r.frames[start:]
    rng = np.random.default_rng(0)
    for i, fid in enumerate(frames):
        img, _ = r.load_pair(fid)
        seg, dets = None, None
        if percep_dir:
            p = load_percep(percep_dir, fid)
            if p is None:
                continue
            disp, seg, dets = p
        else:
            disp = r.gt_disp(fid)
            if disp is None:
                sys.exit(f"gt_disp/{stem(fid)}.npy fehlt – Replay mit GT exportieren oder --percep-dir angeben")
            if noise > 0:
                disp = disp + rng.normal(0, noise, disp.shape).astype(np.float32)
        res = core.step(fid, img, disp, seg, dets, i / r.fps, r.gt_rel(fid))
        if not quiet and (i % 50 == 0 or not res["vo"].ok):
            v = res["vo"]
            print(f"   {i:5d} id {fid:6d}  {'ok ' if v.ok else 'VERLOREN'} inlier {v.inliers:4d}  "
                  f"KF {int(v.keyframe)}  {v.ms:5.1f} ms")
    s = core.summary()
    data = core.rec.finish(s)
    path = write_html(data, out or default_out(os.path.basename(r.root.rstrip('/'))))
    s["viewer"] = path
    if not quiet:
        print(json.dumps(s, indent=1, ensure_ascii=False))
    return s


def main() -> None:
    ap = argparse.ArgumentParser(description="SLAM-Kette offline über einen Replay-Ordner")
    ap.add_argument("--replay", required=True)
    ap.add_argument("--count", type=int, default=0)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--pose", choices=("vo", "gt"), default="vo", help="Karte mit VO- oder GT-Pose")
    ap.add_argument("--noise", type=float, default=0.0, help="Rauschen σ in px auf die GT-Disparität")
    ap.add_argument("--percep-dir", help="gespeicherte Ausgaben der Perzeption statt GT (ai_worker --dump)")
    ap.add_argument("--band", help="Hindernishöhe über Boden in m, z. B. 0.1,0.6")
    ap.add_argument("--out", help="HTML-Datei des Viewers")
    a = ap.parse_args()
    band = tuple(float(v) for v in a.band.split(",")) if a.band else None
    run(a.replay, a.count, a.start, a.pose, a.noise, a.percep_dir, band, a.out)


if __name__ == "__main__":
    main()
