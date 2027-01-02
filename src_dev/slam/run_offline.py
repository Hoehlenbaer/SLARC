"""
run_offline.py — SLAM-Kette in einem Prozess über einen Replay-Ordner (PC, Tests, schnelle Auswertung)
Version 1.2 (02.01.2027)
V1.2: Replay mit imu.npz → zusätzlich Lauf „Perzeption + Gyro“ (--imu icm20948|keine|aus, Standard icm20948).

Dieselben Bausteine wie auf dem Pi (stereo_vo, mapper, core), aber ohne Shared Memory und ohne Hailo:
Die Disparität der Perzeption kommt aus einem Ordner mit gespeicherten Ausgaben (--percep-dir, .npz je
Bild wie ai_worker --dump sie schreibt) oder aus der Wahrheit (gt_disp, optional mit Rauschen).

--compare (V1.1): drei Läufe über denselben Bildstrom in einer HTML-Ansicht
    Perzeption       --percep-dir (Hailo), ohne --percep-dir GT-Disparität + --noise
    GT-Tiefe + VO    Tiefe der Wahrheit, eigene VO (zeigt, was an der VO und was an der Tiefe liegt)
    Referenz         Tiefe und Pose der Wahrheit (Karte, gegen die verglichen wird)
  dazu Tiefenfehler je Bild, Vorschaubilder (Bild, Disparität, Wahrheit, Fehler) und Kartenvergleich.

    cd ~/SLARC/src_dev        (Pi: ~/projects/SLARC/src_dev)
    python -m slam.run_offline --replay ~/replay/test --percep-dir ~/replay/test/percep_hef --compare
    python -m slam.run_offline --replay ~/replay/test [--count 300] [--pose gt] [--noise 0.43]

Ausgabe: Kennzahlen und ein HTML-Viewer unter slam/ergebnisse/<Datum>/.
--pose gt: der Lauf „Perzeption“ nimmt die GT-Pose (Karte nur mit Tiefenfehlern).
--noise σ: normalverteiltes Rauschen in px auf die GT-Disparität (V5.4A quantisiert: 0,43 px auf Ebenen).
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from slam.core import Session, default_out, write_html  # noqa: E402
from slam.mapper import MapConfig  # noqa: E402
from slam.replay import Replay, stem  # noqa: E402


def load_percep(d: str, fid: int):
    p = os.path.join(d, stem(fid) + ".npz")
    if not os.path.exists(p):
        return None
    z = np.load(p)
    seg = z["seg"] if "seg" in z else None
    if seg is not None and (seg == 255).all():
        seg = None
    return (z["disp"].astype(np.float32), seg,
            z["dets"] if "dets" in z else np.zeros((0, 6), np.float32))


def run(replay: str, count: int = 0, start: int = 0, pose: str = "vo", noise: float = 0.0,
        percep_dir: str | None = None, band: tuple | None = None, out: str | None = None, quiet: bool = False,
        compare: bool = False, snap_every: int = 0, imu: str = "icm20948") -> dict:
    r = Replay(replay)
    cfg = MapConfig()
    if band:
        cfg.obst_band = band
    if compare and not r.has_gt_disp():
        sys.exit("--compare braucht gt_disp im Replay-Ordner (Export ohne --no-gt)")
    src = "Hailo (--dump)" if percep_dir else (f"GT + Rauschen {noise:g} px" if noise > 0 else "GT-Disparität")
    meta = {"replay": r.root, "traj": r.meta.get("traj", r.meta.get("source", "")), "fps": r.fps,
            "backend": src, "noise_px": noise}
    gyro = None
    if imu != "aus" and r.imu() is not None:                   # [V1.2]
        from slam.imu import ReplayGyro
        gyro = ReplayGyro(r, imu)
        meta["imu_noise"] = imu
    names = ("real",) + (("imu",) if gyro else ()) + (("gt", "ref") if compare else ())
    frames = r.frames[start:start + count] if count else r.frames[start:]
    snap = snap_every or max(1, len(frames) // 60)
    ses = Session(r.fx, r.fy, r.cx, r.cy, r.fB, names, meta, cfg, snap_every=snap if compare else 0,
                  real_label=f"Perzeption ({src})", real_pose=pose)
    rng = np.random.default_rng(0)
    for i, fid in enumerate(frames):
        img, _ = r.load_pair(fid)
        g = r.gt_disp(fid)
        if percep_dir:
            p = load_percep(percep_dir, fid)
            if p is None:
                continue
        else:
            if g is None:
                sys.exit(f"gt_disp/{stem(fid)}.npy fehlt – Replay mit GT exportieren oder --percep-dir angeben")
            d = g + rng.normal(0, noise, g.shape).astype(np.float32) if noise > 0 else g
            p = (d, None, None)
        Rg = gyro.step(fid) if gyro else None
        res = ses.step(fid, img, i / r.fps, r.gt_rel(fid), real=p, gt_disp=g, gyro=Rg)
        if not quiet and (i % 50 == 0 or not res["real"]["vo"].ok):
            v = res["real"]["vo"]
            print(f"   {i:5d} id {fid:6d}  {'ok ' if v.ok else 'VERLOREN'} inlier {v.inliers:4d}  "
                  f"KF {int(v.keyframe)}  {v.ms:5.1f} ms")
    data = ses.finish()
    path = write_html(data, out or default_out(os.path.basename(r.root.rstrip('/')) + ("_vergleich" if compare else "")))
    s = {"runs": ses.summary(), "compare": data["compare"], "depth": data["depth_summary"], "viewer": path,
         "ground": ses.main.mapper.ground_info}
    if not quiet:
        print(json.dumps(s, indent=1, ensure_ascii=False))
    return s


def main() -> None:
    ap = argparse.ArgumentParser(description="SLAM-Kette offline über einen Replay-Ordner")
    ap.add_argument("--replay", required=True)
    ap.add_argument("--count", type=int, default=0)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--pose", choices=("vo", "gt"), default="vo", help="Lauf Perzeption mit VO- oder GT-Pose")
    ap.add_argument("--noise", type=float, default=0.0, help="Rauschen σ in px auf die GT-Disparität")
    ap.add_argument("--percep-dir", help="gespeicherte Ausgaben der Perzeption statt GT (ai_worker --dump)")
    ap.add_argument("--compare", action="store_true", help="Perzeption, GT-Tiefe + VO und Referenz in einer Ansicht")
    ap.add_argument("--snap-every", type=int, default=0, help="Vorschaubilder jedes n-te Bild (Standard: ≈ 60 Stück)")
    ap.add_argument("--band", help="Hindernishöhe über Boden in m, z. B. 0.1,0.6")
    ap.add_argument("--out", help="HTML-Datei des Viewers")
    ap.add_argument("--imu", choices=("icm20948", "keine", "aus"), default="icm20948",
                    help="Gyro aus imu.npz: Fehlermodell ICM-20948, ideal (keine) oder ohne Gyro-Lauf (aus)")
    a = ap.parse_args()
    band = tuple(float(v) for v in a.band.split(",")) if a.band else None
    run(a.replay, a.count, a.start, a.pose, a.noise, a.percep_dir, band, a.out, compare=a.compare,
        snap_every=a.snap_every, imu=a.imu)


if __name__ == "__main__":
    main()
