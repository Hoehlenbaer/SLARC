"""
slam_main.py — SLAM-Prozess auf dem Pi: percep_buffer → Stereo-VO → Karte/Blackboard
Version 1.2 (02.01.2027)          venv: slam (numpy, cv2, posix_ipc)   (vorher: leeres Gerüst)
V1.2: Replay mit imu.npz → zusätzlich Lauf „Perzeption + Gyro“ (--imu icm20948|keine|aus). Auf dem Roboter
      kommt der Gyro später aus dem sensors-Prozess; bis dahin nur im Replay.
V1.1: --compare (nur Replay mit gt_disp): zusätzlich „GT-Tiefe + VO“ und „Referenz“ über denselben Strom,
      eine HTML-Ansicht zum Vergleich (slam/core.py Session). Rechnet die VO zweimal – mit --lockstep nutzen.

Wartet auf /slarc_percep_ready (ai_worker.py), liest percep_buffer (slam/shm_layout.py) und rechnet je Bild
einen Schritt von slam/core.py: Stereo-VO (linkes Bild + Disparität), Bodenebene beim ersten Bild,
Belegungskarte und Objekt-Tracks im Blackboard. Im Replay vergleicht er mit der Wahrheit (poses.txt).

Das Blackboard lebt vorerst in diesem Prozess. Der Weg zum Brain-Prozess (IPC) fehlt noch; bis dahin
schreibt slam_main alle --snapshot-s Sekunden bb_latest.json (Blackboard ohne Raster) und bei Ende den
Viewer (HTML) nach slam/ergebnisse/<Datum>/.

    python slam/slam_main.py [--replay DIR] [--lockstep] [--compare] [--pose vo|gt] [--band 0.1,0.6]
Normal über launch_all.py (--replay, --lockstep, --compare, --pose werden durchgereicht).
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import sys
import time

import posix_ipc

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from slam.core import Session, default_out, write_html  # noqa: E402
from slam.mapper import MapConfig  # noqa: E402
from slam.shm_layout import BACKENDS, PERCEP_NAME, PERCEP_READY_SEM, SLAM_DONE_SEM, PercepView, attach  # noqa: E402

RUN = True


def _stop(*_):
    global RUN
    RUN = False


def main() -> None:
    ap = argparse.ArgumentParser(description="SLAM: percep_buffer → VO → Karte/Blackboard")
    ap.add_argument("--replay", help="Replay-Ordner: Kamera-Daten (fx, fB) und Wahrheit für den Vergleich")
    ap.add_argument("--calib", help="ohne Replay: calibration.json der Kameras (Standard: vision/calibration.json)")
    ap.add_argument("--lockstep", action="store_true", help="nach jedem Bild /slarc_slam_done freigeben")
    ap.add_argument("--pose", choices=("vo", "gt"), default="vo")
    ap.add_argument("--compare", action="store_true", help="zusätzlich GT-Tiefe + VO und Referenz (Replay mit gt_disp)")
    ap.add_argument("--snap-every", type=int, default=10, help="--compare: Vorschaubilder jedes n-te Bild")
    ap.add_argument("--band", help="Hindernishöhe über Boden in m, z. B. 0.1,0.6")
    ap.add_argument("--snapshot-s", type=float, default=5.0)
    ap.add_argument("--out", help="HTML des Viewers bei Ende")
    ap.add_argument("--imu", choices=("icm20948", "keine", "aus"), default="icm20948",
                    help="Replay mit imu.npz: Gyro mit Fehlermodell ICM-20948, ideal (keine) oder aus")
    a = ap.parse_args()
    signal.signal(signal.SIGTERM, _stop)
    signal.signal(signal.SIGINT, _stop)

    replay = None
    if a.replay:
        from slam.replay import Replay
        replay = Replay(a.replay)
        fx, fy, cx, cy, fB, fps = replay.fx, replay.fy, replay.cx, replay.cy, replay.fB, replay.fps
        meta = {"replay": replay.root, "traj": replay.meta.get("traj", replay.meta.get("source", "")), "fps": fps}
    else:
        fx, fy, cx, cy, fB = load_calib(a.calib)
        meta = {"traj": "Kameras", "fps": 15.0}
    cfg = MapConfig()
    if a.band:
        cfg.obst_band = tuple(float(v) for v in a.band.split(","))
    compare = bool(a.compare and replay is not None and replay.has_gt_disp())
    if a.compare and not compare:
        print("[slam] --compare braucht --replay mit gt_disp – nur der Lauf der Perzeption")
    gyro = None
    if replay is not None and a.imu != "aus" and replay.imu() is not None:      # [V1.2]
        from slam.imu import ReplayGyro
        gyro = ReplayGyro(replay, a.imu)
        meta["imu_noise"] = a.imu
    names = ("real",) + (("imu",) if gyro else ()) + (("gt", "ref") if compare else ())
    ses = Session(fx, fy, cx, cy, fB, names, meta, cfg,
                  snap_every=a.snap_every if compare else 0, real_pose=a.pose)
    core = ses.main

    shm = attach(PERCEP_NAME)
    pv = PercepView(shm.buf)
    sem = posix_ipc.Semaphore(PERCEP_READY_SEM)
    done = posix_ipc.Semaphore(SLAM_DONE_SEM) if a.lockstep else None
    snap_dir = os.path.dirname(a.out) if a.out else os.path.dirname(default_out("x"))
    print(f"[slam] bereit (fx {fx:.1f}, fB {fB:.2f}, Pose {a.pose}{', Vergleich mit GT' if compare else ''}"
          f"{', Gyro ' + a.imu if gyro else ''})")
    backend_seen = None
    t_first, t_snap = None, time.monotonic()
    try:
        while RUN:
            try:
                sem.acquire(0.5)
            except (posix_ipc.BusyError, posix_ipc.SignalError):
                continue
            fr = pv.read()
            if fr is not None:
                backend_seen = fr["backend"]
                if t_first is None:
                    t_first = fr["t_ns"]
                t = (fr["t_ns"] - t_first) / 1e9
                gt = replay.gt_rel(fr["kennung"]) if replay is not None else None
                gd = replay.gt_disp(fr["kennung"]) if compare else None
                Rg = gyro.step(fr["kennung"]) if gyro else None
                res = ses.step(fr["kennung"], fr["img"], t, gt, real=(fr["disp"], fr["seg"], fr["dets"]), gt_disp=gd,
                               gyro=Rg)
                v = res["real"]["vo"]
                if core.n % 50 == 0 or not v.ok:
                    e = ""
                    if gt is not None:
                        e = f", Fehler {float(((v.T[:3, 3] - gt[:3, 3]) ** 2).sum()) ** 0.5:.2f} m"
                    if "imu" in res and gt is not None:                 # [V1.2]
                        w = res["imu"]["vo"]
                        e += (f" | Gyro {'ok' if w.ok else 'verloren'}, "
                              f"Fehler {float(((w.T[:3, 3] - gt[:3, 3]) ** 2).sum()) ** 0.5:.2f} m")
                    print(f"[slam] {core.n} Bilder, VO {'ok' if v.ok else 'verloren'}, Inlier {v.inliers}, "
                          f"{v.ms:.0f} ms{e}")
            if done is not None:
                done.release()
            if time.monotonic() - t_snap > a.snapshot_s:
                t_snap = time.monotonic()
                with open(os.path.join(snap_dir, "bb_latest.json"), "w", encoding="utf-8") as f:
                    json.dump(core.mapper.bb.to_dict(), f, ensure_ascii=False)
    finally:
        if core.n:
            be = {v: k for k, v in BACKENDS.items()}.get(backend_seen, "?")
            ses.meta["backend"] = be
            ses.labels["real"] = f"Perzeption ({be})" + (" + GT-Pose" if a.pose == "gt" else "")
            data = ses.finish()
            tag = (os.path.basename(replay.root.rstrip("/")) if replay else "live") + ("_vergleich" if compare else "")
            path = write_html(data, a.out or default_out(tag))
            print(f"[slam] Ende nach {core.n} Bildern: {json.dumps(ses.summary(), ensure_ascii=False)}")
            if data["compare"]:
                print(f"[slam] Karte gegen Referenz: {json.dumps(data['compare'], ensure_ascii=False)}")
            if data["depth_summary"]:
                print(f"[slam] Tiefe gegen GT: {json.dumps(data['depth_summary'], ensure_ascii=False)}")
            print(f"[slam] Viewer: {path}")
        shm.close()
        sem.close()
        if done is not None:
            done.close()


def load_calib(path):
    """fx, fy, cx, cy, fB aus calibration.json (Ausgabe-Projektion P links, 640 × 480; Basis in mm)."""
    p = path or os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "vision", "calibration.json")
    with open(p, encoding="utf-8") as f:
        c = json.load(f)
    try:
        P1 = c["left"]["P"]
        fx, fy, cx, cy = P1[0][0], P1[1][1], P1[0][2], P1[1][2]
        fB = fx * float(c["baseline_mm"]) / 1000.0
    except (KeyError, TypeError, IndexError):
        sys.exit(f"[slam] {p}: left.P oder baseline_mm fehlt – mit --replay starten oder Format prüfen")
    return fx, fy, cx, cy, fB


if __name__ == "__main__":
    main()
