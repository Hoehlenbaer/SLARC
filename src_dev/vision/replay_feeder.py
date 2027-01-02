"""
replay_feeder.py — Replay-Ordner statt Kameras in die Perzeption speisen (Hook nach der GPU-Rektifikation)
Version 1.0 (02.01.2027)          venv: vision (cv2, numpy, posix_ipc)        # SIM ONLY

Ersetzt vision_main.py (Kameras + Rektifikation): Die Bildpaare eines Replay-Ordners (slam/replay.py,
erzeugt mit slam/tg_export.py aus TartanGround) liegen schon rektifiziert als 640 × 480 Grau vor. Der
Feeder schreibt sie genau dorthin, wo vision_processor.py 1.6 seine Ergebnisse ablegt (out_l_buffer,
out_r_buffer), setzt ts_buffer und gibt /slarc_ai_ready frei – für ai_worker.py sieht das aus wie die
echte Kette. Zusätzlich steht die Bildnummer der Quelle in replay_id_buffer (für GT-Backend und Vergleich).

Start über den Launcher (legt Shared Memory und Semaphoren an):
    python3 src_dev/launch_all.py --replay ~/replay/hospital_p0 [--backend hef|gt] [--lockstep] [--no-llm]
Einzeln (Shared Memory muss schon existieren):
    python vision/replay_feeder.py /slarc_ai_ready --replay DIR [--fps 10] [--lockstep] [--loop]

--lockstep: nach jedem Bild warten, bis slam_main fertig ist (/slarc_slam_done). Dann geht kein Bild
verloren und das Ergebnis hängt nicht von der Rechenzeit ab (für Auswertungen). Ohne: feste Bildrate,
wie bei echten Kameras; ist die Perzeption langsamer, überschreibt das nächste Bild das vorige.
"""

from __future__ import annotations

import argparse
import os
import signal
import sys
import time

import numpy as np
import posix_ipc

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from slam.replay import Replay  # noqa: E402
from slam.shm_layout import H, REPLAY_ID_NAME, SLAM_DONE_SEM, W, attach  # noqa: E402

RUN = True


def _stop(*_):
    global RUN
    RUN = False


def main() -> None:
    ap = argparse.ArgumentParser(description="Replay-Ordner in out_l/out_r_buffer speisen")
    ap.add_argument("ai_sem", nargs="?", default="/slarc_ai_ready")
    ap.add_argument("--replay", required=True)
    ap.add_argument("--fps", type=float, default=0.0, help="0 = Bildrate aus meta.json")
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--count", type=int, default=0)
    ap.add_argument("--lockstep", action="store_true")
    ap.add_argument("--loop", action="store_true", help="am Ende von vorn")
    ap.add_argument("--wait-s", type=float, default=30.0, help="Lockstep: so lange auf slam_main warten")
    a = ap.parse_args()
    signal.signal(signal.SIGTERM, _stop)
    signal.signal(signal.SIGINT, _stop)

    r = Replay(a.replay)
    frames = r.frames[a.start:a.start + a.count] if a.count else r.frames[a.start:]
    fps = a.fps or r.fps
    shm_l = attach("out_l_buffer")
    shm_r = attach("out_r_buffer")
    shm_ts = attach("ts_buffer")
    out_l = np.ndarray((H, W), np.uint8, shm_l.buf)
    out_r = np.ndarray((H, W), np.uint8, shm_r.buf)
    ts = np.ndarray((2,), np.int64, shm_ts.buf)
    try:
        shm_id = attach(REPLAY_ID_NAME)
        rid = np.ndarray((1,), np.int64, shm_id.buf)
    except FileNotFoundError:
        shm_id, rid = None, None
        print("[feeder] replay_id_buffer fehlt (Launcher ohne --replay?): GT-Backend und Vergleich ohne Kennung")
    ai_sem = posix_ipc.Semaphore(a.ai_sem)
    done_sem = posix_ipc.Semaphore(SLAM_DONE_SEM) if a.lockstep else None
    print(f"[feeder] {len(frames)} Bildpaare aus {r.root}, {fps:g} Hz{' , Gleichschritt' if a.lockstep else ''}")

    n, t0 = 0, time.monotonic()
    try:
        while RUN:
            for i, fid in enumerate(frames):
                if not RUN:
                    break
                l, rr = r.load_pair(fid)
                if not a.lockstep:                          # feste Bildrate wie Kameras
                    dt = t0 + n / fps - time.monotonic()
                    if dt > 0:
                        time.sleep(dt)
                out_l[:] = l
                out_r[:] = rr
                t_ns = int(round(n * 1e9 / fps))
                ts[0] = ts[1] = t_ns
                if rid is not None:
                    rid[0] = fid
                ai_sem.release()
                n += 1
                if done_sem is not None:
                    try:
                        done_sem.acquire(a.wait_s)
                    except posix_ipc.SignalError:
                        break
                    except posix_ipc.BusyError:
                        print(f"[feeder] slam_main hat {a.wait_s:g} s nicht geantwortet (Bild {fid}), weiter")
                if n % 100 == 0:
                    print(f"[feeder] {n} Bilder, {n / (time.monotonic() - t0):.1f} Hz")
            if not a.loop:
                break
    finally:
        print(f"[feeder] Ende nach {n} Bildern")
        for s in (shm_l, shm_r, shm_ts, shm_id):
            if s is not None:
                s.close()
        ai_sem.close()
        if done_sem is not None:
            done_sem.close()
        # Nach dem letzten Bild weiterlaufen, bis der Launcher beendet (sonst meldet er einen Absturz)
        while RUN and not a.loop:
            time.sleep(0.5)


if __name__ == "__main__":
    main()
