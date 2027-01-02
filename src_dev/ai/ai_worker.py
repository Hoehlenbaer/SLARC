"""
ai_worker.py — Perzeption auf dem Pi: rektifizierte Bildpaare → Disparität, Seg, Detektionen
Version 1.1 (02.01.2027)          venv: ai (hailo_platform, numpy, cv2, posix_ipc)
V1.1: Zuordnung der HEF-Eingänge aus hexapod_v5_<teil>_inputs.json neben der HEF laden (wie main() in
      benchmark_hailo_V6 6.7). Ohne das brach V5.4A ab: Detection-Eingang input_layer6 (disp_s4) fehlt in der
      festen Tabelle (Pi, 02.01.2027).

Liest out_l_buffer / out_r_buffer (640 × 480 Grau, vision_processor.py 1.6 oder vision/replay_feeder.py),
sobald /slarc_ai_ready freigegeben wird, rechnet die Perzeption und legt das Ergebnis in percep_buffer
(Aufbau in slam/shm_layout.py), dann /slarc_percep_ready für slam_main.py.

Backends:
    hef   FusedHexapodModel V5.4A auf dem Hailo-8: Pipeline3HEF aus hefs/benchmark_hailo_V6.py (uint8:scheduler,
          LUT f32 – Entscheidung 06.12.2026), Disparität aus disp_full (sonst disp_s4 × 4 hochskaliert),
          Seg = argmax der 6 Klassen, Detektionen über det_decode.py ('train', NMS klassenunabhängig).
    gt    Disparität der Wahrheit aus dem Replay-Ordner (gt_disp), keine Seg, keine Detektionen.  # SIM ONLY
          Prüft die Kette ohne Hailo und liefert die Obergrenze für die VO.
    none  nur Bild weiterreichen (Disparität 0), zum Prüfen der Verdrahtung.

Aufruf (normal über launch_all.py, --backend/--hef-dir werden durchgereicht):
    python ai/ai_worker.py /slarc_ai_ready --backend hef --hef-dir ~/hefs_V5.4A [--dump DIR]
--dump DIR: je Bild eine .npz (disp float16, seg, dets) für slam/run_offline.py --percep-dir.

Ältere Bilder werden übersprungen: Stehen beim Aufwachen mehrere Freigaben an, zählt nur das neueste Bild
(wie bei echten Kameras – lieber aktuell als vollständig). Im Gleichschritt (Replay --lockstep) kommt das
nicht vor.
"""

from __future__ import annotations

import argparse
import os
import signal
import sys
import time

import numpy as np
import posix_ipc

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
from slam.shm_layout import (BACKENDS, H, PERCEP_NAME, PERCEP_READY_SEM, REPLAY_ID_NAME, SEG_H, SEG_W, W,  # noqa: E402
                             PercepView, attach)

RUN = True


def _stop(*_):
    global RUN
    RUN = False


# ============================================================================ Backends
class GTBackend:
    """Disparität aus dem Replay-Ordner (Wahrheit)."""  # SIM ONLY

    def __init__(self, replay_dir: str):
        from slam.replay import Replay
        self.r = Replay(replay_dir)
        if not self.r.has_gt_disp():
            sys.exit(f"[ai] Backend gt: {replay_dir} hat keine gt_disp (Export ohne --no-gt)")

    def run(self, img_l, img_r, kennung):
        d = self.r.gt_disp(kennung)
        if d is None:
            d = np.zeros((H, W), np.float32)
        return d, None, None

    def close(self):
        pass


class NoneBackend:
    def run(self, img_l, img_r, kennung):
        return np.zeros((H, W), np.float32), None, None

    def close(self):
        pass


class HEFBackend:
    """V5.4A auf dem Hailo über Pipeline3HEF (hefs/benchmark_hailo_V6.py)."""

    def __init__(self, hef_dir: str, conf: float):
        sys.path.insert(0, os.path.join(HERE, "hefs"))
        sys.path.insert(0, HERE)
        import benchmark_hailo_V6 as B            # noqa: E402  (importiert hailo_platform)
        import det_decode
        self.B, self.det_decode, self.conf = B, det_decode, conf
        import hef_layout
        hef_dir = os.path.expanduser(hef_dir)
        hefs = {k: B.HEF(os.path.join(hef_dir, n)) for k, n in B.HEF_NAMES.items()}
        for stage, part in (("geo", "geometry"), ("det", "detection")):          # [V1.1]
            p = os.path.join(hef_dir, B.HEF_NAMES[part])
            B.INPUT_TABLES[stage] = hef_layout.load_input_table(part, p)
            src = "Datei" if os.path.exists(hef_layout.inputs_json_path(p, part)) else "feste Tabelle"
            print(f"[ai] Eingänge {part} ({src}): {sorted(B.INPUT_TABLES[stage])}")
        self.vdev = B.VDevice(B.make_vdevice_params("scheduler"))
        self.pipe = B.Pipeline3HEF(self.vdev, hefs, "uint8", "scheduler", verbose=True, lut_variant="f32")
        self.pipe.__enter__()
        self.warned = False

    def run(self, img_l, img_r, kennung):
        out, t = self.pipe.run(img_l.reshape(1, H, W, 1), img_r.reshape(1, H, W, 1))
        disp, seg, det = None, None, {}
        for k, v in out.items():
            a = np.asarray(v)
            a = a[0] if a.ndim == 4 else a
            if k.startswith("geo/") and a.shape == (H, W, 1):
                disp = a[..., 0].astype(np.float32)
            elif k.startswith("det/") and a.shape == (SEG_H, SEG_W, 6):
                seg = a.argmax(-1).astype(np.uint8)
            elif k.startswith("det/"):
                det[k] = v
        if disp is None:                          # HEF ohne convex_up: disp_s4 (s4-px) × 4, hochskaliert
            import cv2
            s4 = [np.asarray(v) for k, v in out.items() if k.startswith("geo/") and np.asarray(v).shape[-3:] == (120, 160, 1)]
            if not self.warned:
                print("[ai] kein disp_full in der Geometry-HEF – nehme disp_s4 × 4 (gröber)")
                self.warned = True
            a = s4[0].reshape(120, 160).astype(np.float32) * 4.0 if s4 else np.zeros((120, 160), np.float32)
            disp = cv2.resize(a, (W, H), interpolation=cv2.INTER_LINEAR)
        b, s, c = self.det_decode.decode(det, variant="train", conf_thr=self.conf)
        dets = np.concatenate([b, s[:, None], c[:, None]], 1).astype(np.float32) if len(s) else None
        return np.maximum(disp, 0), seg, dets

    def close(self):
        self.pipe.__exit__(None, None, None)
        try:
            self.vdev.release()
        except Exception as e:                    # ältere pyhailort ohne release()
            print(f"[ai] VDevice.release: {e}")


# ============================================================================ Schleife
def main() -> None:
    ap = argparse.ArgumentParser(description="Perzeption: out_l/out_r → percep_buffer")
    ap.add_argument("ai_sem", nargs="?", default="/slarc_ai_ready")
    ap.add_argument("--backend", choices=("hef", "gt", "none"), default="hef")
    ap.add_argument("--hef-dir", default=os.environ.get("SLARC_HEF_DIR", "~/hefs_V5.4A"))
    ap.add_argument("--replay", help="Replay-Ordner (Backend gt)")
    ap.add_argument("--conf", type=float, default=0.30, help="Score-Schwelle der Detektion")
    ap.add_argument("--dump", help="Ordner: Ergebnisse je Bild als .npz")
    a = ap.parse_args()
    signal.signal(signal.SIGTERM, _stop)
    signal.signal(signal.SIGINT, _stop)

    if a.backend == "gt":
        if not a.replay:
            sys.exit("[ai] Backend gt braucht --replay")
        be = GTBackend(a.replay)
    elif a.backend == "none":
        be = NoneBackend()
    else:
        be = HEFBackend(a.hef_dir, a.conf)
    code = BACKENDS[a.backend]

    shm_l = attach("out_l_buffer")
    shm_r = attach("out_r_buffer")
    shm_ts = attach("ts_buffer")
    shm_p = attach(PERCEP_NAME)
    in_l = np.ndarray((H, W), np.uint8, shm_l.buf)
    in_r = np.ndarray((H, W), np.uint8, shm_r.buf)
    ts = np.ndarray((2,), np.int64, shm_ts.buf)
    try:
        shm_id = attach(REPLAY_ID_NAME)
        rid = np.ndarray((1,), np.int64, shm_id.buf)
    except FileNotFoundError:
        shm_id, rid = None, None
    pv = PercepView(shm_p.buf)
    ai_sem = posix_ipc.Semaphore(a.ai_sem)
    out_sem = posix_ipc.Semaphore(PERCEP_READY_SEM)
    if a.dump:
        os.makedirs(os.path.expanduser(a.dump), exist_ok=True)
    print(f"[ai] bereit, Backend {a.backend}")

    n, skipped, t_sum, t0 = 0, 0, 0.0, time.monotonic()
    try:
        while RUN:
            try:
                ai_sem.acquire(0.5)
            except (posix_ipc.BusyError, posix_ipc.SignalError):
                continue
            while True:                                  # aufgelaufene Freigaben: nur das neueste Bild
                try:
                    ai_sem.acquire(0)
                    skipped += 1
                except posix_ipc.BusyError:
                    break
            l, r = in_l.copy(), in_r.copy()              # sofort kopieren, die Quelle schreibt weiter
            kennung = int(rid[0]) if rid is not None else int(ts[0])
            t_ns = int(ts[0])
            t1 = time.perf_counter()
            disp, seg, dets = be.run(l, r, kennung)
            dt = time.perf_counter() - t1
            pv.write(kennung, t_ns, l, disp.astype(np.float16), seg, dets, code, int(dt * 1e6))
            out_sem.release()
            if a.dump:
                from slam.replay import stem
                np.savez_compressed(os.path.join(os.path.expanduser(a.dump), stem(kennung) + ".npz"),
                                    disp=disp.astype(np.float16),
                                    seg=seg if seg is not None else np.full((SEG_H, SEG_W), 255, np.uint8),
                                    dets=dets if dets is not None else np.zeros((0, 6), np.float32))
            n += 1
            t_sum += dt
            if n % 50 == 0:
                el = time.monotonic() - t0
                print(f"[ai] {n} Bilder, {n / el:.1f} Hz, Rechnen {t_sum / n * 1000:.1f} ms je Bild, übersprungen {skipped}")
    finally:
        be.close()
        for s in (shm_l, shm_r, shm_ts, shm_p, shm_id):
            if s is not None:
                s.close()
        ai_sem.close()
        out_sem.close()
        print(f"[ai] Ende nach {n} Bildern")


if __name__ == "__main__":
    main()
