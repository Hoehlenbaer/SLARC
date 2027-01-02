# slam/shm_layout.py
# Version 1.0 (02.01.2027) – Shared Memory zwischen ai_worker (Perzeption) und slam_main.  # PORTABLE
#
# Kette auf dem Pi (launch_all.py legt alles an und räumt auf):
#   vision (Kameras + GPU-Rektifikation) oder vision/replay_feeder.py (Replay-Ordner)
#       schreibt out_l_buffer / out_r_buffer (640 × 480 Grau) und ts_buffer, gibt /slarc_ai_ready frei
#   ai/ai_worker.py   rechnet die Perzeption, schreibt percep_buffer, gibt /slarc_percep_ready frei
#   slam/slam_main.py liest percep_buffer: Stereo-VO, Karte, Blackboard
#   nur Replay im Gleichschritt: slam_main gibt /slarc_slam_done frei, der Feeder wartet darauf
#
# percep_buffer (ein Block, Seqlock: seq ungerade = wird gerade geschrieben):
#   Kopf int64[8]   seq, kennung, t_ns, n_det, backend, infer_us, flags, frei
#   img   uint8     480 × 640   linkes Bild, zu dem die Ergebnisse gehören (für die VO)
#   disp  float16   480 × 640   Disparität, Vollbild-px (0 = ungültig)
#   seg   uint8     120 × 160   Klasse je Zelle (SEG_NAMES in mapper.py), 255 = keine Seg
#   dets  float32   64 × 6      x1 y1 x2 y2 score klasse (Pixel 640 × 480), gültig sind n_det Zeilen
# kennung: im Replay die Bildnummer der Quelle (replay_id_buffer), sonst der Zeitstempel der Kamera.

from __future__ import annotations

import time

try:                       # der Launcher (venv slarc_base, ohne numpy) braucht nur die Konstanten
    import numpy as np
except ImportError:        # pragma: no cover
    np = None

H, W = 480, 640
SEG_H, SEG_W = 120, 160
MAX_DET = 64

PERCEP_NAME = "percep_buffer"
REPLAY_ID_NAME = "replay_id_buffer"          # int64[1], nur im Replay
AI_READY_SEM = "/slarc_ai_ready"             # wie launch_all.py
PERCEP_READY_SEM = "/slarc_percep_ready"
SLAM_DONE_SEM = "/slarc_slam_done"

BACKENDS = {"none": 0, "gt": 1, "hef": 2, "onnx": 3}

_HDR = 8 * 8
_OFF_IMG = _HDR
_OFF_DISP = _OFF_IMG + H * W
_OFF_SEG = _OFF_DISP + H * W * 2
_OFF_DET = _OFF_SEG + SEG_H * SEG_W
PERCEP_SIZE = _OFF_DET + MAX_DET * 6 * 4
REPLAY_ID_SIZE = 8


def attach(name: str):
    """Vorhandenen Block öffnen, ohne ihn beim Prozessende zu löschen.
    Bis Python 3.12 meldet SharedMemory(name) auch angehängte Blöcke beim resource_tracker an, der sie
    beim Ende des Prozesses entfernt – stürzt ein Teilprozess ab, wären die Puffer für alle weg.
    Anlegen und Löschen macht allein launch_all.py."""
    from multiprocessing import shared_memory
    try:
        return shared_memory.SharedMemory(name=name, track=False)          # ab Python 3.13
    except TypeError:
        shm = shared_memory.SharedMemory(name=name)
        try:
            from multiprocessing import resource_tracker
            resource_tracker.unregister(shm._name, "shared_memory")
        except Exception:
            pass
        return shm


class PercepView:
    """numpy-Sichten auf den Block (keine Kopien)."""

    def __init__(self, buf):
        self.hdr = np.ndarray((8,), np.int64, buf, 0)
        self.img = np.ndarray((H, W), np.uint8, buf, _OFF_IMG)
        self.disp = np.ndarray((H, W), np.float16, buf, _OFF_DISP)
        self.seg = np.ndarray((SEG_H, SEG_W), np.uint8, buf, _OFF_SEG)
        self.dets = np.ndarray((MAX_DET, 6), np.float32, buf, _OFF_DET)

    def write(self, kennung: int, t_ns: int, img: np.ndarray, disp: np.ndarray, seg, dets, backend: int,
              infer_us: int) -> None:
        h = self.hdr
        h[0] += 1                                  # ungerade: Schreiben läuft
        h[1], h[2] = kennung, t_ns
        self.img[:] = img
        self.disp[:] = disp
        if seg is None:
            self.seg[:] = 255
        else:
            self.seg[:] = seg
        n = 0 if dets is None else min(len(dets), MAX_DET)
        if n:
            self.dets[:n] = dets[:n]
        h[3], h[4], h[5] = n, backend, infer_us
        h[0] += 1                                  # gerade: fertig

    def read(self, timeout_s: float = 0.5):
        """Kopie eines vollständigen Stands (wartet kurz, falls gerade geschrieben wird)."""
        t_end = time.monotonic() + timeout_s
        while True:
            s1 = int(self.hdr[0])
            if s1 % 2 == 0:
                hdr = self.hdr.copy()
                img, disp, seg = self.img.copy(), self.disp.astype(np.float32), self.seg.copy()
                dets = self.dets[:int(hdr[3])].copy()
                if int(self.hdr[0]) == s1:
                    return {"seq": s1, "kennung": int(hdr[1]), "t_ns": int(hdr[2]), "backend": int(hdr[4]),
                            "infer_us": int(hdr[5]), "img": img, "disp": disp,
                            "seg": None if (seg == 255).all() else seg, "dets": dets}
            if time.monotonic() > t_end:
                return None
            time.sleep(0.0005)
