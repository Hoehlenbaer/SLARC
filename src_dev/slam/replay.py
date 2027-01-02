# slam/replay.py
# Version 1.1 (02.01.2027) – Replay-Ordner lesen (Bildpaare + Ground Truth einer Trajektorie).
# V1.1: imu.npz (Gyro/Beschleunigung, optischer Frame) und Aufnahmezeit je Bild.
#
# Ein Replay-Ordner ersetzt beim Testen Kameras und Rektifikation: Die Bilder liegen schon so vor,
# wie sie nach der GPU-Rektifikation im Shared Memory stehen (640 × 480, Grau). Erzeugt mit
# tg_export.py (TartanGround, WSL) oder synth.py (synthetische Szene für Tests).
#
#   meta.json          format "slarc-replay 1", fx, fy, cx, cy, fB (fx·Basis), fps, frames [Kennungen]
#   left/NNNNNN.png    linkes Bild, Grau 640 × 480 (NNNNNN = Kennung, 6 Stellen)
#   right/NNNNNN.png   rechtes Bild
#   gt_disp/NNNNNN.npy Disparität der Wahrheit, float16, Vollbild-px (optional; Backend "gt")
#   poses.txt          je Zeile "kennung tx ty tz qx qy qz qw", linke Kamera, NED wie TartanAir (optional)
#   imu.npz            [V1.1] t (s), gyro (rad/s), acc (m/s², spezifische Kraft mit Schwerkraft), beide im
#                      optischen Frame der linken Kamera; frame_id/frame_t = Aufnahmezeit je Kennung (optional)
#
# Kennung = Bildnummer der Quelle; der Feeder schreibt sie in ts_buffer[0], damit ai_worker
# (Backend gt) und slam_main (Vergleich mit GT) dasselbe Bild finden.  # SIM ONLY

from __future__ import annotations

import json
import os
from typing import Optional

import numpy as np

from .geometry import ned_pose_to_T, relative_to_first

FORMAT = "slarc-replay 1"


def stem(fid: int) -> str:
    return f"{int(fid):06d}"


class Replay:
    def __init__(self, root: str):
        self.root = os.path.abspath(os.path.expanduser(root))
        p = os.path.join(self.root, "meta.json")
        if not os.path.exists(p):
            raise FileNotFoundError(f"kein Replay-Ordner (meta.json fehlt): {self.root}")
        with open(p, encoding="utf-8") as f:
            self.meta = json.load(f)
        if self.meta.get("format") != FORMAT:
            raise ValueError(f"unbekanntes Format {self.meta.get('format')!r} in {p}")
        self.frames: list[int] = [int(k) for k in self.meta["frames"]]
        self.fx = float(self.meta["fx"])
        self.fy = float(self.meta.get("fy", self.fx))
        self.cx = float(self.meta["cx"])
        self.cy = float(self.meta["cy"])
        self.fB = float(self.meta["fB"])
        self.fps = float(self.meta.get("fps", 10.0))
        self._poses = self._read_poses()
        self._rel: Optional[dict] = None

    # ---------------------------------------------------------------- Bilder
    def path(self, sub: str, fid: int, ext: str) -> str:
        return os.path.join(self.root, sub, stem(fid) + ext)

    def load_pair(self, fid: int) -> tuple[np.ndarray, np.ndarray]:
        import cv2
        l = cv2.imread(self.path("left", fid, ".png"), cv2.IMREAD_GRAYSCALE)
        r = cv2.imread(self.path("right", fid, ".png"), cv2.IMREAD_GRAYSCALE)
        if l is None or r is None:
            raise FileNotFoundError(f"Bildpaar {stem(fid)} fehlt in {self.root}")
        return l, r

    def has_gt_disp(self) -> bool:
        return os.path.isdir(os.path.join(self.root, "gt_disp"))

    def gt_disp(self, fid: int) -> Optional[np.ndarray]:
        p = self.path("gt_disp", fid, ".npy")
        return np.load(p).astype(np.float32) if os.path.exists(p) else None

    # ---------------------------------------------------------------- Posen  # SIM ONLY
    def _read_poses(self) -> dict:
        p = os.path.join(self.root, "poses.txt")
        if not os.path.exists(p):
            return {}
        out = {}
        with open(p, encoding="utf-8") as f:
            for line in f:
                v = line.split()
                if len(v) >= 8 and not line.startswith("#"):
                    out[int(v[0])] = ned_pose_to_T(v[1:8])
        return out

    def imu(self) -> Optional[dict]:
        """[V1.1] Inhalt von imu.npz oder None."""
        p = os.path.join(self.root, "imu.npz")
        if not os.path.exists(p):
            return None
        if getattr(self, "_imu", None) is None:
            with np.load(p) as z:
                self._imu = {k: z[k] for k in z.files}
            self._ft = dict(zip(self._imu["frame_id"].tolist(), self._imu["frame_t"].tolist()))
        return self._imu

    def frame_time(self, fid: int) -> Optional[float]:
        """[V1.1] Aufnahmezeit (s) eines Bildes aus imu.npz, sonst aus der Bildrate."""
        if self.imu() is not None:
            return self._ft.get(int(fid))
        return self.frames.index(int(fid)) / self.fps if int(fid) in self.frames else None

    def has_poses(self) -> bool:
        return bool(self._poses)

    def gt_rel(self, fid: int) -> Optional[np.ndarray]:
        """GT-Pose der linken Kamera relativ zur ersten Aufnahme des Replays, optischer Frame (T_c0_ci)."""
        if not self._poses:
            return None
        if self._rel is None:
            ids = [k for k in self.frames if k in self._poses]
            rel = relative_to_first([self._poses[k] for k in ids])
            self._rel = dict(zip(ids, rel))
        return self._rel.get(int(fid))


def write_meta(root: str, frames: list, fx: float, fy: float, cx: float, cy: float, fB: float,
               fps: float, **extra) -> None:
    meta = {"format": FORMAT, "frames": [int(k) for k in frames], "fx": fx, "fy": fy, "cx": cx, "cy": cy,
            "fB": fB, "fps": fps, "width": 640, "height": 480, **extra}
    with open(os.path.join(root, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=1, ensure_ascii=False)
