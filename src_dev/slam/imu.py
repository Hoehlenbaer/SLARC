# slam/imu.py
# Version 1.0 (02.01.2027) – Gyro zwischen zwei Bildern integrieren, Fehlermodell ICM-20948.
#
# Die VO nimmt die Drehung aus dem Gyro als Startwert für PnP und hält sie, wenn die VO verloren ist.
# Die Beschleunigung wird (noch) nicht benutzt: TartanGround leitet sie aus den Posen ab (omni: horizontal
# Median 3 m/s², Spitzen 46 m/s², Roll/Pitch immer 0), für Lage oder Weg taugt sie dort nicht.
#
# Frame: optischer Frame der linken Kamera (x rechts, y unten, z vorn). Auf SLARC sitzt der ICM-20948
# auf dem Kamerahalter; die Drehung IMU → Kamera kommt später aus Kalibr (Hardware_Interfaces §6).
#
# Teil                         Roboter
# integrate()                  # PORTABLE  (reine Rechnung auf Gyro-Werten)
# ImuNoise, ReplayGyro         # SIM ONLY  (Fehler auf ideale Daten, Replay lesen)

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np


def so3_exp(w: np.ndarray) -> np.ndarray:
    """Drehvektor (rad) → Drehmatrix (Rodrigues)."""
    th = float(np.linalg.norm(w))
    if th < 1e-12:
        return np.eye(3)
    k = w / th
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(th) * K + (1 - np.cos(th)) * K @ K


def integrate(t: np.ndarray, w: np.ndarray, t0: float, t1: float) -> np.ndarray:  # PORTABLE
    """R_prev_cur aus Gyro-Werten (rad/s, Körper = Kamera) zwischen t0 und t1. Stückweise konstant,
    Teilintervalle an den Rändern anteilig. w[i] gilt von t[i] bis t[i+1]."""
    R = np.eye(3)
    if t1 <= t0 or len(t) == 0:
        return R
    i = max(0, int(np.searchsorted(t, t0, side="right")) - 1)
    while i < len(t) and t[i] < t1:
        a = max(t0, t[i])
        b = min(t1, t[i + 1] if i + 1 < len(t) else t1)
        if b > a:
            R = R @ so3_exp(w[i] * (b - a))
        i += 1
    return R


@dataclass
class ImuNoise:  # SIM ONLY
    """Fehler des ICM-20948 auf ideale Gyro-Werte.
    Rauschdichte 0,015 °/s/√Hz laut Datenblatt (typ.). Nullpunkt: Datenblatt ±5 °/s ungeeicht; hier der
    Rest nach der Ruhe-Eichung beim Start, angenommen 0,05 °/s je Achse (nicht gemessen). Bias-Drift als
    Random Walk 0,002 °/s/√s (Annahme, später aus Allan-Varianz am echten Sensor)."""
    noise_dps_rthz: float = 0.015
    bias_dps: float = 0.05
    walk_dps_rts: float = 0.002
    seed: int = 0

    def apply(self, t: np.ndarray, w: np.ndarray) -> np.ndarray:
        rng = np.random.default_rng(self.seed)
        dt = float(np.median(np.diff(t))) if len(t) > 1 else 0.01
        d2r = np.pi / 180
        white = rng.normal(0, self.noise_dps_rthz / np.sqrt(dt) * d2r, w.shape)
        b0 = rng.normal(0, self.bias_dps * d2r, 3)
        walk = np.cumsum(rng.normal(0, self.walk_dps_rts * np.sqrt(dt) * d2r, w.shape), 0)
        return w + white + b0 + walk


NOISE = {"keine": None, "icm20948": ImuNoise()}


class ReplayGyro:  # SIM ONLY
    """Gyro eines Replay-Ordners (imu.npz von tg_export) mit optionalem Fehlermodell."""

    def __init__(self, replay, noise: str = "icm20948"):
        d = replay.imu()
        if d is None:
            raise FileNotFoundError(f"kein imu.npz in {replay.root}")
        self.t = d["t"]
        self.w = d["gyro"] if NOISE[noise] is None else NOISE[noise].apply(d["t"], d["gyro"])
        self.frame_t = replay.frame_time
        self.noise = noise
        self._prev: Optional[float] = None

    def step(self, fid: int) -> Optional[np.ndarray]:
        """R_prev_cur seit dem letzten Aufruf; beim ersten Bild None."""
        t1 = self.frame_t(fid)
        if t1 is None:
            return None
        t0, self._prev = self._prev, t1
        return None if t0 is None else integrate(self.t, self.w, t0, t1)
