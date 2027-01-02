"""
synth.py — Synthetische Stereo-Szene als Replay-Ordner (Tests ohne TartanGround)   # SIM ONLY
Version 1.1 (02.01.2027)
V1.1: imu.npz mit idealem Gyro (100 Hz, optischer Frame), wie tg_export ihn schreibt.

Ein Raum (Boden, Wände, Decke) mit Kisten, Oberflächen mit glattem Wertrauschen (zwei Oktaven,
keine Aliasing-Kanten), Strahlverfolgung in numpy. Kamera wie nach der Rektifikation: 640 × 480,
fx = 360,6, Hauptpunkt (319,5, 239,5), Basis wählbar. Schreibt linkes/rechtes Bild, exakte Disparität
(gt_disp) und Posen im TartanAir-Format (NED), damit der ganze Weg inklusive Achsenumrechnung geprüft
wird. Kein Ersatz für echte Daten: Textur, Licht und Disparität sind ideal.

    python -m slam.synth --out /tmp/synth_replay [--frames 120] [--height 0.6] [--base 0.25]
"""

from __future__ import annotations

import argparse
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from slam.geometry import R_to_quat  # noqa: E402
from slam.replay import stem, write_meta  # noqa: E402

W, H = 640, 480
FX = 320.0 * 640 / 568
CX, CY = 319.5, 239.5

ROOM = (-1.5, 7.0, -3.0, 3.0, 0.0, 2.6)          # x0 x1 y0 y1 z0 z1 (Welt, Z oben)
BOXES = [(2.0, 2.6, 1.2, 1.9, 0.0, 0.7),           # Kiste links vorn
         (4.2, 5.0, -2.2, -1.4, 0.0, 0.5),         # Kiste rechts
         (5.6, 6.2, 0.6, 1.4, 0.0, 1.1)]           # Schrank hinten links


def _hash2(i: np.ndarray, j: np.ndarray, seed: int) -> np.ndarray:
    h = (i.astype(np.int64) * 73856093) ^ (j.astype(np.int64) * 19349663) ^ (seed * 83492791)
    h = (h ^ (h >> 13)) * 1274126177
    return ((h ^ (h >> 16)) & 0xFFFF).astype(np.float32) / 65535.0


def _noise(u: np.ndarray, v: np.ndarray, cell: float, seed: int) -> np.ndarray:
    """Bilineares Wertrauschen auf einem Gitter der Weite cell (glatt, kein Aliasing)."""
    x, y = u / cell, v / cell
    i, j = np.floor(x), np.floor(y)
    fx, fy = x - i, y - j
    fx, fy = fx * fx * (3 - 2 * fx), fy * fy * (3 - 2 * fy)
    a, b = _hash2(i, j, seed), _hash2(i + 1, j, seed)
    c, d = _hash2(i, j + 1, seed), _hash2(i + 1, j + 1, seed)
    return (a * (1 - fx) + b * fx) * (1 - fy) + (c * (1 - fx) + d * fx) * fy


def _texture(p: np.ndarray, axis: np.ndarray, pid: np.ndarray) -> np.ndarray:
    """Grauwert je Trefferpunkt: Ebenenkoordinaten (die zwei Achsen außer der Normalen)."""
    u = np.where(axis == 0, p[:, 1], p[:, 0])
    v = np.where(axis == 2, p[:, 1], p[:, 2])
    g = 0.55 * _noise(u, v, 0.30, 11 + pid) + 0.45 * _noise(u, v, 0.07, 29 + pid)
    return np.clip(40 + 190 * g, 0, 255)


def render(R_w_o: np.ndarray, c: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Bild (uint8) und Tiefe Z (optisch, m) für eine Kamera mit Lage R_w_o, Ort c (Welt)."""
    vv, uu = np.mgrid[0:H, 0:W].astype(np.float32)
    d_o = np.stack([(uu - CX) / FX, (vv - CY) / FX, np.ones_like(uu)], -1).reshape(-1, 3)
    d = d_o @ R_w_o.T
    n = d.shape[0]
    best = np.full(n, np.inf, np.float32)
    axis = np.zeros(n, np.int8)
    pid = np.zeros(n, np.int64)
    eps = 1e-9
    # Raum von innen: je Achse die Wand in Blickrichtung
    for k in range(3):
        lo, hi = ROOM[2 * k], ROOM[2 * k + 1]
        dk = d[:, k]
        t = np.where(dk > eps, (hi - c[k]) / np.maximum(dk, eps), np.where(dk < -eps, (lo - c[k]) / np.minimum(dk, -eps), np.inf))
        m = (t > 0) & (t < best)
        best[m], axis[m], pid[m] = t[m], k, np.where(dk[m] > 0, 2 * k + 1, 2 * k)
    # Kisten (Slab-Verfahren)
    for bi, (x0, x1, y0, y1, z0, z1) in enumerate(BOXES):
        lo, hi = np.array([x0, y0, z0]), np.array([x1, y1, z1])
        inv = 1.0 / np.where(np.abs(d) < eps, eps, d)
        t0, t1 = (lo - c) * inv, (hi - c) * inv
        tmin, tmax = np.minimum(t0, t1), np.maximum(t0, t1)
        tn, tf = tmin.max(1), tmax.min(1)
        m = (tn <= tf) & (tn > 0) & (tn < best)
        best[m] = tn[m]
        axis[m] = tmin[m].argmax(1)
        pid[m] = 10 + bi
    p = c[None, :] + d * best[:, None]
    img = _texture(p, axis, pid)
    z = (best * d_o[:, 2]).reshape(H, W)
    return img.reshape(H, W).astype(np.uint8), z


def trajectory(n: int, height: float) -> list:
    """(x, y, ψ) je Bild: geradeaus, Linksbogen, kurz geradeaus, Rechtsbogen – 7–9 cm je Bild,
    bleibt im Raum und mit Blick frei (nächste Fläche im Bild ≥ 0,8 m bei 80 Bildern)."""
    pts = []
    x, y, psi = 0.0, 0.0, 0.0
    for k in range(n):
        s = k / max(1, n - 1)
        if s < 0.35:
            v, w = 0.09, 0.0
        elif s < 0.55:
            v, w = 0.07, math.radians(4.5)
        elif s < 0.65:
            v, w = 0.07, 0.0
        else:
            v, w = 0.07, math.radians(-3.5)
        pts.append((x, y, psi))
        x += v * math.cos(psi)
        y += v * math.sin(psi)
        psi += w
    return pts


def R_world_opt(psi: float) -> np.ndarray:
    f = np.array([math.cos(psi), math.sin(psi), 0.0])       # vorn
    r = np.array([math.sin(psi), -math.cos(psi), 0.0])      # rechts
    dn = np.array([0.0, 0.0, -1.0])                          # unten
    return np.stack([r, dn, f], 1)                           # Spalten: x_o, y_o, z_o in Welt


def ned_row(x: float, y: float, z: float, psi: float) -> list:
    """Pose der linken Kamera als TartanAir-Zeile (NED-Welt = REP-Welt mit y, z gespiegelt)."""
    S = np.diag([1.0, -1.0, -1.0])
    xb = np.array([math.cos(psi), math.sin(psi), 0.0])
    yb = np.array([math.sin(psi), -math.cos(psi), 0.0])
    zb = np.array([0.0, 0.0, -1.0])
    R = S @ np.stack([xb, yb, zb], 1)
    q = R_to_quat(R)
    t = S @ np.array([x, y, z])
    return [*t.tolist(), *q]


def make(out: str, frames: int = 120, height: float = 0.6, base: float = 0.25, fps: float = 10.0) -> str:
    import cv2
    out = os.path.abspath(os.path.expanduser(out))
    for sub in ("left", "right", "gt_disp"):
        os.makedirs(os.path.join(out, sub), exist_ok=True)
    fB = FX * base
    ids = []
    traj = trajectory(frames, height)
    with open(os.path.join(out, "poses.txt"), "w", encoding="utf-8") as f:
        f.write("# kennung tx ty tz qx qy qz qw (synthetisch, NED)\n")
        for k, (x, y, psi) in enumerate(traj):
            R = R_world_opt(psi)
            cl = np.array([x, y, height])
            cr = cl + R[:, 0] * base
            il, zl = render(R, cl)
            ir, _ = render(R, cr)
            cv2.imwrite(os.path.join(out, "left", stem(k) + ".png"), il)
            cv2.imwrite(os.path.join(out, "right", stem(k) + ".png"), ir)
            np.save(os.path.join(out, "gt_disp", stem(k) + ".npy"), (fB / np.maximum(zl, 1e-3)).astype(np.float16))
            f.write(f"{k} " + " ".join(f"{v:.6f}" for v in ned_row(x, y, height, psi)) + "\n")
            ids.append(k)
    # [V1.1] Gyro: Linksdrehung (ψ wächst, z oben) = Drehung um −y_optisch (y zeigt nach unten)
    t = np.arange(0, (frames - 1) / fps, 0.01)
    psis = np.array([p[2] for p in traj])
    rate = np.diff(psis) * fps
    gyro = np.zeros((len(t), 3))
    gyro[:, 1] = -rate[np.minimum((t * fps + 1e-9).astype(int), len(rate) - 1)]
    acc = np.tile([0.0, -9.81, 0.0], (len(t), 1))
    np.savez(os.path.join(out, "imu.npz"), t=t, gyro=gyro, acc=acc, frame_id=np.array(ids, np.int64),
             frame_t=np.array(ids, float) / fps)
    write_meta(out, ids, FX, FX, CX, CY, fB, fps, source="synth.py", baseline_m=base, cam_height_m=height,
               boxes=BOXES, room=ROOM)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="Synthetische Stereo-Szene als Replay-Ordner")
    ap.add_argument("--out", required=True)
    ap.add_argument("--frames", type=int, default=120)
    ap.add_argument("--height", type=float, default=0.6, help="Kamerahöhe in m (TartanGround 0,5–1,5; SLARC 0,175)")
    ap.add_argument("--base", type=float, default=0.25, help="Stereobasis in m (TartanGround 0,25; SLARC 0,065)")
    a = ap.parse_args()
    print("→", make(a.out, a.frames, a.height, a.base))


if __name__ == "__main__":
    main()
