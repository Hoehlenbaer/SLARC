"""
normals_plane.py — Normalen aus disp_full per lokaler Ebenenanpassung (CPU, nur numpy + OpenCV, für den Pi)

Version 1.0 (17.12.2026)          Environment: beliebig mit numpy und cv2 (Pi: venv des ai_worker)

Gleiche Rechnung wie plane_normals in normals_from_disp.py (dort torch, zur Auswertung):
    d = α·u + β·v + γ im Fenster k×k auf dem s4-Raster (gewichtete kleinste Quadrate, Boxfilter-Summen),
    n ∝ (α·fx, β·fy, d − α·(u − cx) − β·(v − cy)), u, v, α, β in Vollbild-px.
Konvention wie depth_to_normals_np im Tuning: Boden ny > 0, zur Kamera nz > 0.
Gewicht 0 links vom Rand, an dem das rechte Bild nichts mehr sieht (u − d < 0), und für d ≤ 0.

Zeitmessung (Pi: eine A76-Kern-Messung, OpenCV auf 1 Thread):
    python normals_plane.py --bench
"""

import argparse
import time

import cv2
import numpy as np


class PlaneNormals:
    """Für feste Bildgröße vorbereitet; __call__(disp_full) → (normals (h,w,3) float32, ok (h,w) bool, d_fit)."""

    def __init__(self, W=640, H=480, fx=360.6, fy=None, cx=None, cy=None, k=9, min_fill=0.6, dtype=np.float64):
        self.W, self.H, self.k, self.dt = W, H, k, dtype
        self.w, self.h = W // 4, H // 4
        self.fx, self.fy = fx, fy or fx
        self.cx, self.cy = cx if cx is not None else W / 2.0, cy if cy is not None else H / 2.0
        self.min_w = min_fill * k * k
        x = np.arange(k, dtype=dtype) - k // 2
        self.k1, self.kr, self.kq = np.ones(k, dtype), x.copy(), x * x
        # sepFilter2D korreliert: Ergebnis(p) = Σ kern[i]·w(p + i − k//2) → Kern x liefert direkt Σ x·w
        self.uf = (np.arange(self.w, dtype=dtype) * 4 + 1.5)[None, :]      # Mitte des 4×4-Blocks, Vollbild-px
        self.vf = (np.arange(self.h, dtype=dtype) * 4 + 1.5)[:, None]

    def sep(self, x, kx, ky):
        return cv2.sepFilter2D(x, -1, kx, ky, borderType=cv2.BORDER_CONSTANT)

    def __call__(self, disp_full):
        d = cv2.resize(disp_full, (self.w, self.h), interpolation=cv2.INTER_AREA).astype(self.dt)
        wt = ((d > 0) & (self.uf - d >= 0)).astype(self.dt)
        wd = wt * d
        o, r, q = self.k1, self.kr, self.kq                               # 1, x, x² über das Fenster (lokal)
        # Momente in lokalen Koordinaten (x, y relativ zur Fenstermitte, s4-px) – keine Auslöschung in float32
        Sw, Sx, Sy = self.sep(wt, o, o), self.sep(wt, r, o), self.sep(wt, o, r)
        Sxx, Sxy, Syy = self.sep(wt, q, o), self.sep(wt, r, r), self.sep(wt, o, q)
        Sd, Sxd, Syd = self.sep(wd, o, o), self.sep(wd, r, o), self.sep(wd, o, r)
        # 3×3 [[Sxx Sxy Sx] [Sxy Syy Sy] [Sx Sy Sw]]·[α β γ] = [Sxd Syd Sd], symmetrisch, Cramer
        c00 = Syy * Sw - Sy * Sy
        c01 = Sy * Sx - Sxy * Sw
        c02 = Sxy * Sy - Syy * Sx
        c11 = Sxx * Sw - Sx * Sx
        c12 = Sxy * Sx - Sxx * Sy
        c22 = Sxx * Syy - Sxy * Sxy
        det = Sxx * c00 + Sxy * c01 + Sx * c02
        ok = (Sw >= self.min_w) & (np.abs(det) > 1e-6)
        inv = np.where(ok, 1.0 / np.where(ok, det, 1.0), 0.0)
        a4 = (c00 * Sxd + c01 * Syd + c02 * Sd) * inv
        b4 = (c01 * Sxd + c11 * Syd + c12 * Sd) * inv
        d_fit = (c02 * Sxd + c12 * Syd + c22 * Sd) * inv                  # γ = d an der Fenstermitte
        af, bf = a4 * 0.25, b4 * 0.25                                     # je Vollbild-px
        n = np.stack([af * self.fx, bf * self.fy, d_fit - af * (self.uf - self.cx) - bf * (self.vf - self.cy)], -1)
        n /= np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-12)
        ok &= d_fit > 0.5
        return n.astype(np.float32), ok, d_fit.astype(np.float32)


def bench(n=200, k=9):
    cv2.setNumThreads(1)
    rng = np.random.default_rng(0)
    v, u = np.mgrid[0:480, 0:640].astype(np.float32)
    disp = (20 + 0.02 * u + 0.05 * v + rng.normal(0, 0.3, (480, 640))).astype(np.float32)
    for dt in (np.float64, np.float32):
        pn = PlaneNormals(k=k, dtype=dt)
        for _ in range(5):
            pn(disp)
        t = time.perf_counter()
        for _ in range(n):
            pn(disp)
        print(f"   k={k} {dt.__name__}: {(time.perf_counter() - t) / n * 1e3:.2f} ms je Bild (1 Thread)")
    a, _, _ = PlaneNormals(k=k, dtype=np.float64)(disp)
    b, ok, _ = PlaneNormals(k=k, dtype=np.float32)(disp)
    dev = np.degrees(np.arccos(np.clip((a * b).sum(-1), -1, 1)))[ok]
    print(f"   float32 gegen float64: max {dev.max():.3f}°, p99 {np.percentile(dev, 99):.3f}°")


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--bench', action='store_true')
    ap.add_argument('--k', type=int, default=9)
    ap.add_argument('--n', type=int, default=200)
    a = ap.parse_args()
    if a.bench:
        bench(a.n, a.k)
