"""
normals_plane.py — Normalen aus disp_full per lokaler Ebenenanpassung (CPU, nur numpy + OpenCV, für den Pi)

Version 1.1 (17.12.2026)          Environment: beliebig mit numpy und cv2 (Pi: venv des ai_worker)

    1.1: fit_ground_ransac – eine Bodenebene über eine Maske (Seg WALKABLE/TERRAIN im Nahbereich), robust per
         RANSAC: 3-Punkt-Ebenen, Inlier |Δd| < thr px, beste Ebene mit kleinsten Quadraten über die Inlier
         nachgerechnet. Nur bodenartige Hypothesen: Winkel der Normale zu up (Standard Kamera-y-Achse; auf dem
         Roboter die Schwerkraft aus der IMU, im Kamerasystem) höchstens max_tilt – sonst gewinnt eine große Wand.
         Gütemaße: Inlier-Anteil, kleinste Ausdehnung der Inlier (s4-px), Reststreuung der Inlier.
         Anlass: Ausreißer-Analyse 17.12.2026 – verunreinigte Seg-Maske (Wand/Block als Boden) kippt die
         gewöhnliche Anpassung. Zeitmessung: --bench-ground.

Gleiche Rechnung wie plane_normals in normals_from_disp.py (dort torch, zur Auswertung):
    d = α·u + β·v + γ im Fenster k×k auf dem s4-Raster (gewichtete kleinste Quadrate, Boxfilter-Summen),
    n ∝ (α·fx, β·fy, d − α·(u − cx) − β·(v − cy)), u, v, α, β in Vollbild-px.
Konvention wie depth_to_normals_np im Tuning: Boden ny > 0, zur Kamera nz > 0.
Gewicht 0 links vom Rand, an dem das rechte Bild nichts mehr sieht (u − d < 0), und für d ≤ 0.

Zeitmessung (Pi: eine A76-Kern-Messung, OpenCV auf 1 Thread):
    python normals_plane.py --bench
    python normals_plane.py --bench-ground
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


def plane_to_normal(a, b, c, fx, fy, cx, cy):
    """Ebene d = a·u + b·v + c (Vollbild-px) → Einheitsnormale der Raumebene (Boden ny > 0)."""
    n = np.array([a * fx, b * fy, a * cx + b * cy + c], dtype=np.float64)
    return n / (np.linalg.norm(n) + 1e-12)


def fit_ground_ransac(d4, mask, fx, fy=None, cx=320.0, cy=240.0, thr=1.0, iters=64, min_px=200, seed=0,
                      n_score=1000, max_tilt=45.0, up=(0.0, 1.0, 0.0)):
    """[1.1] d4: Disparität auf dem s4-Raster (Vollbild-px), mask: bool gleicher Form. u, v = 4·j + 1,5.
    Rückgabe (normale, info) oder (None, None). info: px (Maske), inliers, inlier_ratio, spread, rms, inlier_mask."""
    fy = fy or fx
    ys, xs = np.nonzero(mask)
    if ys.size < min_px:
        return None, None
    u = xs * 4.0 + 1.5
    v = ys * 4.0 + 1.5
    d = d4[ys, xs].astype(np.float64)
    A = np.stack([u, v, np.ones_like(u)], 1)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, d.size, size=(iters, 3))
    M = A[idx]                                                           # (iters, 3, 3)
    det = np.linalg.det(M)
    good = np.abs(det) > 1e-6
    if not good.any():
        return None, None
    P = np.linalg.solve(M[good], d[idx[good]][..., None])[..., 0]       # (g, 3) = a, b, c
    N = np.stack([P[:, 0] * fx, P[:, 1] * fy, P[:, 0] * cx + P[:, 1] * cy + P[:, 2]], 1)
    cos_t = (N @ np.asarray(up, dtype=np.float64)) / (np.linalg.norm(N, axis=1) + 1e-12)
    P = P[cos_t >= np.cos(np.radians(max_tilt))]                         # nur bodenartige Ebenen
    if P.shape[0] == 0:
        return None, None
    sub = rng.choice(d.size, n_score, replace=False) if d.size > n_score else np.arange(d.size)
    res = np.abs(A[sub] @ P.T - d[sub, None])                            # Bewertung auf Stichprobe (n_score, g)
    best = int(np.argmax((res < thr).sum(0)))
    inl = np.abs(A @ P[best] - d) < thr
    for _ in range(2):                                                   # über die Inlier nachrechnen
        if inl.sum() < 3:
            return None, None
        sol, *_ = np.linalg.lstsq(A[inl], d[inl], rcond=None)
        r = A @ sol - d
        inl = np.abs(r) < thr
    if inl.sum() < min_px:
        return None, None
    n_out = plane_to_normal(sol[0], sol[1], sol[2], fx, fy, cx, cy)
    if n_out @ np.asarray(up, dtype=np.float64) < np.cos(np.radians(max_tilt)):
        return None, None
    uk, vk = xs[inl].astype(np.float64), ys[inl].astype(np.float64)
    spread = float(np.sqrt(max(np.linalg.eigvalsh(np.cov(np.stack([uk, vk])))[0], 0.0)))
    im = np.zeros_like(mask, dtype=bool)
    im[ys[inl], xs[inl]] = True
    info = {'px': int(d.size), 'inliers': int(inl.sum()), 'inlier_ratio': float(inl.mean()), 'spread': spread,
            'rms': float(np.sqrt(np.mean(r[inl] ** 2))), 'inlier_mask': im}
    return n_out, info


def bench_ground(n=200):
    """[1.1] Boden mit 5° Neigung, Rauschen 0,3 px, 30 % der Maske eine Wand (Fremdanteil)."""
    fx, fB = 360.6, 90.0
    h, w = 120, 160
    vv, uu = np.mgrid[0:h, 0:w]
    u, v = uu * 4 + 1.5, vv * 4 + 1.5
    th = np.radians(5)
    nrm = np.array([0, np.cos(th), np.sin(th)])
    den = nrm[1] * (v - 240) / fx + nrm[2]
    Z = np.where(den > 1e-3, 0.45 / np.maximum(den, 1e-9), 0)
    d = np.where((Z > 0.3) & (Z < 2.5), fB / np.maximum(Z, 1e-9), 0)
    rng = np.random.default_rng(1)
    d = d + rng.normal(0, 0.3, d.shape) * (d > 0)
    mask = d > 0
    wall = mask & (uu > 110)                                             # 30 % Fremdanteil: Wand bei 1 m
    d[wall] = fB / 1.0 + rng.normal(0, 0.3, wall.sum())
    t = time.perf_counter()
    for k in range(n):
        nr, info = fit_ground_ransac(d, mask, fx, seed=k)
    dt = (time.perf_counter() - t) / n * 1e3
    ang = np.degrees(np.arccos(np.clip(nr @ nrm, -1, 1)))
    print(f"   RANSAC 64 Versuche: {dt:.2f} ms je Bild, {info['px']} Maskenpixel, Inlier {info['inlier_ratio']:.2f}, "
          f"Fehler {ang:.3f}°, Reststreuung {info['rms']:.2f} px")
    A = np.stack([u[mask], v[mask], np.ones(mask.sum())], 1)
    sol, *_ = np.linalg.lstsq(A, d[mask], rcond=None)
    ang_ls = np.degrees(np.arccos(np.clip(plane_to_normal(*sol, fx, fx, 320, 240) @ nrm, -1, 1)))
    print(f"   zum Vergleich kleinste Quadrate über die ganze Maske: Fehler {ang_ls:.2f}°")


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
    ap.add_argument('--bench-ground', action='store_true')
    ap.add_argument('--k', type=int, default=9)
    ap.add_argument('--n', type=int, default=200)
    a = ap.parse_args()
    if a.bench:
        bench(a.n, a.k)
    if a.bench_ground:
        bench_ground(a.n)
