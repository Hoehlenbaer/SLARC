"""
normals_from_disp.py — Normalen aus der Disparität statt aus dem monokularen Normalen-Kopf (Offline-Test)

Version 1.4 (17.12.2026)          Environment: stereo_wsl (GPU oder --device cpu)

    1.4: pred_segmask_rs – Bodenebene robust per RANSAC (normals_plane.fit_ground_ransac 1.1, Schwelle
         --ransac-thr px), Gütegrenzen dafür über Inlier-Anteil und Ausdehnung der Inlier. Die schlechtesten
         Bilder jetzt nach pred_segmask_rs sortiert; im Überlagerungsbild Seg-Pixel, die RANSAC verwirft, rot.
         Zusätzlich das Original (linkes Bild, 640×480) als ground_<Satz>_<i>_orig.png.

    1.3: Ausreißer der Bodenebene (TG v54 @38000: Median 0,5°, aber ≈ 10 % über 5°, einzelne bis 49°, GT selbst
         einmal 110°). Je Ebene Gütemaße: Pixelzahl, kleinste Ausdehnung (Wurzel des kleineren Eigenwerts der
         u/v-Kovarianz, s4-px – erkennt schmale Streifen auch schräg), Reststreuung (px). Ausgabe: die
         schlechtesten Bilder mit diesen Werten, eine Tabelle „Gütegrenze → behaltene Bilder, Median/p90/max“ für
         pred_segmask, und Bilder ground_<Satz>_<i>.png (Graubild; GT-Maske grün, Seg-Maske blau, beide
         türkis; Winkel im Bild) für die --worst schlechtesten.

    1.2: Bodenebene je Bild (Zweck der Normalen laut Marco 17.12.2026: Neigung des Bodens für die Gangart,
         nicht Stufen). Eine Ebene d = a·u + b·v + c über alle Bodenpixel im Nahbereich (--ground-range, m),
         kleinste Quadrate mit einer Runde Ausreißer-Abwurf (> 3·MAD), Normale n ∝ (a·fx, b·fy, a·cx + b·cy + c).
         Referenz: dieselbe Anpassung auf der GT-Disparität mit GT-Bodenmaske (GT-Normale ny > 0,8).
         Verglichen (Winkel zur Referenz je Bild, Median/p90/max): pred_gtmask (vorhergesagte Disparität, GT-Maske),
         pred_segmask (vorhergesagte Disparität, Maske aus vorhergesagter Seg WALKABLE/TERRAIN und vorhergesagter
         Entfernung – das, was der Pi hat), head_mean (mittlere Normale des Netzes über die GT-Maske).
         gt_tilt: Winkel der GT-Ebene zur Kamera-y-Achse (Kameraneigung + Gefälle; ohne Lage keine Trennung).

    1.1: pred_kN mit Maske links (u − d < 0: dort sieht das rechte Bild nichts, Disparität sinnlos) – in 1.0
         ging dieser Rand ungefiltert ein (rosa Streifen). Neu hyb_kN_zM: Disparitäts-Normale, wo die angepasste
         Ebene näher als M m liegt (Z = fB / d_fit), sonst Normalen-Kopf. Abgleich mit normals_plane.py
         (numpy/OpenCV für den Pi) am ersten Bild jedes Satzes. Vergleichsbilder mit 5. Kachel hyb_k9_z3.

Frage (17.12.2026): Der Normalen-Kopf sieht nur das linke Bild (s4/s8-Merkmale, geo_stem) und keine Disparität.
Wände mittelt er zu einem Brei (v54 @30k: Wand 34–41°, Decke > 60°). Reicht die vorhergesagte Disparität, um
die Normalen analytisch zu bestimmen – auf dem Pi, ohne Training und ohne NPU?

Rechnung: Eine Ebene im Raum ist auch im Disparitätsbild eine Ebene, d = α·u + β·v + γ (u, v in Vollbild-px).
Daraus n ∝ (α·fx, β·fy, d − α·(u − cx) − β·(v − cy)) – gleiche Konvention wie depth_to_normals_np im Tuning
(Boden ny > 0, zur Kamera nz > 0). α, β, γ je s4-Pixel per gewichteter Ebenenanpassung im Fenster k×k
(Boxfilter-Summen, 3×3-System); auf dem Pi sind das wenige Faltungen auf disp_full.

Varianten, alle auf denselben Auswertepaaren wie im Tuning (eval_set, s4-Raster 160×120, GT-Normalen genauso):
    head      Normalen-Kopf des Modells (wie evaluate)
    pred_kN   analytisch aus der vorhergesagten Disparität, Fenster N×N bei s4 (ohne Rand links, 1.1)
    hyb_kN_zM pred_kN, wo die Ebene näher als M m liegt, sonst head (1.1); Abdeckung immer 100 %
    gt_kN     analytisch aus der GT-Disparität (obere Grenze; nur Pixel mit gültigem Fenster, siehe coverage)
Kennzahlen wie evaluate (mean/median/lt11/lt22, floor/wall/ceil nach GT-ny) und zusätzlich near (GT-Disparität
≥ 32 px). TartanAir: fx 320, fB 80 px·m → near ≈ bis 2,5 m. TartanGround: fx ≈ 360,6, fB ≈ 90 px·m.

Aufruf (läuft neben dem Training; bei Speichermangel --device cpu):
    conda activate stereo_wsl
    cd ~/projects/SLARC/src_dev/ai/training
    python normals_from_disp.py --ckpt /mnt/h/slarc_runs/v54/checkpoint_v5_3_step_30000.pth \
        --tg-root /mnt/h/datasets/TartanGround --out /mnt/h/slarc_runs/v54/normals_disp
Ausgabe: Tabelle in der Konsole, <out>/normals_from_disp.json,
        <out>/<Satz>_<i>.png (GT | Kopf | pred_k9 | gt_k9 | hyb_k9_z3).
"""

import argparse
import contextlib
import importlib.util
import io
import json
import os

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from normals_plane import fit_ground_ransac                            # [1.4]

HERE = os.path.dirname(os.path.abspath(__file__))


def load_tuning():
    spec = importlib.util.spec_from_file_location('T', os.path.join(HERE, 'FusedHexapodModel_V5_3-Tuning.py'))
    T = importlib.util.module_from_spec(spec)
    with contextlib.redirect_stdout(io.StringIO()):
        spec.loader.exec_module(T)
    return T


def box(x, k):
    return F.conv2d(F.pad(x, (k // 2,) * 4), torch.ones(1, 1, k, k, dtype=x.dtype, device=x.device))


def plane_normals(d4, w4, k, fx, fy, cx, cy, min_fill=0.6):
    """d4, w4: (B,1,120,160) Disparität in Vollbild-px bzw. Gewicht 0/1 auf dem s4-Raster (Pixelmitte 4j+1,5).
    Gibt Normalen (B,120,160,3) und gültige Maske (B,120,160) zurück."""
    B, _, H, W = d4.shape
    d4, w4 = d4.double(), w4.double()
    V, U = torch.meshgrid(torch.arange(H, dtype=torch.float64, device=d4.device) - H / 2,
                          torch.arange(W, dtype=torch.float64, device=d4.device) - W / 2, indexing='ij')
    U, V = U[None, None], V[None, None]
    S = {n: box(w4 * t, k) for n, t in (('w', 1), ('u', U), ('v', V), ('d', d4), ('uu', U * U), ('uv', U * V),
                                        ('vv', V * V), ('ud', U * d4), ('vd', V * d4))}
    A = torch.stack([torch.stack([S['uu'], S['uv'], S['u']], -1),
                     torch.stack([S['uv'], S['vv'], S['v']], -1),
                     torch.stack([S['u'], S['v'], S['w']], -1)], -2)[:, 0]          # (B,H,W,3,3)
    rhs = torch.stack([S['ud'], S['vd'], S['d']], -1)[:, 0, ..., None]
    A = A + 1e-6 * torch.eye(3, dtype=A.dtype, device=A.device)
    sol = torch.linalg.solve(A, rhs)[..., 0]                                       # α, β je s4-Pixel, γ
    a4, b4, g = sol[..., 0], sol[..., 1], sol[..., 2]
    d_fit = a4 * U[0, 0] + b4 * V[0, 0] + g
    af, bf = a4 / 4.0, b4 / 4.0                                                     # je Vollbild-px
    uf = (torch.arange(W, dtype=torch.float64, device=d4.device) * 4 + 1.5)[None, None, :]
    vf = (torch.arange(H, dtype=torch.float64, device=d4.device) * 4 + 1.5)[None, :, None]
    n = torch.stack([af * fx, bf * fy, d_fit - af * (uf - cx) - bf * (vf - cy)], -1)
    n = n / n.norm(dim=-1, keepdim=True).clamp(min=1e-12)
    ok = (S['w'][:, 0] >= min_fill * k * k) & (d_fit > 0.5) & torch.isfinite(n).all(-1)
    return n.float(), ok, d_fit.float()


def angles(nrm, items, masks=None):
    out = []
    for k, p in enumerate(items):
        nv = p['normals_valid'] & (masks[k] if masks is not None else True)
        cos = np.clip((nrm[k] * p['normals']).sum(-1), -1, 1)
        out.append((np.degrees(np.arccos(cos)), nv))
    return out


def metrics(res_list, items):
    a, ny, near, cov_n, cov_d = [], [], [], 0, 0
    for (ang, m), p in zip(res_list, items):
        a.append(ang[m]); ny.append(p['normals'][..., 1][m])
        near.append((p['disp'][2::4, 2::4] >= 32)[m])
        cov_n += m.sum(); cov_d += p['normals_valid'].sum()
    a, ny, near = np.concatenate(a), np.concatenate(ny), np.concatenate(near)
    r = {'coverage': float(cov_n / max(cov_d, 1) * 100)}
    if not a.size:
        return r
    r.update({'mean_deg': float(a.mean()), 'median_deg': float(np.median(a)),
              'lt11': float((a < 11.25).mean() * 100), 'lt22': float((a < 22.5).mean() * 100)})
    for tag, m in (('floor', ny > 0.8), ('wall', np.abs(ny) < 0.3), ('ceil', ny < -0.8), ('near', near)):
        if m.sum() > 100:
            r[f'{tag}_deg'] = float(a[m].mean())
            r[f'{tag}_lt11'] = float((a[m] < 11.25).mean() * 100)
            r[f'{tag}_share'] = float(m.mean() * 100)
    return r


def fit_ground(d4, m, fx, cx, cy, min_px=200):
    """[1.2] Eine Ebene d = a·u + b·v + c über die Maske (s4-Raster, u/v/d in Vollbild-px), eine Runde
    Ausreißer-Abwurf. Gibt die Einheitsnormale (Konvention wie GT: Boden ny > 0) oder None zurück."""
    h, w = d4.shape
    vv, uu = np.mgrid[0:h, 0:w]
    if m.sum() < min_px:
        return None, None
    u, v, d = (uu * 4 + 1.5)[m], (vv * 4 + 1.5)[m], d4[m].astype(np.float64)
    keep = np.ones(d.size, bool)
    for _ in range(2):
        A = np.stack([u[keep], v[keep], np.ones(keep.sum())], 1)
        sol, *_ = np.linalg.lstsq(A, d[keep], rcond=None)
        r = d - (sol[0] * u + sol[1] * v + sol[2])
        mad = 1.4826 * np.median(np.abs(r[keep])) + 1e-6
        keep = np.abs(r) < max(3 * mad, 0.5)
        if keep.sum() < min_px:
            return None, None
    a, b, c = sol
    n = np.array([a * fx, b * fx, a * cx + b * cy + c])
    uk, vk = (u[keep] - 1.5) / 4, (v[keep] - 1.5) / 4                   # [1.3] Gütemaße in s4-px
    spread = float(np.sqrt(max(np.linalg.eigvalsh(np.cov(np.stack([uk, vk])))[0], 0.0)))
    info = {'px': int(keep.sum()), 'spread': spread, 'rms': float(np.sqrt(np.mean(r[keep] ** 2)))}
    return n / (np.linalg.norm(n) + 1e-12), info


def ground_eval(items, head, seg, dp4, fx, fB, maxd, rng, W, H, out_dir=None, tag='', n_worst=8, thr=1.0):
    """[1.2] Bodenebene je Bild: Winkel zur GT-Ebene."""
    cx, cy = W / 2.0, H / 2.0
    dlo, dhi = fB / rng[1], fB / rng[0]
    uf = np.arange(W // 4) * 4 + 1.5
    ang = {'pred_gtmask': [], 'pred_segmask': [], 'pred_segmask_rs': [], 'head_mean': []}
    tilt, n_img, seg_px = [], 0, []
    rows = []                                                           # [1.3] je Bild
    for i, p in enumerate(items):
        gd = p['disp']
        gv = (gd > 0) & (gd < maxd - 0.5)
        g4 = cv2.resize(np.where(gv, gd, 0).astype(np.float32), (W // 4, H // 4), interpolation=cv2.INTER_AREA)
        w4 = cv2.resize(gv.astype(np.float32), (W // 4, H // 4), interpolation=cv2.INTER_AREA)
        g4 = np.where(w4 > 0.99, g4 / np.maximum(w4, 1e-6), 0)
        floor = p['normals_valid'] & (p['normals'][..., 1] > 0.8)
        m_gt = floor & (g4 >= dlo) & (g4 <= dhi)
        n_ref, i_ref = fit_ground(g4, m_gt, fx, cx, cy)
        if n_ref is None:
            continue
        row = {'i': i, 'gt': i_ref}
        n_img += 1
        tilt.append(np.degrees(np.arccos(np.clip(n_ref[1], -1, 1))))
        d = dp4[i]
        left_ok = (uf[None, :] - d >= 0) & (d > 0)
        for key, m in (('pred_gtmask', m_gt & left_ok),
                       ('pred_segmask', np.isin(seg[i], (0, 5)) & (d >= dlo) & (d <= dhi) & left_ok)):
            n, inf = fit_ground(d, m, fx, cx, cy)
            if key == 'pred_segmask':
                seg_px.append(int(m.sum()))
                row['seg'], row['m_seg'] = inf, m
            a_ = np.nan if n is None else np.degrees(np.arccos(np.clip(n @ n_ref, -1, 1)))
            ang[key].append(a_)
            row[key] = a_
        row['m_gt'] = m_gt
        n, inf = fit_ground_ransac(d, row['m_seg'], fx, fx, cx, cy, thr=thr, seed=i)      # [1.4]
        a_ = np.nan if n is None else np.degrees(np.arccos(np.clip(n @ n_ref, -1, 1)))
        ang['pred_segmask_rs'].append(a_)
        row['pred_segmask_rs'], row['rs'] = a_, inf
        hm = head[i][m_gt].mean(0)
        hm /= np.linalg.norm(hm) + 1e-12
        ang['head_mean'].append(np.degrees(np.arccos(np.clip(hm @ n_ref, -1, 1))))
        row['tilt'] = tilt[-1]
        rows.append(row)
    out = {'images_with_ground': n_img, 'images_total': len(items), 'range_m': list(rng)}
    if tilt:
        t = np.array(tilt)
        out['gt_tilt'] = {'median': float(np.median(t)), 'p90': float(np.percentile(t, 90)), 'max': float(t.max())}
    for key, a in ang.items():
        a = np.array(a, dtype=float)
        ok = np.isfinite(a)
        r = {'found': int(ok.sum())}
        if ok.any():
            r.update(median=float(np.median(a[ok])), p90=float(np.percentile(a[ok], 90)), max=float(a[ok].max()),
                     lt2=float((a[ok] < 2).mean() * 100), lt5=float((a[ok] < 5).mean() * 100))
        out[key] = r
    if seg_px:
        out['segmask_px_median'] = float(np.median(seg_px))
    out.update(ground_outliers(rows, items, out_dir, tag, n_worst))     # [1.3]
    return out


def ground_outliers(rows, items, out_dir, tag, n_worst):
    """[1.3] Schlechteste Bilder, Gütegrenzen für pred_segmask, Bilder der Ausreißer."""
    worst = sorted(rows, key=lambda r: -np.nan_to_num(r.get('pred_segmask_rs', np.nan), nan=-1))[:n_worst]
    lst = []
    for r in worst:
        g, sg = r['gt'], r.get('seg') or {}
        rs = r.get('rs') or {}
        lst.append({'i': r['i'], 'pred_segmask_rs': r.get('pred_segmask_rs'), 'rs_inlier_ratio': rs.get('inlier_ratio'),
                    'rs_spread': rs.get('spread'), 'rs_rms': rs.get('rms'),
                    'pred_segmask': r.get('pred_segmask'), 'pred_gtmask': r.get('pred_gtmask'),
                    'tilt_gt': r['tilt'], 'gt_px': g['px'], 'gt_spread': g['spread'], 'gt_rms': g['rms'],
                    'seg_px': sg.get('px'), 'seg_spread': sg.get('spread'), 'seg_rms': sg.get('rms')})
    gates = []
    ok = [r for r in rows if r.get('seg') is not None and np.isfinite(r.get('pred_segmask', np.nan))]
    for min_px in (200, 500, 1000, 2000):
        for min_sp in (0, 5, 10, 15):
            for max_rms in (None, 1.0):
                k = [r for r in ok if r['seg']['px'] >= min_px and r['seg']['spread'] >= min_sp
                     and (max_rms is None or r['seg']['rms'] <= max_rms)]
                a = np.array([r['pred_segmask'] for r in k])
                g = {'min_px': min_px, 'min_spread': min_sp, 'max_rms': max_rms, 'kept': len(k),
                     'kept_pct': float(len(k) / max(len(rows), 1) * 100)}
                if a.size:
                    g.update(median=float(np.median(a)), p90=float(np.percentile(a, 90)), max=float(a.max()),
                             over5=int((a > 5).sum()))
                gates.append(g)
    gates_rs = []                                                       # [1.4]
    ok_rs = [r for r in rows if r.get('rs') is not None and np.isfinite(r.get('pred_segmask_rs', np.nan))]
    for min_ratio in (0.0, 0.5, 0.7, 0.85):
        for min_sp in (0, 5, 10):
            k = [r for r in ok_rs if r['rs']['inlier_ratio'] >= min_ratio and r['rs']['spread'] >= min_sp]
            a = np.array([r['pred_segmask_rs'] for r in k])
            g = {'min_inlier_ratio': min_ratio, 'min_spread': min_sp, 'kept': len(k),
                 'kept_pct': float(len(k) / max(len(rows), 1) * 100)}
            if a.size:
                g.update(median=float(np.median(a)), p90=float(np.percentile(a, 90)), max=float(a.max()),
                         over5=int((a > 5).sum()))
            gates_rs.append(g)
    if out_dir:
        for r in worst:
            it = items[r['i']]
            gray = it['left'][0].numpy() * 0.226 + 0.449                # GRAY_MEAN/STD des Tunings
            g4 = cv2.resize(np.clip(gray * 255, 0, 255).astype(np.uint8), (160, 120), interpolation=cv2.INTER_AREA)
            img = cv2.cvtColor(g4, cv2.COLOR_GRAY2BGR).astype(np.float32)
            mg, ms = r['m_gt'], r.get('m_seg', np.zeros_like(r['m_gt']))
            col = np.zeros_like(img)
            col[mg & ~ms] = (0, 200, 0)
            col[ms & ~mg] = (220, 80, 0)
            col[mg & ms] = (200, 200, 0)
            rs = r.get('rs')                                            # [1.4] von RANSAC verworfen: rot
            if rs is not None:
                col[ms & ~rs['inlier_mask']] = (0, 0, 230)
            img = np.where((mg | ms)[..., None], 0.5 * img + 0.5 * col, img).astype(np.uint8)
            img = cv2.resize(img, (480, 360), interpolation=cv2.INTER_NEAREST)
            txt = (f"rs {r.get('pred_segmask_rs', np.nan):.1f}  seg {r.get('pred_segmask', np.nan):.1f}  "
                   f"gtm {r.get('pred_gtmask', np.nan):.1f}  tilt {r['tilt']:.1f}")
            cv2.putText(img, txt, (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 255), 1, cv2.LINE_AA)
            cv2.imwrite(os.path.join(out_dir, f"ground_{tag}_{r['i']:03d}.png"), img)
            full = np.clip(gray * 255, 0, 255).astype(np.uint8)        # [1.4] Original
            cv2.imwrite(os.path.join(out_dir, f"ground_{tag}_{r['i']:03d}_orig.png"), full)
    return {'worst': lst, 'gates': gates, 'gates_rs': gates_rs}


def to_rgb(n):
    return (np.clip((n + 1) / 2, 0, 1) * 255).astype(np.uint8)[..., ::-1]


@torch.no_grad()
def run_set(T, model, items, fx, fB, windows, zmaxs, batch, dev, out_dir, tag, n_img, ground_range=(0.3, 2.5),
            n_worst=8, ransac_thr=1.0):
    H, W = T.CONFIG['img_height'], T.CONFIG['img_width']
    cx, cy = W / 2.0, H / 2.0
    maxd = T.CONFIG['max_disp_pixel']
    nrm_head, nrm = [], {f'{s}_k{k}': [] for s in ('pred', 'gt') for k in windows}
    okm = {key: [] for key in nrm}
    zfit = {k: [] for k in windows}                                     # [1.1] Entfernung der Ebene (pred)
    uf4 = (torch.arange(W // 4, device=dev, dtype=torch.float32) * 4 + 1.5)[None, None, None, :]
    cpu_check = None
    seg_all, dp4_all = [], []                                           # [1.2]
    for b in range(0, len(items), batch):
        part = items[b:b + batch]
        l = torch.stack([p['left'] for p in part]).to(dev)
        r = torch.stack([p['right'] for p in part]).to(dev)
        out = model(l, r, use_normals_for_stereo=True)
        dpred = out[0].float()
        dfull = dpred if dpred.shape[-1] == W else \
            F.interpolate(dpred * (W / dpred.shape[-1]), size=(H, W), mode='bilinear', align_corners=False)
        nrm_head.append(F.normalize(out[3].float(), dim=1, eps=1e-6).permute(0, 2, 3, 1).cpu().numpy())
        sg = out[1].float()                                             # [1.2] Seg für die Bodenmaske
        if sg.shape[-2:] != (H // 4, W // 4):
            sg = F.interpolate(sg, size=(H // 4, W // 4), mode='bilinear', align_corners=False)
        seg_all.append(sg.argmax(1).cpu().numpy())
        dp4 = F.avg_pool2d(dfull, 4)
        dp4_all.append(dp4[:, 0].cpu().numpy())
        gd = torch.from_numpy(np.stack([p['disp'] for p in part]))[:, None].float().to(dev)
        gv = ((gd > 0) & (gd < maxd - 0.5)).float()
        gw4 = F.avg_pool2d(gv, 4)
        gd4 = F.avg_pool2d(gd * gv, 4) / gw4.clamp(min=1e-6)
        gw4 = (gw4 > 0.99).float()
        for k in windows:
            pw4 = ((dp4 > 0) & (uf4 - dp4 >= 0)).float()                  # [1.1] Rand links maskieren
            for src, d4, w4 in (('pred', dp4, pw4), ('gt', gd4, gw4)):
                n, ok, dfit = plane_normals(d4, w4, k, fx, fx, cx, cy)
                nrm[f'{src}_k{k}'].append(n.cpu().numpy()); okm[f'{src}_k{k}'].append(ok.cpu().numpy())
                if src == 'pred':
                    zfit[k].append((fB / dfit.clamp(min=1e-3)).cpu().numpy())
        if cpu_check is None:                                           # [1.1] Pi-Version am ersten Bild
            from normals_plane import PlaneNormals
            k0 = windows[0]
            n_np, ok_np, _ = PlaneNormals(W, H, fx, k=k0, dtype=np.float32)(dfull[0, 0].cpu().numpy())
            n_t, ok_t = nrm[f'pred_k{k0}'][-1][0], okm[f'pred_k{k0}'][-1][0]
            both = ok_np & ok_t
            dev_deg = np.degrees(np.arccos(np.clip((n_np * n_t).sum(-1), -1, 1)))[both]
            cpu_check = float(np.percentile(dev_deg, 99)) if dev_deg.size else float('nan')
            print(f"   {tag}: normals_plane (numpy, float32) gegen torch k={k0}: p99 {cpu_check:.3f}°, "
                  f"Maske gleich {float((ok_np == ok_t).mean() * 100):.1f} %")
    head = np.concatenate(nrm_head)
    res = {'head': metrics(angles(head, items), items)}
    res['ground'] = ground_eval(items, head, np.concatenate(seg_all), np.concatenate(dp4_all), fx, fB, maxd,
                                ground_range, W, H, out_dir, tag, n_worst, ransac_thr)
    for key in nrm:
        res[key] = metrics(angles(np.concatenate(nrm[key]), items, np.concatenate(okm[key])), items)
    hyb = {}
    for k in windows:                                                   # [1.1] nah: Disparität, sonst Kopf
        npk, okk, zk = np.concatenate(nrm[f'pred_k{k}']), np.concatenate(okm[f'pred_k{k}']), np.concatenate(zfit[k])
        for zm in zmaxs:
            use = okk & (zk <= zm)
            hyb[(k, zm)] = np.where(use[..., None], npk, head)
            r = metrics(angles(hyb[(k, zm)], items), items)
            r['disp_share'] = float(use.mean() * 100)
            res[f'hyb_k{k}_z{zm:g}'] = r
    res['_cpu_check_p99_deg'] = cpu_check
    if out_dir and n_img:
        kk = 9 if 9 in windows else windows[len(windows) // 2]
        nh, npk, ngk = head, np.concatenate(nrm[f'pred_k{kk}']), np.concatenate(nrm[f'gt_k{kk}'])
        okg, okp = np.concatenate(okm[f'gt_k{kk}']), np.concatenate(okm[f'pred_k{kk}'])
        zz = 3.0 if 3.0 in zmaxs else zmaxs[len(zmaxs) // 2]
        nhy = hyb[(kk, zz)]
        for i in np.linspace(0, len(items) - 1, min(n_img, len(items))).astype(int):
            gt = items[i]['normals'] * items[i]['normals_valid'][..., None]
            tiles = [gt, nh[i], npk[i] * okp[i][..., None], ngk[i] * okg[i][..., None], nhy[i]]
            img = np.concatenate([to_rgb(t) for t in tiles], 1)
            img = cv2.resize(img, (img.shape[1] * 2, img.shape[0] * 2), interpolation=cv2.INTER_NEAREST)
            cv2.imwrite(os.path.join(out_dir, f'{tag}_{i:03d}.png'), img)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', required=True)
    ap.add_argument('--tg-root', default='/mnt/h/datasets/TartanGround')
    ap.add_argument('--ta-eval-root', default=None, help='Standard: CONFIG tartan_eval_root des Tunings')
    ap.add_argument('--n', type=int, default=128, help='Paare je Satz (Tuning: eval_pairs 128)')
    ap.add_argument('--windows', default='5,9,15')
    ap.add_argument('--zmax', default='1.5,3,5', help='Hybrid: Disparitäts-Normale bis zu dieser Entfernung (m)')
    ap.add_argument('--batch', type=int, default=2)
    ap.add_argument('--ransac-thr', type=float, default=1.0, help='RANSAC: Inlier-Schwelle in px (1.4)')
    ap.add_argument('--worst', type=int, default=8, help='Bodenebene: so viele schlechteste Bilder (1.3)')
    ap.add_argument('--ground-range', default='0.3,2.5', help='Bodenebene: Entfernungsbereich in m (1.2)')
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--images', type=int, default=6, help='Vergleichsbilder je Satz')
    ap.add_argument('--out', default='normals_disp')
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    T = load_tuning()
    dev = torch.device(a.device if a.device != 'cuda' or torch.cuda.is_available() else 'cpu')
    T.DEVICE = dev
    ck = torch.load(a.ckpt, map_location='cpu', weights_only=False)
    T.V5.update(ck.get('v5_config') or {})
    T.CONFIG.update(init_checkpoint=a.ckpt, tg_root=a.tg_root)
    if a.ta_eval_root:
        T.CONFIG['tartan_eval_root'] = a.ta_eval_root
    model = T.build_model()
    model.load_state_dict(ck['model_state_dict'])
    model.stereo_head.feat_norm_eps = float(ck['v5_config']['feat_norm_eps'])
    model.eval()
    print(f"   Checkpoint Schritt {ck.get('global_step')}, Gerät {dev}")

    windows = [int(x) for x in a.windows.split(',')]
    zmaxs = [float(x) for x in a.zmax.split(',')]
    ta = T.TartanAirDS(T.CONFIG['tartan_eval_root'], augment=False)
    tg = T.TartanGroundDS(T.CONFIG['tg_root'], holdout=True, augment=False)
    results = {}
    for tag, ds, fx in (('TA', ta, T.CONFIG['tartan_fx']), ('TG', tg, getattr(tg, 'fx', None))):
        if ds is None or len(ds) == 0:
            print(f"   ⚠️ {tag}: keine Daten")
            continue
        items = T.eval_set(ds, a.n)
        for it in items:
            it['disp'] = np.asarray(it['disp']).reshape(T.CONFIG['img_height'], T.CONFIG['img_width'])
        fB = fx * (T.CONFIG['tartan_baseline'] if tag == 'TA' else 0.25)
        results[tag] = run_set(T, model, items, fx, fB, windows, zmaxs, a.batch, dev, a.out, tag, a.images,
                               tuple(float(x) for x in a.ground_range.split(',')), a.worst, a.ransac_thr)

    cols = ['coverage', 'disp_share', 'mean_deg', 'median_deg', 'lt11', 'floor_deg', 'floor_lt11', 'wall_deg', 'wall_lt11',
            'ceil_deg', 'near_deg', 'near_lt11']
    for tag, res in results.items():
        print(f"\n{tag}  (Winkel in °, Anteile in %)")
        print(f"   {'Variante':<14}" + ''.join(f"{c:>11}" for c in cols))
        for name, r in res.items():
            if name.startswith('_') or name == 'ground':
                continue
            print(f"   {name:<14}" + ''.join(f"{r.get(c, float('nan')):>11.1f}" for c in cols))
    for tag, res in results.items():                                    # [1.2]
        g = res['ground']
        print(f"\n{tag}  Bodenebene {g['range_m'][0]}–{g['range_m'][1]} m: {g['images_with_ground']} von "
              f"{g['images_total']} Bildern mit GT-Boden (≥ 200 s4-Pixel)")
        if 'gt_tilt' in g:
            t = g['gt_tilt']
            print(f"   GT-Ebene zur Kamera-y-Achse: Median {t['median']:.1f}°, p90 {t['p90']:.1f}°, max {t['max']:.1f}°")
        print(f"   {'Variante':<14}{'gefunden':>9}{'Median°':>9}{'p90°':>8}{'max°':>8}{'<2° %':>8}{'<5° %':>8}")
        for k in ('pred_gtmask', 'pred_segmask', 'pred_segmask_rs', 'head_mean'):
            r = g[k]
            print(f"   {k:<14}{r['found']:>9}" + ''.join(f"{r.get(c, float('nan')):>{wd}.1f}" for c, wd in
                                                       (('median', 9), ('p90', 8), ('max', 8), ('lt2', 8), ('lt5', 8))))
        print(f"   Schlechteste (pred_segmask_rs): Bild, Winkel rs/seg/gtmask, GT-Neigung | RANSAC Inlier/Ausdehnung/rms"
              f" | GT px/Ausdehnung/rms | Seg px/Ausdehnung/rms")
        for w in g['worst']:
            f = lambda x, p=1: 'nan' if x is None or not np.isfinite(x) else f"{x:.{p}f}"
            print(f"     {w['i']:>4}  {f(w['pred_segmask_rs']):>6} {f(w['pred_segmask']):>6} {f(w['pred_gtmask']):>6} "
                  f"{f(w['tilt_gt']):>6} | {f(w['rs_inlier_ratio'], 2):>5} {f(w['rs_spread']):>5} {f(w['rs_rms'], 2):>5} | "
                  f"{w['gt_px']:>5} {f(w['gt_spread']):>5} {f(w['gt_rms'], 2):>5} | "
                  f"{w['seg_px'] if w['seg_px'] is not None else '-':>5} {f(w['seg_spread']):>5} {f(w['seg_rms'], 2):>5}")
        print(f"   Gütegrenzen pred_segmask (von {g['images_with_ground']} Bildern):")
        print(f"     {'min_px':>6} {'Ausd.':>5} {'rms≤':>5} {'behalten':>9} {'Median°':>8} {'p90°':>6} {'max°':>6} {'>5°':>4}")
        for q in g['gates']:
            if 'median' not in q:
                continue
            print(f"     {q['min_px']:>6} {q['min_spread']:>5} {str(q['max_rms'] or '-'):>5} "
                  f"{q['kept']:>4} ({q['kept_pct']:>3.0f}%) {q['median']:>8.2f} {q['p90']:>6.1f} {q['max']:>6.1f} {q['over5']:>4}")
        print(f"   Gütegrenzen pred_segmask_rs (RANSAC, von {g['images_with_ground']} Bildern):")
        print(f"     {'Inlier≥':>7} {'Ausd.':>5} {'behalten':>9} {'Median°':>8} {'p90°':>6} {'max°':>6} {'>5°':>4}")
        for q in g['gates_rs']:
            if 'median' not in q:
                continue
            print(f"     {q['min_inlier_ratio']:>7.2f} {q['min_spread']:>5} "
                  f"{q['kept']:>4} ({q['kept_pct']:>3.0f}%) {q['median']:>8.2f} {q['p90']:>6.1f} {q['max']:>6.1f} {q['over5']:>4}")
    with open(os.path.join(a.out, 'normals_from_disp.json'), 'w') as f:
        json.dump({'ckpt': a.ckpt, 'step': ck.get('global_step'), 'windows': windows, 'zmax': zmaxs, 'n': a.n,
                   'results': results}, f, indent=1)
    print(f"\n   → {os.path.join(a.out, 'normals_from_disp.json')}")


if __name__ == '__main__':
    main()
