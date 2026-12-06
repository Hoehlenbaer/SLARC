"""
stereo_shift_test.py — Matcht der Stereo-Head wirklich, oder schätzt er die Tiefe aus dem linken Bild?

Version 1.0 (06.12.2026)          Environment: stereo_wsl (torch, numpy, opencv; matplotlib optional)

FP32 in PyTorch, Gewichte wie in Schritt 1 (Lauf A oder B, Variante wird an den Gewichten erkannt).
Kein Ground Truth nötig – geprüft wird, ob die Disparität dem rechten Bild folgt:

  1. Verschiebung: rechtes Bild um s px nach links verschieben, R'(x) = R(x+s). Ein echtes Stereonetz liefert
     dann überall Disparität + s (Vollbild-px), also disp_s8 + s/8 und disp_s4 + s/4. Gemessen wird Δ je Pixel
     gegen das Original. Steigung ≈ 1 → matcht. Steigung ≈ 0 → Disparität hängt nicht am rechten Bild.
     Auch negative s (Disparität kleiner, bis 0).
  2. R = L: Disparität muss überall ≈ 0 sein.
  3. Falsches R (rechtes Bild eines anderen Paars): ein matchendes Netz liefert Unsinn oder wenig Vertrauen
     (Gate → 0); ein Netz, das aus dem linken Bild rät, liefert fast dieselbe Karte wie mit dem richtigen R
     (Korrelation hoch).

Ausgewertet wird die Disparität VOR dem Konfidenz-Gate (gate_off), das Gate wird getrennt berichtet.
Gültige Pixel für 1.: Zielwert zwischen 0,5 und max. Disparität − 1, die Stelle im rechten Bild liegt im
Bild (x_s8 − disp − s/8 ≥ 1). Zusätzlich nur die "sicheren" Pixel (Gate des Originals ≥ 0,5). Einheiten: disp_s8 in s8-Pixeln
(×8 = Vollbild-px), disp_s4 in s4-Pixeln (×4).

Usage:
    # Lauf A (= V5.2)
    python stereo_shift_test.py --deploy-pth ~/SLARC_resources/FusedHexapodModel_V5/checkpoints/checkpoint_v5_0_deploy.pth \\
        --pairs ../test_images/tartan --calib-npy ~/jupyter/calib_left.npy ~/jupyter/calib_right.npy --tag A
    # Lauf B
    python stereo_shift_test.py --checkpoints ~/jupyter/checkpoints/checkpoint_v5_0_swa_prefold.pth \\
        --pairs ../test_images/tartan --calib-npy ~/jupyter/calib_left.npy ~/jupyter/calib_right.npy --tag B
"""

import argparse
import glob
import json
import os
import sys
import tempfile

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, '..'))
import step1_export_onnx as s1          # noqa: E402  (Modellbau und Laden der Gewichte wie in Schritt 1)
import hef_layout as hl                 # noqa: E402

H, W = 480, 640
SHIFTS = (-16, 8, 16, 32, 64)           # Vollbild-px; s8-Einheiten −2, 1, 2, 4, 8


# ------------------------------------------------------------------ Daten
def load_pairs(args):
    import cv2
    pairs, names = [], []
    for d in args.pairs or []:
        for lp in sorted(glob.glob(os.path.join(d, '*_left.*'))):
            rp = lp.replace('_left.', '_right.')
            if not os.path.exists(rp):
                continue
            L = cv2.imread(lp, cv2.IMREAD_GRAYSCALE)
            R = cv2.imread(rp, cv2.IMREAD_GRAYSCALE)
            if L is None or R is None:
                continue
            if L.shape != (H, W):
                L, R = cv2.resize(L, (W, H)), cv2.resize(R, (W, H))
            pairs.append((L, R))
            names.append(os.path.basename(lp))
    if args.calib_npy:
        from step2_calib_images import npy_to_u8
        cl = np.load(args.calib_npy[0], mmap_mode='r')
        cr = np.load(args.calib_npy[1], mmap_mode='r')
        to_u8 = npy_to_u8(cl, cr)
        n = min(len(cl), len(cr))
        idx = np.linspace(0, n - 1, min(args.n_calib, n)).astype(int)
        for i in idx:
            pairs.append((to_u8(np.asarray(cl[i]).reshape(H, W)), to_u8(np.asarray(cr[i]).reshape(H, W))))
            names.append(f'calib[{i}]')
    if len(pairs) < 2:
        sys.exit("Mindestens 2 Paare nötig (--pairs und/oder --calib-npy)")
    return pairs, names


def shift_right_image(R, s):
    """R'(x) = R(x+s): Inhalt um s nach links (s>0) → wahre Disparität + s. Rand mit Randpixel aufgefüllt."""
    if s == 0:
        return R
    out = np.empty_like(R)
    if s > 0:
        out[:, :W - s] = R[:, s:]
        out[:, W - s:] = R[:, -1:]
    else:
        s = -s
        out[:, s:] = R[:, :W - s]
        out[:, :s] = R[:, :1]
    return out


# ------------------------------------------------------------------ Modell
class Chain:
    def __init__(self, model):
        self.bb = s1.fh.BackboneWrapper(model).eval()
        self.geo = s1.fh.GeometryWrapper(model).eval()
        self.head = model.stereo_head
        self.head.gate_off = True                                     # Disparität vor dem Gate
        self.max_disp = model.stereo_head.max_disp_s8
        self.cache = {}

    def feats(self, img, key=None):
        if key is not None and key in self.cache:
            return self.cache[key]
        x = torch.from_numpy(((img.astype(np.float32) - hl.NORM_MEAN) / hl.NORM_STD)[None, None])
        with torch.no_grad():
            f = self.bb(x)
        f = (f[0], f[1])
        if key is not None:
            self.cache[key] = f
        return f

    def disp(self, L, R, kl=None, kr=None):
        fl, fr = self.feats(L, kl), self.feats(R, kr)
        with torch.no_grad():
            d4, _, d8 = self.geo(fl[0], fl[1], fr[0], fr[1])
        conf = self.head.last_confidence[0, 0].numpy()
        self.gate = np.clip((conf - 0.10) / 0.10, 0.0, 1.0)            # wie im Modell
        return d8[0, 0].numpy(), d4[0, 0].numpy()


# ------------------------------------------------------------------ Test
def run(chain, pairs, names, shifts):
    D = chain.max_disp
    h8, w8 = H // 8, W // 8
    x8 = np.arange(w8)[None, :].repeat(h8, 0)
    res = {'shift': {s: {'d8': [], 'd4': [], 'd8_conf': [], 'n_valid': 0, 'n_total': 0} for s in shifts},
           'same': [], 'wrong_corr': [], 'wrong_gated': [], 'base_gated': [], 'base_median': [], 'example': None}
    for i, ((L, R), name) in enumerate(zip(pairs, names)):
        b8, b4 = chain.disp(L, R, ('L', i), ('R', i))
        g_base = getattr(chain, 'gate', None)
        g_base = np.ones_like(b8) if g_base is None else g_base.copy()
        res['base_gated'].append(float((g_base < 0.5).mean()))
        res['base_median'].append(float(np.median(b8)))
        ex = {'L': L, 'base': b8}
        for s in shifts:
            e8 = s / 8.0
            t8, t4 = chain.disp(L, shift_right_image(R, s), ('L', i), None)
            valid = (b8 + e8 < D - 1) & (b8 + e8 > 0.5) & (x8 - (b8 + e8) >= 1) & (x8 - b8 >= 1)
            v4 = np.kron(valid, np.ones((2, 2), bool))
            r = res['shift'][s]
            r['d8'].append((t8 - b8)[valid])
            r['d4'].append((t4 - b4)[v4])
            r['d8_conf'].append((t8 - b8)[valid & (g_base >= 0.5)])
            r['n_valid'] += int(valid.sum())
            r['n_total'] += valid.size
            if s == 16:
                ex['shift16'] = t8
        sm8, _ = chain.disp(L, L, ('L', i), ('L', i))
        res['same'].append(sm8.ravel())
        j = (i + len(pairs) // 2) % len(pairs)
        if j == i:
            j = (i + 1) % len(pairs)
        w8_, _ = chain.disp(L, pairs[j][1], ('L', i), ('R', j))
        g_w = getattr(chain, 'gate', None)
        c = np.corrcoef(b8.ravel(), w8_.ravel())[0, 1] if b8.std() > 0 and w8_.std() > 0 else np.nan
        res['wrong_corr'].append(float(c))
        res['wrong_gated'].append(float((g_w < 0.5).mean()) if g_w is not None else float('nan'))
        ex['same'] = sm8
        ex['wrong'] = w8_
        if res['example'] is None:
            res['example'] = ex
    return res


def summarize(res, shifts):
    out = {'shift': {}}
    xs, ys = [], []
    for s in shifts:
        r = res['shift'][s]
        d8 = np.concatenate(r['d8']) if r['d8'] else np.array([])
        d4 = np.concatenate(r['d4']) if r['d4'] else np.array([])
        dc = np.concatenate(r['d8_conf']) if r['d8_conf'] else np.array([])
        e8, e4 = s / 8.0, s / 4.0
        if d8.size == 0:
            out['shift'][s] = {'valid_frac': 0.0}
            continue
        out['shift'][s] = {
            'expected_s8': e8, 'median_s8': float(np.median(d8)), 'within_0.5_s8': float((np.abs(d8 - e8) < 0.5).mean()),
            'expected_s4': e4, 'median_s4': float(np.median(d4)), 'within_1_s4': float((np.abs(d4 - e4) < 1.0).mean()),
            'valid_frac': r['n_valid'] / max(r['n_total'], 1),
            'median_s8_conf': float(np.median(dc)) if dc.size else float('nan'),
            'within_0.5_s8_conf': float((np.abs(dc - e8) < 0.5).mean()) if dc.size else float('nan'),
            'n_conf': int(dc.size)}
        k = min(d8.size, 20000)
        sel = np.random.default_rng(0).choice(d8.size, k, replace=False)
        xs.append(np.full(k, e8)); ys.append(d8[sel])
    if xs:
        x, y = np.concatenate(xs), np.concatenate(ys)
        out['slope_s8'] = float((x * y).sum() / (x * x).sum())          # Steigung durch 0: Δ = a·erwartet
    xs, ys = [], []
    for s in shifts:
        dc = np.concatenate(res['shift'][s]['d8_conf']) if res['shift'][s]['d8_conf'] else np.array([])
        if dc.size:
            xs.append(np.full(dc.size, s / 8.0)); ys.append(dc)
    if xs:
        x, y = np.concatenate(xs), np.concatenate(ys)
        out['slope_s8_conf'] = float((x * y).sum() / (x * x).sum())
    same = np.concatenate(res['same'])
    out['same_median_s8'] = float(np.median(same))
    out['same_below_0.5'] = float((same < 0.5).mean())
    out['wrong_corr_median'] = float(np.nanmedian(res['wrong_corr']))
    out['wrong_gated'] = float(np.mean(res['wrong_gated']))
    out['base_gated'] = float(np.mean(res['base_gated']))
    out['base_median_s8'] = float(np.median(res['base_median']))
    return out


def verdict(o):
    lines = []
    a = o.get('slope_s8', float('nan'))
    if not np.isfinite(a):
        lines.append("Verschiebung: keine gültigen Pixel")
    elif a > 0.8:
        lines.append(f"Verschiebung: Steigung {a:.2f} → Disparität folgt dem rechten Bild (matcht)")
    elif a > 0.4:
        lines.append(f"Verschiebung: Steigung {a:.2f} → folgt nur teilweise (matcht schwach / teils monokular)")
    else:
        lines.append(f"Verschiebung: Steigung {a:.2f} → folgt kaum dem rechten Bild (Tiefe überwiegend aus links)")
    if 'slope_s8_conf' in o:
        lines.append(f"   nur sichere Pixel (Gate ≥ 0,5): Steigung {o['slope_s8_conf']:.2f}")
    lines.append(f"R = L: Median {o['same_median_s8']:.2f} s8-px, {100 * o['same_below_0.5']:.0f} % < 0,5 "
                 f"({'ok' if o['same_below_0.5'] > 0.8 else 'auffällig'})")
    c = o['wrong_corr_median']
    lines.append(f"Falsches R: Korrelation mit richtiger Karte {c:.2f}, Gate < 0,5 bei {100 * o['wrong_gated']:.0f} % "
                 f"(Original {100 * o['base_gated']:.0f} %) "
                 f"({'Karte hängt stark am linken Bild' if c > 0.6 else 'Karte hängt am rechten Bild' if c < 0.3 else 'gemischt'})")
    return lines


def plot(ex, path, title, D):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 5, figsize=(20, 3.6))
    ax[0].imshow(ex['L'], cmap='gray'); ax[0].set_title('links')
    for a, k, t in zip(ax[1:], ['base', 'shift16', 'same', 'wrong'],
                       ['disp_s8 Original', 'R um 16 px verschoben (soll +2)', 'R = L (soll 0)', 'falsches R']):
        im = a.imshow(ex[k], vmin=0, vmax=min(D, max(4.0, float(np.percentile(ex['base'], 99)) + 3)), cmap='magma')
        a.set_title(t)
        fig.colorbar(im, ax=a, fraction=0.035)
    for a in ax:
        a.axis('off')
    fig.suptitle(title, fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=100)
    print(f"   Bild: {path}")


def main():
    ap = argparse.ArgumentParser(description='Verschiebungstest Stereo-Head (FP32)')
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument('--deploy-pth')
    src.add_argument('--checkpoints', nargs='+')
    ap.add_argument('--pairs', action='append', help='Ordner mit *_left/*_right (mehrfach möglich)')
    ap.add_argument('--calib-npy', nargs=2, metavar=('LEFT', 'RIGHT'))
    ap.add_argument('--n-calib', type=int, default=24, help='Paare aus dem calib-Satz (gleichmäßig verteilt)')
    ap.add_argument('--tag', default='run')
    ap.add_argument('--out', default='.', help='Ordner für PNG/JSON')
    ap.add_argument('--threads', type=int, default=0)
    args = ap.parse_args()
    if args.threads:
        torch.set_num_threads(args.threads)

    pairs, names = load_pairs(args)
    print(f"{len(pairs)} Paare")
    with tempfile.TemporaryDirectory() as tmp:
        wargs = argparse.Namespace(deploy_pth=args.deploy_pth, checkpoints=args.checkpoints, out=tmp)
        model, info = s1.load_weights(wargs)
    chain = Chain(model)
    res = run(chain, pairs, names, SHIFTS)
    o = summarize(res, SHIFTS)
    o['weights'] = info
    o['n_pairs'] = len(pairs)

    print(f"\n== Lauf {args.tag}: {info.get('stereo_head')}, {len(pairs)} Paare, max. Disparität {chain.max_disp} (s8)")
    print(f"   Original (vor Gate): Median disp_s8 {o['base_median_s8']:.2f} (= {8 * o['base_median_s8']:.0f} px), "
          f"Gate < 0,5 bei {100 * o['base_gated']:.0f} %")
    print("   Verschiebung   erwartet s8  Median Δs8  |Δ−erw|<0,5   erwartet s4  Median Δs4  |Δ−erw|<1   gültig"
          "   | sicher: Median Δs8  |Δ−erw|<0,5")
    for s in SHIFTS:
        r = o['shift'][s]
        if 'median_s8' not in r:
            print(f"   {s:+4d} px       keine gültigen Pixel")
            continue
        print(f"   {s:+4d} px       {r['expected_s8']:+6.2f}     {r['median_s8']:+6.2f}      {100 * r['within_0.5_s8']:5.1f} %"
              f"       {r['expected_s4']:+6.2f}     {r['median_s4']:+6.2f}     {100 * r['within_1_s4']:5.1f} %   "
              f"{100 * r['valid_frac']:4.0f} %   |        {r['median_s8_conf']:+6.2f}      {100 * r['within_0.5_s8_conf']:5.1f} %")
    print("   Bewertung:")
    for line in verdict(o):
        print("   " + line)
    os.makedirs(args.out, exist_ok=True)
    try:
        plot(res['example'], os.path.join(args.out, f'shift_test_{args.tag}.png'), f"Lauf {args.tag}: {names[0]}",
             chain.max_disp)
    except ImportError:
        print("   (matplotlib fehlt, kein Bild)")
    jp = os.path.join(args.out, f'shift_test_{args.tag}.json')
    with open(jp, 'w') as f:
        json.dump(o, f, indent=2, default=str)
    print(f"   JSON: {jp}")


if __name__ == '__main__':
    main()
