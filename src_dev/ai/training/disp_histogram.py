"""
disp_histogram.py — Verteilung der GT-Disparität in den Trainingsdaten des Tunings (TartanAir, TartanGround)

Version 1.0 (14.12.2026)          Environment: stereo_wsl (CPU genügt)

Frage (14.12.2026): Reichen die Trainingsdaten für ein Kostenvolumen mit 32 statt 24 Stufen (bis 256 statt
192 px)? Für SLARC (fB ≈ 23,4 px·m) sind 128–192 px ≈ 12–18 cm, 192–256 px ≈ 9–12 cm (Greifbereich).

Zieht Beispiele genau wie das Tuning (FusedHexapodModel_V5_3-Tuning.py: stereo_sample mit Zoom-Augmentierung,
TartanGround-Zuschnitt), aber ohne die Kappung bei max_disp_pixel, und zählt die gültigen GT-Pixel je Bereich.
Gezählt wird nur, was das rechte Bild erreichen kann (x − d ≥ 0, wie im Loss). Heute nimmt der Loss nur
Pixel unter 192 px; alles darüber fällt weg.

Aufruf:
    conda activate stereo_wsl
    python disp_histogram.py --n 600
    python disp_histogram.py --n 600 --zoom-prob 0.8 --zoom-max 2.0     # stärkerer Zoom zum Vergleich
Ausgabe: Tabelle in der Konsole, disp_histogram.json im aktuellen Ordner.
"""

import argparse
import contextlib
import importlib.util
import io
import json
import os
import random

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
BANDS = [(0, 32), (32, 64), (64, 128), (128, 192), (192, 256), (256, 1e9)]
SLARC_FB = 0.065 * 360.0                      # wie Tuning SLARC_FB


def load_tuning():
    spec = importlib.util.spec_from_file_location('T', os.path.join(HERE, 'FusedHexapodModel_V5_3-Tuning.py'))
    T = importlib.util.module_from_spec(spec)
    with contextlib.redirect_stdout(io.StringIO()):
        spec.loader.exec_module(T)
    return T


def count(ds, n, seed):
    rng = random.Random(seed)
    idx = rng.sample(range(len(ds)), min(n, len(ds)))
    hist = np.zeros(len(BANDS))
    img_with = np.zeros(len(BANDS))                     # Bilder mit ≥ 0,5 % ihrer Pixel im Bereich
    zooms = []
    for k, i in enumerate(idx):
        s = ds[i]
        d = s['disp'][0].numpy()
        W = d.shape[1]
        xs = np.arange(W)[None, :] + 0.5
        valid = (d > 0) & (xs - d >= 0)
        dv = d[valid]
        tot = max(valid.sum(), 1)
        for b, (lo, hi) in enumerate(BANDS):
            c = ((dv >= lo) & (dv < hi)).sum()
            hist[b] += c
            img_with[b] += c / tot >= 0.005
        zooms.append(s.get('zoom', 1.0))
        if (k + 1) % 100 == 0:
            print(f"\r      {k + 1}/{len(idx)}", end='', flush=True)
    print()
    return hist, img_with / len(idx), float(np.mean(np.array(zooms) > 1.01))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--n', type=int, default=600, help='Beispiele je Datensatz')
    ap.add_argument('--tartan-root', help='sonst CONFIG des Tunings')
    ap.add_argument('--tg-root', help='sonst CONFIG des Tunings')
    ap.add_argument('--zoom-prob', type=float, help='sonst CONFIG zoom_prob')
    ap.add_argument('--zoom-max', type=float, help='obere Grenze zoom_range (sonst CONFIG)')
    ap.add_argument('--no-augment', action='store_true', help='ohne Zoom/Photometrie')
    ap.add_argument('--seed', type=int, default=0)
    args = ap.parse_args()

    T = load_tuning()
    C = T.CONFIG
    C['max_disp_pixel'] = 1e9                           # Kappung aus, nur für diese Zählung
    if args.zoom_prob is not None:
        C['zoom_prob'] = args.zoom_prob
    if args.zoom_max is not None:
        C['zoom_range'] = (C['zoom_range'][0], args.zoom_max)
    print(f"Zoom: prob {C['zoom_prob']}, Bereich {C['zoom_range']}, Augmentierung {'aus' if args.no_augment else 'an'}")
    random.seed(args.seed)
    np.random.seed(args.seed)

    sets = {}
    ta = T.TartanAirDS(args.tartan_root or C['tartan_root'], augment=not args.no_augment)
    sets['TartanAir'] = ta
    tg_root = args.tg_root or C.get('tg_root')
    if tg_root and os.path.isdir(os.path.expanduser(tg_root)):
        sets['TartanGround'] = T.TartanGroundDS(os.path.expanduser(tg_root), holdout=False,
                                                augment=not args.no_augment)
    res = {}
    for name, ds in sets.items():
        print(f"   {name}: {args.n} von {len(ds)} Beispielen …")
        h, w, zf = count(ds, args.n, args.seed)
        res[name] = {'pixels': h.tolist(), 'share_pct': (100 * h / max(h.sum(), 1)).tolist(),
                     'images_with_pct': (100 * w).tolist(), 'zoom_share': zf}

    tg_ratio = C.get('tg_ratio', 0.6) if 'TartanGround' in res else 0.0
    mix = np.zeros(len(BANDS))
    for name, r in res.items():
        share = np.array(r['share_pct'])
        mix += share * (tg_ratio if name == 'TartanGround' else 1 - tg_ratio)
    res['Mischung'] = {'share_pct': mix.tolist(), 'tg_ratio': tg_ratio}

    def cm(px):
        return '∞' if px <= 0 else f"{100 * SLARC_FB / px:.0f}"
    print("\nAnteil gültiger GT-Pixel je Bereich (%), in Klammern: Anteil Bilder mit ≥ 0,5 % ihrer Pixel dort")
    head = "Bereich px      SLARC cm   " + "".join(f"{n:>22}" for n in res if n != 'Mischung') + f"{'Mischung':>12}"
    print(head)
    for b, (lo, hi) in enumerate(BANDS):
        rng = f"{lo:.0f}–{hi:.0f}" if hi < 1e8 else f"> {lo:.0f}"
        dist = f"{cm(hi)}–{cm(lo)}" if hi < 1e8 else f"< {cm(lo)}"
        row = f"{rng:14} {dist:>10}   "
        for n, r in res.items():
            if n == 'Mischung':
                continue
            row += f"{r['share_pct'][b]:12.3f} ({r['images_with_pct'][b]:5.1f} %)"
        row += f"{mix[b]:12.3f}"
        print(row)
    for n, r in res.items():
        if 'zoom_share' in r:
            print(f"   {n}: Anteil gezoomter Beispiele {100 * r['zoom_share']:.0f} %")
    with open('disp_histogram.json', 'w') as f:
        json.dump({'bands': BANDS[:-1] + [(256, None)], 'config': {'zoom_prob': C['zoom_prob'],
                   'zoom_range': list(C['zoom_range']), 'augment': not args.no_augment, 'n': args.n},
                   'results': res}, f, indent=2)
    print("→ disp_histogram.json")


if __name__ == '__main__':
    main()
