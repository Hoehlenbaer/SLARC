"""
stereo_eval_gt.py — Genauigkeit des Stereo-Heads gegen TartanAir-Tiefe, aufgeschlüsselt nach Disparität

Version 1.2 (07.12.2026)          Environment: stereo_wsl (torch, numpy, opencv); GPU optional (--device cuda)
    1.1: „Ruhe in Flächen“ (für das Hourglass): Fehler nach Textur des linken Bildes (lokale Streuung 9×9 in
         Grauwerten: texturarm < 4, mittel 4–12, stark ≥ 12) und Rauigkeit auf laut GT ebenen Flächen
         (|d − Mittel der 4 Nachbarn| auf dem s4-Raster, nur wo die GT selbst < 0,25 px rau ist), je Textur.
    1.2: --gate on: Konfidenz-Gate wie in Export und HEF (vorher immer aus). Wirkt nur auf den Modus „voll“;
         „lokal“ und „scharf“ rechnen die Verfeinerung ohne Gate neu.

FP32 in PyTorch, Gewichte wie in Schritt 1 (Lauf A oder B). Ausgewertet wird disp_s4 (das, was die HEF liefert),
umgerechnet in Vollbild-Pixel (640 breit), gegen die Ground Truth disp = 80 / Tiefe (TartanAir: fx 320, Basis 0,25 m).

Zoom: Das Bildpaar wird um k vergrößert und mittig auf 640×480 zugeschnitten. Die Disparität wächst mit k – so
entstehen große Disparitäten (SLARC-Nahbereich), die in TartanAir selten sind. k = 1 ist das Originalbild.

Zwei Auswertungen der gleichen Verteilung prob_s8 (24 Stufen):
  voll  : Soft-Argmax über alle 24 Stufen (wie heute in der HEF)
  lokal : Soft-Argmax nur über ±R Stufen um das Maximum (--radius, Standard 2); danach dieselbe s4-Verfeinerung.
  scharf: Softmax mit kleinerer Temperatur (--temp-sharp, heute 0,5) – exakt aus derselben Verteilung, weil
          softmax(v/T1) ∝ prob^(T0/T1). Läuft vollständig auf dem Hailo (nur eine Konstante), keine CPU.
Konfidenz: max. Wahrscheinlichkeit (heute) und Masse im Fenster ±R (lokal). Geprüft wird, ob die Konfidenz Fehler
anzeigt: Anteil Fehler > 3 px in der unsicheren gegen die sichere Hälfte der Pixel.

Wichtig: Lauf A und B wurden auf allen TartanAir-Sequenzen trainiert (keine Aufteilung im Trainingsskript).
Die Zahlen sind daher zu gut; für Vergleiche (A/B, Bereiche, voll/lokal) taugen sie. Das Skript wählt
--holdout-seqs Sequenzen aus und schreibt sie nach holdout_sequences.txt – diese im nächsten Tuning weglassen.

SLARC-Abstand: d_SLARC ≈ 23,4 / Z (f ≈ 360 px bei 640 Breite, Basis 65 mm; f nicht gemessen).

Usage:
    python stereo_eval_gt.py --checkpoints ~/jupyter/checkpoints/checkpoint_v5_0_swa_prefold.pth \\
        --tartan ~/datasets/TartanAir --tag B --device cuda
    python stereo_eval_gt.py --deploy-pth ~/SLARC_resources/FusedHexapodModel_V5/checkpoints/checkpoint_v5_0_deploy.pth \\
        --tartan ~/datasets/TartanAir --tag A --device cuda --holdout-file holdout_sequences.txt
"""

import argparse
import glob
import json
import os
import sys
import tempfile
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, '..'))
import step1_export_onnx as s1          # noqa: E402
import hef_layout as hl                 # noqa: E402

H, W = 480, 640
FB_TARTAN = 80.0                        # fx · Basis = 320 · 0,25
FB_SLARC = 23.4                         # ≈ 360 · 0,065, nicht gemessen
MODES = ('full', 'local', 'sharp')
TEX_BINS = [(0, 4, 'texturarm'), (4, 12, 'mittel'), (12, 1e9, 'stark')]   # [1.1] Grauwert-Streuung 9×9
BINS = [(0, 8), (8, 16), (16, 32), (32, 64), (64, 128), (128, 192)]


# ------------------------------------------------------------------ Daten
def find_sequences(root):
    seqs = {}
    for l_folder in sorted(glob.glob(os.path.join(root, '**', 'image_left'), recursive=True)):
        parent = os.path.dirname(l_folder)
        items = []
        for f in sorted(os.listdir(l_folder)):
            if not f.endswith('.png') or 'Zone.Identifier' in f:
                continue
            r = os.path.join(parent, 'image_right', f.replace('_left', '_right'))
            d = os.path.join(parent, 'depth_left', f.replace('.png', '_depth.npy'))
            if os.path.exists(r) and os.path.exists(d):
                items.append((os.path.join(l_folder, f), r, d))
        if items:
            seqs[os.path.relpath(parent, root)] = items
    return seqs


def pick_samples(seqs, args):
    rng = np.random.default_rng(args.seed)
    names = sorted(seqs)
    if args.holdout_file and os.path.exists(args.holdout_file):
        chosen = [l.strip() for l in open(args.holdout_file) if l.strip() and l.strip() in seqs]
        print(f"Sequenzen aus {args.holdout_file}: {len(chosen)}")
    else:
        k = min(args.holdout_seqs, len(names))
        chosen = sorted(rng.choice(names, k, replace=False).tolist())
        with open(os.path.join(args.out, 'holdout_sequences.txt'), 'w') as f:
            f.write('\n'.join(chosen) + '\n')
        print(f"{k} Sequenzen zufällig gewählt (seed {args.seed}) → {os.path.join(args.out, 'holdout_sequences.txt')}")
    samples = []
    for n in chosen:
        it = seqs[n]
        idx = np.linspace(0, len(it) - 1, min(args.per_seq, len(it))).astype(int)
        samples += [(n,) + it[i] for i in idx]
    return chosen, samples


def load_sample(lp, rp, dp, k):
    import cv2
    L = cv2.cvtColor(cv2.imread(lp), cv2.COLOR_BGR2GRAY)
    R = cv2.cvtColor(cv2.imread(rp), cv2.COLOR_BGR2GRAY)
    Z = np.load(dp).astype(np.float32)
    if L.shape != (H, W):
        L, R = cv2.resize(L, (W, H)), cv2.resize(R, (W, H))
    if Z.shape != (H, W):
        Z = cv2.resize(Z, (W, H), interpolation=cv2.INTER_NEAREST)
    gt = np.zeros_like(Z)
    v = Z > 1e-4
    gt[v] = FB_TARTAN / Z[v]
    if k != 1.0:
        hh, ww = int(round(H * k)), int(round(W * k))
        L = cv2.resize(L, (ww, hh), interpolation=cv2.INTER_LINEAR)
        R = cv2.resize(R, (ww, hh), interpolation=cv2.INTER_LINEAR)
        gt = cv2.resize(gt, (ww, hh), interpolation=cv2.INTER_NEAREST) * k
        y0, x0 = (hh - H) // 2, (ww - W) // 2
        L, R, gt = L[y0:y0 + H, x0:x0 + W], R[y0:y0 + H, x0:x0 + W], gt[y0:y0 + H, x0:x0 + W]
    return np.ascontiguousarray(L), np.ascontiguousarray(R), gt


# ------------------------------------------------------------------ Modell
class Chain:
    def __init__(self, model, device, radius, temp_sharp, gate=False):
        self.dev = torch.device(device)
        model.to(self.dev)
        self.bb = s1.fh.BackboneWrapper(model).eval()
        self.geo = s1.fh.GeometryWrapper(model).eval()
        self.head = model.stereo_head
        self.head.gate_off = not gate                                   # [1.2] Standard wie bisher: aus
        self.D = self.head.max_disp_s8
        self.r = radius
        self.gamma = float(self.head.temperature) / temp_sharp
        self.dreg = torch.arange(self.D, dtype=torch.float32, device=self.dev).view(1, -1, 1, 1)

    def x(self, img):
        return torch.from_numpy(((img.astype(np.float32) - hl.NORM_MEAN) / hl.NORM_STD)[None, None]).to(self.dev)

    @torch.no_grad()
    def run(self, L, R):
        fl, fr = self.bb(self.x(L)), self.bb(self.x(R))
        d4_full, _, d8_full = self.geo(fl[0], fl[1], fr[0], fr[1])
        prob = self.head.last_prob
        feat = self.head.last_feat_l_s4
        idx = prob.argmax(dim=1, keepdim=True).float()
        win = (self.dreg - idx).abs() <= self.r
        p = prob * win
        mass = p.sum(dim=1, keepdim=True)
        d8_loc = (p * self.dreg).sum(dim=1, keepdim=True) / mass.clamp_min(1e-6)
        d4_loc = self.head.stereo_refine_s4(d8_loc, feat, max_disp=self.D * 2.0)
        ps = prob.clamp_min(1e-12) ** self.gamma
        ps = ps / ps.sum(dim=1, keepdim=True)
        d8_sh = (ps * self.dreg).sum(dim=1, keepdim=True)
        d4_sh = self.head.stereo_refine_s4(d8_sh, feat, max_disp=self.D * 2.0)
        conf_max = prob.max(dim=1, keepdim=True)[0]
        f = lambda t: t[0, 0].float().cpu().numpy()
        return {'full': f(d4_full) * 4.0, 'local': f(d4_loc) * 4.0, 'sharp': f(d4_sh) * 4.0,
                'conf_max': f(conf_max), 'conf_win': f(mass)}


# ------------------------------------------------------------------ Auswertung
def s4_gt(gt):
    """GT auf das s4-Raster (nächster Nachbar, Mitte der 4×4-Zelle), Vollbild-px bleiben."""
    return gt[2::4, 2::4]


def up2(a):
    return np.kron(a, np.ones((2, 2), a.dtype))


def texture_s4(L):
    """[1.1] Lokale Streuung der Grauwerte (9×9) auf dem s4-Raster."""
    import cv2
    f = L.astype(np.float32)
    m = cv2.blur(f, (9, 9))
    v = cv2.blur(f * f, (9, 9)) - m * m
    return np.sqrt(np.maximum(v, 0))[2::4, 2::4]


def lap4(a):
    """[1.1] |a − Mittel der 4 Nachbarn|, Rand = nan."""
    out = np.full(a.shape, np.nan, np.float32)
    out[1:-1, 1:-1] = np.abs(a[1:-1, 1:-1] - 0.25 * (a[:-2, 1:-1] + a[2:, 1:-1] + a[1:-1, :-2] + a[1:-1, 2:]))
    return out


def metrics(err, gt):
    if err.size == 0:
        return None
    ae = np.abs(err)
    return {'n': int(err.size), 'epe': float(ae.mean()), 'median': float(np.median(ae)),
            'bad1': float((ae > 1).mean()), 'bad3': float((ae > 3).mean()),
            'rel': float((ae / np.maximum(gt, 1e-3)).mean()), 'bias': float(err.mean())}


def evaluate(chain, samples, zooms, max_disp_px):
    acc = {k: {m: [] for m in MODES} for k in zooms}
    gts = {k: [] for k in zooms}
    confs = {k: {'conf_max': [], 'conf_win': []} for k in zooms}
    texs = {k: [] for k in zooms}                                        # [1.1]
    rough = {k: {'pred': [], 'gt': [], 'tex': []} for k in zooms}
    xs4 = (np.arange(W // 4) * 4 + 2)[None, :]
    t0 = time.time()
    for i, (seq, lp, rp, dp) in enumerate(samples):
        for k in zooms:
            L, R, gt = load_sample(lp, rp, dp, k)
            out = chain.run(L, R)
            g = s4_gt(gt)
            valid = (g > 0) & (g < max_disp_px) & (xs4 - g >= 0)
            gts[k].append(g[valid])
            for m in MODES:
                acc[k][m].append((out[m] - g)[valid])
            for c in confs[k]:
                confs[k][c].append(up2(out[c])[valid])
            tx = texture_s4(L)                                           # [1.1]
            texs[k].append(tx[valid])
            gl = lap4(np.where(valid, g, np.nan))
            plane = np.isfinite(gl) & (gl < 0.25)
            rough[k]['pred'].append(lap4(out['full'])[plane])
            rough[k]['gt'].append(gl[plane])
            rough[k]['tex'].append(tx[plane])
        if (i + 1) % 20 == 0:
            print(f"   {i + 1}/{len(samples)} Paare, {time.time() - t0:.0f} s")
    res = {}
    for k in zooms:
        g = np.concatenate(gts[k])
        res[k] = {'all': {}, 'bins': {}, 'conf': {}, 'tex': {}, 'rough': {}}
        for m in MODES:
            e = np.concatenate(acc[k][m])
            res[k]['all'][m] = metrics(e, g)
            for lo, hi in BINS:
                sel = (g >= lo) & (g < hi)
                res[k]['bins'].setdefault(f'{lo}-{hi}', {})[m] = metrics(e[sel], g[sel])
        tx = np.concatenate(texs[k])                                     # [1.1]
        ef = np.concatenate(acc[k]['full'])
        rp, rg, rt = (np.concatenate(rough[k][x]) for x in ('pred', 'gt', 'tex'))
        for lo, hi, name in TEX_BINS:
            sel = (tx >= lo) & (tx < hi)
            res[k]['tex'][name] = metrics(ef[sel], g[sel])
            rs = (rt >= lo) & (rt < hi)
            res[k]['rough'][name] = {'n': int(rs.sum()), 'pred': float(rp[rs].mean()) if rs.any() else float('nan'),
                                     'gt': float(rg[rs].mean()) if rs.any() else float('nan')}
        res[k]['rough']['alle'] = {'n': int(rp.size), 'pred': float(rp.mean()) if rp.size else float('nan'),
                                   'gt': float(rg.mean()) if rg.size else float('nan')}
        e_full = np.abs(np.concatenate(acc[k]['full']))
        e_loc = np.abs(np.concatenate(acc[k]['local']))
        for c, e in (('conf_max', e_full), ('conf_win', e_loc)):
            cv = np.concatenate(confs[k][c])
            med = np.median(cv)
            lo_sel, hi_sel = cv < med, cv >= med
            res[k]['conf'][c] = {'bad3_unsicher': float((e[lo_sel] > 3).mean()) if lo_sel.any() else float('nan'),
                                 'bad3_sicher': float((e[hi_sel] > 3).mean()) if hi_sel.any() else float('nan'),
                                 'median_conf': float(med)}
    return res


def fmt(m):
    if m is None:
        return '      –                     '
    return f"{m['n']:8d} {m['epe']:6.2f} {100 * m['bad1']:5.1f} {100 * m['bad3']:5.1f} {m['bias']:+6.2f}"


def report(res, zooms, tag, info):
    print(f"\n== Lauf {tag}: {info.get('stereo_head')}  (Fehler in Vollbild-px, 640 breit; bad1/bad3 in %)")
    for k in zooms:
        print(f"\n-- Zoom {k:g}  (Disparität ×{k:g})")
        print(f"   {'Bereich px':12} {'≈ SLARC m':>10} | {'voll: n':>8} {'EPE':>6} {'bad1':>5} {'bad3':>5} {'Bias':>6}"
              f" | {'lokal: EPE':>10} {'bad1':>5} {'bad3':>5} {'Bias':>6} | {'scharf: EPE':>11} {'bad1':>5} {'bad3':>5} {'Bias':>6}")
        rows = [('alle', None)] + [(f'{lo}-{hi}', (lo, hi)) for lo, hi in BINS]
        for name, b in rows:
            mm = res[k]['all'] if b is None else res[k]['bins'][name]
            z = '' if b is None else f"{FB_SLARC / max(b[1], 1):.2f}–{FB_SLARC / max(b[0], 1e-3):.2f}" if b[0] > 0 \
                else f"> {FB_SLARC / b[1]:.2f}"
            f_ = mm['full']
            ex = lambda m, w: '      –' if m is None else \
                f"{m['epe']:{w}.2f} {100 * m['bad1']:5.1f} {100 * m['bad3']:5.1f} {m['bias']:+6.2f}"
            print(f"   {name:12} {z:>10} | {fmt(f_)} | {ex(mm['local'], 10)} | {ex(mm['sharp'], 11)}")
        print("   Textur (voll)   n         EPE   bad1  bad3   | Rauigkeit ebener Flächen px: Modell / GT   (n)")
        for lo, hi, name in TEX_BINS:                                    # [1.1]
            t, r = res[k]['tex'][name], res[k]['rough'][name]
            tt = '      –' if t is None else f"{t['n']:8d} {t['epe']:6.2f} {100 * t['bad1']:5.1f} {100 * t['bad3']:5.1f}"
            print(f"   {name:12} {tt}   | {r['pred']:6.3f} / {r['gt']:6.3f}   ({r['n']})")
        r = res[k]['rough']['alle']
        print(f"   {'alle':12} {'':30}   | {r['pred']:6.3f} / {r['gt']:6.3f}   ({r['n']})")
        c = res[k]['conf']
        print(f"   Konfidenz: bad3 unsicher/sicher – max. Wahrscheinlichkeit {100 * c['conf_max']['bad3_unsicher']:.1f}/"
              f"{100 * c['conf_max']['bad3_sicher']:.1f} %, Fenstermasse {100 * c['conf_win']['bad3_unsicher']:.1f}/"
              f"{100 * c['conf_win']['bad3_sicher']:.1f} %")


def main():
    ap = argparse.ArgumentParser(description='Stereo gegen TartanAir-Ground-Truth (FP32)')
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument('--deploy-pth')
    src.add_argument('--checkpoints', nargs='+')
    ap.add_argument('--tartan', required=True, help='TartanAir-Wurzel (Ordner mit .../image_left, depth_left)')
    ap.add_argument('--holdout-seqs', type=int, default=8)
    ap.add_argument('--holdout-file', help='vorhandene Liste nutzen (gleiche Sequenzen für A und B)')
    ap.add_argument('--per-seq', type=int, default=25)
    ap.add_argument('--zoom', default='1,1.5,2,2.5')
    ap.add_argument('--radius', type=int, default=2, help='Fenster lokales Soft-Argmax (±Stufen)')
    ap.add_argument('--temp-sharp', type=float, default=0.2, help='Temperatur für "scharf" (heute 0,5)')
    ap.add_argument('--device', default='cpu')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--tag', default='run')
    ap.add_argument('--gate', choices=['on', 'off'], default='off',
                    help='[1.2] Konfidenz-Gate im Modus "voll" (on = wie HEF)')
    ap.add_argument('--out', default='.')
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    zooms = [float(z) for z in args.zoom.split(',')]

    seqs = find_sequences(args.tartan)
    if not seqs:
        sys.exit(f"Keine TartanAir-Sequenzen mit image_left/image_right/depth_left unter {args.tartan}")
    print(f"{len(seqs)} Sequenzen, {sum(len(v) for v in seqs.values())} Paare")
    chosen, samples = pick_samples(seqs, args)
    print(f"{len(samples)} Paare aus {len(chosen)} Sequenzen, Zoom {zooms}")

    with tempfile.TemporaryDirectory() as tmp:
        model, info = s1.load_weights(argparse.Namespace(deploy_pth=args.deploy_pth, checkpoints=args.checkpoints, out=tmp))
    chain = Chain(model, args.device, args.radius, args.temp_sharp, gate=args.gate == 'on')
    print(f"   Konfidenz-Gate (Modus voll): {args.gate}")
    res = evaluate(chain, samples, zooms, max_disp_px=8.0 * chain.D)
    report(res, zooms, args.tag, info)
    out = {'tag': args.tag, 'gate': args.gate, 'weights': info, 'sequences': chosen, 'n_pairs': len(samples), 'radius': args.radius, 'temp_sharp': args.temp_sharp,
           'results': {str(k): v for k, v in res.items()}}
    p = os.path.join(args.out, f'eval_gt_{args.tag}.json')
    with open(p, 'w') as f:
        json.dump(out, f, indent=2)
    print(f"\nJSON: {p}")


if __name__ == '__main__':
    main()
