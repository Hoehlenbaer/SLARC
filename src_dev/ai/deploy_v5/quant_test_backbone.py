"""
quant_test_backbone.py — Quantisierungs- und Matching-Test der Backbone-Kandidaten (ImageNet-Gewichte)

Version 1.0 (13.12.2026)          Environments: Teil 1 stereo_wsl (torch, timm, onnx, onnxsim, opencv),
                                                Teil 2 hailo8_dfc (hailo_sdk_client, GPU für --opt 2)

Frage (Marco, 13.12.2026): Alle Kandidaten aus compile_test_backbone passen in einen Kontext und sind auf dem
Pi schneller als MobileNetV2 ×1,4 (Latenz 2,9–5,1 statt 8,1 ms). Entscheiden müssen Quantisierung und Qualität.
Dieser Test misst beides, soweit es ohne Training geht – Baseline ist mnv2_140 mit denselben ImageNet-Gewichten.

Modell je Variante: timm, ImageNet-Gewichte, in_chans=1 (timm summiert die RGB-Gewichte = Graubild auf drei
Kanälen), Strides 4/8/16/32. Statt des Aligners eine 1×1-Conv mit Einheitsmatrix je Stufe (exakt, gleiche Kanäle
wie das Backbone): Ein Aligner mit Zufallsgewichten würde die Merkmale verfälschen, und der DFC braucht Endknoten
ohne Nachfolger. Normierung wie im Deploy (hef_layout.NORM_MEAN/STD, im HEF bzw. in torch).
cs3darknet_s hat keine ImageNet-Gewichte; ersatzweise cs3darknet_focus_s (Focus-Stamm = Space-to-Depth, nicht
compile-getestet).

Kennzahlen (Holdout-Paare aus TartanAir_eval, GT disp = 80 / Tiefe):
  snr_*      Signal-Rausch-Abstand quantisiert gegen float (SDK_QUANTIZED gegen SDK_FP_OPTIMIZED) je Ausgang, dB.
             Misst nur den Quantisierungsverlust, nicht den Nutzen der Merkmale.
  wta_s4/s8  Matching ohne Training: Kosinus-Korrelation der normierten Merkmale links/rechts über alle
             Disparitäten bis 192 px, Gewinner nimmt alles. hit = Anteil Pixel mit Fehler ≤ eine Zelle (4 bzw. 8 px),
             epe in Vollbild-px. Je Variante in torch FP32 (export), float und quantisiert (quant).
             Zeigt, wie unterscheidbar die Merkmale für Stereo von Haus aus sind und wie viel davon die
             Quantisierung kostet. Vorsicht: Nach dem Training sehen die Merkmale anders aus – die Rangfolge hier
             ist ein Hinweis, kein Beweis. Entscheidend bleibt ein kurzes Stereo-Training (Proxy) je Kandidat.

Aufruf:
    conda activate stereo_wsl
    python quant_test_backbone.py export --tartan-eval ~/datasets/TartanAir_eval
    conda activate hailo8_dfc
    python quant_test_backbone.py quant --calib-dir <Ordner mit calib_left.npy>
Ergebnisse: <out>/export_quant.json, <out>/quant_test.json, je Variante <out>/<name>/backbone_q.har
"""

import argparse
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))
import hef_layout as hl                 # noqa: E402

PRETRAINED = {
    'mnv2_140':     'mobilenetv2_140.ra_in1k',
    'effnet_lite0': 'efficientnet_lite0.ra_in1k',
    'regnetx_004':  'regnetx_004.pycls_in1k',
    'regnetx_008':  'regnetx_008.pycls_in1k',
    'resnet18':     'resnet18.a1_in1k',
    'repvgg_a0':    'repvgg_a0.rvgg_in1k',
    'cs3darknet_s': 'cs3darknet_focus_s.ra4_e3600_r256_in1k',   # cs3darknet_s ohne ImageNet-Gewichte
}
DEFAULT = ['mnv2_140', 'resnet18', 'repvgg_a0', 'cs3darknet_s', 'regnetx_008']
OUTS = ['f_s4', 'f_s8', 'f_s16', 'f_s32']
STRIDES = (4, 8, 16, 32)
H, W = 480, 640
FB_TARTAN = 80.0
MAX_DISP = 192


# ------------------------------------------------------------------ Modell (stereo_wsl)
def build(name):
    import torch
    import torch.nn as nn
    import timm
    m = timm.create_model(PRETRAINED[name], pretrained=True, features_only=True, in_chans=1)
    red = m.feature_info.reduction()
    idx = [red.index(s) for s in STRIDES]
    m = timm.create_model(PRETRAINED[name], pretrained=True, features_only=True, in_chans=1, out_indices=idx)
    if 'repvgg' in name:                                        # Deploy-Form: nur 3×3-Conv + ReLU
        from timm.utils.model import reparameterize_model
        m = reparameterize_model(m)
    ch = m.feature_info.channels()

    class Wrap(nn.Module):
        def __init__(self):
            super().__init__()
            self.backbone = m
            self.align = nn.ModuleList()
            for c in ch:                                        # Einheitsmatrix: exakt, aber Endknoten
                conv = nn.Conv2d(c, c, 1, bias=False)
                conv.weight.data = torch.eye(c)[:, :, None, None]
                self.align.append(conv)

        def forward(self, x):
            f = self.backbone(x)
            return tuple(a(t) for a, t in zip(self.align, f))
    return Wrap().eval(), ch


# ------------------------------------------------------------------ Daten
def eval_pairs(root, n, seed):
    """Gleichmäßig über die Sequenzen von TartanAir_eval verteilte Paare (L, R uint8, gt float32 Vollbild-px)."""
    from stereo_eval_gt import find_sequences, load_sample
    seqs = find_sequences(os.path.expanduser(root))
    if not seqs:
        sys.exit(f"Keine Sequenzen mit image_left/image_right/depth_left unter {root}")
    items = [it for k in sorted(seqs) for it in seqs[k]]
    rng = np.random.default_rng(seed)
    pick = sorted(rng.choice(len(items), min(n, len(items)), replace=False))
    L, R, G = [], [], []
    for i in pick:
        l, r, g = load_sample(*items[i], 1.0)
        L.append(l), R.append(r), G.append(g)
    print(f"   {len(pick)} Paare aus {len(seqs)} Sequenzen ({root})")
    return np.stack(L), np.stack(R), np.stack(G).astype(np.float32)


# ------------------------------------------------------------------ Kennzahlen (numpy, beide Environments)
def wta_errors(fl, fr, stride, gt):
    """fl, fr: (h, w, C) float; gt: (480, 640) Vollbild-px → Fehler in Vollbild-px der gültigen Pixel."""
    fl = fl / (np.linalg.norm(fl, axis=-1, keepdims=True) + 1e-6)
    fr = fr / (np.linalg.norm(fr, axis=-1, keepdims=True) + 1e-6)
    h, w, _ = fl.shape
    best = np.full((h, w), -np.inf, np.float32)
    arg = np.zeros((h, w), np.int32)
    for d in range(MAX_DISP // stride):
        c = np.full((h, w), -np.inf, np.float32)
        c[:, d:] = np.einsum('ijc,ijc->ij', fl[:, d:], fr[:, :w - d])
        upd = c > best
        best[upd], arg[upd] = c[upd], d
    g = gt[stride // 2::stride, stride // 2::stride][:h, :w]
    xs = np.arange(w) * stride + stride // 2
    valid = (g > 0) & (g < MAX_DISP) & (xs[None, :] - g >= 0)
    return np.abs(arg * stride - g)[valid]


def wta_metrics(feats_l, feats_r, gt):
    """feats_*: Dict Ausgang → (N, h, w, C). Nur s4 und s8 (die Stereo-Eingänge)."""
    res = {}
    for o, s in (('f_s4', 4), ('f_s8', 8)):
        err = np.concatenate([wta_errors(feats_l[o][i], feats_r[o][i], s, gt[i]) for i in range(len(gt))])
        res[f'wta_{o[2:]}_hit'] = round(float((err <= s).mean() * 100), 2)
        res[f'wta_{o[2:]}_epe'] = round(float(err.mean()), 2)
    return res


def snr_db(ref, test):
    ref = np.asarray(ref, np.float64)
    noise = ((ref - np.asarray(test, np.float64)) ** 2).sum()
    return float('inf') if noise == 0 else round(float(10 * np.log10((ref ** 2).sum() / noise)), 2)


# ------------------------------------------------------------------ Teil 1: export (stereo_wsl)
def export(args):
    import torch
    import onnx
    import onnxsim
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    L, R, G = eval_pairs(args.tartan_eval, args.n_eval, args.seed)
    np.savez_compressed(os.path.join(args.out, 'eval_pairs.npz'), L=L, R=R, G=G)
    rows = []
    for name in args.variants:
        d = os.path.join(args.out, name)
        os.makedirs(d, exist_ok=True)
        w, ch = build(name)
        x = torch.randn(1, 1, H, W)
        raw = os.path.join(d, 'backbone_q.onnx')
        kw = {'dynamo': False} if 'dynamo' in __import__('inspect').signature(torch.onnx.export).parameters else {}
        with torch.no_grad():
            torch.onnx.export(w, (x,), raw, input_names=['input_layer1'], output_names=OUTS,
                              opset_version=13, do_constant_folding=True, **kw)
        sm, ok = onnxsim.simplify(onnx.load(raw))
        onnx.save(sm if ok else onnx.load(raw), os.path.join(d, 'backbone_q_simplified.onnx'))
        # FP32-Referenz in torch (gleiche Normierung wie im HEF)
        w = w.to(dev)
        feats = {}
        with torch.no_grad():
            for side, imgs in (('l', L), ('r', R)):
                out = {o: [] for o in OUTS[:2]}
                for img in imgs:
                    t = torch.from_numpy(((img.astype(np.float32) - hl.NORM_MEAN) / hl.NORM_STD)[None, None]).to(dev)
                    f = w(t)
                    for o, a in zip(OUTS[:2], f[:2]):
                        out[o].append(a[0].permute(1, 2, 0).float().cpu().numpy())
                feats[side] = {o: np.stack(v) for o, v in out.items()}
        row = {'variant': name, 'weights': PRETRAINED[name], 'channels': list(ch),
               **wta_metrics(feats['l'], feats['r'], G)}
        rows.append(row)
        print(f"   {name:13} {PRETRAINED[name]:40} Kanäle {ch}  torch FP32: s4 hit {row['wta_s4_hit']} % "
              f"epe {row['wta_s4_epe']}  s8 hit {row['wta_s8_hit']} % epe {row['wta_s8_epe']}")
        del w
        if dev == 'cuda':
            torch.cuda.empty_cache()
    with open(os.path.join(args.out, 'export_quant.json'), 'w') as f:
        json.dump(rows, f, indent=2)


# ------------------------------------------------------------------ Teil 2: quant (hailo8_dfc)
def by_stride(res):
    """Emulator-Ausgänge (Liste NHWC) nach Auflösung sortiert → Dict f_s4 … f_s32."""
    res = sorted(res, key=lambda a: -a.shape[1])
    return dict(zip(OUTS, res))


def infer(runner, ctx_type, name_in, imgs, batch):
    with runner.infer_context(ctx_type) as ctx:
        try:
            res = runner.infer(ctx, {name_in: imgs}, batch_size=batch)
        except TypeError:
            res = runner.infer(ctx, {name_in: imgs})
    if isinstance(res, dict):
        res = list(res.values())
    elif isinstance(res, np.ndarray):
        res = [res]
    return by_stride([np.asarray(a, np.float32) for a in res])


def quant(args):
    from hailo_sdk_client import ClientRunner, InferenceContext
    import step3_quantize_compile as s3
    from compile_test_backbone import end_nodes
    ev = np.load(os.path.join(args.out, 'eval_pairs.npz'))
    L, R, G = ev['L'], ev['R'], ev['G']
    calib = np.load(os.path.join(args.calib_dir, 'calib_left.npy'), mmap_mode='r')
    n_calib = min(args.n_calib, len(calib))
    calib = np.asarray(calib[:n_calib]).astype(np.float32)
    if calib.ndim == 4 and calib.shape[1] == 1:                 # alter Satz (N, 1, 480, 640)
        calib = calib[:, 0]
    calib = calib[..., None]
    print(f"   Kalibrierung: {n_calib} Bilder aus {args.calib_dir}, Auswertung: {len(G)} Paare, --opt {args.opt}")
    ref = {r['variant']: r for r in json.load(open(os.path.join(args.out, 'export_quant.json')))}
    rows = []
    for name in args.variants:
        d = os.path.join(args.out, name)
        src = os.path.join(d, 'backbone_q_simplified.onnx')
        if not os.path.exists(src):
            print(f"   {name}: {src} fehlt – erst export")
            continue
        print("\n" + "=" * 70 + f"\n{name}\n" + "=" * 70)
        t0 = time.time()
        row = {'variant': name, 'weights': PRETRAINED[name], 'opt': args.opt, 'n_calib': n_calib}
        try:
            runner = ClientRunner(hw_arch='hailo8')
            runner.translate_onnx_model(src, 'hexapod_v5_backbone_simplified', start_node_names=['input_layer1'],
                                        end_node_names=end_nodes(src),
                                        net_input_shapes={'input_layer1': [1, 1, H, W]})
            har_inputs, hn = s3.input_map(runner, 'backbone', strict=False)
            alls = os.path.join(d, 'backbone_q_script.alls')
            s3.write_alls(alls, 'backbone', hn, har_inputs, args.opt, n_calib)
            runner.load_model_script(alls)
            runner.optimize({har_inputs['input_layer1']: calib})
            runner.save_har(os.path.join(d, 'backbone_q.har'))
            name_in = har_inputs['input_layer1']
            ev_imgs = {s: x.astype(np.float32)[..., None] for s, x in (('l', L), ('r', R))}
            fp = {s: infer(runner, InferenceContext.SDK_FP_OPTIMIZED, name_in, x, args.batch)
                  for s, x in ev_imgs.items()}
            q = {s: infer(runner, InferenceContext.SDK_QUANTIZED, name_in, x, args.batch)
                 for s, x in ev_imgs.items()}
            for o in OUTS:
                row[f'snr_{o[2:]}'] = snr_db(np.concatenate([fp['l'][o], fp['r'][o]]),
                                             np.concatenate([q['l'][o], q['r'][o]]))
            row.update({f'fp_{k}': v for k, v in wta_metrics(fp['l'], fp['r'], G).items()})
            row.update({f'q_{k}': v for k, v in wta_metrics(q['l'], q['r'], G).items()})
            row.update({f'torch_{k}': v for k, v in ref.get(name, {}).items() if k.startswith('wta_')})
            row['ok'] = True
        except Exception as e:
            row['ok'], row['error'] = False, repr(e)[:400]
            print(f"   FEHLER: {e!r}"[:400])
        row['minutes'] = round((time.time() - t0) / 60, 1)
        rows.append(row)
        if row['ok']:
            print(f"   SNR dB s4/s8/s16/s32: {row['snr_s4']} / {row['snr_s8']} / {row['snr_s16']} / {row['snr_s32']}")
            print(f"   WTA s4 hit % torch/float/quant: {row.get('torch_wta_s4_hit')} / {row['fp_wta_s4_hit']} / "
                  f"{row['q_wta_s4_hit']}   s8: {row.get('torch_wta_s8_hit')} / {row['fp_wta_s8_hit']} / "
                  f"{row['q_wta_s8_hit']}   ({row['minutes']} min)")
        with open(os.path.join(args.out, 'quant_test.json'), 'w') as f:
            json.dump(rows, f, indent=2)
    print("\nVariante       SNR s4  s8    s16   s32  | WTA s4 hit float→quant | s8 hit float→quant")
    for r in rows:
        if r['ok']:
            print(f"{r['variant']:14} {r['snr_s4']:5}  {r['snr_s8']:5} {r['snr_s16']:5} {r['snr_s32']:5} | "
                  f"{r['fp_wta_s4_hit']:6} → {r['q_wta_s4_hit']:6}        | {r['fp_wta_s8_hit']:6} → {r['q_wta_s8_hit']:6}")
        else:
            print(f"{r['variant']:14} ❌ {r['error'][:80]}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('step', choices=['export', 'quant'])
    ap.add_argument('--out', default=os.path.expanduser('~/slarc_models/quant_test_bb'))
    ap.add_argument('--variants', nargs='+', default=DEFAULT, choices=list(PRETRAINED))
    ap.add_argument('--tartan-eval', help='TartanAir_eval-Wurzel (export)')
    ap.add_argument('--n-eval', type=int, default=32, help='Auswertungspaare')
    ap.add_argument('--calib-dir', help='Ordner mit calib_left.npy aus step2 (quant)')
    ap.add_argument('--n-calib', type=int, default=1024)
    ap.add_argument('--opt', type=int, default=2, help='optimization_level wie im Deploy')
    ap.add_argument('--batch', type=int, default=8, help='Stapelgröße der Emulation')
    ap.add_argument('--seed', type=int, default=0)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    if args.step == 'export':
        if not args.tartan_eval:
            sys.exit('--tartan-eval fehlt')
        export(args)
    else:
        if not args.calib_dir:
            sys.exit('--calib-dir fehlt')
        quant(args)


if __name__ == '__main__':
    main()
