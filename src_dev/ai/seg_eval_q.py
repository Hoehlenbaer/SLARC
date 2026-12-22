"""
seg_eval_q.py — Segmentierung gegen Labels: FP32 gegen quantisiert (WSL)

Version 1.0 (22.12.2026)

Anlass: Head-Tuning Variante A (Seg-Decoder mit disp_s4) bringt in FP32 STEP-IoU auf TartanGround +3,3 Pp.
compare_hef_fp32.py misst die Seg nur gegen FP32 (Anteil gleicher Pixel). Ob der Gewinn die Quantisierung
übersteht, zeigt nur ein Vergleich gegen Labels – hier mit denselben Auswertungssätzen und Kennzahlen wie im
Training (FusedHexapodModel_V5_3-Tuning.py, evaluate: seg/segT, 6 und 5 Klassen, IoU WALKABLE/STEP/BLOCKED).

Zwei Schritte, weil die Labels das Training-Environment brauchen (Datensätze, SegFormer-Teacher) und die
Emulation das DFC-Environment:

  1. export (stereo_wsl): Auswertungssätze wie im Training erzeugen (Einstellungen aus einem Checkpoint,
     tuning_config) und als npz speichern: Bilder links/rechts (uint8), seg und segT auf s4 (120×160).
       python seg_eval_q.py export --checkpoint …/checkpoint_v5_3_last.pth --out ~/seg_eval_sets.npz

  2. eval (hailo8_dfc): FP32 (ONNX) und quantisiert (HAR, SDK_QUANTIZED) auf diesen Bildern auswerten.
       python seg_eval_q.py eval --data ~/seg_eval_sets.npz --onnx-dir ~/slarc_models/V5.4A \\
           --har-dir ~/slarc_models/V5.4A --tag V5.4A

Varianten: fp32 (ONNX-Kette), chain_q (alle drei HAR quantisiert), det_q (nur Detection quantisiert,
Backbone/Geometry FP32). Die FP32-Werte müssen die Trainingsauswertung treffen (bis auf Export-Rundung);
das ist die Kontrolle, dass Labels und Bilder stimmen.
"""
import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

SEG_CLASS_NAMES = ['WALKABLE', 'STEP', 'WALL', 'OBSTACLE', 'VOID', 'TERRAIN']   # wie Tuning-Skript
SEG5_NAMES = ['WALKABLE', 'STEP', 'BLOCKED', 'VOID', 'TERRAIN']
SEG5_MAP = np.array([0, 1, 2, 2, 3, 4], dtype=np.int64)
GRAY_MEAN, GRAY_STD = 0.449, 0.226                                    # Normierung im Training


# =====================================================================
# 1. EXPORT (Training-Environment)
# =====================================================================
def export(args):
    import importlib.util
    import torch
    p = os.path.join(HERE, 'training', 'FusedHexapodModel_V5_3-Tuning.py')
    spec = importlib.util.spec_from_file_location('T', p)
    T = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(T)
    if T.SEG_CLASS_NAMES != SEG_CLASS_NAMES:
        sys.exit(f"Klassen im Tuning-Skript geändert: {T.SEG_CLASS_NAMES}")
    ck = torch.load(os.path.expanduser(args.checkpoint), map_location='cpu', weights_only=False)
    T.CONFIG.update(ck.get('tuning_config') or {})                   # Datenpfade, Label-Einstellungen
    if args.n:
        T.CONFIG['eval_pairs'] = args.n
    del ck
    D = T.load_data()
    out = {}
    for key, items in D['eval_sets'].items():
        to_u8 = lambda t: np.clip(np.rint((t[0].numpy() * GRAY_STD + GRAY_MEAN) * 255), 0, 255).astype(np.uint8)
        out[f'{key}_left'] = np.stack([to_u8(it['left']) for it in items])
        out[f'{key}_right'] = np.stack([to_u8(it['right']) for it in items])
        out[f'{key}_seg'] = np.stack([it['seg'] for it in items]).astype(np.uint8)
        if all('segT' in it for it in items):
            out[f'{key}_segT'] = np.stack([it['segT'] for it in items]).astype(np.uint8)
        print(f"   {key}: {len(items)} Paare" + (" mit segT" if f'{key}_segT' in out else " (ohne segT)"))
    out['meta'] = np.array(json.dumps({'checkpoint': args.checkpoint, 'eval_pairs': T.CONFIG['eval_pairs'],
                                       'step_riser': T.CONFIG.get('step_riser')}))
    path = os.path.expanduser(args.out)
    np.savez_compressed(path, **out)
    print(f"💾 {path}")


# =====================================================================
# 2. AUSWERTUNG (DFC-Environment)
# =====================================================================
def merge5(logits):
    """[N, H, W, 6] → [N, H, W, 5]: WALL und OBSTACLE per logsumexp (wie merge_seg_logits)."""
    a, b = logits[..., 2], logits[..., 3]
    m = np.maximum(a, b)
    blocked = m + np.log(np.exp(a - m) + np.exp(b - m))
    return np.concatenate([logits[..., 0:2], blocked[..., None], logits[..., 4:6]], axis=-1)


def seg_metrics(logits, labels_by_tag):
    """Kennzahlen wie evaluate() im Tuning-Skript; logits [N, 120, 160, 6], labels [N, 120, 160] (255 = ignorieren)."""
    sp = logits.argmax(-1).ravel()
    sp5 = merge5(logits).argmax(-1).ravel()
    res = {}
    for tag, lab in labels_by_tag.items():
        sg = lab.astype(np.int64).ravel()
        keep = sg != 255
        pp, gg = sp[keep], sg[keep]
        ious = {n: np.sum((pp == c) & (gg == c)) / max(np.sum((pp == c) | (gg == c)), 1)
                for c, n in enumerate(SEG_CLASS_NAMES) if np.sum(gg == c) > 0}
        res[f'{tag}_acc'] = float((pp == gg).mean() * 100)
        res[f'{tag}_miou'] = float(np.mean(list(ious.values())) * 100) if ious else float('nan')
        for n in SEG_CLASS_NAMES:
            if n in ious:
                res[f'{tag}_iou_{n.lower()}'] = float(ious[n] * 100)
        pp5, gg5 = sp5[keep], SEG5_MAP[gg]
        ious5 = {n: np.sum((pp5 == c) & (gg5 == c)) / max(np.sum((pp5 == c) | (gg5 == c)), 1)
                 for c, n in enumerate(SEG5_NAMES) if np.sum(gg5 == c) > 0}
        res[f'{tag}5_miou'] = float(np.mean(list(ious5.values())) * 100) if ious5 else float('nan')
        res[f'{tag}5_acc'] = float((pp5 == gg5).mean() * 100)
        if 'BLOCKED' in ious5:
            res[f'{tag}5_iou_blocked'] = float(ious5['BLOCKED'] * 100)
    return res


def run_eval(args):
    from compare_hef_fp32 import OnnxRef, HarQuant, stack
    data = np.load(os.path.expanduser(args.data))
    sets = sorted({k.rsplit('_', 1)[0] for k in data.files if k.endswith('_left')})
    onnx = OnnxRef(os.path.expanduser(args.onnx_dir))
    har = None
    if args.har_dir:
        har = HarQuant(os.path.expanduser(args.har_dir), {})
        har.batch = args.batch
    variants = ['fp32'] + (['chain_q', 'det_q'] if har else [])
    results = {}
    for s in sets:
        L, R = data[f'{s}_left'], data[f'{s}_right']
        labels = {t: data[f'{s}_{t}'] for t in ('seg', 'segT') if f'{s}_{t}' in data.files}
        n = len(L) if not args.n else min(args.n, len(L))
        logits = {v: [] for v in variants}
        print(f"\n== {s}: {n} Paare, Labels {sorted(labels)}", flush=True)
        for c0 in range(0, n, args.chunk):
            c1 = min(c0 + args.chunk, n)
            fp = [onnx.run(L[i], R[i]) for i in range(c0, c1)]
            logits['fp32'].append(stack([f[3] for f in fp])['seg'])
            if har:
                ql, qr = har.backbone(L[c0:c1]), har.backbone(R[c0:c1])
                qgeo = har.geometry(ql, qr)
                logits['chain_q'].append(har.detection(ql, qgeo)['seg'])
                FBL, FGEO = stack([f[0] for f in fp]), stack([f[2] for f in fp])
                logits['det_q'].append(har.detection(FBL, FGEO)['seg'])
                del ql, qr, qgeo, FBL, FGEO
            print(f"   {c1}/{n}", flush=True)
        lab = {t: v[:n] for t, v in labels.items()}
        results[s] = {}
        for v in variants:
            lg = np.concatenate(logits[v]).astype(np.float32)
            if lg.shape[1:3] != (120, 160):
                sys.exit(f"seg hat Form {lg.shape[1:]}, erwartet 120×160×6")
            results[s][v] = seg_metrics(lg, lab)
            if v != 'fp32':                                             # gleiche Pixel gegen FP32
                ref = np.concatenate(logits['fp32']).argmax(-1)
                results[s][v]['same_as_fp32'] = float((lg.argmax(-1) == ref).mean() * 100)

    keys = ['segT5_miou', 'segT_miou', 'segT_iou_walkable', 'segT_iou_step', 'segT5_iou_blocked',
            'seg5_miou', 'seg_iou_step', 'same_as_fp32']
    print(f"\n== Seg gegen Labels, Versuch {args.tag}")
    print(f"   {'Satz':<4} {'Variante':<8} " + " ".join(f"{k:>18}" for k in keys))
    for s, r in results.items():
        for v, m in r.items():
            print(f"   {s:<4} {v:<8} " + " ".join(f"{m[k]:18.2f}" if k in m else f"{'–':>18}" for k in keys))
    print("\nLesart: fp32 muss die Trainingsauswertung treffen (Kontrolle der Labels); chain_q = Pi-Kette "
          "(Emulation trifft die HEF laut 07.12./20.12.); det_q = Anteil der Detection-HEF.")
    path = f'seg_eval_q_{args.tag}.json'
    with open(path, 'w') as f:
        json.dump({'tag': args.tag, 'data': args.data, 'onnx_dir': args.onnx_dir, 'har_dir': args.har_dir,
                   'results': results}, f, indent=2)
    print(f"JSON: {path}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    e = sub.add_parser('export', help='Auswertungssätze mit Labels speichern (stereo_wsl)')
    e.add_argument('--checkpoint', required=True, help='Checkpoint mit tuning_config (Datenpfade, Labels)')
    e.add_argument('--out', default='~/seg_eval_sets.npz')
    e.add_argument('--n', type=int, default=0, help='Paare je Satz (0 = eval_pairs aus dem Checkpoint)')
    v = sub.add_parser('eval', help='FP32 gegen quantisiert (hailo8_dfc)')
    v.add_argument('--data', default='~/seg_eval_sets.npz')
    v.add_argument('--onnx-dir', required=True)
    v.add_argument('--har-dir', help='ohne: nur FP32')
    v.add_argument('--tag', default='test')
    v.add_argument('--n', type=int, default=0, help='nur die ersten N Paare je Satz')
    v.add_argument('--chunk', type=int, default=32, help='Paare je Durchgang (Speicher)')
    v.add_argument('--batch', type=int, default=8, help='Stapel der Emulation')
    args = ap.parse_args()
    export(args) if args.cmd == 'export' else run_eval(args)


if __name__ == '__main__':
    main()
