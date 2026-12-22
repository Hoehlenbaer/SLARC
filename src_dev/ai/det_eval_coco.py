"""
det_eval_coco.py — Detection gegen echte COCO-Labels: FP32 gegen quantisiert (WSL)

Version 1.1 (22.12.2026)
    1.1: Detection bekommt alle Geometry-Ausgänge (optional disp_s4 für den Seg-Decoder, compare_hef_fp32 1.4).

Anlass: compare_hef_fp32.py zeigt quantisiert nur 199 von 394 FP32-Detektionen gleich. Ob die Erkennung dadurch
schlechter wird, sagt nur ein Vergleich gegen Labels. Hier: mAP auf COCO val2017 für die 41 Klassen des Modells
(40 ROBOT_CAT_IDS + "unknown" für alle übrigen COCO-Kategorien, wie im Training).

Varianten:
    fp32     ONNX-Kette aus Schritt 1 (Gewichte wie die HEFs)
    chain_q  alle drei HAR quantisiert emuliert (SDK_QUANTIZED, trifft laut Messung vom 07.12.2026 die HEF)
    det_q    nur die Detection quantisiert, Eingänge FP32 → Anteil der Backbone = chain_q gegen det_q

Kennzahlen: AP50 und AP50-95 (COCO-Stil, 101 Punkte, je Klasse, gemittelt über Klassen mit Labels),
dazu bei der Betriebsschwelle --conf Precision / Recall. Dekodierung 'train' wie im Loss, NMS je Klasse.
Bilder wie im Training: Farbe → 640×480 ohne Seitenverhältnis → grau; Boxen entsprechend skaliert.
iscrowd-Boxen werden ignoriert (weder Treffer noch Fehlalarm).

Usage (WSL, src_dev/ai, Environment mit DFC und onnxruntime, z. B. hailo8_dfc):
    python det_eval_coco.py --coco ~/datasets/coco --onnx-dir ~/slarc_models/V5.3B \\
        --har-dir ~/slarc_models/V5.3B --n 500
"""

import argparse
import json
import os
import sys
from collections import defaultdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import det_decode as dd  # noqa: E402
from compare_hef_fp32 import OnnxRef, HarQuant, load_gray, stack, YOLO  # noqa: E402

IOUS = np.arange(0.5, 0.96, 0.05)


def load_gt(coco_root, n, seed):
    ann_path = os.path.join(coco_root, 'annotations', 'instances_val2017.json')
    js = json.load(open(ann_path))
    imgs = {im['id']: im for im in js['images']}
    per = defaultdict(list)
    for a in js['annotations']:
        per[a['image_id']].append(a)
    ids = sorted(i for i in imgs if per[i])                     # nur Bilder mit Labels
    rng = np.random.default_rng(seed)
    ids = sorted(rng.choice(ids, min(n, len(ids)), replace=False).tolist())
    items = []
    for i in ids:
        im = imgs[i]
        sx, sy = dd.IMG_W / im['width'], dd.IMG_H / im['height']
        boxes, cls, crowd = [], [], []
        for a in per[i]:
            x, y, w, h = a['bbox']
            if w * sx < 1 or h * sy < 1:
                continue
            boxes.append([x * sx, y * sy, (x + w) * sx, (y + h) * sy])
            cls.append(dd.COCO_TO_ROBOT.get(a['category_id'], dd.UNKNOWN_CLASS_ID))
            crowd.append(bool(a.get('iscrowd', 0)))
        items.append({'id': i, 'path': os.path.join(coco_root, 'val2017', im['file_name']),
                      'boxes': np.array(boxes, np.float32).reshape(-1, 4), 'cls': np.array(cls, int),
                      'crowd': np.array(crowd, bool)})
    return items


def iou_matrix(a, b):
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    x1 = np.maximum(a[:, None, 0], b[None, :, 0]); y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2]); y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area = lambda r: (r[:, 2] - r[:, 0]) * (r[:, 3] - r[:, 1])
    return inter / (area(a)[:, None] + area(b)[None, :] - inter + 1e-9)


class APAcc:
    """Sammelt je Klasse Scores und Treffer für alle IoU-Schwellen."""

    def __init__(self):
        self.scores = defaultdict(list)
        self.tp = defaultdict(list)                  # je Detektion: bool-Vektor über IOUS
        self.n_gt = defaultdict(int)

    def add(self, det, gt):
        b, s, c = det
        for k in np.unique(np.concatenate([c, gt['cls']])).astype(int):
            gm = gt['cls'] == k
            gb, gcrowd = gt['boxes'][gm], gt['crowd'][gm]
            self.n_gt[k] += int((~gcrowd).sum())
            dm = c == k
            db, ds = b[dm], s[dm]
            order = np.argsort(-ds)
            db, ds = db[order], ds[order]
            ious = iou_matrix(db, gb)
            used = np.zeros((len(IOUS), len(gb)), bool)
            for j in range(len(db)):
                hit = np.zeros(len(IOUS), bool)
                ignore = False
                for t_i, thr in enumerate(IOUS):
                    best, bi = thr, -1
                    for g in range(len(gb)):
                        if used[t_i, g] and not gcrowd[g]:
                            continue
                        if ious[j, g] >= best and not gcrowd[g]:
                            best, bi = ious[j, g], g
                    if bi >= 0:
                        used[t_i, bi] = True
                        hit[t_i] = True
                    elif t_i == 0 and any(ious[j, g] >= thr for g in range(len(gb)) if gcrowd[g]):
                        ignore = True
                if ignore and not hit[0]:
                    continue
                self.scores[k].append(ds[j])
                self.tp[k].append(hit)

    def ap(self):
        res = {}
        for k in sorted(self.n_gt):
            if self.n_gt[k] == 0:
                continue
            s = np.array(self.scores[k])
            tp = np.array(self.tp[k]).reshape(-1, len(IOUS))
            order = np.argsort(-s)
            tp = tp[order]
            aps = []
            for t_i in range(len(IOUS)):
                ctp = np.cumsum(tp[:, t_i]); cfp = np.cumsum(~tp[:, t_i])
                rec = ctp / self.n_gt[k]
                prec = ctp / np.maximum(ctp + cfp, 1)
                for i in range(len(prec) - 2, -1, -1):          # monoton fallend machen
                    prec[i] = max(prec[i], prec[i + 1])
                rs = np.linspace(0, 1, 101)
                idx = np.searchsorted(rec, rs, side='left')
                p = np.array([prec[i] if i < len(prec) else 0.0 for i in idx])
                aps.append(float(p.mean()))
            res[k] = aps
        return res


def pr_at(acc_list, conf):
    """Precision / Recall bei IoU 0,5 und Score ≥ conf über alle Klassen."""
    tp = fp = n_gt = 0
    for k in acc_list.n_gt:
        s = np.array(acc_list.scores[k]); t = np.array(acc_list.tp[k]).reshape(-1, len(IOUS))
        m = s >= conf if s.size else np.zeros(0, bool)
        tp += int(t[m, 0].sum()) if s.size else 0
        fp += int((~t[m, 0]).sum()) if s.size else 0
        n_gt += acc_list.n_gt[k]
    return tp / max(tp + fp, 1), tp / max(n_gt, 1), tp + fp


def main():
    ap = argparse.ArgumentParser(description='Detection gegen COCO-Labels: FP32 gegen quantisiert')
    ap.add_argument('--coco', required=True, help='COCO-Wurzel mit val2017/ und annotations/')
    ap.add_argument('--onnx-dir', required=True)
    ap.add_argument('--har-dir', help='HAR aus Schritt 3 (ohne: nur FP32)')
    ap.add_argument('--har', action='append', default=[], metavar='TEIL=PFAD', help='einzelne HAR ersetzen')
    ap.add_argument('--n', type=int, default=500, help='Anzahl Bilder aus val2017 (mit Labels)')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--chunk', type=int, default=32, help='Bilder je Emulationsdurchgang (Speicher)')
    ap.add_argument('--batch', type=int, default=8)
    ap.add_argument('--conf', type=float, default=0.30, help='Betriebsschwelle für Precision/Recall')
    ap.add_argument('--conf-map', type=float, default=0.01, help='Schwelle für mAP (niedrig)')
    ap.add_argument('--tag', default='')
    ap.add_argument('--json', default=None)
    args = ap.parse_args()
    coco = os.path.expanduser(args.coco)
    overrides = dict(h.split('=', 1) for h in args.har)

    items = load_gt(coco, args.n, args.seed)
    print(f"{len(items)} Bilder aus val2017, {sum(len(it['cls']) for it in items)} Boxen")
    onnx = OnnxRef(args.onnx_dir)
    har = HarQuant(os.path.expanduser(args.har_dir), overrides) if args.har_dir else None
    if har:
        har.batch = args.batch
    variants = ['fp32'] + (['chain_q', 'det_q'] if har else [])
    acc = {v: APAcc() for v in variants}

    def dets(det_dict, i):
        return dd.decode({k: det_dict[k][i] for k in YOLO}, variant='train', conf_thr=args.conf_map,
                         per_class_nms=True, max_det=100)

    for c0 in range(0, len(items), args.chunk):
        part = items[c0:c0 + args.chunk]
        grays = [load_gray(it['path']) for it in part]
        fp = [onnx.run(g, g) for g in grays]
        FDET = stack([f[3] for f in fp])
        for i, it in enumerate(part):
            acc['fp32'].add(dets(FDET, i), it)
        if har:
            G = np.stack(grays)
            ql = har.backbone(G)
            qgeo = har.geometry(ql, ql)
            qdet = har.detection(ql, qgeo)
            FBL = stack([f[0] for f in fp]); FGEO = stack([f[2] for f in fp])
            gdet = har.detection(FBL, FGEO)
            for i, it in enumerate(part):
                acc['chain_q'].add(dets(qdet, i), it)
                acc['det_q'].add(dets(gdet, i), it)
        print(f"   {min(c0 + args.chunk, len(items))}/{len(items)}", flush=True)

    res = {}
    print(f"\n== COCO val2017, {len(items)} Bilder, 41 Klassen (Dekodierung train, NMS je Klasse)")
    print(f"   {'Variante':<9} {'AP50':>6} {'AP50-95':>8} | bei Score ≥ {args.conf}: {'Precision':>9} {'Recall':>7} {'Boxen':>6}")
    per_class = {}
    for v in variants:
        aps = acc[v].ap()
        ap50 = float(np.mean([a[0] for a in aps.values()])) * 100
        ap5095 = float(np.mean([np.mean(a) for a in aps.values()])) * 100
        p, r, nb = pr_at(acc[v], args.conf)
        res[v] = {'AP50': ap50, 'AP50_95': ap5095, 'precision': p * 100, 'recall': r * 100, 'n_boxes': nb,
                  'n_classes': len(aps)}
        per_class[v] = {dd.CLASS_NAMES[k]: a[0] * 100 for k, a in aps.items()}
        print(f"   {v:<9} {ap50:6.1f} {ap5095:8.1f} | {'':>14}{p * 100:9.1f} {r * 100:7.1f} {nb:6d}")
    if 'chain_q' in per_class:
        diff = sorted(((per_class['chain_q'][n] - per_class['fp32'][n], n, acc['fp32'].n_gt[dd.CLASS_NAMES.index(n)])
                       for n in per_class['fp32']), key=lambda x: x[0])
        print("\n   AP50 quantisiert − FP32, größte Verluste (Klasse, Labels):")
        for d, n, g in diff[:8]:
            print(f"      {n:<15} {d:+6.1f}  ({g})")
    out = args.json or f"det_eval_coco{'_' + args.tag if args.tag else ''}.json"
    json.dump({'tag': args.tag, 'n_images': len(items), 'seed': args.seed, 'conf': args.conf,
               'har_overrides': overrides, 'results': res, 'per_class_ap50': per_class}, open(out, 'w'), indent=2)
    print(f"\nJSON: {out}")


if __name__ == '__main__':
    main()
