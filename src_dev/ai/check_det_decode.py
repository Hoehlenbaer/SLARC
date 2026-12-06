"""
check_det_decode.py — Prüft die Dekodierung der YOLO-Köpfe gegen die FP32-Referenz (WSL)

Version 1.0 (06.12.2026)

Frage: Liefert die Dekodierung plausible Boxen, und stimmen die Hailo-Ausgänge kanalweise mit dem
Modell überein (Kanalreihenfolge [reg 4 | obj 1 | cls 41], Segmentierung getrennt)?

Ablauf je Bild:
    1. FP32-Referenz mit der ONNX-Kette des Deploy-Notebooks (V5.2: Backbone L/R → Geometry →
       Detection; Eingang (grau − 114,495) / 57,63 wie die normalization im Backbone-HEF).
    2. Optional Hailo-Ausgaben aus benchmark_hailo_V6.py --dump (Pi): Vergleich je Kanal
       (Korrelation, relativer Fehler) und Prüfung der Kanalreihenfolge (bester Partner je Kanal).
    3. Dekodierung mit beiden Varianten aus det_decode.py ('train' = Codierung aus dem Loss,
       'viz' = Formel der Trainings-Visualisierung), Zahl der Detektionen.
    4. Optional COCO-Ground-Truth (--coco-ann): Precision/Recall bei IoU ≥ 0,5, gleiche Klasse
       (Klassen wie im Training: 40 COCO-Klassen, Rest → "unknown").
    5. Vergleichsbilder (--out): GT | ONNX train | ONNX viz | Hailo train.

Bilder werden wie im Training geladen (Farbe → 640×480 ohne Rand → grau). Einzelbilder (COCO):
links = rechts; dann ist nur die Detection aussagekräftig.

Voraussetzung: onnxruntime, numpy, opencv (für Bilder). Die ONNX-Dateien müssen der Export sein,
aus dem die V5.2-HEFs kompiliert wurden (Ordner onnx_split des Deploy-Notebooks).

Usage (WSL, in src_dev/ai):
    python check_det_decode.py --mono test_images/coco --coco-ann ../datasets/coco/annotations/instances_train2017.json
    python check_det_decode.py --mono test_images/coco --pairs test_images/tartan \\
        --hailo-dump hefs/dump --out det_check
    python check_det_decode.py --onnx-dir <Ordner mit hexapod_v5_*_simplified.onnx> ...
"""

import argparse
import json
import os
import sys

import numpy as np

try:
    import cv2
except ImportError:
    cv2 = None

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import det_decode as dd  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_ONNX_DIR = os.path.join(HERE, 'V5.2_corr_stereo_focused_3hef_trained-deploy', 'onnx_split')
NORM_MEAN, NORM_STD = 114.495, 57.630          # backbone_script.alls: normalization
IMG_EXT = ('.png', '.jpg', '.jpeg')
ROLES_BY_SHAPE = {(60, 80, 46): 'yolo_s8', (30, 40, 46): 'yolo_s16', (15, 20, 46): 'yolo_s32',
                  (120, 160, 6): 'seg', (120, 160, 3): 'normals'}


# =====================================================================
# BILDER
# =====================================================================
def load_gray(path):
    a = cv2.imread(path, cv2.IMREAD_COLOR)
    if a is None:
        sys.exit(f"Bild nicht lesbar: {path}")
    if a.shape[:2] != (dd.IMG_H, dd.IMG_W):
        orig = a.shape[:2]
        a = cv2.resize(a, (dd.IMG_W, dd.IMG_H))
    else:
        orig = a.shape[:2]
    return cv2.cvtColor(a, cv2.COLOR_BGR2GRAY), orig


def collect_images(args):
    """Liste (name, pfad_l, pfad_r_oder_None)."""
    items = []
    paired = set()
    if args.pairs:
        for f in sorted(os.listdir(args.pairs)):
            stem, ext = os.path.splitext(f)
            if ext.lower() not in IMG_EXT:
                continue
            for lt, rt in (('left', 'right'), ('l', 'r')):
                if stem.endswith(lt):
                    r = os.path.join(args.pairs, stem[:-len(lt)] + rt + ext)
                    if os.path.exists(r):
                        items.append((stem[:-len(lt)].rstrip('_-') or stem, os.path.join(args.pairs, f), r))
                        paired.update({os.path.join(args.pairs, f), r})
                    break
    if args.mono:
        for f in sorted(os.listdir(args.mono)):
            p = os.path.join(args.mono, f)
            if os.path.splitext(f)[1].lower() in IMG_EXT and p not in paired:
                items.append((os.path.splitext(f)[0], p, None))
    return items


# =====================================================================
# ONNX-REFERENZ
# =====================================================================
class OnnxChain:
    def __init__(self, onnx_dir):
        import onnxruntime as ort
        self.s = {}
        for part in ('backbone', 'geometry', 'detection'):
            for name in (f'hexapod_v5_{part}_simplified.onnx', f'hexapod_v5_{part}.onnx'):
                p = os.path.join(onnx_dir, name)
                if os.path.exists(p):
                    self.s[part] = ort.InferenceSession(p, providers=['CPUExecutionProvider'])
                    print(f"   ONNX {part}: {p}")
                    break
            else:
                sys.exit(f"ONNX für {part} fehlt in {onnx_dir} (erwartet hexapod_v5_{part}[_simplified].onnx)")

    def _backbone(self, gray):
        x = ((gray.astype(np.float32) - NORM_MEAN) / NORM_STD)[None, None]
        sess = self.s['backbone']
        outs = sess.run(None, {sess.get_inputs()[0].name: x})
        names = [o.name for o in sess.get_outputs()]
        d = dict(zip(names, outs))
        if all(k in d for k in ('f_s4', 'f_s8', 'f_s16', 'f_s32')):
            return d
        by_h = sorted(outs, key=lambda a: -a.shape[2])          # Fallback: nach Auflösung
        return dict(zip(('f_s4', 'f_s8', 'f_s16', 'f_s32'), by_h))

    @staticmethod
    def _feed(sess, values):
        feed = {}
        for i in sess.get_inputs():
            if i.name not in values:
                sys.exit(f"ONNX-Eingang {i.name} unbekannt (erwartet: {list(values)})")
            feed[i.name] = values[i.name]
        return feed

    def run(self, gray_l, gray_r):
        """Ausgaben als Dict Rolle → Array HWC (float32)."""
        fl = self._backbone(gray_l)
        fr = self._backbone(gray_r) if gray_r is not None else fl
        g = self.s['geometry']
        g_out = g.run(None, self._feed(g, {'f_s4_l': fl['f_s4'], 'f_s8_l': fl['f_s8'],
                                           'f_s4_r': fr['f_s4'], 'f_s8_r': fr['f_s8']}))
        g_out = dict(zip([o.name for o in g.get_outputs()], g_out))
        d = self.s['detection']
        d_out = d.run(None, self._feed(d, {'f_s4_l': fl['f_s4'], 'f_s8_l': fl['f_s8'],
                                           'f_s16_l': fl['f_s16'], 'f_s32_l': fl['f_s32'],
                                           'normals_s4': g_out['normals_s4']}))
        d_out = dict(zip([o.name for o in d.get_outputs()], d_out))
        hwc = lambda a: np.transpose(a[0], (1, 2, 0)).astype(np.float32)
        return {'yolo_s8': hwc(d_out['yolo_s8']), 'yolo_s16': hwc(d_out['yolo_s16']),
                'yolo_s32': hwc(d_out['yolo_s32']), 'seg': hwc(d_out['seg']),
                'normals': hwc(g_out['normals_s4']), 'disp': hwc(g_out['disp_s4'])}


def load_hailo_dump(path):
    """Dump aus benchmark_hailo_V6.py --dump → Dict Rolle → Array HWC."""
    d = np.load(path)
    out, disp = {}, []
    for k in d.files:
        if k.startswith('img_'):
            continue
        a = d[k][0] if d[k].ndim == 4 else d[k]
        role = ROLES_BY_SHAPE.get(tuple(a.shape))
        if role:
            out[role] = a.astype(np.float32)
        elif tuple(a.shape) == (120, 160, 1):
            disp.append((k, a.astype(np.float32)))
    out['_disp_candidates'] = disp
    return out


# =====================================================================
# VERGLEICH JE KANAL
# =====================================================================
def corr(a, b):
    a = a.ravel().astype(np.float64); b = b.ravel().astype(np.float64)
    a -= a.mean(); b -= b.mean()
    den = np.sqrt((a * a).sum() * (b * b).sum())
    return float((a * b).sum() / den) if den > 0 else float('nan')


def channel_report(ref, test):
    """Korrelation je Kanal, relativer RMS-Fehler, bester Partner je Kanal (Reihenfolge)."""
    C = ref.shape[-1]
    R = ref.reshape(-1, C).astype(np.float64); T = test.reshape(-1, C).astype(np.float64)
    Rz = (R - R.mean(0)) / np.maximum(R.std(0), 1e-12)
    Tz = (T - T.mean(0)) / np.maximum(T.std(0), 1e-12)
    M = (Tz.T @ Rz) / R.shape[0]                      # M[j, i] = corr(test_j, ref_i)
    diag = np.diag(M)
    best = M.argmax(1)
    rel = np.sqrt(((T - R) ** 2).mean(0)) / np.maximum(R.std(0), 1e-12)
    return diag, best, rel


def summarize_channels(role, diag, best, rel):
    C = len(diag)
    wrong = [j for j in range(C) if best[j] != j and np.isfinite(diag[j])]
    if C == dd.HEAD_CH:
        groups = (('reg', slice(0, 4)), ('obj', slice(4, 5)), ('cls', slice(5, C)))
    else:
        groups = (('alle', slice(0, C)),)
    parts = [f"{g} r={np.nanmean(diag[s]):.3f} (min {np.nanmin(diag[s]):.3f}) Fehler {np.nanmean(rel[s]):.2f}"
             for g, s in groups]
    flag = '' if not wrong else f"  ⚠️ Kanal ≠ bester Partner: {[(j, int(best[j])) for j in wrong[:8]]}"
    return f"      {role:9} " + " | ".join(parts) + flag


# =====================================================================
# GROUND TRUTH
# =====================================================================
def load_coco_gt(ann_path, image_ids):
    print(f"   Lade COCO-Annotationen {ann_path} (kann dauern)...")
    with open(ann_path) as f:
        coco = json.load(f)
    ids = set(image_ids)
    sizes = {im['id']: (im['height'], im['width']) for im in coco['images'] if im['id'] in ids}
    gt = {i: [] for i in ids}
    for a in coco['annotations']:
        if a['image_id'] in ids and not a.get('iscrowd', 0):
            gt[a['image_id']].append((a['bbox'], dd.COCO_TO_ROBOT.get(a['category_id'], dd.UNKNOWN_CLASS_ID)))
    missing = ids - set(sizes)
    if missing:
        print(f"   ⚠️ {len(missing)} Bilder nicht in den Annotationen (anderer Split?): {sorted(missing)[:5]}")
    return gt, sizes


def gt_boxes(gt_list, size):
    if not gt_list:
        return np.zeros((0, 4)), np.zeros(0), np.zeros(0, dtype=int)
    h, w = size
    sx, sy = dd.IMG_W / w, dd.IMG_H / h
    b = np.array([[x * sx, y * sy, (x + bw) * sx, (y + bh) * sy] for (x, y, bw, bh), _ in gt_list])
    c = np.array([cid for _, cid in gt_list], dtype=int)
    return b, np.ones(len(b)), c


# =====================================================================
# BILDER ZEICHNEN
# =====================================================================
def draw_panel(gray, dets, title, color):
    img = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    b, s, c = dets
    for k in range(len(b)):
        x1, y1, x2, y2 = [int(round(v)) for v in b[k]]
        cv2.rectangle(img, (x1, y1), (x2, y2), color, 1)
        label = dd.CLASS_NAMES[int(c[k])] + ('' if s[k] >= 0.999 else f" {s[k]:.2f}")
        cv2.putText(img, label, (x1 + 2, max(y1 - 3, 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)
    cv2.rectangle(img, (0, 0), (dd.IMG_W, 22), (0, 0, 0), -1)
    cv2.putText(img, f"{title} ({len(b)})", (6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
    return img


# =====================================================================
# MAIN
# =====================================================================
def main():
    ap = argparse.ArgumentParser(description='Dekodierung der YOLO-Köpfe gegen FP32-ONNX und COCO-GT prüfen')
    ap.add_argument('--onnx-dir', default=DEFAULT_ONNX_DIR, help=f'Ordner der ONNX-Kette (default: {DEFAULT_ONNX_DIR})')
    ap.add_argument('--mono', help='Ordner mit Einzelbildern (COCO)')
    ap.add_argument('--pairs', help='Ordner mit Paaren *_left/*_right (TartanAir)')
    ap.add_argument('--hailo-dump', help='Ordner mit .npz aus benchmark_hailo_V6.py --dump')
    ap.add_argument('--coco-ann', help='COCO instances_*.json für Ground Truth (Dateiname = Bild-ID)')
    ap.add_argument('--out', default='det_check', help='Ordner für Vergleichsbilder (default: det_check)')
    ap.add_argument('--conf', type=float, default=0.30)
    ap.add_argument('--iou', type=float, default=0.45, help='NMS-IoU')
    args = ap.parse_args()

    if cv2 is None:
        sys.exit("opencv fehlt (pip install opencv-python)")
    items = collect_images(args)
    if not items:
        sys.exit("Keine Bilder: --mono und/oder --pairs angeben")
    print(f"Bilder: {len(items)}")
    chain = OnnxChain(args.onnx_dir)

    gt, sizes = {}, {}
    if args.coco_ann:
        ids = [int(n) for n, _, r in items if r is None and n.isdigit()]
        gt, sizes = load_coco_gt(args.coco_ann, ids)

    os.makedirs(args.out, exist_ok=True)
    variants = list(dd.VARIANTS)
    sources = ['onnx'] + (['hailo'] if args.hailo_dump else [])
    # Zähler für P/R: (quelle, variante) → [tp, fp, fn]
    pr = {(s, v): [0, 0, 0] for s in sources for v in variants}
    ch_acc = {}          # Rolle → Liste (diag, best, rel) über alle Bilder
    disp_acc = []

    print(f"\n{'Bild':28} " + " ".join(f"{s}/{v:>5}" for s in sources for v in variants)
          + ("   GT" if gt else ""))
    for name, pl, prr in items:
        gl, _ = load_gray(pl)
        gr = load_gray(prr)[0] if prr else None
        ref = chain.run(gl, gr)
        outs = {'onnx': ref}

        if args.hailo_dump:
            p = os.path.join(args.hailo_dump, name + '.npz')
            if os.path.exists(p):
                h = load_hailo_dump(p)
                outs['hailo'] = h
                for role in ('yolo_s8', 'yolo_s16', 'yolo_s32', 'seg', 'normals'):
                    if role in h and role in ref:
                        ch_acc.setdefault(role, []).append(channel_report(ref[role], h[role]))
                if h['_disp_candidates'] and gr is not None:      # Disparität nur bei echten Paaren
                    disp_acc.append({k: corr(ref['disp'], v) for k, v in h['_disp_candidates']})
            else:
                print(f"   ⚠️ kein Hailo-Dump für {name}")

        dets = {}
        for s, o in outs.items():
            heads = {k: v for k, v in o.items() if k.startswith('yolo')}
            for v in variants:
                dets[(s, v)] = dd.decode(heads, variant=v, conf_thr=args.conf, iou_thr=args.iou)

        g = None
        if gt and name.isdigit() and int(name) in sizes:
            g = gt_boxes(gt[int(name)], sizes[int(name)])
            for key, d in dets.items():
                m = dd.match(g, d, 0.5)
                pr[key][0] += m['matched']; pr[key][1] += m['only_test']; pr[key][2] += m['only_ref']

        counts = " ".join(f"{len(dets[(s, v)][0]):>{len(s) + 6}d}" if (s, v) in dets else " " * (len(s) + 6)
                          for s in sources for v in variants)
        print(f"{name:28} {counts}" + (f" {len(g[0]):4d}" if g is not None else ""))

        panels = [draw_panel(gl, g, 'GT', (0, 255, 0)) if g is not None
                  else draw_panel(gl, (np.zeros((0, 4)), np.zeros(0), np.zeros(0, int)), 'GT (keine)', (0, 255, 0)),
                  draw_panel(gl, dets[('onnx', 'train')], 'ONNX train', (0, 200, 255)),
                  draw_panel(gl, dets[('onnx', 'viz')], 'ONNX viz', (255, 120, 0))]
        if ('hailo', 'train') in dets:
            panels.append(draw_panel(gl, dets[('hailo', 'train')], 'Hailo train', (0, 0, 255)))
        else:
            panels.append(draw_panel(gl, (np.zeros((0, 4)), np.zeros(0), np.zeros(0, int)),
                                     'Hailo (kein Dump)', (0, 0, 255)))
        grid = np.vstack([np.hstack(panels[:2]), np.hstack(panels[2:])])
        cv2.imwrite(os.path.join(args.out, name + '.jpg'), grid, [cv2.IMWRITE_JPEG_QUALITY, 88])

    if ch_acc:
        n_img = len(next(iter(ch_acc.values())))
        print(f"\n🔬 Hailo gegen ONNX je Kanal, Mittel über {n_img} Bilder "
              "(r = Korrelation, Fehler = RMS / Streuung ONNX)")
        for role, reps in ch_acc.items():
            diag = np.nanmean([r[0] for r in reps], 0)
            rel = np.nanmean([r[2] for r in reps], 0)
            best = np.array([np.bincount([int(r[1][j]) for r in reps]).argmax() for j in range(len(diag))])
            print(summarize_channels(role, diag, best, rel))
        if disp_acc:
            for k in disp_acc[0]:
                print(f"      disp      {k}: r={np.nanmean([d[k] for d in disp_acc]):.3f} (Paare)")
        print("   Erwartung: r > 0,95 und Kanal = bester Partner; sonst Kanalreihenfolge/Zuordnung prüfen.")

    if gt:
        print("\n🎯 Gegen COCO-GT (IoU ≥ 0,5, gleiche Klasse, Score > %.2f)" % args.conf)
        for (s, v), (tp, fp, fn) in pr.items():
            P = tp / max(tp + fp, 1); R = tp / max(tp + fn, 1)
            print(f"   {s:6} {v:6} TP {tp:4d}  FP {fp:4d}  FN {fn:4d}   Precision {P:.2f}  Recall {R:.2f}")
        print("   Die Variante mit höherer Precision bei ähnlichem Recall ist die richtige Dekodierung.")

    print(f"\n🖼  Vergleichsbilder (GT | ONNX train / ONNX viz | Hailo train): {os.path.abspath(args.out)}")


if __name__ == "__main__":
    main()
