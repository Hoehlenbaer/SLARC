"""
check_det_decode.py — Prüft die Dekodierung der YOLO-Köpfe gegen die FP32-Referenz (WSL)

Version 1.7 (22.12.2026)
    1.7: Detection-Eingänge nach Namen (hef_layout 1.3): ONNX über die Eingangsnamen der Session, HAR über
         original_names im HN; optionaler Eingang disp_s4 (Seg-Decoder) aus der Geometry.
    1.6: Geometry-Tabelle am Schlüssel erkannt statt über die Objekt-Identität (disp_full wurde sonst nicht zugeordnet).
    1.5: optionaler Geometry-Ausgang disp_full (convex_up) wird zugeordnet und durchgereicht.
    1.4: OnnxChain akzeptiert getrennte Detection-Ausgänge (step1 --split-det, reg/obj/cls 4/1/41).
    1.3: getrennte Detection-Ausgänge (step1 --split-det) werden vor der Zuordnung zusammengefügt.
    1.2: Standard-HAR-Ordner im Archiv (Archive/Models_bis_V5.2/deploy/V5.2_…).
    1.1: FP32-Referenz standardmäßig aus den HAR-Dateien (Hailo-DFC, --ref har), weil die
         V5.2-ONNX nicht sicher vorliegen (die ONNX in V5.0_* haben 40 Klassen = 45 Kanäle).
         Zuordnung der HEF-Eingänge aus hef_layout.py (s8 links/rechts, siehe dort).

Frage: Liefert die Dekodierung plausible Boxen, und stimmen die Hailo-Ausgänge kanalweise mit dem
Modell überein (Kanalreihenfolge [reg 4 | obj 1 | cls 41], Segmentierung getrennt)?

Ablauf je Bild:
    1. FP32-Referenz: HAR-Dateien der V5.2-HEFs mit dem Hailo-DFC (--ref har, Kontext SDK_NATIVE =
       Modell vor der Quantisierung, Eingang (grau − 114,495) / 57,63) oder die ONNX-Kette des
       Deploy-Notebooks (--ref onnx). Backbone L/R → Geometry → Detection, Zuordnung hef_layout.py.
    2. Optional Hailo-Ausgaben aus benchmark_hailo_V6.py --dump (Pi): Vergleich je Kanal
       (Korrelation, relativer Fehler) und Prüfung der Kanalreihenfolge (bester Partner je Kanal).
    3. Dekodierung mit beiden Varianten aus det_decode.py ('train' = Codierung aus dem Loss,
       'viz' = Formel der Trainings-Visualisierung), Zahl der Detektionen.
    4. Optional COCO-Ground-Truth (--coco-ann): Precision/Recall bei IoU ≥ 0,5, gleiche Klasse
       (Klassen wie im Training: 40 COCO-Klassen, Rest → "unknown").
    5. Vergleichsbilder (--out): GT | Referenz train / Referenz viz | Hailo train.

Bilder werden wie im Training geladen (Farbe → 640×480 ohne Rand → grau). Einzelbilder (COCO):
links = rechts; dann ist nur die Detection aussagekräftig.

Voraussetzung: numpy, opencv; für --ref har das conda-Environment mit dem Hailo-DFC
(hailo_sdk_client), für --ref onnx onnxruntime. HAR bzw. ONNX müssen zu den HEFs gehören, mit denen
der Dump auf dem Pi entstand (md5sum der .hef vergleichen).

Usage (WSL, in src_dev/ai, Environment mit DFC):
    python check_det_decode.py --mono test_images/coco --pairs test_images/tartan --hailo-dump hefs/dump \\
        --coco-ann ~/datasets/coco/annotations/instances_val2017.json --out det_check
    python check_det_decode.py --ref onnx --onnx-dir <Ordner mit hexapod_v5_*.onnx> ...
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
import hef_layout as hl  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
# [1.2] Modelldateien bis V5.2 liegen seit 06.12.2026 im Archiv
DEFAULT_HAR_DIR = os.path.join(HERE, '..', '..', 'Archive', 'Models_bis_V5.2', 'deploy',
                               'V5.2_corr_stereo_focused_3hef_trained-deploy')
DEFAULT_ONNX_DIR = os.path.join(DEFAULT_HAR_DIR, 'onnx_split')
NORM_MEAN, NORM_STD = hl.NORM_MEAN, hl.NORM_STD   # backbone_script.alls: normalization
IMG_EXT = ('.png', '.jpg', '.jpeg')
ROLES_BY_SHAPE = {(60, 80, 46): 'yolo_s8', (30, 40, 46): 'yolo_s16', (15, 20, 46): 'yolo_s32',
                  (120, 160, 6): 'seg', (120, 160, 3): 'normals', (480, 640, 1): 'disp_full'}   # [1.5]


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
def _to_roles(hwc_arrays, table):
    """Liste von Arrays (N,H,W,C) → Dict Rolle → Array, Zuordnung über die Form."""
    out = {}
    full = {**table, **hl.GEOMETRY_OPT_SHAPES} if 'disp_s4' in table else table   # [1.5] [1.6] nicht über 'is'
    for a in hl.merge_split_det(hwc_arrays):                          # [1.3]
        role = hl.role_by_shape(a.shape[1:], full)
        if role is None or role in out:
            sys.exit(f"Ausgang mit Form {a.shape[1:]} nicht eindeutig zuzuordnen ({sorted(table)})")
        out[role] = a.astype(np.float32)
    missing = set(table) - set(out)
    if missing:
        sys.exit(f"Ausgänge fehlen: {sorted(missing)}")
    return out


def _roles_per_image(bb, geo, det, n):
    """Batches → Liste je Bild: Rolle → HWC (Namen wie im Vergleich: yolo_*, seg, normals, disp)."""
    res = []
    for k in range(n):
        res.append({'yolo_s8': det['yolo_s8'][k], 'yolo_s16': det['yolo_s16'][k],
                    'yolo_s32': det['yolo_s32'][k], 'seg': det['seg'][k],
                    'normals': geo['normals_s4'][k], 'disp': geo['disp_s4'][k]})
    return res


class OnnxChain:
    """FP32-Referenz aus der ONNX-Kette des Deploy-Notebooks (NCHW)."""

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
        det_out = [o.shape for o in self.s['detection'].get_outputs()]
        split = any(sh and sh[1] == hl.DETECTION_SPLIT_CH[2] for sh in det_out)   # [1.4] --split-det
        if not split and not any(sh and sh[1] == dd.HEAD_CH for sh in det_out):
            sys.exit(f"ONNX-Detection hat keine Köpfe mit {dd.HEAD_CH} Kanälen ({det_out}) – falsches Modell?")

    def _run(self, part, feed):
        """Bild für Bild (Exporte mit fester Batchgröße 1), Ergebnis als Batch NHWC."""
        sess = self.s[part]
        n = next(iter(feed.values())).shape[0]
        per = [sess.run(None, {k: v[i:i + 1].astype(np.float32) for k, v in feed.items()}) for i in range(n)]
        return [np.transpose(np.concatenate([p[j] for p in per]), (0, 2, 3, 1)) for j in range(len(per[0]))]

    def run_all(self, grays_l, grays_r):
        n = len(grays_l)
        x = lambda g: ((np.stack(g).astype(np.float32) - NORM_MEAN) / NORM_STD)[:, None]
        name_in = self.s['backbone'].get_inputs()[0].name
        bl = _to_roles(self._run('backbone', {name_in: x(grays_l)}), hl.BACKBONE_OUT_SHAPES)
        br = _to_roles(self._run('backbone', {name_in: x(grays_r)}), hl.BACKBONE_OUT_SHAPES)
        nchw = lambda a: np.transpose(a, (0, 3, 1, 2))
        src = {'feat_l': bl, 'feat_r': br}
        feed = {name: nchw(src[s_][f]) for name, (s_, f) in hl.ONNX_GEOMETRY_INPUTS.items()}
        geo = _to_roles(self._run('geometry', feed), hl.GEOMETRY_OUT_SHAPES)
        feed = hl.onnx_feed('detection', [i.name for i in self.s['detection'].get_inputs()],
                            {'feat_l': bl}, geo)                                  # [1.7]
        det = _to_roles(self._run('detection', feed), hl.DETECTION_OUT_SHAPES)
        return _roles_per_image(bl, geo, det, n)


class HarChain:
    """
    FP32-Referenz aus den HAR-Dateien mit dem Hailo-DFC (hailo_sdk_client).
    Kontext 'native' (SDK_NATIVE): Modell wie geparst, ohne normalization aus dem .alls → Eingang
    wird hier normiert (wie learnings: "Native inference requires manual pre-normalization").
    Kontext 'fp_optimized' (SDK_FP_OPTIMIZED): nach Optimierung, normalization im Modell → Rohbild.
    """

    def __init__(self, har_dir, context='native'):
        try:
            from hailo_sdk_client import ClientRunner, InferenceContext
        except ImportError:
            sys.exit("hailo_sdk_client fehlt – im conda-Environment mit dem Hailo-DFC starten "
                     "(z. B. conda activate hailo8_dfc) oder --ref onnx")
        self.ctx = {'native': InferenceContext.SDK_NATIVE,
                    'fp_optimized': InferenceContext.SDK_FP_OPTIMIZED}[context]
        self.normalize = context == 'native'
        self.r, self.inputs, self.tables = {}, {}, {}
        for part in ('backbone', 'geometry', 'detection'):
            p = os.path.join(har_dir, f'hexapod_v5_{part}.har')
            if not os.path.exists(p):
                sys.exit(f"HAR fehlt: {p}")
            print(f"   HAR {part}: {p}")
            self.r[part] = ClientRunner(har=p)
            self.inputs[part] = self._input_layers(self.r[part])
            if part != 'backbone':                                      # [1.7] Zuordnung aus dem HN
                hn = self.r[part].get_hn()
                hn = json.loads(hn) if isinstance(hn, str) else hn
                self.tables[part] = hl.table_from_hn(hn, part) or dict(hl.FIXED_INPUTS[part])
        print(f"   Kontext: {context}")

    @staticmethod
    def _input_layers(runner):
        """Liste (Name, Form HWC) der Eingangsschichten aus dem HN."""
        hn = runner.get_hn()
        if isinstance(hn, str):
            hn = json.loads(hn)
        res = []
        for name, layer in hn['layers'].items():
            if layer.get('type') == 'input_layer':
                shape = (layer.get('input_shapes') or layer.get('output_shapes'))[0][1:]
                res.append((name, tuple(int(v) for v in shape)))
        return sorted(res, key=lambda x: x[0])

    def _infer(self, part, feed):
        runner = self.r[part]
        with runner.infer_context(self.ctx) as ctx:
            res = runner.infer(ctx, feed)
        if isinstance(res, dict):
            res = list(res.values())
        elif isinstance(res, np.ndarray):
            res = [res]
        return [np.asarray(a) for a in res]

    def run_all(self, grays_l, grays_r):
        n = len(grays_l)

        def img(g):
            a = np.stack(g).astype(np.float32)[..., None]               # NHWC
            return (a - NORM_MEAN) / NORM_STD if self.normalize else a

        name_in = self.inputs['backbone'][0][0]
        bl = _to_roles(self._infer('backbone', {name_in: img(grays_l)}), hl.BACKBONE_OUT_SHAPES)
        br = _to_roles(self._infer('backbone', {name_in: img(grays_r)}), hl.BACKBONE_OUT_SHAPES)
        src = {'feat_l': bl, 'feat_r': br}
        to_name = {r: r for r in hl.BACKBONE_OUT_SHAPES}
        plan = hl.plan_inputs(self.inputs['geometry'], self.tables['geometry'], to_name)
        geo = _to_roles(self._infer('geometry', {name: src[s_][f] for name, s_, f in plan}),
                        hl.GEOMETRY_OUT_SHAPES)
        plan = hl.plan_inputs(self.inputs['detection'], self.tables['detection'], to_name)
        feed = {name: (geo[hl.GEO_SOURCES[s_]] if s_ in hl.GEO_SOURCES else src[s_][f])
                for name, s_, f in plan}                                                  # [1.7]
        det = _to_roles(self._infer('detection', feed), hl.DETECTION_OUT_SHAPES)
        return _roles_per_image(bl, geo, det, n)


def load_hailo_dump(path):
    """Dump aus benchmark_hailo_V6.py --dump → Dict Rolle → Array HWC."""
    d = np.load(path)
    out, disp = {}, []
    keys = [k for k in d.files if not k.startswith('img_')]
    arrs = [d[k][0] if d[k].ndim == 4 else d[k] for k in keys]
    merged = hl.merge_split_det(arrs, keys)                            # [1.3]
    if len(merged) != len(arrs):
        keys = keys[:0] + [f'merged{i}' for i in range(len(merged))]
        arrs = merged
    for k, a in zip(keys, arrs):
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
    ap = argparse.ArgumentParser(description="Dekodierung der YOLO-Köpfe gegen FP32-Referenz (HAR/ONNX) und COCO-GT prüfen")
    ap.add_argument('--ref', default='har', choices=('har', 'onnx'), help='FP32-Referenz (default: har)')
    ap.add_argument('--har-dir', default=DEFAULT_HAR_DIR, help=f'Ordner mit hexapod_v5_*.har (default: {DEFAULT_HAR_DIR})')
    ap.add_argument('--har-context', default='native', choices=('native', 'fp_optimized'))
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
    chain = HarChain(args.har_dir, args.har_context) if args.ref == 'har' else OnnxChain(args.onnx_dir)
    src_name = args.ref.upper()
    grays = [(load_gray(pl)[0], load_gray(prr)[0] if prr else None) for _, pl, prr in items]
    print("   Rechne FP32-Referenz für alle Bilder...")
    refs = chain.run_all([g[0] for g in grays], [g[1] if g[1] is not None else g[0] for g in grays])

    gt, sizes = {}, {}
    if args.coco_ann:
        ids = [int(n) for n, _, r in items if r is None and n.isdigit()]
        gt, sizes = load_coco_gt(args.coco_ann, ids)

    os.makedirs(args.out, exist_ok=True)
    variants = list(dd.VARIANTS)
    sources = ['ref'] + (['hailo'] if args.hailo_dump else [])
    # Zähler für P/R: (quelle, variante) → [tp, fp, fn]
    pr = {(s, v): [0, 0, 0] for s in sources for v in variants}
    ch_acc = {}          # Rolle → Liste (diag, best, rel) über alle Bilder
    disp_acc = []

    print(f"\n{'Bild':28} " + " ".join(f"{s}/{v:>5}" for s in sources for v in variants)
          + ("   GT" if gt else ""))
    for (name, pl, prr), (gl, gr), ref in zip(items, grays, refs):
        outs = {'ref': ref}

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
                  draw_panel(gl, dets[('ref', 'train')], f'{src_name} train', (0, 200, 255)),
                  draw_panel(gl, dets[('ref', 'viz')], f'{src_name} viz', (255, 120, 0))]
        if ('hailo', 'train') in dets:
            panels.append(draw_panel(gl, dets[('hailo', 'train')], 'Hailo train', (0, 0, 255)))
        else:
            panels.append(draw_panel(gl, (np.zeros((0, 4)), np.zeros(0), np.zeros(0, int)),
                                     'Hailo (kein Dump)', (0, 0, 255)))
        grid = np.vstack([np.hstack(panels[:2]), np.hstack(panels[2:])])
        cv2.imwrite(os.path.join(args.out, name + '.jpg'), grid, [cv2.IMWRITE_JPEG_QUALITY, 88])

    if ch_acc:
        n_img = len(next(iter(ch_acc.values())))
        print(f"\n🔬 Hailo gegen {src_name} je Kanal, Mittel über {n_img} Bilder "
              f"(r = Korrelation, Fehler = RMS / Streuung {src_name})")
        for role, reps in ch_acc.items():
            diag = np.nanmean([r[0] for r in reps], 0)
            rel = np.nanmean([r[2] for r in reps], 0)
            best = np.array([np.bincount([int(r[1][j]) for r in reps]).argmax() for j in range(len(diag))])
            print(summarize_channels(role, diag, best, rel))
        if disp_acc:
            for k in disp_acc[0]:
                vals = [d[k] for d in disp_acc if np.isfinite(d[k])]
                if vals:
                    print(f"      disp      {k}: r={np.mean(vals):.3f} (Paare)")
        print("   Erwartung: r > 0,95 und Kanal = bester Partner; sonst Kanalreihenfolge/Zuordnung prüfen.")

    if gt:
        print("\n🎯 Gegen COCO-GT (IoU ≥ 0,5, gleiche Klasse, Score > %.2f)" % args.conf)
        for (s, v), (tp, fp, fn) in pr.items():
            P = tp / max(tp + fp, 1); R = tp / max(tp + fn, 1)
            print(f"   {s:6} {v:6} TP {tp:4d}  FP {fp:4d}  FN {fn:4d}   Precision {P:.2f}  Recall {R:.2f}")
        print("   Die Variante mit höherer Precision bei ähnlichem Recall ist die richtige Dekodierung.")

    print(f"\n🖼  Vergleichsbilder (GT | {src_name} train / {src_name} viz | Hailo train): {os.path.abspath(args.out)}")


if __name__ == "__main__":
    main()
