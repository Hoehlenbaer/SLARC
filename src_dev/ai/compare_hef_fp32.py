"""
compare_hef_fp32.py — Quantisierungsverlust der HEFs gegenüber FP32 (WSL)

Version 1.4 (22.12.2026)
    1.4: Detection mit Eingang disp_s4 (Seg-Decoder): ONNX- und HAR-Eingänge nach Namen (hef_layout 1.3);
         HarQuant.detection(bl, geo) nimmt die Geometry-Ausgänge (Dict) statt nur der Normalen.
    1.3: mit convex_up (Geometry-Ausgang disp_full): zusätzlich Fehler auf voller Auflösung gegen FP32
         ('disp_full') und gegen GT ('gt_full', alle gültigen Pixel 480×640). Bisherige Kennzahlen auf disp_s4.
    1.2: Emulation im Stapel: je Teil ein infer_context für alle Bilder (DFC rechnet intern in Stapeln von
         --batch) statt ein Aufruf je Bild. Ergebnisse unverändert, nur schneller.
    1.1: ohne Pi: Bilder statt Dump (--pairs/--mono wie benchmark_hailo_V6.py, --tartan mit --holdout-file
         und --n-tartan für Paare mit Ground Truth); --har TEIL=PFAD ersetzt einzelne HAR (z. B. eine neu
         quantisierte Backbone aus step3 --quantize-only), --tag für den Vergleich mehrerer Versuche.
         Die GT-Suche der Dump-Namen findet nur Sequenzen, die lokal vorliegen (amusement/oldtown fehlen).
    1.0: erste Fassung. Anlass: SNR laut DFC bei V5.3B deutlich unter den Werten im README (V5.0),
         unklar, ob die Werte vergleichbar sind (andere Kalibrierdaten). Hier zählt der Fehler in
         Pixeln Disparität, Grad Normalen und gleichen Detektionen.

Frage: Wie weit weichen die Ausgaben der HEFs auf dem Pi von der FP32-Rechnung derselben Gewichte ab,
und welcher Teil (Backbone, Geometry, Detection) verursacht wie viel davon?

Ablauf je Bild (Bilder aus dem Dump, also genau die, die der Pi gerechnet hat):
    1. FP32-Referenz: ONNX-Kette aus Schritt 1 (--onnx-dir, gleiche Gewichte wie die HEFs).
    2. HEF: Ausgaben aus benchmark_hailo_V6.py --dump (Pi, float:activate; laut Benchmark
       bitgleich mit uint8:scheduler).
    3. Optional (--har-dir, conda-Environment mit DFC): Emulation der quantisierten HAR-Dateien
       (SDK_QUANTIZED) je Teil mit FP32-Eingängen. Trennt den Fehler auf:
         geo_q   = Geometry quantisiert, Eingänge FP32 aus der ONNX-Backbone → Anteil Geometry
         det_q   = Detection quantisiert, Eingänge FP32                       → Anteil Detection
         chain_q = alle drei quantisiert hintereinander                      → sollte ≈ HEF sein
       Differenz HEF gegen geo_q ≈ Anteil der Backbone (Merkmale quantisiert). Vermutung, nicht exakt
       additiv.
    4. Optional (--tartan): Ground Truth zu den TartanAir-Testpaaren (disp = 80 / Tiefe), dann auch
       EPE von FP32 und HEF gegen GT.

Kennzahlen:
    Disparität  disp_s4 × 4 = Vollbild-px (640 breit). EPE, bad1/bad3 (%), Bias je Bereich der
                FP32-Disparität, SNR in dB (wie DFC: 10·log10(Σref² / Σ(ref−test)²)), Rauigkeit
                (|Laplace| auf dem s4-Raster, Mittel; mit GT nur auf laut GT ebenen Flächen).
    Normalen    Winkelfehler (Grad, Mittel / p95) nach Normierung, SNR.
    Detection   SNR je Kopf, Segmentierung: gleiche Klasse (argmax) in %, Detektionen nach
                det_decode.decode (train, Score > --conf) gegen FP32: zugeordnet / nur FP32 / nur Test.

Nur Stereo-Paare gehen in Disparität und Normalen ein; Einzelbilder (COCO, links = rechts) nur in
die Detection.

Usage (WSL, in src_dev/ai):
    # [1.1] Versuch Quantisierung ohne Pi: 64 Holdout-Paare mit GT + COCO, Backbone aus dem Versuch
    python compare_hef_fp32.py --onnx-dir ~/slarc_models/V5.3B --har-dir ~/slarc_models/V5.3B \
        --har backbone=~/slarc_models/V5.3B_q/clip9999/hexapod_v5_backbone.har --tag clip9999 \
        --tartan ~/datasets/TartanAir --holdout-file deploy_v5/holdout_sequences.txt --n-tartan 64 \
        --mono test_images/coco
    # nur HEF gegen FP32 (Environment mit onnxruntime, z. B. stereo_wsl)
    python compare_hef_fp32.py --dump hefs/dump_v53b --onnx-dir ~/slarc_models/V5.3B
    # mit Aufteilung je Teil (Environment mit DFC und onnxruntime, z. B. hailo8_dfc)
    python compare_hef_fp32.py --dump hefs/dump_v53b --onnx-dir ~/slarc_models/V5.3B \\
        --har-dir ~/slarc_models/V5.3B --tartan ~/datasets/TartanAir
"""

import argparse
import glob
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import det_decode as dd  # noqa: E402
import hef_layout as hl  # noqa: E402
from check_det_decode import OnnxChain, HarChain, load_hailo_dump, _to_roles  # noqa: E402

BINS = [(0, 8), (8, 16), (16, 32), (32, 64), (64, 128), (128, 192)]   # wie stereo_eval_gt.py
FB_TARTAN = 80.0                                                       # fx · Basis = 320 · 0,25
YOLO = ('yolo_s8', 'yolo_s16', 'yolo_s32')


# =====================================================================
# KETTEN
# =====================================================================
class OnnxRef(OnnxChain):
    """FP32-Kette, liefert zusätzlich die Backbone-Merkmale (für die Aufteilung je Teil)."""

    def run(self, gl, gr):
        x = lambda g: ((g.astype(np.float32) - hl.NORM_MEAN) / hl.NORM_STD)[None, None]
        name_in = self.s['backbone'].get_inputs()[0].name
        bl = _to_roles(self._run('backbone', {name_in: x(gl)}), hl.BACKBONE_OUT_SHAPES)
        br = _to_roles(self._run('backbone', {name_in: x(gr)}), hl.BACKBONE_OUT_SHAPES)
        geo, det = self.heads(bl, br)
        return bl, br, geo, det

    def heads(self, bl, br, normals=None):
        nchw = lambda a: np.transpose(a, (0, 3, 1, 2))
        src = {'feat_l': bl, 'feat_r': br}
        feed = {name: nchw(src[s_][f]) for name, (s_, f) in hl.ONNX_GEOMETRY_INPUTS.items()}
        geo = _to_roles(self._run('geometry', feed), hl.GEOMETRY_OUT_SHAPES)
        g = geo if normals is None else {**geo, 'normals_s4': normals}
        feed = hl.onnx_feed('detection', [i.name for i in self.s['detection'].get_inputs()],
                            {'feat_l': bl}, g)                                     # [1.4]
        det = _to_roles(self._run('detection', feed), hl.DETECTION_OUT_SHAPES)
        return geo, det


class HarQuant(HarChain):
    """Quantisierte Emulation der HAR-Dateien (SDK_QUANTIZED, normalization im Modell → Rohbild)."""

    def __init__(self, har_dir, overrides=None):
        if overrides:                                                    # [1.1] einzelne Teile ersetzen
            import tempfile
            tmp = tempfile.mkdtemp(prefix='har_mix_')
            for part in ('backbone', 'geometry', 'detection'):
                src = overrides.get(part, os.path.join(har_dir, f'hexapod_v5_{part}.har'))
                src = os.path.abspath(os.path.expanduser(src))
                if not os.path.exists(src):
                    sys.exit(f"HAR fehlt: {src}")
                os.symlink(src, os.path.join(tmp, f'hexapod_v5_{part}.har'))
                if part in overrides:
                    print(f"   HAR {part} ersetzt: {src}")
            har_dir = tmp
        super().__init__(har_dir, context='fp_optimized')
        from hailo_sdk_client import InferenceContext
        self.ctx = InferenceContext.SDK_QUANTIZED
        self.normalize = False
        print("   Kontext: quantized (SDK_QUANTIZED)")
        self.to_name = {r: r for r in hl.BACKBONE_OUT_SHAPES}

    def backbone(self, g):
        """g: (N, 480, 640) uint8 → Merkmale (N, H, W, C)."""
        name_in = self.inputs['backbone'][0][0]
        return _to_roles(self._infer('backbone', {name_in: g.astype(np.float32)[..., None]}),
                         hl.BACKBONE_OUT_SHAPES)

    def _infer(self, part, feed):                                      # [1.2] Stapelgröße für den DFC
        runner = self.r[part]
        with runner.infer_context(self.ctx) as ctx:
            try:
                res = runner.infer(ctx, feed, batch_size=self.batch)
            except TypeError:
                res = runner.infer(ctx, feed)
        if isinstance(res, dict):
            res = list(res.values())
        elif isinstance(res, np.ndarray):
            res = [res]
        return [np.asarray(a) for a in res]

    def geometry(self, bl, br):
        src = {'feat_l': bl, 'feat_r': br}
        plan = hl.plan_inputs(self.inputs['geometry'], self.tables['geometry'], self.to_name)
        return _to_roles(self._infer('geometry', {name: src[s_][f] for name, s_, f in plan}),
                         hl.GEOMETRY_OUT_SHAPES)

    def detection(self, bl, geo):
        """[1.4] geo: Geometry-Ausgänge (Dict mit normals_s4, disp_s4) oder nur die Normalen (Array)."""
        geo = geo if isinstance(geo, dict) else {'normals_s4': geo}
        plan = hl.plan_inputs(self.inputs['detection'], self.tables['detection'], self.to_name)
        feed = {}
        for name, s_, f in plan:
            if s_ in hl.GEO_SOURCES:
                if hl.GEO_SOURCES[s_] not in geo:
                    sys.exit(f"Detection braucht {hl.GEO_SOURCES[s_]} aus der Geometry")
                feed[name] = geo[hl.GEO_SOURCES[s_]]
            else:
                feed[name] = bl[f]
        return _to_roles(self._infer('detection', feed), hl.DETECTION_OUT_SHAPES)


def roles(geo, det, i=0):
    """Ergebnis Nr. i aus Stapeln → Rollen HWC wie load_hailo_dump."""
    r = {k: det[k][i] for k in YOLO + ('seg',)}
    r['normals'] = geo['normals_s4'][i]
    r['disp'] = geo['disp_s4'][i]
    if 'disp_full' in geo:                                                  # [1.3]
        r['disp_full'] = geo['disp_full'][i]
    return r


def stack(dicts):
    """[1.2] Liste von Dicts mit (1, …)-Arrays → ein Dict mit (N, …)."""
    return {k: np.concatenate([d[k] for d in dicts]) for k in dicts[0]}


def hef_roles(path):
    d = load_hailo_dump(path)
    cand = d.pop('_disp_candidates')
    if len(cand) != 1:
        sys.exit(f"{path}: {len(cand)} Ausgänge mit Form 120×160×1 – disp_s4 nicht eindeutig")
    d['disp'] = cand[0][1]
    missing = {'normals', 'seg', *YOLO} - set(d)
    if missing:
        sys.exit(f"{path}: Ausgänge fehlen: {sorted(missing)}")
    return d


# =====================================================================
# BILDQUELLEN [1.1]
# =====================================================================
def load_gray(path):
    import cv2
    a = cv2.imread(path, cv2.IMREAD_COLOR)            # wie im Training: Farbe → 640×480 → grau
    if a is None:
        sys.exit(f"Bild nicht lesbar: {path}")
    if a.shape[:2] != (480, 640):
        a = cv2.resize(a, (640, 480))
    return cv2.cvtColor(a, cv2.COLOR_BGR2GRAY)


def image_items(args):
    """Liste (Name, links, rechts, GT oder None, Dump-Pfad oder None)."""
    items = []
    if args.dump:
        for f in sorted(glob.glob(os.path.join(args.dump, '*.npz'))):
            d = np.load(f)
            items.append((os.path.splitext(os.path.basename(f))[0], d['img_l'], d['img_r'], None, f))
    if args.pairs:
        for f in sorted(os.listdir(args.pairs)):
            stem, ext = os.path.splitext(f)
            if ext.lower() in ('.png', '.jpg', '.jpeg') and stem.endswith('_left'):
                r = os.path.join(args.pairs, stem[:-5] + '_right' + ext)
                if os.path.exists(r):
                    items.append((stem[:-5], load_gray(os.path.join(args.pairs, f)), load_gray(r), None, None))
    if args.mono:
        for f in sorted(os.listdir(args.mono)):
            if os.path.splitext(f)[1].lower() in ('.png', '.jpg', '.jpeg'):
                g = load_gray(os.path.join(args.mono, f))
                items.append((os.path.splitext(f)[0], g, g, None, None))
    if args.tartan and args.n_tartan:
        seqs = []
        for lf in sorted(glob.glob(os.path.join(args.tartan, '**', 'image_left'), recursive=True)):
            seqs.append(os.path.relpath(os.path.dirname(lf), args.tartan))
        if args.holdout_file:
            want = [l.strip() for l in open(args.holdout_file) if l.strip()]
            seqs = [q for q in want if q in seqs]
            if not seqs:
                sys.exit(f"Keine Sequenz aus {args.holdout_file} unter {args.tartan}")
        per = max(1, int(np.ceil(args.n_tartan / len(seqs))))
        for q in seqs:
            base = os.path.join(args.tartan, q)
            ls = sorted(f for f in os.listdir(os.path.join(base, 'image_left'))
                        if f.endswith('.png') and 'Zone.Identifier' not in f)
            for i in np.linspace(0, len(ls) - 1, min(per, len(ls))).astype(int):
                f = ls[i]
                r = os.path.join(base, 'image_right', f.replace('_left', '_right'))
                dp = os.path.join(base, 'depth_left', f.replace('.png', '_depth.npy'))
                if not (os.path.exists(r) and os.path.exists(dp)):
                    continue
                z = np.load(dp).astype(np.float32)
                gt = np.zeros_like(z)
                v = z > 1e-4
                gt[v] = FB_TARTAN / z[v]
                name = q.replace(os.sep, '_') + '_' + f.split('_')[0]
                items.append((name, load_gray(os.path.join(base, 'image_left', f)), load_gray(r), gt, None))
        print(f"   TartanAir: {sum(1 for it in items if it[3] is not None)} Paare mit GT aus {len(seqs)} Sequenzen")
    return items


# =====================================================================
# GROUND TRUTH (optional)
# =====================================================================
def tartan_index(root):
    """depth_left-Ordner → Dict (env, P) → Ordner. env = erster Ordnername unter root."""
    idx = {}
    for d in glob.glob(os.path.join(root, '**', 'depth_left'), recursive=True):
        parts = os.path.relpath(d, root).split(os.sep)
        env = parts[0].lower()
        p = parts[-2]
        idx.setdefault((env, p), []).append(d)
    return idx


def gt_for(name, idx):
    """'amusement_P001_000000' → GT-Disparität (480×640, Vollbild-px) oder None."""
    try:
        env, p, frame = name.rsplit('_', 2)
    except ValueError:
        return None
    for d in idx.get((env.lower(), p), []):
        f = os.path.join(d, f'{frame}_left_depth.npy')
        if os.path.exists(f):
            z = np.load(f).astype(np.float32)
            return FB_TARTAN / np.maximum(z, 1e-6)
    return None


# =====================================================================
# KENNZAHLEN
# =====================================================================
def snr_db(ref, test):
    ref = np.asarray(ref, np.float64)
    noise = ((ref - np.asarray(test, np.float64)) ** 2).sum()
    return float('inf') if noise == 0 else float(10 * np.log10((ref ** 2).sum() / noise))


def lap4(a):
    out = np.full(a.shape, np.nan, np.float32)
    out[1:-1, 1:-1] = np.abs(a[1:-1, 1:-1] - 0.25 * (a[:-2, 1:-1] + a[2:, 1:-1] + a[1:-1, :-2] + a[1:-1, 2:]))
    return out


def err_stats(err):
    if err.size == 0:
        return None
    ae = np.abs(err)
    return {'n': int(err.size), 'epe': float(ae.mean()), 'bad1': float((ae > 1).mean() * 100),
            'bad3': float((ae > 3).mean() * 100), 'bias': float(err.mean())}


def angle_deg(a, b):
    na = a / np.maximum(np.linalg.norm(a, axis=-1, keepdims=True), 1e-6)
    nb = b / np.maximum(np.linalg.norm(b, axis=-1, keepdims=True), 1e-6)
    return np.degrees(np.arccos(np.clip((na * nb).sum(-1), -1, 1)))


class Acc:
    """Sammelt je Testvariante (hef, geo_q, chain_q, …) die Werte über alle Bilder."""

    def __init__(self):
        self.d = {}

    def add(self, var, key, val):
        self.d.setdefault(var, {}).setdefault(key, []).append(val)

    def cat(self, var, key):
        v = self.d.get(var, {}).get(key, [])
        return np.concatenate([np.ravel(x) for x in v]) if v else np.zeros(0)

    def lst(self, var, key):
        return self.d.get(var, {}).get(key, [])


def compare(acc, var, ref, test, stereo, gt, args):
    """Ein Bild: test (Rollen) gegen ref (FP32-Rollen)."""
    for k in YOLO + ('seg',):
        acc.add(var, f'sig_{k}', ref[k]); acc.add(var, f'noi_{k}', ref[k] - test[k])
    acc.add(var, 'seg_same', (ref['seg'].argmax(-1) == test['seg'].argmax(-1)).astype(np.float32))
    r = dd.decode({k: ref[k] for k in YOLO}, conf_thr=args.conf)
    t = dd.decode({k: test[k] for k in YOLO}, conf_thr=args.conf)
    m = dd.match(r, t)
    acc.add(var, 'det', (m['ref'], m['test'], m['matched']))
    if not stereo:
        return
    dr, dt = ref['disp'][..., 0] * 4.0, test['disp'][..., 0] * 4.0
    acc.add(var, 'd_ref', dr); acc.add(var, 'd_err', dt - dr)
    acc.add(var, 'sig_disp', dr); acc.add(var, 'noi_disp', dt - dr)
    acc.add(var, 'sig_normals', ref['normals']); acc.add(var, 'noi_normals', ref['normals'] - test['normals'])
    acc.add(var, 'ang', angle_deg(ref['normals'], test['normals']))
    if gt is not None:
        g = gt[2::4, 2::4]
        xs4 = (np.arange(160) * 4 + 2)[None, :]
        valid = (g > 0) & (g < 192) & (xs4 - g >= 0)
        acc.add(var, 'gt_err', (dt - g)[valid])
        plane = lap4(g) < 0.25
        acc.add(var, 'rough', lap4(dt)[plane])
    else:
        acc.add(var, 'rough', lap4(dt))
    if 'disp_full' in ref and 'disp_full' in test:                          # [1.3]
        fr, ft = ref['disp_full'][..., 0], test['disp_full'][..., 0]
        acc.add(var, 'full_err', ft - fr)
        if gt is not None:
            xs = np.arange(gt.shape[1])[None, :]
            vf = (gt > 0) & (gt < 192) & (xs - gt >= 0)
            acc.add(var, 'gt_full_err', (ft - gt)[vf])


def gt_full_fp32(acc, ref, gt):
    """[1.3] FP32 disp_full gegen GT."""
    if 'disp_full' in ref and gt is not None:
        xs = np.arange(gt.shape[1])[None, :]
        vf = (gt > 0) & (gt < 192) & (xs - gt >= 0)
        acc.add('fp32', 'gt_full_err', (ref['disp_full'][..., 0] - gt)[vf])


def report(acc, variants, has_gt):
    res = {}
    print("\n== Disparität (Vollbild-px, Bereich nach FP32-Disparität), Fehler gegen FP32")
    print(f"   {'Variante':<9} {'Bereich':<9} {'n':>8} {'EPE':>6} {'bad1':>6} {'bad3':>6} {'Bias':>7}")
    for var in variants:
        dr, de = acc.cat(var, 'd_ref'), acc.cat(var, 'd_err')
        if de.size == 0:
            continue
        res[var] = {'disp': {}}
        for name, sel in [('alle', np.ones_like(dr, bool))] + [(f'{lo}-{hi}', (dr >= lo) & (dr < hi))
                                                                for lo, hi in BINS]:
            s = err_stats(de[sel])
            res[var]['disp'][name] = s
            if s:
                print(f"   {var:<9} {name:<9} {s['n']:8d} {s['epe']:6.2f} {s['bad1']:6.1f} {s['bad3']:6.1f} "
                      f"{s['bias']:+7.2f}")
    print("\n== SNR (dB, gegen FP32, über alle Bilder)   – DFC/README misst je Teil mit eigenen Kalibrierdaten")
    keys = ['disp', 'normals', 'seg'] + list(YOLO)
    print(f"   {'Variante':<9} " + ' '.join(f'{k:>9}' for k in keys))
    for var in variants:
        if var not in acc.d:
            continue
        row = {}
        for k in keys:
            sig, noi = acc.lst(var, f'sig_{k}'), acc.lst(var, f'noi_{k}')
            if sig:
                ps = sum(float((np.asarray(a, np.float64) ** 2).sum()) for a in sig)
                pn = sum(float((np.asarray(a, np.float64) ** 2).sum()) for a in noi)
                row[k] = float('inf') if pn == 0 else 10 * np.log10(ps / pn)
        res.setdefault(var, {})['snr'] = row
        print(f"   {var:<9} " + ' '.join(f'{row[k]:9.1f}' if k in row else f'{"–":>9}' for k in keys))
    print("\n== Normalen, Segmentierung, Detektionen gegen FP32")
    for var in variants:
        if var not in acc.d:
            continue
        ang, seg = acc.cat(var, 'ang'), acc.cat(var, 'seg_same')
        det = np.array(acc.lst(var, 'det'))
        nr, nt, nm = det.sum(0) if det.size else (0, 0, 0)
        line = f"   {var:<9} "
        if ang.size:
            line += f"Winkel Mittel {ang.mean():5.2f}° p95 {np.percentile(ang, 95):5.2f}° | "
            res[var]['normals_deg'] = {'mean': float(ang.mean()), 'p95': float(np.percentile(ang, 95))}
        line += f"Seg gleich {seg.mean() * 100:5.1f} % | Det FP32 {nr} Test {nt} zugeordnet {nm}"
        res[var]['seg_same'] = float(seg.mean() * 100)
        res[var]['det'] = {'fp32': int(nr), 'test': int(nt), 'matched': int(nm)}
        print(line)
    print("\n== Rauigkeit (Mittel |Laplace| der Disparität, px)" + (" auf laut GT ebenen Flächen" if has_gt else ""))
    for var in ['fp32'] + list(variants):
        r = acc.cat(var, 'rough')
        r = r[np.isfinite(r)]
        if r.size:
            res.setdefault(var, {})['rough'] = float(r.mean())
            print(f"   {var:<9} {r.mean():.3f}  (n {r.size})")
    if has_gt:
        print("\n== Gegen Ground Truth (TartanAir, alle gültigen Pixel < 192 px)")
        for var in ['fp32'] + list(variants):
            s = err_stats(acc.cat(var, 'gt_err'))
            if s:
                res.setdefault(var, {})['gt'] = s
                print(f"   {var:<9} EPE {s['epe']:.2f}  bad1 {s['bad1']:.1f} %  bad3 {s['bad3']:.1f} %  "
                      f"Bias {s['bias']:+.2f}  (n {s['n']})")
        first = True
        for var in ['fp32'] + list(variants):                                  # [1.3] volle Auflösung
            s = err_stats(acc.cat(var, 'gt_full_err'))
            if s:
                if first:
                    print("\n== disp_full (konvex, 480×640) gegen Ground Truth")
                    first = False
                res.setdefault(var, {})['gt_full'] = s
                print(f"   {var:<9} EPE {s['epe']:.2f}  bad1 {s['bad1']:.1f} %  bad3 {s['bad3']:.1f} %  "
                      f"Bias {s['bias']:+.2f}  (n {s['n']})")
    for var in variants:                                                       # [1.3]
        s = err_stats(acc.cat(var, 'full_err'))
        if s:
            res.setdefault(var, {})['disp_full'] = s
            print(f"   {var:<9} disp_full gegen FP32: EPE {s['epe']:.2f}  bad1 {s['bad1']:.1f} %  bad3 {s['bad3']:.1f} %")
    return res


# =====================================================================
# MAIN
# =====================================================================
def main():
    ap = argparse.ArgumentParser(description='Quantisierungsverlust HEF gegen FP32')
    ap.add_argument('--dump', help='Ordner mit .npz aus benchmark_hailo_V6.py --dump (Pi)')
    ap.add_argument('--pairs', help='[1.1] Ordner mit *_left/*_right-Bildern')
    ap.add_argument('--mono', help='[1.1] Ordner mit Einzelbildern (nur Detection)')
    ap.add_argument('--onnx-dir', required=True, help='Ordner mit hexapod_v5_*_simplified.onnx (Schritt 1)')
    ap.add_argument('--har-dir', help='Ordner mit hexapod_v5_*.har (Schritt 3) für die Aufteilung je Teil')
    ap.add_argument('--har', action='append', default=[], metavar='TEIL=PFAD',
                    help='[1.1] einzelne HAR ersetzen, z. B. backbone=…/hexapod_v5_backbone.har (mehrfach)')
    ap.add_argument('--tartan', help='TartanAir-Wurzel: GT zu Dump-Namen bzw. Quelle für --n-tartan')
    ap.add_argument('--holdout-file', help='[1.1] Sequenzliste (stereo_eval_gt.py) für --n-tartan')
    ap.add_argument('--n-tartan', type=int, default=0, help='[1.1] so viele TartanAir-Paare mit GT')
    ap.add_argument('--tag', default='', help='[1.1] Name des Versuchs (in JSON und Ausgabe)')
    ap.add_argument('--conf', type=float, default=0.30)
    ap.add_argument('--batch', type=int, default=8, help='[1.2] Stapelgröße der Emulation im DFC')
    ap.add_argument('--json', default=None, help='Standard: compare_hef_fp32[_TAG].json')
    args = ap.parse_args()
    if args.tartan:
        args.tartan = os.path.expanduser(args.tartan)
    overrides = {}
    for h in args.har:
        part, _, path = h.partition('=')
        if part not in ('backbone', 'geometry', 'detection') or not path:
            sys.exit(f"--har {h}: erwartet backbone|geometry|detection=PFAD")
        overrides[part] = path
    if overrides and not args.har_dir:
        sys.exit("--har braucht --har-dir für die übrigen Teile")

    items = image_items(args)
    if not items:
        sys.exit("Keine Bilder: --dump, --pairs, --mono oder --tartan mit --n-tartan angeben")
    print(f"{len(items)} Bilder{' – Versuch ' + args.tag if args.tag else ''}")
    onnx = OnnxRef(args.onnx_dir)
    har = HarQuant(args.har_dir, overrides) if args.har_dir else None
    if har:
        har.batch = args.batch
    idx = tartan_index(args.tartan) if (args.tartan and args.dump) else None

    acc = Acc()
    variants = (['hef'] if args.dump else []) + (['chain_q', 'geo_q', 'det_q'] if har else [])
    if not variants:
        sys.exit("Nichts zu vergleichen: --dump (HEF) und/oder --har-dir (Emulation)")
    # [1.2] erst FP32 für alle Bilder (CPU, je Bild), dann die Emulation je Teil im Stapel
    print("   FP32 (ONNX)...", flush=True)
    fp = [onnx.run(gl, gr) for _, gl, gr, _, _ in items]
    q = {}
    if har:
        print(f"   Emulation quantisiert, Stapel {har.batch}...", flush=True)
        GL = np.stack([it[1] for it in items]); GR = np.stack([it[2] for it in items])
        FBL = stack([f[0] for f in fp]); FBR = stack([f[1] for f in fp])
        FGEO = stack([f[2] for f in fp])
        ql, qr = har.backbone(GL), har.backbone(GR)
        q['qgeo'] = har.geometry(ql, qr)
        q['qdet'] = har.detection(ql, q['qgeo'])
        q['ggeo'] = har.geometry(FBL, FBR)                               # nur Geometry quantisiert
        q['gdet'] = har.detection(FBL, FGEO)                             # nur Detection quantisiert
        del ql, qr, FBL, FBR
    n_gt = 0
    for i, (name, gl, gr, gt, dump) in enumerate(items):
        stereo = not np.array_equal(gl, gr)
        _, _, geo, det = fp[i]
        ref = roles(geo, det)
        if gt is None and idx is not None and stereo:
            gt = gt_for(name, idx)
        n_gt += gt is not None
        if gt is not None:                                       # FP32 selbst gegen GT
            g = gt[2::4, 2::4]
            xs4 = (np.arange(160) * 4 + 2)[None, :]
            valid = (g > 0) & (g < 192) & (xs4 - g >= 0)
            acc.add('fp32', 'gt_err', (ref['disp'][..., 0] * 4.0 - g)[valid])
            acc.add('fp32', 'rough', lap4(ref['disp'][..., 0] * 4.0)[lap4(g) < 0.25])
            gt_full_fp32(acc, ref, gt)                                       # [1.3]
        elif stereo:
            acc.add('fp32', 'rough', lap4(ref['disp'][..., 0] * 4.0))
        if dump:
            compare(acc, 'hef', ref, hef_roles(dump), stereo, gt, args)
        if har:
            compare(acc, 'chain_q', ref, roles(q['qgeo'], q['qdet'], i), stereo, gt, args)
            compare(acc, 'geo_q', ref, roles({k: v[i:i + 1] for k, v in q['ggeo'].items()}, det), stereo, gt, args)
            compare(acc, 'det_q', ref, roles(geo, {k: v[i:i + 1] for k, v in q['gdet'].items()}), False, None, args)
    print(f"   {len(items)} Bilder ausgewertet", flush=True)
    if args.tartan and n_gt == 0:
        print("   ⚠️ keine GT gefunden (Sequenzen der Testbilder liegen lokal nicht vor?)")

    res = report(acc, variants, n_gt > 0)
    if har:
        print("\nLesart: hef ≈ chain_q bestätigt die Emulation. geo_q = Anteil Geometry, det_q = Anteil Detection;"
              "\n        Abstand hef/chain_q zu geo_q ≈ Anteil der quantisierten Backbone-Merkmale (nicht exakt additiv).")
    out = args.json or f"compare_hef_fp32{'_' + args.tag if args.tag else ''}.json"
    with open(out, 'w') as fh:
        json.dump({'tag': args.tag, 'dump': args.dump and os.path.abspath(args.dump),
                   'onnx_dir': os.path.abspath(args.onnx_dir),
                   'har_dir': args.har_dir and os.path.abspath(args.har_dir), 'har_overrides': overrides,
                   'n_images': len(items), 'n_gt': n_gt, 'results': res}, fh, indent=2)
    print(f"\nJSON: {out}")


if __name__ == '__main__':
    main()
