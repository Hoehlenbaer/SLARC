"""
compare_hef_fp32.py — Quantisierungsverlust der HEFs gegenüber FP32 (WSL)

Version 1.0 (07.12.2026)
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
        n = geo['normals_s4'] if normals is None else normals
        feed = {'f_s4_l': nchw(bl['f_s4']), 'f_s8_l': nchw(bl['f_s8']), 'f_s16_l': nchw(bl['f_s16']),
                'f_s32_l': nchw(bl['f_s32']), 'normals_s4': nchw(n)}
        det = _to_roles(self._run('detection', feed), hl.DETECTION_OUT_SHAPES)
        return geo, det


class HarQuant(HarChain):
    """Quantisierte Emulation der HAR-Dateien (SDK_QUANTIZED, normalization im Modell → Rohbild)."""

    def __init__(self, har_dir):
        super().__init__(har_dir, context='fp_optimized')
        from hailo_sdk_client import InferenceContext
        self.ctx = InferenceContext.SDK_QUANTIZED
        self.normalize = False
        print("   Kontext: quantized (SDK_QUANTIZED)")
        self.to_name = {r: r for r in hl.BACKBONE_OUT_SHAPES}

    def backbone(self, g):
        name_in = self.inputs['backbone'][0][0]
        return _to_roles(self._infer('backbone', {name_in: g.astype(np.float32)[None, ..., None]}),
                         hl.BACKBONE_OUT_SHAPES)

    def geometry(self, bl, br):
        src = {'feat_l': bl, 'feat_r': br}
        plan = hl.plan_inputs(self.inputs['geometry'], hl.GEOMETRY_INPUTS, self.to_name)
        return _to_roles(self._infer('geometry', {name: src[s_][f] for name, s_, f in plan}),
                         hl.GEOMETRY_OUT_SHAPES)

    def detection(self, bl, normals):
        plan = hl.plan_inputs(self.inputs['detection'], hl.DETECTION_INPUTS, self.to_name)
        feed = {name: (normals if s_ == 'normals' else bl[f]) for name, s_, f in plan}
        return _to_roles(self._infer('detection', feed), hl.DETECTION_OUT_SHAPES)


def roles(geo, det):
    """Batch-1-Ergebnisse → Rollen HWC wie load_hailo_dump."""
    r = {k: det[k][0] for k in YOLO + ('seg',)}
    r['normals'] = geo['normals_s4'][0]
    r['disp'] = geo['disp_s4'][0]
    return r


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
    return res


# =====================================================================
# MAIN
# =====================================================================
def main():
    ap = argparse.ArgumentParser(description='Quantisierungsverlust HEF gegen FP32')
    ap.add_argument('--dump', required=True, help='Ordner mit .npz aus benchmark_hailo_V6.py --dump')
    ap.add_argument('--onnx-dir', required=True, help='Ordner mit hexapod_v5_*_simplified.onnx (Schritt 1)')
    ap.add_argument('--har-dir', help='Ordner mit hexapod_v5_*.har (Schritt 3) für die Aufteilung je Teil')
    ap.add_argument('--tartan', help='TartanAir-Wurzel für Ground Truth der Testpaare')
    ap.add_argument('--conf', type=float, default=0.30)
    ap.add_argument('--json', default='compare_hef_fp32.json')
    args = ap.parse_args()

    files = sorted(glob.glob(os.path.join(args.dump, '*.npz')))
    if not files:
        sys.exit(f"Keine .npz in {args.dump}")
    print(f"{len(files)} Dumps aus {args.dump}")
    onnx = OnnxRef(args.onnx_dir)
    har = HarQuant(args.har_dir) if args.har_dir else None
    idx = tartan_index(args.tartan) if args.tartan else None
    if idx is not None:
        print(f"   TartanAir: {len(idx)} Sequenzen mit depth_left")

    acc = Acc()
    variants = ['hef'] + (['chain_q', 'geo_q', 'det_q'] if har else [])
    n_gt = 0
    for i, f in enumerate(files):
        name = os.path.splitext(os.path.basename(f))[0]
        d = np.load(f)
        gl, gr = d['img_l'], d['img_r']
        stereo = not np.array_equal(gl, gr)
        bl, br, geo, det = onnx.run(gl, gr)
        ref = roles(geo, det)
        gt = gt_for(name, idx) if (idx is not None and stereo) else None
        n_gt += gt is not None
        if gt is not None:                                       # FP32 selbst gegen GT
            g = gt[2::4, 2::4]
            xs4 = (np.arange(160) * 4 + 2)[None, :]
            valid = (g > 0) & (g < 192) & (xs4 - g >= 0)
            acc.add('fp32', 'gt_err', (ref['disp'][..., 0] * 4.0 - g)[valid])
            acc.add('fp32', 'rough', lap4(ref['disp'][..., 0] * 4.0)[lap4(g) < 0.25])
        elif stereo:
            acc.add('fp32', 'rough', lap4(ref['disp'][..., 0] * 4.0))
        compare(acc, 'hef', ref, hef_roles(f), stereo, gt, args)
        if har:
            ql, qr = har.backbone(gl), har.backbone(gr)
            qgeo = har.geometry(ql, qr)
            qdet = har.detection(ql, qgeo['normals_s4'])
            compare(acc, 'chain_q', ref, roles(qgeo, qdet), stereo, gt, args)
            ggeo = har.geometry(bl, br)                                  # nur Geometry quantisiert
            compare(acc, 'geo_q', ref, roles(ggeo, det), stereo, gt, args)
            gdet = har.detection(bl, geo['normals_s4'])                  # nur Detection quantisiert
            compare(acc, 'det_q', ref, roles(geo, gdet), False, None, args)
        print(f"   [{i + 1}/{len(files)}] {name}{'' if stereo else ' (mono)'}"
              f"{'  GT' if gt is not None else ''}", flush=True)
    if idx is not None and n_gt == 0:
        print("   ⚠️ keine GT gefunden (Namen env_Pxxx_nnnnnn erwartet)")

    res = report(acc, variants, n_gt > 0)
    if har:
        print("\nLesart: hef ≈ chain_q bestätigt die Emulation. geo_q = Anteil Geometry, det_q = Anteil Detection;"
              "\n        Abstand hef/chain_q zu geo_q ≈ Anteil der quantisierten Backbone-Merkmale (nicht exakt additiv).")
    with open(args.json, 'w') as fh:
        json.dump({'dump': os.path.abspath(args.dump), 'onnx_dir': os.path.abspath(args.onnx_dir),
                   'har_dir': args.har_dir and os.path.abspath(args.har_dir), 'n_images': len(files),
                   'n_gt': n_gt, 'results': res}, fh, indent=2)
    print(f"\nJSON: {args.json}")


if __name__ == '__main__':
    main()
