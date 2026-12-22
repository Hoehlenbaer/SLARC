"""
step3_quantize_compile.py — Schritt 3: ONNX → HAR → Quantisierung → HEF (Hailo-8)

Version 1.14 (22.12.2026)          Environment: hailo8_dfc (hailo_sdk_client, onnxruntime, numpy)
    1.14: Detection mit Eingang disp_s4 (step1 1.15/1.18): Eingänge aus der ONNX-Datei; Kalibrierung mit
          disp_s4 aus der FP32-Geometry (wie die Normalen); Zuordnung input_layerN → ONNX-Name wird neben
          HEF/HAR als hexapod_v5_<teil>_inputs.json gespeichert (für Benchmark/Pi, hef_layout 1.3). Mit
          zusätzlichem Eingang wird nicht gegen die feste Tabelle geprüft (Nummerierung des DFC weicht ab).
    1.13: input_map(strict=False): HAR-Eingänge, die hef_layout nicht kennt (z. B. input_layer6 bei zusätzlichem
          Eingang disp_s4), nur melden statt KeyError. Der DFC nummeriert die Eingänge je nach Graph anders
          (seg_dec32_disp: normals_s4 → input_layer6).

Ersetzt quantizer_split_v5-1.py. Unterschiede, mit Grund:
    - Kalibrierdaten für Geometry/Detection rechnet die FP32-ONNX-Kette aus Schritt 1 (onnxruntime),
      Eingang (grau − 114,495) / 57,63 wie im Training. V5.1/V5.2 rechneten sie mit dem DFC im Modus
      SDK_NATIVE ohne Normierung, und die Geometry fiel still auf Zufallsdaten zurück (DFC liefert
      eine Liste, der Code erwartete ein Dict).
    - Kein stiller Rückfall: fehlt etwas oder passt eine Form nicht, bricht das Skript ab.
    - Zuordnung ONNX-Eingang → HAR-Schicht über original_names im HN, geprüft gegen ../hef_layout.py.
    - Bereiche der Kalibrierdaten werden je Eingang ausgegeben und im Bericht gespeichert.
    - Geometry kalibriert nur mit echten Stereo-Paaren; Detection mit allen Bildern, Normalen aus der
      FP32-Geometry.
Unverändert: Normierung im Backbone-HEF (.alls), AvgPool-Reduktion, optimization_level 2,
Compiler wie V5.2-Produktion (Marcos Verlauf, 07.12.2026): Backbone max (14 ms), Geometry max (27 ms, 3 Kontexte),
Detection Level 2 (10 ms, 1 Kontext; max → map::at). Faltung: FPN und GeoStem gefaltet, YOLO-Head ungefaltet
(Schritt 1). V5.1 mit ungefaltetem FPN brauchte für die Detection Level 1 → 2 Kontexte, 19,9 ms.
Kontexte nur mit hailortcli parse-hef prüfen, die Log-Zeilen „partition to N contexts“ zählen nicht.
    1.1: Schalter --compiler-level (überschreibt den Wert je Teil, ohne Angabe gilt die Tabelle PARTS).
    1.2: Tabelle PARTS wieder wie V5.2 (max/max/2); 1.1 hatte fälschlich die DFC-Voreinstellung als Standard.
    1.4: input_map(strict=False) für den Compile-Test.
    1.12: --a16-onnx NAME (mehrfach): 16 Bit (a16_w16) für die Schicht(en), deren original_names den
         ONNX-Namen enthalten – unabhängig von der DFC-Nummerierung (conv12 …). Teile ohne Treffer bleiben
         unverändert, deshalb auch für alle Teile in einem Aufruf nutzbar. Befund 14.12.2026: 16 Bit nur für
         /stereo_head/cv_reduction/cv_reduction.1/Clip senkt den Geometry-Verlust von 7,2 auf 0,5 Punkte bad3
         (A16_CV_REDUCTION).
    1.11: --alls-extra ZEILE (mehrfach): zusätzliche Model-Script-Zeilen, wörtlich angehängt, z. B.
         "quantization_param(conv13, precision_mode=a16_w16)" für 16 Bit in einzelnen Schichten. Gilt für
         alle Teile des Aufrufs – deshalb mit Teilangabe aufrufen (z. B. nur geometry). Anlass:
         Rauschanalyse 14.12.2026 (noise_analysis 1.1), cv_reduction.2 partial SNR 2–5 dB.
    1.10: --w4-ratio R: model_optimization_config(compression_params, auto_4bit_weights_ratio=R). Der DFC setzt
         --compression bei Netzen unter 20 M Parametern still auf 0 („Reducing compression ratio to 0 …“, V5.3C,
         13.12.2026); erzwingen geht nur so. R = Anteil der Gewichte in 4 Bit (0,2 ≈ Stufe 1).
    1.9: --compression N: compression_level im model_optimization_flavor (Standard 0 wie bisher; DFC-Voreinstellung
         wäre 1). Ab 1 legt der DFC Gewichte großer Schichten in 4 Bit ab („Ratio of weights in 4bit“ im Log).
         Anlass: Pipeline-Messung 13.12.2026 – der Scheduler lädt bei jedem HEF-Wechsel die Gewichte neu,
         ≈ 1,1 ms je MB HEF, zusammen ≈ 14 ms je Frame. Kleinere HEFs sollen das verkürzen; Qualität mit
         --quantize-only + compare_hef_fp32 prüfen.
    1.8: --max-control U: max_control_utilization im resources_param (Standard 0,7). Compile-Test 1.11:
         shiftconv + 0,9 → Geometry 1 Kontext, Pi 221 FPS (hailortcli) statt 65 FPS bei 3 Kontexten.
    1.7: --qft-epochs N: post_quantization_optimization(finetune, epochs=N, dataset_size=n_calib) im Model-Script
         (Distill-Loss fiel bei V5.3T nach 4 Epochen noch; Geometry-Quantisierung kostet 1,7 Punkte bad3).
    1.6: Endknoten aus den Ausgängen der ONNX-Datei (für getrennte Detection-Ausgänge, step1 --split-det).
    1.5: Versuche zur Quantisierung ohne Compile (Anlass: compare_hef_fp32.py, 07.12.2026 – die quantisierten
         Backbone-Merkmale kosten den größten Teil der Genauigkeit, Detektionen wie FP32 nur 130/236):
         --out-dir (Ausgaben getrennt von den Eingaben in --dir), --quantize-only (quantisierte HAR, kein HEF),
         --clip P (activation_clipping auf ein Perzentil, z. B. 99.99; --clip-layers outputs|all).
    1.3: Einstellungen aus quantizer_split_v5-2.py (Marcos letztes Skript, 07.12.2026 hochgeladen):
         Geometry Level 1 + context_switch_param(mode=enabled) + resources_param(0.7/0.7) als map::at-Workaround,
         Detection max + context_switch_param, Backbone max. resources_param nur bei Level 0/1 (laut Skript nicht
         mit Level 2/max verträglich). Die Tabelle aus 1.2 stammte aus einer Chat-Zusammenfassung und war ungenau.

Eingaben in --dir (aus Schritt 1 und 2):
    hexapod_v5_{backbone,geometry,detection}[_simplified].onnx, calib_left/right/stereo.npy
Ausgaben in --dir:
    hexapod_v5_<teil>_parsed.har   nach dem Parsen (FP32)
    hexapod_v5_<teil>.har          nach Quantisierung + Compile (für check_det_decode.py)
    hexapod_v5_<teil>.hef          für den Pi
    <teil>_script.alls, report_step3_<teil>.json

Usage:
    python step3_quantize_compile.py --dir ~/slarc_models/V5.3                 # alle drei
    python step3_quantize_compile.py --dir ~/slarc_models/V5.3B backbone --quantize-only \
        --out-dir ~/slarc_models/V5.3B_q/clip9999 --clip 99.99                 # Versuch, ~10 min, dann compare_hef_fp32.py
    python step3_quantize_compile.py --dir ~/slarc_models/V5.3 geometry        # nur Geometry
    python step3_quantize_compile.py --dir ... --opt 0 --n-calib 64            # schneller Probelauf
"""

import argparse
import hashlib
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..'))
import hef_layout as hl  # noqa: E402

PARTS = {
    'backbone': {
        'inputs': {'input_layer1': [1, 1, 480, 640]},
        'outputs': ['f_s4', 'f_s8', 'f_s16', 'f_s32'],
        'compiler_level': 'max',                  # quantizer_split_v5-2.py
        'extra': [],
        'normalize': True,
    },
    'geometry': {
        'inputs': {'f_s4_l': [1, 64, 120, 160], 'f_s8_l': [1, 128, 60, 80],
                   'f_s4_r': [1, 64, 120, 160], 'f_s8_r': [1, 128, 60, 80]},
        'outputs': ['disp_s4', 'normals_s4', 'disp_s8'],
        'compiler_level': 1,                      # [1.3] quantizer_split_v5-2.py: map::at-Workaround
        'extra': ['context_switch_param(mode=enabled)',
                  'resources_param(max_control_utilization=0.7, max_compute_utilization=0.7)'],
        'normalize': False,
    },
    'detection': {
        'inputs': {'f_s4_l': [1, 64, 120, 160], 'f_s8_l': [1, 128, 60, 80],
                   'f_s16_l': [1, 128, 30, 40], 'f_s32_l': [1, 256, 15, 20],
                   'normals_s4': [1, 3, 120, 160]},
        'outputs': ['seg', 'yolo_s8', 'yolo_s16', 'yolo_s32'],
        'compiler_level': 'max',                  # [1.3] quantizer_split_v5-2.py
        'extra': ['context_switch_param(mode=enabled)'],
        'normalize': False,
    },
}
# ONNX-Eingangsname → (Quelle, Merkmal) wie in hef_layout
ONNX_INPUTS = hl.ONNX_INPUTS                                            # [1.14] eine Tabelle für alle Skripte
OPTIONAL_INPUTS = {'detection': {'disp_s4': [1, 1, 120, 160]}}         # [1.14] nur wenn die ONNX ihn hat


def md5(path):
    h = hashlib.md5()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def onnx_path(d, part):
    for n in (f'hexapod_v5_{part}_simplified.onnx', f'hexapod_v5_{part}.onnx'):
        if os.path.exists(os.path.join(d, n)):
            return os.path.join(d, n)
    sys.exit(f"ONNX für {part} fehlt in {d} – erst Schritt 1")


# =====================================================================
# FP32-MERKMALE MIT ONNX RUNTIME
# =====================================================================
class OnnxFeatures:
    def __init__(self, d):
        import onnxruntime as ort
        self.s = {p: ort.InferenceSession(onnx_path(d, p), providers=['CPUExecutionProvider'])
                  for p in ('backbone', 'geometry')}

    def _run(self, part, feeds, n):
        """Bild für Bild (Batchgröße 1 im Export), Ergebnis je Ausgang als NHWC-Batch."""
        sess = self.s[part]
        names = [o.name for o in sess.get_outputs()]
        acc = {k: [] for k in names}
        for i in range(n):
            out = sess.run(None, {k: v[i:i + 1] for k, v in feeds.items()})
            for k, a in zip(names, out):
                acc[k].append(np.transpose(a, (0, 2, 3, 1)))
            if (i + 1) % 64 == 0 or i + 1 == n:
                print(f"\r      {part}: {i + 1}/{n}", end='', flush=True)
        print()
        return {k: np.concatenate(v) for k, v in acc.items()}

    def backbone(self, gray):
        x = ((gray.astype(np.float32) - hl.NORM_MEAN) / hl.NORM_STD)[:, None]
        out = self._run('backbone', {'input_layer1': x}, len(gray))
        for k, shape in hl.BACKBONE_OUT_SHAPES.items():
            if k not in out or tuple(out[k].shape[1:]) != shape:
                sys.exit(f"Backbone-ONNX: Ausgang {k} fehlt oder hat falsche Form")
        return out

    def geometry(self, fl, fr):
        """[1.14] alle Geometry-Ausgänge (normals_s4, disp_s4 …) als NHWC."""
        nchw = lambda a: np.ascontiguousarray(np.transpose(a, (0, 3, 1, 2)))
        feeds = {'f_s4_l': nchw(fl['f_s4']), 'f_s8_l': nchw(fl['f_s8']),
                 'f_s4_r': nchw(fr['f_s4']), 'f_s8_r': nchw(fr['f_s8'])}
        return self._run('geometry', feeds, len(fl['f_s4']))


# =====================================================================
# DFC
# =====================================================================
def input_map(runner, part, strict=True):
    """ONNX-Eingangsname → HAR-Schicht (über original_names), geprüft gegen hef_layout.
    strict=False [1.4]: Abweichung nur melden (Compile-Test; die HEF passt dann nicht zu hef_layout)."""
    hn = runner.get_hn_dict()
    m = {}
    for name, layer in hn['layers'].items():
        if layer.get('type') == 'input_layer':
            for o in layer.get('original_names') or []:
                m[o] = name
    want = list(PARTS[part]['inputs'])
    missing = [w for w in want if w not in m]
    if missing:
        sys.exit(f"{part}: HN kennt die Eingänge {missing} nicht (original_names: {m})")
    if part in OPTIONAL_INPUTS and set(want) & set(OPTIONAL_INPUTS[part]):        # [1.14]
        print(f"   {part}: zusätzlicher Eingang → Zuordnung über die Namen (hexapod_v5_{part}_inputs.json)")
    elif part in ONNX_INPUTS:
        table = hl.GEOMETRY_INPUTS if part == 'geometry' else hl.DETECTION_INPUTS
        for onnx_name, har_name in m.items():
            if onnx_name in ONNX_INPUTS[part] and table.get(hl.short(har_name)) != ONNX_INPUTS[part][onnx_name]:
                if not strict:
                    print(f"   ⚠️ {part}: {har_name} = {onnx_name} (hef_layout erwartet {table.get(hl.short(har_name))}) – "
                          f"nur Compile-Test, HEF nicht für die Pipeline")
                    continue
                sys.exit(f"{part}: {har_name} = {onnx_name}, hef_layout erwartet "
                         f"{table.get(hl.short(har_name))} – Zuordnung prüfen, bevor kalibriert wird")
    return {w: m[w] for w in want}, hn


def output_feeders(hn):
    """[1.5] Schichten, die direkt in eine Ausgangsschicht münden (Backbone: die vier Aligner-Convs)."""
    res = []
    for name, layer in hn['layers'].items():
        if str(layer.get('type', '')).lower() == 'output_layer':
            res += list(layer.get('input', []))
    return sorted(set(res))


A16_CV_REDUCTION = '/stereo_head/cv_reduction/cv_reduction.1/Clip'                    # [1.12]


def layers_by_onnx(hn, onnx_names):
    """[1.12] HN-Schichten (voller Name), deren original_names einen der ONNX-Namen enthalten."""
    res = []
    for name, layer in hn['layers'].items():
        orig = layer.get('original_names') or []
        if any(o in orig for o in onnx_names) and layer.get('type') not in ('input_layer', 'output_layer'):
            res.append(name)
    return sorted(set(res))


def a16_lines(hn, onnx_names):
    """[1.12] Model-Script-Zeilen für 16 Bit; gibt (Zeilen, gefundene Schichten) zurück."""
    layers = layers_by_onnx(hn, onnx_names) if onnx_names else []
    if not layers:
        return [], []
    return [f"quantization_param([{','.join(layers)}], precision_mode=a16_w16)"], layers


def write_alls(path, part, hn, har_inputs, opt, calibset_size, compiler_level=None, clip=None,
               clip_layers='outputs', qft_epochs=None, qft_dataset=None, max_control=None, compression=0,
               w4_ratio=None):
    cfg = PARTS[part]
    level = compiler_level if compiler_level is not None else cfg['compiler_level']   # [1.1]
    pools = {}
    for name, layer in hn['layers'].items():
        t = str(layer.get('type', '')).lower()
        if 'pool' in t and 'avg' in t:
            k = layer.get('params', {}).get('kernel_shape', [0, 0])[1]
            pools.setdefault(k, []).append(name)
    lines = [f"model_optimization_flavor(optimization_level={opt}, compression_level={compression}, "   # [1.9]
             f"batch_size=4)"]
    if level is not None:
        lines.append(f"performance_param(compiler_optimization_level={level})")
    for e in cfg.get('extra', []):                                                      # [1.3]
        if e.startswith('resources_param') and str(level) not in ('0', '1'):
            continue                                  # laut quantizer_split_v5-2.py nicht mit Level 2/max
        if max_control and e.startswith('resources_param'):                             # [1.8]
            assert 'max_control_utilization=0.7' in e, e
            e = e.replace('max_control_utilization=0.7', f'max_control_utilization={max_control}')
        lines.append(e)
    if w4_ratio is not None:                                                            # [1.10]
        lines.append(f"model_optimization_config(compression_params, auto_4bit_weights_ratio={w4_ratio:.3f})")
    if calibset_size:
        lines.append(f"model_optimization_config(calibration, batch_size=4, calibset_size={calibset_size})")
    if cfg['normalize']:
        lines.append(f"norm_0 = normalization([{hl.NORM_MEAN:.3f}], [{hl.NORM_STD:.3f}], "
                     f"{har_inputs['input_layer1']})")
    if clip:                                                                            # [1.5]
        lo = round(100.0 - clip, 6)
        if clip_layers == 'all':
            sel = '{*}'
        else:
            feeders = output_feeders(hn)
            if not feeders:
                sys.exit(f"{part}: keine Schichten vor den Ausgängen im HN gefunden – --clip-layers all?")
            sel = '[' + ','.join(feeders) + ']'
        lines.append(f"pre_quantization_optimization(activation_clipping, layers={sel}, mode=percentile, "
                     f"clipping_values=[{lo}, {clip}])")
    if qft_epochs:                                                                      # [1.7]
        ds = f", dataset_size={qft_dataset}" if qft_dataset else ""
        lines.append(f"post_quantization_optimization(finetune, policy=enabled, epochs={qft_epochs}{ds})")
    for k, factors in ((60, '[6,8]'), (30, '[6,8]'), (15, '[3,4]')):
        if pools.get(k):
            lines.append(f"pre_quantization_optimization(global_avgpool_reduction, "
                         f"layers=[{','.join(sorted(pools[k]))}], division_factors={factors})")
    with open(path, 'w') as f:
        f.write("\n".join(lines) + "\n")
    return lines


def stats(a):
    a = a.astype(np.float32)
    flat = a.ravel()
    sample = flat[np.random.default_rng(0).integers(0, flat.size, size=min(flat.size, 2_000_000))]
    p = np.percentile(sample, [0.01, 1, 99, 99.99])
    return {'shape': list(a.shape), 'min': float(flat.min()), 'max': float(flat.max()),
            'p0.01': float(p[0]), 'p1': float(p[1]), 'p99': float(p[2]), 'p99.99': float(p[3]),
            'mean': float(flat.mean()), 'std': float(flat.std())}


def calib_feed(part, d, feats, n_calib):
    L = np.load(os.path.join(d, 'calib_left.npy'), mmap_mode='r')
    R = np.load(os.path.join(d, 'calib_right.npy'), mmap_mode='r')
    S = np.load(os.path.join(d, 'calib_stereo.npy'))
    if part == 'geometry':
        idx = np.nonzero(S)[0]
        if len(idx) < 64:
            sys.exit(f"Nur {len(idx)} Stereo-Paare – Geometry braucht echte Paare (Schritt 2)")
    else:
        idx = np.arange(len(L))
    idx = idx[:n_calib] if n_calib else idx
    n = len(idx)
    gl = np.asarray(L[idx]); gr = np.asarray(R[idx])
    if part == 'backbone':
        return {'input_layer1': gl.astype(np.float32)[..., None]}, n   # Rohbild, Normierung im HEF
    print(f"   FP32-Merkmale für {n} Bilder (onnxruntime)...")
    fl = feats.backbone(gl)
    if part == 'geometry':
        fr = feats.backbone(gr)
        return {'f_s4_l': fl['f_s4'], 'f_s8_l': fl['f_s8'], 'f_s4_r': fr['f_s4'], 'f_s8_r': fr['f_s8']}, n
    fr = feats.backbone(gr) if S[idx].any() else fl
    geo = feats.geometry(fl, fr)                                        # [1.14] Normalen und disp_s4
    feed = {'f_s4_l': fl['f_s4'], 'f_s8_l': fl['f_s8'], 'f_s16_l': fl['f_s16'], 'f_s32_l': fl['f_s32'],
            'normals_s4': geo['normals_s4']}
    if 'disp_s4' in PARTS[part]['inputs']:
        feed['disp_s4'] = geo['disp_s4']
    return feed, n


def process(part, args, feats):
    from hailo_sdk_client import ClientRunner
    d = args.dir
    out = args.out_dir or d                                                             # [1.5]
    os.makedirs(out, exist_ok=True)
    cfg = PARTS[part]
    t0 = time.time()
    print("\n" + "=" * 70 + f"\n🚀 {part}\n" + "=" * 70)
    name = f'hexapod_v5_{part}_simplified'           # Netzname wie V5.2 → gleiche Schichtnamen
    src = onnx_path(d, part)
    if part in OPTIONAL_INPUTS:                                         # [1.14] optionale Eingänge laut ONNX
        try:
            import onnx
            have = {i.name for i in onnx.load(src).graph.input}
        except ImportError:
            have = set()
        PARTS[part]['inputs'] = {**{k: v for k, v in PARTS[part]['inputs'].items()
                                    if k not in OPTIONAL_INPUTS[part]},
                                 **{k: v for k, v in OPTIONAL_INPUTS[part].items() if k in have}}
        cfg = PARTS[part]
    parsed_har = os.path.join(out, f'hexapod_v5_{part}_parsed.har')
    print(f"① Parsen {os.path.basename(src)} → {os.path.basename(parsed_har)}")
    runner = ClientRunner(hw_arch='hailo8')
    try:                                                                # [1.6] Ausgänge aus der ONNX-Datei
        import onnx
        ends = [o.name for o in onnx.load(src).graph.output]
    except ImportError:
        ends = cfg['outputs']
    if ends != cfg['outputs']:
        print(f"   Ausgänge laut ONNX: {', '.join(ends)}")
    runner.translate_onnx_model(src, name, start_node_names=list(cfg['inputs']),
                                end_node_names=ends, net_input_shapes=cfg['inputs'])
    runner.save_har(parsed_har)

    har_inputs, hn = input_map(runner, part)
    print(f"② Eingänge: {', '.join(f'{k} → {hl.short(v)}' for k, v in har_inputs.items())}")
    if part in ONNX_INPUTS:                                             # [1.14] Zuordnung für Benchmark/Pi
        with open(hl.inputs_json_path(os.path.join(out, 'x'), part), 'w') as f:
            json.dump({hl.short(v): k for k, v in har_inputs.items()}, f, indent=2)
    alls = os.path.join(out, f'{part}_script.alls')
    lines = write_alls(alls, part, hn, har_inputs, args.opt, args.calibset_size, args.compiler_level,
                       args.clip, args.clip_layers, args.qft_epochs, args.n_calib, args.max_control,
                       args.compression, args.w4_ratio)
    extra = list(args.alls_extra)                                                       # [1.11]
    if args.a16_onnx:                                                                   # [1.12]
        a16, found = a16_lines(hn, args.a16_onnx)
        print(f"   16 Bit ({part}): {', '.join(hl.short(l) for l in found) if found else 'keine Schicht passt'}")
        extra += a16
    if extra:
        lines = lines + extra
        with open(alls, 'w') as f:
            f.write('\n'.join(lines) + '\n')
    print("③ Model-Script:\n      " + "\n      ".join(lines))

    print(f"④ Kalibrierdaten")
    feed_by_onnx, n = calib_feed(part, d, feats, args.n_calib)
    calib, st = {}, {}
    for onnx_name, arr in feed_by_onnx.items():
        layer = har_inputs[onnx_name]
        want = tuple(cfg['inputs'][onnx_name][i] for i in (2, 3, 1))
        if tuple(arr.shape[1:]) != want:
            sys.exit(f"Kalibrierdaten {onnx_name}: Form {arr.shape[1:]}, erwartet {want}")
        calib[layer] = np.ascontiguousarray(arr, dtype=np.float32)
        st[onnx_name] = stats(arr)
        s = st[onnx_name]
        print(f"      {onnx_name:11} → {hl.short(layer):13} n={n:4d}  min {s['min']:8.3f}  "
              f"p0.01 {s['p0.01']:8.3f}  p99.99 {s['p99.99']:8.3f}  max {s['max']:8.3f}  std {s['std']:.3f}")
    gb = sum(a.nbytes for a in calib.values()) / 1e9
    print(f"      Speicher Kalibrierdaten: {gb:.1f} GB")

    print(f"⑤ Quantisieren (optimization_level={args.opt})...")
    runner = ClientRunner(har=parsed_har, hw_arch='hailo8')
    runner.load_model_script(alls)
    runner.optimize(calib)
    if args.quantize_only:                                                              # [1.5]
        har = os.path.join(out, f'hexapod_v5_{part}.har')
        runner.save_har(har)
        print(f"🎉 quantisierte HAR {har}, {(time.time() - t0) / 60:.1f} min (kein HEF, --quantize-only)")
        report = {'part': part, 'created': time.strftime('%Y-%m-%d %H:%M:%S'), 'onnx': os.path.basename(src),
                  'onnx_md5': md5(src), 'alls': lines, 'n_calib': n, 'calib_stats': st,
                  'har_inputs': har_inputs, 'quantize_only': True, 'minutes': round((time.time() - t0) / 60, 1)}
        with open(os.path.join(out, f'report_step3_{part}.json'), 'w') as f:
            json.dump(report, f, indent=2)
        return True
    print("⑥ Kompilieren...")
    hef_bytes = runner.compile()
    hef = os.path.join(out, f'hexapod_v5_{part}.hef')
    with open(hef, 'wb') as f:
        f.write(hef_bytes)
    har = os.path.join(out, f'hexapod_v5_{part}.har')
    runner.save_har(har)
    print(f"🎉 {os.path.basename(hef)} ({os.path.getsize(hef) / 1024:.0f} KB), md5 {md5(hef)}, "
          f"{(time.time() - t0) / 60:.1f} min")
    report = {'part': part, 'created': time.strftime('%Y-%m-%d %H:%M:%S'), 'onnx': os.path.basename(src),
              'onnx_md5': md5(src), 'alls': lines, 'n_calib': n, 'calib_stats': st,
              'har_inputs': har_inputs, 'hef': os.path.basename(hef), 'hef_md5': md5(hef),
              'minutes': round((time.time() - t0) / 60, 1)}
    with open(os.path.join(out, f'report_step3_{part}.json'), 'w') as f:
        json.dump(report, f, indent=2)
    return True


def main():
    ap = argparse.ArgumentParser(description='Schritt 3: Quantisierung und Compile für Hailo-8')
    ap.add_argument('parts', nargs='*', default=list(PARTS), help='backbone geometry detection (default alle)')
    ap.add_argument('--dir', default=os.path.expanduser('~/slarc_models/V5.3'))
    ap.add_argument('--opt', type=int, default=2, help='optimization_level (2 = final, 0 = Probelauf)')
    ap.add_argument('--compiler-level', default=None, choices=['0', '1', '2', 'max'],
                    help='compiler_optimization_level für alle Teile; ohne Angabe wie V5.2 (Backbone/Geometry max, Detection 2)')
    ap.add_argument('--n-calib', type=int, default=512,
                    help='höchstens so viele Bilder je Teil (Speicher: Geometry ~7,5 GB bei 512)')
    ap.add_argument('--calibset-size', type=int, default=0,
                    help='Bilder für die Kalibrierung im DFC (0 = DFC-Standard 64)')
    ap.add_argument('--out-dir', help='[1.5] Ausgaben hierhin statt nach --dir (Eingaben bleiben in --dir)')
    ap.add_argument('--max-control', type=float,
                    help='[1.8] max_control_utilization für Teile mit resources_param (Geometry), Standard 0.7')
    ap.add_argument('--compression', type=int, default=0, choices=range(6),
                    help='[1.9] compression_level 0–5 (Anteil 4-Bit-Gewichte, 0 = aus)')
    ap.add_argument('--a16-onnx', action='append', default=[], metavar='ONNX_NAME',
                    help=f'[1.12] 16 Bit für diese ONNX-Schicht (mehrfach), z. B. {A16_CV_REDUCTION}')
    ap.add_argument('--alls-extra', action='append', default=[], metavar='ZEILE',
                    help='[1.11] zusätzliche Model-Script-Zeile (mehrfach), z. B. 16 Bit für einzelne Schichten')
    ap.add_argument('--w4-ratio', type=float,
                    help='[1.10] Anteil 4-Bit-Gewichte erzwingen (z. B. 0.2), auch unter 20 M Parametern')
    ap.add_argument('--qft-epochs', type=int, help='[1.7] QFT-Epochen (Standard des DFC bei Level 2: 4)')
    ap.add_argument('--quantize-only', action='store_true', help='[1.5] nur quantisieren, HAR speichern, kein Compile')
    ap.add_argument('--clip', type=float, help='[1.5] activation_clipping, oberes Perzentil (z. B. 99.99)')
    ap.add_argument('--clip-layers', choices=['outputs', 'all'], default='outputs',
                    help='[1.5] outputs = nur Schichten vor den Ausgängen (Standard), all = alle Schichten')
    args = ap.parse_args()
    for p in args.parts:
        if p not in PARTS:
            sys.exit(f"Unbekannter Teil {p}")
    try:
        import hailo_sdk_client  # noqa: F401
    except ImportError:
        sys.exit("hailo_sdk_client fehlt – conda activate hailo8_dfc")
    feats = OnnxFeatures(args.dir) if set(args.parts) - {'backbone'} else None
    ok = {}
    for p in [q for q in PARTS if q in args.parts]:
        ok[p] = process(p, args, feats)
    print("\n" + "=" * 70)
    for p, r in ok.items():
        print(f"   {p:10} {'✅' if r else '❌'}")
    print("Weiter mit Schritt 4 (Prüfung): siehe README.md")


if __name__ == '__main__':
    main()
