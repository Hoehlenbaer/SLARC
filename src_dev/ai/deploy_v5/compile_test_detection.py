"""
compile_test_detection.py — Compile-Test Detection-HEF mit Zufallsgewichten (Seg-Decoder, Disparität für Seg)

Version 1.3 (18.12.2026)
    1.3: --resources U überschreibt die resources_param-Zeile der x2-Varianten (max_control/max_compute = U),
         --single-context erzwingt einen Kontext (context_switch_param(mode=disabled)). Anlass: x2_fpn128 mit
         Level 1 + 0,9 → map::at in der Partitionssuche (eine 1-Kontext-Lösung war gültig, der DFC wählte 2).
         Die Ausgabe landet je Einstellung in einem eigenen Unterordner (<variante>_r070, _1ctx), damit nichts
         überschrieben wird.
    1.2: Größte Variante in zwei Kontexten (Marco 18.12.2026: erst kompilieren, dann trainieren; Latenz hängt an
         der Kontextzahl, nicht an der Rechenzeit im Kontext). Alle mit Decoder + disp_s4; Compiler Level 1 +
         resources_param(Control/Compute 0,9) – mit Level max lief FPN 128 in den Allocator-Timeout (map::at):
         x2_fpn128            FPN 128, Köpfe 128, Decoder 64
         x2_fpn128_h192       FPN 128, Köpfe 192, Decoder 64
         x2_f128_h192_d128    FPN 128, Köpfe 192, Decoder 128
         x2_f128_h192_d128_a  dasselbe + ASPP auf s16 (fused_hexapod_v5 1.19)
         Pro Variante 'level' und 'alls_extra' (Zeilen ans Ende des .alls).
    1.1: Breitere Detection auf Basis seg_dec64_disp (1 Kontext, Control/Compute 92/40 %), fused_hexapod_v5 1.18:
         dw_fpn96        FPN 96 statt 64 Kanäle
         dw_fpn128       FPN 128
         dw_head192      YOLO-Köpfe 192 statt 128
         dw_fpn128_h192  FPN 128 + Köpfe 192

Frage (Marco, 18.12.2026): Passt ein Seg-Decoder auf s4 (fused_hexapod_v5 1.17) mit Disparität als Eingang in die
Detection-HEF, und was kostet er? Stand v53cu: Detection 1 Kontext, Control/Compute 91/42 %, 8,7 ms in der
Pi-Pipeline. Ein zweiter Kontext kostete bei V5.1 ≈ 10 ms; Reserve zum 15-FPS-Ziel ≈ 15 ms.

Varianten (alle --split-det wie der Deploy-Stand):
    det_ref         heutige Detection (LRASPP ohne Decoder)
    seg_dec64       + Decoder Breite 64, ohne Disparität
    seg_dec64_disp  + Decoder 64 + Eingang disp_s4 (1×120×160)
    seg_dec32_disp  + Decoder 32 + disp_s4 (Rückfall, falls 64 zwei Kontexte braucht)
Compiler wie Schritt 3 für die Detection (Level max + context_switch). Gewichte und Kalibrierung sind Zufall
(Normalen gleichverteilt in ±1, Disparität in 0…48 s4-px, Merkmale Normal × 5) – nur Struktur, Kontexte, Zeit.

Teil 1, Export (WSL, conda activate stereo_wsl):
    python compile_test_detection.py export --out ~/slarc_models/compile_test_det
Teil 2, Compile (WSL, conda activate hailo8_dfc):
    python compile_test_detection.py compile --out ~/slarc_models/compile_test_det
Teil 3, Pi (venv ai), je Variante:
    hailortcli parse-hef <v>/detection.hef | grep -i context ; hailortcli benchmark --time-to-run 15 <v>/detection.hef
"""

import argparse
import contextlib
import io
import json
import logging
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, '..'))

DET_INPUTS = {'f_s4_l': (1, 64, 120, 160), 'f_s8_l': (1, 128, 60, 80), 'f_s16_l': (1, 128, 30, 40),
              'f_s32_l': (1, 256, 15, 20), 'normals_s4': (1, 3, 120, 160)}
DET_OUTPUTS = ['seg'] + [f'yolo_s{s}_{t}' for s in (8, 16, 32) for t in ('reg', 'obj', 'cls')]

X2 = dict(level='1', alls_extra=['resources_param(max_control_utilization=0.9, max_compute_utilization=0.9)'])

VARIANTS = {
    'det_ref':        dict(v5x={}),
    'seg_dec64':      dict(v5x={'seg_decoder': 64}),
    'seg_dec64_disp': dict(v5x={'seg_decoder': 64, 'seg_disp_input': True}),
    'seg_dec32_disp': dict(v5x={'seg_decoder': 32, 'seg_disp_input': True}),
    # [1.1] Breite statt Tiefe, Basis seg_dec64_disp
    'dw_fpn96':       dict(v5x={'seg_decoder': 64, 'seg_disp_input': True, 'fpn_ch': 96}),
    'dw_fpn128':      dict(v5x={'seg_decoder': 64, 'seg_disp_input': True, 'fpn_ch': 128}),
    'dw_head192':     dict(v5x={'seg_decoder': 64, 'seg_disp_input': True, 'yolo_width': 192}),
    'dw_fpn128_h192': dict(v5x={'seg_decoder': 64, 'seg_disp_input': True, 'fpn_ch': 128, 'yolo_width': 192}),
    # [1.2] zwei Kontexte erlaubt, Level 1 + resources_param 0,9
    'x2_fpn128':           dict(v5x={'seg_decoder': 64, 'seg_disp_input': True, 'fpn_ch': 128}, **X2),
    'x2_fpn128_h192':      dict(v5x={'seg_decoder': 64, 'seg_disp_input': True, 'fpn_ch': 128, 'yolo_width': 192},
                                **X2),
    'x2_f128_h192_d128':   dict(v5x={'seg_decoder': 128, 'seg_disp_input': True, 'fpn_ch': 128, 'yolo_width': 192},
                                **X2),
    'x2_f128_h192_d128_a': dict(v5x={'seg_decoder': 128, 'seg_disp_input': True, 'fpn_ch': 128, 'yolo_width': 192,
                                     'seg_aspp': True}, **X2),
}


def io_of(v):
    ins = dict(DET_INPUTS)
    if v['v5x'].get('seg_disp_input'):
        ins['disp_s4'] = (1, 1, 120, 160)
    return ins, list(DET_OUTPUTS)


def export(args):
    import torch
    with contextlib.redirect_stdout(io.StringIO()):
        import step1_export_onnx as s1
    torch.manual_seed(args.seed)
    for name in args.variants:
        v = VARIANTS[name]
        model = s1.build_model(sliced=True, hourglass=True, extra=dict(v['v5x']) or None)
        sh = model.seg_head
        if getattr(sh, 'decoder', None) is not None:                       # Null-Start würde entfernt
            torch.nn.init.normal_(sh.decoder_out.weight, std=0.05)
        if getattr(sh, 'aspp', None) is not None:                          # [1.2]
            torch.nn.init.normal_(sh.aspp_proj.weight, std=0.05)
        s1.quiet(s1.fh.fold_repconv, model)
        s1.quiet(s1.fh.enable_deploy_flags, model)
        model.eval()
        wrapper = s1.fh.DetectionWrapper(model, split=True).eval()
        ins, outs = io_of(v)
        dummy = tuple(torch.randn(*s) for s in ins.values())
        d = os.path.join(args.out, name)
        os.makedirs(d, exist_ok=True)
        raw = os.path.join(d, 'detection.onnx')
        kw = {'dynamo': False} if 'dynamo' in s1.inspect.signature(torch.onnx.export).parameters else {}
        with torch.no_grad():
            torch.onnx.export(wrapper, dummy, raw, input_names=list(ins), output_names=outs,
                              opset_version=13, do_constant_folding=True, **kw)
        import onnx
        from onnxsim import simplify
        m, ok = simplify(onnx.load(raw))
        if not ok:
            sys.exit(f"onnxsim: Prüfung fehlgeschlagen ({name})")
        onnx.save(m, os.path.join(d, 'detection_simplified.onnx'))
        n_conv = sum(1 for n in m.graph.node if n.op_type == 'Conv')
        print(f"   {name:15} → {d}/detection_simplified.onnx  ({len(m.graph.node)} Knoten, {n_conv} Conv)")
    print("Weiter: conda activate hailo8_dfc; python compile_test_detection.py compile --out ...")


def compile_all(args):
    from hailo_sdk_client import ClientRunner
    import step3_quantize_compile as s3
    from compile_test_geometry import LogCapture, contexts_from_log
    rng = np.random.default_rng(args.seed)
    rows = []
    for name in args.variants:
        src = os.path.join(args.out, name, 'detection_simplified.onnx')
        tag = (f"_r{int(round(args.resources * 100)):03d}" if args.resources is not None else '') + \
              ('_1ctx' if args.single_context else '')                               # [1.3]
        d = os.path.join(args.out, name + tag)
        os.makedirs(d, exist_ok=True)
        if not os.path.exists(src):
            print(f"   {name}: {src} fehlt – erst Teil 1")
            continue
        print("\n" + "=" * 70 + f"\n{name}{tag}\n" + "=" * 70)
        ins, outs = io_of(VARIANTS[name])
        cap = LogCapture()
        cap.setFormatter(logging.Formatter('%(name)s %(levelname)s %(message)s'))
        roots = [logging.getLogger()] + [logging.getLogger(n) for n in list(logging.root.manager.loggerDict)
                                          if n.startswith('hailo')]
        for lg in roots:
            lg.addHandler(cap)
        t0 = time.time()
        try:
            runner = ClientRunner(hw_arch='hailo8')
            for n in list(logging.root.manager.loggerDict):
                lg = logging.getLogger(n)
                if n.startswith('hailo') and lg not in roots:
                    lg.addHandler(cap)
                    roots.append(lg)
            runner.translate_onnx_model(src, 'hexapod_v5_detection_simplified', start_node_names=list(ins),
                                        end_node_names=outs, net_input_shapes=ins)
            har_inputs, hn = s3.input_map(runner, 'detection', strict=False)
            for lname, layer in hn['layers'].items():                          # zusätzlicher Eingang disp_s4
                if layer.get('type') == 'input_layer':
                    for o in layer.get('original_names') or []:
                        if o in ins and o not in har_inputs:
                            har_inputs[o] = lname
            alls = os.path.join(d, 'detection_script.alls')
            v = VARIANTS[name]
            level = args.compiler_level or v.get('level')                            # [1.2]
            s3.write_alls(alls, 'detection', hn, har_inputs, args.opt, args.n_calib, level)
            extra = list(v.get('alls_extra') or [])
            if args.resources is not None:                                           # [1.3]
                extra = [e for e in extra if not e.startswith('resources_param')]
                extra.append(f"resources_param(max_control_utilization={args.resources}, "
                             f"max_compute_utilization={args.resources})")
            if args.single_context:
                with open(alls) as f:
                    txt = f.read().replace('context_switch_param(mode=enabled)', 'context_switch_param(mode=disabled)')
                if 'context_switch_param(mode=disabled)' not in txt:
                    txt += 'context_switch_param(mode=disabled)\n'
                with open(alls, 'w') as f:
                    f.write(txt)
            if extra:
                with open(alls, 'a') as f:
                    f.write('\n'.join(extra) + '\n')
            calib = {}
            for onnx_name, layer in har_inputs.items():
                n, c, h, w = ins[onnx_name]
                if onnx_name == 'normals_s4':
                    a = rng.uniform(-1, 1, (args.n_calib, h, w, c))
                elif onnx_name == 'disp_s4':
                    a = rng.uniform(0, 48, (args.n_calib, h, w, c))
                else:
                    a = rng.standard_normal((args.n_calib, h, w, c)) * 5.0
                calib[layer] = a.astype(np.float32)
            runner.load_model_script(alls)
            runner.optimize(calib)
            stdout = io.StringIO()
            with contextlib.redirect_stdout(stdout):
                hef_bytes = runner.compile()
            hef = os.path.join(d, 'detection.hef')
            with open(hef, 'wb') as f:
                f.write(hef_bytes)
            log = "\n".join(cap.lines) + "\n" + stdout.getvalue()
            ok = True
        except Exception as e:
            log = "\n".join(cap.lines) + f"\nFEHLER: {e!r}"
            hef, ok = None, False
        finally:
            for lg in roots:
                lg.removeHandler(cap)
        core = 'hailo_sdk.core.log'
        if os.path.exists(core):
            import shutil
            shutil.copy(core, os.path.join(d, core))
            with open(core, errors='replace') as f:
                log += "\n\n===== hailo_sdk.core.log =====\n" + f.read()
        with open(os.path.join(d, 'compile.log'), 'w') as f:
            f.write(log)
        ctx = contexts_from_log(log)
        row = {'variant': name + tag, 'ok': ok, 'contexts': ctx, 'minutes': round((time.time() - t0) / 60, 1),
               'hef_kb': round(os.path.getsize(hef) / 1024) if hef else None}
        rows.append(row)
        print(f"   → {'✅' if ok else '❌'} Kontexte {ctx if ctx is not None else '? (siehe compile.log)'}, "
              f"HEF {row['hef_kb']} KB, {row['minutes']} min")
    print("\nVariante         ok  Kontexte(Log)  HEF KB  min   – verbindlich: hailortcli parse-hef auf dem Pi")
    for r in rows:
        print(f"{r['variant']:16} {'✅' if r['ok'] else '❌'}  {str(r['contexts']):>13}  {str(r['hef_kb']):>6}  {r['minutes']:>4}")
    with open(os.path.join(args.out, 'compile_test.json'), 'w') as f:
        json.dump(rows, f, indent=2)


def main():
    ap = argparse.ArgumentParser(description='Compile-Test Detection-HEF mit Zufallsgewichten')
    ap.add_argument('step', choices=['export', 'compile'])
    ap.add_argument('--out', default=os.path.expanduser('~/slarc_models/compile_test_det'))
    ap.add_argument('--variants', nargs='+', default=list(VARIANTS), choices=list(VARIANTS))
    ap.add_argument('--opt', type=int, default=0)
    ap.add_argument('--compiler-level', default=None, choices=['0', '1', '2', 'max'])
    ap.add_argument('--n-calib', type=int, default=64)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--resources', type=float, help='[1.3] resources_param max_control/max_compute, z. B. 0.7')
    ap.add_argument('--single-context', action='store_true', help='[1.3] einen Kontext erzwingen')
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    export(args) if args.step == 'export' else compile_all(args)


if __name__ == '__main__':
    main()
