"""
step1_export_onnx.py — Schritt 1: Gewichte laden und die drei ONNX-Teile exportieren

Version 1.18 (22.12.2026)          Environment: stereo_wsl (torch, timm, onnx, onnxruntime, onnxsim)
    1.18: Eingang disp_s4 der Detection auch in der Prüfung (vorher nur im Export → Prüfung brach ab);
          Pipeline/step3/hef_layout kennen ihn jetzt (hef_layout 1.3, step3 1.14, benchmark 6.7).
    1.17: seg_aspp aus dem Checkpoint (fused_hexapod_v5 1.19).
    1.16: fpn_ch und yolo_width aus dem Checkpoint (fused_hexapod_v5 1.18).
    1.15: seg_decoder und seg_disp_input aus dem Checkpoint (fused_hexapod_v5 1.17); mit seg_disp_input bekommt
          die Detection den Eingang disp_s4 (1×1×120×160). Achtung: Pipeline (hef_layout, Benchmark) und step3
          kennen diesen Eingang noch nicht – erst nach einem erfolgreichen Compile-Test nachziehen.
    1.14: normals_post_disp aus dem Checkpoint (fused_hexapod_v5 1.16).
    1.13: hourglass_levels aus dem Checkpoint (fused_hexapod_v5 1.15).
    1.12: disp_steps, gwc_groups und normals_raw aus dem Checkpoint (fused_hexapod_v5 1.13/1.14).
    1.11: Backbone aus dem Checkpoint (v5_config 'backbone', fused_hexapod_v5 1.12), z. B. resnet18.
    1.10: convex_up_s4 und refine_bilinear aus dem Checkpoint; --refine-bilinear erzwingt bilineares Hochskalieren
          im Refiner auch im Export (vorher nearest, Training bilinear – fused_hexapod_v5 1.11).
    1.9: --clamp-normals: Normalen-Ausgang der Geometry auf [−1, 1] begrenzt (fused_hexapod_v5 1.10).
    1.8: --stereo-impl shiftconv|shiftconv_same (fused_hexapod_v5 1.9), Voreinstellung bleibt factored.
    1.7: convex_up aus dem Checkpoint (v5_config); Geometry dann mit 4. Ausgang 'disp_full' (1×480×640,
         Vollbild-px). hef_layout/ai_worker kennen diesen Ausgang noch nicht.
    1.1: erkennt die Stereo-Head-Variante an den Gewichten (stereo_head.slice_reduce.* = "sliced",
         Trainingslauf B / FusedHexapodModel_V5_2-Phase-1.py) und baut das Modell passend.
    1.2: --stereo-impl slices|grouped|factored (nur Lauf B): anderer, mathematisch gleicher Rechenweg der
         Slice-Reduktion für den Hailo-Compiler. Prüfung zusätzlich gegen den Trainings-Rechenweg 'slices'.
         Dateinamen gleich; je Rechenweg einen eigenen --out-Ordner nehmen (Schritt 3 bleibt unverändert).
    1.3: --deploy-pth mit gefaltetem YOLO-Head (Lauf A, checkpoint_v5_0_deploy.pth: yolo_head.*.rbr_reparam)
         wird erkannt und die Struktur passend gefaltet; fehlende Alias-Schlüssel coord_conv_cls/reg (gleiches
         Modul wie cls_convs.0/reg_convs.0) werden ignoriert, wenn der Alias geladen ist.
    1.6: Checkpoints aus dem Tuning (V5.3) tragen 'v5_config' (conf_gate, feat_norm_eps) – wird übernommen.
    1.5: --split-det: Detection mit getrennten Ausgängen je Skala (yolo_sN_reg/obj/cls, 4/1/41 Kanäle);
         Voreinstellung --stereo-impl jetzt factored (schnellste Geometry, siehe Stand_und_Entscheidungen 18/19).
    1.4: Hourglass im Stereo-Head (stereo_head.cost_hourglass.*) wird erkannt; build_model(sliced, hourglass).

Quelle der Gewichte (eine von beiden):
    --deploy-pth  gefalteter Deploy-Stand, z. B.
                  Lauf A: SLARC_resources/.../checkpoint_v5_0_deploy.pth (17.05., = V5.2)
                  Lauf B: jupyter/checkpoints/checkpoint_v5_0_deploy_sliced.pth (28.05.)
    --checkpoints Trainings-Checkpoints oder ein SWA-Stand vor dem Falten (SWA wird hier gebildet), z. B.
                  Lauf A: best + step_105228/104720/103488/102256/101024
                  Lauf B: jupyter/checkpoints/checkpoint_v5_0_swa_prefold.pth

Ablauf (wie das V5.2-Notebook, Zellen 5/7/8):
    1. Modell in Trainingsstruktur bauen (deploy=False)
    2. Gewichte: SWA aus Checkpoints ODER Faltung wie beim Speichern und dann den Deploy-Stand laden
    3. RepConv falten (FPN/Geo-Stem ja, YOLO-Head nein), Deploy-Flags setzen
    4. Export hexapod_v5_{backbone,geometry,detection}.onnx (opset 13, gleiche Ein-/Ausgangsnamen wie V5.2),
       vereinfacht mit onnxsim (*_simplified.onnx)
    5. Prüfung: PyTorch gegen ONNX Runtime (max. Abweichung), YOLO-Köpfe 46 Kanäle, Formen laut hef_layout
    6. manifest.json mit Quelle, md5, Versionen, Formen

Usage:
    python step1_export_onnx.py --deploy-pth ~/<...>/checkpoints/checkpoint_v5_0_deploy.pth --out ~/slarc_models/V5.3
    python step1_export_onnx.py --checkpoints ckpt/checkpoint_v5_0_best.pth ckpt/checkpoint_v5_0_step_105228.pth ... --out ...
"""

import argparse
import contextlib
import copy
import hashlib
import inspect
import io
import json
import os
import subprocess
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, '..'))
with contextlib.redirect_stdout(io.StringIO()):
    import fused_hexapod_v5 as fh          # noqa: E402  (Notebook-Ausgaben beim Import unterdrückt)
import hef_layout as hl                     # noqa: E402

PARTS = {
    'backbone': {
        'wrapper': fh.BackboneWrapper,
        'inputs': [('input_layer1', (1, 1, 480, 640))],
        'outputs': ['f_s4', 'f_s8', 'f_s16', 'f_s32'],
    },
    'geometry': {
        'wrapper': fh.GeometryWrapper,
        'inputs': [('f_s4_l', (1, 64, 120, 160)), ('f_s8_l', (1, 128, 60, 80)),
                   ('f_s4_r', (1, 64, 120, 160)), ('f_s8_r', (1, 128, 60, 80))],
        'outputs': ['disp_s4', 'normals_s4', 'disp_s8'],
    },
    'detection': {
        'wrapper': fh.DetectionWrapper,
        'inputs': [('f_s4_l', (1, 64, 120, 160)), ('f_s8_l', (1, 128, 60, 80)),
                   ('f_s16_l', (1, 128, 30, 40)), ('f_s32_l', (1, 256, 15, 20)),
                   ('normals_s4', (1, 3, 120, 160))],
        'outputs': ['seg', 'yolo_s8', 'yolo_s16', 'yolo_s32'],
    },
}
EXPECT_OUT = {**{k: v for k, v in hl.BACKBONE_OUT_SHAPES.items()},
              **hl.GEOMETRY_OUT_SHAPES, **hl.DETECTION_OUT_SHAPES}


def md5(path, chunk=1 << 20):
    h = hashlib.md5()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(chunk), b''):
            h.update(b)
    return h.hexdigest()


def quiet(fn, *a, **k):
    """Notebook-Funktionen geben viel aus (z. B. Modul-Repr bei den Deploy-Flags) – hier zusammenfassen."""
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        res = fn(*a, **k)
    return res, buf.getvalue()


def state_dict_of(path):
    sd = torch.load(path, map_location='cpu', weights_only=False)
    if isinstance(sd, dict):
        sd = sd.get('model_state_dict', sd.get('model_state', sd))
    return sd


def is_sliced(sd):
    """[1.1] Lauf B (sliced) hat stereo_head.slice_reduce.<d>.weight"""
    return any(k.startswith('stereo_head.slice_reduce.') for k in sd)


def has_hourglass(sd):
    """[1.4] Stereo-Head mit Hourglass (cost_hourglass.py)"""
    return any(k.startswith('stereo_head.cost_hourglass.') for k in sd)


V5_FROM_CKPT = ('conf_gate', 'feat_norm_eps', 'convex_up', 'convex_up_s4', 'refine_bilinear',   # [1.6] [1.7] [1.10]
                'backbone', 'disp_steps', 'gwc_groups', 'normals_raw', 'hourglass_levels',    # [1.11] [1.12] [1.13]
                'normals_post_disp', 'seg_decoder', 'seg_disp_input',                         # [1.14] [1.15]
                'fpn_ch', 'yolo_width', 'seg_aspp')                                           # [1.16] [1.17]


def v5_extra_of(path):
    """[1.6] Einstellungen aus dem Checkpoint, die sich nicht an den Gewichten erkennen lassen."""
    ck = torch.load(path, map_location='cpu', weights_only=False)
    v5 = ck.get('v5_config', {}) if isinstance(ck, dict) else {}
    return {k: v5[k] for k in V5_FROM_CKPT if k in v5}


def build_model(sliced=False, hourglass=False, extra=None):
    cfg = copy.deepcopy(fh.CONFIG)
    cfg['deploy'] = False
    cfg['v5'] = dict(cfg.get('v5', fh.V5_CONFIG), sliced_cost_volume=sliced, cost_hourglass=hourglass,
                     **(extra or {}))
    model, _ = quiet(fh.FusedHexapodModel, cfg)
    return model.eval()


def load_weights(args):
    first = args.checkpoints[0] if args.checkpoints else args.deploy_pth
    sd0 = state_dict_of(first)
    sliced, hourglass = is_sliced(sd0), has_hourglass(sd0)
    del sd0
    extra = v5_extra_of(first)                                            # [1.6]
    if getattr(args, 'refine_bilinear', False):                           # [1.10]
        extra = dict(extra or {}, refine_bilinear=True)
    if extra:
        print(f"   Einstellungen aus dem Checkpoint: {extra}")
    print(f"   Stereo-Head: {'sliced (Lauf B, Trainingsskript V5_2)' if sliced else 'ein 1×1-Conv 768→96 (Lauf A, Notebook V5.2)'}"
          + (" + Hourglass" if hourglass else ""))
    model = build_model(sliced, hourglass, extra)
    info = {'stereo_head': 'sliced' if sliced else 'single_conv', 'hourglass': hourglass, 'v5_extra': extra}
    if args.checkpoints:
        print(f"② SWA über {len(args.checkpoints)} Checkpoint(s)")
        for p in args.checkpoints:
            print(f"   {p}  md5 {md5(p)}")
        sd = fh.compute_swa_state_dict(args.checkpoints)
        _, log = quiet(fh.load_state_smart, model, sd)
        print("   " + log.strip().replace("\n", "\n   "))
        if 'Shape-Mismatch' in log or 'Fehlende Keys' in log:
            sys.exit("❌ Gewichte passen nicht vollständig zum Modell (siehe oben)")
        model.eval()
        n, log = quiet(fh.fold_repconv, model)
        quiet(fh.enable_deploy_flags, model)
        print(f"③ RepConv gefaltet: {n} (YOLO-Head nicht)")
        info['source'] = {'type': 'swa', 'checkpoints': [{'path': os.path.abspath(p), 'md5': md5(p)}
                                                         for p in args.checkpoints]}
        deploy_out = os.path.join(args.out, 'checkpoint_deploy.pth')
        torch.save(model.state_dict(), deploy_out)
        info['deploy_pth'] = {'path': deploy_out, 'md5': md5(deploy_out)}
        print(f"   Deploy-Stand gespeichert: {deploy_out}")
    else:
        p = args.deploy_pth
        print(f"② Deploy-Stand laden: {p}  md5 {md5(p)}")
        n, _ = quiet(fh.fold_repconv, model)       # gleiche Struktur wie beim Speichern im Notebook
        sd = state_dict_of(p)
        if any(k.startswith('yolo_head.') and '.rbr_reparam.' in k for k in sd):     # [1.3]
            for name, m in model.named_modules():
                if isinstance(m, fh.RepConv) and not m.deploy:
                    m.switch_to_deploy()
                    n += 1
            info['yolo_folded'] = True
            print("   ⚠️ YOLO-Head im Deploy-Stand gefaltet – für Tests ok; für den DFC-Export (map::at bei "
                  "gefaltetem YOLO) besser --checkpoints")
        quiet(fh.enable_deploy_flags, model)
        missing, unexpected = model.load_state_dict(sd, strict=False)
        missing = [k for k in missing if 'y_coords' not in k and 'x_coords' not in k]
        alias = lambda k: k.replace('.coord_conv_cls.', '.cls_convs.0.').replace('.coord_conv_reg.', '.reg_convs.0.')
        missing = [k for k in missing if alias(k) == k or alias(k) not in sd]                # [1.3] Aliasse
        if missing or unexpected:
            sys.exit(f"❌ Deploy-Stand passt nicht: fehlend {missing[:5]} (…{len(missing)}), "
                     f"unerwartet {unexpected[:5]} (…{len(unexpected)})")
        print(f"   {len(sd)} Tensoren geladen, Struktur mit {n} gefalteten RepConv")
        info['source'] = {'type': 'deploy_pth', 'path': os.path.abspath(p), 'md5': md5(p)}
    return model.eval(), info


def set_stereo_impl(model, impl):
    """[1.2] Rechenweg der Slice-Reduktion (nur sliced-Head)."""
    head = model.stereo_head
    if not hasattr(head, 'slice_features'):
        if impl != 'slices':
            sys.exit(f"❌ --stereo-impl {impl} gibt es nur für den sliced-Head (Lauf B)")
        return
    head.impl = impl


def part_spec(model, part):
    """[1.18] PARTS[part] mit den optionalen Aus-/Eingängen dieses Modells."""
    spec = PARTS[part]
    if part == 'geometry' and getattr(model, 'convex_up', None) is not None:         # [1.7]
        spec = dict(spec, outputs=spec['outputs'] + ['disp_full'])
    if part == 'detection' and getattr(model.seg_head, 'disp_input', False):         # [1.15]
        spec = dict(spec, inputs=spec['inputs'] + [('disp_s4', (1, 1, 120, 160))])
    return spec


def export(model, out_dir, opset, simplify):
    try:
        import onnx
    except ImportError:
        sys.exit("onnx fehlt (pip install onnx)")
    kw = {}
    if 'dynamo' in inspect.signature(torch.onnx.export).parameters:
        kw['dynamo'] = False                      # alter Exporter wie im Notebook (torch 2.5)
    paths = {}
    for part in PARTS:
        spec = part_spec(model, part)                                                 # [1.18]
        wrapper = spec['wrapper'](model).eval()
        dummy = tuple(torch.randn(*s) for _, s in spec['inputs'])
        raw = os.path.join(out_dir, f'hexapod_v5_{part}.onnx')
        with torch.no_grad():
            torch.onnx.export(wrapper, dummy, raw, input_names=[n for n, _ in spec['inputs']],
                              output_names=spec['outputs'], opset_version=opset,
                              do_constant_folding=True, **kw)
        onnx.checker.check_model(onnx.load(raw))
        final = raw
        if simplify:
            try:
                from onnxsim import simplify as onnxsim_simplify
                m, ok = onnxsim_simplify(onnx.load(raw))
                if ok:
                    final = os.path.join(out_dir, f'hexapod_v5_{part}_simplified.onnx')
                    onnx.save(m, final)
                else:
                    print(f"   ⚠️ onnxsim: Prüfung fehlgeschlagen, nehme Roh-ONNX für {part}")
            except ImportError:
                print("   ⚠️ onnxsim fehlt (pip install onnxsim) – Roh-ONNX wird verwendet")
        paths[part] = final
        print(f"④ {part:9} → {os.path.basename(final)}  ({os.path.getsize(final) / 1e6:.1f} MB)")
    return paths


def validate(model, paths, image=None):
    import onnxruntime as ort
    print("⑤ Prüfung PyTorch gegen ONNX Runtime")
    torch.manual_seed(0)
    ok_all = True
    report = {}
    for part in PARTS:
        spec = part_spec(model, part)                                     # [1.18]
        wrapper = spec['wrapper'](model).eval()
        if part == 'backbone' and image is not None:
            x = [torch.from_numpy(((image.astype(np.float32) - hl.NORM_MEAN) / hl.NORM_STD)[None, None])]
        else:
            x = [torch.randn(*s) for _, s in spec['inputs']]
        with torch.no_grad():
            pt = wrapper(*x)
        pt = pt if isinstance(pt, (list, tuple)) else [pt]
        ref = None
        impl = getattr(model.stereo_head, 'impl', 'slices')
        if part == 'geometry' and impl != 'slices':                   # [1.2] gegen Trainings-Rechenweg
            model.stereo_head.impl = 'slices'
            with torch.no_grad():
                ref = wrapper(*x)
            model.stereo_head.impl = impl
            ref = ref if isinstance(ref, (list, tuple)) else [ref]
        sess = ort.InferenceSession(paths[part], providers=['CPUExecutionProvider'])
        ot = sess.run(None, {n: t.numpy() for (n, _), t in zip(spec['inputs'], x)})
        names = [o.name for o in sess.get_outputs()]
        report[part] = {}
        for name, a, b in zip(names, pt, ot):
            diff = float(np.abs(a.numpy() - b).max())
            shape = tuple(b.shape[2:]) + (b.shape[1],)       # NCHW → (H, W, C)
            want = EXPECT_OUT.get(name)
            shape_ok = want is None or tuple(want) == shape
            ok = diff < 1e-3 and shape_ok
            report[part][name] = {'shape_hwc': shape, 'max_diff': diff}
            extra = ''
            if ref is not None:
                i = names.index(name)
                d_ref = float(np.abs(ref[i].numpy() - b).max())
                ok &= d_ref < 1e-3
                report[part][name]['max_diff_vs_slices'] = d_ref
                extra = f"  gegen 'slices' {d_ref:.2e}"
            ok_all &= ok
            print(f"   {'✅' if ok else '❌'} {part:9} {name:11} {str(shape):16} max_diff {diff:.2e}{extra}"
                  + ('' if shape_ok else f"  erwartet {want}"))
    if not ok_all:
        sys.exit("❌ Prüfung fehlgeschlagen")
    return report


def main():
    ap = argparse.ArgumentParser(description='Schritt 1: Export der drei ONNX-Teile')
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument('--deploy-pth', help='checkpoint_v5_0_deploy.pth aus dem V5.2-Notebook')
    src.add_argument('--checkpoints', nargs='+', help='Trainings-Checkpoints für SWA')
    ap.add_argument('--out', default=os.path.expanduser('~/slarc_models/V5.3'))
    ap.add_argument('--opset', type=int, default=13)
    ap.add_argument('--no-simplify', action='store_true')
    ap.add_argument('--stereo-impl', choices=['slices', 'grouped', 'factored', 'shiftconv', 'shiftconv_same'], default='factored',
                    help="Nur Lauf B: Rechenweg der Slice-Reduktion im Export (mathematisch gleich)")
    ap.add_argument('--image', help='Optional: Testbild (grau 640×480) für die Backbone-Prüfung')
    ap.add_argument('--split-det', action='store_true',
                    help='[1.5] Detection: reg/obj/cls je Skala als eigene Ausgänge (statt 46-Kanal-Concat)')
    ap.add_argument('--refine-bilinear', action='store_true',
                    help='[1.10] Refiner zieht disp_s8 auch im Export bilinear hoch (wie im Training)')
    ap.add_argument('--clamp-normals', action='store_true',
                    help='[1.9] Normalen auf [-1, 1] begrenzen (bessere 8-Bit-Auflösung, rechnerisch gleich)')
    args = ap.parse_args()
    if args.clamp_normals:                                               # [1.9]
        import functools
        PARTS['geometry']['wrapper'] = functools.partial(fh.GeometryWrapper, clamp_normals=True)
    if args.split_det:                                                   # [1.5]
        import functools
        PARTS['detection']['wrapper'] = functools.partial(fh.DetectionWrapper, split=True)
        PARTS['detection']['outputs'] = ['seg'] + [f'yolo_s{s}_{t}' for s in (8, 16, 32) for t in ('reg', 'obj', 'cls')]
        for s, (h, w) in ((8, (60, 80)), (16, (30, 40)), (32, (15, 20))):
            for t, c in zip(('reg', 'obj', 'cls'), hl.DETECTION_SPLIT_CH):
                EXPECT_OUT[f'yolo_s{s}_{t}'] = (h, w, c)

    os.makedirs(args.out, exist_ok=True)
    t0 = time.time()
    print(f"① Modell bauen (Trainingsstruktur), torch {torch.__version__}")
    model, info = load_weights(args)
    set_stereo_impl(model, args.stereo_impl)
    info['stereo_impl'] = args.stereo_impl
    info['split_det'] = bool(args.split_det)                             # [1.5]
    info['clamp_normals'] = bool(args.clamp_normals)                     # [1.9]
    if args.split_det:
        print("   Detection: getrennte Ausgänge reg/obj/cls je Skala")
    if args.stereo_impl != 'slices':
        print(f"   Rechenweg Slice-Reduktion: {args.stereo_impl}")
    paths = export(model, args.out, args.opset, not args.no_simplify)
    img = None
    if args.image:
        import cv2
        raw = cv2.imread(args.image)
        if raw is None:
            sys.exit(f"Bild nicht lesbar: {args.image}")
        img = cv2.cvtColor(cv2.resize(raw, (640, 480)), cv2.COLOR_BGR2GRAY)
    report = validate(model, paths, img)

    try:
        commit = subprocess.run(['git', '-C', HERE, 'rev-parse', '--short', 'HEAD'],
                                capture_output=True, text=True).stdout.strip()
    except Exception:
        commit = ''
    manifest = {
        'step': 1, 'created': time.strftime('%Y-%m-%d %H:%M:%S'), 'git_commit': commit,
        'torch': torch.__version__, 'opset': args.opset, 'weights': info,
        'onnx': {p: {'file': os.path.basename(f), 'md5': md5(f)} for p, f in paths.items()},
        'validation': report,
    }
    mname = 'manifest_step1.json'
    with open(os.path.join(args.out, mname), 'w') as f:
        json.dump(manifest, f, indent=2)
    print(f"⑥ {mname} geschrieben, {time.time() - t0:.0f} s. Weiter mit Schritt 2.")


if __name__ == '__main__':
    main()
