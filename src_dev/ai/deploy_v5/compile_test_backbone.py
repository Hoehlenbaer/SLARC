"""
compile_test_backbone.py — Compile-Test Backbone-Kandidaten für den Hailo-8 (Zufallsgewichte)

Version 1.2 (12.12.2026)          Environments: Teil 1 stereo_wsl (torch, timm, onnx, onnxsim),
                                                Teil 2 hailo8_dfc (hailo_sdk_client)

1.1 (12.12.2026, Befund erster Lauf): (a) ChannelAligner setzt bei gleicher Kanalzahl nn.Identity ein
    (resnet18, regnetx_008: s4 = 64, s8 = 128) – dann fehlen die Endknoten '/aligner/align_sX/Conv' →
    MisspellNodeError. Jetzt immer eine 1×1-Conv je Stufe wie im echten Netz. (b) Endknoten werden aus dem
    ONNX gelesen (Knoten, der den Ausgang erzeugt). (c) compile_test.json nach jeder Variante geschrieben.
    regnetx_004: „model output is not the same after the optimization“ – offen, siehe compile.log.
1.2 (12.12.2026, Befund zweiter Lauf): resnet18/regnetx_008 brachen nach „Remove layer … has no effect“ ab.
    Ursache: timm initialisiert das letzte BN-Gamma jedes Residualblocks mit 0 (zero_init_last). Nach dem
    BN-Falten sind die Gewichte des Zweigs null, der DFC entfernt Conv und ew_add (resnet18: 8, regnetx_008:
    16 Blöcke) – vermutlich auch die Ursache bei regnetx_004. Jetzt werden alle BN-Parameter zufällig
    ungleich null gesetzt (wie bei trainierten Gewichten). Optional --pretrained (ImageNet, Download über timm).
    Fehlermeldung jetzt auch in der Konsole; Kontexte nur bei Erfolg.

Frage (Marco, 12.12.2026): Begrenzt MobileNetV2 das Netz? Der Backbone braucht in der Pipeline 23 von 43,5 ms
(V5.3S), obwohl er am wenigsten rechnet; Depthwise-Faltungen lasten auf dem Hailo vor allem die Steuerung aus.
Dieser Test misst nur Struktur und Geschwindigkeit, keine Qualität: Kontexte, HEF-Größe, Rechenaufwand (GMAC),
danach auf dem Pi die FPS. Alle Kandidaten haben dieselbe Schnittstelle wie heute: Eingang Graubild
1×1×480×640 (Normierung im HEF), Ausgänge f_s4/f_s8/f_s16/f_s32 mit 64/128/128/256 Kanälen
(ChannelAligner wie 'stereo_focused'). Geometry- und Detection-HEF blieben damit unverändert.

Varianten (timm, features_only, Strides 4/8/16/32, in_chans=1):
    mnv2_140        heutiger Backbone (MobileNetV2 ×1,4), exakt wie step1 (Referenz)
    effnet_lite0    EfficientNet-Lite0: Depthwise, aber ohne SE, ReLU6
    regnetx_004     RegNetX-400MF: Gruppen-Faltungen, ohne SE
    regnetx_008     RegNetX-800MF
    resnet18        ResNet-18: dichte 3×3, ReLU
    repvgg_a0       RepVGG-A0, umparametriert (nur 3×3-Conv + ReLU)
    cs3darknet_s    CSP-Darknet (YOLOv5/8-artig), SiLU

Aufruf:
    conda activate stereo_wsl
    python compile_test_backbone.py export  --out ~/slarc_models/compile_test_bb
    conda activate hailo8_dfc
    python compile_test_backbone.py compile --out ~/slarc_models/compile_test_bb [--calib-dir ~/slarc_models/V5.3T]
    Pi: hailortcli parse-hef <variante>/backbone.hef ; hailortcli benchmark -t 10 <variante>/backbone.hef
    (Pipeline rechnet den Backbone zweimal je Bildpaar: ms je Paar ≈ 2 / FPS.)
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
sys.path.insert(0, os.path.dirname(HERE))

TARGET = (64, 128, 128, 256)                  # f_s4 … f_s32 wie hef_layout.BACKBONE_OUT_SHAPES
VARIANTS = {
    'mnv2_140':     'ref',
    'effnet_lite0': 'efficientnet_lite0',
    'regnetx_004':  'regnetx_004',
    'regnetx_008':  'regnetx_008',
    'resnet18':     'resnet18',
    'repvgg_a0':    'repvgg_a0',
    'cs3darknet_s': 'cs3darknet_s',
}
OUTS = ['f_s4', 'f_s8', 'f_s16', 'f_s32']


def build(name, pretrained=False):
    import torch
    import torch.nn as nn
    if VARIANTS[name] == 'ref':
        with contextlib.redirect_stdout(io.StringIO()):
            import step1_export_onnx as s1
        model = s1.build_model(sliced=True, hourglass=True)
        return s1.fh.BackboneWrapper(model).eval()
    import timm
    from fused_hexapod_v5 import ChannelAligner
    m = timm.create_model(VARIANTS[name], pretrained=False, features_only=True, in_chans=1)
    red = m.feature_info.reduction()
    idx = [red.index(s) for s in (4, 8, 16, 32)]
    m = timm.create_model(VARIANTS[name], pretrained=pretrained, features_only=True, in_chans=1, out_indices=idx)
    if not pretrained:                                          # [1.2] kein Gamma = 0 (zero_init_last)
        g = torch.Generator().manual_seed(0)
        for bn in m.modules():
            if isinstance(bn, nn.modules.batchnorm._BatchNorm):
                n = bn.num_features
                bn.weight.data = torch.rand(n, generator=g) + 0.5
                bn.bias.data = torch.randn(n, generator=g) * 0.1
                bn.running_mean.data = torch.randn(n, generator=g) * 0.1
                bn.running_var.data = torch.rand(n, generator=g) + 0.5
    if 'repvgg' in name:                                        # Deploy-Form: nur 3×3-Conv + ReLU
        from timm.utils.model import reparameterize_model
        m = reparameterize_model(m)
    ch = m.feature_info.channels()

    class Wrap(nn.Module):
        def __init__(self):
            super().__init__()
            self.backbone = m
            self.aligner = ChannelAligner(*ch, *TARGET)
            for k, (ci, co) in zip(('align_s4', 'align_s8', 'align_s16', 'align_s32'), zip(ch, TARGET)):
                if isinstance(getattr(self.aligner, k), nn.Identity):            # [1.1] immer eine Conv
                    setattr(self.aligner, k, nn.Conv2d(ci, co, 1, bias=False))

        def forward(self, x):
            f = self.aligner(self.backbone(x))
            return f[0], f[1], f[2], f[3]
    return Wrap().eval()


def gmac(model, x):
    """Multiply-Accumulates der Conv/Linear-Schichten für einen Durchlauf (in Mrd.)."""
    import torch
    import torch.nn as nn
    tot = [0]

    def hook(mod, inp, out):
        if isinstance(mod, nn.Conv2d):
            k = mod.kernel_size[0] * mod.kernel_size[1] * mod.in_channels // mod.groups
            tot[0] += out.numel() * k
        elif isinstance(mod, nn.Linear):
            tot[0] += out.numel() * mod.in_features
    hs = [m.register_forward_hook(hook) for m in model.modules() if isinstance(m, (nn.Conv2d, nn.Linear))]
    with torch.no_grad():
        model(x)
    for h in hs:
        h.remove()
    return tot[0] / 1e9


def export(args):
    import torch
    import onnx
    import onnxsim
    torch.manual_seed(args.seed)
    rows = []
    for name in args.variants:
        d = os.path.join(args.out, name)
        os.makedirs(d, exist_ok=True)
        w = build(name, args.pretrained)
        x = torch.randn(1, 1, 480, 640)
        g = gmac(w, x)
        params = sum(p.numel() for p in w.parameters()) / 1e6
        raw = os.path.join(d, 'backbone.onnx')
        kw = {'dynamo': False} if 'dynamo' in __import__('inspect').signature(torch.onnx.export).parameters else {}
        with torch.no_grad():
            torch.onnx.export(w, (x,), raw, input_names=['input_layer1'], output_names=OUTS,
                              opset_version=13, do_constant_folding=True, **kw)
        sm, ok = onnxsim.simplify(onnx.load(raw))
        out = os.path.join(d, 'backbone_simplified.onnx')
        onnx.save(sm if ok else onnx.load(raw), out)
        n = len(onnx.load(out).graph.node)
        shapes = [tuple(int(s) for s in o.shape) for o in w(x)]
        rows.append({'variant': name, 'gmac': round(g, 2), 'params_m': round(params, 2), 'nodes': n})
        print(f"   {name:13} → {out}  {g:5.2f} GMAC  {params:5.2f} M  {n} Knoten  {shapes}")
    with open(os.path.join(args.out, 'export.json'), 'w') as f:
        json.dump(rows, f, indent=2)


def end_nodes(path):
    """[1.1] Namen der Knoten, die die Ausgänge f_s4 … f_s32 erzeugen (Reihenfolge wie OUTS)."""
    import onnx
    g = onnx.load(path).graph
    prod = {o: n.name for n in g.node for o in n.output}
    return [prod[o] for o in OUTS]


def compile_all(args):
    from hailo_sdk_client import ClientRunner
    import step3_quantize_compile as s3
    from compile_test_geometry import LogCapture, contexts_from_log
    rng = np.random.default_rng(args.seed)
    if args.calib_dir:
        L = np.load(os.path.join(args.calib_dir, 'calib_left.npy'), mmap_mode='r')
        imgs = np.asarray(L[:args.n_calib]).astype(np.float32)[..., None]
        print(f"   Kalibrierung: {len(imgs)} echte Bilder aus {args.calib_dir}")
    else:
        imgs = rng.uniform(0, 255, (args.n_calib, 480, 640, 1)).astype(np.float32)
        print(f"   Kalibrierung: {len(imgs)} Zufallsbilder")
    info = {}
    ej = os.path.join(args.out, 'export.json')
    if os.path.exists(ej):
        info = {r['variant']: r for r in json.load(open(ej))}
    rows = []
    for name in args.variants:
        d = os.path.join(args.out, name)
        src = os.path.join(d, 'backbone_simplified.onnx')
        if not os.path.exists(src):
            print(f"   {name}: {src} fehlt – erst export")
            continue
        print("\n" + "=" * 70 + f"\n{name}\n" + "=" * 70)
        cap = LogCapture()
        cap.setFormatter(logging.Formatter('%(name)s %(levelname)s %(message)s'))
        roots = [logging.getLogger()]
        t0 = time.time()
        hef = None
        try:
            runner = ClientRunner(hw_arch='hailo8')
            for n in list(logging.root.manager.loggerDict):
                if n.startswith('hailo'):
                    roots.append(logging.getLogger(n))
            for lg in roots:
                lg.addHandler(cap)
            ends = end_nodes(src)                                                # [1.1]
            print(f"   Endknoten: {ends}")
            runner.translate_onnx_model(src, 'hexapod_v5_backbone_simplified', start_node_names=['input_layer1'],
                                        end_node_names=ends, net_input_shapes={'input_layer1': [1, 1, 480, 640]})
            har_inputs, hn = s3.input_map(runner, 'backbone', strict=False)
            alls = os.path.join(d, 'backbone_script.alls')
            s3.write_alls(alls, 'backbone', hn, har_inputs, args.opt, args.n_calib, args.compiler_level)
            runner.load_model_script(alls)
            runner.optimize({har_inputs['input_layer1']: imgs})
            stdout = io.StringIO()
            with contextlib.redirect_stdout(stdout):
                hef_bytes = runner.compile()
            hef = os.path.join(d, 'backbone.hef')
            with open(hef, 'wb') as f:
                f.write(hef_bytes)
            log, ok = "\n".join(cap.lines) + "\n" + stdout.getvalue(), True
        except Exception as e:
            log, ok = "\n".join(cap.lines) + f"\nFEHLER: {e!r}", False
            print(f"   FEHLER: {e!r}"[:400])                                    # [1.2]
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
        row = {'variant': name, 'ok': ok, 'contexts': contexts_from_log(log) if ok else None,   # [1.2]
               'minutes': round((time.time() - t0) / 60, 1),
               'hef_kb': round(os.path.getsize(hef) / 1024) if hef else None,
               'gmac': info.get(name, {}).get('gmac'), 'params_m': info.get(name, {}).get('params_m')}
        rows.append(row)
        print(f"   → {'✅' if ok else '❌'} Kontexte {row['contexts']}, HEF {row['hef_kb']} KB, {row['minutes']} min")
        with open(os.path.join(args.out, 'compile_test.json'), 'w') as f:      # [1.1] nach jeder Variante
            json.dump(rows, f, indent=2)
    print("\nVariante       ok  Kontexte  GMAC  Param M  HEF KB  min")
    for r in rows:
        print(f"{r['variant']:14} {'✅' if r['ok'] else '❌'}  {str(r['contexts']):>8}  {str(r['gmac']):>5}  "
              f"{str(r['params_m']):>7}  {str(r['hef_kb']):>6}  {r['minutes']:>4}")
    with open(os.path.join(args.out, 'compile_test.json'), 'w') as f:
        json.dump(rows, f, indent=2)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('step', choices=['export', 'compile'])
    ap.add_argument('--out', default=os.path.expanduser('~/slarc_models/compile_test_bb'))
    ap.add_argument('--variants', nargs='+', default=list(VARIANTS), choices=list(VARIANTS))
    ap.add_argument('--opt', type=int, default=0, help='optimization_level (0 reicht für Struktur/Geschwindigkeit)')
    ap.add_argument('--compiler-level', default=None, choices=['0', '1', '2', 'max'],
                    help='Standard wie step3 für den Backbone (max)')
    ap.add_argument('--n-calib', type=int, default=64)
    ap.add_argument('--calib-dir', help='Ordner mit calib_left.npy (step2) statt Zufallsbildern')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--pretrained', action='store_true', help='[1.2] ImageNet-Gewichte über timm (Download)')
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    export(args) if args.step == 'export' else compile_all(args)


if __name__ == '__main__':
    main()
