"""
normals_ablation.py — Bringen die Normalen dem Stereo und der Seg etwas? (Ablation ohne Training)

Version 1.0 (17.12.2026)          Environment: stereo_wsl (GPU oder --device cpu)

Frage (Marco, 17.12.2026): Die Normalen gehen in den Stereo-Refiner (3 von 99 Eingängen von reduce_s4; das
Kostenvolumen auf s8 sieht sie nicht) und in die Seg (1×1- und 3×3-Conv direkt auf die Logits). Helfen sie,
oder erzeugen sie nur Rauschen?

Ein Checkpoint, dieselben Auswertepaare und dieselbe Auswertung wie im Tuning (evaluate, mit SegFormer-Labels);
nur die Ausgabe des Normalen-Kopfs wird ersetzt:
    model   wie trainiert (Referenz)
    const   eine feste Normale für alle Pixel (Mittel der Vorhersagen über den Satz) – „keine Information“;
            für das Netz ungewohnt, überzeichnet den Verlust etwas
    other   Vorhersage eines anderen Bildes (Nachbar in der Liste) – gewohnte Werte, falscher Inhalt
    gt      GT-Normalen, wo gültig (sonst Vorhersage) – was bessere Normalen höchstens bringen würden
Mit V5 normals_raw ist die Ausgabe ungenormt; const/other/gt werden auf die mittlere Länge der Vorhersage
skaliert. Lesart: gt ≈ model und const ≈ model → Pfad überflüssig; gt ≫ model → bessere Normalen lohnen;
const/other ≪ model → das Netz nutzt die Normalen. Endgültig klärt nur ein Training ohne Normalen.

Aufruf:
    conda activate stereo_wsl
    cd ~/SLARC/src_dev/ai/training
    python normals_ablation.py --ckpt /mnt/h/slarc_runs/v54/checkpoint_v5_3_best.pth \
        --tg-root /mnt/h/datasets/TartanGround --out /mnt/h/slarc_runs/v54/normals_ablation
Ausgabe: Tabelle in der Konsole, <out>/normals_ablation.json.
"""

import argparse
import contextlib
import importlib.util
import io
import json
import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
MODES = ('model', 'const', 'other', 'gt')
KEYS = ['bad3', 'epe', 'bad3_ge32', 'bad3_ge64', 'rough', 'full_bad3', 'edge_epe_near', 'slarc_cm_p90',
        'segT_miou', 'segT_iou_walkable', 'segT_iou_step', 'segT5_miou', 'segT5_iou_blocked', 'seg_miou']


def load_tuning():
    spec = importlib.util.spec_from_file_location('T', os.path.join(HERE, 'FusedHexapodModel_V5_3-Tuning.py'))
    T = importlib.util.module_from_spec(spec)
    with contextlib.redirect_stdout(io.StringIO()):
        spec.loader.exec_module(T)
    return T


class SwapNormals(nn.Module):
    """Ersetzt die Ausgabe des Normalen-Kopfs. evaluate() rechnet die Paare in Blöcken zu 8 der Reihe nach;
    self.pos zählt mit, damit 'gt'/'other' zum richtigen Bild passen."""

    def __init__(self, head, items):
        super().__init__()
        self.head, self.items = head, items
        self.mode, self.pos = 'model', 0
        self.const, self.length, self.preds = None, 1.0, []

    def forward(self, *a, **kw):
        out = self.head(*a, **kw)
        B = out.shape[0]
        idx = list(range(self.pos, self.pos + B))
        self.pos += B
        if self.mode == 'model':
            self.preds += [out[k].detach().float().cpu() for k in range(B)]
            return out
        if self.mode == 'const':
            return self.const.to(out).view(1, 3, 1, 1).expand_as(out).contiguous()
        if self.mode == 'other':
            n = len(self.preds)
            return torch.stack([self.preds[(i + 1) % n] for i in idx]).to(out)
        rep = []                                                        # gt
        for k, i in enumerate(idx):
            g = torch.from_numpy(self.items[i]['normals']).permute(2, 0, 1).to(out)
            v = torch.from_numpy(self.items[i]['normals_valid'])[None].to(out.device)
            if g.shape[-2:] != out.shape[-2:]:
                g = F.interpolate(g[None], size=out.shape[-2:], mode='nearest')[0]
                v = F.interpolate(v[None].float(), size=out.shape[-2:], mode='nearest')[0] > 0.5
            rep.append(torch.where(v, g * self.length, out[k]))
        return torch.stack(rep)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', required=True)
    ap.add_argument('--tg-root', default='/mnt/h/datasets/TartanGround')
    ap.add_argument('--ta-eval-root', default=None)
    ap.add_argument('--n', type=int, default=128, help='Paare je Satz (Tuning: eval_pairs 128)')
    ap.add_argument('--modes', default=','.join(MODES))
    ap.add_argument('--no-teacher', action='store_true', help='ohne SegFormer (nur seg_*, keine segT_*)')
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--out', default='normals_ablation')
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    modes = [m for m in a.modes.split(',') if m]
    if modes[0] != 'model':
        modes = ['model'] + [m for m in modes if m != 'model']          # Referenz liefert Mittel und Vorhersagen

    T = load_tuning()
    dev = torch.device(a.device if a.device != 'cuda' or torch.cuda.is_available() else 'cpu')
    T.DEVICE = dev
    ck = torch.load(a.ckpt, map_location='cpu', weights_only=False)
    T.V5.update(ck.get('v5_config') or {})
    T.CONFIG.update(init_checkpoint=a.ckpt, tg_root=a.tg_root)
    if a.ta_eval_root:
        T.CONFIG['tartan_eval_root'] = a.ta_eval_root
    model = T.build_model()
    model.load_state_dict(ck['model_state_dict'])
    model.stereo_head.feat_norm_eps = float(ck['v5_config']['feat_norm_eps'])
    model.eval()
    print(f"   Checkpoint Schritt {ck.get('global_step')}, Gerät {dev}, normals_raw {T.V5.get('normals_raw', False)}")

    teacher = None if a.no_teacher else T.load_seg_teacher()
    ta = T.TartanAirDS(T.CONFIG['tartan_eval_root'], augment=False)
    tg = T.TartanGroundDS(T.CONFIG['tg_root'], holdout=True, augment=False)
    head = model.normals_head
    results = {}
    for tag, ds in (('TA', ta), ('TG', tg)):
        if ds is None or len(ds) == 0:
            continue
        items = T.eval_set(ds, a.n, teacher=teacher)
        swap = SwapNormals(head, items)
        model.normals_head = swap
        results[tag] = {}
        for mode in modes:
            swap.mode, swap.pos = mode, 0
            if mode == 'model':
                swap.preds = []
            with torch.no_grad():
                r = T.evaluate(model, items)
            if mode == 'model':
                P = torch.stack(swap.preds)                             # (N,3,h,w)
                ln = P.norm(dim=1)
                swap.length = float(ln.mean())
                m = F.normalize(P.mean(dim=(0, 2, 3)), dim=0)
                swap.const = m * swap.length
                print(f"   {tag}: mittlere Normale {m.numpy().round(3)}, mittlere Länge {swap.length:.3f}")
            results[tag][mode] = r
        model.normals_head = head

    for tag, res in results.items():
        print(f"\n{tag}  (bad3/IoU in %, EPE/Kanten in px, slarc_cm_p90 in cm)")
        print(f"   {'Kennzahl':<20}" + ''.join(f"{m:>10}" for m in res))
        for k in KEYS:
            if k in res['model']:
                print(f"   {k:<20}" + ''.join(f"{res[m].get(k, float('nan')):>10.2f}" for m in res))
    with open(os.path.join(a.out, 'normals_ablation.json'), 'w') as f:
        json.dump({'ckpt': a.ckpt, 'step': ck.get('global_step'), 'n': a.n, 'results': results}, f, indent=1)
    print(f"\n   → {os.path.join(a.out, 'normals_ablation.json')}")


if __name__ == '__main__':
    main()
