"""
fused_hexapod_v5.py — Modelldefinition FusedHexapodModel V5.x für Export und Deploy

Version 1.19 (18.12.2026)
    1.19: V5_CONFIG['seg_aspp'] (Standard False): kleines ASPP auf s16 im Seg-Kopf – zwei dilatierte 3×3 (Rate 2
          und 4, je 128 Kanäle) neben dem einen globalen Pooling-Zweig des LRASPP, 1×1-Projektion (Null-Start)
          auf den 128-Kanal-Kontext addiert. Für die Compile-Tests „größte Variante in zwei Kontexten“.
    1.18: V5_CONFIG['fpn_ch'] (Standard FPN_CH = 64) und V5_CONFIG['yolo_width'] (Standard 128): Breite von FPN und
          entkoppelten YOLO-Köpfen. Anlass: Detection-HEF bei Control ≈ 90 %, Compute ≈ 35–40 % – Breite kostet
          vor allem Compute, neue Schichten Control. AP50 seit 48k flach bei ≈ 38.
    1.17: Seg-Decoder auf s4 (V5_CONFIG['seg_decoder'] = Breite, 0 = aus) und Disparität als Seg-Eingang
          (V5_CONFIG['seg_disp_input']). Der LRASPP-Kopf rechnet auf s4 nur 1×1-Faltungen (keine Nichtlinearität
          auf der feinen Auflösung); STEP-IoU 0,5 % TA / 17 % TG (v54 @50000). Decoder: Concat aus s4-Merkmalen,
          hochskaliertem s16-Kontext, Normalen und (optional) disp_s4/max_disp + Neigung der Disparität (feste
          Rampen-Faltungen k = 5) → 1×1 → 2 × (3×3 BN ReLU) → 1×1 auf die Klassen, addiert zur bisherigen Summe;
          letzte Conv startet bei 0 (Start ab v54 = bisheriges Verhalten). Disparität im Training abgekoppelt.
          Detection-HEF bekommt dann den Eingang disp_s4 (1×120×160, s4-px) aus der Geometry.
    1.16: V5_CONFIG['normals_post_disp'] (Standard False): zweite Normalen-Stufe NACH dem Stereo
          (NormalsDispRefine). Eingänge: Normalen der ersten Stufe, disp_s4, Neigung der Disparität aus festen
          Rampen-Faltungen (Fenster 5 und 9 auf s4, wie normals_from_disp.py) und geo_stem-Merkmale; Ausgang =
          erste Stufe + Korrektur (letzte Conv startet bei 0 → Start = bisheriges Verhalten). Die erste Stufe
          speist weiter Stereo-Refiner; Seg und der Normalen-Ausgang bekommen die zweite. Disparität im Training
          abgekoppelt (detach), damit der Normalen-Verlust das Stereo nicht verbiegt. Erste Stufe in
          model.last_normals_pre (für einen Hilfsverlust im Tuning). Anlass: Normalen-Kopf ist monokular
          (Wand 34–41°); aus der Disparität gerechnete Normalen sind am Boden/im Nahbereich besser
          (Stand_und_Entscheidungen, 17.12.2026). Ziel: Bodenneigung für die Gangart.
    1.15: V5_CONFIG['hourglass_levels'] (Standard 1): zweite Hourglass-Ebene (s32), Compile-Test cv_combo8_c90.
    1.14: V5_CONFIG['normals_raw'] (Standard False): NormalsHead gibt den ungenormten Vektor aus, in Training
          und Export gleich; die Verbraucher im Netz (Stereo-Refiner, Seg) bekommen ihn ebenso. Die Länge hält
          ein Hilfsverlust im Training nahe 1 (Tuning 1.12), genormt wird auf dem Pi. Anlass: Die Normierung im
          HEF (Abs, ReduceMax, Div, Mul, Sqrt, Clip, Div) quantisiert schlecht – DFC schneidet an
          /normals_head/Mul 5 Bit ab, Ausgang kalibriert auf [−4; 7,9] statt [−1; 1] (14.12.2026) – und kostet
          Steuerlast in der Geometry.
    1.13: Kostenvolumen ausbaubar (Standardwerte unverändert):
          V5_CONFIG['disp_steps'] – Disparitätsstufen auf s8 (Standard CONFIG internal_disp_steps = 24;
              32 → bis 256 px). Training: max_disp_pixel = 8 · disp_steps.
          V5_CONFIG['gwc_groups'] – zusätzliches Korrelationsvolumen wie GwcNet: je Stufe und Gruppe das
              mittlere Produkt der normierten 16-Kanal-Merkmale (G Werte je Stufe), an das gelernte Volumen
              angehängt (cv_reduction bekommt 4·D + G·D Eingänge). Rechenweg ohne Schleife über d: R per fester
              Conv 1×D in C·D Kanäle verschieben, L per fester 1×1 vervielfachen, elementweise multiplizieren,
              feste 1×1 summiert je Gruppe – gleich in Training und Export. Feste Gewichte als Buffer
              (persistent=False, nicht im Checkpoint).
    1.12: V5_CONFIG['backbone'] (Standard 'mnv2_140' = bisheriges Netz) und 'backbone_pretrained' (ImageNet-
          Gewichte laden, nur für den Start eines Trainings). Andere Backbones über timm (features_only,
          in_chans=1 = RGB-Gewichte summiert, Strides 4/8/16/32): 'resnet18', 'regnetx_008' (BACKBONES).
          Bei ihnen hat der Aligner immer 1×1-Convs, auch bei gleicher Kanalzahl (resnet18 s4/s8): eigener
          Lernschritt für die Heads und Endknoten für den DFC (compile_test_backbone 1.1). Anlass:
          Backbone-Vergleich 12./13.12.2026 (Stand_und_Entscheidungen Punkt 21).
    1.1: Variante "sliced" des Stereo-Heads aus FusedHexapodModel_V5_2-Phase-1.py (Trainingslauf B,
         22.–28.05.2026, bis step 145636): je Disparitätsstufe 1×1-Conv 32→4, dann 96→96→24, statt
         einer 1×1-Conv 768→96 (Lauf A = Deploy-Notebook V5.2). Wahl über V5_CONFIG['sliced_cost_volume'];
         step1 erkennt sie an den Gewichten (stereo_head.slice_reduce.*).
    1.2: CorrelationStereoHeadSliced.impl = 'slices' | 'grouped' | 'factored' – nur andere Rechenwege für den
         Export (Hailo), mathematisch identisch zu 'slices', gleiche Gewichte/state_dict:
           grouped : ein Concat-Volumen 768 Kanäle + eine Conv 768→96 mit groups=24
           factored: 1×1-Conv und Verschiebung vertauscht (exakt, da bias=False und Null-Padding):
                     W_L·L einmal (16→96), W_R·R einmal (16→96), dann nur je 4 Kanäle um d verschieben
    1.3: Stereo-Heads merken sich die Konfidenz (last_confidence); Attribut gate_off schaltet das
         Konfidenz-Gate für Tests ab (stereo_shift_test.py). Standard und Export unverändert.
    1.4: Stereo-Heads merken sich zusätzlich prob_s8 und feat_l_s4 (last_prob, last_feat_l_s4) für
         stereo_eval_gt.py. Export unverändert.
    1.5: optionales Hourglass im sliced-Head (cost_hourglass.py, V5_CONFIG['cost_hourglass']) zwischen
         cv_reduction und post_corr; step1 erkennt es an stereo_head.cost_hourglass.*.
    1.11: RefinementStage: (a) Befund: im Export (deploy=True) zog sie disp_s8 nearest hoch, im Training bilinear –
          die HEF rechnete an dieser Stelle anders als trainiert. Neu Attribut bilinear_deploy (V5_CONFIG
          'refine_bilinear', Standard False = altes Verhalten): bilinear auch im Export. (b) V5_CONFIG
          'convex_up_s4' (Standard False): konvexes Hochskalieren s8 → s4 vor der Refiner-Korrektur
          (ConvexUpsampleS4, ergänzt, ersetzt die Korrektur nicht). Gewichte aus den s4-Führungsmerkmalen,
          Teilpixel-Lage über eine feste One-Hot-Parität (4 Kanäle); Start = bilinear.
    1.10: GeometryWrapper(clamp_normals=True) begrenzt die Normalen auf [−1, 1] (nur Export; Einheitsvektoren,
          rechnerisch gleich). V5.3T-Pipeline: Normalen-Ausgang kalibriert auf [−4,0; 6,1], 205 von 256 Codes
          außerhalb ±1 → nur ≈ 50 Codes für den genutzten Bereich.
    1.9: impl 'shiftconv' / 'shiftconv_same' (nur Export, gleiche Gewichte): die 23 Verschiebungen von 'factored'
         (je Pad + Slice, auf Hailo je eine Schicht mit Steuerkosten) in EINE Conv auf R eingerechnet – Kern
         1×D, Gruppe d nur in Spalte D−1−d belegt (W_R[d]). 'shiftconv': Pad links D−1 + Conv ohne Padding,
         'shiftconv_same': Kern 1×(2D−1) mit symmetrischem Padding (kein separates Pad, doppelte Rechenmenge).
    1.8: V5_CONFIG['convex_up'] (Standard False): konvexes Hochskalieren der Disparität s4 → s1 (RAFT) in der
         Hailo-Form von compile_test_geometry up_convex_full (DepthToSpace, eine Softmax über 9 Kanäle).
         Mit convex_up liefert FusedHexapodModel.forward an erster Stelle die Disparität in voller Auflösung
         (Vollbild-px, 480×640) statt disp_s4 (s4-px); disp_s4 steht in model.last_disp_s4. GeometryWrapper
         gibt zusätzlich 'disp_full' aus. Start wie bilinear (Bias aus den bilinearen Gewichten).
    1.7: für das Tuning (training/FusedHexapodModel_V5_3-Tuning.py), Standardwerte unverändert:
         V5_CONFIG['conf_gate'] (False = kein Konfidenz-Gate im Netz), V5_CONFIG['feat_norm_eps'] (eps der
         L2-Normierung vor dem Kostenvolumen), V5_CONFIG['grad_right'] (rechter Pfad mit Gradient im Training).
         Der sliced-Head merkt sich prob_s8 auch im Training (last_prob, für den Verteilungs-Loss).
    1.6: DetectionWrapper(split=True): je Skala drei Ausgänge reg (4) / obj (1) / cls (41) statt eines
         Concat mit 46 Kanälen – eigene 8-Bit-Skala je Teil im HEF. Gleiche Gewichte, nur Export.

Unverändert übernommen aus dem Deploy-Notebook V5.2
(Archive/Models_bis_V5.2/deploy/V5.2_corr_stereo_focused_3hef_trained-deploy/FusedHexapodModel_V5_2_deploy.ipynb):
    Zelle 2  CONFIG / V5_CONFIG (muss dem Trainingsskript entsprechen)
    Zelle 3  Modell-Architektur
    Zelle 5  SWA, RepConv-Folding (FPN/Geo-Stem gefaltet, YOLO-Head nicht – map::at im DFC), Deploy-Flags
    Zelle 7  Wrapper für den 3-HEF-Split (Backbone / Geometry / Detection)
Änderungen hier nur zusammen mit dem Trainingsskript (FusedHexapodModel_V5_0-Phase-1.py).
"""

import contextlib
import copy
import math
import os

import numpy as np
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F

from cost_hourglass import CostHourglass    # [1.5] gemeinsam mit dem Trainingsskript


# =====================================================================
# CONFIG (Notebook Zelle 2)
# =====================================================================
# =====================================================================
# V5 CONFIG — muss exakt dem Trainingsscript entsprechen!
# =====================================================================
CONFIG = {
    'img_height': 480, 'img_width': 640,
    'num_det_classes': 41,   # 40 robot-relevant classes + 1 "unknown object"
    'num_seg_classes': 6,
    'max_disp_pixel': 192,
    'backbone_stride': 4,
    'internal_disp_steps': 24,
    'tartan_fx': 320.0,
    'tartan_fy': 320.0,
    'tartan_baseline': 0.25,
    'seg_class_weights': [1.0, 2.0, 1.0, 1.0, 0.5, 1.0],
    'VIS_THRESH': 0.30,
    'save_dir': './checkpoints',
    # Deploy-Flag — wird im SWA-Block zunächst auf False belassen!
    'deploy': False,
}

V5_CONFIG = {
    'use_correlation_stereo': True,
    'channel_alignment': 'stereo_focused',  # 64/128/128/256
}

# [1.12] Backbones (timm-Namen mit ImageNet-Gewichten); 'mnv2_140' = bisheriges Netz
BACKBONES = {
    'mnv2_140':    'mobilenetv2_140.ra_in1k',
    'resnet18':    'resnet18.a1_in1k',
    'regnetx_008': 'regnetx_008.pycls_in1k',
}

CONFIG['v5'] = V5_CONFIG

SEG_CLASS_NAMES = ['WALKABLE', 'STEP', 'WALL', 'OBSTACLE', 'VOID', 'TERRAIN']

ROBOT_CAT_IDS = [1,2,3,4,6,8,10,11,13,14,15,16,17,18,27,28,31,33,44,47,51,
                 62,63,64,65,67,70,72,73,75,76,77,78,79,81,82,84,85,86,88]
UNKNOWN_CLASS_ID = 40

print(f'V5.0 Config: {CONFIG["num_det_classes"]} det classes, {CONFIG["num_seg_classes"]} seg classes')
print(f'Channel alignment: {V5_CONFIG["channel_alignment"]}')
print(f'Stereo head: {"CorrelationStereoHead" if V5_CONFIG["use_correlation_stereo"] else "HierarchicalStereoHead"}')

# =====================================================================
# ARCHITEKTUR (Notebook Zelle 3)
# =====================================================================
# ─────────────────────────────────────────────────────────────────────
# BUILDING BLOCKS
# ─────────────────────────────────────────────────────────────────────
class LearnablePool(nn.Module):
    def __init__(self, ch, kernel_size, stride=None):
        super().__init__()
        stride = stride or kernel_size
        self.pool = nn.Conv2d(ch, ch, kernel_size, stride=stride, groups=ch, bias=False)
        with torch.no_grad():
            k = kernel_size if isinstance(kernel_size, int) else kernel_size[0]*kernel_size[1]
            self.pool.weight.fill_(1.0 / (k if isinstance(kernel_size, int) else k))
    def forward(self, x): return self.pool(x)

class DWSepConv(nn.Module):
    def __init__(self, in_ch, out_ch, kernel_size, stride=1, padding=0, bias=True, dilation=1):
        super().__init__()
        self.dw = nn.Conv2d(in_ch, in_ch, kernel_size, stride=stride, padding=padding,
                            dilation=dilation, groups=in_ch, bias=False)
        self.pw = nn.Conv2d(in_ch, out_ch, 1, bias=bias)
    def forward(self, x): return self.pw(self.dw(x))

FPN_CH = 64

class AddCoords(nn.Module):
    def __init__(self, h, w, deploy=False):
        super().__init__()
        self.deploy = deploy
        y = torch.linspace(-1, 1, h).view(1,1,h,1).expand(1,1,h,w).contiguous().clone()
        x = torch.linspace(-1, 1, w).view(1,1,1,w).expand(1,1,h,w).contiguous().clone()
        self.register_buffer('y_coords', y)
        self.register_buffer('x_coords', x)
    def forward(self, x_in):
        if self.deploy:
            return torch.cat([x_in, self.y_coords, self.x_coords], dim=1)
        b = x_in.shape[0]
        return torch.cat([x_in,
                          self.y_coords.expand(b,-1,-1,-1),
                          self.x_coords.expand(b,-1,-1,-1)], dim=1)

class CoordConv2d(nn.Module):
    def __init__(self, in_channels, out_channels, h, w, deploy=False,
                 kernel_size=3, stride=1, padding=1, bias=False):
        super().__init__()
        self.add_coords = AddCoords(h, w, deploy=deploy)
        self.conv = nn.Conv2d(in_channels+2, out_channels, kernel_size,
                              stride=stride, padding=padding, bias=bias)
    def forward(self, x): return self.conv(self.add_coords(x))

class RepConv(nn.Module):
    def __init__(self, c1, c2, kernel_size=3, stride=1, padding=1, deploy=False):
        super().__init__()
        self.deploy = deploy
        self.c1, self.c2 = c1, c2
        self.stride, self.padding = stride, padding
        self.act = nn.ReLU(inplace=True)
        if deploy:
            self.rbr_reparam = nn.Conv2d(c1, c2, kernel_size, stride, padding, bias=True)
        else:
            self.rbr_identity = nn.BatchNorm2d(c1) if c2==c1 and stride==1 else None
            self.rbr_dense = nn.Sequential(
                nn.Conv2d(c1, c2, kernel_size, stride, padding, bias=False), nn.BatchNorm2d(c2))
            self.rbr_1x1 = nn.Sequential(
                nn.Conv2d(c1, c2, 1, stride, 0, bias=False), nn.BatchNorm2d(c2))

    def forward(self, x):
        if self.deploy:
            return self.act(self.rbr_reparam(x))
        id_out = 0 if self.rbr_identity is None else self.rbr_identity(x)
        return self.act(self.rbr_dense(x) + self.rbr_1x1(x) + id_out)

    def get_equivalent_kernel_bias(self):
        k3, b3 = self._fuse_bn_tensor(self.rbr_dense)
        k1, b1 = self._fuse_bn_tensor(self.rbr_1x1)
        k1 = F.pad(k1, [1,1,1,1])
        ki, bi = self._fuse_bn_tensor(self.rbr_identity)
        return k3+k1+ki, b3+b1+bi

    def _fuse_bn_tensor(self, branch):
        dev = self.rbr_dense[0].weight.device
        if branch is None:
            return (torch.zeros((self.c2, self.c1, 3, 3), device=dev),
                    torch.zeros(self.c2, device=dev))
        if isinstance(branch, nn.BatchNorm2d):
            kernel = torch.zeros((self.c1, self.c1, 3, 3), device=branch.weight.device)
            for i in range(self.c1): kernel[i, i, 1, 1] = 1.0
            return self._fuse_bn(kernel, branch.running_mean, branch.running_var,
                                 branch.weight, branch.bias, branch.eps)
        return self._fuse_bn(branch[0].weight, branch[1].running_mean, branch[1].running_var,
                             branch[1].weight, branch[1].bias, branch[1].eps)

    def _fuse_bn(self, kernel, mean, var, gamma, beta, eps):
        std = (var + eps).sqrt()
        t = (gamma / std).reshape(-1, 1, 1, 1)
        return kernel * t, beta - mean * gamma / std

    def switch_to_deploy(self):
        if self.deploy: return
        kernel, bias = self.get_equivalent_kernel_bias()
        self.rbr_reparam = nn.Conv2d(self.c1, self.c2, 3, self.stride, self.padding, bias=True)
        self.rbr_reparam.weight.data = kernel
        self.rbr_reparam.bias.data   = bias
        for attr in ['rbr_dense', 'rbr_1x1', 'rbr_identity']:
            if hasattr(self, attr): delattr(self, attr)
        self.deploy = True


# ─────────────────────────────────────────────────────────────────────
# FPN NECK + SPPF
# ─────────────────────────────────────────────────────────────────────
class LightFPNNeck(nn.Module):
    def __init__(self, ch_s8, ch_s16, ch_s32, fpn_ch=FPN_CH):
        super().__init__()
        self.lat_s8  = nn.Conv2d(ch_s8,  fpn_ch, 1, bias=False)
        self.lat_s16 = nn.Conv2d(ch_s16, fpn_ch, 1, bias=False)
        self.lat_s32 = nn.Conv2d(ch_s32, fpn_ch, 1, bias=False)
        self.smooth_s8  = RepConv(fpn_ch, fpn_ch)
        self.smooth_s16 = RepConv(fpn_ch, fpn_ch)
        self.bu_s16 = RepConv(fpn_ch, fpn_ch, stride=2)
        self.bu_s32 = RepConv(fpn_ch, fpn_ch, stride=2)

    def forward(self, f_s8, f_s16, f_s32):
        p32 = self.lat_s32(f_s32)
        p16 = self.lat_s16(f_s16) + F.interpolate(p32, scale_factor=2, mode='nearest')
        p8  = self.lat_s8(f_s8)   + F.interpolate(p16, scale_factor=2, mode='nearest')
        p8  = self.smooth_s8(p8)
        p16 = self.smooth_s16(p16) + self.bu_s16(p8)
        p32 = p32 + self.bu_s32(p16)
        return p8, p16, p32

class SPPF(nn.Module):
    def __init__(self, c1, c2, k=5):
        super().__init__()
        c_ = c1 // 2
        self.cv1 = nn.Sequential(nn.Conv2d(c1, c_, 1, 1, bias=False), nn.BatchNorm2d(c_), nn.ReLU6(inplace=True))
        self.cv2 = nn.Sequential(nn.Conv2d(c_*4, c2, 1, 1, bias=False), nn.BatchNorm2d(c2), nn.ReLU6(inplace=True))
        self.m = nn.MaxPool2d(kernel_size=k, stride=1, padding=k//2)
    def forward(self, x):
        x = self.cv1(x)
        y1, y2, y3 = self.m(x), self.m(self.m(x)), self.m(self.m(self.m(x)))
        return self.cv2(torch.cat((x, y1, y2, y3), 1))

class ConvexUpsample(nn.Module):
    """[1.8] Konvexes Hochskalieren s4 → s1: je feinem Pixel Softmax-Gewichte über die 3×3 Grob-Nachbarn.
    Kanal des Gewichtskopfs = k·r² + oy·r + ox (Reihenfolge von pixel_shuffle), k = Nachbar (ky·3 + kx).
    Ausgabe in Vollbild-px. Feste Teile (Nachbarn, Summe) als Buffer → auf Hailo normale Convs."""

    def __init__(self, in_ch, factor=4, hidden=64):
        super().__init__()
        self.factor = factor
        self.mask_head = nn.Sequential(nn.Conv2d(in_ch + 1, hidden, 3, padding=1), nn.ReLU(inplace=True),
                                       nn.Conv2d(hidden, 9 * factor * factor, 1))
        unf = torch.zeros(9, 1, 3, 3)
        for k in range(9):
            unf[k, 0, k // 3, k % 3] = float(factor)          # Nachbar-Disparität gleich in Vollbild-px
        self.register_buffer('unfold_w', unf)
        self.register_buffer('sum_w', torch.ones(1, 9, 1, 1))
        self._init_bilinear()

    def _init_bilinear(self):
        last, r = self.mask_head[2], self.factor
        nn.init.zeros_(last.weight)

        def w1(o):                                            # bilinear (align_corners=False), 1D
            p = (o + 0.5) / r - 0.5
            return [max(-p, 0.0), 1.0 - abs(p), max(p, 0.0)]
        b = torch.empty(9, r, r)
        for oy in range(r):
            for ox in range(r):
                wy, wx = w1(oy), w1(ox)
                for k in range(9):
                    b[k, oy, ox] = math.log(max(wy[k // 3] * wx[k % 3], 1e-4))
        with torch.no_grad():
            last.bias.copy_(b.reshape(-1))

    def forward(self, disp_s4, feat_s4):
        mask = self.mask_head(torch.cat([feat_s4, disp_s4], 1))
        w = torch.softmax(F.pixel_shuffle(mask, self.factor), dim=1)
        nb = F.interpolate(F.conv2d(disp_s4, self.unfold_w, padding=1), scale_factor=self.factor, mode='nearest')
        return F.conv2d(w * nb, self.sum_w)


class GeometryStem(nn.Module):
    def __init__(self, in_ch=32, out_ch=32):
        super().__init__()
        self.stem = nn.Sequential(
            RepConv(in_ch, out_ch, kernel_size=3, stride=1, padding=1), nn.ReLU(inplace=False),
            RepConv(out_ch, out_ch, kernel_size=3, stride=1, padding=1), nn.ReLU(inplace=False))
    def forward(self, x): return self.stem(x)


# ─────────────────────────────────────────────────────────────────────
# STEREO HEADS
# ─────────────────────────────────────────────────────────────────────
class ConvexUpsampleS4(nn.Module):
    """[1.11] Konvexes Hochskalieren um Faktor 2 (s8 → s4). Je s4-Pixel 9 Softmax-Gewichte über die 3×3
    s8-Nachbarn, berechnet aus den s4-Führungsmerkmalen, der nearest hochgezogenen Disparität und der
    Teilpixel-Lage (One-Hot der Parität, fester Buffer). Ausgabe in s4-px. Start = bilinear (align_corners=False)."""

    def __init__(self, guide_ch, h=120, w=160, hidden=32, factor=2):
        super().__init__()
        self.factor = factor
        self.body = nn.Sequential(nn.Conv2d(guide_ch + 1, hidden, 3, padding=1), nn.ReLU(inplace=True))
        self.head = nn.Conv2d(hidden + 4, 9, 1)
        par = torch.zeros(1, 4, h, w)
        yy, xx = torch.meshgrid(torch.arange(h), torch.arange(w), indexing='ij')
        par[0, (yy % 2) * 2 + (xx % 2), yy, xx] = 1.0
        self.register_buffer('parity', par)
        unf = torch.zeros(9, 1, 3, 3)
        for k in range(9):
            unf[k, 0, k // 3, k % 3] = float(factor)
        self.register_buffer('unfold_w', unf)
        self.register_buffer('sum_w', torch.ones(1, 9, 1, 1))
        self._init_bilinear()

    def _init_bilinear(self):
        r = self.factor
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

        def w1(o):
            p = (o + 0.5) / r - 0.5
            return [max(-p, 0.0), 1.0 - abs(p), max(p, 0.0)]
        hid = self.head.weight.shape[1] - 4
        with torch.no_grad():
            for oy in range(r):
                for ox in range(r):
                    wy, wx = w1(oy), w1(ox)
                    for k in range(9):
                        self.head.weight[k, hid + oy * 2 + ox, 0, 0] = math.log(max(wy[k // 3] * wx[k % 3], 1e-4))

    def forward(self, disp_s8, guide_s4):
        up = F.interpolate(disp_s8, scale_factor=self.factor, mode='nearest')
        par = self.parity.expand(disp_s8.shape[0], -1, -1, -1)
        w = torch.softmax(self.head(torch.cat([self.body(torch.cat([guide_s4, up], 1)), par], 1)), dim=1)
        nb = F.interpolate(F.conv2d(disp_s8, self.unfold_w, padding=1), scale_factor=self.factor, mode='nearest')
        return F.conv2d(w * nb, self.sum_w)


class RefinementStage(nn.Module):
    def __init__(self, guidance_channels, scale_factor, use_edge_guidance=False, deploy=False):
        super().__init__()
        self.deploy = deploy
        self.bilinear_deploy = False                                         # [1.11]
        self.convex = None                                                   # [1.11] ConvexUpsampleS4
        self.scale_factor = scale_factor
        self.use_edge_guidance = use_edge_guidance
        extra = 1 if use_edge_guidance else 0
        self.net = nn.Sequential(
            nn.Conv2d(1 + guidance_channels + extra, 32, 3, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(32, 32, 3, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(32, 1, 3, padding=1))
        kx = torch.tensor([[-1,0,1],[-2,0,2],[-1,0,1]], dtype=torch.float32).view(1,1,3,3)
        ky = torch.tensor([[-1,-2,-1],[0,0,0],[1,2,1]], dtype=torch.float32).view(1,1,3,3)
        self.register_buffer('kx', kx)
        self.register_buffer('ky', ky)

    def _edge_map(self, img):
        return torch.abs(F.conv2d(img, self.kx, padding=1)) + torch.abs(F.conv2d(img, self.ky, padding=1))

    def forward(self, disparity_low, guidance, max_disp, gray_img=None):
        mode = 'nearest' if (self.deploy and not self.bilinear_deploy) else 'bilinear'   # [1.11]
        if self.convex is not None:                                          # [1.11] konvex statt Interpolation
            disparity_up = self.convex(disparity_low, guidance)
        else:
            disparity_up = F.interpolate(
                disparity_low, scale_factor=self.scale_factor, mode=mode,
                align_corners=False if mode == 'bilinear' else None) * self.scale_factor
        norm_disp = disparity_up / max_disp
        inp = [norm_disp, guidance]
        if self.use_edge_guidance:
            assert gray_img is not None
            if gray_img.shape[-2:] != disparity_up.shape[-2:]:
                gray_img = F.interpolate(gray_img, size=disparity_up.shape[-2:],
                                         mode='nearest' if self.deploy else 'bilinear',
                                         align_corners=None if self.deploy else False)
            inp.append(self._edge_map(gray_img))
        return F.relu(disparity_up + self.net(torch.cat(inp, dim=1)))


class CoarseCostVolume(nn.Module):
    """V4.0 CostVolume — bleibt für Checkpoint-Kompatibilität erhalten."""
    def __init__(self, max_disp, in_channels, deploy=False):
        super().__init__()
        self.max_disp = max_disp
        self.deploy   = deploy
        self.corr = nn.Conv2d(in_channels * 2, 1, 1, bias=True)
        if self.deploy:
            self.corr_grouped = nn.Conv2d(max_disp * in_channels * 2, max_disp, 1, groups=max_disp)

    def forward(self, feat_l, feat_r):
        if self.deploy:
            all_shifted = []
            for d in range(self.max_disp):
                shifted = feat_r if d == 0 else F.pad(feat_r, (d,0,0,0))[:,:,:,:-d]
                all_shifted.append(torch.cat([feat_l, shifted], dim=1))
            return self.corr_grouped(torch.cat(all_shifted, dim=1))
        B, C, H, W = feat_l.shape
        cost_slices = []
        for d in range(self.max_disp):
            if d == 0:
                cost_slices.append(torch.cat([feat_l, feat_r], dim=1))
            else:
                shifted = torch.zeros_like(feat_r)
                shifted[:,:,:,d:] = feat_r[:,:,:,:-d]
                cost_slices.append(torch.cat([feat_l, shifted], dim=1))
        cost = torch.stack(cost_slices, dim=2)
        B, C2, D, H, W = cost.shape
        cost = cost.permute(0,2,1,3,4).reshape(B*D, C2, H, W)
        return self.corr(cost).view(B, D, H, W)


class HailoCostVolume(nn.Module):
    """V5.0 CostVolume: Shift & Concat — kein pixelweises Dot-Product."""
    def __init__(self, max_disp, deploy=False):
        super().__init__()
        self.max_disp = max_disp
        self.deploy   = deploy

    def forward(self, feat_l, feat_r):
        B, C, H, W = feat_l.shape
        if self.deploy:
            slices = []
            for d in range(self.max_disp):
                shifted = feat_r if d == 0 else F.pad(feat_r, (d,0,0,0))[:,:,:,:-d]
                slices.append(torch.cat([feat_l, shifted], dim=1))
            return torch.cat(slices, dim=1)
        volume = torch.zeros(B, self.max_disp*2*C, H, W, device=feat_l.device, dtype=feat_l.dtype)
        for d in range(self.max_disp):
            s, e = d*2*C, d*2*C + 2*C
            if d == 0:
                volume[:,s:e] = torch.cat([feat_l, feat_r], dim=1)
            else:
                shifted = torch.zeros_like(feat_r)
                shifted[:,:,:,d:] = feat_r[:,:,:,:-d]
                volume[:,s:e] = torch.cat([feat_l, shifted], dim=1)
        return volume


class HierarchicalStereoHead(nn.Module):
    """V4.0 Stereo Head — für Checkpoint-Kompatibilität."""
    def __init__(self, ch_s8, ch_s4, max_disp_s8, use_normals=True, deploy=False):
        super().__init__()
        self.max_disp_s8 = max_disp_s8
        self.use_normals = use_normals
        self.deploy      = deploy
        self.reduce_s8   = CoordConv2d(ch_s8+32, 16, h=60, w=80, deploy=deploy, kernel_size=1, padding=0, bias=False)
        s4_guidance_ch   = ch_s4+32+(3 if use_normals else 0)
        self.reduce_s4   = CoordConv2d(s4_guidance_ch, 16, h=120, w=160, deploy=deploy, kernel_size=1, padding=0, bias=False)
        self.stereo_coarse = CoarseCostVolume(max_disp=max_disp_s8, in_channels=16, deploy=deploy)
        self.stereo_refine_s4 = RefinementStage(guidance_channels=16, scale_factor=2.0, deploy=deploy)
        self.register_buffer('disp_reg', torch.arange(max_disp_s8, dtype=torch.float32).view(1,-1,1,1))
        self.temperature    = 0.7
        self.context_weight = 0.8
        self.context = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1), nn.ReLU(inplace=True),
            DWSepConv(16, 16, 3, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(16, 1, 3, padding=1))
        if self.deploy:
            self.context_grouped = nn.Sequential(
                nn.Conv2d(max_disp_s8, max_disp_s8*16, 3, padding=1, groups=max_disp_s8), nn.ReLU(inplace=True),
                nn.Conv2d(max_disp_s8*16, max_disp_s8*16, 3, padding=1, groups=max_disp_s8*16, bias=False),
                nn.Conv2d(max_disp_s8*16, max_disp_s8*16, 1, groups=max_disp_s8), nn.ReLU(inplace=True),
                nn.Conv2d(max_disp_s8*16, max_disp_s8, 3, padding=1, groups=max_disp_s8))
        self.geo_downsample = nn.Conv2d(32, 32, kernel_size=3, stride=2, padding=1, bias=False)

    def forward(self, l_s8, r_s8, l_s4, l_img_raw, normals_s4=None, geo_features_l=None, geo_features_r=None):
        if geo_features_l is None:
            geo_features_l = torch.zeros(l_s4.size(0), 32, l_s4.size(2), l_s4.size(3), device=l_s4.device, dtype=l_s4.dtype)
        if geo_features_r is None:
            geo_features_r = torch.zeros_like(geo_features_l)
        geo_l_s8 = self.geo_downsample(geo_features_l)
        geo_r_s8 = self.geo_downsample(geo_features_r)
        feat_l_s8 = self.reduce_s8(torch.cat([l_s8, geo_l_s8], dim=1))
        feat_r_s8 = self.reduce_s8(torch.cat([r_s8, geo_r_s8], dim=1))
        norm_in = normals_s4 if (self.use_normals and normals_s4 is not None) else \
            torch.zeros(l_s4.size(0), 3, l_s4.size(2), l_s4.size(3), device=l_s4.device, dtype=l_s4.dtype)
        l_s4_combined = torch.cat([l_s4, geo_features_l, norm_in], dim=1) if self.use_normals else \
            torch.cat([l_s4, geo_features_l], dim=1)
        feat_l_s4 = self.reduce_s4(l_s4_combined)
        vol_s8 = self.stereo_coarse(feat_l_s8, feat_r_s8)
        if self.deploy:
            vol_ctx = self.context_grouped(vol_s8)
        else:
            B, D, H, W = vol_s8.shape
            vol_ctx = self.context(vol_s8.view(B*D, 1, H, W)).view(B, D, H, W)
        vol_s8 = self.context_weight * vol_ctx + (1.0 - self.context_weight) * vol_s8
        if self.deploy:
            vol_scaled = vol_s8 / self.temperature
            v_max, _ = torch.max(vol_scaled, dim=1, keepdim=True)
            v_exp = torch.exp(vol_scaled - v_max)
            prob_s8 = v_exp / (torch.sum(v_exp, dim=1, keepdim=True) + 1e-6)
        else:
            prob_s8 = F.softmax(vol_s8 / self.temperature, dim=1)
        disp_s8 = torch.sum(prob_s8 * self.disp_reg, dim=1, keepdim=True)
        if not self.training:
            confidence = prob_s8.max(dim=1, keepdim=True)[0]
            self.last_confidence = confidence                       # [1.3] für stereo_shift_test
            self.last_prob = prob_s8                                # [1.4] für stereo_eval_gt (lokales Soft-Argmax)
            self.last_feat_l_s4 = feat_l_s4                         # [1.4]
            if not getattr(self, 'gate_off', False):                # [1.3] nur Testzwecke, Export unverändert
                disp_s8 = disp_s8 * torch.clamp((confidence - 0.10) / 0.10, 0.0, 1.0)
        disp_s4 = self.stereo_refine_s4(disp_s8, feat_l_s4, max_disp=self.max_disp_s8 * 2.0)
        return disp_s4, disp_s8


class CorrelationStereoHead(nn.Module):
    """V5.0 Stereo Head: HailoCostVolume + 2-stufige 1x1-Reduktion."""
    def __init__(self, ch_s8, ch_s4, max_disp_s8, use_normals=True, deploy=False):
        super().__init__()
        self.max_disp_s8 = max_disp_s8
        self.use_normals = use_normals
        self.deploy      = deploy
        self.reduce_s8   = CoordConv2d(ch_s8+32, 16, h=60, w=80, deploy=deploy, kernel_size=1, padding=0, bias=False)
        s4_guidance_ch   = ch_s4+32+(3 if use_normals else 0)
        self.reduce_s4   = CoordConv2d(s4_guidance_ch, 16, h=120, w=160, deploy=deploy, kernel_size=1, padding=0, bias=False)
        self.cost_volume  = HailoCostVolume(max_disp=max_disp_s8, deploy=deploy)
        self.cv_reduction = nn.Sequential(
            nn.Conv2d(32*max_disp_s8, 4*max_disp_s8, 1, bias=False), nn.ReLU6(inplace=True),
            nn.Conv2d(4*max_disp_s8, max_disp_s8, 1, bias=False))
        self.post_corr = nn.Sequential(
            nn.Conv2d(max_disp_s8, max_disp_s8, 3, padding=1), nn.ReLU6(inplace=True),
            nn.Conv2d(max_disp_s8, max_disp_s8, 3, padding=1), nn.ReLU6(inplace=True))
        self.context_weight   = 0.8
        self.stereo_refine_s4 = RefinementStage(guidance_channels=16, scale_factor=2.0, deploy=deploy)
        self.register_buffer('disp_reg', torch.arange(max_disp_s8, dtype=torch.float32).view(1,-1,1,1))
        self.temperature    = 0.5
        self.geo_downsample = nn.Conv2d(32, 32, kernel_size=3, stride=2, padding=1, bias=False)

    def forward(self, l_s8, r_s8, l_s4, l_img_raw, normals_s4=None, geo_features_l=None, geo_features_r=None):
        if geo_features_l is None:
            geo_features_l = torch.zeros(l_s4.size(0), 32, l_s4.size(2), l_s4.size(3), device=l_s4.device, dtype=l_s4.dtype)
        if geo_features_r is None:
            geo_features_r = torch.zeros_like(geo_features_l)
        geo_l_s8 = self.geo_downsample(geo_features_l)
        geo_r_s8 = self.geo_downsample(geo_features_r)
        feat_l_s8 = self.reduce_s8(torch.cat([l_s8, geo_l_s8], dim=1))
        feat_r_s8 = self.reduce_s8(torch.cat([r_s8, geo_r_s8], dim=1))
        norm_in = normals_s4 if (self.use_normals and normals_s4 is not None) else \
            torch.zeros(l_s4.size(0), 3, l_s4.size(2), l_s4.size(3), device=l_s4.device, dtype=l_s4.dtype)
        l_s4_combined = torch.cat([l_s4, geo_features_l, norm_in], dim=1) if self.use_normals else \
            torch.cat([l_s4, geo_features_l], dim=1)
        feat_l_s4 = self.reduce_s4(l_s4_combined)
        feat_l_norm = F.normalize(feat_l_s8, p=2, dim=1, eps=1e-4)
        feat_r_norm = F.normalize(feat_r_s8, p=2, dim=1, eps=1e-4)
        raw_volume  = self.cost_volume(feat_l_norm, feat_r_norm)
        corr        = self.cv_reduction(raw_volume)
        corr_refined = self.post_corr(corr)
        vol_s8 = self.context_weight * corr_refined + (1.0 - self.context_weight) * corr
        if self.deploy:
            vol_scaled = vol_s8 / self.temperature
            v_max, _ = torch.max(vol_scaled, dim=1, keepdim=True)
            v_exp = torch.exp(vol_scaled - v_max)
            prob_s8 = v_exp / (torch.sum(v_exp, dim=1, keepdim=True) + 1e-6)
        else:
            prob_s8 = F.softmax(vol_s8 / self.temperature, dim=1)
        disp_s8 = torch.sum(prob_s8 * self.disp_reg, dim=1, keepdim=True)
        if not self.training:
            confidence = prob_s8.max(dim=1, keepdim=True)[0]
            self.last_confidence = confidence                       # [1.3] für stereo_shift_test
            self.last_prob = prob_s8                                # [1.4] für stereo_eval_gt (lokales Soft-Argmax)
            self.last_feat_l_s4 = feat_l_s4                         # [1.4]
            if not getattr(self, 'gate_off', False):                # [1.3] nur Testzwecke, Export unverändert
                disp_s8 = disp_s8 * torch.clamp((confidence - 0.10) / 0.10, 0.0, 1.0)
        disp_s4 = self.stereo_refine_s4(disp_s8, feat_l_s4, max_disp=self.max_disp_s8 * 2.0)
        return disp_s4, disp_s8


# ─────────────────────────────────────────────────────────────────────
# CHANNEL ALIGNER
# ─────────────────────────────────────────────────────────────────────
# [1.1] Variante aus dem Trainingsskript V5_2-Phase-1 (Lauf B), unverändert bis auf den Namen
class HailoCostVolumeSliced(nn.Module):
    """CostVolume: Nur Shift & Concat. Hailo-freundlich, da keine pixelweise Multiplikation nötig ist."""
    def __init__(self, max_disp, deploy=False):
        super().__init__()
        self.max_disp = max_disp
        self.deploy = deploy

    def forward(self, feat_l, feat_r):
        slices = []
        for d in range(self.max_disp):
            if d == 0:
                shifted = feat_r
            else:
                shifted = F.pad(feat_r, (d, 0, 0, 0))[:, :, :, :-d]
            slices.append(torch.cat([feat_l, shifted], dim=1))
        return slices


class CorrelationStereoHeadSliced(nn.Module):
    """V5.0 Stereo Head: Hailo-optimiertes flaches CostVolume + 1x1 Reduktion."""
    def __init__(self, ch_s8, ch_s4, max_disp_s8, use_normals=True, deploy=False, use_hourglass=False,
                 feat_norm_eps=1e-4, conf_gate=True, gwc_groups=0, hourglass_levels=1):
        super().__init__()
        self.gwc_groups = int(gwc_groups)                                   # [1.13]
        self.feat_norm_eps = float(feat_norm_eps)                           # [1.7]
        self.conf_gate = bool(conf_gate)                                    # [1.7]
        self.max_disp_s8 = max_disp_s8
        self.use_normals = use_normals
        self.deploy = deploy
        # [1.5] Aggregation über große Bereiche, startet neutral (letzte Conv = 0)
        self.cost_hourglass = (CostHourglass(max_disp_s8, guide_ch=16, levels=int(hourglass_levels))
                               if use_hourglass else None)                                     # [1.15]

        # reduce_s8 komprimiert auf 16 Kanäle (C=16)
        self.reduce_s8 = CoordConv2d(ch_s8 + 32, 16, h=60, w=80, deploy=deploy, kernel_size=1, padding=0, bias=False)
        s4_guidance_ch = ch_s4 + 32 + (3 if use_normals else 0)
        self.reduce_s4 = CoordConv2d(s4_guidance_ch, 16, h=120, w=160, deploy=deploy, kernel_size=1, padding=0, bias=False)

        # 1. Das neue "dumme" CostVolume instanziieren
        self.cost_volume = HailoCostVolumeSliced(max_disp=max_disp_s8, deploy=deploy)
        self.impl = 'slices'        # [1.2] Rechenweg für den Export, siehe slice_features()
        
        # 2. Die Brücke: Lernt die Korrelation (ersetzt das alte Dot-Product)
        # In-Channels = 32 (16 Kanäle links + 16 Kanäle rechts) * max_disp
        # Out-Channels = max_disp (damit post_corr genau wie vorher arbeiten kann)
        #self.cv_reduction = nn.Conv2d(
        #    in_channels=32 * max_disp_s8, 
        #    out_channels=max_disp_s8, 
        #    kernel_size=1, 
        #    bias=False
        #)
        # Introduce correlation tensor slicing
        self.slice_reduce = nn.ModuleList([
            nn.Conv2d(32, 4, 1, bias=False) for _ in range(max_disp_s8)
        ])
        cv_in = 4 * max_disp_s8 + self.gwc_groups * max_disp_s8           # [1.13]
        if self.gwc_groups:
            C, D, G = 16, max_disp_s8, self.gwc_groups
            assert C % G == 0, f"gwc_groups {G} muss 16 teilen"
            shift = torch.zeros(C * D, C, 1, D)                              # R um d verschieben (wie shiftconv)
            rep = torch.zeros(C * D, C, 1, 1)                                # L D-mal vervielfachen
            gsum = torch.zeros(G * D, C * D, 1, 1)                           # Mittel je Gruppe und Stufe
            for d in range(D):
                for c in range(C):
                    shift[d * C + c, c, 0, D - 1 - d] = 1.0
                    rep[d * C + c, c, 0, 0] = 1.0
                    gsum[d * G + c // (C // G), d * C + c, 0, 0] = G / C
            self.register_buffer('gwc_shift', shift, persistent=False)
            self.register_buffer('gwc_rep', rep, persistent=False)
            self.register_buffer('gwc_sum', gsum, persistent=False)
        self.cv_reduction = nn.Sequential(
            nn.Conv2d(cv_in, 4 * max_disp_s8, 1, bias=False),               # 96→96 Cross-Slice (+ G·D Korrelation)
            nn.ReLU6(inplace=True),
            nn.Conv2d(4 * max_disp_s8, max_disp_s8, 1, bias=False),       # 96→24
        )

        self.post_corr = nn.Sequential(
            nn.Conv2d(max_disp_s8, max_disp_s8, 3, padding=1),
            nn.ReLU6(inplace=True),
            nn.Conv2d(max_disp_s8, max_disp_s8, 3, padding=1),
            nn.ReLU6(inplace=True),
        )
        self.context_weight = 0.8

        self.stereo_refine_s4 = RefinementStage(guidance_channels=16, scale_factor=2.0, deploy=deploy)
        self.register_buffer('disp_reg', torch.arange(max_disp_s8, dtype=torch.float32).view(1, -1, 1, 1))
        self.temperature = 0.5 #reduce from 0.7 to sharpen Soft-Argmax
        self.geo_downsample = nn.Conv2d(32, 32, kernel_size=3, stride=2, padding=1, bias=False)

    def slice_features(self, feat_l, feat_r):
        """[1.2] ReLU6(slice_reduce[d](cat[L, shift_d(R)])) für alle d, verkettet → [B, 4·D, H, W].
        Drei gleichwertige Rechenwege (self.impl), Gewichte immer aus slice_reduce:
          slices   : wie im Training (D Concats + D Convs 32→4)
          grouped  : ein Volumen [B, 32·D, H, W] + eine Conv mit groups=D
          factored : W_L·L und W_R·R je einmal, danach nur die 4 Kanäle der Stufe d um d verschieben.
                     Exakt, weil die 1×1-Conv ohne Bias mit der Verschiebung (Null-Padding) vertauscht.
        """
        D, C = self.max_disp_s8, feat_l.shape[1]
        if self.impl == 'slices':
            slices = self.cost_volume(feat_l, feat_r)
            return torch.cat([F.relu6(self.slice_reduce[d](slices[d])) for d in range(D)], dim=1)
        w = torch.cat([m.weight for m in self.slice_reduce], dim=0)          # [4·D, 2C, 1, 1]
        if self.impl == 'grouped':
            vol = torch.cat(self.cost_volume(feat_l, feat_r), dim=1)         # [B, 2C·D, H, W]
            return F.relu6(F.conv2d(vol, w, groups=D))
        if self.impl == 'factored':
            q = F.conv2d(feat_l, w[:, :C])                                   # [B, 4·D, H, W]
            p = F.conv2d(feat_r, w[:, C:])
            k = w.shape[0] // D
            parts = [p[:, :k]] + [F.pad(p[:, d * k:(d + 1) * k], (d, 0, 0, 0))[:, :, :, :-d]
                                  for d in range(1, D)]
            return F.relu6(q + torch.cat(parts, dim=1))
        if self.impl in ('shiftconv', 'shiftconv_same'):                     # [1.9]
            q = F.conv2d(feat_l, w[:, :C])
            k = w.shape[0] // D
            wr = w[:, C:, 0, 0]                                              # [4·D, C]
            kw = D if self.impl == 'shiftconv' else 2 * D - 1
            ker = wr.new_zeros(w.shape[0], C, 1, kw)
            for d in range(D):
                ker[d * k:(d + 1) * k, :, 0, D - 1 - d] = wr[d * k:(d + 1) * k]
            if self.impl == 'shiftconv':
                p = F.conv2d(F.pad(feat_r, (D - 1, 0, 0, 0)), ker)
            else:
                p = F.conv2d(feat_r, ker, padding=(0, D - 1))
            return F.relu6(q + p)
        raise ValueError(f"unbekannte impl {self.impl!r}")

    def forward(self, l_s8, r_s8, l_s4, l_img_raw, normals_s4=None, geo_features_l=None, geo_features_r=None):
        if geo_features_l is None:
            B, _, H, W = l_s4.shape
            geo_features_l = torch.zeros(B, 32, H, W, device=l_s4.device, dtype=l_s4.dtype)
        if geo_features_r is None:
            B, _, H, W = l_s4.shape
            geo_features_r = torch.zeros(B, 32, H, W, device=l_s4.device, dtype=l_s4.dtype)

        geo_l_s8 = self.geo_downsample(geo_features_l)
        geo_r_s8 = self.geo_downsample(geo_features_r)
        feat_l_s8 = self.reduce_s8(torch.cat([l_s8, geo_l_s8], dim=1))
        feat_r_s8 = self.reduce_s8(torch.cat([r_s8, geo_r_s8], dim=1))

        if self.use_normals:
            norm_in = normals_s4 if normals_s4 is not None else \
                torch.zeros(l_s4.size(0), 3, l_s4.size(2), l_s4.size(3), device=l_s4.device, dtype=l_s4.dtype)
            l_s4_combined = torch.cat([l_s4, geo_features_l, norm_in], dim=1)
        else:
            l_s4_combined = torch.cat([l_s4, geo_features_l], dim=1)
        feat_l_s4 = self.reduce_s4(l_s4_combined)

        # L2-Normalisierung vor dem CostVolume
        feat_l_norm = F.normalize(feat_l_s8, p=2, dim=1, eps=self.feat_norm_eps)   # [1.7] eps einstellbar
        feat_r_norm = F.normalize(feat_r_s8, p=2, dim=1, eps=self.feat_norm_eps)

        reduced = self.slice_features(feat_l_norm, feat_r_norm)   # [B, 96, 60, 80]  [1.2]
        if self.gwc_groups:                                                 # [1.13] Korrelationsvolumen
            D = self.max_disp_s8
            p = F.conv2d(F.pad(feat_r_norm, (D - 1, 0, 0, 0)), self.gwc_shift)
            q = F.conv2d(feat_l_norm, self.gwc_rep)
            reduced = torch.cat([reduced, F.conv2d(q * p, self.gwc_sum)], dim=1)
        corr = self.cv_reduction(reduced)
        if self.cost_hourglass is not None:                                 # [1.5]
            corr = self.cost_hourglass(corr, feat_l_s8)

        corr_refined = self.post_corr(corr)
        vol_s8 = self.context_weight * corr_refined + (1.0 - self.context_weight) * corr

        # Soft-Argmax
        if self.deploy:
            vol_scaled = vol_s8 / self.temperature
            v_max, _ = torch.max(vol_scaled, dim=1, keepdim=True)
            v_exp = torch.exp(vol_scaled - v_max)
            v_sum = torch.sum(v_exp, dim=1, keepdim=True) + 1e-6
            prob_s8 = v_exp / v_sum
            disp_s8 = torch.sum(prob_s8 * self.disp_reg, dim=1, keepdim=True)
        else:
            prob_s8 = F.softmax(vol_s8 / self.temperature, dim=1)
            disp_s8 = torch.sum(prob_s8 * self.disp_reg, dim=1, keepdim=True)
        self.last_prob = prob_s8                                    # [1.7] auch im Training (Verteilungs-Loss)

        # Confidence Gate (nur bei Inferenz)
        if not self.training:
            confidence = prob_s8.max(dim=1, keepdim=True)[0]
            self.last_confidence = confidence                       # [1.3] für stereo_shift_test
            self.last_feat_l_s4 = feat_l_s4                         # [1.4]
            if self.conf_gate and not getattr(self, 'gate_off', False):   # [1.3] Test, [1.7] Config
                gate = torch.clamp((confidence - 0.10) / 0.10, 0.0, 1.0)
                disp_s8 = disp_s8 * gate

        max_disp_s4 = self.max_disp_s8 * 2.0
        disp_s4 = self.stereo_refine_s4(disp_s8, feat_l_s4, max_disp=max_disp_s4)
        return disp_s4, disp_s8


class ChannelAligner(nn.Module):
    def __init__(self, ch_s4, ch_s8, ch_s16, ch_s32,
                 target_s4=32, target_s8=64, target_s16=128, target_s32=256, force_conv=False):
        super().__init__()
        f = force_conv                                                          # [1.12]
        self.align_s4  = nn.Conv2d(ch_s4,  target_s4,  1, bias=False) if f or ch_s4  != target_s4  else nn.Identity()
        self.align_s8  = nn.Conv2d(ch_s8,  target_s8,  1, bias=False) if f or ch_s8  != target_s8  else nn.Identity()
        self.align_s16 = nn.Conv2d(ch_s16, target_s16, 1, bias=False) if f or ch_s16 != target_s16 else nn.Identity()
        self.align_s32 = nn.Conv2d(ch_s32, target_s32, 1, bias=False) if f or ch_s32 != target_s32 else nn.Identity()
        self.out_channels = (target_s4, target_s8, target_s16, target_s32)
    def forward(self, features):
        return (self.align_s4(features[0]), self.align_s8(features[1]),
                self.align_s16(features[2]), self.align_s32(features[3]))


# ─────────────────────────────────────────────────────────────────────
# NORMALS HEAD
# ─────────────────────────────────────────────────────────────────────
class NormalsHead(nn.Module):
    def __init__(self, ch_s4, ch_s8, deploy=False, raw=False):
        super().__init__()
        self.deploy    = deploy
        self.raw       = bool(raw)                                          # [1.14]
        self.s8_adapt  = nn.Conv2d(ch_s8, 32, kernel_size=1)
        fused_ch       = ch_s4 + 32 + 32
        self.stage1    = nn.Sequential(
            CoordConv2d(fused_ch, 96, h=120, w=160, deploy=deploy, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(96, 64, 3, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(64, 32, 3, padding=1), nn.ReLU(inplace=True))
        self.coarse_out = nn.Conv2d(32, 3, 3, padding=1)

    def forward(self, l_s4, l_s8, gray_img, geo_features=None):
        s8_adapted = F.interpolate(self.s8_adapt(l_s8), size=l_s4.shape[2:],
                                   mode='nearest', align_corners=None)
        if geo_features is not None:
            l_s4_combined = torch.cat([l_s4, s8_adapted, geo_features], dim=1)
        else:
            dummy_geo = torch.zeros(l_s4.size(0), 32, l_s4.size(2), l_s4.size(3),
                                    device=l_s4.device, dtype=l_s4.dtype)
            l_s4_combined = torch.cat([l_s4, s8_adapted, dummy_geo], dim=1)
        coarse = self.coarse_out(self.stage1(l_s4_combined))
        if self.raw:                                                        # [1.14] ungenormt, Norm auf dem Pi
            return coarse
        if self.deploy:
            v_max, _ = torch.max(torch.abs(coarse), dim=1, keepdim=True)
            scaled   = coarse / (v_max + 1e-6)
            l2       = torch.sqrt(torch.sum(scaled * scaled, dim=1, keepdim=True))
            return coarse / torch.clamp(l2 * (v_max + 1e-6), min=1e-4)
        return F.normalize(coarse, p=2, dim=1, eps=1e-4)


class NormalsDispRefine(nn.Module):
    """[1.16] Zweite Normalen-Stufe nach dem Stereo. Feste Rampen-Faltungen liefern die Neigung der Disparität
    (Σx·d / Σx² im Fenster, s4-px je s4-px) für k = 5 und 9; dazu d selbst. CoordConv, weil die Normale aus der
    Neigung von der Bildlage abhängt (n ∝ (α·fx, β·fy, d − α·(u − cx) − β·(v − cy)))."""

    def __init__(self, ch_geo=32, h=120, w=160, max_disp_s4=48.0, deploy=False, windows=(5, 9)):
        super().__init__()
        self.deploy = deploy
        K = max(windows)
        w_ = torch.zeros(2 * len(windows), 1, K, K)
        for i, k in enumerate(windows):
            x = torch.arange(k, dtype=torch.float32) - k // 2
            ramp = x[None, :].expand(k, k) / (k * (x * x).sum())          # Σx·d / (k·Σx²) = Steigung je Pixel
            o = (K - k) // 2
            w_[2 * i, 0, o:o + k, o:o + k] = ramp                         # d/du
            w_[2 * i + 1, 0, o:o + k, o:o + k] = ramp.t()                 # d/dv
        self.register_buffer('ramps', w_, persistent=False)
        self.pad = K // 2
        self.d_scale = 1.0 / float(max_disp_s4)
        cin = 3 + 1 + 2 * len(windows) + ch_geo
        self.body = nn.Sequential(
            CoordConv2d(cin, 64, h=h, w=w, deploy=deploy, kernel_size=3, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(64, 32, 3, padding=1), nn.ReLU(inplace=True))
        self.out = nn.Conv2d(32, 3, 3, padding=1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, normals_pre, disp_s4, geo_feat):
        g = F.conv2d(disp_s4, self.ramps, padding=self.pad)
        x = torch.cat([normals_pre, disp_s4 * self.d_scale, g, geo_feat], dim=1)
        return normals_pre + self.out(self.body(x))


# ─────────────────────────────────────────────────────────────────────
# SEG + YOLO HEADS
# ─────────────────────────────────────────────────────────────────────
class LRASPPHead(nn.Module):
    def __init__(self, low_ch, high_ch, num_classes, normals_ch=3, decoder=0, disp_input=False, max_disp_s4=48.0,
                 aspp=False):
        super().__init__()
        self.aspp = None
        if aspp:                                                                # [1.19]
            self.aspp = nn.ModuleList([nn.Sequential(
                nn.Conv2d(high_ch, 128, 3, padding=r, dilation=r, bias=False), nn.BatchNorm2d(128),
                nn.ReLU(inplace=True)) for r in (2, 4)])
            self.aspp_proj = nn.Conv2d(256, 128, 1)
            nn.init.zeros_(self.aspp_proj.weight)
            nn.init.zeros_(self.aspp_proj.bias)
        self.disp_input = bool(disp_input) and decoder > 0                  # [1.17]
        self.decoder = None
        if decoder > 0:
            k = 5
            x = torch.arange(k, dtype=torch.float32) - k // 2
            ramp = x[None, :].expand(k, k) / (k * (x * x).sum())          # Steigung je s4-Pixel
            self.register_buffer('disp_ramps', torch.stack([ramp, ramp.t()])[:, None], persistent=False)
            self.d_scale = 1.0 / float(max_disp_s4)
            cin = low_ch + 128 + normals_ch + (3 if self.disp_input else 0)
            self.decoder = nn.Sequential(
                nn.Conv2d(cin, decoder, 1, bias=False), nn.BatchNorm2d(decoder), nn.ReLU(inplace=True),
                nn.Conv2d(decoder, decoder, 3, padding=1, bias=False), nn.BatchNorm2d(decoder), nn.ReLU(inplace=True),
                nn.Conv2d(decoder, decoder, 3, padding=1, bias=False), nn.BatchNorm2d(decoder), nn.ReLU(inplace=True))
            self.decoder_out = nn.Conv2d(decoder, num_classes, 1)
            nn.init.zeros_(self.decoder_out.weight)
            nn.init.zeros_(self.decoder_out.bias)
        self.cbr_high    = nn.Sequential(nn.Conv2d(high_ch, 128, 1, bias=False), nn.BatchNorm2d(128), nn.ReLU(inplace=True))
        self.scale_high  = nn.Sequential(LearnablePool(high_ch, kernel_size=(30,40)),
                                          nn.Conv2d(high_ch, 128, 1, bias=False), nn.Sigmoid())
        self.low_feat_conv  = nn.Conv2d(low_ch,     num_classes, 1)
        self.low_norm_conv  = nn.Conv2d(normals_ch, num_classes, 1)
        self.high_classifier= nn.Conv2d(128,        num_classes, 1)
        self.mid_feat_conv  = nn.Conv2d(128,        num_classes, 3, padding=2, dilation=2)
        self.mid_norm_conv  = nn.Conv2d(normals_ch, num_classes, 3, padding=2, dilation=2)
        self.use_mid = True

    def forward(self, x_low, x_high, normals_s4=None, disp_s4=None):
        out    = self.cbr_high(x_high) * self.scale_high(x_high)
        if self.aspp is not None:                                               # [1.19]
            out = out + self.aspp_proj(torch.cat([b(x_high) for b in self.aspp], 1))
        out    = F.interpolate(out, scale_factor=4.0, mode='nearest', align_corners=None)
        norm   = normals_s4 if normals_s4 is not None else \
            torch.zeros(x_low.size(0), 3, x_low.size(2), x_low.size(3), device=x_low.device)
        result = self.low_feat_conv(x_low) + self.high_classifier(out) + self.low_norm_conv(norm)
        if self.use_mid:
            norm_mid = normals_s4 if normals_s4 is not None else \
                torch.zeros(out.size(0), 3, out.size(2), out.size(3), device=out.device)
            result = result + self.mid_feat_conv(out) + self.mid_norm_conv(norm_mid)
        if self.decoder is not None:                                            # [1.17]
            parts = [x_low, out, norm]
            if self.disp_input:
                d = disp_s4 if disp_s4 is not None else torch.zeros_like(x_low[:, :1])
                parts += [d * self.d_scale, F.conv2d(d, self.disp_ramps, padding=2)]
            result = result + self.decoder_out(self.decoder(torch.cat(parts, 1)))
        return result


class DecoupledHead(nn.Module):
    def __init__(self, ch_in, num_classes, h, w, deploy=False, width=128):
        super().__init__()
        
        self.coord_conv_cls = CoordConv2d(ch_in, width, h=h, w=w, deploy=deploy, kernel_size=3, padding=1)
        self.coord_conv_reg = CoordConv2d(ch_in, width, h=h, w=w, deploy=deploy, kernel_size=3, padding=1)
        
        # 🚨 PATCH V3.0: RepConv integriert die ReLU bereits intern!
        self.cls_convs = nn.Sequential(
            self.coord_conv_cls,
            nn.BatchNorm2d(width),
            nn.ReLU(inplace=True),
            RepConv(width, width) # ⬅️ RepConv statt DWSepConv
        )
        
        self.reg_convs = nn.Sequential(
            self.coord_conv_reg,
            nn.BatchNorm2d(width),
            nn.ReLU(inplace=True),
            RepConv(width, width) # ⬅️ RepConv statt DWSepConv
        )
        
        self.cls_pred = nn.Conv2d(width, num_classes, 1)
        self.reg_pred = nn.Conv2d(width, 4, 1)
        self.obj_pred = nn.Conv2d(width, 1, 1)
    def forward(self, x):
        cls_feat = self.cls_convs(x); reg_feat = self.reg_convs(x)
        return torch.cat([self.reg_pred(reg_feat), self.obj_pred(reg_feat), self.cls_pred(cls_feat)], dim=1)


class YOLOHead(nn.Module):
    def __init__(self, fpn_ch=FPN_CH, num_classes=41, deploy=False, width=128):
        super().__init__()
        self.head_s8  = DecoupledHead(fpn_ch, num_classes, h=60, w=80,  deploy=deploy, width=width)
        self.head_s16 = DecoupledHead(fpn_ch, num_classes, h=30, w=40,  deploy=deploy, width=width)
        self.head_s32 = DecoupledHead(fpn_ch, num_classes, h=15, w=20,  deploy=deploy, width=width)
    def forward(self, x_s8, x_s16, x_s32):
        return [self.head_s8(x_s8), self.head_s16(x_s16), self.head_s32(x_s32)]


# ─────────────────────────────────────────────────────────────────────
# FUSED HEXAPOD MODEL V5.0
# ─────────────────────────────────────────────────────────────────────
class FusedHexapodModel(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.deploy_mode = config.get('deploy', False)
        v5 = config.get('v5', V5_CONFIG)

        bb_name = v5.get('backbone', 'mnv2_140')                               # [1.12]
        pretrained = bool(v5.get('backbone_pretrained', False))
        if bb_name not in BACKBONES:
            raise ValueError(f"V5_CONFIG['backbone'] = {bb_name!r}, bekannt: {list(BACKBONES)}")
        if bb_name == 'mnv2_140':
            self.backbone = timm.create_model(BACKBONES[bb_name], pretrained=pretrained,
                                              features_only=True, out_indices=(1,2,3,4))
            # 3ch → 1ch grayscale stem
            old_conv = self.backbone.conv_stem
            new_conv = nn.Conv2d(1, old_conv.out_channels, kernel_size=old_conv.kernel_size,
                                 stride=old_conv.stride, padding=old_conv.padding, bias=False)
            with torch.no_grad():
                w = old_conv.weight.data
                new_conv.weight.data = w[:,0:1]*0.299 + w[:,1:2]*0.587 + w[:,2:3]*0.114
            self.backbone.conv_stem = new_conv
        else:                                                                   # [1.12] timm, Graueingang
            probe = timm.create_model(BACKBONES[bb_name], pretrained=False, features_only=True, in_chans=1)
            red = probe.feature_info.reduction()
            idx = tuple(red.index(st) for st in (4, 8, 16, 32))
            del probe
            self.backbone = timm.create_model(BACKBONES[bb_name], pretrained=pretrained, features_only=True,
                                              in_chans=1, out_indices=idx)
        self.backbone_name = bb_name
        force = bb_name != 'mnv2_140'
        ch_s4, ch_s8, ch_s16, ch_s32 = self.backbone.feature_info.channels()

        # Channel Aligner
        alignment = v5.get('channel_alignment', 'none')
        if alignment == 'moderate':
            self.aligner = ChannelAligner(ch_s4, ch_s8, ch_s16, ch_s32, 32, 64, 128, 256)
            ch_s4, ch_s8, ch_s16, ch_s32 = self.aligner.out_channels
        elif alignment == 'wide':
            self.aligner = ChannelAligner(ch_s4, ch_s8, ch_s16, ch_s32, 64, 128, 256, 512)
            ch_s4, ch_s8, ch_s16, ch_s32 = self.aligner.out_channels
        elif alignment == 'stereo_focused':
            self.aligner = ChannelAligner(ch_s4, ch_s8, ch_s16, ch_s32, 64, 128, 128, 256, force_conv=force)
            ch_s4, ch_s8, ch_s16, ch_s32 = self.aligner.out_channels
        else:
            self.aligner = None

        self.sppf = SPPF(c1=ch_s32, c2=ch_s32, k=5)

        disp_steps = int(v5.get('disp_steps') or config.get('internal_disp_steps', 24))   # [1.13]
        if v5.get('use_correlation_stereo', False) and v5.get('sliced_cost_volume', False):   # [1.1]
            self.stereo_head = CorrelationStereoHeadSliced(ch_s8, ch_s4, max_disp_s8=disp_steps,
                                                            deploy=self.deploy_mode,
                                                            use_hourglass=v5.get('cost_hourglass', False),
                                                            feat_norm_eps=v5.get('feat_norm_eps', 1e-4),
                                                            conf_gate=v5.get('conf_gate', True),
                                                            gwc_groups=v5.get('gwc_groups', 0),   # [1.13]
                                                            hourglass_levels=v5.get('hourglass_levels', 1))
            ref = self.stereo_head.stereo_refine_s4                            # [1.11]
            ref.bilinear_deploy = bool(v5.get('refine_bilinear', False))
            if v5.get('convex_up_s4', False):
                ref.convex = ConvexUpsampleS4(16)
        elif v5.get('use_correlation_stereo', False):
            self.stereo_head = CorrelationStereoHead(ch_s8, ch_s4, max_disp_s8=disp_steps,
                                                      deploy=self.deploy_mode)
        else:
            self.stereo_head = HierarchicalStereoHead(ch_s8, ch_s4, max_disp_s8=disp_steps,
                                                      deploy=self.deploy_mode)

        self.grad_right = bool(v5.get('grad_right', False))                 # [1.7]
        self.convex_up = ConvexUpsample(ch_s4) if v5.get('convex_up', False) else None   # [1.8]
        self.last_disp_s4 = None
        self.normals_head = NormalsHead(ch_s4, ch_s8, deploy=self.deploy_mode,
                                        raw=v5.get('normals_raw', False))   # [1.14]
        self.normals_refine = NormalsDispRefine(max_disp_s4=2.0 * disp_steps, deploy=self.deploy_mode) \
            if v5.get('normals_post_disp', False) else None                  # [1.16]
        self.last_normals_pre = None
        self.seg_head     = LRASPPHead(ch_s4, ch_s16, config['num_seg_classes'], normals_ch=3,
                                       decoder=int(v5.get('seg_decoder', 0) or 0),               # [1.17]
                                       disp_input=bool(v5.get('seg_disp_input', False)),
                                       max_disp_s4=2.0 * disp_steps,
                                       aspp=bool(v5.get('seg_aspp', False)))                     # [1.19]
        fpn_ch = int(v5.get('fpn_ch') or FPN_CH)                                # [1.18]
        self.fpn_neck     = LightFPNNeck(ch_s8, ch_s16, ch_s32, fpn_ch=fpn_ch)
        self.geo_stem     = GeometryStem(in_ch=ch_s4, out_ch=32)
        self.yolo_head    = YOLOHead(fpn_ch=fpn_ch, num_classes=config['num_det_classes'],
                                     deploy=self.deploy_mode, width=int(v5.get('yolo_width') or 128))

        print(f'  Backbone channels (post-align): s4={ch_s4}, s8={ch_s8}, s16={ch_s16}, s32={ch_s32}')
        print(f'  Total params: {sum(p.numel() for p in self.parameters()):,}')

    def forward(self, x_left, x_right, use_normals_for_stereo=False):
        features_l = self.backbone(x_left)
        if self.aligner: features_l = self.aligner(features_l)

        geo_feat_l  = self.geo_stem(features_l[0])
        normals_s4  = self.normals_head(features_l[0], features_l[1], x_left, geo_features=geo_feat_l)

        if x_right is not None:
            ctx = contextlib.nullcontext() if (self.grad_right and self.training) else torch.no_grad()   # [1.7]
            with ctx:
                features_r = self.backbone(x_right)
                if self.aligner: features_r = self.aligner(features_r)
                geo_feat_r = self.geo_stem(features_r[0])
            normals_for_stereo = normals_s4 if self.deploy_mode else \
                (normals_s4.detach() if use_normals_for_stereo else None)
            disp_s4, disp_s8 = self.stereo_head(
                features_l[1], features_r[1], features_l[0], x_left,
                normals_s4=normals_for_stereo,
                geo_features_l=geo_feat_l, geo_features_r=geo_feat_r)
            if self.normals_refine is not None:                                 # [1.16] nach dem Stereo
                self.last_normals_pre = normals_s4
                d_in = disp_s4 if self.deploy_mode else disp_s4.detach()
                normals_s4 = self.normals_refine(normals_s4, d_in, geo_feat_l)
            if self.convex_up is not None:                                      # [1.8]
                self.last_disp_s4 = disp_s4
                disp_s4 = self.convex_up(disp_s4, features_l[0])                # Vollbild, Vollbild-px
        else:
            disp_s4, disp_s8 = None, None

        normals_for_others = normals_s4 if self.deploy_mode else \
            (normals_s4.detach() if use_normals_for_stereo else None)
        d_seg = None                                                            # [1.17]
        if self.seg_head.disp_input and disp_s4 is not None:
            d_seg = self.last_disp_s4 if self.convex_up is not None else disp_s4
            d_seg = d_seg if self.deploy_mode else d_seg.detach()
        seg = self.seg_head(features_l[0], features_l[2], normals_s4=normals_for_others, disp_s4=d_seg)

        f_s32_sppf = self.sppf(features_l[3])
        fpn_s8, fpn_s16, fpn_s32 = self.fpn_neck(features_l[1], features_l[2], f_s32_sppf)
        yolo_s8, yolo_s16, yolo_s32 = self.yolo_head(fpn_s8, fpn_s16, fpn_s32)

        return disp_s4, seg, disp_s8, normals_s4, yolo_s8, yolo_s16, yolo_s32


print('✅ V5.0 Architektur geladen')

# =====================================================================
# SWA / FOLDING / DEPLOY-FLAGS (Notebook Zelle 5)
# =====================================================================
# =====================================================================
# HILFSFUNKTIONEN
# =====================================================================

def compute_swa_state_dict(checkpoint_paths):
    """
    Lädt alle Checkpoints und berechnet das gleichgewichtete Mittel
    aller floating-point Parameter. Integer-Tensoren (z.B. running_step)
    werden per Floor-Division gemittelt.
    """
    assert checkpoint_paths, 'Keine Checkpoints übergeben!'
    n = len(checkpoint_paths)
    swa_sd = None

    for i, path in enumerate(checkpoint_paths):
        if not os.path.exists(path):
            raise FileNotFoundError(f'Checkpoint nicht gefunden: {path}')
        print(f'  [{i+1}/{n}] Lade: {os.path.basename(path)}')
        ckpt = torch.load(path, map_location='cpu', weights_only=False)
        # Unterstütze unterschiedliche Checkpoint-Formate
        sd = ckpt.get('model_state_dict', ckpt.get('model_state', ckpt))

        if swa_sd is None:
            swa_sd = {k: v.clone().float() if v.is_floating_point() else v.clone()
                      for k, v in sd.items()}
        else:
            for k in swa_sd:
                if k in sd:
                    if swa_sd[k].is_floating_point():
                        swa_sd[k] += sd[k].float()
                    else:
                        swa_sd[k] += sd[k]

    # Durchschnitt bilden
    for k in swa_sd:
        if swa_sd[k].is_floating_point():
            swa_sd[k] /= n
        else:
            swa_sd[k] = torch.div(swa_sd[k], n, rounding_mode='floor')

    return swa_sd

'''
def fold_repconv(model):
    """Ruft switch_to_deploy() auf allen RepConv-Layern auf."""
    count = 0
    for name, m in model.named_modules():
        if isinstance(m, RepConv) and not m.deploy:
            m.switch_to_deploy()
            count += 1
    return count

'''
def fold_repconv(model):
    fold_modules = {'fpn_neck'}  # Nur FPN falten
    skip_modules = {'yolo_head'}  # YOLO nicht falten
    fold_count = 0
    for name, m in model.named_modules():
        if isinstance(m, RepConv) and not m.deploy:
            if any(fm in name for fm in fold_modules):
                m.switch_to_deploy()
                fold_count += 1
                print(f"  ✅ Gefaltet: {name}")
            elif any(sm in name for sm in skip_modules):
                print(f"  ⏭️  Übersprungen: {name}")
            else:
                m.switch_to_deploy()
                fold_count += 1
                print(f"  ✅ Gefaltet: {name} (default)")
    return fold_count

'''
def enable_deploy_flags(model):
    """Setzt alle .deploy- und .deploy_mode-Flags auf True."""
    if hasattr(model, 'deploy_mode'):
        model.deploy_mode = True
    for m in model.modules():
        if hasattr(m, 'deploy'):
            m.deploy = True
'''
def enable_deploy_flags(model):
    """Setzt alle .deploy- und .deploy_mode-Flags auf True (schützt aber RepConvs)."""
    if hasattr(model, 'deploy_mode'):
        model.deploy_mode = True
        
    for m in model.modules():
        # deploy_mode setzen (z.B. für SPPF oder CoordConv)
        if hasattr(m, 'deploy_mode'):
            m.deploy_mode = True
            
        # deploy setzen, ABER RepConv ignorieren!
        if hasattr(m, 'deploy'):
            # RepConv verwaltet sein Flag selbst. Wir fassen es hier nicht an!
            if type(m).__name__ != 'RepConv':
                m.deploy = True
            else:
                print(f"  ✅ Deploy-flag skipped for {m}")

def load_state_smart(model, state_dict):
    """
    Lädt state_dict mit shape-gefiltertem strict=False.
    Überspringt Keys, die fehlen oder eine andere Shape haben.
    CoordConv-Koordinatenbuffer ('y_coords', 'x_coords') werden
    bewusst ausgelassen (werden beim Modell-Init neu berechnet).
    """
    model_sd = model.state_dict()
    filtered = {}
    skipped_shape, skipped_missing = [], []

    for k, v in state_dict.items():
        if k not in model_sd:
            skipped_missing.append(k)
            continue
        if v.shape != model_sd[k].shape:
            skipped_shape.append(f'{k}: {v.shape} vs {model_sd[k].shape}')
            continue
        filtered[k] = v

    missing_after, unexpected = model.load_state_dict(filtered, strict=False)
    # Koordinatenbuffer sind nicht im state_dict → ignorieren
    real_missing = [k for k in missing_after
                    if 'y_coords' not in k and 'x_coords' not in k
                    and 'disp_reg' not in k]

    print(f'  Geladene Keys:         {len(filtered)}')
    if skipped_shape:   print(f'  ⚠️  Shape-Mismatch:    {len(skipped_shape)}  →  {skipped_shape[:3]}')
    if skipped_missing: print(f'  ⚠️  Nicht im Modell:   {len(skipped_missing)} →  {skipped_missing[:3]}')
    if real_missing:    print(f'  ⚠️  Fehlende Keys:     {len(real_missing)}    →  {real_missing[:3]}')

# =====================================================================
# WRAPPER FÜR DEN 3-HEF-SPLIT (Notebook Zelle 7)
# =====================================================================
class BackboneWrapper(nn.Module):
    """
    HEF A — Backbone
    Input:  gray_img [1, 1, 480, 640]
    Output: f_s4, f_s8, f_s16, f_s32
    """
    def __init__(self, m):
        super().__init__()
        self.backbone = m.backbone
        self.aligner  = m.aligner   # None wenn kein Alignment

    def forward(self, gray_img):
        f = self.backbone(gray_img)
        if self.aligner:
            f = self.aligner(f)
        return f[0], f[1], f[2], f[3]


class GeometryWrapper(nn.Module):
    def __init__(self, m, clamp_normals=False):
        super().__init__()
        self.clamp_normals = clamp_normals                                      # [1.10]
        self.geo_stem = m.geo_stem
        self.normals_head = m.normals_head
        self.stereo_head = m.stereo_head
        self.convex_up = getattr(m, 'convex_up', None)                          # [1.8]
        self.normals_refine = getattr(m, 'normals_refine', None)                # [1.16]

    def forward(self, f_s4_l, f_s8_l, f_s4_r, f_s8_r):
        geo_feat_l = self.geo_stem(f_s4_l)
        geo_feat_r = self.geo_stem(f_s4_r)
        normals_s4 = self.normals_head(f_s4_l, f_s8_l, None, geo_features=geo_feat_l)
        if self.clamp_normals:                                                  # [1.10] vor beiden Verwendungen
            normals_s4 = torch.clamp(normals_s4, -1.0, 1.0)
        disp_s4, disp_s8 = self.stereo_head(
            f_s8_l, f_s8_r, f_s4_l, None,
            normals_s4=normals_s4,
            geo_features_l=geo_feat_l, geo_features_r=geo_feat_r)
        if self.normals_refine is not None:                                     # [1.16] Ausgang = 2. Stufe
            normals_s4 = self.normals_refine(normals_s4, disp_s4, geo_feat_l)
        if self.convex_up is not None:                                          # [1.8] 4. Ausgang disp_full
            return disp_s4, normals_s4, disp_s8, self.convex_up(disp_s4, f_s4_l)
        return disp_s4, normals_s4, disp_s8


class DetectionWrapper(nn.Module):
    def __init__(self, m, split=False):
        super().__init__()
        self.sppf = m.sppf
        self.fpn_neck = m.fpn_neck
        self.seg_head = m.seg_head
        self.yolo_head = m.yolo_head
        self.split = split                                              # [1.6]

    @staticmethod
    def _split_head(h, x):
        """[1.6] DecoupledHead.forward ohne das abschließende Concat."""
        cls_feat = h.cls_convs(x)
        reg_feat = h.reg_convs(x)
        return h.reg_pred(reg_feat), h.obj_pred(reg_feat), h.cls_pred(cls_feat)

    def forward(self, f_s4_l, f_s8_l, f_s16_l, f_s32_l, normals_s4, disp_s4=None):
        seg = self.seg_head(f_s4_l, f_s16_l, normals_s4=normals_s4, disp_s4=disp_s4)   # [1.17]
        f_s32_sppf = self.sppf(f_s32_l)
        fpn_s8, fpn_s16, fpn_s32 = self.fpn_neck(f_s8_l, f_s16_l, f_s32_sppf)
        if self.split:
            y = self.yolo_head
            return (seg, *self._split_head(y.head_s8, fpn_s8), *self._split_head(y.head_s16, fpn_s16),
                    *self._split_head(y.head_s32, fpn_s32))
        yolo_s8, yolo_s16, yolo_s32 = self.yolo_head(fpn_s8, fpn_s16, fpn_s32)
        return seg, yolo_s8, yolo_s16, yolo_s32
