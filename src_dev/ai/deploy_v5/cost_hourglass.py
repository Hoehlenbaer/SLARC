"""
cost_hourglass.py — 2D-Hourglass zur Aggregation des Stereo-Kostenvolumens (s8, 24 Disparitätsstufen)

Version 1.0 (06.12.2026)          Gemeinsam für Training (FusedHexapodModel_V5_2-Phase-1.py) und Deploy
                                  (fused_hexapod_v5.py) – Änderungen nur hier, beide importieren diese Datei.

Zweck: post_corr sieht nur 5×5 Zellen auf s8 (≈ 40 px im Vollbild). In texturarmen Flächen (Boden, weiße
Stufen) gibt es dort nichts zu matchen. Das Hourglass trägt Information über große Bereiche (s32: eine 3×3-Conv
≈ 100 px), ähnlich wie SGM entlang von Pfaden, aber gelernt. Kantenbewusst über die Merkmale des linken Bildes
(feat_l_s8, 16 Kanäle), damit an Stufenkanten nicht über die Kante geglättet wird.

Aufbau (Disparität als Kanäle, nur Hailo-taugliche Bausteine: Conv 3×3, Stride 2, BN, ReLU, Nearest-Upsample, Add):
    s8  60×80 : cat[vol(24), guide(16)] → 32
    s16 30×40 : Stride 2 → 48, 3×3 → 48
    s32 15×20 : Stride 2 → 64, 3×3 → 64
    zurück    : ↑2 → 48 (+ s16), ↑2 → 32 (+ s8), 3×3 → 24
    Ausgang   : vol + delta (Residual). Die letzte Conv startet mit Null → am Anfang exakt neutral,
                ein vorhandener Stand (Lauf B) bleibt beim Einbau unverändert.
Parameter ≈ 160 k. BN wird vom DFC in die Convs gefaltet.

Einbau im Stereo-Head (CorrelationStereoHeadSliced), zwischen cv_reduction und post_corr:
    self.cost_hourglass = CostHourglass(max_disp_s8, guide_ch=16) if use_hourglass else None
    ...
    corr = self.cv_reduction(reduced)
    if self.cost_hourglass is not None:
        corr = self.cost_hourglass(corr, feat_l_s8)        # feat_l_s8 vor der L2-Normierung
"""

import torch
import torch.nn as nn


def _cbr(cin, cout, stride=1):
    return nn.Sequential(nn.Conv2d(cin, cout, 3, stride=stride, padding=1, bias=False),
                         nn.BatchNorm2d(cout), nn.ReLU(inplace=True))


class CostHourglass(nn.Module):
    def __init__(self, max_disp=24, guide_ch=16, c0=32, c1=48, c2=64):
        super().__init__()
        self.guide_ch = guide_ch
        self.enc0 = _cbr(max_disp + guide_ch, c0)
        self.enc1 = nn.Sequential(_cbr(c0, c1, stride=2), _cbr(c1, c1))
        self.enc2 = nn.Sequential(_cbr(c1, c2, stride=2), _cbr(c2, c2))
        self.up = nn.Upsample(scale_factor=2, mode='nearest')
        self.dec1 = _cbr(c2, c1)
        self.dec0 = _cbr(c1, c0)
        self.out = nn.Conv2d(c0, max_disp, 3, padding=1, bias=True)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, vol, guide=None):
        if self.guide_ch:
            if guide is None:
                guide = vol.new_zeros(vol.shape[0], self.guide_ch, vol.shape[2], vol.shape[3])
            x0 = self.enc0(torch.cat([vol, guide], dim=1))
        else:
            x0 = self.enc0(vol)
        x1 = self.enc1(x0)
        x2 = self.enc2(x1)
        y1 = self.dec1(self.up(x2)) + x1
        y0 = self.dec0(self.up(y1)) + x0
        return vol + self.out(y0)
