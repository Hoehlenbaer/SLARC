"""
cost_hourglass.py — 2D-Hourglass zur Aggregation des Stereo-Kostenvolumens (s8, 24 Disparitätsstufen)

Version 1.4 (07.12.2026)          Gemeinsam für Training (FusedHexapodModel_V5_2-Phase-1.py) und Deploy
                                  (fused_hexapod_v5.py) – Änderungen nur hier, beide importieren diese Datei.
    1.1: Schalter zum Eingrenzen des map::at im DFC (Compile-Test 07.12.2026: hg_factored scheitert, ohne
         Hourglass nicht): levels (1 = nur s16, 2 = s16 + s32), up ('nearest' | 'deconv' = ConvTranspose 2×2),
         guide_ch = 0 ohne Führung. Standard unverändert (2, 'nearest', 16) – gleiche Gewichtsnamen wie 1.0.
    1.2: Eingrenzung 07.12.2026: die s32-Stufe löst im DFC 3.33.1 map::at aus (auch ohne Führung, auch mit
         ConvTranspose); levels=1 kompiliert. Neu: dil16 = Dilatationen zusätzlicher 3×3-Convs auf s16
         (z. B. (2, 4)), um das Sichtfeld ohne s32 zu vergrößern. Gemessen (Gradient eines Mittelpixels, eval):
         Standard mit s32 29 s8-Zellen ≈ 232 px, levels=1 13 ≈ 104 px, levels=1 + dil16=(2,4) 37 ≈ 296 px.
    1.3: hg1d (dilatiert, Residual-Add auf s16) scheitert ebenfalls an map::at, obwohl dilatierte Convs sonst
         im Modell kompilieren. Gemeinsam ist allen Fehlschlägen eine elementweise Addition auf s16. Schalter
         zum Prüfen: res16=False (dilatierte Blöcke ohne Residual), skip16='cat' (Skip auf s16 als Concat +
         1×1-Conv statt Add). Standard unverändert.
    1.4: Ergebnis Compile-Test 07.12.2026 (DFC 3.33.1): jede Verzweigung auf s16, die wieder zusammenläuft (Add
         oder Concat), löst map::at aus; auf s8 nicht. Kompilierbar: levels=1, dil16=(2,4), res16=False.
         **Das ist jetzt die Voreinstellung** (Sichtfeld 296 px, 109 k Parameter). Das ursprüngliche Hourglass mit
         s32 (nie trainiert) bleibt über levels=2, dil16=(), res16=True erreichbar. Die Dilatationen stehen nicht
         in den Gewichten – Training und Deploy müssen dieselben Parameter nutzen, daher feste Voreinstellung.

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


def _cbr_dil(cin, cout, d):
    return nn.Sequential(nn.Conv2d(cin, cout, 3, padding=d, dilation=d, bias=False),
                         nn.BatchNorm2d(cout), nn.ReLU(inplace=True))


class CostHourglass(nn.Module):
    def __init__(self, max_disp=24, guide_ch=16, c0=32, c1=48, c2=64, levels=1, up='nearest', dil16=(2, 4),
                 res16=False, skip16='add'):
        super().__init__()
        assert levels in (1, 2) and up in ('nearest', 'deconv')
        self.guide_ch = guide_ch
        self.levels = levels
        self.enc0 = _cbr(max_disp + guide_ch, c0)
        self.enc1 = nn.Sequential(_cbr(c0, c1, stride=2), _cbr(c1, c1))
        # [1.2] Kontext auf s16 über Dilatation statt s32-Stufe (Residual je Block)
        self.ctx16 = nn.ModuleList(_cbr_dil(c1, c1, d) for d in dil16) if dil16 else None
        self.res16 = res16                                # [1.3]
        assert skip16 in ('add', 'cat')
        self.skip16 = skip16
        if levels == 2 and skip16 == 'cat':
            self.fuse16 = nn.Sequential(nn.Conv2d(2 * c1, c1, 1, bias=False), nn.BatchNorm2d(c1),
                                        nn.ReLU(inplace=True))
        if levels == 2:
            self.enc2 = nn.Sequential(_cbr(c1, c2, stride=2), _cbr(c2, c2))
            self.dec1 = _cbr(c2, c1)
        self.dec0 = _cbr(c1, c0)
        if up == 'nearest':
            self.up = nn.Upsample(scale_factor=2, mode='nearest')
            self.up1 = self.up0 = self.up
        else:                                             # [1.1] gelerntes Hochskalieren statt Resize
            self.up1 = nn.ConvTranspose2d(c2, c2, 2, stride=2) if levels == 2 else None
            self.up0 = nn.ConvTranspose2d(c1, c1, 2, stride=2)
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
        if self.ctx16 is not None:
            for blk in self.ctx16:
                x1 = x1 + blk(x1) if self.res16 else blk(x1)
        y1 = x1
        if self.levels == 2:
            x2 = self.enc2(x1)
            d1 = self.dec1(self.up1(x2))
            y1 = self.fuse16(torch.cat([d1, x1], dim=1)) if self.skip16 == 'cat' else d1 + x1
        y0 = self.dec0(self.up0(y1)) + x0
        return vol + self.out(y0)
