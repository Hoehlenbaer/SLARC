"""
compile_test_geometry.py — Was kostet eine Änderung am Stereo-Head auf dem Hailo? (vor jedem Training)

Version 1.21 (18.12.2026)
    1.21: Bei gescheitertem Lauf (keine gebauten Kontexte, Zeile „FEHLER:“) keine Kontextzahl mehr raten –
          vorher fing die Ersatzregel beliebige Zahlen vor „contexts“ (dw_fpn128: „82“).
    1.20: Kontexte aus dem Log jetzt aus den Zeilen „Compiling kernels of …_context_N“ (wirklich gebaute
          Kontexte). Vorher zählte die letzte Zeile „valid partition to N contexts“ – der DFC probiert nach
          der Lösung noch Aufteilungen bei 90/80/70/60 % Auslastung und meldet dabei 2 Kontexte, die nicht
          gebaut werden (seg_dec64_disp 18.12.2026: Log 2, parse-hef 1).
    1.19: Normalen nach dem Stereo (fused_hexapod_v5 1.16 normals_post_disp, NormalsDispRefine) auf der Basis
          cv_combo8_c90 (= Form von v54: normals_raw, Korrelationsvolumen 8 Gruppen, Hourglass 2 Ebenen,
          convex_up_s4, 16 Bit cv_reduction.1; 2 Kontexte, 85,4 FPS):
          nd_combo8_c90  + zweite Normalen-Stufe, Control 0,9
          nd_combo8_c85  dasselbe mit Control 0,85 (falls der Resolver bei 0,9 hängt)
    1.18: cv_nraw_gwc8 lief mit Control 1,0 in den Timeout (Resolver, 1 h je Kontext), obwohl cv_nraw und
          cv_gwc8 einzeln kompilieren. Gleiche Netze mit weniger Druck auf die Steuerlast:
          cv_nraw_gwc8_c95, cv_nraw_gwc8_c90
    1.17: cv_combo4 scheiterte (Mapping-Timeout nach 1 h 26 min, „Resolver didn't find possible solution“);
          cv_d32 an „Validator failed on node: concat9 with Agent infeasible“. Paare und lockere Steuerlast:
          cv_nraw_gwc8   normals_raw + Korrelationsvolumen 8 Gruppen (ohne Hourglass-Ebene 2)
          cv_nraw_hg2    normals_raw + Hourglass 2 Ebenen
          cv_combo8_c90  cv_combo8 mit Control 0,9 (mehr Spielraum für den Resolver)
    1.16: Kombinationen nach Compile-Test 1.14/1.15 (15.12.2026, Pi hailortcli benchmark, Geometry allein, alle
          2 Kontexte): cx2_ref 80,6 FPS; cv_nraw 89,9 (6665 kB); cv_gwc4 73,2 (7930 kB); cv_gwc8 72,5 (8603 kB);
          cv_hg2 76,4 (7222 kB, kein map::at mehr); cv_d32 und cv_d32_gwc4 Compile fehlgeschlagen.
          cv_combo4   normals_raw + Korrelationsvolumen 4 Gruppen + Hourglass 2 Ebenen
          cv_combo8   normals_raw + Korrelationsvolumen 8 Gruppen + Hourglass 2 Ebenen
    1.15: cv_nraw – Basis + Normalen ungenormt (fused_hexapod_v5 1.14): wie viel Steuerlast spart das?
    1.14: Kostenvolumen ausbauen im Rahmen von zwei Kontexten (Entscheidung Marco 14.12.2026: convex_up_s4
          bleibt, 16 Bit auf cv_reduction.1, zwei Kontexte akzeptiert; Ziel maximale Stereo-Qualität).
          Basis = cx2_a16_100 (2 Kontexte, 6851 kB, Pi-Pipeline 51,2 ms). fused_hexapod_v5 1.13.
          cv_d32      32 statt 24 Disparitätsstufen (bis 256 px)
          cv_gwc4     + Korrelationsvolumen, 4 Gruppen (GwcNet-Art), 96 + 96 Kanäle in cv_reduction
          cv_gwc8     + Korrelationsvolumen, 8 Gruppen (96 + 192)
          cv_hg2      Hourglass mit zweiter Ebene (s32), früher map::at (factored) – mit shiftconv neu prüfen
          cv_d32_gwc4 Kombination
    1.13: 16 Bit für cv_reduction.1 (step3 1.12, über den ONNX-Namen) ohne/mit convex_up_s4 – passt die
          Geometry dann noch in einen Kontext? Echter Compile px_mnv2 (convex_up_s4 + 16 Bit, Control 1,0) ergab
          2 Kontexte (14.12.2026).
          cx_s_a16_95    cx_s (ohne convex_up_s4) + 16 Bit, Control 0,95
          cx_s_a16_100   dasselbe mit Control 1,0
          cx2_a16_100    cx2 (mit convex_up_s4) + 16 Bit, Control 1,0 – Gegenprobe zum echten Compile
    1.12: Kanten auf s4 (Basis cx_shift_ctrl90 = V5.3S-Form mit convex_up):
          cx_s           Referenz (= cx_shift_ctrl90)
          cx_bil         Refiner im Export bilinear statt nearest (wie im Training)
          cx2            zweites konvexes Hochskalieren s8 → s4 vor der Refiner-Korrektur (convex_up_s4)
          cx2_ctrl95     cx2 mit Control 0,95
    1.11: Steuerlast senken (Control-Utilization war begrenzend, Compute 8–49 %). Varianten mit dem echten
          Modellkopf convex_up (fused_hexapod_v5 1.8 = Form, die trainiert wird), Grundlage hgdef_factored:
          cx_ref            wie trainiert (factored, Control 0,7) – entspricht up_convex_full
          cx_ctrl80/90      resources_param max_control_utilization 0,8 / 0,9
          cx_shift          impl 'shiftconv': 23 Verschiebungen (Pad+Slice) als eine Conv 1×24
          cx_shift_same     impl 'shiftconv_same': Conv 1×47 mit symmetrischem Padding (ohne Pad-Schicht)
          cx_shift_ctrl90   shiftconv + Control 0,9
          Ausgänge: disp_s4, normals_s4, disp_s8, disp_full.
    1.10: compile.log war leer: die hailo-Logger entstehen erst mit ClientRunner (vorher nicht gefunden) und
          schreiben über eigene Handler, an redirect_stdout vorbei. Jetzt Logger nach dem Anlegen des Runners
          erneut einsammeln, und compile.log enthält zusätzlich hailo_sdk.core.log dieses Laufs; Kontexte
          werden auch daraus gelesen.
    1.9: Varianten für schärfere Kanten (Hochskalieren der Disparität s4 → s1), alle auf hgdef_factored:
         up_cpu           + Gewichtskopf (144 Kanäle auf s4) als Ausgang 'up_mask', Softmax/Summe/Shuffle auf dem Pi
         up_convex_s4     konvex vollständig in der HEF, Softmax je 9 Kanäle in 16 Teilsträngen, Ausgang
                          'disp_up16' (16 Kanäle auf s4, Pixel-Shuffle auf dem Pi = nur Umordnen)
         up_convex_full   konvex in der HEF über DepthToSpace: eine Softmax über 9 Kanäle auf 480×640,
                          Ausgang 'disp_full' (1×480×640)
         up_refine        ohne Softmax: zusätzlicher Eingang 'img_l' (Graubild 480×640), Verfeinerung mit
                          Kantenführung auf s2 (StereoNet-Art), Ausgang 'disp_s2' (240×320)
         Eingänge/Ausgänge je Variante; zusätzliche Eingänge werden mit Zufall kalibriert.
    1.8: Varianten mit expliziten Parametern (Voreinstellung des Hourglass geändert); hgdef_factored = Voreinstellung.
    1.7: Varianten hg1d_nores_factored, hg_cat_factored (ohne Add auf s16).
    1.6: Variante hg1d_factored (levels=1, dilatierte Convs d=2,4 auf s16).
    1.5: andere Eingangsreihenfolge des DFC (z. B. mit ConvTranspose) nur melden, nicht abbrechen.
    1.4: Varianten hg1_factored (nur s16), hg_noguide_factored (ohne Führung), hg_deconv_factored (ConvTranspose
         statt Resize) zum Eingrenzen des map::at.
    1.3: Geometry-Einstellungen über Schritt 3 1.3 (quantizer_split_v5-2.py).
    1.1: Compiler-Level wie Schritt 3 1.1 (DFC-Voreinstellung), Schalter --compiler-level. Mit max hing die
         Aufteilungssuche schon bei base_slices > 1,5 h. [1.2: Standard wieder wie Schritt 3 = max, wie V5.2] Kontexte aus dem Log nur als Hinweis („Log“), verbindlich
         ist hailortcli parse-hef auf dem Pi (V5.2-Detection: Log 3, HEF 1).
    1.2: Variante a_v52 = Stereo-Head von Lauf A (V5.2, eine Conv 768→96) als Referenz: kompiliert der heutige
         Ablauf den Graphen, der im Mai 3 Kontexte ergab? Je Variante eigene Kopie des DFC-Logs (hailo_sdk.core.log).

Baut die Geometry-HEF mit Zufallsgewichten in mehreren Varianten und vergleicht Kontexte, Größe und (auf dem Pi)
Latenz. Gewichte und Kalibrierdaten sind Zufall – die Ausgaben sind wertlos, aber Struktur, Kontexte und
Laufzeit hängen nur vom Graphen ab.

Varianten (Stereo-Head sliced = Lauf B):
    base_slices     wie heute (Rechenweg des Trainings)
    base_factored   gleiche Rechnung, kleinerer Graph (step1 --stereo-impl factored)
    hg_slices       + Hourglass (cost_hourglass.py)
    hg_factored     + Hourglass, factored

Teil 1, Export (WSL, conda activate stereo_wsl):
    python compile_test_geometry.py export --out ~/slarc_models/compile_test
Teil 2, Compile (WSL, conda activate hailo8_dfc) – gleiche .alls wie Schritt 3, optimization_level 0,
Compiler wie Schritt 3 (Geometry Level 1 + context_switch + resources_param 0.7, aus quantizer_split_v5-2.py);
--compiler-level zum Vergleich:
    python compile_test_geometry.py compile --out ~/slarc_models/compile_test
    → je Variante <var>/geometry.hef, <var>/compile.log; Tabelle mit Kontexten (aus dem Compile-Log gelesen)
[1.12] Kanten auf s4 (Vergleich gegen cx_s = heutige V5.3S-Form):
    python compile_test_geometry.py export  --out ~/slarc_models/compile_test_cx2 --variants cx_s cx_bil cx2 cx2_ctrl95
    python compile_test_geometry.py compile --out ~/slarc_models/compile_test_cx2 --variants cx_s cx_bil cx2 cx2_ctrl95
[1.11] Steuerlast (Vergleich gegen up_convex_full, bereits erfolgreich kompiliert):
    python compile_test_geometry.py export  --out ~/slarc_models/compile_test_ctrl --variants up_convex_full cx_ref cx_ctrl80 cx_ctrl90 cx_shift cx_shift_same cx_shift_ctrl90
    python compile_test_geometry.py compile --out ~/slarc_models/compile_test_ctrl --variants up_convex_full cx_ref cx_ctrl80 cx_ctrl90 cx_shift cx_shift_same cx_shift_ctrl90
[1.9] Hochskalier-Varianten (Vergleich gegen hgdef_factored = heutiger Stand):
    python compile_test_geometry.py export  --out ~/slarc_models/compile_test_up --variants hgdef_factored up_cpu up_convex_s4 up_convex_full up_refine
    python compile_test_geometry.py compile --out ~/slarc_models/compile_test_up --variants hgdef_factored up_cpu up_convex_s4 up_convex_full up_refine
Teil 3, Latenz (Pi, venv ai):
    for v in base_slices base_factored hg_slices hg_factored; do echo "== $v"; hailortcli parse-hef $v/geometry.hef | grep "Network group"; hailortcli benchmark --time-to-run 15 $v/geometry.hef; done

Hinweis: Die Kontextzahl aus dem DFC-Log (Muster „N contexts“) ist nur ein Hinweis – sie kann von der fertigen HEF
abweichen. Verbindlich: hailortcli parse-hef (Teil 3). Das vollständige Log liegt neben der HEF.
"""

import argparse
import contextlib
import io
import json
import logging
import os
import re
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, '..'))

VARIANTS = {
    'a_v52':         dict(hourglass=False, impl='slices', sliced=False),   # Referenz Lauf A / V5.2
    'base_slices':   dict(hourglass=False, impl='slices'),
    'base_factored': dict(hourglass=False, impl='factored'),
    # Original-Hourglass mit s32 (bis cost_hourglass 1.3 Voreinstellung) – scheitert an map::at
    'hg_slices':     dict(hourglass=True, impl='slices', hg=dict(levels=2, dil16=(), res16=True)),
    'hg_factored':   dict(hourglass=True, impl='factored', hg=dict(levels=2, dil16=(), res16=True)),
    # [1.4] Eingrenzen des map::at (hg_factored scheitert 07.12.2026, ohne Hourglass nicht)
    'hg1_factored':      dict(hourglass=True, impl='factored', hg=dict(levels=1, dil16=())),
    'hg_noguide_factored': dict(hourglass=True, impl='factored', hg=dict(levels=2, dil16=(), res16=True, guide_ch=0)),
    'hg_deconv_factored':  dict(hourglass=True, impl='factored', hg=dict(levels=2, dil16=(), res16=True, up='deconv')),
    # [1.6] ohne s32 (löst map::at aus), Sichtfeld über Dilatation auf s16
    'hg1d_factored':       dict(hourglass=True, impl='factored', hg=dict(levels=1, dil16=(2, 4), res16=True)),
    # [1.7] Vermutung: Add auf s16 löst map::at aus
    'hg1d_nores_factored': dict(hourglass=True, impl='factored', hg=dict(levels=1, dil16=(2, 4), res16=False)),
    'hg_cat_factored':     dict(hourglass=True, impl='factored', hg=dict(levels=2, dil16=(), res16=True, skip16='cat')),
    # [1.8] Voreinstellung cost_hourglass 1.4 (= hg1d_nores) – das, was Training und Deploy bauen
    'hgdef_factored':      dict(hourglass=True, impl='factored'),
    # [1.9] Hochskalieren mit Kantenführung (Grundlage hgdef_factored)
    'up_cpu':          dict(hourglass=True, impl='factored', up='cpu'),
    'up_convex_s4':    dict(hourglass=True, impl='factored', up='convex_s4'),
    'up_convex_full':  dict(hourglass=True, impl='factored', up='convex_full'),
    'up_refine':       dict(hourglass=True, impl='factored', up='refine'),
    # [1.11] echter convex_up-Kopf, Steuerlast
    'cx_ref':          dict(hourglass=True, impl='factored', cx=True),
    'cx_ctrl80':       dict(hourglass=True, impl='factored', cx=True, ctrl=0.8),
    'cx_ctrl90':       dict(hourglass=True, impl='factored', cx=True, ctrl=0.9),
    'cx_shift':        dict(hourglass=True, impl='shiftconv', cx=True),
    'cx_shift_same':   dict(hourglass=True, impl='shiftconv_same', cx=True),
    'cx_shift_ctrl90': dict(hourglass=True, impl='shiftconv', cx=True, ctrl=0.9),
    # [1.12] Kanten auf s4
    'cx_s':            dict(hourglass=True, impl='shiftconv', cx=True, ctrl=0.9),
    'cx_bil':          dict(hourglass=True, impl='shiftconv', cx=True, ctrl=0.9, v5x={'refine_bilinear': True}),
    'cx2':             dict(hourglass=True, impl='shiftconv', cx=True, ctrl=0.9, v5x={'convex_up_s4': True}),
    'cx2_ctrl95':      dict(hourglass=True, impl='shiftconv', cx=True, ctrl=0.95, v5x={'convex_up_s4': True}),
    # [1.13] 16 Bit cv_reduction.1
    'cx_s_a16_95':     dict(hourglass=True, impl='shiftconv', cx=True, ctrl=0.95, a16=True),
    'cx_s_a16_100':    dict(hourglass=True, impl='shiftconv', cx=True, ctrl=1.0, a16=True),
    'cx2_a16_100':     dict(hourglass=True, impl='shiftconv', cx=True, ctrl=1.0, a16=True,
                            v5x={'convex_up_s4': True}),
    # [1.14] Kostenvolumen ausbauen (Basis cx2_a16_100)
    'cv_d32':          dict(hourglass=True, impl='shiftconv', cx=True, ctrl=1.0, a16=True,
                            v5x={'convex_up_s4': True, 'disp_steps': 32}),
    'cv_gwc4':         dict(hourglass=True, impl='shiftconv', cx=True, ctrl=1.0, a16=True,
                            v5x={'convex_up_s4': True, 'gwc_groups': 4}),
    'cv_gwc8':         dict(hourglass=True, impl='shiftconv', cx=True, ctrl=1.0, a16=True,
                            v5x={'convex_up_s4': True, 'gwc_groups': 8}),
    'cv_hg2':          dict(hourglass=True, impl='shiftconv', cx=True, ctrl=1.0, a16=True,
                            v5x={'convex_up_s4': True}, hg=dict(levels=2, dil16=(2, 4))),
    'cv_nraw':         dict(hourglass=True, impl='shiftconv', cx=True, ctrl=1.0, a16=True,
                            v5x={'convex_up_s4': True, 'normals_raw': True}),                  # [1.15]
    'cv_combo4':       dict(hourglass=True, impl='shiftconv', cx=True, ctrl=1.0, a16=True,
                            v5x={'convex_up_s4': True, 'normals_raw': True, 'gwc_groups': 4},
                            hg=dict(levels=2, dil16=(2, 4))),                                    # [1.16]
    'cv_combo8':       dict(hourglass=True, impl='shiftconv', cx=True, ctrl=1.0, a16=True,
                            v5x={'convex_up_s4': True, 'normals_raw': True, 'gwc_groups': 8},
                            hg=dict(levels=2, dil16=(2, 4))),                                    # [1.16]
    'cv_nraw_gwc8':    dict(hourglass=True, impl='shiftconv', cx=True, ctrl=1.0, a16=True,
                            v5x={'convex_up_s4': True, 'normals_raw': True, 'gwc_groups': 8}),   # [1.17]
    'cv_nraw_gwc8_c95': dict(hourglass=True, impl='shiftconv', cx=True, ctrl=0.95, a16=True,
                             v5x={'convex_up_s4': True, 'normals_raw': True, 'gwc_groups': 8}),  # [1.18]
    'cv_nraw_gwc8_c90': dict(hourglass=True, impl='shiftconv', cx=True, ctrl=0.9, a16=True,
                             v5x={'convex_up_s4': True, 'normals_raw': True, 'gwc_groups': 8}),  # [1.18]
    'cv_nraw_hg2':     dict(hourglass=True, impl='shiftconv', cx=True, ctrl=1.0, a16=True,
                            v5x={'convex_up_s4': True, 'normals_raw': True},
                            hg=dict(levels=2, dil16=(2, 4))),                                    # [1.17]
    'cv_combo8_c90':   dict(hourglass=True, impl='shiftconv', cx=True, ctrl=0.9, a16=True,
                            v5x={'convex_up_s4': True, 'normals_raw': True, 'gwc_groups': 8},
                            hg=dict(levels=2, dil16=(2, 4))),                                    # [1.17]
    'nd_combo8_c90':   dict(hourglass=True, impl='shiftconv', cx=True, ctrl=0.9, a16=True,
                            v5x={'convex_up_s4': True, 'normals_raw': True, 'gwc_groups': 8,
                                 'normals_post_disp': True},
                            hg=dict(levels=2, dil16=(2, 4))),                                    # [1.19]
    'nd_combo8_c85':   dict(hourglass=True, impl='shiftconv', cx=True, ctrl=0.85, a16=True,
                            v5x={'convex_up_s4': True, 'normals_raw': True, 'gwc_groups': 8,
                                 'normals_post_disp': True},
                            hg=dict(levels=2, dil16=(2, 4))),                                    # [1.19]
    'cv_d32_gwc4':     dict(hourglass=True, impl='shiftconv', cx=True, ctrl=1.0, a16=True,
                            v5x={'convex_up_s4': True, 'disp_steps': 32, 'gwc_groups': 4}),
}
GEO_INPUTS = {'f_s4_l': [1, 64, 120, 160], 'f_s8_l': [1, 128, 60, 80],
              'f_s4_r': [1, 64, 120, 160], 'f_s8_r': [1, 128, 60, 80]}
GEO_OUTPUTS = ['disp_s4', 'normals_s4', 'disp_s8']
UP_IO = {                                                  # [1.9] zusätzliche Eingänge / Ausgänge
    'cpu':         ({}, ['up_mask']),
    'convex_s4':   ({}, ['disp_up16']),
    'convex_full': ({}, ['disp_full']),
    'refine':      ({'img_l': [1, 1, 480, 640]}, ['disp_s2']),
}


def io_of(v):
    """[1.9] Eingänge und Ausgänge einer Variante."""
    if v.get('cx'):                                                          # [1.11]
        return dict(GEO_INPUTS), GEO_OUTPUTS + ['disp_full']
    extra_in, extra_out = UP_IO.get(v.get('up'), ({}, []))
    return {**GEO_INPUTS, **extra_in}, GEO_OUTPUTS + extra_out


def make_up_wrapper(geo, mode):
    """[1.9] GeometryWrapper + Hochskalier-Kopf. Zufallsgewichte; Aufbau wie für das Training geplant."""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    def unfold_conv(reps=1):              # 3×3-Nachbarn als feste Conv (9·reps Ausgänge, ×4 = Vollbild-px eingerechnet)
        c = nn.Conv2d(1, 9 * reps, 3, padding=1, bias=False)
        w = torch.zeros(9 * reps, 1, 3, 3)
        for k in range(9 * reps):
            w[k, 0, (k % 9) // 3, k % 3] = 4.0
        c.weight.data.copy_(w)
        c.weight.requires_grad_(False)
        return c

    class UpWrapper(nn.Module):
        def __init__(self):
            super().__init__()
            self.geo = geo
            if mode in ('cpu', 'convex_s4', 'convex_full'):
                self.mask_head = nn.Sequential(nn.Conv2d(64 + 1, 64, 3, padding=1), nn.ReLU(),
                                               nn.Conv2d(64, 144, 1))          # 16 Teilpixel × 9 Nachbarn
                self.unfold = unfold_conv(16 if mode == 'convex_s4' else 1)   # convex_s4: 16 Kopien statt Tile
            if mode == 'convex_s4':
                s = torch.zeros(16, 144, 1, 1)                                 # Summe je Gruppe aus 9
                for j in range(16):
                    s[j, j * 9:(j + 1) * 9] = 1.0
                self.group_sum = nn.Conv2d(144, 16, 1, bias=False)
                self.group_sum.weight.data.copy_(s)
            if mode == 'convex_full':
                self.sum9 = nn.Conv2d(9, 1, 1, bias=False)
                self.sum9.weight.data.fill_(1.0)
            if mode == 'refine':
                self.img_enc = nn.Sequential(nn.Conv2d(1, 16, 3, stride=2, padding=1), nn.ReLU(),
                                             nn.Conv2d(16, 16, 3, padding=1), nn.ReLU())
                self.ref = nn.Sequential(nn.Conv2d(17, 32, 3, padding=1), nn.ReLU(),
                                         nn.Conv2d(32, 32, 3, padding=2, dilation=2), nn.ReLU(),
                                         nn.Conv2d(32, 32, 3, padding=4, dilation=4), nn.ReLU(),
                                         nn.Conv2d(32, 1, 3, padding=1))

        def forward(self, f_s4_l, f_s8_l, f_s4_r, f_s8_r, img_l=None):
            disp_s4, normals_s4, disp_s8 = self.geo(f_s4_l, f_s8_l, f_s4_r, f_s8_r)
            if mode == 'refine':
                up = F.interpolate(disp_s4, scale_factor=2, mode='bilinear', align_corners=False) * 2.0
                r = self.ref(torch.cat([self.img_enc(img_l), up], 1))
                return disp_s4, normals_s4, disp_s8, up + r
            mask = self.mask_head(torch.cat([f_s4_l, disp_s4], 1))          # (Faktor 0,25 aus RAFT → Init)
            if mode == 'cpu':
                return disp_s4, normals_s4, disp_s8, mask
            nb = self.unfold(disp_s4)                                           # Nachbarn in Vollbild-px
            if mode == 'convex_s4':
                w = torch.cat([torch.softmax(mask[:, j * 9:(j + 1) * 9], dim=1) for j in range(16)], 1)
                return disp_s4, normals_s4, disp_s8, self.group_sum(w * nb)
            w = torch.softmax(F.pixel_shuffle(mask, 4), dim=1)                # 9 × 480 × 640
            nb = F.interpolate(nb, scale_factor=4, mode='nearest')
            return disp_s4, normals_s4, disp_s8, self.sum9(w * nb)

    return UpWrapper()


# ------------------------------------------------------------------ Teil 1
def export(args):
    import torch
    with contextlib.redirect_stdout(io.StringIO()):
        import step1_export_onnx as s1
    torch.manual_seed(args.seed)
    for name in args.variants:
        v = VARIANTS[name]
        extra = dict({'convex_up': True} if v.get('cx') else {}, **v.get('v5x', {}))       # [1.11] [1.12]
        model = s1.build_model(sliced=v.get('sliced', True), hourglass=v['hourglass'], extra=extra or None)
        ref = getattr(model.stereo_head, 'stereo_refine_s4', None)
        if ref is not None and getattr(ref, 'convex', None) is not None:              # [1.12] Zufall statt bilinear
            for p in list(ref.convex.body.parameters()) + list(ref.convex.head.parameters()):
                torch.nn.init.normal_(p, std=0.05)
        if v.get('cx'):
            for p in model.convex_up.mask_head.parameters():                    # Zufall statt bilinear-Start
                torch.nn.init.normal_(p, std=0.05)
        if getattr(model, 'normals_refine', None) is not None:                 # [1.19] Null-Start würde entfernt
            torch.nn.init.normal_(model.normals_refine.out.weight, std=0.05)
        if v['hourglass']:                       # Zufallswerte statt Null-Start, damit nichts wegoptimiert wird
            if v.get('hg'):                                                         # [1.4]
                from cost_hourglass import CostHourglass
                model.stereo_head.cost_hourglass = CostHourglass(model.stereo_head.max_disp_s8, **{'guide_ch': 16, **v['hg']})
            hg = model.stereo_head.cost_hourglass
            for p in hg.parameters():
                torch.nn.init.normal_(p, std=0.05)
        s1.quiet(s1.fh.fold_repconv, model)
        s1.quiet(s1.fh.enable_deploy_flags, model)
        model.eval()
        model.stereo_head.impl = v['impl']
        d = os.path.join(args.out, name)
        os.makedirs(d, exist_ok=True)
        wrapper = s1.fh.GeometryWrapper(model).eval()
        if v.get('up'):                                                           # [1.9]
            wrapper = make_up_wrapper(wrapper, v['up']).eval()
        ins, outs = io_of(v)
        dummy = tuple(torch.randn(*s) for s in ins.values())
        raw = os.path.join(d, 'geometry.onnx')
        kw = {'dynamo': False} if 'dynamo' in s1.inspect.signature(torch.onnx.export).parameters else {}
        with torch.no_grad():
            torch.onnx.export(wrapper, dummy, raw, input_names=list(ins), output_names=outs,
                              opset_version=13, do_constant_folding=True, **kw)
        import onnx
        from onnxsim import simplify
        m, ok = simplify(onnx.load(raw))
        if not ok:
            sys.exit(f"onnxsim: Prüfung fehlgeschlagen ({name})")
        onnx.save(m, os.path.join(d, 'geometry_simplified.onnx'))
        n_conv = sum(1 for n in m.graph.node if n.op_type == 'Conv')
        print(f"   {name:14} → {d}/geometry_simplified.onnx  ({len(m.graph.node)} Knoten, {n_conv} Conv)")
    print("Weiter: conda activate hailo8_dfc; python compile_test_geometry.py compile --out ...")


# ------------------------------------------------------------------ Teil 2
class LogCapture(logging.Handler):
    def __init__(self):
        super().__init__(logging.DEBUG)
        self.lines = []

    def emit(self, record):
        try:
            self.lines.append(self.format(record))
        except Exception:
            pass


def contexts_from_log(text):
    built = [int(x) for x in re.findall(r'Compiling kernels of \S*?_context_(\d+)', text)]   # [1.20]
    if built:
        return max(built) + 1
    if 'FEHLER:' in text or 'Compilation failed' in text:                     # [1.21]
        return None
    m = re.findall(r'(\d+)\s+contexts?', text, flags=re.I)
    if m:
        return int(m[-1])
    idx = [int(x) for x in re.findall(r'[Cc]ontext[_:](\d+)', text)]          # [1.10] auch 'context_2'
    return max(idx) + 1 if idx else None


def compile_all(args):
    from hailo_sdk_client import ClientRunner
    import step3_quantize_compile as s3
    rng = np.random.default_rng(args.seed)
    rows = []
    for name in args.variants:
        d = os.path.join(args.out, name)
        src = os.path.join(d, 'geometry_simplified.onnx')
        if not os.path.exists(src):
            print(f"   {name}: {src} fehlt – erst Teil 1")
            continue
        print("\n" + "=" * 70 + f"\n{name}\n" + "=" * 70)
        ins, outs = io_of(VARIANTS[name])                                        # [1.9]
        cap = LogCapture()
        cap.setFormatter(logging.Formatter('%(name)s %(levelname)s %(message)s'))
        roots = [logging.getLogger()] + [logging.getLogger(n) for n in list(logging.root.manager.loggerDict)
                                          if n.startswith('hailo')]
        for lg in roots:
            lg.addHandler(cap)
        t0 = time.time()
        try:
            runner = ClientRunner(hw_arch='hailo8')
            for n in list(logging.root.manager.loggerDict):                  # [1.10] erst jetzt vorhanden
                lg = logging.getLogger(n)
                if n.startswith('hailo') and lg not in roots:
                    lg.addHandler(cap)
                    roots.append(lg)
            runner.translate_onnx_model(src, 'hexapod_v5_geometry_simplified', start_node_names=list(ins),
                                        end_node_names=outs, net_input_shapes=ins)
            har_inputs, hn = s3.input_map(runner, 'geometry', strict=False)   # [1.5]
            for lname, layer in hn['layers'].items():                          # [1.9] zusätzliche Eingänge
                if layer.get('type') == 'input_layer':
                    for o in layer.get('original_names') or []:
                        if o in ins and o not in har_inputs:
                            har_inputs[o] = lname
            alls = os.path.join(d, 'geometry_script.alls')
            s3.write_alls(alls, 'geometry', hn, har_inputs, args.opt, args.n_calib, args.compiler_level)
            ctrl = VARIANTS[name].get('ctrl')                                    # [1.11]
            if ctrl:
                with open(alls) as f:
                    txt = f.read()
                assert 'max_control_utilization=0.7' in txt, "resources_param fehlt im Model-Script"
                with open(alls, 'w') as f:
                    f.write(txt.replace('max_control_utilization=0.7', f'max_control_utilization={ctrl}'))
            if VARIANTS[name].get('a16'):                                        # [1.13]
                lines, found = s3.a16_lines(hn, [s3.A16_CV_REDUCTION])
                if not found:
                    raise RuntimeError(f"16 Bit: {s3.A16_CV_REDUCTION} nicht im HN gefunden")
                print(f"   16 Bit: {', '.join(found)}")
                with open(alls, 'a') as f:
                    f.write('\n'.join(lines) + '\n')
            calib = {}
            for onnx_name, layer in har_inputs.items():
                n, c, h, w = ins[onnx_name]
                calib[layer] = (rng.standard_normal((args.n_calib, h, w, c)) * 5.0).astype(np.float32)
            runner.load_model_script(alls)
            runner.optimize(calib)
            stdout = io.StringIO()
            with contextlib.redirect_stdout(stdout):
                hef_bytes = runner.compile()
            hef = os.path.join(d, 'geometry.hef')
            with open(hef, 'wb') as f:
                f.write(hef_bytes)
            log = "\n".join(cap.lines) + "\n" + stdout.getvalue()
            ok = True
        except Exception as e:                       # Variante scheitert → weiter mit der nächsten
            log = "\n".join(cap.lines) + f"\nFEHLER: {e!r}"
            hef, ok = None, False
        finally:
            for lg in roots:
                lg.removeHandler(cap)
        core = 'hailo_sdk.core.log'                  # [1.2] DFC überschreibt es je Lauf → je Variante sichern
        if os.path.exists(core):
            import shutil
            shutil.copy(core, os.path.join(d, core))
            with open(core, errors='replace') as f:                          # [1.10]
                log += "\n\n===== hailo_sdk.core.log =====\n" + f.read()
        with open(os.path.join(d, 'compile.log'), 'w') as f:
            f.write(log)
        ctx = contexts_from_log(log)
        row = {'variant': name, 'ok': ok, 'contexts': ctx, 'minutes': round((time.time() - t0) / 60, 1),
               'hef_kb': round(os.path.getsize(hef) / 1024) if hef else None}
        rows.append(row)
        print(f"   → {'✅' if ok else '❌'} Kontexte {ctx if ctx is not None else '? (siehe compile.log)'}, "
              f"HEF {row['hef_kb']} KB, {row['minutes']} min")
    print("\nVariante        ok  Kontexte(Log)  HEF KB  min   – verbindlich: hailortcli parse-hef auf dem Pi")
    for r in rows:
        print(f"{r['variant']:15} {'✅' if r['ok'] else '❌'}  {str(r['contexts']):>13}  {str(r['hef_kb']):>6}  {r['minutes']:>4}")
    with open(os.path.join(args.out, 'compile_test.json'), 'w') as f:
        json.dump(rows, f, indent=2)
    print("\nPi: je Variante  hailortcli parse-hef <variante>/geometry.hef  und  hailortcli benchmark --time-to-run 15 <variante>/geometry.hef")


def main():
    ap = argparse.ArgumentParser(description='Compile-Test Geometry-HEF mit Zufallsgewichten')
    ap.add_argument('step', choices=['export', 'compile'])
    ap.add_argument('--out', default=os.path.expanduser('~/slarc_models/compile_test'))
    ap.add_argument('--variants', nargs='+', default=list(VARIANTS), choices=list(VARIANTS))
    ap.add_argument('--opt', type=int, default=0, help='optimization_level (0 reicht für Struktur/Kontexte)')
    ap.add_argument('--compiler-level', default=None, choices=['0', '1', '2', 'max'],
                    help='compiler_optimization_level; ohne Angabe wie Schritt 3 (Geometry Level 1 + Workaround)')
    ap.add_argument('--n-calib', type=int, default=64, help='Zufalls-Kalibrierbilder (≈ 15 MB je Bild)')
    ap.add_argument('--seed', type=int, default=0)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    export(args) if args.step == 'export' else compile_all(args)


if __name__ == '__main__':
    main()
