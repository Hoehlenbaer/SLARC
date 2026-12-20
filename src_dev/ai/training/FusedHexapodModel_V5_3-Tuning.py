#!/usr/bin/env python
# coding: utf-8
"""
FusedHexapodModel V5.3 — Tuning (Start: Lauf B, V5_2-Phase-1)

Version 1.18 (20.12.2026)         Environment: stereo_wsl (torch, timm, transformers, pycocotools, cv2, tensorboard)

    1.18: Head-Tuning (Entscheidung Marco 20.12.2026, Varianten aus compile_test_detection 1.1–1.3):
         head_tuning_run(init_checkpoint, out_dir, variants, steps) rechnet mehrere Varianten nacheinander in
         einem Aufruf (je Variante eigener Ordner out_dir/<name>/checkpoints und TensorBoard out_dir/logs/<name>;
         fertige Varianten haben eine Datei DONE und werden übersprungen, eine abgebrochene setzt fort).
         Einstellungen und V5 kommen aus dem Start-Checkpoint (tuning_config, v5_config), darüber HT_DEFAULTS,
         die Variante (nur V5-Änderungen) und Aufrufparameter. CONFIG['head_tuning']: nur die Teile der
         Detection-HEF lernen (sppf, fpn_neck, seg_head, yolo_head); Backbone, Aligner, Stereo, Normalen
         eingefroren inkl. BN (bleiben bitgleich → Backbone- und Geometry-HEF bleiben gültig, geprüft bei jeder
         Auswertung). Nur Seg- und YOLO-Verlust. Breitere Schichten (fpn_ch, yolo_width) übernehmen die alten
         Gewichte: alte Kanäle kopiert, neue Eingänge in alte Ausgänge = 0, neue Ausgänge zufällig → Start
         rechnet exakt wie der Checkpoint (Prüfung gegen das Modell in alter Breite, Abweichung wird ausgegeben).
         CONFIG['score'] = 'headtune': Mittel aus 100 − AP50 (COCO) und 100 − segT5_miou (bzw. segT_miou).
         Ausgangswerte enthalten jetzt auch die COCO-Auswertung (Det/* bei Schritt 0).

    1.17: CONFIG['coco_eval_n'] (Standard 500, 0 = aus): Detection gegen echte Labels bei jeder Auswertung –
         COCO val2017 (CONFIG['coco_root']/val2017 + annotations/instances_val2017.json), feste Auswahl wie
         det_eval_coco.py (seed 0), FP32 im Trainingsmodell, Dekodierung train, NMS je Klasse. TensorBoard Det/AP50,
         Det/AP50_95, Det/AP50_unknown, Det/P_030 … R_070 (Precision/Recall bei Score 0,3/0,5/0,7, IoU 0,5),
         Det/boxes_030 (Boxen je Bild). Nicht Teil der Bewertung. Anlass: Demo-Scan 17.12.2026 mit vielen
         Fehlklassen; Precision gab es bisher nur nach dem Export (V5.3T: 23 % bei 0,3).
    1.16: Dashboard normiert die vorhergesagten Normalen vor Anzeige und Winkelfehler. Mit V5['normals_raw']
         waren Farben blass und die Fehlerkarte zu groß (Kennzahlen der Auswertung waren schon richtig).
    1.15: CONFIG['seg_merge_wall_obstacle'] (Standard False): WALL und OBSTACLE nur im Verlust zusammenlegen –
         das Netz behält 6 Ausgänge, der Verlust bewertet logsumexp(WALL, OBSTACLE) gegen die Vereinigung beider
         Labels (Gewicht = Maximum der beiden). Anlass (16.12.2026): Die fusionierten Labels widersprechen sich an
         Möbeln und Glaswänden (Geometrieregel WALL, SegFormer OBSTACLE, pixelweise gestreift). Auswertung
         zusätzlich seg5_*/segT5_* (5 Klassen, BLOCKED = WALL ∪ OBSTACLE, Vorhersage über logsumexp);
         Dashboards zeigen beide Klassen dann blau. Auf dem Pi die beiden Kanäle ebenso zusammenfassen.
    1.14: V5['hourglass_levels'] (fused_hexapod_v5 1.15). CONFIG['eps_recalc_step']: bei feat_norm_eps 'auto'
         eps an diesem Schritt neu aus den Daten bestimmen (Neutraining: die Merkmale bei Schritt 0 sind
         zufällig, ihr eps wäre bedeutungslos). Der Wert steht danach im Checkpoint.
    1.13: CONFIG['viz_every'] (Standard 0 = nur bei Auswertungen): Dashboards in TensorBoard unabhängig von
         der Auswertung, z. B. alle 250 Schritte bei eval_every 2000.
    1.13: CONFIG['lr_schedule'] = 'plateau_eval' (Entscheidung Marco 14.12.2026): nach dem Anlauf volle
         Lernrate, bis die Bewertung (Holdout, nicht der Trainings-Loss) plateau_patience_evals Auswertungen
         lang nicht um plateau_min_delta Pp besser wird; dann Cosinus-Abnahme über decay_steps auf
         min_lr_factor, danach Ende. Spätestens bei tune_steps − decay_steps beginnt die Abnahme (tune_steps =
         Obergrenze). Der Startschritt der Abnahme steht im Checkpoint (train_state decay_start), Fortsetzen
         setzt die Kurve fort. early_stop_evals gilt bei diesem Verfahren nicht. Standard bleibt 'cosine'.
    1.12: Neutraining und neue Bausteine (fused_hexapod_v5 1.13/1.14):
         CONFIG['init_checkpoint'] = None → Start ohne Checkpoint: Backbone mit ImageNet-Gewichten, alles
         andere zufällig (Neutraining; lange tune_steps und höhere Lernraten im Startskript setzen).
         V5['normals_raw'] → Normalen ungenormt; NormalsLoss normiert die Vorhersage selbst (für genormte
         Vorhersagen ohne Wirkung), dazu Hilfsverlust CONFIG['normals_norm_w'] · mean((‖n‖ − 1)²).
         V5['disp_steps'] (z. B. 32) → max_disp_pixel = 8 · disp_steps, letzter bin_weights-Bereich bis dahin.
         V5['gwc_groups'] → Korrelationsvolumen (nur Modell).
    1.11: TartanGround meldet gefundene und verworfene Trajektorien (fehlende Unterordner) und warnt bei
         weniger als 10 Trajektorien. Anlass (14.12.2026): tg_root zeigte auf ~/datasets/TartanGround mit nur
         5 vollständigen Trajektorien, die 113 auf /mnt/h/datasets/TartanGround wurden still ignoriert.
    1.10: Backbone tauschen (fused_hexapod_v5 1.12): V5['backbone'] ('mnv2_140' | 'resnet18' | 'regnetx_008').
         CONFIG['backbone_reset'] = True: Backbone und Aligner NICHT aus init_checkpoint, sondern Backbone mit
         ImageNet-Gewichten und Aligner neu; Heads und Rest aus init_checkpoint. Für den fairen Vergleich
         (Proxy-Training) auch mit 'mnv2_140' möglich (= gleiches Netz, Backbone frisch von ImageNet).
         Optional eigene Lernratengruppe 'aligner' (nur wenn CONFIG['lr_mult'] sie enthält; sonst wie bisher
         in 'other').
    1.9: V5['convex_up_s4'] (konvexes Hochskalieren s8 → s4 vor der Refiner-Korrektur, braucht fused_hexapod_v5
         1.11), Lernratengruppe 'convex' auch dafür, neue Tensoren beim Laden gemeldet. CONFIG['refine_nearest']:
         Refiner zieht disp_s8 nearest hoch wie im Export bis fused_hexapod_v5 1.10 (nur Messung, mit eval_only).
    1.8: STEP-Label für Stufenstirnen und Bordsteine (Befund Seg-Lauf 11.12.2026: Bordsteinkanten wurden WALL).
         Senkrechte Flächen (WALL) in einer Bildspalte, deren Höhe 3–25 cm im SLARC-Maßstab beträgt und die
         oben und unten an Boden grenzen (WALKABLE/TERRAIN/STEP innerhalb von 4 px), werden STEP. Höhe aus
         Tiefe und fy (Kamera-y). TartanGround zeigt die SLARC-Ansicht vergrößert (Kamerahöhe ≈ 0,67 statt
         0,175 m) → Höhengrenzen dort × CONFIG['tg_scene_scale'] (3,8). CONFIG['step_h_range'], 'step_riser'.
    1.7: V5['convex_up'] (Standard False): konvexes Hochskalieren s4 → s1 (fused_hexapod_v5 1.8, Hailo-Form
         up_convex_full). Hauptverlust dann auf voller Auflösung, Hilfsverlust L1 auf disp_s4
         (CONFIG['convex_aux_w']), eigene Lernratengruppe 'convex'. Start von einem Checkpoint ohne den Kopf:
         Kopf neu, beginnt wie bilinear. Auswertung zusätzlich auf voller Auflösung (ohne convex_up bilinear
         hochskaliert wie im ai_worker): full_epe/bad1/bad3, Kanten im Nahbereich (edge_epe_near,
         edge_bad1_near: GT-Sprung > 2 px, GT ≥ 16 px) und Tiefenfehler auf SLARC umgerechnet (fB = 23,4 px·m:
         slarc_cm_med/p90 bis 1,5 m). Die bisherigen Kennzahlen bleiben auf dem s4-Raster (vergleichbar).
         Worker tartan 2 → 3, tg 6 → 8 (GPU-Auslastung hatte weiter Einbrüche).
    1.6: Seg-Labels korrigiert (Befund langer Lauf 10.12.2026): ade_to_seg6_map setzte jede nicht gelistete
         ADE-Klasse auf OBSTACLE, die Fusion überschrieb damit geometrisch WALKABLE → Gehweg, Rasen, Erde wurden
         Hindernis. Jetzt: nicht gelistete Klassen 255 (keine Aussage), Boden sidewalk/runway → WALKABLE,
         grass/earth/field/sand/dirt track/land → TERRAIN, Wasser und häufige Möbel/Objekte ausdrücklich OBSTACLE.
         Lernratengruppe 'seg' (Seg-Kopf, Faktor CONFIG['lr_mult']['seg']). Bewertung für best/Stopp wählbar
         (CONFIG['score']: 'bad3' oder 'seg' = 100 − segT_miou, Mittel TA/TG). Start von einem V5.3-Checkpoint:
         eps aus dessen v5_config (kein neues 'auto'), Hourglass mitgeladen; Texte „Lauf B“ → „Start“.
    1.5: Nach dem Probelauf 09.12.2026 (500 Schritte: EPE TA 3,58 → 1,97, aber bad3 ≥32 21,6 → 31,6 %):
         CONFIG['eval_only'] – nur Ausgangswerte, ohne Training; bei feat_norm_eps 'auto' zusätzlich Auswertung
         und Dashboards mit dem neuen eps (Eval_TA_eps/*, Model_Progress/Dashboard_eps …), um den Einfluss von
         eps vom Training zu trennen. Ausgangswert (Lauf B, eps 1e-4) ist Referenz für 'best'
         (CONFIG['best_from_baseline']). Auswertung 128 statt 64 Paare. Normalen-Auswertung getrennt nach
         Ausrichtung der GT-Normale (Boden / Wand / Decke). Normalen-Kopf eigene Lernratengruppe mit Faktor 1,0
         (vorher 0,2 in 'other'); Fortsetzen aus Checkpoints ≤ 1.4 lädt den Optimizer dann neu.
    1.4: Worker je Datenquelle (CONFIG['workers'], Standard TartanGround 6 / TartanAir 2 / COCO 3) und
         prefetch_factor – Probelauf 09.12.2026: GPU im Mittel ≈ 57 %, Worker nicht ausgelastet, teils im
         I/O-Warten (H: über /mnt). num_workers gilt weiter, wenn 'workers' fehlt.
    1.3: SegFormer darf bei STEP mitreden: ADE 59 stairway / 121 step → STEP (fehlten), 96 escalator → OBSTACLE
         (war STEP); neue Regel 5: SegFormer STEP und Geometrie WALKABLE/WALL/OBSTACLE und Tiefe < 5 m → STEP.
         Auswertung Seg zusätzlich gegen die fusionierten Labels (segT_*), einmal beim Start mit SegFormer erzeugt.
         Stereo-Prüfung: Pixel ohne möglichen Partner (x − d < 0, linker Rand) aus Stereo- und Verteilungs-Loss
         genommen (wie in der Auswertung); Kostenvolumen im Training mit impl='factored' (exakt gleich, schneller,
         weniger Speicher – geprüft: Ausgabe 7e-7, Gradienten ≤ 2e-4 Abweichung).
    1.2: Auswertung auch für Normalen (Winkelfehler gegen Normalen aus der GT-Tiefe, auf s4 gemittelt wie im Loss)
         und Segmentierung (Pixelgenauigkeit, mIoU, IoU FLOOR/STEP gegen die Geometrie-Labels aus der Tiefe, ohne
         SegFormer-Korrektur) → TensorBoard Eval_TA/*, Eval_TG/*; nicht Teil der Bewertung für best/Stopp.
    1.1: Fortsetzen (CONFIG['resume']: 'auto' = save_dir/checkpoint_v5_3_last.pth, falls vorhanden; Modell,
         Optimizer, Scaler, Schritt, eps, bester Wert) – 'last' wird bei jeder Auswertung geschrieben.
         Stopp nach Auswertung (CONFIG['early_stop_evals']): kein Fortschritt von mindestens
         early_stop_min_delta Prozentpunkten bad3 (Mittel TA/TG) über so viele Auswertungen → Ende.

Eigene Datei; das Trainingsskript FusedHexapodModel_V5_2-Phase-1.py bleibt unverändert. Grundlage: dessen Loss,
Datensätze, Dashboard und Trainingsschleife; das Modell kommt aus deploy_v5/fused_hexapod_v5.py (dieselbe Definition
wie im Export, Version ≥ 1.7), damit step1/step3/stereo_eval_gt die Checkpoints ohne Anpassung lesen.

Umgesetzt (Begründung und Messwerte: Documentation/Stand_und_Entscheidungen.md, Punkte 18 und 19):
    T1  Start von Lauf B (CONFIG['init_checkpoint']), Modell aus fused_hexapod_v5.py
    T2  Hourglass im Kostenvolumen (cost_hourglass.py, Voreinstellung levels=1 + dil16, kompilierbar), startet neutral
    T3  Verteilungs-Loss: Kreuzentropie von prob_s8 gegen ein „Zwei-Stufen“-Ziel aus der GT (s8) → eindeutige
        Verteilungen statt flacher (Nahbereich, Himmel, texturarm)
    T4  Stereo-Loss L1 statt smooth L1 (beta 0,5 s4 ≈ 2 px), Gewicht je Disparitätsbereich (Nahbereich stärker)
    T5  Glättung nur auf laut GT ebenen Flächen (|Laplace(GT)| < 0,25 px), zusätzlich zum bisherigen Laplace-Term
    T6  TartanGround (CONFIG['tg_root'], tartanground_fetch.py) gemischt mit TartanAir (CONFIG['tg_ratio']);
        Bilder 640×640/90° → Mitte 568×426 → 640×480 ⇒ fx ≈ 360,6 wie SLARC (2,8 mm, 1440→640)
    T7  Zoom-Augmentierung (gleicher Faktor und Ausschnitt für L/R, Disparität × Faktor) und Helligkeit/Kontrast/
        Gamma/Rauschen getrennt für L und R
    T8  rechter Pfad mit Gradient (V5['grad_right'])
    T9  kein Konfidenz-Gate im Netz (V5['conf_gate'] = False; Konfidenz später in ai_worker)
    T10 eps der L2-Normierung vor dem Kostenvolumen aus den Daten ('auto' = 10. Perzentil der Merkmalslängen)
    T11 8-Bit-Rauschen an den Aligner-Ausgängen (nur Training): ±½ Stufe, Stufe = 2·EMA(max|x|)/255 je Ausgang
    T12 feste Lernratenkurve (Anlauf + Cosinus über CONFIG['tune_steps']); Auswertung alle CONFIG['eval_every']
        Schritte auf TartanAir_eval und TartanGround-Holdout (bad3, Nahbereich, Rauigkeit) → TensorBoard 'Eval_*';
        'best' nach dieser Auswertung, nicht nach dem Trainings-Loss
    T13 Dashboard wie bisher ('Model_Progress/Dashboard'), dazu 'Model_Progress/Dashboard_TG';
        Boxen über det_decode (Dekodierung 'train' wie im Loss, vorher sigmoid → verschoben)
Unverändert: YOLO-/COCO-Teil, Segmentierung, Normalen, SegFormer-Teacher für die Seg-Labels.
Nicht umgesetzt: lernbare Kappung (Compile-Risiko), BN nach dem Aligner (erst Kanalbereiche messen), Detection.

Checkpoints: CONFIG['save_dir']/checkpoint_v5_3_step_N.pth, _best.pth, _last.pth – mit 'v5_config' (conf_gate,
feat_norm_eps), das step1_export_onnx.py ≥ 1.6 übernimmt. Export danach wie gewohnt:
    python step1_export_onnx.py --checkpoints <best + letzte> --out ~/slarc_models/V5.3 --split-det

Start (WSL, im Ordner mit checkpoints/, z. B. ~/jupyter):
    python ~/SLARC/src_dev/ai/training/FusedHexapodModel_V5_3-Tuning.py
    tensorboard --logdir ./logs
Als Notebook: Zellen sind mit "# %%" markiert (VS Code / jupytext).
"""

# %% Imports und Pfade
import contextlib
import copy
import glob
import io
import math
import os
import random
import sys
import time

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.ndimage import sobel as scipy_sobel, uniform_filter
from torch.utils.data import Dataset, DataLoader
from torch.utils.tensorboard import SummaryWriter

try:
    AI_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
except NameError:                                           # Notebook: kein __file__
    AI_DIR = os.path.expanduser('~/SLARC/src_dev/ai')
sys.path.insert(0, os.path.join(AI_DIR, 'deploy_v5'))
sys.path.insert(0, AI_DIR)
with contextlib.redirect_stdout(io.StringIO()):
    import fused_hexapod_v5 as fh                         # noqa: E402  Modell wie im Export
import det_decode as dd                                    # noqa: E402

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
HOME = os.path.expanduser('~')

# %% CONFIG
CONFIG = {
    'img_height': 480, 'img_width': 640,
    'num_det_classes': 41, 'num_seg_classes': 6,
    'max_disp_pixel': 192, 'backbone_stride': 4, 'internal_disp_steps': 24,
    'batch_size': 8, 'ACCUMULATION_STEPS': 12, 'num_workers': 3,
    'workers': {'tartan': 3, 'tg': 8, 'coco': 3}, 'prefetch_factor': 4,     # [1.4]
    # T1 Start
    'init_checkpoint': './checkpoints/checkpoint_v5_0_swa_prefold.pth',
    'save_dir': './checkpoints_v5_3', 'log_dir': './logs/ver_5-3_tuning',
    # T12 Lernrate
    'lr': 1e-4, 'warmup_steps': 300, 'tune_steps': 12000,
    'lr_mult': {'backbone': 0.05, 'stereo': 1.0, 'hourglass': 2.0, 'convex': 2.0, 'normals': 1.0, 'seg': 0.2,
                'other': 0.2},                                                                  # [1.7] convex
    # [1.5] normals, [1.6] seg (0,2 = wie bisher in 'other'; Seg-Lauf: 1,0)
    'backbone_reset': False,          # [1.10] Backbone von ImageNet, Aligner neu (Proxy-Training)
    'refine_nearest': False,          # [1.9] Refiner nearest wie im bisherigen Export (nur Messung)
    'convex_aux_w': 0.5,              # [1.7] Hilfsverlust L1 auf disp_s4 bei convex_up
    'normals_norm_w': 0.1,            # [1.12] bei V5 normals_raw: Länge der Normalen nahe 1 halten
    'score': 'bad3',                  # [1.6] 'bad3' (Stereo) oder 'seg' (100 − segT_miou) für best/Stopp
    'eval_every': 500, 'eval_pairs': 128, 'save_every': 1000,                                         # [1.5] 64 → 128
    'viz_every': 0,                   # [1.13] Dashboards zusätzlich alle N Schritte (0 = nur bei Auswertungen)
    'eps_recalc_step': 0,             # [1.14] eps 'auto' an diesem Schritt neu bestimmen (0 = nie)
    'eval_only': False,               # [1.5] nur Ausgangswerte (Lauf B, eps 1e-4 und eps 'auto'), kein Training
    'best_from_baseline': True,       # [1.5] 'best' erst, wenn besser als Lauf B
    'resume': 'auto',                 # [1.1] 'auto', Pfad oder None (immer neu ab init_checkpoint)
    'early_stop_evals': 4,            # [1.1] 0 = aus; 4 Auswertungen = 2000 Schritte ohne Fortschritt
    'early_stop_min_delta': 0.1,      # [1.1] Prozentpunkte bad3
    'lr_schedule': 'cosine',          # [1.13] 'cosine' (fest über tune_steps) | 'plateau_eval'
    'plateau_patience_evals': 4,      # [1.13] Auswertungen ohne Fortschritt bis zur Abnahme
    'plateau_min_delta': 0.1,         # [1.13] Pp der Bewertung
    'decay_steps': 20000,             # [1.13] Länge der Cosinus-Abnahme
    'min_lr_factor': 0.02,            # [1.13] Lernrate am Ende relativ zur vollen
    # Daten
    'tartan_root': f'{HOME}/datasets/TartanAir', 'tartan_eval_root': f'{HOME}/datasets/TartanAir_eval',
    'coco_root': f'{HOME}/datasets/coco',
    'tg_root': f'{HOME}/datasets/TartanGround',             # T6; leer/fehlend → nur TartanAir
    'tg_ratio': 0.6, 'tg_holdout_every': 7,                 # jede 7. Umgebung (sortiert) nur zur Auswertung
    'tartan_fx': 320.0, 'tartan_fy': 320.0, 'tartan_baseline': 0.25,
    'step_riser': True,                                     # [1.8] Stufenstirnen/Bordsteine → STEP
    'step_h_range': (0.03, 0.25),                           # [1.8] Höhe einer Stufe in m, SLARC-Maßstab
    'tg_scene_scale': 3.8,                                  # [1.8] TG-Kamera 0,67 m / SLARC 0,175 m
    'tg_crop': (568, 426),                                  # → fx = 320·640/568 ≈ 360,6 (SLARC)
    # T7 Augmentierung
    'zoom_prob': 0.5, 'zoom_range': (1.0, 1.6), 'photo_prob': 0.8,
    # T3–T5 Stereo-Loss
    'stereo_l1': True,
    'bin_weights': [(0, 8, 1.0), (8, 16, 1.0), (16, 32, 1.0), (32, 64, 1.5), (64, 128, 2.5), (128, 193, 3.0)],
    'dist_loss_w': 0.5, 'plane_smooth_w': 0.2, 'plane_thr_px': 0.25,
    # T11
    'aligner_noise_prob': 0.5,
    'seg_class_weights': [1.0, 2.0, 1.0, 1.0, 0.5, 1.0],
    'seg_merge_wall_obstacle': False,   # [1.15] WALL + OBSTACLE im Verlust als eine Klasse
    'VIS_THRESH': 0.30,
    'coco_eval_n': 500,                 # [1.17] COCO val2017 je Auswertung (0 = aus)
    'head_tuning': False,               # [1.18] nur Detection-HEF-Teile lernen (siehe head_tuning_run)
}
HEAD_MODULES = ('sppf', 'fpn_neck', 'seg_head', 'yolo_head')            # [1.18] Inhalt der Detection-HEF
# [1.18] Head-Tuning: Varianten wie compile_test_detection (nur V5-Änderungen gegenüber dem Start-Checkpoint)
HT_VARIANTS = [
    {'name': 'ctrl', 'v5': {}},                                                          # Breite wie V5.4
    {'name': 'A_dw_fpn96', 'v5': {'seg_decoder': 64, 'seg_disp_input': True, 'fpn_ch': 96}},
    {'name': 'B_fpn128_h192', 'v5': {'seg_decoder': 64, 'seg_disp_input': True, 'fpn_ch': 128, 'yolo_width': 192}},
]
HT_DEFAULTS = {
    'head_tuning': True, 'resume': 'auto', 'eval_only': False, 'backbone_reset': False,
    'lr': 1e-4, 'warmup_steps': 300, 'lr_schedule': 'cosine', 'early_stop_evals': 0,
    'lr_mult': {'backbone': 0.0, 'stereo': 0.0, 'hourglass': 0.0, 'convex': 0.0, 'normals': 0.0,
                'seg': 1.0, 'other': 1.0},
    'eval_every': 1000, 'save_every': 5000, 'viz_every': 0, 'eps_recalc_step': 0,
    'score': 'headtune', 'best_from_baseline': True,
}
V5 = {
    'use_correlation_stereo': True, 'channel_alignment': 'stereo_focused', 'sliced_cost_volume': True,
    'cost_hourglass': True,        # T2
    'conf_gate': False,            # T9
    'feat_norm_eps': 'auto',       # T10 ('auto' oder Zahl; 1e-4 = wie Lauf B)
    'grad_right': True,            # T8
    'convex_up': False,            # [1.7] konvexes Hochskalieren s4 → s1 (im Startskript T.V5['convex_up'] = True)
    'convex_up_s4': False,         # [1.9] konvexes Hochskalieren s8 → s4 vor dem Refiner
    'backbone': 'mnv2_140',        # [1.10] 'mnv2_140' | 'resnet18' | 'regnetx_008' (fused_hexapod_v5.BACKBONES)
    'normals_raw': False,          # [1.12] Normalen ungenormt aus dem Netz, Norm auf dem Pi
    'disp_steps': None,            # [1.12] Disparitätsstufen s8 (None = 24)
    'gwc_groups': 0,               # [1.12] Korrelationsvolumen (0 = aus)
    'hourglass_levels': 1,         # [1.14] 2 = zusätzliche s32-Ebene
}
SLARC_FB = 0.065 * 360.0           # [1.7] Basis × fx (2,8 mm, 3,45 µm, 1440 → 640 px) ≈ 23,4 px·m
SEG_CLASS_NAMES = fh.SEG_CLASS_NAMES
ROBOT_CAT_IDS = fh.ROBOT_CAT_IDS
UNKNOWN_CLASS_ID = fh.UNKNOWN_CLASS_ID
robot_cat_to_continuous = {cid: idx for idx, cid in enumerate(ROBOT_CAT_IDS)}


def map_coco_to_robot(coco_cat_id):
    return robot_cat_to_continuous.get(coco_cat_id, UNKNOWN_CLASS_ID)


# %% Geometrie aus Tiefe (unverändert aus V5_2-Phase-1)
def depth_to_normals_np(depth, fx, fy):
    H, W = depth.shape
    cx, cy = W / 2.0, H / 2.0
    v_grid, u_grid = np.meshgrid(np.arange(H, dtype=np.float64), np.arange(W, dtype=np.float64), indexing='ij')
    a = (u_grid - cx) / fx
    b = (v_grid - cy) / fy
    dZ_du = np.gradient(depth.astype(np.float64), axis=1)
    dZ_dv = np.gradient(depth.astype(np.float64), axis=0)
    Z = depth.astype(np.float64)
    nx = -dZ_du * Z / fy
    ny = -dZ_dv * Z / fx
    nz = Z ** 2 / (fx * fy) + a * dZ_du * Z / fy + b * dZ_dv * Z / fx
    norm = np.sqrt(nx ** 2 + ny ** 2 + nz ** 2 + 1e-12)
    normals = np.stack([nx / norm, ny / norm, nz / norm], axis=0).astype(np.float32)
    valid = ((depth > 0.01) & (depth < 100.0) & np.isfinite(depth)
             & (np.abs(dZ_du) < 5.0) & (np.abs(dZ_dv) < 5.0))
    normals[:, ~valid] = 0.0
    return normals, valid


def compute_seg6_from_depth_normals(depth, normals):
    ny = normals[1]
    angle = np.arccos(np.clip(ny, -1.0, 1.0)) * 180.0 / np.pi
    grad_x = scipy_sobel(depth, axis=1)
    grad_y = scipy_sobel(depth, axis=0)
    relative_grad = np.sqrt(grad_x ** 2 + grad_y ** 2) / (depth + 0.5)
    valid = (depth > 0.1) & (depth < 80.0)
    nvalid = np.sqrt(normals[0] ** 2 + normals[1] ** 2 + normals[2] ** 2) > 0.5
    seg = np.full(depth.shape, 3, dtype=np.uint8)
    walkable_mask = valid & nvalid & (angle <= 40)
    seg[walkable_mask] = 0
    depth_mean = uniform_filter(depth, size=3)
    local_var = np.clip(uniform_filter(depth ** 2, size=3) - depth_mean ** 2, 0, None)
    seg[walkable_mask & (local_var > 0.04) & (local_var < 0.15)] = 5
    seg[walkable_mask & (relative_grad > 0.12) & (depth < 5.0)] = 1
    seg[valid & nvalid & (angle > 70) & (angle < 110)] = 2
    seg[valid & nvalid & (angle > 30) & (angle < 75) & (local_var > 0.15) & (depth > 1.0)] = 3
    seg[~valid] = 4
    return seg


def step_from_risers(seg, depth, fy, h_range, max_gap=4):
    """[1.8] WALL-Abschnitte je Bildspalte mit Boden darüber und darunter und Höhe in h_range → STEP (1).
    Höhe = |Y_unten − Y_oben| mit Y = (v − cy)·Z/fy (Kamera-y). Vektorisiert über alle Abschnitte."""
    H, W = seg.shape
    wall = seg == 2
    pad = np.zeros((1, W), bool)
    d = np.diff(np.vstack([pad, wall, pad]).astype(np.int8), axis=0)       # (H+1, W)
    sr, sc = np.nonzero(d.T == 1)                                           # Spalte, Startzeile
    er, ec = np.nonzero(d.T == -1)                                          # Spalte, Endzeile (exkl.)
    if sr.size == 0:
        return seg
    col, top, bot = sr, sc, ec - 1                                          # gleiche Reihenfolge (spaltenweise)
    floorish = np.isin(seg, (0, 1, 5))
    above = np.zeros(col.size, bool)
    below = np.zeros(col.size, bool)
    for k in range(1, max_gap + 1):
        ta, tb = top - k, bot + k
        ia, ib = ta >= 0, tb < H
        above[ia] |= floorish[ta[ia], col[ia]]
        below[ib] |= floorish[tb[ib], col[ib]]
    cy = (H - 1) / 2.0
    zt, zb = depth[top, col], depth[bot, col]
    h = np.abs((bot - cy) * zb - (top - cy) * zt) / fy
    ok = above & below & (zt > 1e-3) & (zb > 1e-3) & (h >= h_range[0]) & (h <= h_range[1])
    if not ok.any():
        return seg
    mark = np.zeros((H + 1, W), np.int32)
    np.add.at(mark, (top[ok], col[ok]), 1)
    np.add.at(mark, (bot[ok] + 1, col[ok]), -1)
    out = seg.copy()
    out[np.cumsum(mark, axis=0)[:H] > 0] = 1
    return out


def read_depth_png(path):
    """TartanGround: float32 als RGBA-PNG (tartanairpy reader.read_depth)."""
    a = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if a is None or a.ndim != 3 or a.shape[2] != 4:
        return None
    return np.ascontiguousarray(a).view('<f4')[..., 0].copy()


# %% Datensätze (T6, T7)
GRAY_MEAN, GRAY_STD = 0.449, 0.226        # wie Training V5_2 (= 114,5 / 57,6 im HEF)
IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)


def photometric(gray):
    """[T7] Helligkeit, Kontrast, Gamma, Rauschen – je Bild einzeln aufgerufen (L und R verschieden)."""
    g = gray
    if random.random() < CONFIG['photo_prob']:
        g = np.clip(g, 0, 1) ** random.uniform(0.8, 1.25)
        g = (g - 0.5) * random.uniform(0.8, 1.2) + 0.5 + random.uniform(-0.08, 0.08)
        g = g + np.random.normal(0, random.uniform(0.0, 0.015), g.shape).astype(np.float32)
    return np.clip(g, 0, 1).astype(np.float32)


def stereo_sample(img_l, img_r, depth, fx, fB, augment=True, scene_scale=1.0):
    """
    Gemeinsame Aufbereitung TartanAir/TartanGround. img_* BGR 640×480, depth z in m (640×480), fx in px,
    fB = fx·B in px·m. Zoom [T7]: gleicher Faktor s und Ausschnitt für L/R → Disparität ×s, fx ×s.
    """
    H, W = CONFIG['img_height'], CONFIG['img_width']
    s = 1.0
    if augment and random.random() < CONFIG['zoom_prob']:
        s = random.uniform(*CONFIG['zoom_range'])
        if s > 1.01:
            nw, nh = int(round(W * s)), int(round(H * s))
            x0, y0 = random.randint(0, nw - W), random.randint(0, nh - H)
            img_l = cv2.resize(img_l, (nw, nh), interpolation=cv2.INTER_LINEAR)[y0:y0 + H, x0:x0 + W]
            img_r = cv2.resize(img_r, (nw, nh), interpolation=cv2.INTER_LINEAR)[y0:y0 + H, x0:x0 + W]
            depth = cv2.resize(depth, (nw, nh), interpolation=cv2.INTER_NEAREST)[y0:y0 + H, x0:x0 + W]
        else:
            s = 1.0
    gray_l = cv2.cvtColor(img_l, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
    gray_r = cv2.cvtColor(img_r, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
    if augment:
        gray_l, gray_r = photometric(gray_l), photometric(gray_r)
    t_l = torch.from_numpy((gray_l - GRAY_MEAN) / GRAY_STD).unsqueeze(0)
    t_r = torch.from_numpy((gray_r - GRAY_MEAN) / GRAY_STD).unsqueeze(0)

    valid_d = depth > 1e-4
    disp = np.zeros_like(depth)
    disp[valid_d] = fB * s / depth[valid_d]
    disp = np.clip(disp, 0, CONFIG['max_disp_pixel'])
    normals, normals_valid = depth_to_normals_np(depth, fx * s, fx * s)
    geo_seg = compute_seg6_from_depth_normals(depth, normals)
    if CONFIG.get('step_riser', False):                                 # [1.8]
        lo, hi = CONFIG['step_h_range']
        geo_seg = step_from_risers(geo_seg, depth, fx * s, (lo * scene_scale, hi * scene_scale))

    rgb = torch.from_numpy(cv2.cvtColor(img_l, cv2.COLOR_BGR2RGB)).permute(2, 0, 1).float() / 255.0
    return {
        'left': t_l, 'right': t_r, 'teacher': (rgb - IMAGENET_MEAN) / IMAGENET_STD,
        'disp': torch.from_numpy(disp).unsqueeze(0).float(), 'seg': torch.from_numpy(geo_seg).long(),
        'normals': torch.from_numpy(normals).float(),
        'normals_valid': torch.from_numpy(normals_valid.astype(np.float32)).unsqueeze(0),
        'det': None, 'zoom': s,
        'near5': torch.from_numpy((depth > 1e-4) & (depth < 5.0)),     # [1.3] für Regel 5
    }


def parse_tartan(root):
    samples = []
    for l_folder in glob.glob(os.path.join(root, '**', 'image_left'), recursive=True):
        parent = os.path.dirname(l_folder)
        for f in sorted(os.listdir(l_folder)):
            if not f.endswith('.png') or 'Zone.Identifier' in f:
                continue
            r = os.path.join(parent, 'image_right', f.replace('_left', '_right'))
            d = os.path.join(parent, 'depth_left', f.replace('.png', '_depth.npy'))
            if os.path.exists(r) and os.path.exists(d):
                samples.append({'l': os.path.join(l_folder, f), 'r': r, 'd': d})
    return samples


class TartanAirDS(Dataset):
    def __init__(self, root, augment=True):
        self.samples = parse_tartan(root)
        self.augment = augment
        print(f"   TartanAir {root}: {len(self.samples)} Paare")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        s = self.samples[i]
        l, r = cv2.imread(s['l']), cv2.imread(s['r'])
        if l is None or r is None:
            return self[(i + 1) % len(self)]
        size = (CONFIG['img_width'], CONFIG['img_height'])
        l, r = cv2.resize(l, size), cv2.resize(r, size)
        depth = np.load(s['d']).astype(np.float32)
        if depth.shape != (size[1], size[0]):
            depth = cv2.resize(depth, size, interpolation=cv2.INTER_NEAREST)
        out = stereo_sample(l, r, depth, CONFIG['tartan_fx'], CONFIG['tartan_fx'] * CONFIG['tartan_baseline'],
                            self.augment)
        out['src'] = 'tartan'
        return out


def frame_index(folder):
    """{Bildnummer: Pfad} – Namen nach dem Entpacken nicht ganz sicher, daher über die führenden Ziffern."""
    res = {}
    for f in glob.glob(os.path.join(folder, '*.png')):
        b = os.path.basename(f)
        num = b.split('_')[0]
        if num.isdigit():
            res[int(num)] = f
    return res


def tg_trajectories(root, report=False):
    """[T6] (Umgebung, Ordner) aller geladenen TartanGround-Trajektorien mit L/R/Tiefe.
    [1.11] report=True: gefundene/verworfene Trajektorien ausgeben, Warnung bei < 10."""
    out, skipped = [], []
    for d in sorted(glob.glob(os.path.join(root, '*', 'Data_*', 'P*'))):
        subs = {k: os.path.join(d, k) for k in ('image_lcam_front', 'image_rcam_front', 'depth_lcam_front')}
        if all(os.path.isdir(p) for p in subs.values()):
            out.append((os.path.relpath(d, root).split(os.sep)[0], d))
        else:
            skipped.append((os.path.relpath(d, root), [k for k, p in subs.items() if not os.path.isdir(p)]))
    if report:
        print(f"   TartanGround {root}: {len(out)} vollständige Trajektorien in "
              f"{len({e for e, _ in out})} Umgebungen, {len(skipped)} verworfen")
        for rel, miss in skipped[:5]:
            print(f"      verworfen: {rel} (fehlt: {', '.join(miss)})")
        if len(out) < 10:
            print(f"   ⚠️ Nur {len(out)} TartanGround-Trajektorien – tg_root prüfen "
                  f"(z. B. /mnt/h/datasets/TartanGround)")
    return out


class TartanGroundDS(Dataset):
    """[T6] 640×640, 90°, B = 0,25 m → Mitte cw×ch → 640×480 (fx = 320·640/cw)."""

    def __init__(self, root, holdout, augment=True):
        trajs = tg_trajectories(root, report=not holdout) if root and os.path.isdir(root) else []   # [1.11]
        envs = sorted({e for e, _ in trajs})
        hold = {e for i, e in enumerate(envs) if i % CONFIG['tg_holdout_every'] == 0}
        use = [(e, d) for e, d in trajs if (e in hold) == holdout]
        self.samples = []
        for e, d in use:
            L = frame_index(os.path.join(d, 'image_lcam_front'))
            R = frame_index(os.path.join(d, 'image_rcam_front'))
            D = frame_index(os.path.join(d, 'depth_lcam_front'))
            self.samples += [{'l': L[k], 'r': R[k], 'd': D[k]} for k in sorted(set(L) & set(R) & set(D))]
        self.augment = augment
        cw, ch = CONFIG['tg_crop']
        self.fx = 320.0 * CONFIG['img_width'] / cw
        self.fB = self.fx * 0.25
        print(f"   TartanGround {'Holdout' if holdout else 'Training'}: {len(use)} Trajektorien aus "
              f"{len({e for e, _ in use})} Umgebungen, {len(self.samples)} Paare, fx {self.fx:.1f}")

    def __len__(self):
        return len(self.samples)

    def _crop(self, a, interp):
        cw, ch = CONFIG['tg_crop']
        H, W = a.shape[:2]
        y0, x0 = (H - ch) // 2, (W - cw) // 2
        return cv2.resize(a[y0:y0 + ch, x0:x0 + cw], (CONFIG['img_width'], CONFIG['img_height']),
                          interpolation=interp)

    def __getitem__(self, i):
        s = self.samples[i]
        l, r, depth = cv2.imread(s['l']), cv2.imread(s['r']), read_depth_png(s['d'])
        if l is None or r is None or depth is None:
            return self[(i + 1) % len(self)]
        l, r = self._crop(l, cv2.INTER_LINEAR), self._crop(r, cv2.INTER_LINEAR)
        depth = self._crop(depth, cv2.INTER_NEAREST)
        out = stereo_sample(l, r, depth, self.fx, self.fB, self.augment, CONFIG['tg_scene_scale'])   # [1.8]
        out['src'] = 'tg'
        return out


class CocoDS(Dataset):
    """Unverändert aus V5_2-Phase-1 (COCO, 40 Roboterklassen + unknown, Pseudo-Labels falls vorhanden)."""

    def __init__(self, root):
        from pycocotools.coco import COCO
        pseudo = os.path.join(root, 'annotations', 'instances_train2017_robot41_pseudo.json')
        ann = pseudo if os.path.exists(pseudo) else os.path.join(root, 'annotations', 'instances_train2017.json')
        print(f"   COCO: {ann}")
        with contextlib.redirect_stdout(io.StringIO()):
            coco = COCO(ann)
        self.samples = []
        for img_id in coco.getImgIds():
            info = coco.loadImgs(img_id)[0]
            p = os.path.join(root, 'train2017', info['file_name'])
            if not os.path.exists(p):
                continue
            boxes = []
            for a in coco.loadAnns(coco.getAnnIds(imgIds=img_id)):
                x, y, w, h = a['bbox']
                iw, ih = info['width'], info['height']
                if w / iw > 0.001 and h / ih > 0.001:
                    boxes.append([map_coco_to_robot(a['category_id']), (x + w / 2) / iw, (y + h / 2) / ih,
                                  w / iw, h / ih])
            self.samples.append({'l': p, 'b': boxes or None})
        print(f"   COCO: {len(self.samples)} Bilder")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        s = self.samples[i]
        img = cv2.imread(s['l'])
        if img is None:
            return self[(i + 1) % len(self)]
        img = cv2.resize(img, (CONFIG['img_width'], CONFIG['img_height']))
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
        rgb = torch.from_numpy(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)).permute(2, 0, 1).float() / 255.0
        det = torch.zeros((0, 5))
        if s['b']:
            b = np.array(s['b'], dtype=np.float32)
            b = b[(b[:, 3] > 1e-4) & (b[:, 4] > 1e-4)]
            if len(b):
                b[:, 1:] = np.clip(b[:, 1:], 0.0, 1.0)
                det = torch.from_numpy(b)
        return {'left': torch.from_numpy((gray - GRAY_MEAN) / GRAY_STD).unsqueeze(0), 'right': None,
                'teacher': (rgb - IMAGENET_MEAN) / IMAGENET_STD, 'disp': None, 'seg': None, 'normals': None,
                'normals_valid': None, 'det': det, 'src': 'coco', 'near5': None}


def hexapod_collate(batch):
    out = {'left': torch.stack([b['left'] for b in batch]),
           'teacher': torch.stack([b['teacher'] for b in batch])}
    for k in ('right', 'disp', 'seg', 'normals', 'normals_valid', 'near5'):
        out[k] = torch.stack([b[k] for b in batch]) if batch[0][k] is not None else None
    out['det'] = [b['det'] for b in batch] if batch[0]['det'] is not None else None
    return out


def infinite_loader(loader):
    while True:
        for batch in loader:
            yield batch


# %% SegFormer-Teacher für die Seg-Labels (unverändert aus V5_2-Phase-1)
def load_seg_teacher():
    from transformers import SegformerForSemanticSegmentation
    m = SegformerForSemanticSegmentation.from_pretrained("nvidia/segformer-b2-finetuned-ade-512-512").to(DEVICE).eval()
    for p in m.parameters():
        p.requires_grad = False
    return m


ade_to_seg6_map = torch.full((256,), 255, dtype=torch.long)   # [1.6] vorher 3: ungelistet = Hindernis
ade_to_seg6_map[255] = 255
ade_to_seg6_map[5] = 255
for idx in [3, 6, 11, 28, 52, 54]:            # floor, road, sidewalk [1.6], rug, path, runway [1.6]
    ade_to_seg6_map[idx] = 0
for idx in [9, 13, 29, 46, 91, 94]:           # [1.6] grass, earth, field, sand, dirt track, land → TERRAIN
    ade_to_seg6_map[idx] = 5
for idx in [53, 59, 121]:                     # [1.3] stairs, stairway, step (vorher 53, 96 – 59/121 fehlten)
    ade_to_seg6_map[idx] = 1
for idx in [0, 1, 8, 14, 25, 32]:
    ade_to_seg6_map[idx] = 2
for idx in [12, 15, 19, 20, 21, 23, 63, 64, 97, 116, 4, 7, 10, 24, 38, 42, 43, 68, 89, 115, 96]:
    ade_to_seg6_map[idx] = 3                  # [1.3] 96 escalator → OBSTACLE (SLARC steigt keine Rolltreppe)
# [1.6] vorher über den Standardwert OBSTACLE: bannister, Wasser, Möbel und Objekte, deren Oberseite geometrisch eben ist
for idx in [95, 17, 26, 30, 31, 33, 34, 35, 36, 37, 39, 41, 44, 45, 47, 49, 50, 55, 56, 60, 62, 65, 69, 70, 71, 73,
            74, 75, 76, 77, 78, 80, 83, 87, 88, 93, 99, 107, 109, 110, 111, 112, 114, 117, 118, 122, 126, 127, 128,
            129, 132, 136, 138, 145, 146]:
    ade_to_seg6_map[idx] = 3
for idx in [2, 16]:
    ade_to_seg6_map[idx] = 4
for idx in [9, 13, 29, 46, 110]:
    ade_to_seg6_map[idx] = 5


def fuse_seg_teacher_gpu(teacher_model, geo_seg, teacher_input, near=None):
    if geo_seg is None or teacher_input is None or teacher_model is None:
        return geo_seg
    amap = ade_to_seg6_map.to(geo_seg.device)
    with torch.no_grad():
        with torch.amp.autocast('cuda', enabled=DEVICE.type == 'cuda', dtype=torch.float16):
            px = F.interpolate(teacher_input, size=(512, 512), mode='bilinear', align_corners=False)
            pred_small = teacher_model(pixel_values=px).logits.argmax(dim=1)
        pred = F.interpolate(pred_small.unsqueeze(1).float(), size=geo_seg.shape[1:], mode='nearest').squeeze(1).long()
        t = amap[pred]
        mapped = t != 255
        m = geo_seg.clone()
        m[mapped & (geo_seg == 0) & (t == 3)] = 3
        m[mapped & (geo_seg == 0) & (t == 5)] = 5
        m[mapped & (t == 4)] = 4
        hole = (geo_seg == 4) & mapped & (t < 4)
        m[hole] = t[hole]
        if near is not None:                  # [1.3] Regel 5: ganze Treppe, nur in Reichweite und auf Geometrie
            stair = (t == 1) & ((geo_seg == 0) | (geo_seg == 2) | (geo_seg == 3)) & near.bool()
            m[stair] = 1
        return m


# %% Loss (Basis V210HexapodLoss aus V5_2-Phase-1, Stereo-Teil: T3–T5)
class SimpleYOLOLoss(nn.Module):
    """Unverändert aus V5_2-Phase-1."""

    def __init__(self, num_classes, stride):
        super().__init__()
        self.num_classes, self.stride = num_classes, stride

    def _get_targets(self, targets, cls_preds, reg_preds):
        B, _, H, W = cls_preds.shape
        device = cls_preds.device
        cls_t, reg_t = torch.zeros_like(cls_preds), torch.zeros_like(reg_preds)
        obj_mask = torch.zeros((B, 1, H, W), device=device)
        bt = []
        for b in range(B):
            if targets[b].numel() > 0:
                t = targets[b].clone()
                bt.append(torch.cat([torch.full((t.shape[0], 1), b, device=device, dtype=t.dtype), t], dim=1))
        if not bt:
            return cls_t, reg_t, obj_mask
        gt = torch.cat(bt, dim=0)
        b_idx, cls_id = gt[:, 0].long(), gt[:, 1].long()
        gx, gy, gw, gh = gt[:, 2] * W, gt[:, 3] * H, gt[:, 4] * W, gt[:, 5] * H
        ix, iy = gx.long(), gy.long()
        offsets = torch.tensor([[0, 0], [-1, 0], [1, 0], [0, -1], [0, 1]], device=device, dtype=torch.long)
        nx = (ix.unsqueeze(1) + offsets[:, 0].unsqueeze(0)).flatten()
        ny = (iy.unsqueeze(1) + offsets[:, 1].unsqueeze(0)).flatten()
        rep = lambda v: v.repeat_interleave(5)
        b_r, c_r, gx_r, gy_r, gw_r, gh_r = map(rep, (b_idx, cls_id, gx, gy, gw, gh))
        v = (nx >= 0) & (nx < W) & (ny >= 0) & (ny < H) & (c_r >= 0) & (c_r < cls_preds.shape[1])
        b_v, c_v, nx_v, ny_v = b_r[v], c_r[v], nx[v], ny[v]
        obj_mask[b_v, 0, ny_v, nx_v] = 0.8
        obj_mask[b_idx, 0, iy.clamp(0, H - 1), ix.clamp(0, W - 1)] = 1.0
        reg_t[b_v, 0, ny_v, nx_v] = gx_r[v] - nx_v
        reg_t[b_v, 1, ny_v, nx_v] = gy_r[v] - ny_v
        reg_t[b_v, 2, ny_v, nx_v] = torch.log(torch.clamp(gw_r[v], min=1e-4))
        reg_t[b_v, 3, ny_v, nx_v] = torch.log(torch.clamp(gh_r[v], min=1e-4))
        cls_t[b_v, c_v, ny_v, nx_v] = 1.0
        return cls_t, reg_t, obj_mask

    @staticmethod
    def focal(inputs, targets, alpha, gamma):
        p = torch.sigmoid(inputs)
        ce = F.binary_cross_entropy_with_logits(inputs, targets, reduction='none')
        p_t = p * targets + (1 - p) * (1 - targets)
        loss = ce * ((1 - p_t) ** gamma)
        return (alpha * targets + (1 - alpha) * (1 - targets)) * loss

    def forward(self, preds, targets):
        reg_p, obj_p, cls_p = preds[:, :4], preds[:, 4:5], preds[:, 5:]
        cls_t, reg_t, obj_mask = self._get_targets(targets, cls_p, reg_p)
        n_t = obj_mask.sum().item()
        with torch.no_grad():
            flat = torch.sigmoid(obj_p).view(obj_p.size(0), -1)
            top10 = flat.topk(min(10, flat.size(1)), dim=1).values.mean().item()
        if n_t == 0:
            return {'total': torch.tensor(0.0, requires_grad=True, device=preds.device), 'box': 0.0, 'obj': 0.0,
                    'cls': 0.0, 'num_targets': 0, 'top10_conf': top10}
        num_pos = torch.clamp(obj_mask.sum(), min=1.0)
        l_obj = self.focal(obj_p, obj_mask, 0.80, 3.0).sum() / num_pos
        pos = obj_mask.squeeze(1).bool()
        p, t = reg_p.permute(0, 2, 3, 1)[pos], reg_t.permute(0, 2, 3, 1)[pos]
        pw, ph = torch.exp(torch.clamp(p[:, 2], max=6.0)), torch.exp(torch.clamp(p[:, 3], max=6.0))
        tw, th = torch.exp(t[:, 2]), torch.exp(t[:, 3])
        px1, py1, px2, py2 = p[:, 0] - pw / 2, p[:, 1] - ph / 2, p[:, 0] + pw / 2, p[:, 1] + ph / 2
        tx1, ty1, tx2, ty2 = t[:, 0] - tw / 2, t[:, 1] - th / 2, t[:, 0] + tw / 2, t[:, 1] + th / 2
        inter = torch.clamp(torch.min(px2, tx2) - torch.max(px1, tx1), min=0) * \
            torch.clamp(torch.min(py2, ty2) - torch.max(py1, ty1), min=0)
        union = pw * ph + tw * th - inter + 1e-4
        enc = torch.clamp(torch.max(px2, tx2) - torch.min(px1, tx1), min=0) * \
            torch.clamp(torch.max(py2, ty2) - torch.min(py1, ty1), min=0) + 1e-4
        l_box = (1.0 - (inter / union - (enc - union) / enc)).sum() / num_pos
        l_cls = (self.focal(cls_p, cls_t, 0.5, 2.0) * obj_mask).sum() / num_pos
        return {'total': 3.0 * l_box + 5.0 * l_obj + l_cls, 'box': l_box.item(), 'obj': l_obj.item(),
                'cls': l_cls.item(), 'num_targets': n_t, 'top10_conf': top10}


class EdgeAwareSmoothnessLoss(nn.Module):
    def forward(self, disp, img):
        disp = disp / (disp.mean(2, True).mean(3, True) + 1e-7)
        gdx = torch.abs(disp[:, :, :, :-1] - disp[:, :, :, 1:])
        gdy = torch.abs(disp[:, :, :-1, :] - disp[:, :, 1:, :])
        gix = torch.exp(-torch.mean(torch.abs(img[:, :, :, :-1] - img[:, :, :, 1:]), 1, keepdim=True))
        giy = torch.exp(-torch.mean(torch.abs(img[:, :, :-1, :] - img[:, :, 1:, :]), 1, keepdim=True))
        return torch.mean(gdx * gix) + torch.mean(gdy * giy)


class NormalsLoss(nn.Module):
    def forward(self, pred, gt, valid_mask):
        gt = gt * valid_mask
        H, W = gt.shape[-2:]
        gt = F.interpolate(F.interpolate(gt, scale_factor=0.25, mode='area'), size=(H, W), mode='bilinear',
                           align_corners=False)
        gt = F.normalize(gt, dim=1, eps=1e-6)
        pred = F.normalize(pred, dim=1, eps=1e-6)                       # [1.12] auch für normals_raw
        cos = torch.clamp((pred * gt).sum(dim=1, keepdim=True), -1.0 + 1e-6, 1.0 - 1e-6)
        return (torch.acos(cos) * valid_mask).sum() / (valid_mask.sum() + 1e-6)


class SobelEdgeLoss(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer('sx', torch.tensor([[-1., 0., 1.], [-2., 0., 2.], [-1., 0., 1.]]).view(1, 1, 3, 3))
        self.register_buffer('sy', torch.tensor([[-1., -2., -1.], [0., 0., 0.], [1., 2., 1.]]).view(1, 1, 3, 3))

    def forward(self, pred, target, mask):
        e = lambda x: torch.abs(F.conv2d(x, self.sx, padding=1)) + torch.abs(F.conv2d(x, self.sy, padding=1))
        loss = F.l1_loss(e(pred), e(target), reduction='none') * mask.float()
        return loss.sum() / (mask.sum() + 1e-4)


class V53HexapodLoss(nn.Module):
    """V210HexapodLoss (EMA-Gewichtung, Seg, Normalen, YOLO unverändert); Stereo mit T3–T5."""

    def __init__(self, config):
        super().__init__()
        self.cfg = config
        self.yolo = nn.ModuleList([SimpleYOLOLoss(config['num_det_classes'], s) for s in (8, 16, 32)])
        self.smooth_loss = EdgeAwareSmoothnessLoss()
        self.normals_loss = NormalsLoss()
        self.sobel_loss = SobelEdgeLoss()
        self.seg_ce = nn.CrossEntropyLoss(weight=torch.tensor(config['seg_class_weights']), ignore_index=255)
        w = list(config['seg_class_weights'])                                       # [1.15] 5 Klassen
        self.seg_ce5 = nn.CrossEntropyLoss(weight=torch.tensor([w[0], w[1], max(w[2], w[3]), w[4], w[5]]),
                                           ignore_index=255)
        self.register_buffer('lap_kernel', torch.tensor([[0., 1., 0.], [1., -4., 1.], [0., 1., 0.]]).view(1, 1, 3, 3))
        for n in ('stereo', 'yolo', 'seg', 'normals'):
            self.register_buffer(f'ema_{n}', torch.tensor(1.0))
        self.ema_decay, self.ema_initialized = 0.99, False
        self.priority = {'stereo': 3.0, 'yolo': 3.0, 'seg': 1.0, 'normals': 1.0}

    def _update_ema(self, name, value):
        ema = getattr(self, f'ema_{name}')
        if torch.isnan(value) or torch.isinf(value):
            return
        if not self.ema_initialized:
            ema.fill_(value.clamp(max=10.0))
        else:
            ema.mul_(self.ema_decay).add_(value * (1.0 - self.ema_decay))

    def bin_weight(self, gt_full):
        w = torch.ones_like(gt_full)
        for lo, hi, wt in self.cfg['bin_weights']:
            w = torch.where((gt_full >= lo) & (gt_full < hi), torch.full_like(gt_full, wt), w)
        return w

    @staticmethod
    def reachable(gt, scale):
        """[1.3] Pixel, deren Partner im rechten Bild liegen kann: x_voll − d_voll ≥ 0."""
        W = gt.shape[-1]
        x_full = (torch.arange(W, device=gt.device, dtype=gt.dtype) + 0.5) / scale
        return (x_full.view(1, 1, 1, W) - gt / scale) >= 0

    def distribution_loss(self, prob, gt_full):
        """[T3] Kreuzentropie gegen zwei Nachbarstufen (linear geteilt) auf s8; gt_full in Vollbild-px."""
        g = F.interpolate(gt_full, size=prob.shape[-2:], mode='nearest') / 8.0
        D = prob.shape[1]
        m = (g > 0) & (g <= D - 1) & self.reachable(g, 1.0 / 8.0)          # [1.3]
        if m.sum() == 0:
            return None
        lo = torch.clamp(g.floor(), 0, D - 1)
        hi = torch.clamp(lo + 1, 0, D - 1)
        w_hi = (g - lo).clamp(0, 1)
        logp = torch.log(prob.float().clamp(min=1e-6))
        ce = -((1 - w_hi) * logp.gather(1, lo.long()) + w_hi * logp.gather(1, hi.long()))
        w = self.bin_weight(g * 8.0)
        return (ce * w)[m].sum() / w[m].sum()

    def stereo(self, disp_pred, gt_disp_full, seg_pred, normals_pred, left_img, coarse_disp, prob, logs):
        gt_full = gt_disp_full if gt_disp_full.dim() == 4 else gt_disp_full.unsqueeze(1)
        scale = disp_pred.shape[-1] / gt_full.shape[-1]
        gt = F.interpolate(gt_full, size=disp_pred.shape[-2:], mode='nearest') * scale
        mask = (gt > 0) & (gt < self.cfg['max_disp_pixel'] * scale) & self.reachable(gt, scale)   # [1.3]
        if mask.sum() == 0:
            return None
        w = self.bin_weight(gt / scale)                                        # [T4] Gewicht je Bereich
        err = torch.abs(disp_pred - gt) if self.cfg['stereo_l1'] else \
            F.smooth_l1_loss(disp_pred, gt, beta=0.5, reduction='none')
        l_stereo = (err * w)[mask].sum() / w[mask].sum()
        logs['Loss_Raw/stereo_base'] = l_stereo.item()

        mf = mask.float()
        with torch.no_grad():
            eroded = F.avg_pool2d(mf, 3, 1, 1) > 0.99
        if eroded.sum() > 0:
            pl = F.conv2d(disp_pred, self.lap_kernel, padding=1)
            gl = F.conv2d(gt, self.lap_kernel, padding=1)
            loss_lap = torch.mean(torch.clamp(torch.abs(pl[eroded] - gl[eroded]), max=5.0))
            l_stereo = l_stereo + 0.05 * loss_lap
            logs['Loss_Raw/stereo_laplacian'] = loss_lap.item()
            sob = torch.clamp(self.sobel_loss(disp_pred, gt, eroded), max=2.0)
            l_stereo = l_stereo + 0.1 * sob
            logs['Loss_Raw/stereo_sobel'] = sob.item()
            plane = eroded & (torch.abs(gl) / scale < self.cfg['plane_thr_px'])  # [T5] eben laut GT
            if plane.sum() > 0:
                l_plane = torch.mean(torch.clamp(torch.abs(pl[plane]) / scale, max=5.0))
                l_stereo = l_stereo + self.cfg['plane_smooth_w'] * l_plane
                logs['Loss_Raw/stereo_plane'] = l_plane.item()

        if seg_pred is not None:
            with torch.no_grad():
                sky = (torch.argmax(F.interpolate(seg_pred, size=disp_pred.shape[-2:], mode='bilinear',
                                                  align_corners=False), dim=1) == 4).unsqueeze(1)
            if sky.sum() > 0:
                l_sky = torch.mean(torch.clamp(torch.abs(disp_pred), max=2.0)[sky])
                l_stereo = l_stereo + 1.0 * l_sky
                logs['Loss_Raw/stereo_sky_penalty'] = l_sky.item()

        if normals_pred is not None and left_img is not None:
            H, W = disp_pred.shape[-2:]
            n4 = F.normalize(F.interpolate(normals_pred, size=(H, W), mode='bilinear', align_corners=False), dim=1)
            img4 = F.interpolate(left_img, size=(H, W), mode='bilinear', align_corners=False)
            l_geo, l_img = self.smooth_loss(disp_pred, n4), self.smooth_loss(disp_pred, img4)
            l_stereo = l_stereo + torch.clamp(l_stereo.detach() * 0.005, max=0.01) * l_geo + \
                torch.clamp(l_stereo.detach() * 0.001, max=0.003) * l_img

        if coarse_disp is not None:
            g8 = F.interpolate(gt_full, size=coarse_disp.shape[-2:], mode='nearest') / 8.0
            m8 = (g8 > 0) & (g8 < 24)
            if m8.sum() > 0:
                l_aux = F.smooth_l1_loss(coarse_disp[m8], g8[m8], beta=0.5)
                l_stereo = l_stereo + 0.1 * l_aux
                logs['Loss_Raw/stereo_aux'] = l_aux.item()

        if prob is not None and self.cfg['dist_loss_w'] > 0:                   # [T3]
            l_dist = self.distribution_loss(prob, gt_full)
            if l_dist is not None:
                l_stereo = l_stereo + self.cfg['dist_loss_w'] * l_dist
                logs['Loss_Raw/stereo_dist'] = l_dist.item()

        with torch.no_grad():
            e = torch.abs(disp_pred - gt)[mask] / scale
            logs['Metrics/Stereo_Bad_3px_Ratio'] = (e > 3.0).float().mean().item()
            near = mask & (gt / scale >= 32)
            if near.sum() > 0:
                logs['Metrics/Stereo_Bad_3px_Near32'] = ((torch.abs(disp_pred - gt) / scale)[near] > 3).float().mean().item()
        return l_stereo

    def forward(self, preds, targets, left_img=None, coarse_disp=None, prob=None):
        disp_pred, seg_pred, det_pred, _, normals_pred = preds
        task, logs = {}, {}
        if disp_pred is not None and targets.get('disp') is not None:
            l = self.stereo(disp_pred, targets['disp'], seg_pred, normals_pred, left_img, coarse_disp, prob, logs)
            if l is not None:
                task['stereo'] = l
                logs['Loss_Raw/stereo'] = l.item()
        if normals_pred is not None and targets.get('normals') is not None:
            gn, vm = targets['normals'], targets['normals_valid']
            if normals_pred.shape[-2:] != gn.shape[-2:]:
                gn = F.normalize(F.interpolate(gn, size=normals_pred.shape[-2:], mode='bilinear',
                                               align_corners=False), dim=1, eps=1e-6)
                vm = F.interpolate(vm, size=normals_pred.shape[-2:], mode='nearest')
            ln = self.normals_loss(normals_pred, gn, vm)
            if V5.get('normals_raw'):                                   # [1.12] Länge nahe 1
                lnorm = ((normals_pred.float().norm(dim=1) - 1.0) ** 2).mean()
                logs['Loss_Raw/normals_norm'] = lnorm.item()
                ln = ln + CONFIG['normals_norm_w'] * lnorm
            task['normals'] = ln
            logs['Loss_Raw/normals'] = ln.item()
        if seg_pred is not None and targets.get('seg') is not None:
            gs = targets['seg']
            sp = F.interpolate(seg_pred, size=gs.shape[-2:], mode='bilinear', align_corners=False) \
                if seg_pred.shape[-2:] != gs.shape[-2:] else seg_pred
            if CONFIG.get('seg_merge_wall_obstacle'):                   # [1.15]
                sp5, gs5 = merge_seg_logits(sp), merge_seg_labels(gs)
                ls = self.seg_ce5(sp5, gs5)
            else:
                ls = self.seg_ce(sp, gs)
            task['seg'] = ls
            logs['Loss_Raw/seg_ce'] = ls.item()
        if det_pred is not None and targets.get('det') is not None:
            r = [y(p, targets['det']) for y, p in zip(self.yolo, det_pred)]
            ly = sum(x['total'] for x in r) / 3.0
            task['yolo'] = ly
            logs['Loss_Raw/yolo'] = ly.item()
            for k in ('box', 'obj', 'cls'):
                logs[f'Loss_Raw/yolo_{k}'] = float(sum(float(x[k]) for x in r) / 3.0)
            logs['Metrics/YOLO_Top10_Conf'] = sum(x['top10_conf'] for x in r) / 3.0
        with torch.no_grad():
            for n, v in task.items():
                self._update_ema(n, v.detach())
            self.ema_initialized = True
        parts = []
        for n, v in task.items():
            ema = getattr(self, f'ema_{n}').clamp(min=1e-6)
            wgt = (self.priority[n] / ema).clamp(min=0.5, max=10.0)
            parts.append(wgt * v)
            logs[f'Weights/Effective_{n}'] = wgt.item()
        total = sum(parts) if parts else torch.tensor(0.0, device=DEVICE, requires_grad=True)
        if torch.isnan(total) or torch.isinf(total):
            total = torch.tensor(0.0, device=DEVICE, requires_grad=True)
        logs['Loss/Total_Weighted'] = total.item()
        return total, logs


# %% Modell, Gewichte, T10, T11
def apply_disp_steps():
    """[1.12] max_disp_pixel und bin_weights an V5['disp_steps'] anpassen (vor allem anderen)."""
    D = V5.get('disp_steps')
    if not D or int(D) == 24:
        return
    CONFIG['internal_disp_steps'] = int(D)
    CONFIG['max_disp_pixel'] = 8 * int(D)
    bw = list(CONFIG['bin_weights'])
    lo, _, w = bw[-1]
    bw[-1] = (lo, 8 * int(D) + 1, w)
    CONFIG['bin_weights'] = bw
    print(f"   Disparitätsstufen {D}: max_disp_pixel {CONFIG['max_disp_pixel']}, letzter Bereich {bw[-1]}")


def build_model():
    apply_disp_steps()                                                  # [1.12]
    scratch = not CONFIG.get('init_checkpoint')                         # [1.12] Neutraining
    reset = bool(CONFIG.get('backbone_reset')) or scratch               # [1.10]
    cfg = {**fh.CONFIG, 'deploy': False, 'v5': {**V5, 'feat_norm_eps': 1e-4 if V5['feat_norm_eps'] == 'auto'
                                                       else float(V5['feat_norm_eps']),
                                                'backbone_pretrained': reset}}
    cfg['internal_disp_steps'] = CONFIG['internal_disp_steps']        # [1.12]
    with contextlib.redirect_stdout(io.StringIO()):
        model = fh.FusedHexapodModel(cfg)
    if scratch:                                                         # [1.12]
        print(f"   Neutraining: Backbone {V5.get('backbone', 'mnv2_140')} mit ImageNet-Gewichten, "
              f"alles andere zufällig ({sum(p.numel() for p in model.parameters()) / 1e6:.1f} M Parameter)")
        model.stereo_head.impl = 'factored'
        return model.to(DEVICE)
    ck = torch.load(CONFIG['init_checkpoint'], map_location='cpu', weights_only=False)
    sd = ck.get('model_state_dict', ck.get('model_state', ck))
    if reset:                                                           # [1.10] Backbone/Aligner nicht laden
        sd = {k: v for k, v in sd.items() if not k.startswith(('backbone.', 'aligner.'))}
        print(f"   Backbone {V5.get('backbone', 'mnv2_140')} ({fh.BACKBONES[V5.get('backbone', 'mnv2_140')]}) "
              f"mit ImageNet-Gewichten, Aligner neu: {model.aligner}")
    sd_orig = sd
    sd, widened = widen_state_dict(model, sd)                           # [1.18] breitere Köpfe
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        fh.load_state_smart(model, sd)
    print("   " + buf.getvalue().strip().replace("\n", "\n   "))
    if widened:
        print(f"   [1.18] verbreitert übernommen: {len(widened)} Tensoren (z. B. {widened[0]})")
    missing = [k for k in model.state_dict() if k not in sd and 'coords' not in k and 'disp_reg' not in k
               and not (reset and k.startswith(('backbone.', 'aligner.')))]                  # [1.10]
    new_seg = [k for k in missing if k.startswith('seg_head.') and ('decoder' in k or 'aspp' in k)]   # [1.18]
    if new_seg:
        print(f"   [1.18] Seg-Erweiterung neu: {len(new_seg)} Tensoren (Ausgang startet bei 0)")
        missing = [k for k in missing if k not in new_seg]
    new = [k for k in missing if 'cost_hourglass' in k]
    new_cu = [k for k in missing if k.startswith('convex_up.')]          # [1.7]
    if new_cu:
        print(f"   Konvexes Hochskalieren neu: {len(new_cu)} Tensoren (startet wie bilinear)")
    new_c4 = [k for k in missing if '.convex.' in k]                     # [1.9]
    if new_c4:
        print(f"   Konvexes Hochskalieren s8→s4 neu: {len(new_c4)} Tensoren (startet wie bilinear)")
    new_cu = new_cu + new_c4
    missing = [k for k in missing if k not in new_cu]
    if len(missing) != len(new):
        print(f"   ⚠️ fehlend außer Hourglass: {[k for k in missing if k not in new][:5]}")
    print(f"   Hourglass neu: {len(new)} Tensoren" + (" (startet neutral)" if new else " – mitgeladen"))
    vc = ck.get('v5_config') or {}                                      # [1.6] Start von V5.3: eps übernehmen
    if V5['feat_norm_eps'] == 'auto' and 'feat_norm_eps' in vc:
        model.stereo_head.feat_norm_eps = float(vc['feat_norm_eps'])
        model.eps_from_checkpoint = True
        print(f"   eps aus dem Checkpoint: {model.stereo_head.feat_norm_eps:.4f}")
    model.stereo_head.impl = 'factored'                                 # [1.3] exakt wie slices, schneller
    if CONFIG.get('refine_nearest'):                                    # [1.9]
        model.stereo_head.stereo_refine_s4.deploy = True
        print("   Refiner: nearest (wie Export bis fused_hexapod_v5 1.10)")
    model = model.to(DEVICE)
    if widened or new_seg:                                              # [1.18] Start = Checkpoint?
        check_function_preserved(model, sd_orig, vc)
    return model


def widen_state_dict(model, sd):
    """[1.18] Gewichte aus schmaleren Schichten übernehmen, ohne die Funktion zu ändern.

    Für jeden Tensor, dessen Form im Modell größer ist: Startwerte des Modells (Init) als Grundlage,
    alte Werte in die vorderen Kanäle; bei Faltungen werden die neuen Eingangskanäle der alten Ausgänge auf 0
    gesetzt (alte Ausgänge rechnen wie vorher), neue Ausgänge behalten ihre zufällige Init. Die nachfolgende
    Schicht sieht die neuen Kanäle mit Gewicht 0 → Ausgabe unverändert. BN der neuen Kanäle: Init (1/0/0/1).
    CoordConv hängt y/x hinten an: die beiden letzten Eingänge wandern ans neue Ende.
    """
    msd = model.state_dict()
    coord = {f'{n}.conv.weight' for n, m in model.named_modules(remove_duplicate=False)
             if isinstance(m, fh.CoordConv2d)}
    out, widened = dict(sd), []
    for k, v in sd.items():
        if k not in msd or msd[k].shape == v.shape or msd[k].dim() != v.dim() or v.dim() not in (1, 4):
            continue
        new = msd[k].detach().clone().to(v.dtype)
        if any(a < b for a, b in zip(new.shape, v.shape)):
            continue                                                    # schmaler als vorher: nicht hier
        if v.dim() == 1:
            new[:v.shape[0]] = v
        else:
            o0, i0 = v.shape[:2]
            dst = list(range(i0 - 2)) + [new.shape[1] - 2, new.shape[1] - 1] if k in coord else list(range(i0))
            new[:o0] = 0
            new[:o0, dst] = v
        out[k] = new
        widened.append(k)
    return out, widened


@torch.no_grad()
def check_function_preserved(model, sd, vc):
    """[1.18] Modell in alter Form (v5_config des Checkpoints) gegen das erweiterte: gleiche Ausgaben?"""
    v5_old = {**V5, **vc, 'backbone_pretrained': False}
    for k in ('seg_decoder', 'seg_disp_input', 'seg_aspp', 'fpn_ch', 'yolo_width'):
        v5_old[k] = vc.get(k)                                           # fehlt im alten Checkpoint → Standard
    cfg = {**fh.CONFIG, 'deploy': False, 'internal_disp_steps': CONFIG['internal_disp_steps'],
           'v5': {**v5_old, 'feat_norm_eps': model.stereo_head.feat_norm_eps}}
    with contextlib.redirect_stdout(io.StringIO()):
        ref = fh.FusedHexapodModel(cfg)
        fh.load_state_smart(ref, {k: v for k, v in sd.items() if k in ref.state_dict()
                                  and ref.state_dict()[k].shape == v.shape})
    ref.stereo_head.impl = model.stereo_head.impl
    ref.stereo_head.feat_norm_eps = model.stereo_head.feat_norm_eps
    ref = ref.to(DEVICE).eval()
    was = model.training
    model.eval()
    g = torch.Generator().manual_seed(0)
    l = torch.randn(2, 1, CONFIG['img_height'], CONFIG['img_width'], generator=g).to(DEVICE)
    r = torch.roll(l, shifts=-8, dims=-1)
    a, b = ref(l, r, use_normals_for_stereo=True), model(l, r, use_normals_for_stereo=True)
    names = ('disp', 'seg', 'disp_s8', 'normals', 'yolo_s8', 'yolo_s16', 'yolo_s32')
    diff = {n: float((x.float() - y.float()).abs().max()) for n, x, y in zip(names, a, b) if x is not None}
    scale = max(float(x.float().abs().max()) for x in a if x is not None)
    worst = max(diff.values())
    print(f"   [1.18] Start gleich Checkpoint? max. Abweichung {worst:.2e} (größter Wert {scale:.1f}): "
          + ", ".join(f"{n} {d:.1e}" for n, d in diff.items()) + (" ✅" if worst < 1e-3 * max(scale, 1) else " ⚠️"))
    model.train(was)
    del ref
    if DEVICE.type == 'cuda':
        torch.cuda.empty_cache()


def apply_head_tuning(model):
    """[1.18] Alles außer der Detection-HEF einfrieren (Gewichte und BN-Statistik) und Stand merken."""
    frozen_mods = [m for n, m in model.named_children() if n not in HEAD_MODULES]
    for n, p in model.named_parameters():
        p.requires_grad_(n.startswith(tuple(f'{h}.' for h in HEAD_MODULES)))
    base_train = model.train

    def train(mode=True):                                               # BN der eingefrorenen Teile bleibt eval
        base_train(mode)
        if mode:
            for m in frozen_mods:
                m.eval()
        return model
    model.train = train
    model.frozen_ref = {k: v.detach().clone().cpu() for k, v in model.state_dict().items()
                        if not k.startswith(tuple(f'{h}.' for h in HEAD_MODULES))}
    n_tr = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"   [1.18] Head-Tuning: lernt {', '.join(HEAD_MODULES)} ({n_tr / 1e6:.2f} M Parameter), "
          f"eingefroren: {', '.join(n for n, _ in model.named_children() if n not in HEAD_MODULES)}")


def frozen_drift(model):
    """[1.18] Größte Änderung der eingefrorenen Tensoren seit dem Start (muss 0 sein)."""
    ref = getattr(model, 'frozen_ref', None)
    if not ref:
        return None
    sd = model.state_dict()
    return max(float((sd[k].detach().cpu().float() - v.float()).abs().max()) if v.numel() else 0.0
               for k, v in ref.items())


def auto_feat_norm_eps(model, loader, n_batches=8, pct=10):
    """[T10] Länge der Merkmale vor der Normierung (reduce_s8) messen, eps = pct-Perzentil."""
    norms = []
    h = model.stereo_head.reduce_s8.register_forward_hook(
        lambda m, i, o: norms.append(o.detach().float().norm(dim=1).flatten().cpu()))
    model.eval()
    with torch.no_grad():
        for i, b in enumerate(loader):
            if i >= n_batches:
                break
            model(b['left'].to(DEVICE), b['right'].to(DEVICE), use_normals_for_stereo=True)
    h.remove()
    v = torch.cat(norms).numpy()
    q = np.percentile(v, [1, 5, 10, 25, 50, 90])
    print(f"   Merkmalslänge reduce_s8 (Perzentile 1/5/10/25/50/90): {np.round(q, 3).tolist()}")
    return float(np.percentile(v, pct))


class AlignerNoise:
    """[T11] Rauschen wie 8-Bit-Quantisierung je Aligner-Ausgang (nur im Training)."""

    def __init__(self, model, prob):
        self.model, self.prob, self.ema = model, prob, [None] * 4
        self.handle = model.aligner.register_forward_hook(self.hook) if model.aligner is not None else None

    def hook(self, module, inp, out):
        if not self.model.training or self.prob <= 0:
            return out
        res = []
        for i, t in enumerate(out):
            m = t.detach().abs().amax().float()
            self.ema[i] = m if self.ema[i] is None else 0.99 * self.ema[i] + 0.01 * m
            if random.random() < self.prob:
                step = 2.0 * self.ema[i] / 255.0
                t = t + (torch.rand_like(t) - 0.5) * step.to(t.dtype)
            res.append(t)
        return tuple(res)


def param_groups(model):
    """[T12] Lernraten je Teil: Backbone langsam, Stereo voll, Hourglass schneller, Rest gebremst."""
    m = CONFIG['lr_mult']
    groups = {'backbone': [], 'aligner': [], 'stereo': [], 'hourglass': [], 'convex': [], 'normals': [], 'seg': [],
              'other': []}
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if name.startswith('backbone.'):
            groups['backbone'].append(p)
        elif name.startswith('aligner.') and 'aligner' in m:              # [1.10]
            groups['aligner'].append(p)
        elif 'cost_hourglass' in name:
            groups['hourglass'].append(p)
        elif (name.startswith('convex_up.') or '.convex.' in name) and 'convex' in m:   # [1.7] [1.9]
            groups['convex'].append(p)
        elif name.startswith(('stereo_head.', 'geo_stem.')):
            groups['stereo'].append(p)
        elif name.startswith('normals_head.') and 'normals' in m:          # [1.5]
            groups['normals'].append(p)
        elif name.startswith('seg_head.') and 'seg' in m:                  # [1.6]
            groups['seg'].append(p)
        else:
            groups['other'].append(p)
    return [{'params': v, 'lr': CONFIG['lr'] * m[k], 'name': k} for k, v in groups.items() if v]


def convex_aux_loss(criterion, d4, gt_full):
    """[1.7] L1 auf disp_s4 (s4-px) gegen GT, mit Bereichsgewichten und ohne unerreichbare Pixel."""
    gt_full = gt_full if gt_full.dim() == 4 else gt_full.unsqueeze(1)
    scale = d4.shape[-1] / gt_full.shape[-1]
    gt = F.interpolate(gt_full, size=d4.shape[-2:], mode='nearest') * scale
    mask = (gt > 0) & (gt < CONFIG['max_disp_pixel'] * scale) & criterion.reachable(gt, scale)
    if mask.sum() == 0:
        return None
    w = criterion.bin_weight(gt / scale)
    return (torch.abs(d4 - gt) * w)[mask].sum() / w[mask].sum()


DECAY = {'start': None}                                                 # [1.13] Startschritt der Abnahme


def lr_factor(step):
    w, n = CONFIG['warmup_steps'], CONFIG['tune_steps']
    if step < w:
        return (step + 1) / w
    if CONFIG.get('lr_schedule') == 'plateau_eval':                     # [1.13]
        dn = CONFIG['decay_steps']
        if DECAY['start'] is None and step >= n - dn:                   # spätestens hier, Ende = tune_steps
            DECAY['start'] = n - dn
            print(f"   📉 Abnahme der Lernrate ab Schritt {DECAY['start']} (Obergrenze tune_steps)")
        if DECAY['start'] is None:
            return 1.0
        t = min(1.0, (step - DECAY['start']) / max(1, dn))
        lo = CONFIG['min_lr_factor']
        return lo + (1 - lo) * 0.5 * (1 + math.cos(math.pi * t))
    return 0.5 * (1 + math.cos(math.pi * min(1.0, (step - w) / max(1, n - w))))


def decay_done(step):
    """[1.13] Abnahme vollständig → Training beenden."""
    return (CONFIG.get('lr_schedule') == 'plateau_eval' and DECAY['start'] is not None
            and step >= DECAY['start'] + CONFIG['decay_steps'])


# %% Auswertung (T12)
def lap4(a):
    out = np.full(a.shape, np.nan, np.float32)
    out[1:-1, 1:-1] = np.abs(a[1:-1, 1:-1] - 0.25 * (a[:-2, 1:-1] + a[2:, 1:-1] + a[1:-1, :-2] + a[1:-1, 2:]))
    return out


def eval_set(ds, n, seed=0, teacher=None):
    if ds is None or len(ds) == 0:
        return []
    idx = np.linspace(0, len(ds) - 1, min(n, len(ds))).astype(int)
    aug = ds.augment
    ds.augment = False
    items = [ds[i] for i in idx]
    ds.augment = aug
    out = []
    for it in items:                                                    # [1.2] Normalen und Seg auf s4
        n = F.interpolate(it['normals'][None], size=(120, 160), mode='area')[0]
        nv = F.interpolate(it['normals_valid'][None], size=(120, 160), mode='area')[0, 0] > 0.99
        out.append({'left': it['left'], 'right': it['right'], 'disp': it['disp'][0].numpy(),
                    'normals': F.normalize(n, dim=0, eps=1e-6).permute(1, 2, 0).numpy(), 'normals_valid': nv.numpy(),
                    'seg': it['seg'].numpy()[2::4, 2::4]})
        if teacher is not None:                                         # [1.3] fusionierte Labels einmal erzeugen
            fused = fuse_seg_teacher_gpu(teacher, it['seg'][None].to(DEVICE), it['teacher'][None].to(DEVICE),
                                         it['near5'][None].to(DEVICE))
            out[-1]['segT'] = fused[0].cpu().numpy()[2::4, 2::4]
    return out


@torch.no_grad()
def evaluate(model, items):
    """bad3, EPE, Nahbereich (≥ 32 / ≥ 64 px), Rauigkeit auf laut GT ebenen Flächen – Vollbild-px, s4-Raster."""
    if not items:
        return {}
    model.eval()
    errs, gts, rough = [], [], []
    angs, seg_p, seg_g, seg_t, seg_p5 = [], [], [], [], []              # [1.2] [1.3] [1.15]
    gny = []                                                            # [1.5] y-Anteil der GT-Normale
    f_err, f_edge, f_cm = [], [], []                                    # [1.7] volle Auflösung
    for b in range(0, len(items), 8):
        part = items[b:b + 8]
        l = torch.stack([p['left'] for p in part]).to(DEVICE)
        r = torch.stack([p['right'] for p in part]).to(DEVICE)
        out = model(l, r, use_normals_for_stereo=True)
        dpred = out[0].float()                                          # [1.7] s4 (s4-px) oder voll (Vollbild-px)
        dfull = (dpred if dpred.shape[-1] == l.shape[-1] else
                 F.interpolate(dpred * (l.shape[-1] / dpred.shape[-1]), size=l.shape[-2:], mode='bilinear',
                               align_corners=False)).cpu().numpy()[:, 0]
        d4 = dfull[:, 2::4, 2::4] if dpred.shape[-1] == l.shape[-1] else dpred.cpu().numpy()[:, 0] * 4.0
        nrm = F.normalize(out[3].float(), dim=1, eps=1e-6).permute(0, 2, 3, 1).cpu().numpy()
        seg = out[1].float()
        if seg.shape[-2:] != (120, 160):
            seg = F.interpolate(seg, size=(120, 160), mode='bilinear', align_corners=False)
        seg5 = merge_seg_logits(seg).argmax(1).cpu().numpy()                          # [1.15]
        seg = seg.argmax(1).cpu().numpy()
        for k, p in enumerate(part):
            nv = p['normals_valid']
            cos = np.clip((nrm[k] * p['normals']).sum(-1), -1, 1)
            angs.append(np.degrees(np.arccos(cos))[nv])
            gny.append(p['normals'][..., 1][nv])
            seg_p.append(seg[k].ravel()); seg_g.append(p['seg'].ravel()); seg_p5.append(seg5[k].ravel())
            if 'segT' in p:
                seg_t.append(p['segT'].ravel())
            g = p['disp'][2::4, 2::4]
            xs4 = (np.arange(160) * 4 + 2)[None, :]
            v = (g > 0) & (g < 192) & (xs4 - g >= 0)
            errs.append((d4[k] - g)[v]); gts.append(g[v])
            rr = lap4(d4[k])[lap4(g) < 0.25]
            rough.append(rr[np.isfinite(rr)])
            gf = p['disp'] if isinstance(p['disp'], np.ndarray) else np.asarray(p['disp'])   # [1.7] voll
            gf = gf.reshape(dfull.shape[-2:])
            xs = np.arange(gf.shape[1])[None, :]
            vf = (gf > 0) & (gf < 192) & (xs - gf >= 0)
            ef = dfull[k] - gf
            f_err.append(ef[vf])
            jump = np.zeros_like(gf, dtype=bool)
            jump[:, 1:] |= np.abs(np.diff(gf, axis=1)) > 2
            jump[1:, :] |= np.abs(np.diff(gf, axis=0)) > 2
            edge = cv2.dilate(jump.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
            me = vf & edge & (gf >= 16)
            f_edge.append(ef[me])
            mc = vf & (gf >= SLARC_FB / 1.5)
            f_cm.append(np.abs(SLARC_FB / np.maximum(dfull[k][mc], 1.0) - SLARC_FB / gf[mc]) * 100)
    e, g, rr = np.concatenate(errs), np.concatenate(gts), np.concatenate(rough)
    ae = np.abs(e)
    res = {'epe': float(ae.mean()), 'bad1': float((ae > 1).mean() * 100), 'bad3': float((ae > 3).mean() * 100),
           'rough': float(rr.mean()) if rr.size else float('nan')}
    for lo in (32, 64):
        m = g >= lo
        if m.any():
            res[f'bad3_ge{lo}'] = float((ae[m] > 3).mean() * 100)
            res[f'bias_ge{lo}'] = float(e[m].mean())
    fe = np.abs(np.concatenate(f_err))                                  # [1.7]
    res.update({'full_epe': float(fe.mean()), 'full_bad1': float((fe > 1).mean() * 100),
                'full_bad3': float((fe > 3).mean() * 100)})
    ee = np.abs(np.concatenate(f_edge))
    if ee.size:
        res.update({'edge_epe_near': float(ee.mean()), 'edge_bad1_near': float((ee > 1).mean() * 100),
                    'edge_share': float(ee.size / max(fe.size, 1) * 100)})
    cm = np.concatenate(f_cm)
    if cm.size:
        res.update({'slarc_cm_med': float(np.median(cm)), 'slarc_cm_p90': float(np.percentile(cm, 90))})
    a = np.concatenate(angs)                                            # [1.2] Normalen
    if a.size:
        res.update({'normals_mean_deg': float(a.mean()), 'normals_median_deg': float(np.median(a)),
                    'normals_lt11': float((a < 11.25).mean() * 100), 'normals_lt22': float((a < 22.5).mean() * 100)})
        ny = np.concatenate(gny)                                        # [1.5] Boden ny > 0 (Tiefe nimmt nach unten ab)
        for tag, m in (('floor', ny > 0.8), ('wall', np.abs(ny) < 0.3), ('ceil', ny < -0.8)):
            if m.sum() > 100:
                res[f'normals_{tag}_deg'] = float(a[m].mean())
                res[f'normals_{tag}_lt11'] = float((a[m] < 11.25).mean() * 100)
                res[f'normals_{tag}_share'] = float(m.mean() * 100)
    sp = np.concatenate(seg_p)                                          # [1.2] Segmentierung
    for tag, labels in (('seg', seg_g), ('segT', seg_t)):               # [1.3] segT: mit SegFormer fusioniert
        if not labels:
            continue
        sg = np.concatenate(labels)
        keep = sg != 255
        pp, gg = sp[keep], sg[keep]
        ious = {}
        for c, name in enumerate(SEG_CLASS_NAMES):
            if np.sum(gg == c) > 0:
                ious[name] = np.sum((pp == c) & (gg == c)) / max(np.sum((pp == c) | (gg == c)), 1)
        res[f'{tag}_acc'] = float((pp == gg).mean() * 100)
        if ious:
            res[f'{tag}_miou'] = float(np.mean(list(ious.values())) * 100)
        for name in ('WALKABLE', 'STEP'):
            if name in ious:
                res[f'{tag}_iou_{name.lower()}'] = float(ious[name] * 100)
        pp5, gg5 = np.concatenate(seg_p5)[keep], SEG5_MAP[np.where(gg == 255, 0, gg)]   # [1.15] 5 Klassen
        ious5 = {n: np.sum((pp5 == c) & (gg5 == c)) / max(np.sum((pp5 == c) | (gg5 == c)), 1)
                 for c, n in enumerate(SEG5_NAMES) if np.sum(gg5 == c) > 0}
        if ious5:
            res[f'{tag}5_miou'] = float(np.mean(list(ious5.values())) * 100)
            res[f'{tag}5_acc'] = float((pp5 == gg5).mean() * 100)
            if 'BLOCKED' in ious5:
                res[f'{tag}5_iou_blocked'] = float(ious5['BLOCKED'] * 100)
    model.train()
    model.backbone.eval()
    return res


# %% Dashboard (V5_2-Phase-1 visualize_v29, T13: zweites Dashboard für TartanGround, Boxen über det_decode)
SEG5_NAMES = ['WALKABLE', 'STEP', 'BLOCKED', 'VOID', 'TERRAIN']                     # [1.15]
SEG5_MAP = np.array([0, 1, 2, 2, 3, 4], dtype=np.int64)                            # 6 → 5 Klassen


def merge_seg_logits(x):
    """[1.15] [B, 6, …] → [B, 5, …]: WALL und OBSTACLE per logsumexp zusammen."""
    return torch.cat([x[:, 0:2], torch.logsumexp(x[:, 2:4], dim=1, keepdim=True), x[:, 4:6]], dim=1)


def merge_seg_labels(y):
    """[1.15] Labels 6 → 5 (255 bleibt)."""
    out = y.clone()
    for src, dst in ((3, 2), (4, 3), (5, 4)):
        out[y == src] = dst
    return out


SEG_COLORS = np.array([[0, 200, 0], [255, 165, 0], [0, 100, 255], [255, 0, 0], [80, 80, 80], [139, 90, 43]],
                      dtype=np.uint8)


def visualize(model, step, writer, static_batches, stereo_key='tartan', tag='Model_Progress/Dashboard',
              teacher_model=None):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import PowerNorm, LinearSegmentedColormap
    was_training = model.training
    model.eval()
    TW, TH = 320, 240
    box_cmap = plt.cm.tab20
    error_cmap = LinearSegmentedColormap.from_list("error_cmap", ["#1a1a1a", "#0000ff", "#ffff00", "#ff0000"])
    ungray = lambda t: np.clip(t.squeeze().cpu().numpy() * GRAY_STD + GRAY_MEAN, 0, 1)

    def unrgb(t):
        rgb = t * IMAGENET_STD.to(t.device) + IMAGENET_MEAN.to(t.device)
        return np.clip(rgb.squeeze(0).permute(1, 2, 0).cpu().numpy(), 0, 1)

    with torch.no_grad():
        fig, axes = plt.subplots(4, 5, figsize=(24, 15))
        for ax in axes.flatten():
            ax.set_visible(False)
            ax.axis('off')

        def show(ax, img, title, **kw):
            ax.set_visible(True)
            ax.imshow(img, **kw)
            ax.set_title(title, fontsize=10)

        t_batch = static_batches.get(stereo_key)
        if t_batch is not None:
            t_l, t_r = t_batch['left'].to(DEVICE), t_batch['right'].to(DEVICE)
            t_disp, t_seg, t_disp8, t_norm, *_ = model(t_l, t_r, use_normals_for_stereo=True)
            prob = model.stereo_head.last_prob
            t_gray = cv2.resize(ungray(t_l), (TW, TH))
            t_rgb = cv2.resize(unrgb(t_batch['teacher']), (TW, TH))
            show(axes[0, 0], t_gray, f"{stereo_key} Input", cmap='gray')
            gt_disp = cv2.resize(t_batch['disp'][0].squeeze().cpu().numpy(), (TW, TH), interpolation=cv2.INTER_NEAREST)
            vmax_d = np.percentile(gt_disp[gt_disp > 0], 98) if (gt_disp > 0).any() else 50
            show(axes[0, 1], gt_disp, "GT Disparity", cmap='magma', vmin=0, vmax=vmax_d)
            fac = t_l.shape[-1] / t_disp.shape[-1]                       # [1.7] 4 (s4) oder 1 (konvex)
            p_disp = cv2.resize(t_disp[0].squeeze().float().cpu().numpy() * fac, (TW, TH))
            show(axes[0, 2], p_disp, "Pred Disparity (konvex)" if fac == 1 else "Pred Disparity (s4→s1)",
                 cmap='magma', vmin=0, vmax=vmax_d)
            show(axes[0, 3], np.abs(gt_disp - p_disp), "Stereo Error (px)", cmap=error_cmap, vmin=0, vmax=5)
            show(axes[0, 4], cv2.resize(t_disp8[0].squeeze().float().cpu().numpy() * 8.0, (TW, TH),
                                        interpolation=cv2.INTER_NEAREST), "Coarse Disp (s8→s1)",
                 cmap='magma', vmin=0, vmax=vmax_d)
            show(axes[1, 0], cv2.resize(prob[0].max(0)[0].float().cpu().numpy(), (TW, TH),
                                        interpolation=cv2.INTER_NEAREST), "Konfidenz (max prob)", cmap='viridis',
                 vmin=0, vmax=1)
            gn = t_batch['normals'][0].cpu().numpy().transpose(1, 2, 0)
            show(axes[1, 1], cv2.resize(np.clip((gn + 1) / 2, 0, 1), (TW, TH)), "GT Normals")
            pn = F.normalize(t_norm[0:1].float(), dim=1, eps=1e-6)[0].cpu().numpy().transpose(1, 2, 0)   # [1.16]
            p_norm_vis = cv2.resize(np.clip((pn + 1) / 2, 0, 1), (TW, TH))
            show(axes[1, 2], p_norm_vis, "Pred Normals")
            gs = cv2.resize(gn, (pn.shape[1], pn.shape[0]))
            gs /= (np.linalg.norm(gs, axis=-1, keepdims=True) + 1e-6)
            ang = np.degrees(np.arccos(np.clip(np.sum(gs * pn, axis=-1), -1, 1)))
            show(axes[1, 3], cv2.resize(ang, (TW, TH)), "Angular Error", cmap=error_cmap, vmin=0, vmax=30)
            show(axes[1, 4], t_gray, "Normals Overlay", cmap='gray')
            axes[1, 4].imshow(p_norm_vis, alpha=0.5)
            show(axes[2, 0], t_rgb, "Teacher RGB")
            merged = fuse_seg_teacher_gpu(teacher_model, t_batch['seg'].to(DEVICE), t_batch['teacher'].to(DEVICE),
                                          t_batch['near5'].to(DEVICE))
            gt_s = merged[0].cpu().numpy()
            if CONFIG.get('seg_merge_wall_obstacle'):                           # [1.15] beide blau
                gt_s = np.where(gt_s == 3, 2, gt_s)
            show(axes[2, 1], cv2.resize(SEG_COLORS[np.where(gt_s == 255, 5, gt_s)], (TW, TH),
                                        interpolation=cv2.INTER_NEAREST), "GT Seg (merged)")
            p_lbl = torch.argmax(t_seg.float(), dim=1)[0].cpu().numpy()
            if CONFIG.get('seg_merge_wall_obstacle'):                           # [1.15]
                p_lbl = np.array([0, 1, 2, 4, 5])[merge_seg_logits(t_seg.float()).argmax(1)[0].cpu().numpy()]
            p_s = cv2.resize(SEG_COLORS[p_lbl], (TW, TH), interpolation=cv2.INTER_NEAREST)
            show(axes[2, 2], p_s, "Pred Seg")
            show(axes[2, 3], t_gray, "Seg Overlay", cmap='gray')
            axes[2, 3].imshow(p_s, alpha=0.4)
            hist = prob[0].float().mean(dim=(1, 2)).cpu().numpy()
            ax = axes[2, 4]
            ax.set_visible(True); ax.axis('on')
            ax.bar(np.arange(len(hist)), hist)
            ax.set_title("mittlere Verteilung über Stufen", fontsize=10)

        c_batch = static_batches.get('yolo')
        if c_batch is not None:
            c_l = c_batch['left'].to(DEVICE)
            _, c_seg, _, _, y8, y16, y32 = model(c_l, None, use_normals_for_stereo=False)
            c_gray = cv2.resize(ungray(c_l), (TW, TH))
            show(axes[3, 0], cv2.resize(unrgb(c_batch['teacher']), (TW, TH)), "COCO RGB")
            ax = axes[3, 1]; ax.set_visible(True); ax.imshow(c_gray, cmap='gray')
            for box in c_batch['det'][0]:
                cid, xc, yc, bw, bh = box.tolist()
                ax.add_patch(plt.Rectangle(((xc - bw / 2) * TW, (yc - bh / 2) * TH), bw * TW, bh * TH, fill=False,
                                           edgecolor=box_cmap(int(cid) % 20), linewidth=1.5))
            ax.set_title("GT Boxes", fontsize=10)
            heads = {k: v[0].float().permute(1, 2, 0).cpu().numpy() for k, v in
                     (('yolo_s8', y8), ('yolo_s16', y16), ('yolo_s32', y32))}
            boxes, scores, cls = dd.decode(heads, variant='train', conf_thr=CONFIG['VIS_THRESH'])
            ax = axes[3, 2]; ax.set_visible(True); ax.imshow(c_gray, cmap='gray')
            sx, sy = TW / CONFIG['img_width'], TH / CONFIG['img_height']
            for b, c in zip(boxes, cls):
                ax.add_patch(plt.Rectangle((b[0] * sx, b[1] * sy), (b[2] - b[0]) * sx, (b[3] - b[1]) * sy,
                                           fill=False, edgecolor=box_cmap(int(c) % 20), linewidth=1.5))
            ax.set_title(f"Pred Boxes ({len(boxes)}, det_decode train)", fontsize=10)
            y = y8[0].float()
            conf = (torch.sigmoid(y[4]) * torch.sigmoid(y[5:]).max(dim=0)[0]).cpu().numpy()
            show(axes[3, 3], cv2.resize(conf, (TW, TH)), f"YOLO Heatmap (Max: {conf.max():.3f})", cmap='turbo',
                 norm=PowerNorm(0.6, vmin=0, vmax=1))
            show(axes[3, 4], cv2.resize(SEG_COLORS[torch.argmax(c_seg.float(), dim=1)[0].cpu().numpy()], (TW, TH),
                                        interpolation=cv2.INTER_NEAREST), "COCO Pred Seg")
        plt.suptitle(f"V5.3 Tuning – {tag.split('/')[-1]} – Step {step}", fontsize=14, fontweight='bold')
        plt.tight_layout(rect=[0, 0.05, 1, 0.95])
        writer.add_figure(tag, fig, global_step=step)
        plt.close(fig)
    if was_training:
        model.train()
        model.backbone.eval()


# %% Checkpoints
def save_checkpoint(model, optimizer, scaler, step, metrics, filename, state=None):
    path = os.path.join(CONFIG['save_dir'], filename)
    tmp = path + '.tmp'
    torch.save({'model_state_dict': model.state_dict(), 'optimizer_state_dict': optimizer.state_dict(),
                'scaler_state_dict': scaler.state_dict(), 'global_step': step, 'metrics': metrics,
                'train_state': state or {},                                    # [1.1] best_score, no_improve
                'v5_config': {**V5, 'feat_norm_eps': model.stereo_head.feat_norm_eps},
                'tuning_config': {k: v for k, v in CONFIG.items()}}, tmp)
    os.replace(tmp, path)                                    # [1.1] kein halber Checkpoint bei Abbruch
    print(f"  💾 {path}")


def resume_path():
    """[1.1] Checkpoint zum Fortsetzen oder None."""
    r = CONFIG.get('resume')
    if not r:
        return None
    if r == 'auto':
        p = os.path.join(CONFIG['save_dir'], 'checkpoint_v5_3_last.pth')
        return p if os.path.exists(p) else None
    if not os.path.exists(r):
        sys.exit(f"resume: {r} nicht gefunden")
    return r


# %% Training
_DATA = {}                                                              # [1.18] Daten für mehrere Varianten


def load_data():
    """Datensätze, Loader, Teacher und Auswertungssätze; [1.18] einmal je Prozess (head_tuning_run)."""
    if _DATA:
        print("① Daten (wie vorige Variante)")
        return _DATA
    print("① Daten")
    tartan = TartanAirDS(CONFIG['tartan_root'])
    tg = TartanGroundDS(CONFIG['tg_root'], holdout=False)
    tg_hold = TartanGroundDS(CONFIG['tg_root'], holdout=True, augment=False)
    ta_eval = TartanAirDS(CONFIG['tartan_eval_root'], augment=False) if os.path.isdir(CONFIG['tartan_eval_root']) else None
    coco = CocoDS(CONFIG['coco_root'])
    def mk(ds, key):                                                    # [1.4] Worker je Quelle
        nw = CONFIG.get('workers', {}).get(key, CONFIG['num_workers'])
        extra = {'persistent_workers': True, 'prefetch_factor': CONFIG.get('prefetch_factor', 2)} if nw > 0 else {}
        return DataLoader(ds, batch_size=CONFIG['batch_size'], shuffle=True, num_workers=nw, drop_last=True,
                          collate_fn=hexapod_collate, **extra)
    tartan_iter = infinite_loader(mk(tartan, 'tartan'))
    tg_iter = infinite_loader(mk(tg, 'tg')) if len(tg) >= CONFIG['batch_size'] else None
    coco_iter = infinite_loader(mk(coco, 'coco'))
    if tg_iter is None:
        print("   ⚠️ kein TartanGround – nur TartanAir")
    teacher = load_seg_teacher()                                     # [1.3] vor den Auswertungssätzen
    global COCO_ITEMS                                                # [1.17]
    COCO_ITEMS = coco_eval_items()
    eval_sets = {'TA': eval_set(ta_eval, CONFIG['eval_pairs'], teacher=teacher),
                 'TG': eval_set(tg_hold, CONFIG['eval_pairs'], teacher=teacher)}
    print(f"   Auswertung: TartanAir_eval {len(eval_sets['TA'])}, TartanGround-Holdout {len(eval_sets['TG'])} Paare")
    _DATA.update(tartan=tartan, tg_hold=tg_hold, coco=coco, tartan_iter=tartan_iter, tg_iter=tg_iter,
                 coco_iter=coco_iter, teacher=teacher, eval_sets=eval_sets)
    return _DATA


def main():
    print(f"Device: {DEVICE}" + (f" ({torch.cuda.get_device_name(0)})" if DEVICE.type == 'cuda' else ''))
    os.makedirs(CONFIG['save_dir'], exist_ok=True)
    D = load_data()                                                     # [1.18]
    tartan, tg_hold, coco, teacher, eval_sets = D['tartan'], D['tg_hold'], D['coco'], D['teacher'], D['eval_sets']
    tartan_iter, tg_iter, coco_iter = D['tartan_iter'], D['tg_iter'], D['coco_iter']
    DECAY['start'] = None                                               # [1.18] je Lauf neu

    print("② Modell")
    model = build_model()
    if CONFIG.get('head_tuning'):                                       # [1.18]
        apply_head_tuning(model)
    noise = AlignerNoise(model, CONFIG['aligner_noise_prob'])
    criterion = V53HexapodLoss(CONFIG).to(DEVICE)
    optimizer = torch.optim.AdamW(param_groups(model), weight_decay=1e-4)
    for g in optimizer.param_groups:
        g['initial_lr'] = g['lr']
    scaler = torch.amp.GradScaler('cuda', enabled=DEVICE.type == 'cuda')
    start_step, best_score, no_improve = 0, float('inf'), 0
    rp = None if CONFIG['eval_only'] else resume_path()              # [1.1] [1.5]
    if rp:
        ck = torch.load(rp, map_location=DEVICE, weights_only=False)
        model.load_state_dict(ck['model_state_dict'])
        model.stereo_head.feat_norm_eps = float(ck['v5_config']['feat_norm_eps'])
        try:
            optimizer.load_state_dict(ck['optimizer_state_dict'])
        except ValueError:                                           # [1.5] andere Gruppen (≤ 1.4 ohne 'normals')
            print("   ⚠️ Optimizer-Zustand passt nicht zu den Lernratengruppen – Optimizer startet neu")
        for g in optimizer.param_groups:
            g['initial_lr'] = CONFIG['lr'] * CONFIG['lr_mult'][g['name']]
        scaler.load_state_dict(ck['scaler_state_dict'])
        start_step = int(ck['global_step'])
        ts = ck.get('train_state', {})
        best_score, no_improve = ts.get('best_score', float('inf')), ts.get('no_improve', 0)
        DECAY['start'] = ts.get('decay_start')                                         # [1.13]
        print(f"   ↻ Fortsetzen: {rp}, Schritt {start_step}, eps {model.stereo_head.feat_norm_eps:.4f}, "
              f"bester Wert {best_score:.2f} %, ohne Fortschritt {no_improve}")
        del ck
    writer = SummaryWriter(log_dir=CONFIG['log_dir'], purge_step=start_step or None)

    def pick(ds, name):
        for i, s in enumerate(ds.samples):
            if name in s['l']:
                return hexapod_collate([ds[i]])
        return hexapod_collate([ds[0]])

    static = {'yolo': pick(coco, '000000003145.jpg')}              # wie V5_2-Dashboard
    aug, tartan.augment = tartan.augment, False
    static['tartan'] = pick(tartan, 'office2/Easy/P000/image_left/000336')
    tartan.augment = aug
    if len(tg_hold):
        static['tg'] = hexapod_collate([tg_hold[len(tg_hold) // 2]])

    if not rp:
        base = baseline(model, eval_sets, writer, static, teacher, tartan)
        if CONFIG['eval_only']:                                      # [1.5]
            writer.close()
            print("🏁 Nur Auswertung (eval_only) – kein Training")
            return
        if CONFIG['best_from_baseline'] and np.isfinite(base):     # [1.5]
            best_score = base
            print(f"   Referenz für 'best' ({CONFIG['score']}): Start {base:.2f}")

    print(f"④ Training ab Schritt {start_step}")
    _train(model, criterion, optimizer, scaler, writer, static, teacher, eval_sets, tartan_iter, tg_iter,
           coco_iter, noise, start_step, best_score, no_improve)


def baseline(model, eval_sets, writer, static, teacher, tartan):
    """Ausgangswerte = Lauf B; danach eps [T10]."""
    print(f"③ Ausgangswerte (Start = {os.path.basename(CONFIG['init_checkpoint'] or 'neu')}, eps {model.stereo_head.feat_norm_eps:g})")
    base = eval_log(model, eval_sets, writer, '')
    visualize(model, 0, writer, static, 'tartan', 'Model_Progress/Dashboard', teacher)
    if 'tg' in static:
        visualize(model, 0, writer, static, 'tg', 'Model_Progress/Dashboard_TG', teacher)

    if V5['feat_norm_eps'] == 'auto' and not getattr(model, 'eps_from_checkpoint', False):   # [T10] [1.6]
        aug, tartan.augment = tartan.augment, False
        eps = auto_feat_norm_eps(model, DataLoader(tartan, batch_size=CONFIG['batch_size'], shuffle=True,
                                                   num_workers=0, collate_fn=hexapod_collate))
        tartan.augment = aug
        model.stereo_head.feat_norm_eps = eps
        print(f"   [T10] feat_norm_eps = {eps:.4f} (vorher 1e-4)")
        print(f"   Ausgangswerte mit eps {eps:.4f}, ohne Training [1.5]")
        eval_log(model, eval_sets, writer, '_eps')
        visualize(model, 0, writer, static, 'tartan', 'Model_Progress/Dashboard_eps', teacher)
        if 'tg' in static:
            visualize(model, 0, writer, static, 'tg', 'Model_Progress/Dashboard_TG_eps', teacher)
    return base


COCO_ITEMS = []                                                     # [1.17] in main() gesetzt


def coco_eval_items():
    """[1.17] Feste Auswahl aus COCO val2017 (wie det_eval_coco.py, seed 0) oder [] mit Hinweis."""
    n = int(CONFIG.get('coco_eval_n') or 0)
    root = CONFIG['coco_root']
    ann = os.path.join(root, 'annotations', 'instances_val2017.json')
    if n <= 0:
        return []
    if not (os.path.exists(ann) and os.path.isdir(os.path.join(root, 'val2017'))):
        print(f"   ⚠️ COCO val2017 fehlt ({ann}) – keine Detection-Auswertung")
        return []
    import det_eval_coco as dec
    items = dec.load_gt(root, n, 0)
    print(f"   Detection-Auswertung: {len(items)} Bilder COCO val2017")
    return items


@torch.no_grad()
def coco_eval(model, items, batch=8):
    """[1.17] AP50/AP50-95 und Precision/Recall bei 0,3/0,5/0,7 auf COCO val (FP32, Trainingsmodell)."""
    if not items:
        return {}
    import det_eval_coco as dec
    model.eval()
    acc = dec.APAcc()
    for b in range(0, len(items), batch):
        part = items[b:b + batch]
        grays = []
        for it in part:
            img = cv2.imread(it['path'])
            img = cv2.resize(img, (CONFIG['img_width'], CONFIG['img_height']))
            grays.append(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0)
        x = torch.from_numpy((np.stack(grays) - GRAY_MEAN) / GRAY_STD)[:, None].float().to(DEVICE)
        out = model(x, None, use_normals_for_stereo=False)
        for k, it in enumerate(part):
            heads = {n: v[k].float().permute(1, 2, 0).cpu().numpy()
                     for n, v in zip(('yolo_s8', 'yolo_s16', 'yolo_s32'), out[4:7])}
            acc.add(dd.decode(heads, variant='train', conf_thr=0.01, per_class_nms=True, max_det=100), it)
    aps = acc.ap()
    res = {'AP50': float(np.mean([a[0] for a in aps.values()])) * 100,
           'AP50_95': float(np.mean([np.mean(a) for a in aps.values()])) * 100}
    if dd.UNKNOWN_CLASS_ID in aps:
        res['AP50_unknown'] = aps[dd.UNKNOWN_CLASS_ID][0] * 100
    for c in (0.3, 0.5, 0.7):
        p, r, nb = dec.pr_at(acc, c)
        t = f"{int(round(c * 100)):03d}"
        res[f'P_{t}'], res[f'R_{t}'], res[f'boxes_{t}'] = p * 100, r * 100, nb / len(items)
    model.train()                                                       # wie evaluate()
    model.backbone.eval()
    return res


def eval_log(model, eval_sets, writer, suffix):
    """[1.5] Auswertung bei Schritt 0 ausgeben und loggen (Eval_TA{suffix}/…); Rückgabe: Bewertung."""
    res, rd = {}, None
    for k, items in eval_sets.items():
        r = evaluate(model, items)
        res[k] = r
        print(f"   {k}: " + ", ".join(f"{a} {b:.3f}" for a, b in r.items()))
        for a, b in r.items():
            writer.add_scalar(f'Eval_{k}{suffix}/{a}', b, 0)
    if COCO_ITEMS and not suffix:                                       # [1.18] Detection auch bei Schritt 0
        rd = coco_eval(model, COCO_ITEMS)
        for a, b in rd.items():
            writer.add_scalar(f'Det/{a}', b, 0)
        print("   Det COCO @ 0: " + ", ".join(f"{a} {b:.2f}" for a, b in rd.items()))
    score = score_of(res, rd)
    print(f"   Bewertung ({CONFIG['score']}) {score:.2f}")
    return score


def score_of(res, det=None):
    """[1.6] Kleiner = besser. 'bad3': Mittel bad3 TA/TG; 'seg': 100 − Mittel segT_miou;
    [1.18] 'headtune': Mittel aus 100 − AP50 (COCO) und 100 − Mittel segT5_miou (ohne Zusammenlegung segT_miou)."""
    if CONFIG['score'] == 'headtune':
        key = next((k for k in ('segT5_miou', 'segT_miou', 'seg_miou')
                    if any(k in r for r in res.values() if r)), None)
        seg = [100.0 - r[key] for r in res.values() if r and key in r] if key else []
        parts = ([float(np.mean(seg))] if seg else []) + ([100.0 - det['AP50']] if det and 'AP50' in det else [])
        return float(np.mean(parts)) if parts else float('nan')
    if CONFIG['score'] == 'seg':
        key = 'segT_miou' if any('segT_miou' in r for r in res.values() if r) else 'seg_miou'   # ohne Teacher
        vals = [100.0 - r[key] for r in res.values() if r and key in r]
    else:
        vals = [r['bad3'] for r in res.values() if r]
    return float(np.mean(vals)) if vals else float('nan')


def _train(model, criterion, optimizer, scaler, writer, static, teacher, eval_sets, tartan_iter, tg_iter,
           coco_iter, noise, start_step, best_score, no_improve):
    model.train()
    model.backbone.eval()                                        # BN eingefroren wie in V5_2
    acc = CONFIG['ACCUMULATION_STEPS']
    ht = bool(CONFIG.get('head_tuning'))                                 # [1.18]
    t0 = time.time()
    stopped = False
    for step in range(start_step, CONFIG['tune_steps']):
        if decay_done(step):                                                       # [1.13]
            print(f"⏹ Abnahme abgeschlossen (Start {DECAY['start']}, {CONFIG['decay_steps']} Schritte)")
            break
        f = lr_factor(step)
        for g in optimizer.param_groups:
            g['lr'] = g['initial_lr'] * f
        optimizer.zero_grad(set_to_none=True)
        logs = {}
        for _ in range(acc):                                     # Stereo (TartanGround/TartanAir)
            use_tg = tg_iter is not None and random.random() < CONFIG['tg_ratio']
            batch = next(tg_iter if use_tg else tartan_iter)
            l, r = batch['left'].to(DEVICE), batch['right'].to(DEVICE)
            merged = fuse_seg_teacher_gpu(teacher, batch['seg'].to(DEVICE), batch['teacher'].to(DEVICE),
                                          batch['near5'].to(DEVICE))
            targets = {'disp': batch['disp'].to(DEVICE), 'normals': batch['normals'].to(DEVICE),
                       'normals_valid': batch['normals_valid'].to(DEVICE), 'seg': merged, 'det': None}
            if ht:                                               # [1.18] nur Seg (Stereo/Normalen eingefroren)
                targets.update(disp=None, normals=None)
            with torch.amp.autocast('cuda', enabled=DEVICE.type == 'cuda', dtype=torch.float16):
                d4, seg, d8, nrm, *_ = model(l, r, use_normals_for_stereo=True)
                preds = (d4.float(), seg.float(), None, d8.float(), nrm.float())
                loss, lg = criterion(preds, targets, left_img=l, coarse_disp=preds[3],
                                     prob=model.stereo_head.last_prob)
                if not ht and model.convex_up is not None and model.last_disp_s4 is not None:   # [1.7] [1.18]
                    l_aux4 = convex_aux_loss(criterion, model.last_disp_s4.float(), targets['disp'])
                    if l_aux4 is not None:
                        loss = loss + CONFIG['convex_aux_w'] * l_aux4
                        lg['Loss_Raw/stereo_aux_s4'] = l_aux4.item()
                loss = loss / (2.0 * acc)
            scaler.scale(loss).backward()
            for k, v in lg.items():
                logs[k] = logs.get(k, 0) + v / acc
            logs['Data/TG_share'] = logs.get('Data/TG_share', 0) + float(use_tg) / acc
        for _ in range(acc):                                     # COCO (YOLO)
            batch = next(coco_iter)
            l = batch['left'].to(DEVICE)
            targets = {'disp': None, 'normals': None, 'seg': None, 'det': [t.to(DEVICE) for t in batch['det']]}
            with torch.amp.autocast('cuda', enabled=DEVICE.type == 'cuda', dtype=torch.float16):
                _, _, _, _, y8, y16, y32 = model(l, None, use_normals_for_stereo=False)
                loss, lg = criterion((None, None, [y.float() for y in (y8, y16, y32)], None, None), targets, left_img=l)
                loss = loss / (2.0 * acc)
            scaler.scale(loss).backward()
            for k, v in lg.items():
                logs[k] = logs.get(k, 0) + v / acc
        scaler.unscale_(optimizer)
        logs['Grad_Norm/Global'] = float(torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=35.0))
        scaler.step(optimizer)
        scaler.update()

        if step % 50 == 0:
            for k, v in logs.items():
                writer.add_scalar(k if '/' in k else f'Loss_Raw/{k}', v, step)
            for g in optimizer.param_groups:
                writer.add_scalar(f"LR/{g['name']}", g['lr'], step)
            print(f"   step {step}/{CONFIG['tune_steps']}  S {logs.get('Loss_Raw/stereo', 0):.3f}  "
                  f"dist {logs.get('Loss_Raw/stereo_dist', 0):.3f}  Y {logs.get('Loss_Raw/yolo', 0):.2f}  "
                  f"Seg {logs.get('Loss_Raw/seg_ce', 0):.3f}  "
                  f"bad3 {logs.get('Metrics/Stereo_Bad_3px_Ratio', 0) * 100:.1f}%  "
                  f"lr×{f:.3f}  {(time.time() - t0) / (step + 1 - start_step):.1f} s/step", flush=True)
        if CONFIG.get('eps_recalc_step') and step + 1 == CONFIG['eps_recalc_step'] \
                and V5['feat_norm_eps'] == 'auto':                                  # [1.14]
            ds = TartanAirDS(CONFIG['tartan_root'], augment=False)
            eps = auto_feat_norm_eps(model, DataLoader(ds, batch_size=CONFIG['batch_size'], shuffle=True,
                                                       num_workers=0, collate_fn=hexapod_collate))
            print(f"   [1.14] feat_norm_eps neu bei Schritt {step + 1}: {model.stereo_head.feat_norm_eps:.4f} → {eps:.4f}")
            model.stereo_head.feat_norm_eps = eps
            writer.add_scalar('Eval/feat_norm_eps', eps, step + 1)
            model.train()
            model.backbone.eval()
        is_eval = (step + 1) % CONFIG['eval_every'] == 0 or step + 1 == CONFIG['tune_steps']
        if CONFIG.get('viz_every') and (step + 1) % CONFIG['viz_every'] == 0 and not is_eval:   # [1.13]
            visualize(model, step + 1, writer, static, 'tartan', 'Model_Progress/Dashboard', teacher)
            if 'tg' in static:
                visualize(model, step + 1, writer, static, 'tg', 'Model_Progress/Dashboard_TG', teacher)
            writer.flush()
        if is_eval:
            res = {k: evaluate(model, items) for k, items in eval_sets.items()}
            for k, r in res.items():
                for a, b in r.items():
                    writer.add_scalar(f'Eval_{k}/{a}', b, step + 1)
                print(f"   Eval {k} @ {step + 1}: " + ", ".join(f"{a} {b:.3f}" for a, b in r.items()))
            if COCO_ITEMS:                                               # [1.17]
                rd = coco_eval(model, COCO_ITEMS)
                for a, b in rd.items():
                    writer.add_scalar(f'Det/{a}', b, step + 1)
                print(f"   Det COCO @ {step + 1}: " + ", ".join(f"{a} {b:.2f}" for a, b in rd.items()))
            score = score_of(res, rd if COCO_ITEMS else None)            # [1.6] [1.18]
            drift = frozen_drift(model)                                  # [1.18]
            if drift is not None:
                writer.add_scalar('Eval/frozen_drift', drift, step + 1)
                print(f"   Eingefrorene Teile: größte Änderung {drift:.1e}" + (" ✅" if drift == 0 else " ⚠️"))
            if CONFIG['score'] != 'bad3':
                print(f"   Stereo bad3 Mittel {np.nanmean([r['bad3'] for r in res.values() if r]):.2f} %")
            visualize(model, step + 1, writer, static, 'tartan', 'Model_Progress/Dashboard', teacher)
            if 'tg' in static:
                visualize(model, step + 1, writer, static, 'tg', 'Model_Progress/Dashboard_TG', teacher)
            plateau = CONFIG.get('lr_schedule') == 'plateau_eval'                    # [1.13]
            delta = CONFIG['plateau_min_delta'] if plateau else CONFIG['early_stop_min_delta']
            no_improve = 0 if score < best_score - delta else no_improve + 1           # [1.1]
            if plateau and DECAY['start'] is None and no_improve >= CONFIG['plateau_patience_evals']:
                DECAY['start'] = step + 1
                print(f"   📉 Plateau der Bewertung ({no_improve} Auswertungen) – Abnahme der Lernrate ab "
                      f"Schritt {DECAY['start']} über {CONFIG['decay_steps']} Schritte")
            if score < best_score:
                best_score = score
                save_checkpoint(model, optimizer, scaler, step + 1, res, 'checkpoint_v5_3_best.pth')
            state = {'best_score': best_score, 'no_improve': no_improve, 'decay_start': DECAY['start']}
            save_checkpoint(model, optimizer, scaler, step + 1, res, 'checkpoint_v5_3_last.pth', state)
            writer.add_scalar('Eval/score_bad3_mean', score, step + 1)
            writer.add_scalar('Eval/no_improve', no_improve, step + 1)
            print(f"   Bewertung {score:.2f} % (bester {best_score:.2f} %), ohne Fortschritt {no_improve}"
                  f"/{CONFIG['early_stop_evals'] or '–'}")
            writer.flush()
            if DEVICE.type == 'cuda':
                torch.cuda.empty_cache()
            if not plateau and CONFIG['early_stop_evals'] and no_improve >= CONFIG['early_stop_evals']:
                print(f"⏹ Stopp nach Auswertung: {no_improve} Auswertungen ohne Fortschritt ≥ "
                      f"{CONFIG['early_stop_min_delta']} Pp – bester Stand: checkpoint_v5_3_best.pth")
                stopped = True
        if (step + 1) % CONFIG['save_every'] == 0:
            save_checkpoint(model, optimizer, scaler, step + 1, {}, f'checkpoint_v5_3_step_{step + 1}.pth',
                            {'best_score': best_score, 'no_improve': no_improve, 'decay_start': DECAY['start']})
        if stopped:
            break
    noise.handle and noise.handle.remove()
    print(f"🏁 Ende bei Schritt {step + 1 if CONFIG['tune_steps'] > start_step else start_step} nach "
          f"{(time.time() - t0) / 3600:.1f} h")



def head_tuning_run(init_checkpoint, out_dir, variants=None, steps=10000, **overrides):
    """[1.18] Varianten nacheinander: je Variante Start vom selben Checkpoint, eigener Ordner und Log.

    CONFIG und V5 kommen aus dem Checkpoint (tuning_config, v5_config = Einstellungen des Laufs, der ihn
    geschrieben hat), darüber HT_DEFAULTS, dann die V5-Änderungen der Variante und overrides (CONFIG-Schlüssel).
    Fertige Varianten (Datei DONE) werden übersprungen, eine abgebrochene setzt ab ihrem _last fort.
    TensorBoard: tensorboard --logdir <out_dir>/logs (Varianten nebeneinander).
    """
    variants = variants or HT_VARIANTS
    ck = torch.load(os.path.expanduser(init_checkpoint), map_location='cpu', weights_only=False)
    base_cfg = {**CONFIG, **(ck.get('tuning_config') or {})}
    base_v5 = {**V5, **(ck.get('v5_config') or {})}
    print(f"Head-Tuning: Start {init_checkpoint} (Schritt {ck.get('global_step')}), {steps} Schritte je Variante, "
          f"Varianten {[v['name'] for v in variants]}")
    del ck
    out_dir = os.path.expanduser(out_dir)
    for i, v in enumerate(variants):
        vdir = os.path.join(out_dir, v['name'])
        if os.path.exists(os.path.join(vdir, 'DONE')):
            print(f"\n⏭ Variante {v['name']} schon fertig ({vdir}/DONE)")
            continue
        CONFIG.clear()
        CONFIG.update(copy.deepcopy(base_cfg))
        CONFIG.update(copy.deepcopy(HT_DEFAULTS))
        CONFIG.update(copy.deepcopy(overrides))
        CONFIG.update(init_checkpoint=os.path.expanduser(init_checkpoint), tune_steps=int(steps),
                      save_dir=os.path.join(vdir, 'checkpoints'), log_dir=os.path.join(out_dir, 'logs', v['name']))
        V5.clear()
        V5.update(copy.deepcopy(base_v5))
        V5.update(v.get('v5', {}))
        print(f"\n{'=' * 70}\n🔧 Variante {i + 1}/{len(variants)}: {v['name']}  V5 {v.get('v5', {})}\n{'=' * 70}")
        t0 = time.time()
        main()
        os.makedirs(vdir, exist_ok=True)
        with open(os.path.join(vdir, 'DONE'), 'w') as f:
            f.write(f"{time.strftime('%Y-%m-%d %H:%M')} {(time.time() - t0) / 3600:.1f} h\n")
        if DEVICE.type == 'cuda':
            torch.cuda.empty_cache()
    print("\n🏁 Head-Tuning: alle Varianten fertig")


if __name__ == '__main__':
    main()
