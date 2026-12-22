"""
hef_layout.py — Feste Zuordnung der Ein- und Ausgänge der 3-HEF-Pipeline (FusedHexapodModel V5.x)

Version 1.3 (22.12.2026)
    1.3: Detection optional mit Eingang disp_s4 (Seg-Decoder mit Disparität, fused_hexapod_v5 1.17,
         Quelle 'disp' = Geometry-Ausgang disp_s4). Mit zusätzlichem Eingang nummeriert der DFC die Eingänge
         anders (seg_dec32_disp: normals_s4 → input_layer6), die feste Tabelle gilt dann nicht. Deshalb
         Zuordnung über die ONNX-Namen: aus dem HN der HAR (original_names, table_from_hn) bzw. auf dem Pi aus
         der Datei hexapod_v5_<teil>_inputs.json neben der HEF (schreibt step3 1.14, load_input_table).
         Ohne Datei gilt die feste Tabelle wie bisher.
    1.2: GEOMETRY_OPT_SHAPES: optionaler Ausgang 'disp_full' (480×640×1, Vollbild-px) mit convex_up.
    1.1: Detection optional mit getrennten Ausgängen je Skala (reg 4 | obj 1 | cls 41, step1 --split-det):
         merge_split_det() fügt sie wieder zu 46 Kanälen zusammen.

Genutzt von: hefs/benchmark_hailo_V6.py, check_det_decode.py, später ai_worker.py.

Warum: Bis benchmark_hailo_V6.py 6.4 wurde nach Form geroutet ("erster passender Eingang = links").
Der Geometry-HEF hat aber zwei Eingänge je Form, und HailoRT listet input_layer4 vor input_layer2.
Dadurch bekam Geometry auf s8 links und rechts vertauscht (f_s8_l ↔ f_s8_r). Die Zuordnung steht
im HN des Compilers (original_names, *_simplified_profile.json) und ist in allen Varianten
V4.0 … V5.2 gleich:

    Backbone   input_layer1 = Bild (normalization 114.495 / 57.63 im HEF)
               Ausgänge f_s4 120×160×64, f_s8 60×80×128, f_s16 30×40×128, f_s32 15×20×256 (Form eindeutig)
    Geometry   input_layer1 = f_s4_l, input_layer2 = f_s8_l, input_layer3 = f_s4_r, input_layer4 = f_s8_r
               Ausgänge disp_s4 120×160×1, normals_s4 120×160×3, disp_s8 60×80×1
    Detection  input_layer1 = f_s4_l, input_layer2 = f_s8_l, input_layer3 = f_s16_l,
               input_layer4 = f_s32_l, input_layer5 = normals_s4
               Ausgänge seg 120×160×6, yolo_s8 60×80×46, yolo_s16 30×40×46, yolo_s32 15×20×46

Die Ausgangsnamen der HEFs (conv7, ew_mult5 …) ändern sich mit jedem Compile; deshalb Ausgänge
über die Form, Eingänge über input_layerN.
"""

import json
import os

import numpy as np

NORM_MEAN, NORM_STD = 114.495, 57.630

BACKBONE_OUT_SHAPES = {
    'f_s4': (120, 160, 64), 'f_s8': (60, 80, 128), 'f_s16': (30, 40, 128), 'f_s32': (15, 20, 256),
}
GEOMETRY_OUT_SHAPES = {'disp_s4': (120, 160, 1), 'normals_s4': (120, 160, 3), 'disp_s8': (60, 80, 1)}
GEOMETRY_OPT_SHAPES = {'disp_full': (480, 640, 1)}                  # [1.2] nur mit convex_up
DETECTION_OUT_SHAPES = {'seg': (120, 160, 6), 'yolo_s8': (60, 80, 46), 'yolo_s16': (30, 40, 46),
                        'yolo_s32': (15, 20, 46)}

# input_layerN → (Quelle, Merkmal). Quelle: 'feat_l' | 'feat_r' | 'normals'
GEOMETRY_INPUTS = {
    'input_layer1': ('feat_l', 'f_s4'),
    'input_layer2': ('feat_l', 'f_s8'),
    'input_layer3': ('feat_r', 'f_s4'),
    'input_layer4': ('feat_r', 'f_s8'),
}
DETECTION_INPUTS = {
    'input_layer1': ('feat_l', 'f_s4'),
    'input_layer2': ('feat_l', 'f_s8'),
    'input_layer3': ('feat_l', 'f_s16'),
    'input_layer4': ('feat_l', 'f_s32'),
    'input_layer5': ('normals', 'normals_s4'),
}
# Rollennamen der ONNX-Eingänge (Deploy-Notebook) zu denselben Quellen
ONNX_GEOMETRY_INPUTS = {'f_s4_l': ('feat_l', 'f_s4'), 'f_s8_l': ('feat_l', 'f_s8'),
                        'f_s4_r': ('feat_r', 'f_s4'), 'f_s8_r': ('feat_r', 'f_s8')}
ONNX_DETECTION_INPUTS = {'f_s4_l': ('feat_l', 'f_s4'), 'f_s8_l': ('feat_l', 'f_s8'),          # [1.3]
                         'f_s16_l': ('feat_l', 'f_s16'), 'f_s32_l': ('feat_l', 'f_s32'),
                         'normals_s4': ('normals', 'normals_s4'), 'disp_s4': ('disp', 'disp_s4')}
ONNX_INPUTS = {'geometry': ONNX_GEOMETRY_INPUTS, 'detection': ONNX_DETECTION_INPUTS}
FIXED_INPUTS = {'geometry': GEOMETRY_INPUTS, 'detection': DETECTION_INPUTS}
GEO_SOURCES = {'normals': 'normals_s4', 'disp': 'disp_s4'}           # [1.3] Quelle → Geometry-Ausgang


def table_from_names(har_to_onnx, part):
    """[1.3] {input_layerN: ONNX-Name} → Tabelle input_layerN → (Quelle, Merkmal)."""
    roles = ONNX_INPUTS[part]
    unknown = {k: v for k, v in har_to_onnx.items() if v not in roles}
    if unknown:
        raise ValueError(f"{part}: unbekannte ONNX-Eingänge {unknown}")
    return {short(k): roles[v] for k, v in har_to_onnx.items()}


def table_from_hn(hn, part):
    """[1.3] Tabelle aus dem HN (original_names der Eingangsschichten); None, wenn die Namen fehlen."""
    m = {}
    for name, layer in hn['layers'].items():
        if layer.get('type') == 'input_layer':
            for o in layer.get('original_names') or []:
                if o in ONNX_INPUTS[part]:
                    m[short(name)] = o
    return table_from_names(m, part) if m else None


def inputs_json_path(model_path, part):
    """[1.3] hexapod_v5_<teil>_inputs.json im Ordner der HEF/HAR."""
    return os.path.join(os.path.dirname(os.path.abspath(model_path)), f'hexapod_v5_{part}_inputs.json')


def load_input_table(part, model_path=None):
    """[1.3] Zuordnung der Eingänge: Datei neben der HEF, sonst feste Tabelle (V5.0 … V5.4)."""
    p = inputs_json_path(model_path, part) if model_path else None
    if p and os.path.exists(p):
        with open(p) as f:
            return table_from_names(json.load(f), part)
    return dict(FIXED_INPUTS[part])


def onnx_feed(part, input_names, feats, geo=None, nchw=True):
    """[1.3] Feed für eine ONNX-Session nach Eingangsnamen; feats: Quelle → {Merkmal: NHWC}, geo: Ausgänge."""
    out = {}
    for name in input_names:
        src, feat = ONNX_INPUTS[part][name]
        a = geo[GEO_SOURCES[src]] if src in GEO_SOURCES else feats[src][feat]
        out[name] = np.transpose(a, (0, 3, 1, 2)) if nchw else a
    return out


def short(name):
    """'hexapod_v5_geometry_simplified/input_layer2' → 'input_layer2'"""
    return name.split('/')[-1]


def role_by_shape(shape, table):
    """Rolle zu einer Form (H, W, C) aus einer *_OUT_SHAPES-Tabelle, sonst None."""
    shape = tuple(int(s) for s in shape)
    for role, s in table.items():
        if s == shape:
            return role
    return None


def plan_inputs(dest_names_shapes, table, bb_role_to_name, feature_shapes=BACKBONE_OUT_SHAPES):
    """
    Plan für die Eingänge einer HEF: Liste (Zielname, Quelle, Quellname).
    dest_names_shapes: Liste (voller Name, Form HWC) der Eingänge.
    bb_role_to_name: {'f_s4': Name des Backbone-Ausgangs, ...}
    Prüft die Formen; bei Abweichung ValueError (lieber abbrechen als still falsch rechnen).
    """
    plan = []
    for name, shape in dest_names_shapes:
        key = short(name)
        if key not in table:
            raise ValueError(f"Eingang {name} nicht in der festen Zuordnung ({sorted(table)})")
        src, feat = table[key]
        expect = (GEOMETRY_OUT_SHAPES[GEO_SOURCES[src]] if src in GEO_SOURCES else feature_shapes[feat])
        if tuple(int(s) for s in shape) != expect:
            raise ValueError(f"Eingang {name}: Form {tuple(shape)}, erwartet {expect} für {src}/{feat}")
        plan.append((name, src, None if src in GEO_SOURCES else bb_role_to_name[feat]))   # [1.3]
    return plan


# [1.1] Detection mit getrennten Ausgängen (step1 --split-det)
DETECTION_SPLIT_CH = (4, 1, 41)                    # Reihenfolge im 46-Kanal-Kopf: reg | obj | cls


def merge_split_det(arrays, names=None):
    """
    [1.1] Liste von Arrays (…, H, W, C) → dieselbe Liste, aber je Skala reg/obj/cls (4/1/41 Kanäle) zu
    einem 46-Kanal-Array zusammengefügt. Ohne getrennte Ausgänge (kein 41-Kanal-Array) unverändert.
    names (optional): gleich lange Liste von Namen; dann zählen für die Zusammenführung nur Namen mit
    'det' oder 'yolo' (falls vorhanden) – schützt vor disp_s8 (60×80×1) im selben Dict.
    """
    arrays = list(arrays)
    if not any(a.shape[-1] == DETECTION_SPLIT_CH[2] for a in arrays):
        return arrays
    idx = list(range(len(arrays)))
    if names is not None:
        det = [i for i in idx if ('det' in names[i] or 'yolo' in names[i])]
        if det:
            idx = det
    used, merged = set(), []
    for i in idx:
        a = arrays[i]
        if a.shape[-1] != DETECTION_SPLIT_CH[2]:
            continue
        hw = a.shape[-3:-1]
        parts = []
        for c in DETECTION_SPLIT_CH[:2]:
            hit = [j for j in idx if j not in used and arrays[j].shape[-3:-1] == hw and arrays[j].shape[-1] == c]
            if len(hit) != 1:
                raise ValueError(f"getrennte Detection {hw}: {len(hit)} Ausgänge mit {c} Kanälen")
            parts.append(hit[0])
        used.update(parts + [i])
        merged.append(np.concatenate([arrays[parts[0]], arrays[parts[1]], a], axis=-1))
    rest = [a for j, a in enumerate(arrays) if j not in used]
    return rest + merged
