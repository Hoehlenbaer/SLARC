"""
hef_layout.py — Feste Zuordnung der Ein- und Ausgänge der 3-HEF-Pipeline (FusedHexapodModel V5.x)

Version 1.0 (06.12.2026)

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

NORM_MEAN, NORM_STD = 114.495, 57.630

BACKBONE_OUT_SHAPES = {
    'f_s4': (120, 160, 64), 'f_s8': (60, 80, 128), 'f_s16': (30, 40, 128), 'f_s32': (15, 20, 256),
}
GEOMETRY_OUT_SHAPES = {'disp_s4': (120, 160, 1), 'normals_s4': (120, 160, 3), 'disp_s8': (60, 80, 1)}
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
        expect = (GEOMETRY_OUT_SHAPES['normals_s4'] if src == 'normals' else feature_shapes[feat])
        if tuple(int(s) for s in shape) != expect:
            raise ValueError(f"Eingang {name}: Form {tuple(shape)}, erwartet {expect} für {src}/{feat}")
        plan.append((name, src, None if src == 'normals' else bb_role_to_name[feat]))
    return plan
