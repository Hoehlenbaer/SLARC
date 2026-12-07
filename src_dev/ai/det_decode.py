"""
det_decode.py — Dekodierung der YOLO-Köpfe von FusedHexapodModel V5.x (nur NumPy)

Version 1.1 (07.12.2026)
    1.1: getrennte Detection-Ausgänge (reg/obj/cls je Skala) werden über hef_layout.merge_split_det zusammengefügt.

Genutzt von: hefs/benchmark_hailo_V6.py, check_det_decode.py, später ai_worker.py.

Kopf je Skala (DecoupledHead.forward): Kanäle [reg 4 | obj 1 | cls NUM_CLASSES] = 46 Kanäle,
Skalen s8 (60×80), s16 (30×40), s32 (15×20) bei 640×480. Die Segmentierung (120×160×6) kommt
aus derselben Detection-HEF und wird hier ausgeschlossen (nur Ausgänge mit genau 46 Kanälen).

Zwei Dekodierungen zum Vergleich:
    'train'  wie das Ziel im Loss (SimpleYOLOLoss._get_targets):
             reg_t = (gx - nx, gy - ny, log w, log h) in Gitter-Einheiten, Nachbarzellen ±1
             → cx = (nx + t0)·stride, w = exp(t2)·stride (ohne Sigmoid)
    'viz'    wie die Visualisierung im Trainingsskript:
             cx = (nx + σ(t0))·stride, w = exp(min(t2, 5))·stride
Score in beiden Fällen σ(obj)·max σ(cls), Klasse = argmax cls. NMS klassenunabhängig (wie die
Visualisierung) oder je Klasse.
"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from hef_layout import merge_split_det as _merge, DETECTION_SPLIT_CH as _SPLIT_CH  # noqa: E402  [1.1]

# 40 Klassen aus COCO (ROBOT_CAT_IDS im Trainingsskript) + 1 "unbekannt"
ROBOT_CAT_IDS = [1, 2, 3, 4, 6, 8, 10, 11, 13, 14, 15, 16, 17, 18, 27, 28, 31, 33, 44, 47, 51,
                 62, 63, 64, 65, 67, 70, 72, 73, 75, 76, 77, 78, 79, 81, 82, 84, 85, 86, 88]
COCO_NAMES = {
    1: 'person', 2: 'bicycle', 3: 'car', 4: 'motorcycle', 6: 'bus', 8: 'truck',
    10: 'traffic light', 11: 'fire hydrant', 13: 'stop sign', 14: 'parking meter', 15: 'bench',
    16: 'bird', 17: 'cat', 18: 'dog', 27: 'backpack', 28: 'umbrella', 31: 'handbag',
    33: 'suitcase', 44: 'bottle', 47: 'cup', 51: 'bowl', 62: 'chair', 63: 'couch',
    64: 'potted plant', 65: 'bed', 67: 'dining table', 70: 'toilet', 72: 'tv', 73: 'laptop',
    75: 'remote', 76: 'keyboard', 77: 'cell phone', 78: 'microwave', 79: 'oven', 81: 'sink',
    82: 'refrigerator', 84: 'book', 85: 'clock', 86: 'vase', 88: 'teddy bear',
}
CLASS_NAMES = [COCO_NAMES[c] for c in ROBOT_CAT_IDS] + ['unknown']
NUM_CLASSES = len(CLASS_NAMES)            # 41
HEAD_CH = 5 + NUM_CLASSES                 # 46
UNKNOWN_CLASS_ID = NUM_CLASSES - 1        # 40
COCO_TO_ROBOT = {cid: i for i, cid in enumerate(ROBOT_CAT_IDS)}

IMG_H, IMG_W = 480, 640
VARIANTS = ('train', 'viz')


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -60.0, 60.0)))


def head_arrays(outputs):
    """
    Aus einem Dict {Name: Array} die YOLO-Köpfe als Liste (stride, Array H×W×46) holen.
    Arrays NHWC (1,H,W,C) oder HWC; NCHW (1,C,H,W) wird erkannt und umgestellt.
    """
    heads = []
    names, arrs = [], []
    for k, a in outputs.items():
        a = np.asarray(a)
        if a.ndim == 4:
            a = a[0]
        if a.ndim != 3:
            continue
        if a.shape[-1] not in (HEAD_CH,) + _SPLIT_CH and a.shape[0] in (HEAD_CH,) + _SPLIT_CH:
            a = np.transpose(a, (1, 2, 0))          # CHW → HWC (ONNX)
        names.append(str(k)); arrs.append(a)
    for a in _merge(arrs, names):                   # [1.1] getrennte Köpfe zusammenführen
        if a.shape[-1] != HEAD_CH:
            continue                                  # z. B. Segmentierung (6 Kanäle)
        H = a.shape[0]
        if IMG_H % H:
            continue
        heads.append((IMG_H // H, a.astype(np.float64)))
    return sorted(heads, key=lambda x: x[0])


def iou_one(box, boxes):
    x1 = np.maximum(box[0], boxes[:, 0]); y1 = np.maximum(box[1], boxes[:, 1])
    x2 = np.minimum(box[2], boxes[:, 2]); y2 = np.minimum(box[3], boxes[:, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    a = (box[2] - box[0]) * (box[3] - box[1])
    b = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    return inter / np.maximum(a + b - inter, 1e-9)


def nms(boxes, scores, iou_thr, classes=None):
    """Indizes der behaltenen Boxen. Mit classes: NMS je Klasse."""
    if classes is not None:
        keep = []
        for c in np.unique(classes):
            idx = np.nonzero(classes == c)[0]
            keep.extend(idx[nms(boxes[idx], scores[idx], iou_thr)])
        keep = np.array(keep, dtype=int)
        return keep[np.argsort(-scores[keep])] if keep.size else keep
    order = np.argsort(-scores)
    keep = []
    while order.size:
        i = order[0]
        keep.append(i)
        if order.size == 1:
            break
        order = order[1:][iou_one(boxes[i], boxes[order[1:]]) <= iou_thr]
    return np.array(keep, dtype=int)


def decode(outputs, variant='train', conf_thr=0.30, iou_thr=0.45, per_class_nms=False,
           max_det=300):
    """
    outputs: Dict mit den Ausgängen der Detection (Hailo oder ONNX).
    Rückgabe: boxes (N×4, x1 y1 x2 y2 in Pixeln 640×480), scores (N), classes (N).
    """
    if variant not in VARIANTS:
        raise ValueError(f"Unbekannte Dekodierung: {variant}")
    bs, ss, cs = [], [], []
    for stride, a in head_arrays(outputs):
        obj = sigmoid(a[..., 4])
        cls_p = sigmoid(a[..., 5:])
        conf = obj * cls_p.max(-1)
        ys, xs = np.nonzero(conf > conf_thr)
        if ys.size == 0:
            continue
        t = a[ys, xs]
        if variant == 'train':
            cx = (xs + t[:, 0]) * stride
            cy = (ys + t[:, 1]) * stride
            w = np.exp(np.minimum(t[:, 2], 8.0)) * stride     # min() nur gegen Überlauf
            h = np.exp(np.minimum(t[:, 3], 8.0)) * stride
        else:
            cx = (xs + sigmoid(t[:, 0])) * stride
            cy = (ys + sigmoid(t[:, 1])) * stride
            w = np.exp(np.minimum(t[:, 2], 5.0)) * stride
            h = np.exp(np.minimum(t[:, 3], 5.0)) * stride
        bs.append(np.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], 1))
        ss.append(conf[ys, xs])
        cs.append(cls_p[ys, xs].argmax(-1))
    if not bs:
        return np.zeros((0, 4)), np.zeros(0), np.zeros(0, dtype=int)
    b, s, c = np.concatenate(bs), np.concatenate(ss), np.concatenate(cs)
    b[:, [0, 2]] = np.clip(b[:, [0, 2]], 0, IMG_W)
    b[:, [1, 3]] = np.clip(b[:, [1, 3]], 0, IMG_H)
    keep = nms(b, s, iou_thr, c if per_class_nms else None)[:max_det]
    return b[keep], s[keep], c[keep]


def match(ref, test, iou_thr=0.5):
    """
    Gierige Zuordnung gleicher Klasse (ref absteigend nach Score).
    Rückgabe: Dict mit Kennzahlen und Liste der Paare (i_ref, i_test, iou).
    """
    rb, rs, rc = ref
    tb, ts, tc = test
    used = np.zeros(len(tb), dtype=bool)
    pairs = []
    for i in np.argsort(-np.asarray(rs, dtype=float)) if len(rb) else []:
        cand = np.nonzero((~used) & (tc == rc[i]))[0]
        if cand.size == 0:
            continue
        io = iou_one(rb[i], tb[cand])
        j = int(np.argmax(io))
        if io[j] >= iou_thr:
            used[cand[j]] = True
            pairs.append((int(i), int(cand[j]), float(io[j])))
    m = len(pairs)
    return {'ref': len(rb), 'test': len(tb), 'matched': m,
            'only_ref': len(rb) - m, 'only_test': len(tb) - m, 'pairs': pairs}
