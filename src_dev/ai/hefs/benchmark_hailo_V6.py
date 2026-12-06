"""
benchmark_hailo_V6.py — 3-HEF-Pipeline: Schnittstelle zwischen den HEFs als UINT8 statt FLOAT32

Version 6.3 (06.12.2026)
    6.3: Standard-LUT f32. Gemessen 06.12.2026 (Pi, 8 TartanAir-Paare + 8 COCO-Bilder): f32 ist
         bitgleich mit HailoRT (0 LSB, gleiche Detektionen); f64 wich um bis zu 3 LSB ab.
    6.2: Bildpaare auch als *_left/*_right (TartanAir), Einzelbilder mit --mono (COCO: links = rechts,
         nur Detection aussagekräftig); Bilder wie im Training laden (Farbe → 640×480 → grau).
    6.1: Rechenvarianten der LUT (--lut, Sweep gegen die FLOAT32-Referenz), Vergleich auf Ebene
         der Detektionen nach Dekodierung + NMS, mehrere Bildpaare (--pairs).
         Anlass: Messung 06.12.2026 – Detection-Ausgänge wichen um 1–2 LSB ab (0,7–2,6 % der Werte).
    6.0: UINT8-Schnittstelle mit LUT, Messmatrix, CPU-Last, Ergebnisvergleich in LSB.

Hintergrund (Befund aus benchmark_hailo_V5.py + hailort.log):
    V5 liest die Backbone-Ausgänge als FLOAT32 und füttert Geometry/Detection mit FLOAT32.
    HailoRT rechnet dafür auf der CPU UINT8 -> FLOAT32 (Dequantisierung) und vor dem
    nächsten HEF FLOAT32 -> UINT8 (Quantisierung). Je Frame ~4 MB UINT8 = ~16 MB float32.
    Die Bytes lassen sich nicht 1:1 durchreichen, weil Ausgang und Folge-Eingang
    verschieden kalibriert sind (andere Scale/Zero-Point).

Variante 1 (dieses Skript):
    Backbone-Ausgänge, Normalen (Geometry -> Detection) und Eingänge von Geometry/Detection
    bleiben UINT8. Je Verbindung rechnet eine Tabelle mit 256 Einträgen UINT8 -> UINT8 um
    (aus quant_info beider Seiten). Mathematisch dasselbe wie Dequant + Quant, nur ohne float.
    Endausgaben (Disparität, Detection-Köpfe) bleiben FLOAT32 wie bisher.

Messmatrix (eine Änderung pro Test):
    float:activate     = V5 (Referenz): FLOAT32-Schnittstelle, activate + InferVStreams je Frame
    uint8:activate     = nur die Schnittstelle geändert
    uint8:scheduler    = zusätzlich Vstreams einmal öffnen, Model-Scheduler statt activate
    float:scheduler    = nur die Ausführung geändert (zum Trennen der beiden Effekte)

Ergebnisprüfung:
    Alle Varianten rechnen dasselbe Bildpaar. Die Ausgaben werden gegen float:activate
    verglichen, in LSB der jeweiligen Ausgabe (Quantisierungsschritt). Erwartung: 0, an
    Rundungsgrenzen höchstens 1 LSB an den Zwischen-Eingängen.

CPU-Last: Prozesszeit (inkl. HailoRT-Threads) / Wandzeit, in % eines Kerns (V5: ~58 %).

LUT-Varianten (6.1), Vermutung: HailoRT rechnet Dequant/Quant in float32, die LUT in float64:
    f64             (q_s - zp_s) * s_s / s_d + zp_d in float64, rint (wie 6.0)
    f32             dasselbe in float32, rint (halbe Werte zur geraden Zahl)
    f32_halfup      float32, floor(y + 0.5)
    f32_inv         float32, Division als Multiplikation mit 1/s_d, rint
    f32_inv_halfup  float32, 1/s_d, floor(y + 0.5)
    f32_trunc       float32, abschneiden (C-Cast)
    Der Sweep rechnet jede Variante gegen float:activate. Trifft eine Variante 0 LSB, ist die
    Ursache geklärt; sie wird dann mit --lut für alle Läufe gewählt.

Detektionen (6.1): Dekodierung wie in der Visualisierung von FusedHexapodModel_V5_0-Phase-1.py:
    Kanäle [reg 4 | obj 1 | cls 41], cx = (gx + σ(t0))·stride, w = exp(min(t2, 5))·stride,
    Score = σ(obj)·max σ(cls), Schwelle 0,30, NMS klassenunabhängig IoU 0,45.
    Vergleich je Bildpaar: Anzahl, zugeordnet (gleiche Klasse, IoU ≥ 0,5), nur in Referenz /
    nur im Test, Score-Differenz, kleinste IoU der Zuordnungen.

Usage (auf dem Pi, im Ordner mit den HEFs):
    python benchmark_hailo_V6.py
    python benchmark_hailo_V6.py --left l.png --right r.png      # echtes Paar für den Vergleich
    python benchmark_hailo_V6.py --pairs bilder/                 # alle *l.png mit passendem *r.png
    python benchmark_hailo_V6.py --pairs ../test_images/tartan --mono ../test_images/coco
    python benchmark_hailo_V6.py --lut f32 --configs float:activate,uint8:scheduler
    python benchmark_hailo_V6.py --configs uint8:scheduler --frames 200
    python benchmark_hailo_V6.py --hef-dir ../V5.2_.../hefs
"""

import argparse
import os
import sys
import time
from contextlib import ExitStack

import numpy as np
from hailo_platform import (
    HEF, VDevice, HailoStreamInterface,
    ConfigureParams, InferVStreams, InputVStreamParams, OutputVStreamParams,
    FormatType,
)

try:
    from hailo_platform import HailoSchedulingAlgorithm
except ImportError:  # ältere pyhailort
    HailoSchedulingAlgorithm = None

try:
    import cv2
except ImportError:
    cv2 = None

# =====================================================================
# KONFIGURATION
# =====================================================================
HEF_NAMES = {
    'backbone':  'hexapod_v5_backbone.hef',
    'geometry':  'hexapod_v5_geometry.hef',
    'detection': 'hexapod_v5_detection.hef',
}
IMG_SHAPE = (480, 640, 1)
DEFAULT_CONFIGS = 'float:activate,uint8:activate,uint8:scheduler,float:scheduler'


# =====================================================================
# QUANTISIERUNG / LUT
# =====================================================================
def quant_of(info):
    """(scale, zero_point, limvals_min, limvals_max) eines Vstreams."""
    qi = info.quant_info
    return float(qi.qp_scale), float(qi.qp_zp), float(qi.limvals_min), float(qi.limvals_max)


def hw_dtype(info):
    """Datentyp des Vstreams auf dem Chip (UINT8, selten UINT16)."""
    try:
        if info.format.type == FormatType.UINT16:
            return np.uint16
    except AttributeError:
        pass
    return np.uint8


def format_of(dtype):
    return FormatType.UINT16 if dtype == np.uint16 else FormatType.UINT8


LUT_VARIANTS = ('f64', 'f32', 'f32_halfup', 'f32_inv', 'f32_inv_halfup', 'f32_trunc')


def make_lut(src_scale, src_zp, src_dtype, dst_scale, dst_zp, dst_dtype, variant='f32'):
    """
    Tabelle Quellcode -> Zielcode: q_dst = clip(round((q_src - zp_s) * s_s / s_d + zp_d)).
    variant legt Rechengenauigkeit und Rundung fest (siehe Kopf). [V6.1]
    Gibt (lut, identisch, Anzahl abgeschnittener Quellcodes) zurück.
    """
    n = int(np.iinfo(src_dtype).max) + 1
    dmax = int(np.iinfo(dst_dtype).max)
    if variant == 'f64':
        x = (np.arange(n, dtype=np.float64) - src_zp) * src_scale
        q = np.rint(x / dst_scale + dst_zp)
    elif variant in LUT_VARIANTS:
        f = np.float32
        x = (np.arange(n, dtype=f) - f(src_zp)) * f(src_scale)
        if variant.startswith('f32_inv'):
            y = x * f(1.0 / dst_scale) + f(dst_zp)
        else:
            y = x / f(dst_scale) + f(dst_zp)
        if variant.endswith('halfup'):
            q = np.floor(y + f(0.5))
        elif variant == 'f32_trunc':
            q = np.trunc(np.clip(y, 0, dmax))
        else:
            q = np.rint(y)
        q = q.astype(np.float64)
    else:
        raise ValueError(f"Unbekannte LUT-Variante: {variant}")
    clipped = int(np.count_nonzero((q < 0) | (q > dmax)))
    lut = np.clip(q, 0, dmax).astype(dst_dtype)
    identity = (src_dtype == dst_dtype) and np.array_equal(lut, np.arange(n, dtype=dst_dtype))
    return lut, identity, clipped


def apply_lut(arr, lut, identity):
    if identity:
        return arr
    if cv2 is not None and arr.dtype == np.uint8 and lut.dtype == np.uint8:
        # cv2.LUT ist auf dem Pi (NEON) deutlich schneller als NumPy-Indexing.
        flat = np.ascontiguousarray(arr).reshape(-1, arr.shape[-1])
        return cv2.LUT(flat, lut).reshape(arr.shape)
    return lut[arr]


# =====================================================================
# ROUTING (gleiche Regeln wie V5, aber aus den Vstream-Infos statt aus einem Probelauf)
# =====================================================================
def build_plan(dest_infos, bb_out_infos):
    """
    Liste (Ziel-Eingang, Quelle, Backbone-Ausgang oder None).
    Quelle: 'img' | 'normals' | 'feat_l' | 'feat_r' | 'zeros'
    """
    plan = []
    used_l = set()
    for info in dest_infos:
        shape = tuple(info.shape)
        if shape == IMG_SHAPE:
            plan.append((info.name, 'img', None))
            continue
        if shape[-1] == 3 and shape[0] == 120:
            plan.append((info.name, 'normals', None))
            continue
        hit = None
        for o in bb_out_infos:
            if tuple(o.shape) == shape and o.name not in used_l:
                used_l.add(o.name)
                hit = ('feat_l', o.name)
                break
        if hit is None:
            for o in bb_out_infos:
                if tuple(o.shape) == shape:
                    hit = ('feat_r', o.name)
                    break
        if hit is None:
            print(f"   ⚠️ Kein Match für {info.name} {shape} → Nullen")
            plan.append((info.name, 'zeros', None))
        else:
            plan.append((info.name,) + hit)
    return plan


def find_normals_info(geo_out_infos):
    for info in geo_out_infos:
        s = tuple(info.shape)
        if s[-1] == 3 and s[-2] == 160:
            return info
    return None


def vstream_params(cls, ng, infos, type_for):
    """Vstream-Parameter mit Formattyp je Stream."""
    made = {}
    params = {}
    for info in infos:
        ft = type_for(info)
        if ft not in made:
            made[ft] = cls.make(ng, format_type=ft)
        params[info.name] = made[ft][info.name]
    return params


# =====================================================================
# PIPELINE
# =====================================================================
class Pipeline3HEF:
    def __init__(self, vdevice, hefs, iface, mode, verbose=True, lut_variant='f32'):
        assert iface in ('float', 'uint8') and mode in ('activate', 'scheduler')
        self.iface, self.mode = iface, mode
        self.lut_variant = lut_variant
        self.hef = hefs
        self.ng = {}
        for k in ('backbone', 'geometry', 'detection'):
            cp = ConfigureParams.create_from_hef(hefs[k], interface=HailoStreamInterface.PCIe)
            self.ng[k] = vdevice.configure(hefs[k], cp)[0]

        self.bb_in = hefs['backbone'].get_input_vstream_infos()[0]
        self.bb_out = list(hefs['backbone'].get_output_vstream_infos())
        self.geo_in = list(hefs['geometry'].get_input_vstream_infos())
        self.geo_out = list(hefs['geometry'].get_output_vstream_infos())
        self.det_in = list(hefs['detection'].get_input_vstream_infos())
        self.det_out = list(hefs['detection'].get_output_vstream_infos())
        self.normals_info = find_normals_info(self.geo_out)

        u8 = iface == 'uint8'
        F32 = FormatType.FLOAT32
        normals_name = self.normals_info.name if self.normals_info else None

        def t_bb_out(i):
            return format_of(hw_dtype(i)) if u8 else F32

        def t_in(i):
            return format_of(hw_dtype(i)) if u8 else F32

        def t_geo_out(i):
            return format_of(hw_dtype(i)) if (u8 and i.name == normals_name) else F32

        ng = self.ng
        self.p = {
            'bb': (vstream_params(InputVStreamParams, ng['backbone'], [self.bb_in],
                                  lambda i: FormatType.UINT8),
                   vstream_params(OutputVStreamParams, ng['backbone'], self.bb_out, t_bb_out)),
            'geo': (vstream_params(InputVStreamParams, ng['geometry'], self.geo_in, t_in),
                    vstream_params(OutputVStreamParams, ng['geometry'], self.geo_out, t_geo_out)),
            'det': (vstream_params(InputVStreamParams, ng['detection'], self.det_in, t_in),
                    vstream_params(OutputVStreamParams, ng['detection'], self.det_out,
                                   lambda i: F32)),
        }

        self.geo_plan = build_plan(self.geo_in, self.bb_out)
        self.det_plan = build_plan(self.det_in, self.bb_out)
        self.luts = {}
        if u8:
            self._build_luts(verbose)
        if verbose:
            self._print_plan()

        self._stack = None
        self._pipes = {}

    # -----------------------------------------------------------------
    def _src_quant(self, src, key):
        """(scale, zp, dtype) der Quelle einer Verbindung."""
        if src == 'img':
            return 1.0, 0.0, np.uint8          # Rohbild 0..255, wie V5 (img.astype(float32))
        if src == 'normals':
            s, z, _, _ = quant_of(self.normals_info)
            return s, z, hw_dtype(self.normals_info)
        info = next(o for o in self.bb_out if o.name == key)
        s, z, _, _ = quant_of(info)
        return s, z, hw_dtype(info)

    def set_lut_variant(self, variant):
        """Tabellen mit anderer Rechenvariante neu bauen (für den Sweep). [V6.1]"""
        self.lut_variant = variant
        self._build_luts(verbose=False)

    def _build_luts(self, verbose):
        if verbose:
            print(f"   🔢 Umrechnungstabellen (Quelle → Ziel), Variante {self.lut_variant}:")
        for stage, plan, infos in (('geo', self.geo_plan, self.geo_in),
                                   ('det', self.det_plan, self.det_in)):
            by_name = {i.name: i for i in infos}
            for dest, src, key in plan:
                if src == 'zeros' or (src == 'normals' and self.normals_info is None):
                    continue
                d = by_name[dest]
                ds, dz, dmin, dmax = quant_of(d)
                ss, sz, sdt = self._src_quant(src, key)
                lut, ident, clipped = make_lut(ss, sz, sdt, ds, dz, hw_dtype(d), self.lut_variant)
                self.luts[(stage, dest)] = (lut, ident)
                if verbose:
                    smin = (0 - sz) * ss
                    smax = (np.iinfo(sdt).max - sz) * ss
                    tag = 'identisch' if ident else f'LUT, {clipped} Codes abgeschnitten'
                    print(f"      {stage}:{dest:<45} ← {src:<7} {key or '':<40} "
                          f"[{smin:8.3f},{smax:8.3f}] → [{dmin:8.3f},{dmax:8.3f}]  {tag}")

    def _print_plan(self):
        print(f"   Routing Geometry: {[(d, s, k) for d, s, k in self.geo_plan]}")
        print(f"   Routing Detection: {[(d, s, k) for d, s, k in self.det_plan]}")
        print(f"   Normalen: {self.normals_info.name if self.normals_info else 'nicht gefunden'}")
        if self.iface == 'uint8':
            print(f"   LUT-Backend: {'cv2.LUT' if cv2 is not None else 'NumPy (langsamer, cv2 fehlt)'}")

    # -----------------------------------------------------------------
    def __enter__(self):
        if self.mode == 'scheduler':
            self._stack = ExitStack()
            for k, ngk in (('bb', 'backbone'), ('geo', 'geometry'), ('det', 'detection')):
                ip, op = self.p[k]
                self._pipes[k] = self._stack.enter_context(InferVStreams(self.ng[ngk], ip, op))
        return self

    def __exit__(self, *exc):
        if self._stack is not None:
            self._stack.close()
            self._stack = None
        self._pipes = {}
        return False

    def _infer_many(self, k, ngk, feeds):
        if self.mode == 'scheduler':
            return [self._pipes[k].infer(f) for f in feeds]
        ng = self.ng[ngk]
        ip, op = self.p[k]
        with ng.activate(ng.create_params()):
            with InferVStreams(ng, ip, op) as pipe:
                return [pipe.infer(f) for f in feeds]

    # -----------------------------------------------------------------
    def _feed(self, stage, plan, in_infos, img, normals, feat_l, feat_r):
        feed = {}
        u8 = self.iface == 'uint8'
        by_name = {i.name: i for i in in_infos}
        for dest, src, key in plan:
            if src == 'feat_l':
                a = feat_l[key]
            elif src == 'feat_r':
                a = feat_r[key]
            elif src == 'img':
                a = img if u8 else img.astype(np.float32)
            elif src == 'normals' and normals is not None:
                a = normals
            else:
                shape = (1,) + tuple(by_name[dest].shape)
                feed[dest] = np.zeros(shape, dtype=hw_dtype(by_name[dest]) if u8 else np.float32)
                continue
            if u8:
                lut, ident = self.luts[(stage, dest)]
                a = apply_lut(a, lut, ident)
            feed[dest] = a
        return feed

    def run(self, img_l, img_r):
        """Ein Frame. Gibt (Ausgaben als float32, Zeiten in ms) zurück."""
        t = {}
        t0 = time.perf_counter()
        feat_l, feat_r = self._infer_many('bb', 'backbone',
                                          [{self.bb_in.name: img_l}, {self.bb_in.name: img_r}])
        t1 = time.perf_counter()
        geo_feed = self._feed('geo', self.geo_plan, self.geo_in, img_l, None, feat_l, feat_r)
        t2 = time.perf_counter()
        geo_out = self._infer_many('geo', 'geometry', [geo_feed])[0]
        t3 = time.perf_counter()
        normals = geo_out.get(self.normals_info.name) if self.normals_info else None
        det_feed = self._feed('det', self.det_plan, self.det_in, img_l, normals, feat_l, feat_r)
        t4 = time.perf_counter()
        det_out = self._infer_many('det', 'detection', [det_feed])[0]
        t5 = time.perf_counter()
        # Nachbearbeitung: Normalen für Brain/Planung als float (nur bei uint8 nötig)
        if self.iface == 'uint8' and normals is not None:
            s, z, _, _ = quant_of(self.normals_info)
            geo_out = dict(geo_out)
            geo_out[self.normals_info.name] = (normals.astype(np.float32) - z) * s
        t6 = time.perf_counter()

        t['backbone'] = (t1 - t0) * 1000
        t['feed_geo'] = (t2 - t1) * 1000
        t['geometry'] = (t3 - t2) * 1000
        t['feed_det'] = (t4 - t3) * 1000
        t['detection'] = (t5 - t4) * 1000
        t['post'] = (t6 - t5) * 1000
        t['total'] = (t6 - t0) * 1000
        out = {}
        out.update({f'geo/{k}': v for k, v in geo_out.items()})
        out.update({f'det/{k}': v for k, v in det_out.items()})
        return out, t

    def out_scales(self):
        s = {f'geo/{i.name}': quant_of(i)[0] for i in self.geo_out}
        s.update({f'det/{i.name}': quant_of(i)[0] for i in self.det_out})
        return s


# =====================================================================
# HILFSFUNKTIONEN
# =====================================================================
def make_vdevice_params(mode):
    params = VDevice.create_params()
    if HailoSchedulingAlgorithm is None:
        if mode == 'scheduler':
            raise RuntimeError("HailoSchedulingAlgorithm fehlt in dieser pyhailort-Version")
        return params
    params.scheduling_algorithm = (HailoSchedulingAlgorithm.ROUND_ROBIN if mode == 'scheduler'
                                   else HailoSchedulingAlgorithm.NONE)
    return params


def load_image(path):
    if path.endswith('.npy'):
        a = np.load(path)
    else:
        if cv2 is None:
            sys.exit("cv2 fehlt: Bilder als .npy übergeben")
        # [V6.2] wie im Training (V27Dataset, COCO): Farbe lesen, ohne Rand auf 640×480, dann grau
        a = cv2.imread(path, cv2.IMREAD_COLOR)
        if a is None:
            sys.exit(f"Bild nicht lesbar: {path}")
        if a.shape[:2] != IMG_SHAPE[:2]:
            a = cv2.resize(a, (IMG_SHAPE[1], IMG_SHAPE[0]))
        a = cv2.cvtColor(a, cv2.COLOR_BGR2GRAY)
    a = np.asarray(a)
    if a.ndim == 3 and a.shape[-1] == 1:
        a = a[..., 0]
    if a.shape != IMG_SHAPE[:2]:
        a = cv2.resize(a, (IMG_SHAPE[1], IMG_SHAPE[0]))
    return a.astype(np.uint8).reshape((1,) + IMG_SHAPE)


IMG_EXT = ('.png', '.jpg', '.jpeg', '.npy')


def find_pairs(folder):
    """
    Bildpaare im Ordner: *left/*right (TartanAir, V6.2) oder *l/*r (l.png/r.png, 01_l.png/01_r.png).
    """
    pairs = []
    for f in sorted(os.listdir(folder)):
        stem, ext = os.path.splitext(f)
        if ext.lower() not in IMG_EXT:
            continue
        for lt, rt in (('left', 'right'), ('l', 'r')):   # [V6.2] 'left' zuerst prüfen
            if stem.endswith(lt):
                r = stem[:-len(lt)] + rt + ext
                if os.path.exists(os.path.join(folder, r)):
                    name = stem[:-len(lt)].rstrip('_-') or stem
                    pairs.append((name, os.path.join(folder, f), os.path.join(folder, r)))
                break
    return pairs


def find_mono(folder):
    """Einzelbilder (z. B. COCO); ohne Dateien, die schon zu einem Paar gehören. [V6.2]"""
    paired = {p for _, l, r in find_pairs(folder) for p in (l, r)}
    return [(os.path.splitext(f)[0], os.path.join(folder, f)) for f in sorted(os.listdir(folder))
            if os.path.splitext(f)[1].lower() in IMG_EXT and os.path.join(folder, f) not in paired]


def stats(vals):
    v = np.asarray(vals)
    return np.median(v), np.mean(v), np.percentile(v, 95)


def compare(ref, out, scales):
    """Abweichung je Ausgabe in LSB: Liste (Name, max LSB, % verschiedener Werte)."""
    rows = []
    for k, r in ref.items():
        if k not in out:
            rows.append((k, None, None))
            continue
        d = np.abs(out[k].astype(np.float64) - r.astype(np.float64))
        lsb = scales.get(k, 1.0) or 1.0
        rows.append((k, float(d.max() / lsb), float(np.count_nonzero(d > 0.5 * lsb) / d.size * 100)))
    return rows


def compare_pairs(refs, outs, scales):
    """compare() über mehrere Bildpaare: max über alle, Prozent gemittelt. [V6.1]"""
    agg = {}
    for ref, out in zip(refs, outs):
        for name, mx, pct in compare(ref, out, scales):
            a = agg.setdefault(name, [0.0, [], False])
            if mx is None:
                a[2] = True
                continue
            a[0] = max(a[0], mx)
            a[1].append(pct)
    return [(n, None if a[2] else a[0], None if a[2] else float(np.mean(a[1])))
            for n, a in agg.items()]


# =====================================================================
# DETEKTIONEN: DEKODIEREN, NMS, VERGLEICHEN [V6.1]
# =====================================================================
def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def iou_one(box, boxes):
    x1 = np.maximum(box[0], boxes[:, 0]); y1 = np.maximum(box[1], boxes[:, 1])
    x2 = np.minimum(box[2], boxes[:, 2]); y2 = np.minimum(box[3], boxes[:, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    a = (box[2] - box[0]) * (box[3] - box[1])
    b = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    return inter / np.maximum(a + b - inter, 1e-9)


def nms(boxes, scores, iou_thr):
    order = np.argsort(-scores)
    keep = []
    while order.size:
        i = order[0]
        keep.append(i)
        if order.size == 1:
            break
        ious = iou_one(boxes[i], boxes[order[1:]])
        order = order[1:][ious <= iou_thr]
    return np.array(keep, dtype=int)


def decode_dets(outputs, conf_thr=0.30, iou_thr=0.45):
    """
    Detection-Ausgänge (det/*, NHWC, Kanäle [reg 4 | obj 1 | cls n]) → (boxes xyxy px, scores, classes).
    Formel wie die Visualisierung im Training (FusedHexapodModel_V5_0-Phase-1.py).
    """
    all_b, all_s, all_c = [], [], []
    for k, a in outputs.items():
        if not k.startswith('det/'):
            continue
        a = np.asarray(a, dtype=np.float64)
        if a.ndim == 4:
            a = a[0]
        H, W, C = a.shape
        if C < 6 or IMG_SHAPE[0] % H:
            continue
        stride = IMG_SHAPE[0] // H
        obj = _sigmoid(a[..., 4])
        cls_p = _sigmoid(a[..., 5:])
        cls_id = cls_p.argmax(-1)
        conf = obj * cls_p.max(-1)
        ys, xs = np.nonzero(conf > conf_thr)
        if ys.size == 0:
            continue
        t = a[ys, xs]
        cx = (xs + _sigmoid(t[:, 0])) * stride
        cy = (ys + _sigmoid(t[:, 1])) * stride
        w = np.exp(np.minimum(t[:, 2], 5.0)) * stride
        h = np.exp(np.minimum(t[:, 3], 5.0)) * stride
        all_b.append(np.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], 1))
        all_s.append(conf[ys, xs])
        all_c.append(cls_id[ys, xs])
    if not all_b:
        return np.zeros((0, 4)), np.zeros(0), np.zeros(0, dtype=int)
    b, s, c = np.concatenate(all_b), np.concatenate(all_s), np.concatenate(all_c)
    keep = nms(b, s, iou_thr)
    return b[keep], s[keep], c[keep]


def match_dets(ref, test, iou_thr=0.5):
    """Gierige Zuordnung gleicher Klasse. Gibt Kennzahlen zurück."""
    rb, rs, rc = ref
    tb, ts, tc = test
    used = np.zeros(len(tb), dtype=bool)
    ious, dscore = [], []
    for i in np.argsort(-rs):
        cand = np.nonzero((~used) & (tc == rc[i]))[0]
        if cand.size == 0:
            continue
        io = iou_one(rb[i], tb[cand])
        j = int(np.argmax(io))
        if io[j] >= iou_thr:
            used[cand[j]] = True
            ious.append(float(io[j]))
            dscore.append(abs(float(ts[cand[j]] - rs[i])))
    m = len(ious)
    return {'ref': len(rb), 'test': len(tb), 'matched': m,
            'only_ref': len(rb) - m, 'only_test': len(tb) - m,
            'min_iou': min(ious) if ious else None,
            'max_dscore': max(dscore) if dscore else None}


def print_det_compare(title, refs, outs, names, conf_thr):
    print(f"   {title}")
    tot = {'ref': 0, 'test': 0, 'matched': 0, 'only_ref': 0, 'only_test': 0}
    worst_iou, worst_ds = 1.0, 0.0
    for name, ref, out in zip(names, refs, outs):
        r = match_dets(decode_dets(ref, conf_thr), decode_dets(out, conf_thr))
        for k in tot:
            tot[k] += r[k]
        if r['min_iou'] is not None:
            worst_iou = min(worst_iou, r['min_iou'])
            worst_ds = max(worst_ds, r['max_dscore'])
        flag = '' if r['only_ref'] == r['only_test'] == 0 else '  ⚠️'
        print(f"      {name:<28} Ref {r['ref']:3d}  Test {r['test']:3d}  zugeordnet {r['matched']:3d}  "
              f"nur Ref {r['only_ref']:2d}  nur Test {r['only_test']:2d}{flag}")
    print(f"      Summe: {tot['matched']}/{tot['ref']} zugeordnet, nur Ref {tot['only_ref']}, "
          f"nur Test {tot['only_test']}; kleinste IoU {worst_iou:.3f}, größte Score-Differenz {worst_ds:.4f}")


# =====================================================================
# MAIN
# =====================================================================
STEPS = ['backbone', 'feed_geo', 'geometry', 'feed_det', 'detection', 'post', 'total']


def run_config(hefs, iface, mode, pairs, n_frames, warmup, verbose, lut_variant='f32',
               ref_outputs=None, sweep=False):
    """
    Zeitmessung auf dem ersten Bildpaar, Ausgaben für alle Paare.
    Bei uint8 und sweep=True zusätzlich alle LUT-Varianten gegen ref_outputs. [V6.1]
    """
    print("\n" + "=" * 70)
    print(f"🚀 {iface}:{mode}" + (f"  (LUT {lut_variant})" if iface == 'uint8' else ''))
    print("=" * 70)
    img_l, img_r = pairs[0][1], pairs[0][2]
    sweep_res = {}
    with VDevice(make_vdevice_params(mode)) as vdevice:
        pipe = Pipeline3HEF(vdevice, hefs, iface, mode, verbose=verbose, lut_variant=lut_variant)
        with pipe:
            for _ in range(warmup):
                pipe.run(img_l, img_r)
            timings = []
            c0, w0 = time.process_time(), time.perf_counter()
            for i in range(n_frames):
                _, t = pipe.run(img_l, img_r)
                timings.append(t)
            # CPU-Last des ganzen Prozesses (inkl. HailoRT-Threads), in % eines Kerns
            cpu_pct = (time.process_time() - c0) / (time.perf_counter() - w0) * 100

            def all_outputs():
                res = []
                for _, l, r in pairs:
                    o, _ = pipe.run(l, r)
                    res.append({k: np.array(v, copy=True) for k, v in o.items()})
                return res

            outputs = all_outputs()
            scales = pipe.out_scales()
            if sweep and iface == 'uint8' and ref_outputs is not None:
                for v in LUT_VARIANTS:
                    pipe.set_lut_variant(v)
                    sweep_res[v] = all_outputs()
                pipe.set_lut_variant(lut_variant)

    print(f"\n{'Schritt':12} | {'Median':>9} | {'Mittel':>9} | {'p95':>9}")
    print("-" * 50)
    med = {}
    for s in STEPS:
        m, a, p = stats([t[s] for t in timings])
        med[s] = m
        if s == 'total':
            print("-" * 50)
        print(f"{s:12} | {m:7.2f}ms | {a:7.2f}ms | {p:7.2f}ms")
    med['cpu'] = cpu_pct
    print(f"\n🎯 {1000 / med['total']:.1f} FPS (Median), CPU {cpu_pct:.0f} % eines Kerns")
    return med, outputs, scales, sweep_res


def main():
    ap = argparse.ArgumentParser(description='3-HEF-Pipeline: FLOAT32- gegen UINT8-Schnittstelle')
    ap.add_argument('--hef-dir', default='.', help='Ordner mit den HEFs (default: .)')
    ap.add_argument('--configs', default=DEFAULT_CONFIGS,
                    help=f'Kommagetrennt, iface:mode (default: {DEFAULT_CONFIGS})')
    ap.add_argument('--frames', type=int, default=100)
    ap.add_argument('--warmup', type=int, default=10)
    ap.add_argument('--left', help='Linkes Bild (PNG/JPG grau oder .npy, 640×480)')
    ap.add_argument('--right', help='Rechtes Bild')
    ap.add_argument('--pairs', help='Ordner mit Bildpaaren *left/*right oder *l/*r (zusätzlich zu --left/--right)')
    ap.add_argument('--mono', help='Ordner mit Einzelbildern (z. B. COCO), links = rechts; nur Detection aussagekräftig')
    ap.add_argument('--lut', default='f32', choices=LUT_VARIANTS,
                    help='LUT-Variante für die uint8-Läufe (default f32 = wie HailoRT)')
    ap.add_argument('--no-sweep', action='store_true', help='LUT-Varianten nicht durchprobieren')
    ap.add_argument('--conf', type=float, default=0.30, help='Score-Schwelle für den Detektionsvergleich')
    ap.add_argument('--seed', type=int, default=0)
    args = ap.parse_args()

    configs = [tuple(c.strip().split(':')) for c in args.configs.split(',') if c.strip()]
    for c in configs:
        if len(c) != 2 or c[0] not in ('float', 'uint8') or c[1] not in ('activate', 'scheduler'):
            sys.exit(f"Ungültige Konfiguration: {':'.join(c)}")

    pairs = []
    if args.left and args.right:
        pairs.append((os.path.basename(args.left), load_image(args.left), load_image(args.right)))
    if args.pairs:
        for name, l, r in find_pairs(args.pairs):
            pairs.append((name, load_image(l), load_image(r)))
    if args.mono:
        for name, f in find_mono(args.mono):
            img = load_image(f)
            pairs.append((name + ' (mono)', img, img))
    if not pairs:
        print("⚠️ Kein Bildpaar angegeben: Zufallsbilder. Für den Ergebnisvergleich besser echte Paare.")
        rng = np.random.default_rng(args.seed)
        img_l = rng.integers(0, 256, size=(1,) + IMG_SHAPE, dtype=np.uint8)
        pairs.append(('zufall', img_l, np.roll(img_l, -8, axis=2)))  # 8 px Disparität
    print(f"Bildpaare: {len(pairs)} ({', '.join(p[0] for p in pairs)}); Zeitmessung auf dem ersten")

    hefs = {k: HEF(os.path.join(args.hef_dir, n)) for k, n in HEF_NAMES.items()}

    # Referenz zuerst, damit der Sweep im ersten uint8-Lauf gegen sie rechnen kann
    ref_key = ('float', 'activate') if ('float', 'activate') in configs else configs[0]
    configs = [ref_key] + [c for c in configs if c != ref_key]

    results = {}
    printed_luts = False
    swept = None
    for iface, mode in configs:
        verbose = not (iface == 'uint8' and printed_luts)
        ref_out = results[ref_key][1] if ref_key in results else None
        do_sweep = (not args.no_sweep and iface == 'uint8' and swept is None
                    and ref_key[0] == 'float' and ref_out is not None)
        results[(iface, mode)] = run_config(hefs, iface, mode, pairs, args.frames, args.warmup,
                                            verbose, args.lut, ref_out, do_sweep)
        if do_sweep:
            swept = (iface, mode)
        printed_luts |= iface == 'uint8'

    # ---------------------------------------------------------------
    print("\n" + "=" * 70)
    print("📊 ZUSAMMENFASSUNG (Median, ms)")
    print("=" * 70)
    head = f"{'Konfiguration':18}" + "".join(f"{s:>11}" for s in STEPS) + f"{'FPS':>8}{'CPU %':>8}"
    print(head)
    print("-" * len(head))
    for (iface, mode), (med, _, _, _) in results.items():
        print(f"{iface + ':' + mode:18}" + "".join(f"{med[s]:11.2f}" for s in STEPS)
              + f"{1000 / med['total']:8.1f}{med['cpu']:8.0f}")

    _, ref_outs, ref_scales, _ = results[ref_key]
    names = [p[0] for p in pairs]
    print(f"\n🔍 Rohausgaben gegen {ref_key[0]}:{ref_key[1]} (Abweichung in LSB, {len(pairs)} Paar(e))")
    for key, (_, outs, _, _) in results.items():
        if key == ref_key:
            continue
        rows = compare_pairs(ref_outs, outs, ref_scales)
        worst = max((r[1] for r in rows if r[1] is not None), default=0.0)
        print(f"   {key[0]}:{key[1]}  max {worst:.2f} LSB")
        for name, mx, pct in rows:
            if mx is None:
                print(f"      {name}: fehlt")
            elif mx > 0:
                print(f"      {name}: max {mx:.2f} LSB, {pct:.3f} % der Werte verschieden")

    best = None
    if swept is not None:
        sweep_res = results[swept][3]
        print(f"\n🧪 LUT-Varianten gegen {ref_key[0]}:{ref_key[1]} (im Lauf {swept[0]}:{swept[1]})")
        print(f"   {'Variante':16} {'max LSB':>8} {'% verschieden (Mittel über Ausgaben)':>38}")
        scores = []
        for v, outs in sweep_res.items():
            rows = [r for r in compare_pairs(ref_outs, outs, ref_scales) if r[1] is not None]
            mx = max((r[1] for r in rows), default=0.0)
            pct = float(np.mean([r[2] for r in rows])) if rows else 0.0
            scores.append((mx, pct, LUT_VARIANTS.index(v), v))  # bei Gleichstand Reihenfolge
            print(f"   {v:16} {mx:8.2f} {pct:38.4f}")
        best = min(scores)[3]
        mx_best = min(scores)[0]
        print(f"   → beste Variante: {best}" + (" (bitgleich mit HailoRT)" if mx_best == 0 else ""))

    print(f"\n🎯 Detektionen nach Dekodierung + NMS gegen {ref_key[0]}:{ref_key[1]} "
          f"(Score > {args.conf}, NMS 0,45, Zuordnung gleiche Klasse IoU ≥ 0,5)")
    for key, (_, outs, _, _) in results.items():
        if key == ref_key:
            continue
        lut = f", LUT {args.lut}" if key[0] == 'uint8' else ''
        print_det_compare(f"{key[0]}:{key[1]}{lut}", ref_outs, outs, names, args.conf)
    if best is not None and best != args.lut:
        print_det_compare(f"{swept[0]}:{swept[1]}, LUT {best} (beste aus dem Sweep)",
                          ref_outs, results[swept][3][best], names, args.conf)
    print("\nErwartung: Geometry 0 LSB. Detection: gleiche Detektionen; Abweichungen nur bei "
          "Kandidaten knapp an der Score-Schwelle.")


if __name__ == "__main__":
    main()
