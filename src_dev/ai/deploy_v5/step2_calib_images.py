"""
step2_calib_images.py — Schritt 2: Kalibrierbilder zusammenstellen

Version 1.2 (20.12.2026)          Environment: stereo_wsl (numpy, opencv)
    1.2: --n-pairs N: so viele Stereo-Paare aus den --pairs-Ordnern, der Rest von --n-stereo aus TartanAir.
         Ohne die Option wie bisher gleichmäßig aus allen gefundenen Paaren – bei V5.4 kamen so nur 2 von 768
         aus TartanGround (384 gefunden gegen Tausende in TartanAir), obwohl v54 zu 60 % auf TG trainiert ist.
    1.1: --calib-npy prüft Wertebereich und Typ; normiert gespeicherte Sätze ((x−114,495)/57,63) oder 0…1
         werden zurückgerechnet statt still per astype(uint8) zerstört.

Sammelt Bilder für die Quantisierung und speichert sie als Rohbilder (grau, 640×480, uint8).
Die Merkmale für Geometry/Detection rechnet erst Schritt 3 – mit der FP32-ONNX-Kette, nicht mit dem
DFC (V5.1/V5.2 hatten dort zwei Fehler: Zufallsdaten für die Geometry, fehlende Normierung).

Quellen (beliebig kombinierbar):
    --tartan ROOT   TartanAir: alle *_left.png mit passendem *_right.png (auch image_left/ → image_right/)
    --pairs DIR     weitere Stereo-Paare (*_left/*_right oder *l/*r), z. B. später echte SLARC-Bilder
    --mono DIR      Einzelbilder (COCO) – nur für Backbone/Detection, links = rechts
    --calib-npy L R alter Satz calib_left.npy / calib_right.npy (N,1,480,640, 0–255) aus V5.1/V5.2

Laden wie im Training: Farbe lesen → ohne Rand auf 640×480 → grau.

Ausgabe in --out:
    calib_left.npy    (N, 480, 640) uint8
    calib_right.npy   (N, 480, 640) uint8   (bei Einzelbildern = links)
    calib_stereo.npy  (N,) bool             True = echtes Paar (nur diese nutzt die Geometry)
    calib_sources.txt eine Zeile je Bild (Herkunft), für die Nachvollziehbarkeit

Usage:
    python step2_calib_images.py --tartan ~/datasets/tartanair --mono ~/datasets/coco/train2017 \\
        --n-stereo 768 --n-mono 256 --out ~/slarc_models/V5.3
"""

import argparse
import glob
import os
import sys

import numpy as np

try:
    import cv2
except ImportError:
    sys.exit("opencv fehlt (pip install opencv-python-headless)")

H, W = 480, 640
EXT = ('.png', '.jpg', '.jpeg')


def load_gray(path):
    a = cv2.imread(path, cv2.IMREAD_COLOR)
    if a is None:
        return None
    if a.shape[:2] != (H, W):
        a = cv2.resize(a, (W, H))
    return cv2.cvtColor(a, cv2.COLOR_BGR2GRAY)


def right_for(left):
    """Pfad des rechten Bildes zu einem linken (TartanAir und eigene Namensschemata)."""
    d, f = os.path.split(left)
    stem, ext = os.path.splitext(f)
    cands = []
    for lt, rt in (('_left', '_right'), ('left', 'right'), ('_l', '_r'), ('l', 'r')):
        if stem.endswith(lt):
            rstem = stem[:-len(lt)] + rt
            cands.append(os.path.join(d, rstem + ext))
            if os.path.basename(d).startswith('image_left'):
                cands.append(os.path.join(os.path.dirname(d), d.split(os.sep)[-1].replace('left', 'right'),
                                          rstem + ext))
            break
    for c in cands:
        if os.path.exists(c):
            return c
    return None


def find_stereo(root):
    pairs = []
    for p in sorted(glob.glob(os.path.join(root, '**', '*'), recursive=True)):
        if os.path.splitext(p)[1].lower() not in EXT:
            continue
        stem = os.path.splitext(os.path.basename(p))[0]
        if not (stem.endswith('left') or stem.endswith('_l') or stem == 'l'):
            continue
        r = right_for(p)
        if r:
            pairs.append((p, r))
    return pairs


def npy_to_u8(cl, cr, mean=114.495, std=57.63):
    """[1.1] Wertebereich des alten Satzes erkennen (Stichprobe) und passende Umrechnung nach uint8 liefern."""
    k = min(len(cl), 16)
    smp = np.concatenate([np.asarray(cl[:k], dtype=np.float32).ravel(), np.asarray(cr[:k], dtype=np.float32).ravel()])
    lo, hi, mu = float(smp.min()), float(smp.max()), float(smp.mean())
    print(f"   Typ {cl.dtype}, Form {cl.shape}, Stichprobe min {lo:.3f} max {hi:.3f} Mittel {mu:.3f}")
    if np.issubdtype(cl.dtype, np.integer) or (lo >= 0 and hi > 2.0):
        if hi <= 1.0 + 1e-6 and lo >= 0:
            pass
        else:
            print("   → Rohbild 0…255")
            return lambda a: np.clip(np.rint(a), 0, 255).astype(np.uint8)
    if lo >= 0 and hi <= 1.0 + 1e-6:
        print("   → skaliert 0…1, ×255")
        return lambda a: np.clip(np.rint(a.astype(np.float32) * 255), 0, 255).astype(np.uint8)
    if lo < 0 and hi < 10:
        print(f"   → normiert (x−{mean})/{std}, wird zurückgerechnet")
        return lambda a: np.clip(np.rint(a.astype(np.float32) * std + mean), 0, 255).astype(np.uint8)
    sys.exit(f"❌ Wertebereich {lo:.2f}…{hi:.2f} nicht eindeutig – bitte melden")


def find_mono(folder):
    return [p for p in sorted(glob.glob(os.path.join(folder, '**', '*'), recursive=True))
            if os.path.splitext(p)[1].lower() in EXT]


def pick(items, n, rng):
    if n <= 0 or not items:
        return []
    if len(items) <= n:
        return list(items)
    idx = rng.choice(len(items), size=n, replace=False)
    return [items[i] for i in sorted(idx)]


def main():
    ap = argparse.ArgumentParser(description='Schritt 2: Kalibrierbilder zusammenstellen')
    ap.add_argument('--tartan', help='TartanAir-Wurzelordner (rekursiv)')
    ap.add_argument('--pairs', action='append', default=[], help='weitere Ordner mit Stereo-Paaren (mehrfach)')
    ap.add_argument('--mono', action='append', default=[], help='Ordner mit Einzelbildern (mehrfach)')
    ap.add_argument('--calib-npy', nargs=2, metavar=('LEFT', 'RIGHT'), help='alter Satz (N,1,480,640)')
    ap.add_argument('--n-stereo', type=int, default=768, help='Anzahl Stereo-Paare (default 768)')
    ap.add_argument('--n-mono', type=int, default=256, help='Anzahl Einzelbilder (default 256)')
    ap.add_argument('--n-pairs', type=int, help='[1.2] davon aus --pairs (Rest TartanAir); Standard: gemischt')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--out', default=os.path.expanduser('~/slarc_models/V5.3'))
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    L, R, S, src = [], [], [], []

    if args.calib_npy:
        cl = np.load(args.calib_npy[0], mmap_mode='r')
        cr = np.load(args.calib_npy[1], mmap_mode='r')
        n = min(len(cl), len(cr))
        print(f"Alter Satz: {n} Paare aus {args.calib_npy[0]}")
        to_u8 = npy_to_u8(cl, cr)                                                    # [1.1]
        for i in range(n):
            L.append(to_u8(np.asarray(cl[i]).reshape(H, W)))
            R.append(to_u8(np.asarray(cr[i]).reshape(H, W)))
            S.append(True)
            src.append(f"calib_npy[{i}]")

    ta, extra = [], []
    if args.tartan:
        found = find_stereo(args.tartan)
        print(f"TartanAir: {len(found)} Paare gefunden in {args.tartan}")
        ta += found
    for d in args.pairs:
        found = find_stereo(d)
        print(f"Paare: {len(found)} in {d}")
        extra += found
    if args.n_pairs is not None:                                                     # [1.2]
        sel = pick(extra, args.n_pairs, rng)
        sel += pick(ta, args.n_stereo - len(sel), rng)
        print(f"Auswahl: {len(sel) - min(len(extra), args.n_pairs)} TartanAir + {min(len(extra), args.n_pairs)} "
              f"aus --pairs")
    else:
        sel = pick(ta + extra, args.n_stereo, rng)
    for l, r in sel:
        gl, gr = load_gray(l), load_gray(r)
        if gl is None or gr is None:
            print(f"   ⚠️ nicht lesbar: {l}")
            continue
        L.append(gl); R.append(gr); S.append(True); src.append(f"stereo\t{l}\t{r}")

    mono = []
    for d in args.mono:
        found = find_mono(d)
        print(f"Einzelbilder: {len(found)} in {d}")
        mono += found
    for p in pick(mono, args.n_mono, rng):
        g = load_gray(p)
        if g is None:
            print(f"   ⚠️ nicht lesbar: {p}")
            continue
        L.append(g); R.append(g); S.append(False); src.append(f"mono\t{p}")

    if not L:
        sys.exit("Keine Bilder – --tartan/--pairs/--mono/--calib-npy angeben")
    os.makedirs(args.out, exist_ok=True)
    L, R, S = np.stack(L), np.stack(R), np.array(S, dtype=bool)
    np.save(os.path.join(args.out, 'calib_left.npy'), L)
    np.save(os.path.join(args.out, 'calib_right.npy'), R)
    np.save(os.path.join(args.out, 'calib_stereo.npy'), S)
    with open(os.path.join(args.out, 'calib_sources.txt'), 'w') as f:
        f.write("\n".join(src) + "\n")
    print(f"\n✅ {len(L)} Bilder ({S.sum()} Stereo-Paare, {(~S).sum()} Einzelbilder) → {args.out}")
    print(f"   Helligkeit Mittel {L.mean():.1f}, Streuung {L.std():.1f} (Training normiert mit 114,5 / 57,6)")
    if S.sum() < 64:
        print("   ⚠️ Weniger als 64 Stereo-Paare – zu wenig für die Geometry")
    print("Weiter mit Schritt 3 (Environment hailo8_dfc).")


if __name__ == '__main__':
    main()
