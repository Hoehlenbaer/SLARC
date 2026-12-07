"""
tartanground_fetch.py — TartanGround-Trajektorien mit SLARC-ähnlicher Kamerahöhe auswählen und laden (WSL)

Version 1.2 (07.12.2026)
    1.2: verify – Kamerahöhe aus der Tiefe der Frontkamera schätzen (Bodenpixel unten) und mit robot_height
         aus meta vergleichen; select mit --min-height (Standard 0,50 statt Band unten).
    1.1: echte Importfehlermeldung ausgeben; Installation mit Submodulen.

Idee: Auf ebenem Boden gilt für jede Bildzeile d = B/h · (v − c_y), unabhängig von f. Entscheidend ist also das
Verhältnis Basis/Höhe. SLARC: 0,065 m / 0,175 m ≈ 0,37 (Hardware_Interfaces.md). TartanGround: Basis 0,25 m
(tartanairpy read_disparity: f·B = 80 bei f = 320) → passende Höhe ≈ 0,67 m. Die Roboterhöhe wird je Trajektorie
zufällig aus 0,5–1,5 m gewählt (Paper) und steht laut Projektseite im meta.

Ablauf in vier Schritten (jeder einzeln aufrufbar, Ergebnisse als Dateien unter --root):
    meta      lädt metadata.zip aller Trajektorien (insgesamt ≈ 2,9 GB) und entpackt sie
    heights   sucht die Roboter- bzw. Kamerahöhe in den meta-Dateien → tg_heights.csv
              Das Format von meta ist hier nicht bekannt (Hugging Face aus der Entwicklungsumgebung nicht
              erreichbar). Findet das Skript nichts, zeigt es Dateinamen und Anfänge – bitte an Claude schicken.
    select    wählt Trajektorien im Höhenband, verteilt über Umgebungen, bis --max-gb → tg_selection.csv
    download  lädt für die Auswahl image (lcam_front, rcam_front) und depth (lcam_front), entpackt,
              löscht die zip-Dateien; optional --keep-every N dünnt die Bilder aus (10 Hz sind sehr redundant)

Größen (download_ground_files.txt, alle 878 Trajektorien): image_lcam_front 874 GB, image_rcam_front 874 GB,
depth_lcam_front 503 GB. Ein Viertel davon ≈ 560 GB – daher das Budget --max-gb.

Voraussetzung: tartanairpy (git clone --recursive https://github.com/castacks/tartanairpy && pip install -e tartanairpy),
huggingface_hub.

Usage:
    python tartanground_fetch.py meta     --root ~/datasets/TartanGround
    python tartanground_fetch.py heights  --root ~/datasets/TartanGround
    python tartanground_fetch.py select   --root ~/datasets/TartanGround --max-gb 150
    python tartanground_fetch.py download --root ~/datasets/TartanGround --keep-every 3
"""

import argparse
import csv
import glob
import json
import os
import re
import sys
from collections import defaultdict

SLARC_B, SLARC_H, TG_B = 0.065, 0.175, 0.25
FILES = ('image_lcam_front', 'image_rcam_front', 'depth_lcam_front')
VERSIONS = ('omni', 'diff', 'anymal')


def ta_module():
    try:
        import tartanair as ta
    except ImportError as e:                                           # [1.1] echte Ursache zeigen
        sys.exit(f"tartanair nicht importierbar: {e}\n"
                 "Installation: git clone --recursive https://github.com/castacks/tartanairpy && "
                 "pip install -e tartanairpy (bei vorhandenem Klon: git submodule update --init --recursive)")
    return ta


def file_list(ta):
    """download_ground_files.txt aus tartanairpy → {(env, ver, traj): {name: GB}}"""
    path = os.path.join(os.path.dirname(ta.__file__), 'download_ground_files.txt')
    if not os.path.exists(path):
        sys.exit(f"{path} fehlt – tartanairpy zu alt?")
    res = defaultdict(dict)
    for line in open(path):
        p = line.split()
        if len(p) < 2:
            continue
        t = p[0].split('/')
        if len(t) == 4 and t[1].startswith('Data_') and t[2].startswith('P'):
            res[(t[0], t[1][5:], t[2])][t[3][:-4]] = float(p[1])
    return res


def traj_dir(root, env, ver, traj):
    return os.path.join(root, env, f'Data_{ver}', traj)


# ---------------------------------------------------------------- meta
def cmd_meta(args):
    ta = ta_module()
    ta.init(args.root)
    envs = sorted({k[0] for k in file_list(ta)}) if not args.env else args.env
    print(f"metadata für {len(envs)} Umgebungen, Versionen {args.version or list(VERSIONS)}")
    ta.download_ground(env=envs, version=args.version or list(VERSIONS), traj=[], modality=['meta'],
                       camera_name=[], unzip=True, delete_zip=True, num_workers=args.workers)


# ---------------------------------------------------------------- heights
HEIGHT_KEYS = re.compile(r'(robot_?height|camera_?height|cam_?height|height)\W{0,6}[:=]?\s*"?(-?\d+(?:\.\d+)?)',
                         re.IGNORECASE)


def find_height(tdir):
    """Durchsucht Text-/JSON-/YAML-Dateien der Trajektorie (ohne Bild- und Tiefenordner) nach einer Höhe."""
    hits = []
    for f in sorted(glob.glob(os.path.join(tdir, '**', '*'), recursive=True)):
        if os.path.isdir(f) or re.search(r'(image|depth|seg)_[lr]cam', f):
            continue
        if os.path.splitext(f)[1].lower() not in ('.json', '.yaml', '.yml', '.txt', '.csv', '.ini', '.cfg', ''):
            continue
        if os.path.getsize(f) > 2_000_000:
            continue
        try:
            text = open(f, errors='ignore').read()
        except OSError:
            continue
        if f.endswith('.json'):
            try:
                def walk(o, path=''):
                    if isinstance(o, dict):
                        for k, v in o.items():
                            walk(v, f'{path}.{k}')
                    elif isinstance(o, (int, float)) and 'height' in path.lower():
                        hits.append((os.path.relpath(f, tdir), path.lstrip('.'), float(o)))
                walk(json.loads(text))
                continue
            except ValueError:
                pass
        for m in HEIGHT_KEYS.finditer(text):
            hits.append((os.path.relpath(f, tdir), m.group(1), float(m.group(2))))
    return hits


def cmd_heights(args):
    ta = ta_module()
    trajs = sorted(file_list(ta))
    rows, missing, shown = [], 0, 0
    for env, ver, traj in trajs:
        tdir = traj_dir(args.root, env, ver, traj)
        if not os.path.isdir(tdir):
            missing += 1
            continue
        hits = [h for h in find_height(tdir) if 0.05 < h[2] < 5.0]       # Bildhöhen in px (640) ausschließen
        if hits:
            f, key, h = hits[0]
            rows.append({'env': env, 'version': ver, 'traj': traj, 'height_m': h, 'source': f'{f}:{key}',
                         'n_hits': len(hits)})
        elif shown < 2:
            shown += 1
            print(f"\n⚠️ keine Höhe gefunden in {tdir}. Dateien:")
            for f in sorted(glob.glob(os.path.join(tdir, '**', '*'), recursive=True))[:30]:
                if os.path.isfile(f):
                    head = open(f, errors='ignore').read(300).replace('\n', ' | ')
                    print(f"   {os.path.relpath(f, tdir)}  ({os.path.getsize(f)} B): {head[:200]}")
    out = os.path.join(args.root, 'tg_heights.csv')
    with open(out, 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=['env', 'version', 'traj', 'height_m', 'source', 'n_hits'])
        w.writeheader()
        w.writerows(rows)
    print(f"\n{len(rows)} Trajektorien mit Höhe, {len(trajs) - len(rows) - missing} ohne, {missing} ohne meta-Ordner")
    if rows:
        hs = sorted(r['height_m'] for r in rows)
        print(f"Höhen: min {hs[0]:.2f}  Median {hs[len(hs) // 2]:.2f}  max {hs[-1]:.2f} m; Quelle z. B. {rows[0]['source']}")
        print("Prüfen: Ist das die Kamerahöhe über Boden? Sonst --height-offset in select (Kamera über Roboterhöhe).")
    print(f"→ {out}")


# ---------------------------------------------------------------- select
def cmd_select(args):
    ta = ta_module()
    sizes = file_list(ta)
    target = TG_B * args.slarc_height / args.slarc_baseline
    lo, hi = max(args.min_height, target * (1 - args.tol)), target * (1 + args.tol)   # [1.2]
    src = os.path.join(args.root, 'tg_heights.csv')
    if not os.path.exists(src):
        sys.exit(f"{src} fehlt – erst 'heights'")
    cand = []
    for r in csv.DictReader(open(src)):
        h = float(r['height_m']) + args.height_offset
        if lo <= h <= hi and (not args.version or r['version'] in args.version):
            gb = sum(sizes[(r['env'], r['version'], r['traj'])].get(f, 0.0) for f in FILES)
            cand.append((r['env'], r['version'], r['traj'], h, gb))
    print(f"Zielhöhe {target:.2f} m (SLARC B/h = {args.slarc_baseline}/{args.slarc_height}), Band {lo:.2f}–{hi:.2f} m: "
          f"{len(cand)} Trajektorien, zusammen {sum(c[4] for c in cand):.0f} GB")
    # Reihum über Umgebungen, je Umgebung die Höhe nahe am Ziel zuerst – Vielfalt vor Menge
    by_env = defaultdict(list)
    for c in cand:
        by_env[c[0]].append(c)
    for e in by_env:
        by_env[e].sort(key=lambda c: abs(c[3] - target))
    sel, total = [], 0.0
    while any(by_env.values()):
        for e in sorted(by_env):
            if not by_env[e]:
                continue
            c = by_env[e].pop(0)
            if total + c[4] <= args.max_gb:
                sel.append(c)
                total += c[4]
        if total >= args.max_gb * 0.98:
            break
    out = os.path.join(args.root, 'tg_selection.csv')
    with open(out, 'w', newline='') as fh:
        w = csv.writer(fh)
        w.writerow(['env', 'version', 'traj', 'height_m', 'gb'])
        w.writerows([(e, v, t, f'{h:.3f}', f'{g:.2f}') for e, v, t, h, g in sel])
    per_ver = defaultdict(int)
    for c in sel:
        per_ver[c[1]] += 1
    print(f"Auswahl: {len(sel)} Trajektorien aus {len({c[0] for c in sel})} Umgebungen, {total:.0f} GB "
          f"({dict(per_ver)}) → {out}")


# ---------------------------------------------------------------- verify
def read_depth_png(path):
    """TartanAir v2 / TartanGround: float32 als RGBA-PNG (tartanairpy reader.read_depth)."""
    import cv2
    a = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    return a.view('<f4')[..., 0] if a is not None and a.ndim == 3 and a.shape[2] == 4 else None


def cmd_verify(args):
    """[1.2] Höhe ≈ Z · (v − c_y) / f auf ebenem Boden; Median über die unteren Bildzeilen und Bilder."""
    import numpy as np
    heights = {}
    src = os.path.join(args.root, 'tg_heights.csv')
    if os.path.exists(src):
        heights = {(r['env'], r['version'], r['traj']): float(r['height_m']) for r in csv.DictReader(open(src))}
    done_file = os.path.join(args.root, 'tg_done.txt')
    keys = open(done_file).read().split() if os.path.exists(done_file) else []
    if not keys:
        sys.exit("keine geladenen Trajektorien (tg_done.txt)")
    f = 320.0                                                   # 640 px, 90° Bildwinkel
    print(f"{'Trajektorie':<40} {'meta':>6} {'Tiefe':>6} {'Verh.':>6}  (Median der Bodenzeilen, m)")
    ratios = []
    for key in keys[:args.n_verify]:
        env, ver, traj = key.split('/')
        d = sub_dir(traj_dir(args.root, env, ver, traj), 'depth_lcam_front')
        files = sorted(glob.glob(os.path.join(d, '*.png')))[::max(1, len(glob.glob(os.path.join(d, '*.png'))) // 20)]
        est = []
        for fp in files[:20]:
            z = read_depth_png(fp)
            if z is None:
                continue
            H, W = z.shape
            cy = (H - 1) / 2.0
            rows = np.arange(H - 60, H - 10)                     # unterste Zeilen, ohne Rand
            band = z[rows][:, W // 4:3 * W // 4]
            h = band * ((rows - cy) / f)[:, None]
            est.append(np.median(h[np.isfinite(h) & (band > 0) & (band < 50)]))
        if not est:
            continue
        hd = float(np.median(est))
        hm = heights.get((env, ver, traj))
        ratios.append(hd / hm if hm else np.nan)
        print(f"{key:<40} {hm if hm else float('nan'):6.2f} {hd:6.2f} {hd / hm if hm else float('nan'):6.2f}")
    r = np.array([x for x in ratios if np.isfinite(x)])
    if r.size:
        print(f"\nTiefe / meta im Median {np.median(r):.2f} – ≈ 1 heißt: robot_height ist die Kamerahöhe über Boden. "
              f"Sonst Differenz als --height-offset in select.")


# ---------------------------------------------------------------- download
def sub_dir(tdir, sub):
    """Ordner einer Modalität; Name nach dem Entpacken nicht gesichert, daher notfalls suchen."""
    d = os.path.join(tdir, sub)
    if os.path.isdir(d):
        return d
    hits = [h for h in glob.glob(os.path.join(tdir, '**', sub + '*'), recursive=True) if os.path.isdir(h)]
    return hits[0] if hits else d


def thin(tdir, keep_every):
    """Behält jedes N-te Bild (nach Bildnummer) in den drei Ordnern, gleiche Nummern überall."""
    removed = 0
    for sub in FILES:
        for f in glob.glob(os.path.join(sub_dir(tdir, sub), '*.png')):
            m = re.match(r'(\d+)_', os.path.basename(f))
            if m and int(m.group(1)) % keep_every:
                os.remove(f)
                removed += 1
    return removed


def cmd_download(args):
    ta = ta_module()
    ta.init(args.root)
    src = os.path.join(args.root, 'tg_selection.csv')
    if not os.path.exists(src):
        sys.exit(f"{src} fehlt – erst 'select'")
    sel = list(csv.DictReader(open(src)))
    done_file = os.path.join(args.root, 'tg_done.txt')
    done = set(open(done_file).read().split()) if os.path.exists(done_file) else set()
    for i, r in enumerate(sel):
        key = f"{r['env']}/{r['version']}/{r['traj']}"
        if key in done:
            continue
        print(f"\n[{i + 1}/{len(sel)}] {key}  h {r['height_m']} m  {r['gb']} GB", flush=True)
        # zwei Aufrufe, sonst käme depth_rcam_front unnötig mit (Kreuzprodukt Modalität × Kamera)
        ta.download_ground(env=[r['env']], version=[r['version']], traj=[r['traj']], modality=['image'],
                           camera_name=['lcam_front', 'rcam_front'], unzip=True, delete_zip=True,
                           num_workers=args.workers)
        ta.download_ground(env=[r['env']], version=[r['version']], traj=[r['traj']], modality=['depth'],
                           camera_name=['lcam_front'], unzip=True, delete_zip=True, num_workers=args.workers)
        tdir = traj_dir(args.root, r['env'], r['version'], r['traj'])
        n = {s: len(glob.glob(os.path.join(sub_dir(tdir, s), '*.png'))) for s in FILES}
        if not all(n.values()):
            print(f"   ⚠️ unvollständig: {n} – nicht als fertig markiert")
            continue
        if args.keep_every > 1:
            print(f"   ausgedünnt: {thin(tdir, args.keep_every)} Dateien entfernt (jedes {args.keep_every}. Bild bleibt)")
        with open(done_file, 'a') as fh:
            fh.write(key + '\n')
    print(f"\nFertig. Erledigt: {done_file}")


def main():
    ap = argparse.ArgumentParser(description='TartanGround für SLARC auswählen und laden')
    ap.add_argument('cmd', choices=['meta', 'heights', 'select', 'download', 'verify'])
    ap.add_argument('--root', required=True, help='Zielordner, z. B. ~/datasets/TartanGround')
    ap.add_argument('--env', nargs='*', default=[], help='nur diese Umgebungen (Standard: alle)')
    ap.add_argument('--version', nargs='*', default=[], choices=VERSIONS, help='nur diese Robotertypen')
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--slarc-height', type=float, default=SLARC_H, help='Kamerahöhe SLARC in m (CAD 0,175)')
    ap.add_argument('--slarc-baseline', type=float, default=SLARC_B, help='Basis SLARC in m')
    ap.add_argument('--tol', type=float, default=0.20, help='Band ± relativ zur Zielhöhe')
    ap.add_argument('--min-height', type=float, default=0.0,
                    help='[1.2] untere Grenze des Bands in m (überschreibt Ziel·(1−tol), z. B. 0.50)')
    ap.add_argument('--n-verify', type=int, default=10, help='[1.2] so viele geladene Trajektorien prüfen')
    ap.add_argument('--height-offset', type=float, default=0.0,
                    help='addiert auf die meta-Höhe, falls diese nicht die Kamerahöhe ist')
    ap.add_argument('--max-gb', type=float, default=150.0, help='Budget für image L/R + depth L (zip-Größe)')
    ap.add_argument('--keep-every', type=int, default=1, help='nur jedes N-te Bild behalten (1 = alle)')
    args = ap.parse_args()
    args.root = os.path.abspath(os.path.expanduser(args.root))
    os.makedirs(args.root, exist_ok=True)
    {'meta': cmd_meta, 'heights': cmd_heights, 'select': cmd_select, 'download': cmd_download,
     'verify': cmd_verify}[args.cmd](args)


if __name__ == '__main__':
    main()
