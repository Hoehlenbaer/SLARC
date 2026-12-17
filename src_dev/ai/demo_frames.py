"""
demo_frames.py — Bildfolgen für das Demo-Video (TartanGround, WSL)

Version 1.1 (17.12.2026)          Environment: stereo_wsl (torch für 'scan', sonst numpy/cv2)

    1.1: --classes (nur diese Klassen zählen, Namen wie det_decode.CLASS_NAMES, Komma-getrennt) und
         --hide-unknown (Klasse 'unknown' nicht zählen; Standard aus – 'unknown' ist gewollt). Anlass: Scan
         17.12.2026 mit vielen Fehlklassen bei Score 0,3 (bird, person, traffic light in Szenen ohne solche).

Zweck (Marco, 17.12.2026): Video über 2–3 Trajektorien, FP32 (PC) neben quantisiert (Hailo, Pi), für die README.
Zwei Schritte:

  scan    Welche Trajektorien zeigen etwas, worauf der YOLO-Kopf anspricht? FP32 (Torch-Checkpoint, GPU) über
          jede --step-te Aufnahme, Detektionen über --conf je Klasse gezählt. Standard nur Holdout-Umgebungen
          (jede 7. sortiert, wie im Tuning); --all nimmt die Trainings-Umgebungen dazu (dort ist das Stereo
          geschönt, weil das Netz die Szenen kennt – im Video kennzeichnen).
  export  Aufeinanderfolgende Bildpaare einer Trajektorie wie im Training aufbereitet (Mitte 568×426 → 640×480,
          Farbe), als <tag>_<nr>_left.png / _right.png für benchmark_hailo_V6.py --pairs, dazu die GT-Disparität
          <tag>_<nr>_gt.npy (float16, Vollbild-px) und meta.json (fx, fB, Quelle, Bildrate).

Aufruf:
    conda activate stereo_wsl
    cd ~/SLARC/src_dev/ai
    python demo_frames.py scan --ckpt /mnt/h/slarc_runs/v54/checkpoint_v5_3_best.pth \
        --tg-root /mnt/h/datasets/TartanGround [--all] [--step 10]
    python demo_frames.py export --tg-root /mnt/h/datasets/TartanGround \
        --traj <Umgebung>/<…>/<Trajektorie> --start 0 --count 300 --tag hospital --out ~/demo/hospital
Danach auf dem Pi (Ordner kopieren, Ausgabe zurückkopieren):
    python benchmark_hailo_V6.py --pairs ~/demo/hospital --configs uint8:scheduler --no-sweep \
        --frames 50 --dump ~/demo/hospital_dump
"""

import argparse
import contextlib
import importlib.util
import io
import json
import os
import sys
from collections import Counter

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import det_decode as dd  # noqa: E402


def load_tuning():
    spec = importlib.util.spec_from_file_location(
        'T', os.path.join(HERE, 'training', 'FusedHexapodModel_V5_3-Tuning.py'))
    T = importlib.util.module_from_spec(spec)
    with contextlib.redirect_stdout(io.StringIO()):
        spec.loader.exec_module(T)
    return T


def trajectories(T, root, include_train):
    trajs = T.tg_trajectories(root)
    envs = sorted({e for e, _ in trajs})
    hold = {e for i, e in enumerate(envs) if i % T.CONFIG['tg_holdout_every'] == 0}
    return [(e, d, e in hold) for e, d in trajs if include_train or e in hold]


def frames_of(T, d):
    L = T.frame_index(os.path.join(d, 'image_lcam_front'))
    R = T.frame_index(os.path.join(d, 'image_rcam_front'))
    D = T.frame_index(os.path.join(d, 'depth_lcam_front'))
    keys = sorted(set(L) & set(R) & set(D))
    return keys, L, R, D


def crop(T, a, interp):
    cw, ch = T.CONFIG['tg_crop']
    H, W = a.shape[:2]
    y0, x0 = (H - ch) // 2, (W - cw) // 2
    return cv2.resize(a[y0:y0 + ch, x0:x0 + cw], (T.CONFIG['img_width'], T.CONFIG['img_height']),
                      interpolation=interp)


def to_tensor(T, bgr):
    g = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
    import torch
    return torch.from_numpy((g - T.GRAY_MEAN) / T.GRAY_STD)[None, None]


def class_filter(a):
    """[1.1] --classes / --hide-unknown → Menge erlaubter Klassen-Indizes (None = alle)."""
    allowed = None
    if a.classes:
        names = [n.strip() for n in a.classes.split(',') if n.strip()]
        bad = [n for n in names if n not in dd.CLASS_NAMES]
        if bad:
            sys.exit(f"Unbekannte Klassen: {bad} (gültig: {', '.join(dd.CLASS_NAMES)})")
        allowed = {dd.CLASS_NAMES.index(n) for n in names}
    if a.hide_unknown:
        allowed = (allowed if allowed is not None else set(range(dd.NUM_CLASSES))) - {dd.UNKNOWN_CLASS_ID}
    return allowed


def keep_class(c, a):
    return a._allowed is None or c in a._allowed


def scan(a):
    import torch
    T = load_tuning()
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    T.DEVICE = dev
    ck = torch.load(a.ckpt, map_location='cpu', weights_only=False)
    T.V5.update(ck.get('v5_config') or {})
    T.CONFIG.update(init_checkpoint=a.ckpt, tg_root=a.tg_root)
    model = T.build_model()
    model.load_state_dict(ck['model_state_dict'])
    model.stereo_head.feat_norm_eps = float(ck['v5_config']['feat_norm_eps'])
    model.eval()
    rows = []
    for env, d, hold in trajectories(T, a.tg_root, a.all):
        keys, L, R, _ = frames_of(T, d)
        cnt, n_with, n = Counter(), 0, 0
        for k in keys[::a.step]:
            l, r = cv2.imread(L[k]), cv2.imread(R[k])
            if l is None or r is None:
                continue
            l, r = crop(T, l, cv2.INTER_LINEAR), crop(T, r, cv2.INTER_LINEAR)
            with torch.no_grad():
                out = model(to_tensor(T, l).to(dev), to_tensor(T, r).to(dev), use_normals_for_stereo=True)
            heads = {name: v[0].float().permute(1, 2, 0).cpu().numpy()
                     for name, v in zip(('yolo_s8', 'yolo_s16', 'yolo_s32'), out[4:7])}
            _, _, cls = dd.decode(heads, variant='train', conf_thr=a.conf)
            cls = [c for c in cls if keep_class(int(c), a)]                                   # [1.1]
            n += 1
            n_with += int(len(cls) > 0)
            cnt.update(dd.CLASS_NAMES[int(c)] for c in cls)
        rel = os.path.relpath(d, a.tg_root)
        rows.append({'traj': rel, 'env': env, 'holdout': hold, 'frames': len(keys), 'scanned': n,
                     'frames_with_det': n_with, 'detections': sum(cnt.values()), 'classes': dict(cnt.most_common())})
        print(f"   {'H' if hold else 'T'} {rel:<60} {len(keys):>5} Bilder, {n_with:>3}/{n:<3} mit Detektion: "
              + ', '.join(f"{c} {v}" for c, v in cnt.most_common(5)))
    rows.sort(key=lambda r: -r['frames_with_det'])
    print(f"\nRangfolge (H = Holdout, T = Training; Score > {a.conf}, jede {a.step}. Aufnahme):")
    for r in rows[:15]:
        print(f"   {'H' if r['holdout'] else 'T'} {r['traj']:<60} {r['frames_with_det']:>3}/{r['scanned']:<3}  "
              + ', '.join(f"{c} {v}" for c, v in list(r['classes'].items())[:5]))
    out = a.out or 'demo_scan.json'
    with open(out, 'w') as f:
        json.dump({'ckpt': a.ckpt, 'conf': a.conf, 'step': a.step, 'classes': a.classes,
                   'hide_unknown': a.hide_unknown, 'rows': rows}, f, indent=1)
    print(f"\n   → {out}")


def export(a):
    T = load_tuning()
    d = os.path.join(a.tg_root, a.traj)
    if not os.path.isdir(d):
        sys.exit(f"Trajektorie fehlt: {d}")
    keys, L, R, D = frames_of(T, d)
    sel = keys[a.start:a.start + a.count * a.stride:a.stride]
    if not sel:
        sys.exit(f"Keine Aufnahmen ab {a.start} (Trajektorie hat {len(keys)})")
    cw, _ = T.CONFIG['tg_crop']
    fx = 320.0 * T.CONFIG['img_width'] / cw
    fB = fx * 0.25
    out = os.path.expanduser(a.out)
    os.makedirs(out, exist_ok=True)
    for k in sel:
        l, r, z = cv2.imread(L[k]), cv2.imread(R[k]), T.read_depth_png(D[k])
        if l is None or r is None or z is None:
            continue
        l, r = crop(T, l, cv2.INTER_LINEAR), crop(T, r, cv2.INTER_LINEAR)
        z = crop(T, z, cv2.INTER_NEAREST)
        disp = np.where(z > 1e-4, fB / np.maximum(z, 1e-4), 0).astype(np.float16)
        stem = f"{a.tag}_{k:06d}"
        cv2.imwrite(os.path.join(out, stem + '_left.png'), l)
        cv2.imwrite(os.path.join(out, stem + '_right.png'), r)
        np.save(os.path.join(out, stem + '_gt.npy'), disp)
    meta = {'source': 'TartanGround (CMU AirLab)', 'traj': a.traj, 'tag': a.tag, 'frames': [int(k) for k in sel],
            'stride': a.stride, 'fps': a.fps, 'fx': fx, 'fB': fB, 'crop': list(T.CONFIG['tg_crop'])}
    with open(os.path.join(out, 'meta.json'), 'w') as f:
        json.dump(meta, f, indent=1)
    print(f"   {len(sel)} Paare von {a.traj} (Aufnahmen {sel[0]}–{sel[-1]}) → {out}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('mode', choices=('scan', 'export'))
    ap.add_argument('--tg-root', default='/mnt/h/datasets/TartanGround')
    ap.add_argument('--ckpt', help='scan: Torch-Checkpoint (FP32)')
    ap.add_argument('--all', action='store_true', help='scan: auch Trainings-Umgebungen')
    ap.add_argument('--step', type=int, default=10, help='scan: jede n-te Aufnahme')
    ap.add_argument('--conf', type=float, default=0.30)
    ap.add_argument('--classes', help='nur diese Klassen, Komma-getrennt (z. B. bottle,cup,chair,tv) (1.1)')
    ap.add_argument('--hide-unknown', action='store_true', help="Klasse 'unknown' ausblenden (1.1)")
    ap.add_argument('--traj', help='export: Pfad relativ zu --tg-root (aus der scan-Liste)')
    ap.add_argument('--start', type=int, default=0)
    ap.add_argument('--count', type=int, default=300)
    ap.add_argument('--stride', type=int, default=1, help='export: jede n-te Aufnahme')
    ap.add_argument('--fps', type=float, default=10.0, help='Bildrate für das Video (TG-Aufnahmerate prüfen)')
    ap.add_argument('--tag', default='tg')
    ap.add_argument('--out')
    a = ap.parse_args()
    a._allowed = class_filter(a)                                        # [1.1]
    if a.mode == 'scan':
        if not a.ckpt:
            sys.exit('scan braucht --ckpt')
        scan(a)
    else:
        if not (a.traj and a.out):
            sys.exit('export braucht --traj und --out')
        export(a)


if __name__ == '__main__':
    main()
