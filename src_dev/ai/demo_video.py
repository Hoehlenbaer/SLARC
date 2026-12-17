"""
demo_video.py — Demo-Video: FP32 (PC) neben Hailo-8 (Pi), je Bild ein Panel, als MP4 (WSL)

Version 1.1 (17.12.2026)          Environment: stereo_wsl (onnxruntime, cv2; ffmpeg für MP4/GIF)

    1.1: --classes / --hide-unknown wie demo_frames.py 1.1 (nur Anzeige; Standard: alle Klassen inkl. 'unknown').
         Bei gesetztem Filter steht er in der Fußzeile, damit das Video nichts verschweigt.

Eingänge:
    --frames  Ordner aus demo_frames.py export (Bildpaare, *_gt.npy, meta.json)
    --dump    Ordner aus benchmark_hailo_V6.py --dump auf dem Pi (gleiche Bildpaare, Ausgaben der HEFs)
    --onnx-dir  ONNX-Kette aus step1 (gleiche Gewichte wie die HEFs) für die FP32-Spalte
Panel (2 × 3, je 400 × 300):
    Eingang + Detektionen (Hailo) | Disparität FP32 | Disparität Hailo
    Seg Hailo (WALL und OBSTACLE zusammen blau, wie seit Tuning 1.15) | Normalen Hailo | Fehler Hailo gegen GT
Kopfzeile: --title und --pi-ms (Pipelinezeit aus dem Pi-Benchmark, uint8:scheduler – nicht aus diesem
Offline-Lauf). Fußzeile: Quelle (--credit; Lizenz vor dem Veröffentlichen prüfen) und je Bild bad3 gegen GT für FP32 und Hailo.
Seg-Farben wie die Tuning-Dashboards; Normalen wie dort ((n + 1) / 2 als RGB, vorher normiert).

Aufruf:
    conda activate stereo_wsl
    cd ~/SLARC/src_dev/ai
    python demo_video.py --frames ~/demo/hospital --dump ~/demo/hospital_dump \
        --onnx-dir ~/slarc_models/<Export>/onnx --out ~/demo/hospital.mp4 \
        --title "SLARC V5.4 | Hailo-8 on Raspberry Pi 5" --pi-ms 51.2 [--gif ~/demo/hospital.gif]
"""

import argparse
import glob
import json
import os
import shutil
import subprocess
import sys
import tempfile

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import det_decode as dd  # noqa: E402
from compare_hef_fp32 import OnnxRef, hef_roles, roles  # noqa: E402
from demo_frames import class_filter  # noqa: E402

PW, PH = 400, 300
SEG_RGB = np.array([[0, 200, 0], [255, 165, 0], [0, 100, 255], [0, 100, 255], [80, 80, 80], [139, 90, 43]],
                   dtype=np.uint8)                                      # OBSTACLE wie WALL (Tuning 1.15)
SEG_BGR = SEG_RGB[:, ::-1]
FONT = cv2.FONT_HERSHEY_SIMPLEX


def disp_full(r):
    if 'disp_full' in r:
        return r['disp_full'][..., 0]
    return cv2.resize(r['disp'][..., 0] * 4.0, (640, 480), interpolation=cv2.INTER_LINEAR)


def seg5(logits):
    """logsumexp über WALL/OBSTACLE, dann argmax; Ergebnis als 6-Klassen-Index (OBSTACLE → WALL)."""
    l = logits.astype(np.float32)
    m = np.max(l[..., 2:4], -1, keepdims=True)
    blocked = m[..., 0] + np.log(np.exp(l[..., 2:4] - m).sum(-1))
    l5 = np.concatenate([l[..., :2], blocked[..., None], l[..., 4:]], -1)
    idx = l5.argmax(-1)
    return np.where(idx >= 3, idx + 1, idx)


def cmap(a, vmax, kind=cv2.COLORMAP_MAGMA):
    u = np.clip(a / max(vmax, 1e-6) * 255, 0, 255).astype(np.uint8)
    return cv2.applyColorMap(u, kind)


def panel(img, title):
    p = cv2.resize(img, (PW, PH), interpolation=cv2.INTER_NEAREST if img.shape[0] < PH else cv2.INTER_AREA)
    cv2.rectangle(p, (0, 0), (PW, 22), (0, 0, 0), -1)
    cv2.putText(p, title, (6, 16), FONT, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    return p


def bad3(d, gt):
    xs = np.arange(gt.shape[1])[None, :]
    v = (gt > 0) & (gt < 192) & (xs - gt >= 0)
    return float((np.abs(d - gt)[v] > 3).mean() * 100) if v.any() else float('nan')


def render(gray, gt, ref, hai, vmax, conf, title, footer, holdout_note, allowed=None):
    g3 = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    det = g3.copy()
    boxes, scores, cls = dd.decode({k: hai[k] for k in ('yolo_s8', 'yolo_s16', 'yolo_s32')},
                                   variant='train', conf_thr=conf)
    for b, s, c in zip(boxes, scores, cls):
        if allowed is not None and int(c) not in allowed:                 # [1.1]
            continue
        x1, y1, x2, y2 = [int(v) for v in b]
        cv2.rectangle(det, (x1, y1), (x2, y2), (0, 255, 255), 2)
        cv2.putText(det, f"{dd.CLASS_NAMES[int(c)]} {s:.2f}", (x1, max(y1 - 4, 12)), FONT, 0.5, (0, 255, 255),
                    1, cv2.LINE_AA)
    dr, dh = disp_full(ref), disp_full(hai)
    seg = SEG_BGR[seg5(hai['seg'])]
    seg = cv2.addWeighted(cv2.resize(seg, (640, 480), interpolation=cv2.INTER_NEAREST), 0.55, g3, 0.45, 0)
    n = hai['normals'].astype(np.float32)
    n = n / np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-6)
    nrm = (np.clip((n + 1) / 2, 0, 1) * 255).astype(np.uint8)[..., ::-1]
    if gt is not None:
        err = np.where(gt > 0, np.abs(dh - gt), 0)
        err_title = "Hailo error vs GT (0-5 px)"
    else:
        err = np.abs(dh - dr)
        err_title = "Hailo vs FP32 (0-5 px)"
    tiles = [panel(det, "Input + detections (Hailo)"), panel(cmap(dr, vmax), "Disparity FP32 (PC)"),
             panel(cmap(dh, vmax), "Disparity Hailo-8 (Pi)"), panel(seg, "Segmentation (Hailo)"),
             panel(nrm, "Normals (Hailo)"), panel(cmap(err, 5.0, cv2.COLORMAP_INFERNO), err_title)]
    body = np.vstack([np.hstack(tiles[:3]), np.hstack(tiles[3:])])
    head = np.zeros((36, body.shape[1], 3), np.uint8)
    cv2.putText(head, title, (10, 25), FONT, 0.7, (255, 255, 255), 1, cv2.LINE_AA)
    foot = np.zeros((26, body.shape[1], 3), np.uint8)
    cv2.putText(foot, footer, (10, 18), FONT, 0.45, (200, 200, 200), 1, cv2.LINE_AA)
    if holdout_note:
        cv2.putText(foot, holdout_note, (body.shape[1] - 330, 18), FONT, 0.45, (0, 200, 255), 1, cv2.LINE_AA)
    return np.vstack([head, body, foot])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--frames', required=True)
    ap.add_argument('--dump', required=True)
    ap.add_argument('--onnx-dir', required=True)
    ap.add_argument('--out', required=True, help='MP4-Datei')
    ap.add_argument('--gif', help='zusätzlich ein kurzes GIF (erste --gif-seconds, 600 px breit)')
    ap.add_argument('--gif-seconds', type=float, default=8.0)
    ap.add_argument('--title', default='SLARC | Hailo-8 on Raspberry Pi 5')
    ap.add_argument('--credit', default='TartanGround (CMU AirLab)', help='Quellenangabe in der Fußzeile (Lizenz vor dem Veröffentlichen prüfen)')
    ap.add_argument('--pi-ms', type=float, help='Pipelinezeit je Bild auf dem Pi (Benchmark), für die Kopfzeile')
    ap.add_argument('--fps', type=float, help='Standard: meta.json')
    ap.add_argument('--conf', type=float, default=0.30)
    ap.add_argument('--classes', help='nur diese Klassen anzeigen, Komma-getrennt (1.1)')
    ap.add_argument('--hide-unknown', action='store_true', help="Klasse 'unknown' nicht anzeigen (1.1)")
    ap.add_argument('--vmax', type=float, help='Disparität Farbskala (px); Standard p99 der GT über die Folge')
    ap.add_argument('--train-scene', action='store_true', help='Hinweis im Bild: Szene aus dem Training')
    ap.add_argument('--crf', type=int, default=23)
    a = ap.parse_args()
    allowed = class_filter(a)                                           # [1.1]
    filt = ''
    if a.classes or a.hide_unknown:
        filt = ' | shown: ' + (a.classes or 'all') + (' w/o unknown' if a.hide_unknown else '') + f' >{a.conf:g}'

    frames = os.path.expanduser(a.frames)
    meta = json.load(open(os.path.join(frames, 'meta.json')))
    fps = a.fps or meta.get('fps', 10.0)
    lefts = sorted(glob.glob(os.path.join(frames, '*_left.png')))
    items = []
    for lp in lefts:
        stem = os.path.basename(lp)[:-len('_left.png')]
        dp = os.path.join(os.path.expanduser(a.dump), stem + '.npz')
        if not os.path.exists(dp):
            print(f"   ⚠️ Dump fehlt: {dp} – Bild übersprungen")
            continue
        gp = os.path.join(frames, stem + '_gt.npy')
        items.append((stem, lp, lp[:-len('_left.png')] + '_right.png', dp, gp if os.path.exists(gp) else None))
    if not items:
        sys.exit("Keine Bilder mit Dump gefunden")
    vmax = a.vmax
    if vmax is None:
        vals = [np.load(g).astype(np.float32) for *_, g in items[::max(len(items) // 30, 1)] if g]
        vmax = float(np.percentile(np.concatenate([v[v > 0] for v in vals]), 99)) if vals else 64.0
    print(f"   {len(items)} Bilder, {fps:g} fps, Farbskala Disparität 0–{vmax:.0f} px")

    ref_chain = OnnxRef(os.path.expanduser(a.onnx_dir))
    title = a.title + (f"  |  {a.pi_ms:.1f} ms/frame on the Pi" if a.pi_ms else '')
    note = 'scene seen in training' if a.train_scene else 'held-out scene'
    tmp = tempfile.mkdtemp(prefix='slarc_demo_')
    b3r, b3h = [], []
    try:
        for i, (stem, lp, rp, dp, gp) in enumerate(items):
            gl = cv2.cvtColor(cv2.imread(lp), cv2.COLOR_BGR2GRAY)
            gr = cv2.cvtColor(cv2.imread(rp), cv2.COLOR_BGR2GRAY)
            _, _, geo, det = ref_chain.run(gl, gr)
            ref = roles(geo, det)
            hai = hef_roles(dp)
            gt = np.load(gp).astype(np.float32) if gp else None
            footer = f"{a.credit} | {meta.get('traj', '')} | frame {stem.rsplit('_', 1)[-1]}"
            if gt is not None:
                r_, h_ = bad3(disp_full(ref), gt), bad3(disp_full(hai), gt)
                b3r.append(r_); b3h.append(h_)
                footer += f" | bad3 FP32 {r_:.1f} % / Hailo {h_:.1f} %"
            img = render(gl, gt, ref, hai, vmax, a.conf, title, footer + filt, note, allowed)
            cv2.imwrite(os.path.join(tmp, f"{i:05d}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 92])
            if i % 25 == 0:
                print(f"   {i + 1}/{len(items)}")
        out = os.path.expanduser(a.out)
        os.makedirs(os.path.dirname(out) or '.', exist_ok=True)
        if not shutil.which('ffmpeg'):
            sys.exit(f"ffmpeg fehlt – Einzelbilder liegen in {tmp}")
        subprocess.run(['ffmpeg', '-y', '-loglevel', 'error', '-framerate', f'{fps:g}', '-i',
                        os.path.join(tmp, '%05d.jpg'), '-c:v', 'libx264', '-preset', 'veryfast', '-crf',
                        str(a.crf), '-pix_fmt', 'yuv420p', '-movflags', '+faststart', out], check=True)
        print(f"   → {out} ({os.path.getsize(out) / 1e6:.1f} MB)")
        if a.gif:
            gif = os.path.expanduser(a.gif)
            vf = f"fps={min(fps, 10):g},scale=600:-1:flags=lanczos,split[s0][s1];[s0]palettegen[p];[s1][p]paletteuse"
            subprocess.run(['ffmpeg', '-y', '-loglevel', 'error', '-t', f'{a.gif_seconds:g}', '-i', out, '-vf', vf,
                            gif], check=True)
            print(f"   → {gif} ({os.path.getsize(gif) / 1e6:.1f} MB)")
        if b3r:
            print(f"   bad3 gegen GT über die Folge: FP32 {np.nanmean(b3r):.1f} %, Hailo {np.nanmean(b3h):.1f} %")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == '__main__':
    main()
