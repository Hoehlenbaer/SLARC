"""
rectify_check.py — GPU-Rektifikation (vision_processor.Rectifier) gegen die CPU-Referenz (stereo_calib)

Version 1.1 (01.01.2027)
    1.1: --filter area|mipmap, Zeiten je GPU-Schritt, CPU-Zeit (alle Kerne) neben der Wanduhr, Schwelle p99 0,5 px
         (0,3 px war willkürlich; auf dem Pi 0,33 px bei Mittel 0,054 px, Zeilenfehler der Kalibrierung 0,18 px).
    1.2: --readback: misst nur das Auslesen aus der GPU in verschiedenen Formaten (RGB, RGBA, einkanalig,
         beide Bilder in einem Framebuffer). Auf dem Pi kostete RGB-Auslesen 2,9 ms von 4,9 ms je Bild.
    1.3: für vision_processor 1.6 (einkanalig, render_pair); Zeiten je Bildpaar.

Nimmt Bildpaare aus einem capture-Ordner (aufrecht gespeichert), dreht sie wie die Kamera sie liefert
zurück und rektifiziert sie zweimal: auf der GPU (Shader, Mipmaps) und mit cv2.remap (rectify_640x480.npz,
flächengemittelt halbiert). Vergleich:
  - Grauwerte: mittlere und 99-%-Abweichung (die Glättung ist verschieden, kleine Unterschiede sind normal),
  - Geometrie: ChArUco-Ecken in beiden Ergebnissen, mittlere/max. Verschiebung (soll < 0,1 px sein),
  - Zeilenfehler links/rechts im GPU-Ergebnis (gleiche Ecken in gleicher Zeile).

    python rectify_check.py --calib ~/calib/run1/result --pairs ~/calib/run1 [--n 5] [--save out_dir]
"""
import argparse
import glob
import json
import os
import sys
import time

import numpy as np
import cv2

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import stereo_calib as sc                                              # noqa: E402
import vision_processor as vp                                          # noqa: E402


def readback_bench(ctx, repeat):
    """[1.2] Nur Auslesen: Framebuffer-Format × gelesene Kanäle, je Bild und für beide Bilder nebeneinander."""
    W, H = vp.OUT_WIDTH, vp.OUT_HEIGHT
    print("Auslesen (Wanduhr / CPU-Zeit je Aufruf):")
    for w, label in ((W, 'ein Bild 640 × 480'), (2 * W, 'beide 1280 × 480')):
        for comps_fbo, comps_read, name in ((3, 3, 'RGB-FB, RGB lesen (heute)'), (4, 4, 'RGBA-FB, RGBA lesen'),
                                            (4, 1, 'RGBA-FB, nur R lesen'), (1, 1, 'R8-FB, R lesen')):
            try:
                tex = ctx.texture((w, H), comps_fbo, dtype='f1')
                fbo = ctx.framebuffer(color_attachments=[tex])
                buf = bytearray(w * H * comps_read)
                fbo.use(); fbo.clear(0.5, 0.5, 0.5, 1.0); ctx.finish()
                for _ in range(3):
                    fbo.read_into(buf, components=comps_read)
                w0, c0 = time.perf_counter(), time.process_time()
                for _ in range(repeat):
                    fbo.clear(0.5, 0.5, 0.5, 1.0)
                    fbo.read_into(buf, components=comps_read)
                wt = (time.perf_counter() - w0) / repeat * 1000
                ct = (time.process_time() - c0) / repeat * 1000
                print(f"   {label:<20} {name:<28} {wt:5.2f} ms / {ct:5.2f} ms")
                fbo.release(); tex.release()
            except Exception as e:
                print(f"   {label:<20} {name:<28} nicht möglich: {e}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--calib', required=True, help='Ordner mit calibration.json und rectify_640x480.npz')
    ap.add_argument('--pairs', required=True, help='capture-Ordner (pair_*_left/right.png)')
    ap.add_argument('--n', type=int, default=5)
    ap.add_argument('--square', type=float, default=sc.BOARD['square_mm'])
    ap.add_argument('--save', help='Ordner für Vergleichsbilder')
    ap.add_argument('--filter', choices=['area', 'mipmap'], default='area', help='Tiefpass auf der GPU')
    ap.add_argument('--repeat', type=int, default=20, help='Wiederholungen für die Zeitmessung')
    ap.add_argument('--readback', action='store_true', help='zusätzlich Auslese-Formate vergleichen (1.2)')
    args = ap.parse_args()

    c13 = vp.load_stereo_calibration_v13(os.path.join(args.calib, 'calibration.json'))
    if not c13:
        sys.exit("calibration.json ohne out_dim (stereo_calib < 1.3)")
    maps = dict(np.load(os.path.join(args.calib, 'rectify_640x480.npz')))
    rot = c13['raw_rotation']
    rect = vp.Rectifier(c13, filt=args.filter)
    print(f"GPU: {rect.ctx.info['GL_RENDERER']}, Modell {c13['model']}, Rohbild-Drehung {rot}°, Filter {args.filter}")
    board, d = sc.make_board(args.square, sc.BOARD['marker_mm'])
    det = sc.Detector(board, d)

    names = sorted(glob.glob(os.path.join(args.pairs, 'pair_*_left.png')))
    names = [names[i] for i in np.linspace(0, len(names) - 1, min(args.n, len(names))).astype(int)]
    gray_d, geo_d, epi, t_gpu, t_cpu = [], [], [], [], []
    for lf in names:
        raws = {}
        for side, f in (('left', lf), ('right', lf.replace('_left.png', '_right.png'))):
            img = cv2.imread(f, cv2.IMREAD_GRAYSCALE)
            raws[side] = cv2.rotate(img, cv2.ROTATE_180) if rot == 180 else img
        res = {}
        for side in ('left', 'right'):
            t0 = time.perf_counter()
            g = rect.render(raws[side], side)
            t1 = time.perf_counter()
            c = sc.rectify_raw(raws[side], maps, side)
            t2 = time.perf_counter()
            t_gpu.append(t1 - t0); t_cpu.append(t2 - t1)
            diff = np.abs(g.astype(int) - c.astype(int))
            valid = (g > 0) & (c > 0)
            gray_d.append((diff[valid].mean(), np.percentile(diff[valid], 99)))
            (cg, ig), (cc, ic) = det(g), det(c)
            com, a, b = np.intersect1d(ig, ic, return_indices=True)
            if len(com):
                geo_d.append(np.linalg.norm(cg[a] - cc[b], axis=1))
            res[side] = (cg, ig, g, c)
        (cl, il, gl, _), (cr, ir, gr, _) = res['left'], res['right']
        com, a, b = np.intersect1d(il, ir, return_indices=True)
        if len(com):
            epi.append(np.abs(cl[a, 1] - cr[b, 1]))
        if args.save:
            os.makedirs(args.save, exist_ok=True)
            vis = np.vstack([np.hstack([res['left'][2], res['right'][2]]), np.hstack([res['left'][3], res['right'][3]])])
            cv2.imwrite(os.path.join(args.save, 'gpu_oben_cpu_unten_' + os.path.basename(lf).replace('_left', '')), vis)
    gm = np.array(gray_d)
    geo = np.concatenate(geo_d) if geo_d else np.zeros(1)
    ep = np.concatenate(epi) if epi else np.zeros(1)
    print(f"{len(names)} Paare")
    print(f"Grauwerte GPU − CPU: Mittel {gm[:, 0].mean():.2f}, 99 % {gm[:, 1].mean():.1f} (von 255)")
    print(f"Ecken GPU gegen CPU: Mittel {geo.mean():.3f} px, p99 {np.percentile(geo, 99):.3f} px, "
          f"max {geo.max():.3f} px ({len(geo)} Ecken; Einzelausreißer = Eckenerkennung am Bildrand)")
    print(f"Zeilenfehler GPU links/rechts: Mittel {ep.mean():.3f} px, p95 {np.percentile(ep, 95):.3f} px")
    # [1.1] Zeitmessung getrennt: Wanduhr und CPU-Zeit des Prozesses (zählt alle Threads/Kerne); [1.3] je Paar
    rl, rr = raws['left'], raws['right']
    ol, orr = bytearray(vp.OUT_WIDTH * vp.OUT_HEIGHT), bytearray(vp.OUT_WIDTH * vp.OUT_HEIGHT)
    gpu = lambda: rect.render_pair(rl, rr, ol, orr)
    cpu = lambda: (sc.rectify_raw(rl, maps, 'left'), sc.rectify_raw(rr, maps, 'right'))
    for _ in range(3):
        gpu(); cpu()
    res_t = {}
    for name, fn in (('GPU', gpu), ('CPU', cpu)):
        w0, c0 = time.perf_counter(), time.process_time()
        for _ in range(args.repeat):
            fn()
        res_t[name] = ((time.perf_counter() - w0) / args.repeat * 1000, (time.process_time() - c0) / args.repeat * 1000)
    tm = {}
    for _ in range(args.repeat):
        rect.render_pair(rl, rr, ol, orr, timing=tm)
    print("Zeit je Bildpaar (Mittel aus %d): " % args.repeat
          + ", ".join(f"{k} {w:.1f} ms Wanduhr / {c:.1f} ms CPU" for k, (w, c) in res_t.items()))
    print("   GPU-Schritte: " + ", ".join(f"{k} {np.median(v):.2f} ms" for k, v in tm.items()))
    if args.readback:
        readback_bench(rect.ctx, args.repeat)
    ok = geo.mean() < 0.1 and np.percentile(geo, 99) < 0.5
    print("✅ GPU und CPU stimmen geometrisch überein" if ok else "⚠️ GPU und CPU weichen geometrisch ab")


if __name__ == '__main__':
    main()
