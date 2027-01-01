"""
depth_check.py — Stereo-Tiefe mit der Kalibrierung prüfen (ChArUco-Brett in bekanntem Abstand)

Version 1.0 (01.01.2027)

Findet die Brettecken im aufrechten Rohbild (1440 × 1080, volle Auflösung; im 640er-Bild sind die Marker ab
etwa 1 m zu klein), rechnet die Ecken mit calibration.json in das rektifizierte 640 × 480-Bild der Pipeline um
(undistortPoints mit R und P) und daraus mit Q 3D-Punkte. Ausgabe je Messung:
  - Abstand Brett: Median der Tiefe Z (entlang der optischen Achse der linken Kamera) und senkrechter Abstand
    zur Brettebene,
  - Feldgröße aus den 3D-Punkten gegen die echte (25 mm): prüft den Maßstab (fx · Basis) ganz ohne Maßband,
  - Zeilenfehler der Ecken links/rechts (Rektifikation),
  - mit --dist-m: Abweichung zum gemessenen Abstand.

Bezugspunkt der Tiefe ist das Projektionszentrum der linken Kamera, es liegt einige mm hinter der Frontlinse.
Deshalb am besten in 2–3 Abständen messen (z. B. 0,5 / 1,0 / 1,5 m) und mit --log in eine Datei schreiben:
ab zwei Zeilen rechnet das Skript Maßstab und festen Versatz getrennt aus (Gerade gemessen → berechnet).

Live auf dem Pi (Kameras, Hardware-Trigger), Brett ruhig auf dem Stativ:
    python depth_check.py --dist-m 1.000 --log ~/calib/depth.csv
Aus gespeichertem Paar (aufrecht gespeichert wie von stereo_calib capture):
    python depth_check.py --pair pair_010_left.png pair_010_right.png

Standard-Kalibrierung: calibration.json neben diesem Skript (oder SLARC_CALIB, oder --calib).
"""
import argparse
import csv
import json
import os
import sys
import time

import numpy as np
import cv2

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import stereo_calib as sc                                              # noqa: E402

DEFAULT_CALIB = os.environ.get('SLARC_CALIB', os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                                           'calibration.json'))


def load_calib(path):
    """calibration.json → Kalibrierung, je Seite (K, D, R, P3x3), Q, Drehung."""
    c = json.load(open(path))
    cams = {s: (np.array(c[s]['K'], np.float64), np.array(c[s]['D'], np.float64).ravel(),
                np.array(c[s]['R'], np.float64), np.array(c[s]['P'], np.float64)[:3, :3]) for s in ('left', 'right')}
    return c, cams, np.array(c['Q'], np.float64), int(c.get('raw_rotation', 0))


def to_rect(pts, cam, model):
    """Pixel im aufrechten Rohbild → Pixel im rektifizierten Bild."""
    K, D, R, P = cam
    p = pts.reshape(-1, 1, 2).astype(np.float64)
    if model == 'fisheye':
        return cv2.fisheye.undistortPoints(p, K, D[:4], R=R, P=P).reshape(-1, 2)
    return cv2.undistortPoints(p, K, D, R=R, P=P).reshape(-1, 2)


def load_maps(path):
    """calibration.json → Maps für das Rohbild (wie rectify_640x480.npz), Q, fx, Basis, Drehung."""
    c = json.load(open(path))
    W, H = c['out_dim']
    rot = int(c.get('raw_rotation', 0))
    maps = {}
    for k, side in (('1', 'left'), ('2', 'right')):
        K = np.array(c[side]['K'], np.float64)
        D = np.array(c[side]['D'], np.float64).ravel()
        R = np.array(c[side]['R'], np.float64)
        P = np.array(c[side]['P'], np.float64)[:3, :3]
        if c['model'] == 'fisheye':
            mx, my = cv2.fisheye.initUndistortRectifyMap(K, D[:4], R, P, (W, H), cv2.CV_32FC1)
        else:
            mx, my = cv2.initUndistortRectifyMap(K, D, R, P, (W, H), cv2.CV_32FC1)
        a, b = cv2.convertMaps(*sc.raw_maps(mx, my, rot), cv2.CV_16SC2)
        maps[f'map{k}x'], maps[f'map{k}y'] = a, b
    return c, maps, np.array(c['Q'], np.float64), rot


def measure(ul, ur, det, objp, Q, square_mm, cams, model):
    """Aufrechte Rohbilder (1080 × 1440) → Kennzahlen oder None."""
    (cl, il), (cr, ir) = det(ul), det(ur)
    com, a, b = np.intersect1d(il, ir, return_indices=True)
    if len(com) < 8:
        return None
    pl, pr = to_rect(cl[a], cams['left'], model), to_rect(cr[b], cams['right'], model)
    disp = pl[:, 0] - pr[:, 0]
    ok = disp > 0.5
    if ok.sum() < 8:
        return None
    com, pl, pr, disp = com[ok], pl[ok], pr[ok], disp[ok]
    h = np.c_[pl, disp, np.ones(len(disp))] @ Q.T
    X = h[:, :3] / h[:, 3:4] / 1000.0                                    # Q rechnet in mm → m
    # Brettebene (kleinste Quadrate) und senkrechter Abstand zum Kamerazentrum
    c = X.mean(0)
    n = np.linalg.svd(X - c)[2][2]
    plane_dist = abs(n @ c)
    tilt = np.degrees(np.arccos(abs(n[2])))
    # Maßstab: Ähnlichkeitstransformation Brett (mm) → 3D-Punkte (Umeyama, alle Ecken zugleich). Feldgröße =
    # Faktor · Soll. Einzelne Nachbarabstände wären durch das Tiefenrauschen nach oben verzerrt.
    A = objp[com] / 1000.0
    Ac, Xc = A - A.mean(0), X - c
    U, S, Vt = np.linalg.svd(Xc.T @ Ac / len(A))
    e = np.ones(3)
    e[2] = np.sign(np.linalg.det(U @ Vt))
    scale = (S * e).sum() / ((Ac ** 2).sum() / len(A))
    resid = np.linalg.norm(Xc - scale * (Ac @ (U @ np.diag(e) @ Vt).T), axis=1) * 1000
    return {'n': len(com), 'z_med': float(np.median(X[:, 2])), 'plane': float(plane_dist), 'tilt': float(tilt),
            'square': float(scale * square_mm), 'fit_mm': float(np.sqrt((resid ** 2).mean())),
            'dy_mean': float(np.abs(pl[:, 1] - pr[:, 1]).mean()), 'disp_med': float(np.median(disp))}


def fit_log(path):
    """[Log] gemessen → berechnet: berechnet = s · gemessen + v (s Maßstab, v Versatz Bezugspunkt)."""
    rows = [r for r in csv.DictReader(open(path)) if r.get('dist_m')]
    if len(rows) < 2:
        return
    m = np.array([float(r['dist_m']) for r in rows])
    z = np.array([float(r['plane_m']) for r in rows])
    s, v = np.polyfit(m, z, 1)
    res = z - (s * m + v)
    print(f"\nAus {len(rows)} Messungen in {path}: berechnet = {s:.4f} · gemessen {v * 1000:+.1f} mm  "
          f"(Maßstab {(s - 1) * 100:+.2f} %, Versatz {v * 1000:+.1f} mm, Rest max {np.abs(res).max() * 1000:.1f} mm)")
    print("   Versatz: Bezugspunkt der Kamera gegen die Stelle, an der gemessen wurde (Frontlinse → einige mm).")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--calib', default=DEFAULT_CALIB)
    ap.add_argument('--pair', nargs=2, metavar=('LINKS', 'RECHTS'), help='gespeichertes Paar (aufrecht) statt live')
    ap.add_argument('--frames', type=int, default=30, help='live: so viele Paare mitteln')
    ap.add_argument('--dist-m', type=float, help='gemessener Abstand Kamera → Brett (m), zum Vergleich')
    ap.add_argument('--log', help='CSV-Datei: Messung anhängen, ab 2 Zeilen Maßstab/Versatz ausrechnen')
    ap.add_argument('--square', type=float, default=sc.BOARD['square_mm'])
    ap.add_argument('--marker', type=float, default=sc.BOARD['marker_mm'])
    ap.add_argument('--gain', type=float, default=2.0)
    ap.add_argument('--exposure', type=int, default=8000, help='nur im Freilauf')
    ap.add_argument('--fps', type=float, default=10.0, help='nur im Freilauf')
    ap.add_argument('--max-dt-ms', type=float, default=2.0)
    ap.add_argument('--free-run', action='store_true')
    ap.add_argument('--save', help='rektifiziertes Paar mit Ecken als PNG speichern')
    args = ap.parse_args()

    c, cams, Q, rot = load_calib(args.calib)
    maps = load_maps(args.calib)[1] if args.save else None
    board, d = sc.make_board(args.square, args.marker)
    det = sc.Detector(board, d)
    objp = sc.board_points(board)
    print(f"Kalibrierung {args.calib}: {c['model']}, fx {c['fx']:.1f} px, Basis {c['baseline_mm']:.2f} mm, "
          f"Drehung {rot}°, vom {c.get('date', '?')}")

    results, last = [], None
    if args.pair:
        raws = []
        for f in args.pair:
            img = cv2.imread(f, cv2.IMREAD_GRAYSCALE)
            if img is None:
                sys.exit(f"nicht lesbar: {f}")
            raws.append(img)                                            # gespeichert schon aufrecht
        r = measure(raws[0], raws[1], det, objp, Q, args.square, cams, c['model'])
        if r:
            results.append(r)
        last = raws
    else:
        sc.check_trigger(args)
        cameras = sc.open_cameras(args.exposure, args.gain, args.fps)
        try:
            t0 = time.time()
            while len(results) < args.frames and time.time() - t0 < 30:
                l, r_, tl, tr = sc.grab_pair(cameras, args.max_dt_ms * 1e6)
                if rot == 180:                                          # aufrecht, wie kalibriert
                    l, r_ = cv2.rotate(l, cv2.ROTATE_180), cv2.rotate(r_, cv2.ROTATE_180)
                m = measure(l, r_, det, objp, Q, args.square, cams, c['model'])
                if m:
                    results.append(m)
                    last = (l, r_)
                print(f"\r   {len(results)}/{args.frames} Paare mit Brett", end='', flush=True)
        finally:
            for cam in cameras:
                cam.stop()
        print()
    if not results:
        sys.exit("Brett nicht in beiden Bildern erkannt (mind. 8 gemeinsame Ecken).")

    k = lambda key: np.array([r[key] for r in results])
    plane, z, sq = k('plane'), k('z_med'), k('square')
    print(f"{len(results)} Paare, je {int(np.median(k('n')))} gemeinsame Ecken, Disparität Median {np.median(k('disp_med')):.2f} px")
    print(f"Abstand zur Brettebene: {np.median(plane):.4f} m (Streuung ±{plane.std() * 1000:.1f} mm), "
          f"Tiefe Z Median {np.median(z):.4f} m, Brett um {np.median(k('tilt')):.1f}° gegen die Bildebene geneigt")
    print(f"Feldgröße aus 3D: {np.nanmedian(sq):.2f} mm (Soll {args.square:.2f}) → Maßstab {(np.nanmedian(sq) / args.square - 1) * 100:+.2f} %")
    print(f"Zeilenfehler der Ecken links/rechts: {np.median(k('dy_mean')):.3f} px, "
          f"Rest nach Einpassen des Bretts {np.median(k('fit_mm')):.2f} mm RMS (Brett eben? Tiefenrauschen)")
    if args.dist_m:
        e = np.median(plane) - args.dist_m
        print(f"Gegen gemessene {args.dist_m:.3f} m: {e * 1000:+.1f} mm ({e / args.dist_m * 100:+.2f} %)")
    if args.log:
        new = not os.path.exists(args.log)
        with open(args.log, 'a', newline='') as f:
            w = csv.writer(f)
            if new:
                w.writerow(['time', 'dist_m', 'plane_m', 'z_m', 'square_mm', 'tilt_deg', 'dy_px', 'n_pairs'])
            w.writerow([time.strftime('%Y-%m-%d %H:%M:%S'), args.dist_m or '', f"{np.median(plane):.5f}",
                        f"{np.median(z):.5f}", f"{np.nanmedian(sq):.3f}", f"{np.median(k('tilt')):.2f}",
                        f"{np.median(k('dy_mean')):.3f}", len(results)])
        fit_log(args.log)
    if args.save and last is not None:
        up = [cv2.rotate(i, cv2.ROTATE_180) if rot == 180 else i for i in last]         # zurück ins Rohbild
        rect = [sc.rectify_raw(up[0], maps, 'left'), sc.rectify_raw(up[1], maps, 'right')]
        vis = cv2.cvtColor(np.hstack(rect), cv2.COLOR_GRAY2BGR)
        for y in range(0, rect[0].shape[0], 24):
            cv2.line(vis, (0, y), (vis.shape[1], y), (0, 255, 0), 1)
        cv2.imwrite(args.save, vis)
        print(f"💾 {args.save}")


if __name__ == '__main__':
    main()
