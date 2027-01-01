"""
stereo_calib.py — Stereo-Kalibrierung und Rektifikation der SLARC-Kameras mit ChArUco

Version 1.3 (31.12.2026)
    1.3: Kameras sind kopfüber eingebaut, der Sensor kann nicht spiegeln (rotation=180 im Overlay wirkungslos):
         capture dreht beide Bilder um 180° (--rotate, Standard 180) und speichert sie aufrecht; die Kalibrierung
         gilt für aufrechte Bilder. calibrate schreibt zusätzlich calibration.json für vision_processor.py 1.4
         (Modell, volles D, R, Ausgabe-P für 640 × 480, raw_rotation). Maps in rectify_640x480.npz gelten jetzt
         für das echte Rohbild (Drehung eingerechnet) und ein vorher flächengemittelt halbiertes Bild
         (720 × 540, gegen Aliasing; vorher direkt 1440 → 640 bilinear); Anwendung mit rectify_raw().
         capture --look: nur Live-Ansicht (Drehung, links/rechts, Ecken, Trigger prüfen), speichert nichts.
         Live-Ansicht robuster: Seite holt Einzelbilder (/frame.jpg) per JavaScript und verbindet sich nach
         Aussetzern selbst neu (vorher MJPEG-Dauerstrom, blieb im Browser gelegentlich schwarz stehen).
         Modellwahl: Absturz (StopIteration) behoben, wenn kein Modell bei Zeilenfehler und Stereo-RMS zugleich
         innerhalb 5 % liegt; dann gewinnt das Modell mit der kleinsten größten Abweichung. --pick erzwingt ein Modell.
    1.2: Live-Ansicht beider Kameras im Browser (Standard, Port 8080: http://slarc:8080), auch über SSH ohne
         Bildschirm: beide Bilder nebeneinander, erkannte Ecken, Abdeckung (3 × 3, Ecken gespeicherter Paare),
         Status und Zeitversatz. --web 0 schaltet sie ab; --preview (Fenster am Pi) bleibt.
    1.1: capture prüft beim Start den Hardware-Trigger (trigger_mode des imx296-Treibers, PWM-Kanal) und
         gibt Bildrate und Belichtung aus dem PWM aus; ohne Trigger Abbruch mit Hinweis, außer --free-run.
         Im Trigger-Modus wirken --fps und --exposure nicht (Belichtung = Periode − Duty-Cycle).

Brett: SLARC_ChArUco_11x7_25mm_A4.pdf, 11 × 7 Felder, Feld 25 mm, Marker 18 mm, DICT_5X5_100.
Die Feldgröße vor dem Kalibrieren mit dem Messschieber über 10 Felder nachmessen (--square).

Ablauf
  1. capture (Pi, venv mit picamera2 und OpenCV): Bildpaare in voller Auflösung 1440 × 1080 aufnehmen.
       python stereo_calib.py capture --out ~/calib/run1
     Standard ist die Automatik: Ein Paar wird gespeichert, wenn beide Kameras genug Ecken sehen, das Brett
     etwa 0,5 s ruhig gehalten wird und die Pose neu ist (anderer Bildbereich, andere Größe oder Neigung).
     --manual: speichern mit Enter. Konsole zeigt erkannte Ecken und die Abdeckung des Bildes (3 × 3).
     Mit --preview (nur mit Bildschirm/X): Vorschaufenster mit den erkannten Ecken.
     Kameras: CAM0 = links, CAM1 = rechts (Hardware_Interfaces.md). Mit Hardware-Trigger
     (trigger_mode = 1, PWM an GPIO18) gehören die Bilder zum selben Puls; die Zeitstempel werden geprüft
     (--max-dt-ms). Ohne Trigger reicht ein ruhig gehaltenes Brett.

  2. calibrate (PC/WSL oder Pi): beide Modelle rechnen, vergleichen, Rektifikation erzeugen.
       python stereo_calib.py calibrate --pairs ~/calib/run1 --out ~/calib/run1/result --square 25.0
     Modelle: pinhole (Brown-Conrady k1,k2,p1,p2,k3), rational (k1…k6, p1, p2) und fisheye (k1…k4).
     Ausreißer-Ansichten werden einmal verworfen (Reprojektionsfehler > 2,5 × Median).
     Ergebnis: stereo_calib.json (alle Parameter, Fehler je Modell), rectify_640x480.npz
     (Maps für cv2.remap, Q-Matrix, fx und Basis), Kontrollbilder rectified_*.png mit Hilfslinien.
     Gütemaß: Abweichung der Bildzeilen gleicher Ecken links/rechts nach der Rektifikation
     (epipolar_px, im 640er-Bild); gut ist < 0,3 px im Mittel.

  3. Anwenden (Pi-Pipeline, später): maps = np.load('rectify_640x480.npz');
       links = cv2.remap(roh_links, maps['map1x'], maps['map1y'], cv2.INTER_LINEAR) usw.
     Die Maps bilden das 1440 × 1080-Rohbild direkt auf 640 × 480 ab (verkleinern und rektifizieren in einem
     Schritt).

Ausgabe-Brennweite (--fx-out): Hardware_Interfaces.md, offener Punkt. Ohne Angabe wird die Brennweite des
skalierten Rohbilds genommen (≈ 357 px bei 2,8 mm), mit alpha/balance 0 (nur gültige Pixel). Das Training
nutzt TartanAir fx 320 und TartanGround fx 360,6 bei 640 × 480; mit --fx-out lässt sich das angleichen.
"""
import argparse
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import glob
import json
import os
import sys
import time

import numpy as np
import cv2

BOARD = dict(squares=(11, 7), square_mm=25.0, marker_mm=18.0, dict_name='DICT_5X5_100')
RAW_W, RAW_H = 1440, 1080
# Fisheye-Flags: in OpenCV 4 unter cv2.fisheye, in OpenCV 5 unter cv2
FE = lambda n: getattr(cv2.fisheye, n, None) or getattr(cv2, n)
OUT_W, OUT_H = 640, 480
MIN_CORNERS = 12                    # je Bild für eine brauchbare Ansicht
MIN_COMMON = 12                     # gemeinsame Ecken links/rechts für die Stereo-Kalibrierung


# =====================================================================
# BRETT UND ERKENNUNG (alte und neue OpenCV-API)
# =====================================================================
def make_board(square_mm, marker_mm):
    d = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, BOARD['dict_name']))
    sx, sy = BOARD['squares']
    if hasattr(cv2.aruco, 'CharucoBoard') and not hasattr(cv2.aruco, 'CharucoBoard_create'):
        board = cv2.aruco.CharucoBoard((sx, sy), square_mm / 1000, marker_mm / 1000, d)
    elif hasattr(cv2.aruco, 'CharucoBoard_create'):
        board = cv2.aruco.CharucoBoard_create(sx, sy, square_mm / 1000, marker_mm / 1000, d)
    else:
        board = cv2.aruco.CharucoBoard((sx, sy), square_mm / 1000, marker_mm / 1000, d)
    return board, d


class Detector:
    """Ecken (Nx2 float32) und IDs (N int) eines Grauwertbilds; leer, wenn zu wenig erkannt."""

    def __init__(self, board, dictionary):
        self.board, self.dict = board, dictionary
        self.new = hasattr(cv2.aruco, 'CharucoDetector')
        if self.new:
            cp = cv2.aruco.CharucoParameters()
            dp = cv2.aruco.DetectorParameters()
            dp.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_NONE      # Ecken verfeinert ChArUco selbst
            self.det = cv2.aruco.CharucoDetector(board, cp, dp)
        else:
            self.params = cv2.aruco.DetectorParameters_create()

    def __call__(self, gray):
        if self.new:
            cc, ci, _, _ = self.det.detectBoard(gray)
        else:
            mc, mi, _ = cv2.aruco.detectMarkers(gray, self.dict, parameters=self.params)
            if mi is None or len(mi) == 0:
                return np.zeros((0, 2), np.float32), np.zeros(0, np.int32)
            _, cc, ci = cv2.aruco.interpolateCornersCharuco(mc, mi, gray, self.board)
        if ci is None or len(ci) == 0:
            return np.zeros((0, 2), np.float32), np.zeros(0, np.int32)
        return cc.reshape(-1, 2).astype(np.float32), ci.reshape(-1).astype(np.int32)


def board_points(board):
    """Objektpunkte aller inneren Ecken in mm (z = 0), Index = Ecken-ID."""
    p = board.getChessboardCorners() if hasattr(board, 'getChessboardCorners') else board.chessboardCorners
    return np.asarray(p, np.float32).reshape(-1, 3) * 1000.0


# =====================================================================
# 1. AUFNAHME (Pi)
# =====================================================================
TRIGGER_PARAM = '/sys/module/imx296/parameters/trigger_mode'


def trigger_state():
    """[1.1] Hardware-Trigger: trigger_mode des Treibers und aktive PWM-Kanäle (Periode, Duty-Cycle in ns)."""
    try:
        mode = open(TRIGGER_PARAM).read().strip()
    except OSError:
        mode = None
    pwms = []
    for ch in sorted(glob.glob('/sys/class/pwm/pwmchip*/pwm*')):
        try:
            rd = lambda f: open(os.path.join(ch, f)).read().strip()
            if rd('enable') == '1':
                pwms.append({'path': ch, 'period_ns': int(rd('period')), 'duty_ns': int(rd('duty_cycle'))})
        except (OSError, ValueError):
            continue
    return mode, pwms


def check_trigger(args):
    """[1.1] Gibt aus, woher Bildrate und Belichtung kommen; bricht ohne Trigger ab, außer --free-run."""
    mode, pwms = trigger_state()
    if mode == '1' and pwms:
        p = pwms[0]
        fps = 1e9 / p['period_ns']
        exp_us = (p['period_ns'] - p['duty_ns']) / 1000
        print(f"Hardware-Trigger aktiv: trigger_mode 1, PWM {p['path']} → {fps:.1f} Hz, "
              f"Belichtung {exp_us:.0f} µs (Periode − Duty-Cycle). --fps und --exposure wirken nicht.")
        if len(pwms) > 1:
            print(f"   Hinweis: {len(pwms)} PWM-Kanäle aktiv, angenommen der erste")
        if fps > 15:
            print("   Hinweis: Die Erkennung schafft etwa 10 Paare/s; mehr Hz bringen hier nichts.")
        if exp_us > 15000:
            print("   Hinweis: Belichtung > 15 ms, das Brett verwischt beim Halten leicht.")
        return {'trigger': True, 'fps': fps, 'exposure_us': exp_us, 'pwm': p['path']}
    why = ('trigger_mode nicht lesbar (Treiber imx296 nicht geladen?)' if mode is None else
           f'trigger_mode = {mode}' if mode != '1' else 'kein PWM-Kanal aktiv')
    if not args.free_run:
        sys.exit(f"Kein Hardware-Trigger: {why}. Einschalten wie in Documentation/Setup HW trigger.txt "
                 f"(trigger_mode vor dem Öffnen der Kameras), oder --free-run für freilaufende Kameras.")
    args.max_dt_ms = max(args.max_dt_ms, 500.0 / args.fps)
    print(f"Freilauf ({why}): Kameras nicht synchron, Paare bis {args.max_dt_ms:.0f} ms Versatz. "
          f"Brett beim Speichern ganz ruhig halten. Bildrate {args.fps} Hz, Belichtung {args.exposure} µs.")
    return {'trigger': False, 'fps': args.fps, 'exposure_us': args.exposure}


def open_cameras(exposure_us, gain, fps):
    from picamera2 import Picamera2
    cams = []
    for idx in (0, 1):
        cam = Picamera2(idx)
        cfg = cam.create_video_configuration(
            main={"size": (RAW_W, RAW_H), "format": "YUV420"}, buffer_count=4,
            controls={"FrameDurationLimits": (int(1e6 / fps), int(1e6 / fps)),
                      "ExposureTime": int(exposure_us), "AnalogueGain": float(gain), "AeEnable": False})
        cam.configure(cfg)
        cams.append(cam)
    for cam in cams:
        cam.start()
    return cams


def grab(cam):
    """Y-Ebene (1080 × 1440 uint8) und SensorTimestamp (ns)."""
    req = cam.capture_request()
    try:
        cfg = cam.stream_configuration("main")
        stride, h = cfg["stride"], cfg["size"][1]
        y = np.frombuffer(req.make_buffer("main"), np.uint8, count=stride * h).reshape(h, stride)[:, :RAW_W].copy()
        ts = req.get_metadata().get("SensorTimestamp", time.time_ns())
    finally:
        req.release()
    return y, ts


def grab_pair(cams, max_dt_ns, tries=10):
    """Paar mit passenden Zeitstempeln; bei Versatz das ältere Bild nachholen."""
    (l, tl), (r, tr) = grab(cams[0]), grab(cams[1])
    for _ in range(tries):
        if abs(tl - tr) <= max_dt_ns:
            return l, r, tl, tr
        if tl < tr:
            l, tl = grab(cams[0])
        else:
            r, tr = grab(cams[1])
    return l, r, tl, tr


def pose_key(corners, ids, n_all):
    """Lage des Bretts im Bild: Mittelpunkt (0…1), Größe und Neigung (Seitenverhältnis), für die Neuheit."""
    c = corners.mean(0) / (RAW_W, RAW_H)
    rect = cv2.minAreaRect(corners)
    w, h = rect[1]
    size = np.sqrt(max(w * h, 1.0)) / RAW_W
    aspect = (max(w, h) / max(min(w, h), 1.0))
    return np.array([c[0], c[1], size, aspect / 3.0, len(ids) / n_all])


class WebView:
    """[1.3] Live-Ansicht: / zeigt die Seite, /frame.jpg das neueste Bild, /stream (MJPEG) bleibt für andere Clients.

    Die Seite holt Einzelbilder per JavaScript, immer erst nach dem vorigen. Nach einem Fehler oder einer
    Zeitüberschreitung versucht sie es selbst wieder; ein Stau über WLAN kann sich so nicht aufbauen.
    """

    PAGE = (b'<!doctype html><html><head><meta charset="utf-8"><title>SLARC Kalibrierung</title></head>'
            b'<body style="margin:0;background:#111;color:#aaa;font:14px sans-serif">'
            b'<img id="v" style="width:100%;display:block"><div id="s" style="padding:4px 8px"></div><script>'
            b'const v=document.getElementById("v"),s=document.getElementById("s");let last=0,seq=-1;'
            b'async function loop(){while(true){const c=new AbortController();const t=setTimeout(()=>c.abort(),3000);'
            b'try{const r=await fetch("/frame.jpg?after="+seq,{cache:"no-store",signal:c.signal});'
            b'if(r.status==200){seq=+r.headers.get("X-Seq");const b=await r.blob();const u=URL.createObjectURL(b);'
            b'v.onload=()=>URL.revokeObjectURL(u);v.src=u;last=Date.now();}}catch(e){}'
            b'clearTimeout(t);const age=(Date.now()-last)/1000;'
            b's.textContent=age>2?"keine neuen Bilder seit "+age.toFixed(0)+" s (Skript l\xc3\xa4uft?)":"";'
            b'await new Promise(z=>setTimeout(z,80));}}loop();</script></body></html>')

    def __init__(self, port):
        self.jpg, self.seq = None, 0
        self.cond = threading.Condition()
        view = self

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_GET(self):
                try:
                    if self.path.startswith('/frame.jpg'):
                        after = -1
                        if 'after=' in self.path:
                            try:
                                after = int(self.path.split('after=')[1].split('&')[0])
                            except ValueError:
                                pass
                        with view.cond:                             # auf neues Bild warten, höchstens 1 s
                            view.cond.wait_for(lambda: view.seq != after and view.jpg is not None, timeout=1.0)
                            j, n = view.jpg, view.seq
                        if j is None:
                            self.send_response(204)
                            self.end_headers()
                            return
                        self.send_response(200)
                        self.send_header('Content-Type', 'image/jpeg')
                        self.send_header('Content-Length', str(len(j)))
                        self.send_header('Cache-Control', 'no-store')
                        self.send_header('X-Seq', str(n))
                        self.end_headers()
                        self.wfile.write(j)
                    elif self.path.startswith('/stream'):
                        self.send_response(200)
                        self.send_header('Content-Type', 'multipart/x-mixed-replace; boundary=f')
                        self.send_header('Cache-Control', 'no-store')
                        self.end_headers()
                        n = -1
                        while True:
                            with view.cond:
                                view.cond.wait_for(lambda: view.seq != n, timeout=1.0)
                                j, n = view.jpg, view.seq
                            if j is not None:
                                self.wfile.write(b'--f\r\nContent-Type: image/jpeg\r\nContent-Length: '
                                                 + str(len(j)).encode() + b'\r\n\r\n' + j + b'\r\n')
                    else:
                        self.send_response(200)
                        self.send_header('Content-Type', 'text/html; charset=utf-8')
                        self.send_header('Content-Length', str(len(view.PAGE)))
                        self.end_headers()
                        self.wfile.write(view.PAGE)
                except (BrokenPipeError, ConnectionResetError, TimeoutError):
                    return

            def setup(self):
                super().setup()
                self.connection.settimeout(5)                       # tote Verbindungen nicht ewig halten

        self.srv = ThreadingHTTPServer(('0.0.0.0', port), H)
        self.srv.daemon_threads = True
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()

    def put(self, bgr):
        ok, buf = cv2.imencode('.jpg', bgr, [cv2.IMWRITE_JPEG_QUALITY, 70])
        if ok:
            with self.cond:
                self.jpg = buf.tobytes()
                self.seq += 1
                self.cond.notify_all()


def draw_view(l, r, res, cover_pts, status, n_saved, dt_ms):
    """[1.2] Beide Bilder 640 × 480 nebeneinander: Ecken grün, Abdeckung gespeicherter Paare gelb, 3 × 3-Raster."""
    W, H = 640, 480
    sx, sy = W / RAW_W, H / RAW_H
    vis = np.hstack([cv2.cvtColor(cv2.resize(i, (W, H), interpolation=cv2.INTER_AREA), cv2.COLOR_GRAY2BGR)
                     for i in (l, r)])
    for k in range(2):
        for x in (W // 3, 2 * W // 3):
            cv2.line(vis, (k * W + x, 0), (k * W + x, H - 1), (90, 90, 90), 1)
        for y in (H // 3, 2 * H // 3):
            cv2.line(vis, (k * W, y), (k * W + W - 1, y), (90, 90, 90), 1)
        for x, y in cover_pts[k][-4000:]:
            cv2.circle(vis, (int(x * sx) + k * W, int(y * sy)), 1, (0, 200, 255), -1)
        for x, y in res[k][0]:
            cv2.circle(vis, (int(x * sx) + k * W, int(y * sy)), 3, (0, 255, 0), -1)
        cv2.putText(vis, ['links (CAM0)', 'rechts (CAM1)'][k] + f'  Ecken {len(res[k][1])}', (k * W + 8, 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
    cv2.line(vis, (W, 0), (W, H - 1), (255, 255, 255), 2)
    cv2.putText(vis, f'{status}   Paare {n_saved}   dt {dt_ms:.2f} ms', (8, H - 12),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    return vis


def capture(args):
    board, d = make_board(args.square, args.marker)
    det = Detector(board, d)
    n_all = len(board_points(board))
    if args.look:                                                       # [1.3] nur ansehen
        args.out = args.out or '/tmp/stereo_calib_look'
        print("Nur Live-Ansicht (--look): es wird nichts gespeichert.")
    elif not args.out:
        sys.exit("--out fehlt (oder --look für nur ansehen)")
    os.makedirs(args.out, exist_ok=True)
    trig = check_trigger(args)                                          # [1.1]
    cams = open_cameras(args.exposure, args.gain, args.fps)
    print(f"Kameras offen (Verstärkung {args.gain}). Strg+C beendet.")
    web = None
    if args.web:                                                        # [1.2]
        try:
            web = WebView(args.web)
            print(f"Live-Ansicht: http://{os.uname().nodename}:{args.web}  (oder IP des Pi)")
        except OSError as e:
            print(f"   Live-Ansicht nicht möglich (Port {args.web}): {e}")
    cover_pts = ([], [])
    saved = sorted(glob.glob(os.path.join(args.out, 'pair_*_left.png')))
    keys, cover = [], np.zeros((2, 3, 3), int)
    meta_path = os.path.join(args.out, 'capture_meta.json')
    meta = json.load(open(meta_path)) if os.path.exists(meta_path) else {'pairs': []}
    n = len(saved)
    hist = []
    scale = 0.5                                                         # Erkennung schneller auf halber Größe
    if args.manual:
        import threading
        want = {'go': False}

        def wait_enter():
            while True:
                sys.stdin.readline()
                want['go'] = True
        threading.Thread(target=wait_enter, daemon=True).start()
    try:
        while True:
            l, r, tl, tr = grab_pair(cams, args.max_dt_ms * 1e6)
            if args.rotate == 180:                                      # [1.3] Kameras kopfüber
                l, r = cv2.rotate(l, cv2.ROTATE_180), cv2.rotate(r, cv2.ROTATE_180)
            res = []
            for img in (l, r):
                small = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
                cc, ci = det(small)
                res.append((cc / scale, ci))
            nl, nr = len(res[0][1]), len(res[1][1])
            common = len(np.intersect1d(res[0][1], res[1][1]))
            ok = nl >= MIN_CORNERS and nr >= MIN_CORNERS and common >= MIN_COMMON
            still = False
            if ok:
                k = pose_key(*res[0], n_all)
                hist = (hist + [(time.time(), res[0][0].mean(0))])[-15:]
                recent = [p for t, p in hist if time.time() - t < args.still_s]
                still = len(recent) >= 3 and np.ptp(np.array(recent), axis=0).max() < args.still_px
                novel = not keys or min(np.abs(np.array(keys) - k).sum(1)) > args.novelty
            else:
                hist, novel = [], False
            dt_ms = abs(tl - tr) / 1e6
            take = not args.look and ((args.manual and want['go']) or (not args.manual and ok and still and novel))
            if args.manual and want['go']:
                want['go'] = False
                if not ok:
                    print("   nicht gespeichert: zu wenig Ecken in einem der Bilder")
                    take = False
            if take:
                base = os.path.join(args.out, f'pair_{n:03d}')
                cv2.imwrite(base + '_left.png', l)
                cv2.imwrite(base + '_right.png', r)
                keys.append(pose_key(*res[0], n_all))
                for ci_, (cc, _) in enumerate(res):
                    cover_pts[ci_].extend(cc.tolist())                  # [1.2] für die Ansicht
                    for x, y in cc:
                        cover[ci_, min(int(y / RAW_H * 3), 2), min(int(x / RAW_W * 3), 2)] += 1
                meta['pairs'].append({'n': n, 'ts_left': int(tl), 'ts_right': int(tr), 'dt_ms': dt_ms,
                                      'corners_left': nl, 'corners_right': nr, 'common': common})
                json.dump({**meta, **trig, 'gain': args.gain, 'raw_rotation': args.rotate}, open(meta_path, 'w'), indent=1)
                n += 1
                hist = []
                grid = '  '.join('/'.join(f'{min(v, 99):2d}' for v in row) for row in cover[0])
                print(f"💾 Paar {n:3d}  Ecken L {nl:2d} R {nr:2d} gemeinsam {common:2d}  Δt {dt_ms:.2f} ms  "
                      f"Abdeckung links (Zeilen oben/mitte/unten): {grid}")
                if np.any(cover[0] == 0) and n >= 15:
                    empty = [f"{['oben', 'mitte', 'unten'][i]}-{['links', 'mitte', 'rechts'][j]}"
                             for i, j in zip(*np.where(cover[0] == 0))]
                    print(f"   noch ohne Ecken: {', '.join(empty)}")
            state = (f"nur ansehen, Drehung {args.rotate}°" if args.look else 'gespeichert' if take else 'ruhig halten …' if ok and not still else
                     'Pose schon vorhanden – Brett bewegen' if ok and not novel else 'Brett nicht in beiden Bildern')
            if not take:
                print(f"\r   L {nl:2d}  R {nr:2d}  gemeinsam {common:2d}  Δt {dt_ms:5.2f} ms  {state:<38}",
                      end='', flush=True)
            if web:                                                     # [1.2]
                web.put(draw_view(l, r, res, cover_pts, state.replace('–', '-').replace('…', '...'), n, dt_ms))
            if args.preview:
                cv2.imshow('stereo_calib', draw_view(l, r, res, cover_pts, state.replace('–', '-')
                                                     .replace('…', '...'), n, dt_ms))
                if cv2.waitKey(1) & 0xFF == 27:
                    break
    except KeyboardInterrupt:
        pass
    finally:
        for cam in cams:
            cam.stop()
        print(f"\n{n} Paare in {args.out}")


# =====================================================================
# 2. KALIBRIERUNG
# =====================================================================
def load_views(pairs_dir, det, objp):
    views = []
    for lf in sorted(glob.glob(os.path.join(pairs_dir, 'pair_*_left.png'))):
        rf = lf.replace('_left.png', '_right.png')
        if not os.path.exists(rf):
            continue
        l, r = cv2.imread(lf, cv2.IMREAD_GRAYSCALE), cv2.imread(rf, cv2.IMREAD_GRAYSCALE)
        if l is None or r is None or l.shape != (RAW_H, RAW_W):
            print(f"   übersprungen (Größe/Datei): {os.path.basename(lf)}")
            continue
        (cl, il), (cr, ir) = det(l), det(r)
        views.append({'name': os.path.basename(lf)[:-9], 'L': (cl, il), 'R': (cr, ir)})
    return views


def mono_sets(views, side, objp):
    obj, img, names = [], [], []
    for v in views:
        c, i = v[side]
        if len(i) >= MIN_CORNERS:
            obj.append(objp[i]); img.append(c); names.append(v['name'])
    return obj, img, names


def stereo_sets(views, objp):
    obj, il, ir, names = [], [], [], []
    for v in views:
        (cl, idl), (cr, idr) = v['L'], v['R']
        common, a, b = np.intersect1d(idl, idr, return_indices=True)
        if len(common) >= MIN_COMMON:
            obj.append(objp[common]); il.append(cl[a]); ir.append(cr[b]); names.append(v['name'])
    return obj, il, ir, names


def view_errors(model, obj, img, K, D, rvecs, tvecs):
    out = []
    for o, i, rv, tv in zip(obj, img, rvecs, tvecs):
        if model == 'fisheye':
            p, _ = cv2.fisheye.projectPoints(o.reshape(-1, 1, 3).astype(np.float64), rv, tv, K, D)
        else:
            p, _ = cv2.projectPoints(o, rv, tv, K, D)
        out.append(float(np.sqrt(np.mean(np.sum((p.reshape(-1, 2) - i) ** 2, 1)))))
    return np.array(out)


def calib_mono(model, obj, img):
    size = (RAW_W, RAW_H)
    if model == 'fisheye':
        K = np.array([[RAW_W * 0.6, 0, RAW_W / 2], [0, RAW_W * 0.6, RAW_H / 2], [0, 0, 1]], np.float64)
        D = np.zeros((4, 1))
        flags = FE('CALIB_RECOMPUTE_EXTRINSIC') | FE('CALIB_FIX_SKEW') | FE('CALIB_USE_INTRINSIC_GUESS')
        crit = (cv2.TERM_CRITERIA_COUNT + cv2.TERM_CRITERIA_EPS, 200, 1e-9)
        rms, K, D, rv, tv = cv2.fisheye.calibrate([o.reshape(1, -1, 3).astype(np.float64) for o in obj],
                                                   [i.reshape(1, -1, 2).astype(np.float64) for i in img],
                                                   size, K, D, flags=flags, criteria=crit)
    else:
        flags = cv2.CALIB_RATIONAL_MODEL if model == 'rational' else 0
        rms, K, D, rv, tv = cv2.calibrateCamera(obj, img, size, None, None, flags=flags)
    return rms, K, D, rv, tv


def calib_mono_robust(model, obj, img, names, thr):
    rms, K, D, rv, tv = calib_mono(model, obj, img)
    err = view_errors(model, obj, img, K, D, rv, tv)
    bad = err > thr * np.median(err)
    if bad.any() and (~bad).sum() >= 8:
        keep = ~bad
        obj = [o for o, k in zip(obj, keep) if k]
        img = [i for i, k in zip(img, keep) if k]
        rms, K, D, rv, tv = calib_mono(model, obj, img)
    return {'rms': float(rms), 'K': K, 'D': D, 'dropped': [n for n, b in zip(names, bad) if b] if bad.any() else []}


def calib_stereo(model, sets, mL, mR):
    obj, il, ir, _ = sets
    size = (RAW_W, RAW_H)
    if model == 'fisheye':
        # cv2.fisheye.stereoCalibrate bricht ab, wenn die Ansichten verschieden viele Punkte haben
        # (OpenCV 4/5): alle auf dieselbe Anzahl bringen (gleichmäßig ausdünnen, zu kleine Ansichten weg)
        n_eq = max(MIN_COMMON, int(np.percentile([len(o) for o in obj], 20)))
        sel = [np.linspace(0, len(o) - 1, n_eq).astype(int) if len(o) >= n_eq else None for o in obj]
        obj = [o[k] for o, k in zip(obj, sel) if k is not None]
        il = [i[k] for i, k in zip(il, sel) if k is not None]
        ir = [i[k] for i, k in zip(ir, sel) if k is not None]
        crit = (cv2.TERM_CRITERIA_COUNT + cv2.TERM_CRITERIA_EPS, 200, 1e-9)
        res = cv2.fisheye.stereoCalibrate([o.reshape(1, -1, 3).astype(np.float64) for o in obj],
                                          [i.reshape(1, -1, 2).astype(np.float64) for i in il],
                                          [i.reshape(1, -1, 2).astype(np.float64) for i in ir],
                                          mL['K'].copy(), mL['D'].copy(), mR['K'].copy(), mR['D'].copy(), size,
                                          flags=FE('CALIB_FIX_INTRINSIC'), criteria=crit)
        rms, R, T = res[0], res[5], res[6]
    else:
        crit = (cv2.TERM_CRITERIA_COUNT + cv2.TERM_CRITERIA_EPS, 200, 1e-9)
        res = cv2.stereoCalibrate(obj, il, ir, mL['K'], mL['D'], mR['K'], mR['D'], size,
                                  flags=cv2.CALIB_FIX_INTRINSIC | (cv2.CALIB_RATIONAL_MODEL if model == 'rational'
                                                                   else 0), criteria=crit)
        rms, R, T = res[0], res[5], res[6]
    return float(rms), np.asarray(R, np.float64), np.asarray(T, np.float64).reshape(3, 1)


def rectify(model, mL, mR, R, T, fx_out, alpha):
    """Rektifikation direkt vom Rohbild (1440 × 1080) auf 640 × 480; liefert Maps und Projektionen."""
    size = (RAW_W, RAW_H)
    s = OUT_W / RAW_W
    if model == 'fisheye':
        R1, R2, P1, P2, Q = cv2.fisheye.stereoRectify(mL['K'], mL['D'], mR['K'], mR['D'], size, R, T,
                                                      flags=cv2.CALIB_ZERO_DISPARITY, newImageSize=size,
                                                      balance=alpha, fov_scale=1.0)
    else:
        R1, R2, P1, P2, Q, _, _ = cv2.stereoRectify(mL['K'], mL['D'], mR['K'], mR['D'], size, R, T,
                                                    flags=cv2.CALIB_ZERO_DISPARITY, alpha=alpha)
    P1o, P2o = P1.copy() * 1.0, P2.copy() * 1.0
    for P in (P1o, P2o):
        P[:2, :] *= s                                                   # Bildmaßstab 1440 → 640
    if fx_out:
        f_old = P1o[0, 0]
        for P in (P1o, P2o):
            P[0, 3] *= fx_out / f_old
            P[0, 0] = P[1, 1] = fx_out
            P[0, 2], P[1, 2] = OUT_W / 2 - 0.5, OUT_H / 2 - 0.5
    maps = []
    for (m, Rr, P) in ((mL, R1, P1o), (mR, R2, P2o)):
        if model == 'fisheye':
            mx, my = cv2.fisheye.initUndistortRectifyMap(m['K'], m['D'], Rr, P[:3, :3], (OUT_W, OUT_H), cv2.CV_32FC1)
        else:
            mx, my = cv2.initUndistortRectifyMap(m['K'], m['D'], Rr, P[:3, :3], (OUT_W, OUT_H), cv2.CV_32FC1)
        maps.append((mx, my))
    fx = float(P1o[0, 0])
    baseline_mm = float(-P2o[0, 3] / P2o[0, 0])
    Qo = np.array([[1, 0, 0, -P1o[0, 2]], [0, 1, 0, -P1o[1, 2]], [0, 0, 0, fx],
                   [0, 0, 1 / baseline_mm, (P1o[0, 2] - P2o[0, 2]) / baseline_mm]], np.float64)
    return {'R1': R1, 'R2': R2, 'P1': P1o, 'P2': P2o, 'Q': Qo, 'maps': maps, 'fx': fx, 'baseline_mm': baseline_mm}


def epipolar_check(model, mL, mR, rect, sets):
    """Zeilenabweichung gleicher Ecken im rektifizierten 640er-Bild (px) und Anteil gültiger Pixel."""
    obj, il, ir, _ = sets
    dy = []
    for a, b in zip(il, ir):
        if model == 'fisheye':
            ua = cv2.fisheye.undistortPoints(a.reshape(-1, 1, 2).astype(np.float64), mL['K'], mL['D'], R=rect['R1'], P=rect['P1'][:3, :3])
            ub = cv2.fisheye.undistortPoints(b.reshape(-1, 1, 2).astype(np.float64), mR['K'], mR['D'], R=rect['R2'], P=rect['P2'][:3, :3])
        else:
            ua = cv2.undistortPoints(a.reshape(-1, 1, 2), mL['K'], mL['D'], R=rect['R1'], P=rect['P1'])
            ub = cv2.undistortPoints(b.reshape(-1, 1, 2), mR['K'], mR['D'], R=rect['R2'], P=rect['P2'])
        dy.append(np.abs(ua.reshape(-1, 2)[:, 1] - ub.reshape(-1, 2)[:, 1]))
    dy = np.concatenate(dy)
    valid = []
    for mx, my in rect['maps']:
        valid.append(float(((mx >= 0) & (mx <= RAW_W - 1) & (my >= 0) & (my <= RAW_H - 1)).mean() * 100))
    return {'epipolar_px_mean': float(dy.mean()), 'epipolar_px_p95': float(np.percentile(dy, 95)),
            'valid_pct_left': valid[0], 'valid_pct_right': valid[1]}


def hfov_deg(model, m):
    """Horizontaler Bildwinkel aus der Kalibrierung (Randpunkte der Bildmitte entzerrt)."""
    pts = np.array([[[0, RAW_H / 2]], [[RAW_W - 1, RAW_H / 2]]], np.float64)
    if model == 'fisheye':
        u = cv2.fisheye.undistortPoints(pts, m['K'], m['D']).reshape(-1, 2)
    else:
        u = cv2.undistortPoints(pts, m['K'], m['D']).reshape(-1, 2)
    return float(np.degrees(np.arctan(abs(u[0, 0])) + np.arctan(abs(u[1, 0]))))


HALF_W, HALF_H = RAW_W // 2, RAW_H // 2


def raw_maps(mx, my, rotation):
    """[1.3] Maps (aufrechtes Rohbild, volle Auflösung) → Maps für das echte Rohbild, halbiert (720 × 540)."""
    if rotation == 180:
        mx, my = (RAW_W - 1) - mx, (RAW_H - 1) - my
    return ((mx + 0.5) / 2 - 0.5).astype(np.float32), ((my + 0.5) / 2 - 0.5).astype(np.float32)


def rectify_raw(raw, maps, side):
    """[1.3] Rohbild (1080 × 1440 uint8, wie von der Kamera) → rektifiziert 480 × 640. side: 'left'/'right'."""
    half = cv2.resize(raw, (HALF_W, HALF_H), interpolation=cv2.INTER_AREA)
    k = '1' if side == 'left' else '2'
    return cv2.remap(half, maps[f'map{k}x'], maps[f'map{k}y'], cv2.INTER_LINEAR)


def calibrate(args):
    board, d = make_board(args.square, args.marker)
    det = Detector(board, d)
    objp = board_points(board)
    print(f"Brett {BOARD['squares'][0]} × {BOARD['squares'][1]}, Feld {args.square} mm, Marker {args.marker} mm")
    views = load_views(args.pairs, det, objp)
    if not views:
        sys.exit(f"Keine Bildpaare in {args.pairs}")
    sets = stereo_sets(views, objp)
    print(f"   {len(views)} Paare, mit ≥ {MIN_COMMON} gemeinsamen Ecken: {len(sets[0])}")
    if len(sets[0]) < 10:
        sys.exit("Zu wenige brauchbare Paare (mindestens 10, besser 25–40)")
    os.makedirs(args.out, exist_ok=True)
    meta_path = os.path.join(args.pairs, 'capture_meta.json')                   # [1.3]
    rotation = json.load(open(meta_path)).get('raw_rotation', 0) if os.path.exists(meta_path) else 0
    if args.raw_rotation is not None:
        rotation = args.raw_rotation
    print(f"   Rohbild-Drehung: {rotation}° (gespeicherte Paare sind aufrecht)")
    models = [args.model] if args.model != 'all' else ['pinhole', 'rational', 'fisheye']
    results = {}
    for model in models:
        try:
            mL = calib_mono_robust(model, *mono_sets(views, 'L', objp), args.outlier)
            mR = calib_mono_robust(model, *mono_sets(views, 'R', objp), args.outlier)
            drop = set(mL['dropped']) | set(mR['dropped'])
            st = tuple(list(x) for x in sets)
            keep = [n not in drop for n in sets[3]]
            st = tuple([v for v, k in zip(lst, keep) if k] for lst in st)
            rms_st, R, T = calib_stereo(model, st, mL, mR)
            rect = rectify(model, mL, mR, R, T, args.fx_out, args.alpha)
            chk = epipolar_check(model, mL, mR, rect, st)
        except cv2.error as e:
            print(f"   {model}: Kalibrierung fehlgeschlagen ({str(e).splitlines()[-1][:120]})")
            continue
        results[model] = {'mL': mL, 'mR': mR, 'R': R, 'T': T, 'rms_stereo': rms_st, 'rect': rect, 'check': chk,
                          'n_stereo': len(st[0]), 'dropped': sorted(drop)}
        print(f"\n== {model}")
        print(f"   RMS links {mL['rms']:.3f} px, rechts {mR['rms']:.3f} px, Stereo {rms_st:.3f} px "
              f"({len(st[0])} Paare, verworfen {len(drop)})")
        print(f"   Basis {np.linalg.norm(T):.2f} mm (CAD 65), HFOV links {hfov_deg(model, mL):.1f}°, "
              f"rechts {hfov_deg(model, mR):.1f}°")
        print(f"   rektifiziert 640 × 480: fx {rect['fx']:.1f} px, fB {rect['fx'] * rect['baseline_mm'] / 1000:.2f} px·m, "
              f"Zeilenfehler {chk['epipolar_px_mean']:.3f} px (p95 {chk['epipolar_px_p95']:.3f}), "
              f"gültige Pixel L {chk['valid_pct_left']:.1f} % R {chk['valid_pct_right']:.1f} %")
    if not results:
        sys.exit("Kein Modell erfolgreich")
    # Einfachstes Modell, das beim Zeilenfehler und beim Stereo-RMS höchstens 5 % schlechter ist als das beste
    e_min = min(r['check']['epipolar_px_mean'] for r in results.values())
    s_min = min(r['rms_stereo'] for r in results.values())
    order = [m for m in ('pinhole', 'rational', 'fisheye') if m in results]
    worst = {m: max(results[m]['check']['epipolar_px_mean'] / e_min, results[m]['rms_stereo'] / s_min) for m in order}
    if args.pick:                                                       # [1.3]
        if args.pick not in results:
            sys.exit(f"--pick {args.pick}: Modell nicht berechnet ({', '.join(order)})")
        best, why = args.pick, 'mit --pick festgelegt'
    else:
        best = next((m for m in order if worst[m] <= 1.05), None)
        why = 'einfachstes Modell innerhalb 5 % des besten Zeilenfehlers und Stereo-RMS'
        if best is None:                                                # [1.3] vorher StopIteration
            best = min(order, key=lambda m: worst[m])
            why = ('kein Modell bei beiden innerhalb 5 %; kleinste größte Abweichung vom Besten: '
                   + ', '.join(f"{m} +{(worst[m] - 1) * 100:.0f} %" for m in order))
    print(f"\n→ gewählt: {best} ({why})")
    r = results[best]
    m1x, m1y = cv2.convertMaps(*raw_maps(*r['rect']['maps'][0], rotation), cv2.CV_16SC2)      # [1.3]
    m2x, m2y = cv2.convertMaps(*raw_maps(*r['rect']['maps'][1], rotation), cv2.CV_16SC2)
    maps = {'map1x': m1x, 'map1y': m1y, 'map2x': m2x, 'map2y': m2y}
    np.savez_compressed(os.path.join(args.out, 'rectify_640x480.npz'), **maps,
                        Q=r['rect']['Q'], fx=r['rect']['fx'], baseline_mm=r['rect']['baseline_mm'],
                        model=best, raw_size=np.array([RAW_W, RAW_H]), out_size=np.array([OUT_W, OUT_H]),
                        src_size=np.array([HALF_W, HALF_H]), raw_rotation=rotation)
    # [1.3] calibration.json für vision_processor.py 1.4 (GPU-Rektifikation)
    jl = lambda a: np.asarray(a, np.float64).tolist()
    vp = {'version': '1.3', 'date': time.strftime('%Y-%m-%d'), 'model': best, 'dim': [RAW_W, RAW_H],
          'out_dim': [OUT_W, OUT_H], 'raw_rotation': rotation, 'fx': r['rect']['fx'],
          'baseline_mm': r['rect']['baseline_mm'], 'Q': jl(r['rect']['Q']),
          'left': {'K': jl(r['mL']['K']), 'D': jl(np.ravel(r['mL']['D'])), 'R': jl(r['rect']['R1']),
                   'P': jl(r['rect']['P1'])},
          'right': {'K': jl(r['mR']['K']), 'D': jl(np.ravel(r['mR']['D'])), 'R': jl(r['rect']['R2']),
                    'P': jl(r['rect']['P2'])}}
    with open(os.path.join(args.out, 'calibration.json'), 'w') as f:
        json.dump(vp, f, indent=1)
    js = lambda a: np.asarray(a).tolist()
    out = {'version': '1.0', 'date': time.strftime('%Y-%m-%d'), 'pairs': args.pairs, 'square_mm': args.square,
           'marker_mm': args.marker, 'chosen': best, 'fx_out': args.fx_out, 'alpha': args.alpha, 'models': {}}
    for m, x in results.items():
        out['models'][m] = {'K_left': js(x['mL']['K']), 'D_left': js(x['mL']['D']),
                            'K_right': js(x['mR']['K']), 'D_right': js(x['mR']['D']),
                            'R': js(x['R']), 'T_mm': js(x['T']), 'rms_left': x['mL']['rms'],
                            'rms_right': x['mR']['rms'], 'rms_stereo': x['rms_stereo'], 'n_stereo': x['n_stereo'],
                            'dropped': x['dropped'], 'baseline_mm': float(np.linalg.norm(x['T'])),
                            'hfov_left_deg': hfov_deg(m, x['mL']), 'hfov_right_deg': hfov_deg(m, x['mR']),
                            'rect': {'P1': js(x['rect']['P1']), 'P2': js(x['rect']['P2']), 'R1': js(x['rect']['R1']),
                                     'R2': js(x['rect']['R2']), 'Q': js(x['rect']['Q']), 'fx': x['rect']['fx'],
                                     'baseline_mm': x['rect']['baseline_mm']}, **x['check']}
    with open(os.path.join(args.out, 'stereo_calib.json'), 'w') as f:
        json.dump(out, f, indent=1)
    # Kontrollbilder: drei Paare rektifiziert nebeneinander, Hilfslinien alle 40 px
    names = sorted(glob.glob(os.path.join(args.pairs, 'pair_*_left.png')))
    for lf in [names[i] for i in np.linspace(0, len(names) - 1, min(3, len(names))).astype(int)]:
        l = cv2.imread(lf, cv2.IMREAD_GRAYSCALE)
        rr = cv2.imread(lf.replace('_left.png', '_right.png'), cv2.IMREAD_GRAYSCALE)
        if rotation == 180:                                     # [1.3] gespeichert aufrecht, Maps fürs Rohbild
            l, rr = cv2.rotate(l, cv2.ROTATE_180), cv2.rotate(rr, cv2.ROTATE_180)
        a = rectify_raw(l, maps, 'left')
        b = rectify_raw(rr, maps, 'right')
        vis = cv2.cvtColor(np.hstack([a, b]), cv2.COLOR_GRAY2BGR)
        for y in range(20, OUT_H, 40):
            cv2.line(vis, (0, y), (2 * OUT_W - 1, y), (0, 200, 0), 1)
        cv2.imwrite(os.path.join(args.out, 'rectified_' + os.path.basename(lf).replace('_left', '')), vis)
    print(f"💾 {args.out}: stereo_calib.json, calibration.json (für vision_processor), rectify_640x480.npz, rectified_*.png")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    for p in (sub.add_parser('capture', help='Bildpaare aufnehmen (Pi)'),
              sub.add_parser('calibrate', help='kalibrieren und rektifizieren')):
        p.add_argument('--square', type=float, default=BOARD['square_mm'], help='gemessene Feldgröße in mm')
        p.add_argument('--marker', type=float, default=BOARD['marker_mm'], help='Markergröße in mm (Feld × 0,72)')
    c = sub._name_parser_map['capture']
    c.add_argument('--out', help='Ordner für die Paare (entfällt mit --look)')
    c.add_argument('--look', action='store_true', help='nur Live-Ansicht, nichts speichern')
    c.add_argument('--exposure', type=int, default=8000, help='Belichtung µs, nur im Freilauf')
    c.add_argument('--gain', type=float, default=2.0)
    c.add_argument('--fps', type=float, default=10.0, help='nur im Freilauf; mit Trigger gibt der PWM den Takt')
    c.add_argument('--max-dt-ms', type=float, default=2.0, help='max. Zeitversatz links/rechts')
    c.add_argument('--manual', action='store_true', help='speichern mit Enter statt automatisch')
    c.add_argument('--free-run', action='store_true', help='ohne Hardware-Trigger (nicht synchron) erlauben')
    c.add_argument('--preview', action='store_true', help='Vorschaufenster (nur mit Bildschirm)')
    c.add_argument('--web', type=int, default=8080, help='Live-Ansicht im Browser auf diesem Port (0 = aus)')
    c.add_argument('--rotate', type=int, choices=[0, 180], default=180,
                   help='Rohbilder drehen (180: Kameras kopfüber eingebaut, Hardware_Interfaces.md)')
    c.add_argument('--still-s', type=float, default=0.5, help='so lange ruhig halten')
    c.add_argument('--still-px', type=float, default=4.0, help='erlaubte Bewegung des Mittelpunkts (px, Rohbild)')
    c.add_argument('--novelty', type=float, default=0.12, help='Mindestabstand zu gespeicherten Posen')
    k = sub._name_parser_map['calibrate']
    k.add_argument('--pairs', required=True)
    k.add_argument('--out', required=True)
    k.add_argument('--model', choices=['all', 'pinhole', 'rational', 'fisheye'], default='all')
    k.add_argument('--pick', choices=['pinhole', 'rational', 'fisheye'], help='Modell festlegen statt automatisch')
    k.add_argument('--fx-out', type=float, default=None, help='Brennweite im rektifizierten 640er-Bild (px)')
    k.add_argument('--alpha', type=float, default=0.0, help='0 = nur gültige Pixel, 1 = ganzes Bild (balance bei fisheye)')
    k.add_argument('--outlier', type=float, default=2.5, help='Ansicht verwerfen ab Fehler > Faktor × Median')
    k.add_argument('--raw-rotation', type=int, choices=[0, 180], default=None,
                   help='Drehung der Rohbilder (Standard: aus capture_meta.json)')
    args = ap.parse_args()
    capture(args) if args.cmd == 'capture' else calibrate(args)


if __name__ == '__main__':
    main()
