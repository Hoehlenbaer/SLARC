# vision_processor.py
# version 1.6 (01.01.2027)
#
# 1.6: Ausgabe einkanalig (Grau, 640 × 480 × 1 je Seite; das Netz nimmt ohnehin Grau). Auf dem Pi (V3D 7.1)
#      kostete das Auslesen als RGB 3,2 ms Wanduhr / 3,0 ms CPU je Bild, einkanalig 0,7 / 0,5 ms.
#      Beide Seiten in einen Framebuffer 1280 × 480 (R8), render_pair() zeichnet beide und liest jede Hälfte
#      direkt in ihren Shared-Memory-Block. Alter Weg (calibration.json ohne out_dim) liest ebenfalls 1 Kanal.
# 1.5: Filter ohne Mipmaps (Standard 'area'): dieselbe Rechnung wie die CPU-Referenz (2 × 2 gemittelt, dann
#      bilinear), mit 4 bilinearen Abtastungen je Pixel, jede genau in der Mitte eines 2 × 2-Blocks, statt
#      build_mipmaps() je Bild. Mipmaps hängen am Bildinhalt und müssten jedes Bild neu entstehen; auf dem Pi
#      (V3D) kostete der Weg mit Mipmaps 5 ms je Bild. Rectifier(filt='mipmap') bleibt zum Vergleich.
#      render(..., timing=dict) misst Hochladen, Filter, Zeichnen, Auslesen einzeln.
# version 1.4 (31.12.2026)
#
# 1.4: Rektifikation passend zu stereo_calib.py 1.3 (calibration.json):
#      - Verzeichnung vollständig: Brown-Conrady k1,k2,p1,p2,k3, rational k4–k6, Fisheye k1–k4 (vorher nur
#        k1,k2,p1,p2, k3 wurde verworfen).
#      - Ausgabe-Projektionen P (640 × 480) aus der Kalibrierung direkt, kein eigenes Skalieren/Zentrieren mehr.
#      - Pixelmitten wie OpenCV (+0,5 an Ziel- und Quellkoordinate; vorher 0,5 px Versatz).
#      - Mipmaps gegen Aliasing beim Verkleinern 1440 → 640.
#      - Rohbild-Drehung (raw_rotation 180: Kameras kopfüber eingebaut) im Shader, ohne Rechenzeit.
#      - Klasse Rectifier (auch für rectify_check.py), Kontext mit EGL-Rückfall (headless).
#      - calibration.json neben diesem Skript (oder SLARC_CALIB), nicht mehr im Arbeitsverzeichnis.
# version 1.3 (Minimal change for launch_all.py compatibility)
#
# Post-Processing Worker Module
# Handles image rectification using OpenGL shaders,
# Shared Memory reading/writing, and synchronization with AI via POSIX Semaphores. 
# Requires vision_main.py to run first.

import time
import json
import os
import numpy as np
import moderngl
from multiprocessing import Process, shared_memory
import cv2
import posix_ipc # <--- NEU: Import for POSIX Semaphores

# --- CONFIGURATION ---
IN_WIDTH, IN_HEIGHT = 1440, 1080
OUT_WIDTH, OUT_HEIGHT = 640, 480 # Standard for StereoNet/YOLO
FPS_REPORT_INTERVAL = 50
CALIB_FILE = os.environ.get("SLARC_CALIB", os.path.join(os.path.dirname(os.path.abspath(__file__)), "calibration.json"))
CHANNELS = 3 # RGB

# --- SHADERS (Unchanged) ---
VERTEX_SHADER = """
#version 300 es
in vec2 in_vert;
in vec2 in_uv;
out vec2 v_uv;
void main() {
    v_uv = in_uv;
    gl_Position = vec4(in_vert, 0.0, 1.0);
}
"""

FRAGMENT_SHADER = """
#version 300 es
precision highp float;
out vec4 fragColor;
in vec2 v_uv;
uniform sampler2D texImage;
uniform mat3 K_new_inv;     // Ausgabe-Projektion (3x3 aus P), invertiert
uniform mat3 R_inv;         // rektifiziert -> Original-Kamera
uniform mat3 K_old;         // Kameramatrix der Kalibrierung (aufrechtes Rohbild)
uniform float dist[8];      // k1,k2,p1,p2,k3,k4,k5,k6 bzw. Fisheye k1..k4
uniform int model;          // 0 = Brown-Conrady/rational, 1 = Fisheye
uniform int rot180;         // 1 = Rohbild steht auf dem Kopf
uniform int filt;           // [1.5] 0 = Mipmaps (trilinear), 1 = wie CPU: 2 × 2 mitteln, dann bilinear
uniform vec2 out_res;
uniform vec2 in_res;

void main() {
    // [1.4] Pixelmitte wie OpenCV: Ausgabepixel i liegt bei v_uv*out_res = i + 0.5
    vec3 pixel_dest = vec3(v_uv * out_res - 0.5, 1.0);
    vec3 ray_cam = R_inv * (K_new_inv * pixel_dest);
    if (ray_cam.z <= 0.0) { fragColor = vec4(0.0, 0.0, 0.0, 1.0); return; }
    vec2 xn = ray_cam.xy / ray_cam.z;
    vec2 xd;
    if (model == 1) {
        float r = length(xn);
        float th = atan(r);
        float t2 = th * th;
        float thd = th * (1.0 + t2 * (dist[0] + t2 * (dist[1] + t2 * (dist[2] + t2 * dist[3]))));
        xd = (r > 1e-8) ? xn * (thd / r) : xn;
    } else {
        float r2 = dot(xn, xn);
        float r4 = r2 * r2, r6 = r4 * r2;
        float rad = (1.0 + dist[0] * r2 + dist[1] * r4 + dist[4] * r6)
                  / (1.0 + dist[5] * r2 + dist[6] * r4 + dist[7] * r6);
        float dx = 2.0 * dist[2] * xn.x * xn.y + dist[3] * (r2 + 2.0 * xn.x * xn.x);
        float dy = dist[2] * (r2 + 2.0 * xn.y * xn.y) + 2.0 * dist[3] * xn.x * xn.y;
        xd = xn * rad + vec2(dx, dy);
    }
    vec2 uv = (K_old * vec3(xd, 1.0)).xy;              // Pixel im aufrechten Rohbild
    if (rot180 == 1) uv = in_res - 1.0 - uv;           // [1.4] im echten Rohbild (kopfüber)
    vec2 final_uv = (uv + 0.5) / in_res;               // [1.4] Pixelmitte -> Texturkoordinate
    if (final_uv.x < 0.0 || final_uv.x > 1.0 || final_uv.y < 0.0 || final_uv.y > 1.0) {
        fragColor = vec4(0.0, 0.0, 0.0, 1.0);
    } else {
        float y;
        if (filt == 1) {                                   // [1.5] wie rectify_raw() auf der CPU
            vec2 hq = (uv + 0.5) * 0.5 - 0.5;              // Pixelmitte im halbierten Bild
            vec2 i0 = floor(hq);
            vec2 f = hq - i0;
            // Bilinear genau in der Mitte des 2 × 2-Blocks = Mittelwert der 4 Rohpixel
            vec2 c = (2.0 * i0 + 1.0) / in_res;
            vec2 d2 = 2.0 / in_res;
            float v00 = textureLod(texImage, c, 0.0).r;
            float v10 = textureLod(texImage, c + vec2(d2.x, 0.0), 0.0).r;
            float v01 = textureLod(texImage, c + vec2(0.0, d2.y), 0.0).r;
            float v11 = textureLod(texImage, c + d2, 0.0).r;
            y = mix(mix(v00, v10, f.x), mix(v01, v11, f.x), f.y);
        } else {
            y = texture(texImage, final_uv).r;             // [1.4] mit Mipmaps (trilinear)
        }
        fragColor = vec4(y, y, y, 1.0);
    }
}
"""

# [1.4] Shader bis 1.3 (k1,k2,p1,p2), nur noch für alte calibration.json ohne out_dim
FRAGMENT_SHADER_LEGACY = """
#version 300 es
precision highp float;
out vec4 fragColor;
in vec2 v_uv;
uniform sampler2D texImage; 
uniform mat3 K_new_inv;
uniform mat3 R_inv;
uniform mat3 K_old;
uniform vec4 distCoeffs;
uniform vec2 out_res; 
uniform vec2 in_res;

void main() {
    vec3 pixel_dest = vec3(v_uv.x * out_res.x, v_uv.y * out_res.y, 1.0);
    vec3 ray = K_new_inv * pixel_dest;
    vec3 ray_cam = R_inv * ray;
    if (ray_cam.z <= 0.0) {             // ← Guard: Strahl hinter Kamera → schwarz
        fragColor = vec4(0.0, 0.0, 0.0, 1.0);
        return;
    }
    vec2 xn = ray_cam.xy / ray_cam.z;
    float r2 = dot(xn, xn);
    float r4 = r2 * r2;
    float rad = 1.0 + distCoeffs.x * r2 + distCoeffs.y * r4;
    float dx = 2.0 * distCoeffs.z * xn.x * xn.y + distCoeffs.w * (r2 + 2.0 * xn.x * xn.x);
    float dy = distCoeffs.z * (r2 + 2.0 * xn.y * xn.y) + 2.0 * distCoeffs.w * xn.x * xn.y;
    vec2 x_dist = xn * rad + vec2(dx, dy);
    vec3 uv_h = K_old * vec3(x_dist, 1.0);
    vec2 final_uv = uv_h.xy / in_res; 
    
    if (final_uv.x < 0.0 || final_uv.x > 1.0 || final_uv.y < 0.0 || final_uv.y > 1.0) {
        fragColor = vec4(0.0, 0.0, 0.0, 1.0);
    } else {
        float y = texture(texImage, final_uv).r;
        fragColor = vec4(y, y, y, 1.0);
    }
}
"""

# --- Matrix functions (Unchanged) ---

def get_scaled_K_new(K_original, target_w, target_h, original_w, original_h, shrink=1.0):
    """
    Scales an Intrinsic Matrix (K or P) to match the new output resolution.
    shrink: <1.0 zooms out (smaller image content), >1.0 zooms in/crops.
    """
    scale_x = (target_w / original_w) * shrink
    scale_y = (target_h / original_h) * shrink
    K_new = K_original.copy()
    K_new[0, 0] *= scale_x
    K_new[1, 1] *= scale_y
    K_new[0, 2] = target_w / 2.0 # Recenter principal point
    K_new[1, 2] = target_h / 2.0
    return K_new

def load_stereo_calibration_v13(filepath):
    """[1.4] calibration.json aus stereo_calib.py ≥ 1.3: Modell, volles D, Ausgabe-P für 640 × 480, Drehung."""
    with open(filepath, 'r') as f:
        data = json.load(f)
    if 'out_dim' not in data:
        return None
    if tuple(data['out_dim']) != (OUT_WIDTH, OUT_HEIGHT) or tuple(data['dim']) != (IN_WIDTH, IN_HEIGHT):
        raise ValueError(f"Kalibrierung für {data['dim']} → {data['out_dim']}, Pipeline {IN_WIDTH}x{IN_HEIGHT} → {OUT_WIDTH}x{OUT_HEIGHT}")
    out = {'model': data['model'], 'raw_rotation': int(data.get('raw_rotation', 0))}
    for side in ('left', 'right'):
        d = np.zeros(8, 'f4')
        dd = np.array(data[side]['D'], 'f4').ravel()
        d[:min(8, len(dd))] = dd[:8]
        out[side] = {'K': np.array(data[side]['K'], 'f4'), 'D': d, 'R': np.array(data[side]['R'], 'f4'),
                     'P': np.array(data[side]['P'], 'f4')[:3, :3]}
    return out


class Rectifier:
    """[1.4] Rektifikation eines Rohbilds (IN_HEIGHT × IN_WIDTH uint8) auf OUT_HEIGHT × OUT_WIDTH, auf der GPU."""

    def __init__(self, calib, ctx=None, filt='area'):
        self.ctx = ctx or make_context()
        self.mip = filt == 'mipmap'                                     # [1.5]
        self.prog = self.ctx.program(vertex_shader=VERTEX_SHADER, fragment_shader=FRAGMENT_SHADER)
        quad = np.array([-1.0, -1.0, 0.0, 0.0, 1.0, -1.0, 1.0, 0.0, -1.0, 1.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0], dtype='f4')
        self.vbo = self.ctx.buffer(quad)
        self.vao = self.ctx.vertex_array(self.prog, [(self.vbo, '2f 2f', 'in_vert', 'in_uv')])
        self.tex = {}
        for side in ('left', 'right'):
            t = self.ctx.texture((IN_WIDTH, IN_HEIGHT), 1, dtype='f1')
            t.filter = (moderngl.LINEAR_MIPMAP_LINEAR if self.mip else moderngl.LINEAR, moderngl.LINEAR)
            self.tex[side] = t
        self.fbo_tex = self.ctx.texture((2 * OUT_WIDTH, OUT_HEIGHT), 1, dtype='f1')     # [1.6] R8, L | R
        self.fbo = self.ctx.framebuffer(color_attachments=[self.fbo_tex])
        self.calib = calib
        self.prog['in_res'].value = (IN_WIDTH, IN_HEIGHT)
        self.prog['out_res'].value = (OUT_WIDTH, OUT_HEIGHT)
        self.prog['texImage'].value = 0
        self.prog['model'].value = 1 if calib['model'] == 'fisheye' else 0
        self.prog['rot180'].value = 1 if calib['raw_rotation'] == 180 else 0
        self.prog['filt'].value = 0 if self.mip else 1
        self.u = {}
        for side in ('left', 'right'):
            c = calib[side]
            self.u[side] = (c['K'].T.astype('f4').tobytes(), np.linalg.inv(c['P']).T.astype('f4').tobytes(),
                            np.linalg.inv(c['R']).T.astype('f4').tobytes(), c['D'].astype('f4').tobytes())

    VIEW = {'left': (0, 0, OUT_WIDTH, OUT_HEIGHT), 'right': (OUT_WIDTH, 0, OUT_WIDTH, OUT_HEIGHT)}

    def _draw(self, raw, side):
        k_old, k_new_inv, r_inv, d = self.u[side]
        t = self.tex[side]
        t.write(raw)
        if self.mip:
            t.build_mipmaps()
        t.use(location=0)
        self.prog['K_old'].write(k_old)
        self.prog['K_new_inv'].write(k_new_inv)
        self.prog['R_inv'].write(r_inv)
        self.prog['dist'].write(d)
        self.fbo.viewport = self.VIEW[side]
        self.vao.render(moderngl.TRIANGLE_STRIP)

    def render_pair(self, raw_l, raw_r, out_l=None, out_r=None, timing=None):
        """[1.6] Beide Seiten zeichnen, dann auslesen. out_*: beschreibbarer Puffer (OUT_HEIGHT × OUT_WIDTH Byte)
        oder None → gibt (links, rechts) als uint8 (OUT_HEIGHT, OUT_WIDTH) zurück.
        timing: dict → ms je Schritt (mit ctx.finish() dazwischen, dadurch selbst etwas langsamer)."""
        tk = [time.perf_counter()]

        def mark():
            if timing is not None:
                self.ctx.finish()
                tk.append(time.perf_counter())
        self.fbo.use()
        self._draw(raw_l, 'left')
        self._draw(raw_r, 'right')
        mark()
        res = []
        for side, buf in (('left', out_l), ('right', out_r)):
            if buf is None:
                buf = bytearray(OUT_WIDTH * OUT_HEIGHT)
                res.append(buf)
            self.fbo.read_into(buf, viewport=self.VIEW[side], components=1, alignment=1)
        if timing is not None:
            tk.append(time.perf_counter())
            for k, a, b in zip(('hochladen+zeichnen', 'auslesen'), tk, tk[1:]):
                timing.setdefault(k, []).append((b - a) * 1000)
        if res:
            return tuple(np.frombuffer(b, np.uint8).reshape(OUT_HEIGHT, OUT_WIDTH) for b in res)
        return None

    def render(self, raw, side, out_buf=None):
        """Eine Seite: uint8 (OUT_HEIGHT, OUT_WIDTH) zurück oder in out_buf (für rectify_check)."""
        self.fbo.use()
        self._draw(raw, side)
        buf = out_buf if out_buf is not None else bytearray(OUT_WIDTH * OUT_HEIGHT)
        self.fbo.read_into(buf, viewport=self.VIEW[side], components=1, alignment=1)
        return None if out_buf is not None else np.frombuffer(buf, np.uint8).reshape(OUT_HEIGHT, OUT_WIDTH)


def make_context():
    """[1.4] OpenGL-Kontext: erst Standard (X), sonst EGL (headless über SSH)."""
    try:
        return moderngl.create_context(standalone=True, require=300)
    except Exception:
        return moderngl.create_context(standalone=True, require=300, backend='egl')


def load_stereo_calibration(filepath):
    """Loads calibration data from JSON and returns numpy arrays."""
    try:
        with open(filepath, 'r') as f:
            data = json.load(f)
        
        print(f"[post] Loading calibration from {filepath}...")
        
        # Helper to convert list to np array
        to_arr = lambda x: np.array(x, dtype='f4')

        mats = {
            "left": {
                "K": to_arr(data["left"]["K"]),
                "D": to_arr(data["left"]["D"]).flatten()[:4].astype('f4'),  # ← immer (4,), k3 verworfen
                "R": to_arr(data["left"]["R"]),
                "P": to_arr(data["left"]["P"])[:3, :3]
            },
            "right": {
                "K": to_arr(data["right"]["K"]),
                "D": to_arr(data["right"]["D"]).flatten()[:4].astype('f4'),  # ← immer (4,), k3 verworfen
                "R": to_arr(data["right"]["R"]),
                "P": to_arr(data["right"]["P"])[:3, :3]
            },
            "dim": data["dim"]
        }
        return mats
    except Exception as e:
        print(f"[post] Calibration load failed ({e}). using TEST MODE.")
        return None

# --- WORKER FUNCTION (Refactored) ---

def post_process_worker(shm0_name, shm1_name, ts_shm_name, out_shm_l_name, out_shm_r_name, semaphore, ai_sem_name, headless=True):
    # 1. Setup OpenGL
    try:
        ctx = make_context()                                    # [1.4] EGL-Rückfall
    except Exception as e:
        print(f"[post] OpenGL Context Failed: {e}")
        return

    prog = ctx.program(vertex_shader=VERTEX_SHADER, fragment_shader=FRAGMENT_SHADER_LEGACY)
    quad = np.array([-1.0, -1.0, 0.0, 0.0,  1.0, -1.0, 1.0, 0.0, -1.0, 1.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0], dtype='f4')
    vbo = ctx.buffer(quad)
    vao = ctx.vertex_array(prog, [(vbo, '2f 2f', 'in_vert', 'in_uv')])

    tex_l = ctx.texture((IN_WIDTH, IN_HEIGHT), 1, dtype='f1'); tex_l.filter = (moderngl.LINEAR, moderngl.LINEAR)
    tex_r = ctx.texture((IN_WIDTH, IN_HEIGHT), 1, dtype='f1'); tex_r.filter = (moderngl.LINEAR, moderngl.LINEAR)
    fbo = ctx.simple_framebuffer((OUT_WIDTH, OUT_HEIGHT), components=3)
    fbo.use()

    # 2. Shared Memory
    try:
        # Inputs
        shm0 = shared_memory.SharedMemory(name=shm0_name)
        shm1 = shared_memory.SharedMemory(name=shm1_name)
        ts_shm = shared_memory.SharedMemory(name=ts_shm_name)
        
        # Outputs
        shm_out_l = shared_memory.SharedMemory(name=out_shm_l_name)
        shm_out_r = shared_memory.SharedMemory(name=out_shm_r_name)

        # Numpy Wrappers
        raw_l = np.ndarray((IN_HEIGHT, IN_WIDTH), dtype=np.uint8, buffer=shm0.buf)
        raw_r = np.ndarray((IN_HEIGHT, IN_WIDTH), dtype=np.uint8, buffer=shm1.buf)
        out_l_array = np.ndarray((OUT_HEIGHT, OUT_WIDTH), dtype=np.uint8, buffer=shm_out_l.buf)    # [1.6] Grau
        out_r_array = np.ndarray((OUT_HEIGHT, OUT_WIDTH), dtype=np.uint8, buffer=shm_out_r.buf)
        
    except Exception as e:
        print(f"[post] SHM Error: {e}")
        return

    # 3. Load Matrices
    # [1.4] calibration.json aus stereo_calib ≥ 1.3 → Rectifier (Modell, Ausgabe-P, Drehung, Mipmaps)
    rect = None
    try:
        c13 = load_stereo_calibration_v13(CALIB_FILE)
        if c13:
            rect = Rectifier(c13, ctx)
            print(f"[post] Kalibrierung {CALIB_FILE}: Modell {c13['model']}, Rohbild-Drehung {c13['raw_rotation']}°")
    except Exception as e:
        print(f"[post] Kalibrierung (1.3) nicht nutzbar: {e}")
    calib = None if rect else load_stereo_calibration(CALIB_FILE)
    
    if calib:
        K_l, D_l, R_l, P_l = calib["left"]["K"], calib["left"]["D"], calib["left"]["R"], calib["left"]["P"]
        K_r, D_r, R_r, P_r = calib["right"]["K"], calib["right"]["D"], calib["right"]["R"], calib["right"]["P"]
        calib_w, calib_h = calib["dim"]

        K_l_new = get_scaled_K_new(P_l, OUT_WIDTH, OUT_HEIGHT, calib_w, calib_h, shrink=1.0)
        K_r_new = get_scaled_K_new(P_r, OUT_WIDTH, OUT_HEIGHT, calib_w, calib_h, shrink=1.0)

        u_kl_old = K_l.T.tobytes()
        u_kl_new_inv = np.linalg.inv(K_l_new).T.tobytes()
        u_rl_inv = np.linalg.inv(R_l).T.tobytes()
        u_dl = D_l.tobytes()
        
        u_kr_old = K_r.T.tobytes()
        u_kr_new_inv = np.linalg.inv(K_r_new).T.tobytes()
        u_rr_inv = np.linalg.inv(R_r).T.tobytes()
        u_dr = D_r.tobytes()

    else:
        if not rect:                                            # [1.6] Meldung nur, wenn wirklich keine Kalibrierung
            print("[post] No JSON found. Using IDENTITY matrices.")
        K_raw = np.array([[IN_WIDTH, 0, IN_WIDTH/2], [0, IN_WIDTH, IN_HEIGHT/2], [0, 0, 1]], dtype='f4')
        K_new = get_scaled_K_new(K_raw, OUT_WIDTH, OUT_HEIGHT, IN_WIDTH, IN_HEIGHT, shrink=0.8)
        R_eye = np.eye(3, dtype='f4'); D_zero = np.zeros(4, dtype='f4')
        
        u_kl_old = u_kr_old = K_raw.T.tobytes()

        # Shader test: Apply 180° rotation to input images 
        #K_rot = np.array([[-IN_WIDTH,        0, IN_WIDTH/2],
        #                  [0,          -IN_WIDTH, IN_HEIGHT/2],
        #                  [0,                 0,          1]], dtype='f4')
        #u_kl_old = u_kr_old = K_rot.T.tobytes()

        u_kl_new_inv = u_kr_new_inv = np.linalg.inv(K_new).T.tobytes()
        u_rl_inv = u_rr_inv = np.linalg.inv(R_eye).T.tobytes()
        u_dl = u_dr = D_zero.tobytes()

    # Set Uniforms (Unchanged)
    prog['in_res'].value = (IN_WIDTH, IN_HEIGHT)
    prog['out_res'].value = (OUT_WIDTH, OUT_HEIGHT)
    prog['texImage'].value = 0
    
    # 4. Connect to AI POSIX Semaphore <--- NEU
    ai_semaphore = None
    try:
        # Attaching to an existing POSIX Semaphore (created by launch_all.py)
        ai_semaphore = posix_ipc.Semaphore(ai_sem_name)
    except Exception as e:
        print(f"[post] POSIX AI Semaphore Error: {e}")
        # Continue without signaling if we can't connect, but warn.

    print(f"[post] Worker running (Headless={headless})...")
    
    # --- Headless Mode Check ---
    if not headless:
        cv2.namedWindow("Stereo Pipeline", cv2.WINDOW_NORMAL)
        cv2.resizeWindow("Stereo Pipeline", OUT_WIDTH*2, OUT_HEIGHT)

    count = 0
    start_t = 0.0

    try:
        while True:
            semaphore.acquire()
            if count == 0: start_t = time.time()
            
            if rect:                                            # [1.4]
                rect.render_pair(raw_l, raw_r, shm_out_l.buf, shm_out_r.buf)       # [1.6]
                if ai_semaphore:
                    ai_semaphore.release()
                count += 1
                if count % FPS_REPORT_INTERVAL == 0:
                    print(f"[post] Pipeline FPS: {count / (time.time() - start_t):.2f}")
                if not headless:
                    vis = cv2.cvtColor(np.hstack((out_l_array, out_r_array)), cv2.COLOR_GRAY2BGR)
                    for y in range(0, OUT_HEIGHT, 24):
                        cv2.line(vis, (0, y), (OUT_WIDTH * 2, y), (0, 255, 0), 1)
                    cv2.imshow("Stereo Pipeline", vis)
                    if cv2.waitKey(1) & 0xFF == ord('q'):
                        break
                continue

            # --- RENDER LEFT & WRITE TO SHM (alte calibration.json, Verhalten wie 1.3) ---
            tex_l.write(raw_l)
            tex_l.use(location=0)
            prog['K_old'].write(u_kl_old); prog['K_new_inv'].write(u_kl_new_inv)
            prog['R_inv'].write(u_rl_inv); prog['distCoeffs'].write(u_dl)
            fbo.clear()
            vao.render(moderngl.TRIANGLE_STRIP)
            fbo.read_into(shm_out_l.buf, components=1, alignment=1)                    # [1.6] Grau

            # --- RENDER RIGHT & WRITE TO SHM ---
            tex_r.write(raw_r)
            tex_r.use(location=0)
            prog['K_old'].write(u_kr_old); prog['K_new_inv'].write(u_kr_new_inv)
            prog['R_inv'].write(u_rr_inv); prog['distCoeffs'].write(u_dr)
            fbo.clear()
            vao.render(moderngl.TRIANGLE_STRIP)
            fbo.read_into(shm_out_r.buf, components=1, alignment=1)

            # --- SIGNAL AI SYSTEM <--- NEU
            if ai_semaphore:
                # Signal the AI process that new, rectified frames are ready
                ai_semaphore.release()
            
            # --- VISUALIZE (Conditional) ---
            if not headless:
                # Use the shared memory buffers for visualization
                vis = cv2.cvtColor(np.hstack((out_l_array, out_r_array)), cv2.COLOR_GRAY2BGR)   # [1.6]
                
                # Epipolar Lines
                for y in range(0, OUT_HEIGHT, 24):
                    cv2.line(vis, (0, y), (OUT_WIDTH * 2, y), (0, 255, 0), 1)

                cv2.imshow("Stereo Pipeline", vis)
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break

            count += 1
            if count % FPS_REPORT_INTERVAL == 0:
                elapsed = time.time() - start_t
                print(f"[post] Pipeline FPS: {count / elapsed:.2f}")

    except KeyboardInterrupt:
        pass
    finally:
        # Only destroy windows if they were created
        if not headless:
            cv2.destroyAllWindows()
            
        shm0.close(); shm1.close(); ts_shm.close()
        shm_out_l.close(); shm_out_r.close()
        
        # Clean up POSIX Semaphore connection <--- NEU
        if ai_semaphore:
            ai_semaphore.close()
            
        print("[post] Worker stopped.")

def start_post_process(shm0_name, shm1_name, ts_shm_name, out_shm_l_name, out_shm_r_name, semaphore, ai_sem_name, headless=True): # <--- NEUE SIGNATUR
    return Process(target=post_process_worker, args=(shm0_name, shm1_name, ts_shm_name, out_shm_l_name, out_shm_r_name, semaphore, ai_sem_name, headless))