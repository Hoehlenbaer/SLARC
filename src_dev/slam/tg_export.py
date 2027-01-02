"""
tg_export.py — TartanGround-Trajektorie als Replay-Ordner für die SLAM-Pipeline exportieren (WSL)
Version 1.4 (02.01.2027)          Environment: stereo_wsl (nur numpy/cv2)
V1.4: IMU mit exportieren (imu.npz, Format in slam/replay.py). Quelle: Ordner imu/ oder imu.zip im
      Trajektorienordner, unter --meta-root oder unter --tg-root/_zip/<Trajektorie>/ (dort legt der
      Hugging-Face-Download sie ab), oder --imu-zip. TartanGround: 100 Hz, Körperframe NED, ideal aus den
      Posen abgeleitet (kein Rauschen, kein Bias). Umrechnung NED (x vor, y rechts, z unten) → optisch
      (x rechts, y unten, z vor). Annahme: Körperachsen = Achsen der linken Frontkamera; das Skript
      vergleicht dazu Gier-Winkel und Ort der IMU mit pose_lcam_front.txt und gibt die Abweichung aus.
V1.3: list zeigt je Trajektorie den Schritt zwischen zwei vorhandenen Bildern (Median, m) und die Drehung
      (Median, °). Die VO braucht kleine Schritte: SLARC ≈ 0,03 m bei 15 FPS; CarWelding P0003 ausgedünnt
      hatte 0,48 m, dort ging die VO auch mit GT-Tiefe verloren.
V1.2: ausgedünnte Trajektorien (tartanground_fetch.py --keep-every N behält die Bildnummern): Bildrate im
      Replay = 10 Hz / N, Warnung zu den Posen nur noch, wenn Bildnummern über die Posendatei hinausgehen.
V1.1: Posen auch aus dem meta-Download suchen (--meta-root, Standard ~/datasets/TartanGround, wo
      tartanground_fetch.py meta sie ablegt); list zählt Holdout-Umgebungen und zeigt, wo die Posen liegen.

Die Bilder werden genau wie im Training aufbereitet (FusedHexapodModel_V5_3-Tuning: Mitte 568 × 426
aus 640 × 640, linear auf 640 × 480, dann Grau). Damit stehen sie so im Replay-Ordner, wie die
GPU-Rektifikation sie auf dem Pi in out_l/out_r_buffer schreibt, und das Netz sieht, was es kennt.
Brennweite danach fx = 320 · 640 / 568 ≈ 360,6 px (SLARC: 360,6), Hauptpunkt (319,5, 239,5),
fB = fx · 0,25 m (TartanGround-Basis).

Befehle:
    list     Trajektorien unter --tg-root mit Bildzahl, Posen ja/nein und H (Holdout-Umgebung, vom
             Netz nie gesehen: jede 7. Umgebung sortiert wie tg_holdout_every im Tuning) bzw. T (Training)
    export   eine Trajektorie → Replay-Ordner (Format in slam/replay.py)
    imu      [V1.4] nur imu.npz in einen vorhandenen Replay-Ordner nachtragen (Bilder bleiben)

Aufruf:
    conda activate stereo_wsl
    cd ~/SLARC/src_dev
    python -m slam.tg_export list --tg-root /mnt/h/datasets/TartanGround [--env Hospital]
    python -m slam.tg_export export --tg-root /mnt/h/datasets/TartanGround \\
        --traj Hospital/Data_omni/P0000 --out ~/replay/hospital_p0 --count 600 [--stride 1] [--no-gt]
Danach den Ordner auf den Pi kopieren (≈ 0,4 MB je Bildpaar mit GT-Disparität, ≈ 0,25 MB ohne):
    rsync -a ~/replay/hospital_p0 admin@slarc:~/replay/

Posen: pose_lcam_front.txt (tx ty tz qx qy qz qw, NED, eine Zeile je Bild ab 0, wie TartanAir). Sie kommen
in TartanGround mit der Modalität „meta“, nicht mit den Bildern. Gesucht wird im Trajektorienordner, dann unter
--meta-root/<Umgebung>/<Data_…>/<P…>/ (auch tiefer). Fehlt die Datei, exportiert das Skript ohne Posen
(dann kein Vergleich der Bahn mit GT) und sagt es. Annahme: Zeile k gehört zu Bild k – das Skript prüft die Zeilenzahl gegen die Bildzahl.
"""

from __future__ import annotations

import argparse
import glob
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from slam.replay import stem, write_meta  # noqa: E402

CROP = (568, 426)              # wie CONFIG['tg_crop'] im Tuning
OUT = (640, 480)
BASE_M = 0.25                  # TartanGround-Stereobasis (tartanairpy: f·B = 80 bei f = 320)
HOLDOUT_EVERY = 7              # wie CONFIG['tg_holdout_every']
CAMS = ("image_lcam_front", "image_rcam_front", "depth_lcam_front")


def frame_index(folder: str) -> dict:
    """{Bildnummer: Pfad} über die führenden Ziffern (wie frame_index im Tuning)."""
    res = {}
    for f in glob.glob(os.path.join(folder, "*.png")):
        num = os.path.basename(f).split("_")[0]
        if num.isdigit():
            res[int(num)] = f
    return res


def trajectories(root: str) -> list:
    """(Umgebung, Ordner, holdout) aller Trajektorien mit linkem/rechtem Bild und Tiefe."""
    out = []
    for d in sorted(glob.glob(os.path.join(root, "*", "Data_*", "P*"))):
        if all(os.path.isdir(os.path.join(d, c)) for c in CAMS):
            out.append((os.path.relpath(d, root).split(os.sep)[0], d))
    envs = sorted({e for e, _ in out})
    hold = {e for i, e in enumerate(envs) if i % HOLDOUT_EVERY == 0}
    return [(e, d, e in hold) for e, d in out]


def crop(a: np.ndarray, interp: int) -> np.ndarray:
    cw, ch = CROP
    H, W = a.shape[:2]
    y0, x0 = (H - ch) // 2, (W - cw) // 2
    return cv2.resize(a[y0:y0 + ch, x0:x0 + cw], OUT, interpolation=interp)


def read_depth_png(path: str):
    """TartanGround: float32 als RGBA-PNG (wie read_depth_png im Tuning)."""
    a = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if a is None or a.ndim != 3 or a.shape[2] != 4:
        return None
    return np.ascontiguousarray(a).view("<f4")[..., 0].copy()


def intrinsics() -> tuple[float, float, float, float]:
    cw, ch = CROP
    s = OUT[0] / cw
    fx = 320.0 * s
    # Pixelmitten wie cv2.resize: x_dst = (x_src + 0,5)·s − 0,5, Hauptpunkt der Quelle 319,5 (640 px)
    cx = (319.5 - (640 - cw) // 2 + 0.5) * s - 0.5
    cy = (319.5 - (640 - ch) // 2 + 0.5) * s - 0.5
    return fx, fx, cx, cy


def find_pose(d: str, tg_root: str, meta_root: str | None):
    """Pfad zu pose_lcam_front.txt einer Trajektorie oder None (Trajektorienordner, dann meta-Ordner)."""
    p = os.path.join(d, "pose_lcam_front.txt")
    if os.path.exists(p):
        return p
    if meta_root:
        m = os.path.join(os.path.expanduser(meta_root), os.path.relpath(d, tg_root))
        p = os.path.join(m, "pose_lcam_front.txt")
        if os.path.exists(p):
            return p
        hits = sorted(glob.glob(os.path.join(m, "**", "pose_lcam_front.txt"), recursive=True))
        if hits:
            return hits[0]
    return None


def find_imu(d: str, tg_root: str, meta_root: str | None, explicit: str | None = None):
    """[V1.4] Ordner imu/ oder imu.zip einer Trajektorie oder None."""
    rel = os.path.relpath(d, tg_root)
    roots = [d, os.path.join(tg_root, "_zip", rel)]
    if meta_root:
        roots.append(os.path.join(os.path.expanduser(meta_root), rel))
    cands = [os.path.expanduser(explicit)] if explicit else []
    for r in roots:
        cands += [os.path.join(r, "imu"), os.path.join(r, "imu.zip")]
    for c in cands:
        if os.path.isdir(c) and os.path.exists(os.path.join(c, "gyro.npy")) or c.endswith(".zip") and os.path.isfile(c):
            return c
    return None


def read_imu(src: str) -> dict:
    """[V1.4] gyro, acc, imu_time, cam_time, ori_global, pos_global aus Ordner oder Zip."""
    import io
    import zipfile
    names = ("gyro", "acc", "imu_time", "cam_time", "ori_global", "pos_global")
    if os.path.isdir(src):
        return {n: np.load(os.path.join(src, n + ".npy")) for n in names}
    with zipfile.ZipFile(src) as z:
        idx = {os.path.basename(m): m for m in z.namelist()}
        return {n: np.load(io.BytesIO(z.read(idx[n + ".npy"]))) for n in names}


def ned_to_opt(v: np.ndarray) -> np.ndarray:
    """Vektoren NED-Körper (x vor, y rechts, z unten) → optisch (x rechts, y unten, z vor)."""
    return np.stack([v[:, 1], v[:, 2], v[:, 0]], 1)


def write_imu(out: str, src: str, frames: list, pose_lines: dict) -> None:
    """[V1.4] imu.npz schreiben und gegen die Kamerapose prüfen."""
    m = read_imu(src)
    t, ct = m["imu_time"].astype(np.float64), m["cam_time"].astype(np.float64)
    fr = [k for k in frames if k < len(ct)]
    np.savez(os.path.join(out, "imu.npz"), t=t, gyro=ned_to_opt(m["gyro"]), acc=ned_to_opt(m["acc"]),
             frame_id=np.array(fr, np.int64), frame_t=ct[fr])
    rate = 1.0 / float(np.median(np.diff(t)))
    msg = f"   IMU: {src}, {len(t)} Werte, {rate:.0f} Hz, {len(fr)} Bilder mit Zeit"
    if pose_lines:
        from slam.geometry import quat_to_R
        dp, dy = [], []
        for k in fr:
            if k not in pose_lines:
                continue
            j = int(np.argmin(np.abs(t - ct[k])))
            row = [float(v) for v in pose_lines[k][:7]]
            R = quat_to_R(*row[3:7])
            dp.append(np.linalg.norm(np.array(row[:3]) - m["pos_global"][j]))
            yaw_c = np.arctan2(R[1, 0], R[0, 0])
            dy.append(abs((yaw_c - m["ori_global"][j, 2] + np.pi) % (2 * np.pi) - np.pi))
        if dp:
            msg += (f"; gegen pose_lcam_front: Ort max {max(dp):.3f} m, Gier max {np.degrees(max(dy)):.2f}°"
                    + ("" if max(dy) < np.radians(1) else "  ACHTUNG: Körper ≠ Kamera, Achsen prüfen"))
    print(msg)


def step_stats(pose_path: str, frames: list) -> tuple:
    """Median Schritt (m) und Drehung (°) zwischen aufeinanderfolgenden vorhandenen Bildern."""
    from slam.geometry import ned_pose_to_T, rot_angle_deg
    rows = [ln.split() for ln in open(pose_path, encoding="utf-8") if ln.strip() and not ln.startswith("#")]
    Ts = [ned_pose_to_T(rows[k]) for k in sorted(frames) if k < len(rows)]
    if len(Ts) < 2:
        return None, None
    st = [np.linalg.norm(b[:3, 3] - a[:3, 3]) for a, b in zip(Ts, Ts[1:])]
    rt = [rot_angle_deg(a[:3, :3].T @ b[:3, :3]) for a, b in zip(Ts, Ts[1:])]
    return float(np.median(st)), float(np.median(rt))


def cmd_list(a) -> None:
    rows = trajectories(a.tg_root)
    if a.env:
        rows = [r for r in rows if a.env.lower() in r[0].lower()]
    if not rows:
        sys.exit(f"keine Trajektorien unter {a.tg_root}")
    for env, d, hold in rows:
        n = len(frame_index(os.path.join(d, CAMS[0])))
        pp = find_pose(d, a.tg_root, a.meta_root)
        pose = "ohne Posen" if pp is None else ("Posen" if pp.startswith(d) else "Posen (meta)")
        step = ""
        if pp is not None:
            s_m, r_deg = step_stats(pp, list(frame_index(os.path.join(d, CAMS[0]))))
            if s_m is not None:
                step = f"  Schritt {s_m:4.2f} m / {r_deg:4.1f}°"
        print(f"   {'H' if hold else 'T'}  {os.path.relpath(d, a.tg_root):<50} {n:>5} Bilder  {pose}{step}")
    envs_h = {e for e, _, h in rows if h}
    print(f"H = Holdout (Netz hat die Umgebung nie gesehen), T = Training (Stereo dort geschönt). "
          f"Holdout: {sum(h for _, _, h in rows)} Trajektorien aus {len(envs_h)} Umgebungen"
          f"{'' if a.env else ' (v54-Training: 18 aus 9)'}")
    if not any(find_pose(d, a.tg_root, a.meta_root) for _, d, _ in rows):
        print(f"Keine Posen gefunden – meta laden (src_dev/ai/tartanground_fetch.py meta) oder --meta-root setzen "
              f"(jetzt {a.meta_root})")


def cmd_export(a) -> None:
    d = os.path.join(a.tg_root, a.traj)
    if not all(os.path.isdir(os.path.join(d, c)) for c in CAMS):
        sys.exit(f"Trajektorie unvollständig oder fehlt: {d} (braucht {', '.join(CAMS)})")
    L, R, D = (frame_index(os.path.join(d, c)) for c in CAMS)
    keys = sorted(set(L) & set(R) & (set(D) if not a.no_gt else set(L)))
    gap = int(np.median(np.diff(keys))) if len(keys) > 1 else 1      # [V1.2] ausgedünnt: Abstand der Bildnummern
    fps = a.fps / (gap * a.stride)
    sel = keys[a.start:a.start + a.count * a.stride:a.stride]
    if not sel:
        sys.exit(f"keine Bilder ab {a.start} (Trajektorie hat {len(keys)})")
    out = os.path.expanduser(a.out)
    for sub in ("left", "right") + (() if a.no_gt else ("gt_disp",)):
        os.makedirs(os.path.join(out, sub), exist_ok=True)
    fx, fy, cx, cy = intrinsics()
    fB = fx * BASE_M

    pose_lines = {}
    pp = find_pose(d, a.tg_root, a.meta_root)
    if pp:
        print(f"   Posen: {pp}")
        rows = [ln.split() for ln in open(pp, encoding="utf-8") if ln.strip() and not ln.startswith("#")]
        if max(L) >= len(rows):
            print(f"   Achtung: Bildnummern bis {max(L)}, aber nur {len(rows)} Posen – Zuordnung Zeile k = Bild k unsicher")
        elif gap > 1:
            print(f"   {len(rows)} Posen, {len(L)} Bilder: ausgedünnt auf jedes {gap}. Bild (Bildnummer = Zeile der Posen)")
        pose_lines = {k: rows[k] for k in sel if k < len(rows)}
    else:
        print(f"   pose_lcam_front.txt weder in {d} noch unter --meta-root {a.meta_root}: "
              "Export ohne Posen (kein Vergleich der Bahn mit GT)")

    done = []
    for k in sel:
        l, r = cv2.imread(L[k], cv2.IMREAD_COLOR), cv2.imread(R[k], cv2.IMREAD_COLOR)
        if l is None or r is None:
            continue
        gl = cv2.cvtColor(crop(l, cv2.INTER_LINEAR), cv2.COLOR_BGR2GRAY)     # wie Training: erst skalieren
        gr = cv2.cvtColor(crop(r, cv2.INTER_LINEAR), cv2.COLOR_BGR2GRAY)
        cv2.imwrite(os.path.join(out, "left", stem(k) + ".png"), gl)
        cv2.imwrite(os.path.join(out, "right", stem(k) + ".png"), gr)
        if not a.no_gt:
            z = read_depth_png(D[k])
            if z is not None:
                z = crop(z, cv2.INTER_NEAREST)
                disp = np.where(z > 1e-4, fB / np.maximum(z, 1e-4), 0).astype(np.float16)
                np.save(os.path.join(out, "gt_disp", stem(k) + ".npy"), disp)
        done.append(k)
    if pose_lines:
        with open(os.path.join(out, "poses.txt"), "w", encoding="utf-8") as f:
            f.write("# kennung tx ty tz qx qy qz qw (pose_lcam_front.txt, NED)\n")
            for k in done:
                if k in pose_lines:
                    f.write(f"{k} " + " ".join(pose_lines[k][:7]) + "\n")
    env = a.traj.split("/")[0]
    hold = any(e == env and h for e, _, h in trajectories(a.tg_root))
    write_meta(out, done, fx, fy, cx, cy, fB, fps, source="TartanGround (CMU AirLab, CC-BY-4.0)",
               traj=a.traj, stride=a.stride, crop=list(CROP), baseline_m=BASE_M, holdout=hold)
    imu_src = None if a.no_imu else find_imu(d, a.tg_root, a.meta_root, a.imu_zip)      # [V1.4]
    if imu_src:
        write_imu(out, imu_src, done, pose_lines)
    elif not a.no_imu:
        print("   keine IMU gefunden (imu/ oder imu.zip) – Export ohne IMU")
    print(f"   {len(done)} Paare von {a.traj} ({'Holdout' if hold else 'Training'}, Bilder {done[0]}–{done[-1]}, "
          f"{fps:g} Hz) → {out}")


def cmd_imu(a) -> None:
    """[V1.4] imu.npz für einen vorhandenen Replay-Ordner (Bildnummern aus meta.json)."""
    import json
    out = os.path.expanduser(a.out)
    meta = json.load(open(os.path.join(out, "meta.json"), encoding="utf-8"))
    traj = a.traj or meta.get("traj")
    d = os.path.join(a.tg_root, traj)
    src = find_imu(d, a.tg_root, a.meta_root, a.imu_zip)
    if not src:
        sys.exit(f"keine IMU für {traj} (imu/ oder imu.zip unter {d}, {a.tg_root}/_zip/{traj} oder --meta-root; "
                 "sonst --imu-zip)")
    pose_lines = {}
    pp = find_pose(d, a.tg_root, a.meta_root)
    if pp:
        rows = [ln.split() for ln in open(pp, encoding="utf-8") if ln.strip() and not ln.startswith("#")]
        pose_lines = {k: rows[k] for k in meta["frames"] if k < len(rows)}
    write_imu(out, src, meta["frames"], pose_lines)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("cmd", choices=("list", "export", "imu"))
    ap.add_argument("--tg-root", default="/mnt/h/datasets/TartanGround")
    ap.add_argument("--meta-root", default="~/datasets/TartanGround",
                    help="Ordner des meta-Downloads (tartanground_fetch.py meta --root)")
    ap.add_argument("--env", help="list: nur Umgebungen, deren Name dies enthält")
    ap.add_argument("--traj", help="export: Pfad relativ zu --tg-root, z. B. Hospital/Data_omni/P0000")
    ap.add_argument("--out", help="export: Replay-Ordner")
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--count", type=int, default=600)
    ap.add_argument("--stride", type=int, default=1, help="jede n-te Aufnahme (TartanGround: 10 Hz)")
    ap.add_argument("--fps", type=float, default=10.0, help="Aufnahmerate der Quelle")
    ap.add_argument("--no-gt", action="store_true", help="ohne GT-Disparität (nur Backend hef)")
    ap.add_argument("--imu-zip", help="export: imu.zip oder imu/-Ordner, falls nicht automatisch gefunden")
    ap.add_argument("--no-imu", action="store_true", help="export: ohne IMU")
    a = ap.parse_args()
    if a.cmd == "list":
        cmd_list(a)
    elif a.cmd == "imu":
        if not a.out:
            sys.exit("imu braucht --out (vorhandener Replay-Ordner)")
        cmd_imu(a)
    else:
        if not a.traj or not a.out:
            sys.exit("export braucht --traj und --out")
        cmd_export(a)


if __name__ == "__main__":
    main()
