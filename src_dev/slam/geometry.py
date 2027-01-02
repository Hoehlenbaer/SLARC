# slam/geometry.py
# Version 1.0 (02.01.2027) – Posen, Achsenkonventionen, Fehlermaße.  # PORTABLE
#
# Rahmen (alle rechtshändig, 4 × 4 homogen, T_a_b bildet Punkte aus b nach a ab):
#   optisch  Kamera: x rechts, y unten, z vorn (OpenCV, Stereo, PnP)
#   welt     X vorn (Blickrichtung beim Start), Y links, Z oben (REP-103, wie Körper-Frame in
#            Hardware_Interfaces.md), Ursprung auf dem Boden unter der Kamera beim Start
#   ned      TartanAir/TartanGround-Posen: x vorn, y rechts, z unten (Kamera-Körper im NED-Welt-Frame)
# Nur numpy, kein scipy (auf dem Pi nicht vorausgesetzt).

from __future__ import annotations

import math

import numpy as np

# Körper in NED-Konvention (x vorn, y rechts, z unten) → optisch: x_o = y_b, y_o = z_b, z_o = x_b
R_NEDBODY_OPT = np.array([[0.0, 0.0, 1.0],
                          [1.0, 0.0, 0.0],
                          [0.0, 1.0, 0.0]])


def make_T(R: np.ndarray, t) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = np.asarray(t, float).reshape(3)
    return T


def inv_T(T: np.ndarray) -> np.ndarray:
    R, t = T[:3, :3], T[:3, 3]
    return make_T(R.T, -R.T @ t)


def quat_to_R(qx: float, qy: float, qz: float, qw: float) -> np.ndarray:
    n = math.sqrt(qx * qx + qy * qy + qz * qz + qw * qw)
    x, y, z, w = qx / n, qy / n, qz / n, qw / n
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def R_to_quat(R: np.ndarray) -> tuple[float, float, float, float]:
    """(qx, qy, qz, qw), robust über die größte Diagonale."""
    m = R
    tr = m[0, 0] + m[1, 1] + m[2, 2]
    if tr > 0:
        s = math.sqrt(tr + 1.0) * 2
        return ((m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s, 0.25 * s)
    i = int(np.argmax([m[0, 0], m[1, 1], m[2, 2]]))
    if i == 0:
        s = math.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2
        return (0.25 * s, (m[0, 1] + m[1, 0]) / s, (m[0, 2] + m[2, 0]) / s, (m[2, 1] - m[1, 2]) / s)
    if i == 1:
        s = math.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 2
        return ((m[0, 1] + m[1, 0]) / s, 0.25 * s, (m[1, 2] + m[2, 1]) / s, (m[0, 2] - m[2, 0]) / s)
    s = math.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]) * 2
    return ((m[0, 2] + m[2, 0]) / s, (m[1, 2] + m[2, 1]) / s, 0.25 * s, (m[1, 0] - m[0, 1]) / s)


def ned_pose_to_T(row) -> np.ndarray:
    """Zeile 'tx ty tz qx qy qz qw' (TartanAir) → T_nedwelt_opt (optischer Kamera-Frame)."""
    tx, ty, tz, qx, qy, qz, qw = [float(v) for v in row[:7]]
    T = make_T(quat_to_R(qx, qy, qz, qw), (tx, ty, tz))
    return T @ make_T(R_NEDBODY_OPT, (0, 0, 0))


def relative_to_first(Ts: list) -> list:
    """Posen relativ zur ersten: T_c0_ci."""
    T0i = inv_T(Ts[0])
    return [T0i @ T for T in Ts]


def rot_angle_deg(R: np.ndarray) -> float:
    c = (np.trace(R) - 1.0) / 2.0
    return math.degrees(math.acos(max(-1.0, min(1.0, c))))


def yaw_of_world(T_w: np.ndarray) -> float:
    """Gierwinkel im Welt-Frame (Z oben) aus der Blickrichtung (optische z-Achse)."""
    f = T_w[:3, 2]
    return math.atan2(f[1], f[0])


def align_rigid(A: np.ndarray, B: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """R, t mit min Σ|R·A + t − B|² (Kabsch/Umeyama ohne Maßstab). A, B: N × 3."""
    ma, mb = A.mean(0), B.mean(0)
    H = (A - ma).T @ (B - mb)
    U, _, Vt = np.linalg.svd(H)
    D = np.eye(3)
    D[2, 2] = np.sign(np.linalg.det(Vt.T @ U.T))
    R = Vt.T @ D @ U.T
    return R, mb - R @ ma


def trajectory_errors(est: list, gt: list) -> dict:
    """Fehlermaße zweier gleich langer Posenlisten im selben Frame (T_c0_ci).
    ate_m: RMS der Positionsfehler ohne Ausrichtung (beide starten bei der Identität)
    ate_aligned_m: nach starrer Ausrichtung (zeigt die Form der Bahn, ohne Startfehler)
    drift_pct: Endfehler / gefahrene Strecke (GT)
    rpe_trans_pct / rpe_rot_deg_m: mittlerer Fehler je Schritt bezogen auf die Schrittlänge"""
    n = min(len(est), len(gt))
    if n < 2:
        return {"n": n}
    P = np.array([T[:3, 3] for T in est[:n]])
    G = np.array([T[:3, 3] for T in gt[:n]])
    err = np.linalg.norm(P - G, axis=1)
    R, t = align_rigid(P, G)
    err_al = np.linalg.norm((P @ R.T + t) - G, axis=1)
    steps = np.linalg.norm(np.diff(G, axis=0), axis=1)
    length = float(steps.sum())
    tr_e, rot_e = [], []
    for i in range(n - 1):
        dg = inv_T(gt[i]) @ gt[i + 1]
        de = inv_T(est[i]) @ est[i + 1]
        e = inv_T(dg) @ de
        tr_e.append(np.linalg.norm(e[:3, 3]))
        rot_e.append(rot_angle_deg(e[:3, :3]))
    yaw_end = rot_angle_deg(est[n - 1][:3, :3].T @ gt[n - 1][:3, :3])
    return {
        "n": n, "length_m": round(length, 2),
        "ate_m": round(float(np.sqrt((err ** 2).mean())), 3),
        "ate_aligned_m": round(float(np.sqrt((err_al ** 2).mean())), 3),
        "end_err_m": round(float(err[-1]), 3),
        "drift_pct": round(float(err[-1] / length * 100), 2) if length > 0 else None,
        "rpe_trans_pct": round(float(np.sum(tr_e) / length * 100), 2) if length > 0 else None,
        "rpe_rot_deg_m": round(float(np.sum(rot_e) / length), 3) if length > 0 else None,
        "rot_end_deg": round(yaw_end, 2),
        "max_err_m": round(float(err.max()), 3),
    }
