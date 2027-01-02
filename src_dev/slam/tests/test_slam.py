# slam/tests/test_slam.py
# Version 1.1 (02.01.2027) – Tests der SLAM-Kette mit der synthetischen Szene (synth.py).
# V1.1: Gyro (imu.py, tg_export IMU, VO mit Gyro, Variante imu).
#     cd src_dev && python -m pytest slam/tests -q

import math
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
from slam import synth  # noqa: E402
from slam.core import SlamCore  # noqa: E402
from slam.geometry import R_to_quat, ned_pose_to_T, quat_to_R, trajectory_errors  # noqa: E402
from slam.mapper import Mapper, class_names  # noqa: E402
from slam.replay import Replay  # noqa: E402
from slam.shm_layout import MAX_DET, PERCEP_SIZE, PercepView  # noqa: E402

N_FRAMES = 30


@pytest.fixture(scope="module")
def replay(tmp_path_factory):
    d = tmp_path_factory.mktemp("synth")
    synth.make(str(d), frames=N_FRAMES, height=0.6, base=0.25)
    return Replay(str(d))


def test_quaternion_roundtrip():
    rng = np.random.default_rng(1)
    for _ in range(20):
        q = rng.normal(size=4)
        q /= np.linalg.norm(q)
        R = quat_to_R(*q)
        q2 = np.array(R_to_quat(R))
        assert np.allclose(R, quat_to_R(*q2), atol=1e-9)


def test_ned_forward_is_optical_z():
    """TartanAir-Pose: Kamera fährt in NED-x vorwärts → optisch +z."""
    T0 = ned_pose_to_T([0, 0, 0, 0, 0, 0, 1])
    T1 = ned_pose_to_T([1, 0, 0, 0, 0, 0, 1])
    rel = np.linalg.inv(T0) @ T1
    assert np.allclose(rel[:3, 3], [0, 0, 1], atol=1e-9)


def test_replay_poses_and_intrinsics(replay):
    assert len(replay.frames) == N_FRAMES and replay.has_gt_disp() and replay.has_poses()
    assert abs(replay.fx - 360.56) < 0.01 and replay.cx == 319.5 and replay.cy == 239.5
    T = replay.gt_rel(replay.frames[5])
    assert T[2, 3] > 0.3 and abs(T[0, 3]) < 0.01            # erst geradeaus (optisch +z)


def test_tg_export_intrinsics():
    from slam.tg_export import intrinsics
    fx, fy, cx, cy = intrinsics()
    assert abs(fx - 360.56) < 0.01 and abs(cx - 319.5) < 1e-6 and abs(cy - 239.5) < 1e-6


def test_vo_and_map_on_synthetic_scene(replay):
    core = SlamCore(replay.fx, replay.fy, replay.cx, replay.cy, replay.fB)
    for i, fid in enumerate(replay.frames):
        img, _ = replay.load_pair(fid)
        core.step(fid, img, replay.gt_disp(fid), None, None, i / replay.fps, replay.gt_rel(fid))
    s = core.summary()
    e = s["errors"]
    assert s["lost"] == 0
    assert e["ate_m"] < 0.08 and e["drift_pct"] < 4.0, e
    g = s["ground"]
    assert g["ok"] and abs(g["height_m"] - 0.6) < 0.03 and abs(g["pitch_deg"]) < 1.5
    # belegte Zellen liegen an Wänden oder Kisten
    m = core.mapper.bb.map
    ii, jj = np.nonzero(m.states() == 2)
    assert len(ii) > 50
    xs, ys = m.ox + (jj + 0.5) * m.res, m.oy + (ii + 0.5) * m.res
    x0, x1, y0, y1, _, _ = synth.ROOM
    d = np.minimum.reduce([np.abs(xs - x0), np.abs(xs - x1), np.abs(ys - y0), np.abs(ys - y1)])
    for bx0, bx1, by0, by1, _, _ in synth.BOXES:
        dx = np.maximum.reduce([bx0 - xs, np.zeros_like(xs), xs - bx1])
        dy = np.maximum.reduce([by0 - ys, np.zeros_like(ys), ys - by1])
        d = np.minimum(d, np.hypot(dx, dy))
    assert (d < 0.2).mean() > 0.95
    # Blackboard: Pose und Grenzen gesetzt
    bb = core.mapper.bb
    assert bb.pose.x > 1.0 and bb.frontiers


def test_detection_lands_on_object(replay):
    """Box auf die rechte Kiste (x 4,2–5,0, y −2,2…−1,4, 0,5 hoch) im ersten Bild → Track an deren Front."""
    names = class_names()
    k = names.index("kühlschrank") if "kühlschrank" in names else 0
    mp = Mapper(replay.fx, replay.fy, replay.cx, replay.cy, replay.fB)
    disp = replay.gt_disp(replay.frames[0])
    # Kistenmitte vorn (4,2 | −1,8 | 0,25) aus Kamera (0 | 0 | 0,6), Blick +x: u = cx + fx·1,8/4,2
    u = replay.cx + replay.fx * 1.8 / 4.2
    v = replay.cy + replay.fy * 0.35 / 4.2
    dets = np.array([[u - 12, v - 12, u + 12, v + 12, 0.9, k]], np.float32)
    mp.update(np.eye(4), disp, None, dets, 0.0)
    objs = list(mp.bb.objects.values())
    assert len(objs) == 1
    o = objs[0]
    assert abs(o.x - 4.2) < 0.2 and abs(o.y + 1.8) < 0.2, (o.x, o.y)
    assert mp.bb.detections[0].box is not None


def test_percep_view_roundtrip():
    buf = bytearray(PERCEP_SIZE)
    pv = PercepView(memoryview(buf))
    img = np.arange(480 * 640, dtype=np.uint32).reshape(480, 640).astype(np.uint8)
    disp = np.full((480, 640), 12.5, np.float16)
    seg = np.ones((120, 160), np.uint8)
    dets = np.array([[1, 2, 3, 4, 0.5, 7]] * 70, np.float32)
    pv.write(123, 456, img, disp, seg, dets, 2, 789)
    r = pv.read()
    assert r["kennung"] == 123 and r["t_ns"] == 456 and r["backend"] == 2 and r["infer_us"] == 789
    assert np.array_equal(r["img"], img) and np.allclose(r["disp"], 12.5) and (r["seg"] == 1).all()
    assert len(r["dets"]) == MAX_DET
    pv.write(124, 0, img, disp, None, None, 1, 0)
    r = pv.read()
    assert r["seg"] is None and len(r["dets"]) == 0 and r["seq"] % 2 == 0


def test_trajectory_errors_zero_for_identical():
    Ts = []
    for k in range(10):
        T = np.eye(4)
        T[2, 3] = 0.1 * k
        c, s = math.cos(0.05 * k), math.sin(0.05 * k)
        T[:3, :3] = [[c, 0, s], [0, 1, 0], [-s, 0, c]]
        Ts.append(T)
    e = trajectory_errors(Ts, Ts)
    assert e["ate_m"] == 0 and e["drift_pct"] == 0 and e["rot_end_deg"] == 0


def test_ai_worker_hef_postprocess(monkeypatch):
    """HEFBackend ohne Hailo: Pipeline-Attrappe mit den Ausgabeformen von V5.4A (disp_full, seg, 3 Köpfe)."""
    pytest.importorskip("posix_ipc")
    import types
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "ai"))
    import ai_worker

    class Pipe:
        def __init__(self, *a, **k): pass
        def __enter__(self): return self
        def __exit__(self, *a): return False

        def run(self, l, r):
            out = {"geo/hexapod_v5_geometry/disp_full": np.full((1, 480, 640, 1), 20.0, np.float32),
                   "geo/hexapod_v5_geometry/disp_s4": np.full((1, 120, 160, 1), 5.0, np.float32)}
            seg = np.zeros((1, 120, 160, 6), np.float32)
            seg[..., 2] = 1.0                                      # überall WALL
            out["det/hexapod_v5_detection/seg"] = seg
            for H_, st in ((60, 8), (30, 16), (15, 32)):
                a = np.full((1, H_, H_ * 4 // 3, 46), -10.0, np.float32)
                if st == 16:                                       # ein Objekt Klasse 5 in Zelle (10, 20)
                    a[0, 10, 20, :4] = [0.5, 0.5, 1.0, 1.0]
                    a[0, 10, 20, 4] = 5.0
                    a[0, 10, 20, 5 + 5] = 5.0
                out[f"det/hexapod_v5_detection/yolo_s{st}"] = a
            return out, {}

    fake = types.SimpleNamespace(HEF=lambda p: p, VDevice=lambda p: types.SimpleNamespace(release=lambda: None),
                                 make_vdevice_params=lambda m: None, Pipeline3HEF=Pipe,
                                 HEF_NAMES={"backbone": "b", "geometry": "g", "detection": "d"}, INPUT_TABLES={})
    monkeypatch.setitem(sys.modules, "benchmark_hailo_V6", fake)
    be = ai_worker.HEFBackend("/tmp", conf=0.3)
    assert set(fake.INPUT_TABLES) == {"geo", "det"}                       # Zuordnung geladen (hier feste Tabelle)
    img = np.zeros((480, 640), np.uint8)
    disp, seg, dets = be.run(img, img, 0)
    assert disp.shape == (480, 640) and np.allclose(disp, 20.0)
    assert seg.shape == (120, 160) and (seg == 2).all()
    assert dets is not None and len(dets) == 1 and int(dets[0, 5]) == 5
    cx, cy = (dets[0, 0] + dets[0, 2]) / 2, (dets[0, 1] + dets[0, 3]) / 2
    assert abs(cx - (20 + 0.5) * 16) < 1 and abs(cy - (10 + 0.5) * 16) < 1
    be.close()


def test_session_compare_runs_and_maps(replay):
    """Vergleich: Perzeption (GT + Rauschen), GT-Tiefe + VO, Referenz über denselben Strom."""
    from slam.core import Session, compare_maps
    rng = np.random.default_rng(3)
    ses = Session(replay.fx, replay.fy, replay.cx, replay.cy, replay.fB, ("real", "gt", "ref"), {"fps": 10},
                  snap_every=10)
    for i, fid in enumerate(replay.frames):
        img, _ = replay.load_pair(fid)
        g = replay.gt_disp(fid)
        d = g + rng.normal(0, 0.43, g.shape).astype(np.float32)
        ses.step(fid, img, i / 10, replay.gt_rel(fid), real=(d, None, None), gt_disp=g)
    data = ses.finish()
    assert [r["name"] for r in data["runs"]] == ["real", "gt", "ref"]
    assert all(len(r["frames"]) == N_FRAMES for r in data["runs"])
    assert "errors" not in data["runs"][2]["summary"]                 # Referenz hat die GT-Pose
    assert data["compare"]["gt"]["gefunden_pct"] > 90 and data["compare"]["real"]["gefunden_pct"] > 80
    assert data["compare"]["gt"]["uebersehen_m2"] < 0.1
    assert 0.2 < data["depth_summary"]["epe_mean"] < 0.5 and len(data["snaps"]) == N_FRAMES // 10
    assert data["snaps"][0]["err"].startswith("data:image/jpeg;base64,")
    st = np.zeros((20, 20), np.int8)
    st[5, 5:15] = 2
    st[8:12, 5:15] = 1
    m = compare_maps(st, st, 0.1)
    assert m["gefunden_pct"] == 100 and m["phantom_m2"] == 0 and m["frei_iou_pct"] == 100
    sh = np.roll(st, 3, axis=0)                                      # 30 cm daneben
    m = compare_maps(sh, st, 0.1)
    assert m["gefunden_pct"] == 0 and m["phantom_m2"] > 0


def test_viewer_html_written(tmp_path, replay):
    from slam.run_offline import run
    out = tmp_path / "v.html"
    s = run(replay.root, count=12, quiet=True, compare=True, noise=0.43, out=str(out))
    html = out.read_text(encoding="utf-8")
    assert html.startswith("<!doctype html>") and "/*__SLAM_DATA__*/" not in html and '"runs":' in html
    assert set(s["runs"]) == {"real", "imu", "gt", "ref"}


def test_gyro_integration_matches_gt_rotation(replay):
    """Idealer Gyro aus synth.py, integriert zwischen zwei Bildern = GT-Drehung zwischen den Bildern."""
    from slam.geometry import inv_T, rot_angle_deg
    from slam.imu import ReplayGyro
    g = ReplayGyro(replay, "keine")
    worst = 0.0
    for a, b in zip(replay.frames, replay.frames[1:]):
        if a == replay.frames[0]:
            g.step(a)
        R = g.step(b)
        Rgt = (inv_T(replay.gt_rel(a)) @ replay.gt_rel(b))[:3, :3]
        worst = max(worst, rot_angle_deg(R.T @ Rgt))
    assert worst < 0.01


def test_gyro_noise_model_small():
    """ICM-20948-Modell: nach 1 s Integration in Ruhe höchstens einige Zehntel Grad."""
    from slam.imu import ImuNoise, integrate
    from slam.geometry import rot_angle_deg
    t = np.arange(0, 1.0, 0.01)
    w = ImuNoise(seed=1).apply(t, np.zeros((len(t), 3)))
    assert rot_angle_deg(integrate(t, w, 0.0, 1.0)) < 0.5


def test_tg_imu_export_axes(tmp_path):
    """TartanGround NED: Linksdrehung = −z (unten) → optisch −y; imu.npz mit Bildzeiten."""
    from slam.tg_export import write_imu
    src = tmp_path / "imu"
    src.mkdir()
    n = 200
    t = np.arange(n) * 0.01
    gyro = np.zeros((n, 3)); gyro[:, 2] = -0.5
    acc = np.zeros((n, 3)); acc[:, 0] = 1.0; acc[:, 2] = -9.8
    for k, v in dict(gyro=gyro, acc=acc, imu_time=t, cam_time=np.arange(20) * 0.1,
                     ori_global=np.zeros((n, 3)), pos_global=np.zeros((n, 3))).items():
        np.save(src / f"{k}.npy", v)
    write_imu(str(tmp_path), str(src), [0, 3, 6, 9], {})
    z = np.load(tmp_path / "imu.npz")
    assert np.allclose(z["gyro"][0], [0, -0.5, 0]) and np.allclose(z["acc"][0], [0, -9.8, 1.0])
    assert list(z["frame_id"]) == [0, 3, 6, 9] and np.allclose(z["frame_t"], [0, 0.3, 0.6, 0.9])


def test_vo_lost_turns_with_gyro(replay):
    """Verloren (kein Merkmal): Ort bleibt, Drehung folgt dem Gyro."""
    from slam.imu import so3_exp
    from slam.geometry import rot_angle_deg
    from slam.stereo_vo import StereoVO
    vo = StereoVO(360.6, 360.6, 319.5, 239.5, 90.0)
    blank, disp = np.zeros((480, 640), np.uint8), np.zeros((480, 640), np.float32)
    assert not vo.process(blank, disp).ok                        # erstes Bild leer: kein Absturz
    img, _ = replay.load_pair(replay.frames[0])
    assert vo.process(img, replay.gt_disp(replay.frames[0])).ok  # Keyframe
    Rg = so3_exp(np.array([0, -np.radians(5), 0]))
    for _ in range(4):
        r = vo.process(blank, disp, Rg)
    assert not r.ok and abs(rot_angle_deg(r.T[:3, :3]) - 20) < 1e-6 and np.allclose(r.T[:3, 3], 0)
