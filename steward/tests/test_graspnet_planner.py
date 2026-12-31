"""Unit and mock-HTTP integration tests for Steward's GraspNet 6-DoF pipeline."""
from __future__ import annotations

import io
import json
import math
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from steward.ego.graspnet_planner import (
    EmbodimentSpec,
    R_ST_FROM_CV,
    GraspCandidate,
    canonicalize_grasp_pose,
    check_gripper_collision,
    extract_background_cloud,
    grasp_rot_diff_deg,
    is_truly_hollow,
    level_approach_rotation,
    plan_6dof_grasps,
    plan_collision_free_waypoints,
    propose_geometric_grasps,
    slerp_rot,
    steward_cam_pose_to_opencv_T,
    unproject_depth_to_clouds,
    world_pts_to_opencv,
)
from steward.ego.universal_runtime import DirectRobotLink, UniversalEgoRuntime
from steward.math3d import matrix_from_quat


def _rot_z(rad: float) -> np.ndarray:
    c, s = math.cos(rad), math.sin(rad)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)


def _tool_down(yaw: float = 0.0) -> np.ndarray:
    R0 = np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, -1.0]], dtype=np.float64)
    return _rot_z(yaw) @ R0


def test_camera_unprojection_roundtrip_matches_steward_convention():
    assert np.isclose(np.linalg.det(R_ST_FROM_CV), 1.0, atol=1e-12)
    assert np.allclose(R_ST_FROM_CV @ R_ST_FROM_CV.T, np.eye(3), atol=1e-12)

    cam_pose = {"p": [1.3186, 0.0, 0.6983], "q": [0.0, -0.333168, 0.0, 0.942868]}
    fovy = 45.0
    h, w = 64, 64
    depth = np.full((h, w), 1.2, dtype=np.float64)
    depth[10:20, 30:40] = 0.85

    pts_cv, pts_base, T_bc = unproject_depth_to_clouds(depth, fovy, cam_pose)
    assert pts_cv.shape == pts_base.shape == (h * w, 3)

    # Compare directly against Steward's universal_runtime._backproject_mask formula.
    f = (h / 2.0) / math.tan(math.radians(fovy) / 2.0)
    cx, cy = (w - 1) / 2.0, (h - 1) / 2.0
    ys, xs = np.nonzero(depth > 0.0)
    dv = depth[ys, xs]
    local_st = np.stack([dv, -(xs - cx) * dv / f, -(ys - cy) * dv / f], axis=1)
    pts_ref = local_st @ matrix_from_quat(cam_pose["q"]).T + np.asarray(cam_pose["p"], dtype=float)
    assert np.allclose(pts_base, pts_ref, atol=1e-12)

    # Inverse transform world -> OpenCV must round-trip exactly.
    pts_cv_back = world_pts_to_opencv(pts_base, T_bc)
    assert np.allclose(pts_cv_back, pts_cv, atol=1e-12)

    T_check = steward_cam_pose_to_opencv_T(cam_pose)
    assert np.allclose(T_check, T_bc, atol=1e-12)


def test_canonicalize_grasp_pose_avoids_180_flip():
    R_ref = _tool_down(0.1)
    T_flipped = np.eye(4, dtype=np.float64)
    T_flipped[:3, :3] = _tool_down(0.1 + math.pi)
    T_flipped[:3, 3] = [0.5, 0.1, 0.05]

    T_canon = canonicalize_grasp_pose(T_flipped, R_ref)
    assert np.allclose(T_canon[:3, 2], T_flipped[:3, 2], atol=1e-12)
    assert grasp_rot_diff_deg(T_canon[:3, :3], R_ref, symmetric_z=False) < 1.0
    assert grasp_rot_diff_deg(T_flipped[:3, :3], R_ref, symmetric_z=False) > 170.0


def test_slerp_rot_endpoints_and_midpoint():
    Ra = _tool_down(0.0)
    Rb = _tool_down(math.pi / 2.0)
    assert np.allclose(slerp_rot(Ra, Rb, 0.0), Ra, atol=1e-12)
    assert np.allclose(slerp_rot(Ra, Rb, 1.0), Rb, atol=1e-12)
    Rm = slerp_rot(Ra, Rb, 0.5)
    assert np.allclose(Rm, _tool_down(math.pi / 4.0), atol=1e-9)


def test_check_gripper_collision_detects_finger_and_palm_hits():
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = _tool_down(0.0)
    T[:3, 3] = [0.5, 0.0, 0.05]

    # Empty background is clear.
    ok, hits, clr = check_gripper_collision(T, np.zeros((0, 3)))
    assert ok and hits == 0 and clr > 0.1

    # Point inside left finger (local [+0.04, 0.0, -0.01]).
    p_local = np.array([[0.04, 0.0, -0.01]])
    p_world = p_local @ T[:3, :3].T + T[:3, 3]
    ok, hits, clr = check_gripper_collision(T, np.repeat(p_world, 5, axis=0), width_m=0.04, max_tol_pts=2)
    assert not ok and hits == 5 and clr == 0.0

    # Far point is clear.
    far_pts = np.array([[0.9, 0.4, 0.2]])
    ok, hits, clr = check_gripper_collision(T, far_pts, width_m=0.04)
    assert ok and hits == 0 and clr > 0.05


def test_plan_6dof_grasps_filters_colliding_and_unreachable():
    # Obstacle block right inside candidate A's left finger (local +X == base +Y for _tool_down(0)).
    obs_near_a = np.array([[0.50, 0.04, 0.06], [0.50, 0.04, 0.05], [0.50, 0.04, 0.04], [0.50, 0.04, 0.07]])
    # Candidate A: highest raw score, but collides with obs_near_a.
    Ta = np.eye(4)
    Ta[:3, :3] = _tool_down(0.0)
    Ta[:3, 3] = [0.50, 0.0, 0.05]
    # Candidate B: clear, but IK marks unreachable.
    Tb = np.eye(4)
    Tb[:3, :3] = _tool_down(0.0)
    Tb[:3, 3] = [0.85, 0.40, 0.05]
    # Candidate C: clear and IK reachable.
    Tc = np.eye(4)
    Tc[:3, :3] = _tool_down(0.0)
    Tc[:3, 3] = [0.45, -0.15, 0.05]

    cands = [
        GraspCandidate(T_base_tcp=Ta, score=0.95, width_m=0.04),
        GraspCandidate(T_base_tcp=Tb, score=0.90, width_m=0.04),
        GraspCandidate(T_base_tcp=Tc, score=0.75, width_m=0.04),
    ]

    def mock_ik(chains):
        results = []
        for ch in chains:
            grasp_x = ch[1][0][3]
            reachable = grasp_x < 0.70
            results.append([
                {"reachable": reachable, "manipulability": 0.08, "joint_margin": 0.20}
                for _ in ch
            ])
        return {"results": results}

    plans, stats = plan_6dof_grasps(cands, obs_near_a, R_ref=_tool_down(0.0), ik_check_fn=mock_ik)
    assert stats["raw"] == 3
    assert stats["collision_free"] == 2
    assert stats["ik_ok"] == 1
    assert len(plans) == 1
    assert np.allclose(plans[0].T_grasp[:3, 3], Tc[:3, 3], atol=1e-9)
    assert plans[0].T_pre[2, 3] > plans[0].T_grasp[2, 3]  # backed off upward along -approach
    assert plans[0].T_lift[2, 3] > plans[0].T_grasp[2, 3]


def test_extract_background_cloud_excludes_target():
    tgt = np.array([[0.5, 0.0, 0.02], [0.51, 0.0, 0.02]])
    scene = np.array([[0.5, 0.0, 0.02], [0.505, 0.0, 0.02], [0.65, 0.2, 0.02]])
    bg = extract_background_cloud(scene, tgt, exclude_radius_m=0.015)
    assert bg.shape == (1, 3)
    assert np.allclose(bg[0], [0.65, 0.2, 0.02])


def test_collision_free_waypoint_planner_direct_gate_and_detour():
    p_start = np.array([0.40, -0.20, 0.12])
    p_goal = np.array([0.40, 0.20, 0.12])

    # 1. Empty space -> direct.
    wps_direct = plan_collision_free_waypoints(p_start, p_goal, None)
    assert len(wps_direct) == 1
    assert np.allclose(wps_direct[0], p_goal)

    # 2. Low obstacle in middle -> over-obstacle gate.
    xs = np.linspace(0.36, 0.44, 5)
    ys = np.linspace(-0.04, 0.04, 5)
    zs = np.linspace(0.0, 0.24, 5)
    gx, gy, gz = np.meshgrid(xs, ys, zs)
    low_obs = np.stack([gx.ravel(), gy.ravel(), gz.ravel()], axis=1)
    wps_gate = plan_collision_free_waypoints(p_start, p_goal, low_obs, z_ceiling_m=0.55)
    assert len(wps_gate) == 3
    assert wps_gate[0][2] > 0.28
    assert np.allclose(wps_gate[-1], p_goal)

    # 3. Tall wall exceeding ceiling -> lateral XY detour.
    zs_tall = np.linspace(0.0, 0.65, 10)
    gx, gy, gz = np.meshgrid(xs, ys, zs_tall)
    tall_obs = np.stack([gx.ravel(), gy.ravel(), gz.ravel()], axis=1)
    wps_detour = plan_collision_free_waypoints(p_start, p_goal, tall_obs, z_ceiling_m=0.45)
    assert len(wps_detour) >= 4
    assert max(abs(wp[0] - 0.40) for wp in wps_detour) >= 0.08
    assert np.allclose(wps_detour[-1], p_goal)


def test_universal_runtime_graspnet_pick_mock_http(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """End-to-end mock-HTTP check: UniversalEgoRuntime uses GraspNet + /ik + 6-DoF /command."""
    T_grasp = np.eye(4, dtype=np.float64)
    T_grasp[:3, :3] = _tool_down(0.0)
    T_grasp[:3, 3] = [0.48, 0.05, 0.02]

    # Mock GraspNet HTTP server.
    class CgnHandler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_GET(self):
            if self.path == "/health":
                body = json.dumps({"status": "ready"}).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        def do_POST(self):
            n = int(self.headers.get("Content-Length") or 0)
            _ = self.rfile.read(n)
            resp = {
                "grasps_base": [T_grasp.tolist()],
                "scores": [0.92],
                "widths_m": [0.04],
                "contact_pts_base": [T_grasp[:3, 3].tolist()],
                "latency_ms": 1.0,
            }
            body = json.dumps(resp).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    cgn_srv = HTTPServer(("127.0.0.1", 0), CgnHandler)
    cgn_port = cgn_srv.server_address[1]
    t_cgn = threading.Thread(target=cgn_srv.serve_forever, daemon=True)
    t_cgn.start()

    # Mock robot port with /tcp, /ik, /command (records commands), /clock/wait.
    state = {
        "T": np.eye(4, dtype=np.float64),
        "closed": False,
        "t": 0.0,
        "cmds": [],
        "ik_calls": 0,
    }
    state["T"][:3, :3] = _tool_down(0.0)
    state["T"][:3, 3] = [0.40, 0.0, 0.25]

    class BotHandler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def _send(self, code, data, ctype="application/json"):
            raw = data if isinstance(data, bytes) else json.dumps(data).encode()
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def _proprio(self):
            g = {"state": "closed" if state["closed"] else "open", "holding": bool(state["closed"])}
            return {
                "stamp": state["t"],
                "episode": "mock-libero",
                "joints": {
                    "lift": float(state["T"][2, 3]),
                    "reach": float(state["T"][0, 3]),
                    "wrist_yaw": 0.0,
                    "wrist_roll": 0.0,
                    "wrist_pitch": 0.0,
                },
                "gripper": g,
                "grippers": {"gripper": g},
                "tcp": state["T"].tolist(),
                "odometry": {"x": 0.0, "y": 0.0, "yaw": 0.0, "sigma": {"pos": 0.0, "yaw": 0.0}},
            }

        def do_GET(self):
            path = urlparse(self.path).path
            if path == "/identity":
                return self._send(200, {"robotId": "r1", "embodiment": "libero-mounted-panda"})
            if path == "/sensors/proprioception":
                return self._send(200, self._proprio())
            if path == "/sensors":
                p = self._proprio()
                p["cameras"] = [{"id": "agentview", "intrinsics": {"width": 32, "height": 32, "fovy": 45.0}}]
                p["imaging"] = "rgbd"
                return self._send(200, p)
            if path == "/tcp":
                return self._send(200, {"tcp": state["T"].tolist()})
            if path == "/sensors/rgbd":
                buf = io.BytesIO()
                rgb = np.full((32, 32, 3), 128, dtype=np.uint8)
                depth = np.full((32, 32), 1000, dtype=np.uint16)
                np.savez_compressed(buf, camera=np.array("agentview"), rgb=rgb, depth=depth, fovy=np.float32(45.0), header=np.array(json.dumps(self._proprio())))
                return self._send(200, buf.getvalue(), "application/octet-stream")
            return self._send(404, {"error": path})

        def do_POST(self):
            path = urlparse(self.path).path
            n = int(self.headers.get("Content-Length") or 0)
            body = json.loads(self.rfile.read(n) or b"{}")
            if path == "/command":
                state["cmds"].append(body)
                if "tcp" in body:
                    state["T"] = np.asarray(body["tcp"], dtype=float).reshape(4, 4)
                if "gripper" in body:
                    state["closed"] = body["gripper"] == "close"
                return self._send(200, {"ok": True, "t": state["t"]})
            if path == "/ik":
                state["ik_calls"] += 1
                chains = body.get("chains") or []
                return self._send(200, {
                    "results": [
                        [{"reachable": True, "manipulability": 0.08, "joint_margin": 0.25} for _ in ch]
                        for ch in chains
                    ]
                })
            if path == "/clock/wait":
                state["t"] += 0.05
                return self._send(200, {"t": state["t"]})
            if path == "/telemetry":
                return self._send(200, {"accepted": True})
            return self._send(404, {"error": path})

    bot_srv = HTTPServer(("127.0.0.1", 0), BotHandler)
    bot_port = bot_srv.server_address[1]
    t_bot = threading.Thread(target=bot_srv.serve_forever, daemon=True)
    t_bot.start()

    try:
        monkeypatch.setenv("STEWARD_GRASPNET_URL", f"http://127.0.0.1:{cgn_port}")
        rt = UniversalEgoRuntime(
            DirectRobotLink(f"http://127.0.0.1:{bot_port}"),
            body="libero-mounted-panda",
            out_dir=tmp_path / "gn_pick",
        )
        assert rt._graspnet_enabled() is True

        # Seed a tracked object and a live RGB-D frame (distant background so T_grasp is collision-free).
        from steward.ego.universal_runtime import _TrackedObject
        depth_m = np.full((32, 32), 2.5, dtype=np.float64)
        rt._last_rgbd["agentview"] = {
            "rgb": np.full((32, 32, 3), 120, dtype=np.uint8),
            "depth": depth_m,
            "fovy": 45.0,
            "header": rt._read_proprio(),
        }
        obj = _TrackedObject(
            id="e:1",
            category="bowl",
            categories={"bowl": 0.95},
            prompts=("bowl",),
            prompt_scores={"bowl": 0.95},
            center=np.array([0.48, 0.05, 0.02]),
            size=np.array([0.10, 0.10, 0.05]),
            yaw=0.0,
            top_z=0.045,
            bottom_z=-0.005,
            interior_z=0.005,
            rim_z=0.045,
            color=np.array([0.5, 0.5, 0.5]),
            confidence=0.95,
            uncertainty_m=0.005,
            points=np.array([[0.48, 0.05, 0.02], [0.50, 0.05, 0.02], [0.46, 0.05, 0.02]]),
            last_seen=rt.stamp,
            affordances=("graspable", "container"),
        )
        rt.objects["e:1"] = obj

        pred = rt.predict("pick", {"target": "e:1"})
        assert pred["feasible"] is True, f"predict failed: {pred}"
        res = rt.run(pred["id"])
        job_id = res.get("id") or res.get("jobId")
        st = rt.wait(job_id, timeout=10.0)
        assert st["state"] == "succeeded", f"pick failed: {st}"
        assert st["postcondition"]["grasp_mode"] == "graspnet_6dof"
        assert state["ik_calls"] == 1
        tcp_cmds = [c for c in state["cmds"] if "tcp" in c]
        planar_cmds = [c for c in state["cmds"] if "lift" in c or "reach" in c]
        assert len(tcp_cmds) >= 3
        assert len(planar_cmds) == 0
    finally:
        cgn_srv.shutdown()
        bot_srv.shutdown()


def test_level_approach_rotation_preserves_yaw_and_levels_tilt():
    # Mild tilt (20 deg <= 40 deg) is kept unchanged.
    a_small = math.radians(20.0)
    Rx_small = np.array([[1.0, 0.0, 0.0], [0.0, math.cos(a_small), -math.sin(a_small)], [0.0, math.sin(a_small), math.cos(a_small)]])
    R_mild = _rot_z(0.6) @ Rx_small @ _tool_down(0.0)
    assert np.allclose(level_approach_rotation(R_mild, max_tilt_deg=40.0), R_mild, atol=1e-12)

    # Steep tilt (65 deg > 40 deg) is leveled so local +Z points straight down while preserving jaw yaw.
    a_big = math.radians(65.0)
    Rx_big = np.array([[1.0, 0.0, 0.0], [0.0, math.cos(a_big), -math.sin(a_big)], [0.0, math.sin(a_big), math.cos(a_big)]])
    R_steep = _rot_z(0.5) @ Rx_big @ _tool_down(0.0)
    R_lvl = level_approach_rotation(R_steep, max_tilt_deg=40.0)
    assert np.allclose(R_lvl[:, 2], [0.0, 0.0, -1.0], atol=1e-9)
    assert np.isclose(np.linalg.det(R_lvl), 1.0, atol=1e-9)
    # Jaw opening axis (+X) stays aligned with the original horizontal projection of R_steep[:, 0].
    orig_x_xy = R_steep[:2, 0] / np.linalg.norm(R_steep[:2, 0])
    assert float(np.dot(R_lvl[:2, 0], orig_x_xy)) > 0.9


def test_plan_6dof_grasps_ik_retry_recovers_constrained_pose():
    Tg = np.eye(4, dtype=np.float64)
    Tg[:3, :3] = _tool_down(0.0)
    Tg[:3, 3] = [0.60, 0.0, 0.10]
    cands = [GraspCandidate(T_base_tcp=Tg, score=0.80, width_m=0.04)]

    # Reject any pre-grasp backed off more than 0.07m above Tg; accept 0.05m retry.
    calls = []

    def constrained_ik(chains, **kwargs):
        calls.append(kwargs)
        results = []
        for ch in chains:
            pre_z = ch[0][2][3]
            ok = pre_z <= 0.17
            results.append([
                {"reachable": ok, "manipulability": 0.08, "joint_margin": 0.20}
                for _ in ch
            ])
        return {"results": results}

    plans, stats = plan_6dof_grasps(
        cands, np.zeros((0, 3)), R_ref=_tool_down(0.0), ik_check_fn=constrained_ik,
        pre_backoff_m=0.09, lift_m=0.12, ik_retry_backoff_m=0.05, ik_retry_lift_m=0.07,
    )
    assert stats["ik_relaxed"] is True
    assert stats["ik_ok"] == 1
    assert len(plans) == 1
    assert np.isclose(plans[0].T_pre[2, 3], 0.15, atol=1e-9)
    assert len(calls) == 2
    assert calls[1].get("rot_tol_deg") == 15.0


def test_universal_runtime_rim_grasp_place_offset_compensation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Rim grasp 4.5cm off-center must shift place_6dof TCP by +0.045m so object center lands on plate."""
    # Bowl center at [0.48, 0.05, 0.02]; GraspNet picks rim at [0.525, 0.05, 0.04].
    T_grasp = np.eye(4, dtype=np.float64)
    T_grasp[:3, :3] = _tool_down(0.0)
    T_grasp[:3, 3] = [0.525, 0.05, 0.04]

    class CgnHandler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            n = int(self.headers.get("Content-Length") or 0)
            _ = self.rfile.read(n)
            body = json.dumps({
                "grasps_base": [T_grasp.tolist()],
                "scores": [0.90],
                "widths_m": [0.04],
                "contact_pts_base": [T_grasp[:3, 3].tolist()],
            }).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    cgn_srv = HTTPServer(("127.0.0.1", 0), CgnHandler)
    cgn_port = cgn_srv.server_address[1]
    threading.Thread(target=cgn_srv.serve_forever, daemon=True).start()

    state = {"T": np.eye(4, dtype=np.float64), "closed": False, "t": 0.0, "release_tcp": None}
    state["T"][:3, :3] = _tool_down(0.0)
    state["T"][:3, 3] = [0.40, 0.0, 0.25]

    class BotHandler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def _send(self, code, data, ctype="application/json"):
            raw = data if isinstance(data, bytes) else json.dumps(data).encode()
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def _proprio(self):
            g = {"state": "closed" if state["closed"] else "open", "holding": bool(state["closed"])}
            return {
                "stamp": state["t"],
                "episode": "mock-rim",
                "joints": {"lift": float(state["T"][2, 3]), "reach": float(state["T"][0, 3]), "wrist_yaw": 0.0, "wrist_roll": 0.0, "wrist_pitch": 0.0},
                "gripper": g,
                "grippers": {"gripper": g},
                "tcp": state["T"].tolist(),
                "odometry": {"x": 0.0, "y": 0.0, "yaw": 0.0, "sigma": {"pos": 0.0, "yaw": 0.0}},
            }

        def do_GET(self):
            path = urlparse(self.path).path
            if path == "/identity":
                return self._send(200, {"robotId": "r1", "embodiment": "libero-mounted-panda"})
            if path == "/sensors/proprioception":
                return self._send(200, self._proprio())
            if path == "/sensors":
                p = self._proprio()
                p["cameras"] = [{"id": "agentview", "intrinsics": {"width": 32, "height": 32, "fovy": 45.0}}]
                p["imaging"] = "rgbd"
                return self._send(200, p)
            if path == "/tcp":
                return self._send(200, {"tcp": state["T"].tolist()})
            return self._send(404, {"error": path})

        def do_POST(self):
            path = urlparse(self.path).path
            n = int(self.headers.get("Content-Length") or 0)
            body = json.loads(self.rfile.read(n) or b"{}")
            if path == "/command":
                if "tcp" in body:
                    state["T"] = np.asarray(body["tcp"], dtype=float).reshape(4, 4)
                if "gripper" in body:
                    if body["gripper"] == "open" and state["closed"]:
                        state["release_tcp"] = state["T"][:3, 3].copy()
                    state["closed"] = body["gripper"] == "close"
                return self._send(200, {"ok": True, "t": state["t"]})
            if path == "/ik":
                chains = body.get("chains") or []
                return self._send(200, {"results": [[{"reachable": True, "manipulability": 0.08, "joint_margin": 0.25} for _ in ch] for ch in chains]})
            if path == "/clock/wait":
                state["t"] += 0.05
                return self._send(200, {"t": state["t"]})
            if path == "/telemetry":
                return self._send(200, {"accepted": True})
            return self._send(404, {"error": path})

    bot_srv = HTTPServer(("127.0.0.1", 0), BotHandler)
    bot_port = bot_srv.server_address[1]
    threading.Thread(target=bot_srv.serve_forever, daemon=True).start()

    try:
        monkeypatch.setenv("STEWARD_GRASPNET_URL", f"http://127.0.0.1:{cgn_port}")
        rt = UniversalEgoRuntime(DirectRobotLink(f"http://127.0.0.1:{bot_port}"), body="libero-mounted-panda", out_dir=tmp_path / "rim")
        from steward.ego.universal_runtime import _TrackedObject
        rt._last_rgbd["agentview"] = {
            "rgb": np.full((32, 32, 3), 120, dtype=np.uint8),
            "depth": np.full((32, 32), 2.5, dtype=np.float64),
            "fovy": 45.0,
            "header": rt._read_proprio(),
        }
        rt.objects["e:1"] = _TrackedObject(
            id="e:1", category="bowl", categories={"bowl": 0.95}, prompts=("bowl",), prompt_scores={"bowl": 0.95},
            center=np.array([0.48, 0.05, 0.02]), size=np.array([0.10, 0.10, 0.05]), yaw=0.0,
            top_z=0.045, bottom_z=-0.005, interior_z=0.005, rim_z=0.045,
            color=np.array([0.2, 0.2, 0.2]), confidence=0.95, uncertainty_m=0.005,
            points=np.array([[0.48, 0.05, 0.02], [0.525, 0.05, 0.04], [0.435, 0.05, 0.04]]),
            last_seen=rt.stamp, affordances=("graspable", "container"),
        )
        rt.objects["e:2"] = _TrackedObject(
            id="e:2", category="plate", categories={"plate": 0.95}, prompts=("plate",), prompt_scores={"plate": 0.95},
            center=np.array([0.70, 0.20, 0.005]), size=np.array([0.18, 0.18, 0.015]), yaw=0.0,
            top_z=0.012, bottom_z=-0.003, interior_z=None, rim_z=None,
            color=np.array([0.9, 0.9, 0.9]), confidence=0.95, uncertainty_m=0.005,
            points=np.array([[0.70, 0.20, 0.012], [0.78, 0.20, 0.012], [0.62, 0.20, 0.012]]),
            last_seen=rt.stamp, affordances=("support-surface",),
        )

        # 1. Pick bowl on rim.
        p1 = rt.predict("pick", {"target": "e:1"})
        assert p1["feasible"] is True
        st1 = rt.wait(rt.run(p1["id"])["id"], timeout=10.0)
        assert st1["state"] == "succeeded", st1
        assert rt._held_obj_offset_tcp is not None

        # 2. Place bowl onto plate at [0.70, 0.20].
        p2 = rt.predict("place", {"on": "e:2"})
        assert p2["feasible"] is True, p2
        st2 = rt.wait(rt.run(p2["id"])["id"], timeout=10.0)
        assert st2["state"] == "succeeded", st2
        assert state["release_tcp"] is not None
        # Since TCP grasped rim at +0.045m in X from bowl center, TCP must release at 0.70 + 0.045 = 0.745m.
        assert abs(float(state["release_tcp"][0]) - 0.745) < 0.005, f"release_tcp={state['release_tcp']}"
        assert abs(float(state["release_tcp"][1]) - 0.200) < 0.005, f"release_tcp={state['release_tcp']}"
    finally:
        cgn_srv.shutdown()
        bot_srv.shutdown()


def test_propose_geometric_grasps_hollow_rim_and_flat_solid():
    rng = np.random.default_rng(42)

    # 1. Hollow bowl ring (radius ~0.07m, height 0.05m, empty center interior).
    thetas = np.linspace(-math.pi, math.pi, 180, endpoint=False)
    radii = rng.uniform(0.062, 0.075, size=thetas.size)
    zs = rng.uniform(0.025, 0.050, size=thetas.size)
    ring_pts = np.column_stack([0.50 + radii * np.cos(thetas), 0.05 + radii * np.sin(thetas), zs])
    # Low center base so core Z is clearly below rim Z.
    c_r = rng.uniform(0.0, 0.02, size=20)
    c_t = rng.uniform(-math.pi, math.pi, size=20)
    base_pts = np.column_stack([0.50 + c_r * np.cos(c_t), 0.05 + c_r * np.sin(c_t), np.full(20, 0.005)])
    bowl_pts = np.concatenate([ring_pts, base_pts], axis=0)

    assert is_truly_hollow(bowl_pts, np.array([0.50, 0.05]), np.array([0.145, 0.145]), 0.005, 0.050) is True
    rim_cands = propose_geometric_grasps(bowl_pts)
    assert len(rim_cands) >= 6
    assert all(c.source == "geometric_rim" for c in rim_cands)
    assert any(np.linalg.norm(c.T_base_tcp[:2, 3] - np.array([0.50, 0.05])) > 0.05 for c in rim_cands)

    # 2. Flat narrow solid bar (long along X, short 0.036m along Y, thin 0.014m height).
    xs = rng.uniform(-0.06, 0.06, 120)
    ys = rng.uniform(-0.018, 0.018, 120)
    zs_bar = rng.uniform(0.006, 0.020, 120)
    bar_pts = np.column_stack([0.45 + xs, -0.05 + ys, zs_bar])
    solid_cands = propose_geometric_grasps(bar_pts, support_z=0.0)
    assert len(solid_cands) >= 2
    assert all(c.source == "geometric_solid" for c in solid_cands)
    # Jaw opening axis (+X of TCP) must align with the short Y axis of the bar.
    assert abs(float(solid_cands[0].T_base_tcp[1, 0])) > 0.9
    # Support-aware height must place grasp near table clearance, not above bar top.
    assert all(0.004 <= float(c.T_base_tcp[2, 3]) <= 0.018 for c in solid_cands)


def test_plan_6dof_grasps_post_place_bonus_and_3dof_embodiment():
    # Candidate A slightly higher raw score, but 4th (post-place) pose is unreachable.
    Ta = np.eye(4, dtype=np.float64)
    Ta[:3, :3] = _tool_down(0.0)
    Ta[:3, 3] = [0.48, 0.0, 0.06]
    # Candidate B slightly lower raw score, but 4th (post-place) pose is reachable.
    Tb = np.eye(4, dtype=np.float64)
    Tb[:3, :3] = _tool_down(0.5)
    Tb[:3, 3] = [0.52, 0.04, 0.06]

    cands = [
        GraspCandidate(T_base_tcp=Ta, score=0.82, width_m=0.04, source="cgn"),
        GraspCandidate(T_base_tcp=Tb, score=0.80, width_m=0.04, source="cgn"),
    ]
    seen_lens = []

    def mock_ik_post(chains):
        results = []
        for ch in chains:
            seen_lens.append(len(ch))
            # Candidate B sits at x=0.52 (post-place reachable); A sits at x=0.48 (post-place unreachable).
            post_ok = float(ch[1][0][3]) > 0.50
            results.append([
                {"reachable": (True if i < 3 else post_ok), "manipulability": 0.08, "joint_margin": 0.20}
                for i in range(len(ch))
            ])
        return {"results": results}

    plans, _stats = plan_6dof_grasps(
        cands,
        np.zeros((0, 3)),
        R_ref=_tool_down(0.0),
        ik_check_fn=mock_ik_post,
        post_place_center=np.array([0.65, 0.20, 0.04]),
        diverse_top_k=True,
    )
    assert seen_lens and all(n == 4 for n in seen_lens)
    assert len(plans) == 2
    assert np.allclose(plans[0].T_grasp[:3, 3], Tb[:3, 3], atol=1e-9)
    assert plans[0].meta["source"] == "cgn"

    # 3-DoF locked-wrist embodiment must preserve R_locked on every geometric grasp.
    spec_3dof = EmbodimentSpec(name="metaworld_3dof", max_width_m=0.08, dof=3)
    R_lock = _tool_down(0.35)
    rng = np.random.default_rng(7)
    bar_pts = np.column_stack([
        0.50 + rng.uniform(-0.04, 0.04, 80),
        0.00 + rng.uniform(-0.018, 0.018, 80),
        rng.uniform(0.005, 0.035, 80),
    ])
    cands_3 = propose_geometric_grasps(bar_pts, embodiment=spec_3dof, R_locked=R_lock)
    assert len(cands_3) >= 1
    for c in cands_3:
        assert np.allclose(c.T_base_tcp[:3, :3], R_lock, atol=1e-9)


def test_tall_hollow_mug_and_hybrid_source_quota():
    rng = np.random.default_rng(123)
    # 12 cm tall open-topped mug (radius ~0.048m -> span ~0.096m, height 0.12m).
    thetas = np.linspace(-math.pi, math.pi, 160, endpoint=False)
    radii = rng.uniform(0.042, 0.050, size=thetas.size)
    zs = rng.uniform(0.01, 0.12, size=thetas.size)
    wall = np.column_stack([0.50 + radii * np.cos(thetas), 0.0 + radii * np.sin(thetas), zs])
    cr = rng.uniform(0.0, 0.015, size=20)
    ct = rng.uniform(-math.pi, math.pi, size=20)
    bottom = np.column_stack([0.50 + cr * np.cos(ct), 0.0 + cr * np.sin(ct), np.full(20, 0.01)])
    mug_pts = np.concatenate([wall, bottom], axis=0)
    assert is_truly_hollow(mug_pts, np.array([0.50, 0.0]), np.array([0.10, 0.10]), 0.01, 0.12) is True

    # 12 cm tall solid closed-top cylinder -> NOT hollow.
    top_cap = np.column_stack([0.50 + cr * np.cos(ct), 0.0 + cr * np.sin(ct), np.full(20, 0.118)])
    solid_cyl = np.concatenate([wall, bottom, top_cap], axis=0)
    assert is_truly_hollow(solid_cyl, np.array([0.50, 0.0]), np.array([0.10, 0.10]), 0.01, 0.12) is False

    # Hybrid source quota: even when 3 geometric candidates score slightly higher than 1 CGN candidate,
    # top-3 diverse selection must include BOTH "cgn" and "geometric_*" families.
    cands = []
    for i in range(3):
        Tg = np.eye(4, dtype=np.float64)
        Tg[:3, :3] = _tool_down(0.1 * i)
        Tg[:3, 3] = [0.46 + 0.04 * i, 0.0, 0.06]
        cands.append(GraspCandidate(T_base_tcp=Tg, score=0.60 - 0.01 * i, width_m=0.04, source="geometric_solid"))
    Tc = np.eye(4, dtype=np.float64)
    Tc[:3, :3] = _tool_down(0.4)
    Tc[:3, 3] = [0.50, 0.05, 0.08]
    cands.append(GraspCandidate(T_base_tcp=Tc, score=0.45, width_m=0.04, source="cgn"))

    plans, _ = plan_6dof_grasps(
        cands, np.zeros((0, 3)), R_ref=_tool_down(0.0), max_plans=3, diverse_top_k=True
    )
    assert len(plans) == 3
    sources = {p.meta["source"] for p in plans}
    assert "cgn" in sources
    assert any(s.startswith("geometric_") for s in sources)


def test_plan_6dof_grasps_prefers_lower_posture_cost_and_symmetric_roll():
    T_a = np.eye(4, dtype=np.float64)
    T_a[:3, :3] = _tool_down(0.2)
    T_a[:3, 3] = [0.50, -0.05, 0.08]
    T_b = np.eye(4, dtype=np.float64)
    T_b[:3, :3] = _tool_down(0.2)
    T_b[:3, 3] = [0.50, 0.05, 0.08]
    cands = [
        GraspCandidate(T_base_tcp=T_a, score=0.52, width_m=0.04, source="cgn"),
        GraspCandidate(T_base_tcp=T_b, score=0.50, width_m=0.04, source="cgn"),
    ]
    R_orig_ref = _tool_down(0.2)

    def _ik_mock(chains, **kw):
        n = len(chains) // 2
        res = []
        for i, ch in enumerate(chains):
            is_flip = i >= n
            # Candidate A (y < 0) has ugly posture; candidate B (y > 0) is clean.
            # Flipped roll has much better posture_cost for both.
            y_val = ch[1][1][3]
            base_pc = 0.34 if y_val < 0 else 0.11
            pc = max(0.05, base_pc - (0.14 if is_flip else 0.0))
            jm = 0.04 if (y_val < 0 and not is_flip) else 0.18
            res.append([
                {"reachable": True, "manipulability": 0.06, "joint_margin": jm, "posture_cost": pc}
                for _ in ch
            ])
        return {"results": res}

    plans, _ = plan_6dof_grasps(
        cands,
        np.zeros((0, 3)),
        R_ref=R_orig_ref,
        ik_check_fn=_ik_mock,
        max_plans=2,
        diverse_top_k=False,
        eval_symmetric_roll=True,
    )
    assert len(plans) == 2
    # Candidate B (y=+0.05) should outrank A despite slightly lower raw score because posture_cost is much lower.
    assert plans[0].T_grasp[1, 3] > 0.0
    # Candidate B only gains 0.06 (< 0.08) from 180-deg flip, so the safety gate preserves original roll.
    assert grasp_rot_diff_deg(plans[0].T_grasp[:3, :3], R_orig_ref, symmetric_z=False) < 5.0
    assert plans[0].meta["posture_cost"] <= 0.12
    # Candidate A gains 0.14 (>= 0.08) from 180-deg flip, so it DOES flip and marks needs_unwind=True.
    assert plans[1].T_grasp[1, 3] < 0.0
    assert grasp_rot_diff_deg(plans[1].T_grasp[:3, :3], R_orig_ref, symmetric_z=False) > 170.0
    assert plans[1].meta["needs_unwind"] is True


def test_eval_symmetric_roll_gates_small_improvement_and_marks_unwind_on_large_flip():
    T_a = np.eye(4, dtype=np.float64)
    T_a[:3, :3] = _tool_down(0.1)
    T_a[:3, 3] = [0.50, 0.0, 0.08]
    R_ref = _tool_down(0.1)

    # Small posture gain (0.03 < 0.08) -> keep original roll, needs_unwind=False.
    def _ik_small_gain(chains, **kw):
        res = []
        for i, ch in enumerate(chains):
            is_flip = i >= 1
            pc = 0.17 if is_flip else 0.20
            res.append([{"reachable": True, "manipulability": 0.06, "joint_margin": 0.14, "posture_cost": pc} for _ in ch])
        return {"results": res}

    plans_keep, _ = plan_6dof_grasps(
        [GraspCandidate(T_base_tcp=T_a.copy(), score=0.50, width_m=0.04, source="cgn")],
        np.zeros((0, 3)),
        R_ref=R_ref,
        ik_check_fn=_ik_small_gain,
        max_plans=1,
        eval_symmetric_roll=True,
    )
    assert grasp_rot_diff_deg(plans_keep[0].T_grasp[:3, :3], R_ref, symmetric_z=False) < 5.0
    assert plans_keep[0].meta["needs_unwind"] is False

    # Large posture gain (0.12 >= 0.08) -> switch to 180-deg flip and flag needs_unwind=True.
    def _ik_large_gain(chains, **kw):
        res = []
        for i, ch in enumerate(chains):
            is_flip = i >= 1
            pc = 0.08 if is_flip else 0.20
            res.append([{"reachable": True, "manipulability": 0.06, "joint_margin": 0.14, "posture_cost": pc} for _ in ch])
        return {"results": res}

    plans_flip, _ = plan_6dof_grasps(
        [GraspCandidate(T_base_tcp=T_a.copy(), score=0.50, width_m=0.04, source="cgn")],
        np.zeros((0, 3)),
        R_ref=R_ref,
        ik_check_fn=_ik_large_gain,
        max_plans=1,
        eval_symmetric_roll=True,
    )
    assert grasp_rot_diff_deg(plans_flip[0].T_grasp[:3, :3], R_ref, symmetric_z=False) > 170.0
    assert plans_flip[0].meta["needs_unwind"] is True


def test_graspnet_client_crops_before_subsampling_and_sends_npz(monkeypatch):
    import io
    import json
    import urllib.request
    from steward.ego.graspnet_planner import GraspNetClient

    captured = {}

    class _FakeResp:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def read(self):
            return json.dumps({
                "grasps_base": [np.eye(4).tolist()],
                "scores": [0.72],
                "widths_m": [0.045],
                "contact_pts_base": [[0.0, 0.0, 0.8]],
            }).encode("utf-8")

    def _fake_urlopen(req, timeout=30.0):
        captured["ctype"] = req.get_header("Content-type")
        captured["data"] = req.data
        return _FakeResp()

    monkeypatch.setattr(urllib.request, "urlopen", _fake_urlopen)

    rng = np.random.default_rng(7)
    # 100k far background points + 500 dense points on a small segmented object near (0, 0, 0.8).
    far_bg = rng.uniform([-2.0, -2.0, 1.8], [2.0, 2.0, 3.5], size=(100000, 3)).astype(np.float32)
    obj_pts = rng.uniform([-0.03, -0.03, 0.77], [0.03, 0.03, 0.83], size=(500, 3)).astype(np.float32)
    scene_pts = np.vstack([far_bg, obj_pts])

    cli = GraspNetClient("http://127.0.0.1:9999", max_scene_pts=2000)
    cands = cli.propose(scene_pts, obj_pts, np.eye(4), local_region=True)
    assert len(cands) == 1 and abs(cands[0].score - 0.72) < 1e-6
    assert captured["ctype"] == "application/octet-stream"

    npz = np.load(io.BytesIO(captured["data"]), allow_pickle=False)
    assert "scene_pts_cam" in npz.files and "obj_pts_cam" in npz.files and "opts" in npz.files
    sent_scene = npz["scene_pts_cam"]
    sent_obj = npz["obj_pts_cam"]
    assert sent_obj.shape == (500, 3)
    # Every point sent should stay inside the cropped cube around the segmented object (zero far background).
    assert np.all(sent_scene[:, 2] < 1.2), f"max z leaked far background: {sent_scene[:, 2].max()}"
    assert sent_scene.shape[0] >= 500
    opts = json.loads(str(npz["opts"].item()))
    assert opts["local_region"] is True


def test_universal_runtime_graspnet_hybrid_and_fallback(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Verify hybrid CGN+geometric merging, graceful CGN error fallback, geometric & off modes."""
    import types
    from steward.ego.universal_runtime import UniversalEgoRuntime, _SkillJob, _TrackedObject

    def _make_rt(mode: str, url: str = ""):
        monkeypatch.setenv("STEWARD_GRASPNET_MODE", mode)
        if url:
            monkeypatch.setenv("STEWARD_GRASPNET_URL", url)
        else:
            monkeypatch.delenv("STEWARD_GRASPNET_URL", raising=False)

        T_cur = np.eye(4, dtype=np.float64)
        T_cur[:3, :3] = _tool_down(0.0)
        T_cur[:3, 3] = [0.40, 0.0, 0.25]

        rt = object.__new__(UniversalEgoRuntime)
        rt.body = "libero-mounted-panda"
        rt._identity = {"robotId": "r1", "embodiment": "libero-mounted-panda"}
        rt.is_dual_arm = False
        rt.spec = types.SimpleNamespace(grid_arm=None, fixed_base=True)
        rt.odometry = {"x": 0.0, "y": 0.0, "yaw": 0.0}
        rt.stamp = 0.0
        rt.held_id = None
        rt._lock = threading.RLock()
        rt.objects = {}
        rt._last_rgbd = {}
        rt.link = types.SimpleNamespace(ik_check=None, sensors=None)
        rt._graspnet_mode = mode
        rt._graspnet_url = url
        rt._graspnet_url_checked = bool(url)
        rt._graspnet_embodiment = None
        rt._graspnet_client = None
        rt._last_grasp_T = None
        rt._held_obj_offset_tcp = None
        rt._last_grasp_T_by_arm = {}
        rt._held_obj_offset_tcp_by_arm = {}
        rt._current_tcp_pose = lambda header=None, arm=None: T_cur.copy()
        rt._live_scene_cloud = lambda cam_id=None: (
            np.zeros((60, 3), dtype=np.float64),
            np.array([[0.48, 0.0, 0.0]] * 60, dtype=np.float64),
            np.eye(4, dtype=np.float64),
        )
        rt._set_gripper = lambda action, **kw: {"state": "closed" if action == "close" else "open", "holding": action == "close"}
        rt._move_tcp_collision_free = lambda *a, **kw: True
        rt._move_tcp_6dof = lambda *a, **kw: (True, False)
        rt._arm_holding_check = lambda grip, arm: bool(grip.get("holding"))
        rt._read_proprio = lambda: {"gripper": {"state": "closed", "holding": True}}
        rt._step_clock = lambda dt: None
        rt._safe_post_motion_reobserve = lambda **kw: None
        rt._set_arm_held = lambda arm, tid, local: setattr(rt, "held_id", tid)
        return rt

    rng = np.random.default_rng(11)
    cube_pts = rng.uniform([-0.025, -0.025, 0.0], [0.025, 0.025, 0.06], size=(80, 3)) + np.array([0.48, 0.02, 0.0])

    def _mk_obj(oid: str):
        return _TrackedObject(
            id=oid, category="block", categories={"block": 1.0}, prompts=["block"], prompt_scores={"block": 1.0},
            center=np.array([0.48, 0.02, 0.03]), size=np.array([0.05, 0.05, 0.06]), yaw=0.0,
            top_z=0.06, bottom_z=0.0, interior_z=None, rim_z=None, color="red",
            affordances=["graspable"], confidence=0.95, uncertainty_m=0.01, last_seen=0.0, points=cube_pts.copy(),
        )

    # 1. Mode=off disables even when URL is set.
    rt_off = _make_rt("off", "http://127.0.0.1:9999")
    assert rt_off._graspnet_enabled() is False

    # 2. Mode=geometric enables with no URL and picks via geometric candidate.
    rt_geo = _make_rt("geometric", "")
    assert rt_geo._graspnet_enabled() is True
    obj = _mk_obj("obj-1")
    rt_geo.objects["obj-1"] = obj
    job_geo = _SkillJob(id="j1", skill="pick", receipt="r1")
    assert rt_geo._execute_pick_graspnet(job_geo, {}, "obj-1", obj) is True
    assert job_geo.state == "succeeded"
    assert job_geo.postcondition["hybrid"] is True
    assert job_geo.postcondition["grasp_stats"]["cgn_raw"] == 0
    assert job_geo.postcondition["grasp_stats"]["geo_raw"] > 0

    # 3. Mode=hybrid merges CGN + geometric, and falls back gracefully if CGN raises.
    T_cgn = np.eye(4, dtype=np.float64)
    T_cgn[:3, :3] = _tool_down(0.0)
    T_cgn[:3, 3] = [0.48, 0.02, 0.03]

    rt_hyb = _make_rt("hybrid", "http://127.0.0.1:9999")
    rt_hyb._graspnet_client = types.SimpleNamespace(
        propose=lambda sc, ob, T_bc: [GraspCandidate(T_base_tcp=T_cgn.copy(), score=0.95, width_m=0.04, source="cgn")]
    )
    obj_h = _mk_obj("obj-2")
    rt_hyb.objects["obj-2"] = obj_h
    job_hyb = _SkillJob(id="j2", skill="pick", receipt="r2")
    assert rt_hyb._execute_pick_graspnet(job_hyb, {}, "obj-2", obj_h) is True
    assert job_hyb.state == "succeeded"
    assert job_hyb.postcondition["grasp_stats"]["cgn_raw"] == 1
    assert job_hyb.postcondition["grasp_stats"]["geo_raw"] > 0
    assert job_hyb.postcondition["grasp_stats"]["embodiment"] != ""

    # 4. CGN raising RuntimeError triggers geometric fallback without failing.
    rt_fb = _make_rt("auto", "http://127.0.0.1:9999")

    def _boom(*a, **kw):
        raise RuntimeError("HTTP 500 boom")

    rt_fb._graspnet_client = types.SimpleNamespace(propose=_boom)
    obj_f = _mk_obj("obj-3")
    rt_fb.objects["obj-3"] = obj_f
    job_fb = _SkillJob(id="j3", skill="pick", receipt="r3")
    assert rt_fb._execute_pick_graspnet(job_fb, {}, "obj-3", obj_f) is True
    assert job_fb.state == "succeeded"
    assert any("geometric fallback" in line for line in job_fb.log)


def test_universal_runtime_graspnet_mobile_base_frame_transform():
    """Verify world<->base transforms under non-zero odometry and _supports_tcp_6dof gating."""
    import math
    import types
    from steward.ego.universal_runtime import UniversalEgoRuntime

    rt = object.__new__(UniversalEgoRuntime)
    rt.body = "robocasa-pandaomron"
    rt._identity = {"robotId": "r1", "embodiment": "robocasa-pandaomron", "episode": "robocasa-TurnOnBlender"}
    rt.is_dual_arm = False
    rt.spec = types.SimpleNamespace(grid_arm=None, fixed_base=False)
    rt.odometry = {"x": 1.25, "y": -0.75, "yaw": math.pi / 3.0}
    rt._graspnet_mode = "auto"
    rt._graspnet_url = "http://127.0.0.1:21501"
    rt._graspnet_url_checked = True
    rt._graspnet_embodiment = None

    assert rt._supports_tcp_6dof() is True
    assert rt._graspnet_enabled() is True

    p_world = np.array([1.75, -0.25, 0.88], dtype=np.float64)
    p_base = rt._graspnet_world_pos_to_base(p_world)
    p_back = rt._graspnet_base_pos_to_world(p_base)
    assert np.allclose(p_back, p_world, atol=1e-9)

    pts_world = np.vstack([p_world, p_world + [0.1, -0.2, 0.05]])
    pts_base = rt._graspnet_world_pts_to_base(pts_world)
    assert np.allclose(pts_base[0], p_base, atol=1e-9)

    # Linear-arm steward-bot must NOT enable 6-DoF TCP path.
    rt_lin = object.__new__(UniversalEgoRuntime)
    rt_lin.body = "steward-bot"
    rt_lin._identity = {"embodiment": "steward-bot"}
    rt_lin.is_dual_arm = False
    rt_lin.spec = types.SimpleNamespace(grid_arm=object(), fixed_base=False)
    rt_lin._graspnet_mode = "geometric"
    rt_lin._graspnet_url = ""
    rt_lin._graspnet_url_checked = True
    rt_lin._graspnet_embodiment = None
    assert rt_lin._supports_tcp_6dof() is False
    assert rt_lin._graspnet_enabled() is False


def test_download_cgn_weights_verify_only(tmp_path: Path):
    """Verify scripts/download_cgn_weights.py SHA256 verification helper and --verify-only exit codes."""
    import importlib.util

    script_path = Path(__file__).resolve().parents[1] / "scripts" / "download_cgn_weights.py"
    spec = importlib.util.spec_from_file_location("download_cgn_weights", script_path)
    mod = importlib.util.module_from_spec(spec)
    assert spec is not None and spec.loader is not None
    spec.loader.exec_module(mod)

    assert mod.main(["--verify-only", "--out-dir", str(tmp_path)]) == 1
    ckpt_dir = Path(__file__).resolve().parents[1] / "checkpoints" / "cgn_nvidia" / "scene_test_2048_bs3_hor_sigma_001"
    if (ckpt_dir / "model.pt").is_file():
        assert mod.main(["--verify-only", "--out-dir", str(ckpt_dir)]) == 0


def test_cgn_sidecar_api_health_alias():
    """Verify cgn_npu_sidecar.py exposes /api/health alongside /health and guards predict with a lock."""
    sidecar_path = Path(__file__).resolve().parents[1] / "benchmarks" / "robot_ports" / "cgn_npu_sidecar.py"
    src = sidecar_path.read_text(encoding="utf-8")
    assert 'if self.path in ("/health", "/api/health"):' in src
    assert "self._predict_lock = threading.Lock()" in src
    assert "with self._predict_lock:" in src
    assert "ThreadingHTTPServer" in src


def test_universal_runtime_all5_env_routing_and_dual_arm_ik():
    """Verify RoboCasa tcpControl, benchmarkRobot/pandaomron aliases, and dual-arm 6-DoF routing/IK."""
    import types
    from steward.ego.specs import resolve_from_identity
    from steward.ego.universal_runtime import UniversalEgoRuntime

    # 1. Spec registry alias lookups
    b_rt = resolve_from_identity({"benchmarkRobot": "aloha-agilex"})
    assert b_rt.embodiment.id == "robotwin_aloha_agilex"
    b_rc = resolve_from_identity({"embodiment": "pandaomron"})
    assert b_rc.embodiment.id == "robocasa_panda_omron"

    # 2. RoboCasa tcpControl="absolute" enables 6-DoF even when spec.grid_arm is non-None
    rt_rc = object.__new__(UniversalEgoRuntime)
    rt_rc.body = "robocasa-panda-omron"
    rt_rc._identity = {"embodiment": "robocasa-panda-omron", "tcpControl": "absolute"}
    rt_rc.is_dual_arm = False
    rt_rc.spec = types.SimpleNamespace(grid_arm=object(), fixed_base=False)
    rt_rc._graspnet_mode = "auto"
    rt_rc._graspnet_url = "http://127.0.0.1:21501"
    rt_rc._graspnet_url_checked = True
    rt_rc._graspnet_embodiment = None
    assert rt_rc._supports_tcp_6dof() is True
    assert rt_rc._graspnet_enabled() is True

    # 3. Dual-arm _current_tcp_pose reads header["arms"][arm]["tcp"] and _move_tcp_6dof sends {"arms": {arm: {"tcp": ...}}}
    sent = []
    T_left = np.eye(4, dtype=np.float64)
    T_left[:3, :3] = _tool_down(0.0)
    T_left[:3, 3] = [0.45, 0.25, 0.90]
    rt_da = object.__new__(UniversalEgoRuntime)
    rt_da.body = "robotwin_aloha_agilex"
    rt_da._identity = {"embodiment": "robotwin_aloha_agilex", "arms": ["left", "right"]}
    rt_da.is_dual_arm = True
    rt_da._dual_arm_cmd_mode = "tcp"
    rt_da.spec = types.SimpleNamespace(grid_arm=None, fixed_base=True)
    rt_da._graspnet_mode = "auto"
    rt_da._graspnet_url = "http://127.0.0.1:21501"
    rt_da._graspnet_url_checked = True
    rt_da._graspnet_embodiment = None
    rt_da._read_proprio = lambda: {"arms": {"left": {"tcp": T_left.tolist(), "gripper": {"state": "open", "holding": False}}}}
    rt_da._send_cmd = lambda cmd: sent.append(cmd)
    rt_da._step_clock = lambda dt: None

    assert rt_da._supports_tcp_6dof(arm="left") is True
    got_T = rt_da._current_tcp_pose(arm="left")
    assert np.allclose(got_T, T_left, atol=1e-6)
    T_goal = T_left.copy()
    T_goal[2, 3] = 0.88
    rt_da._move_tcp_6dof(T_goal, arm="left", max_steps_per_wp=1)
    assert sent and "arms" in sent[0] and "left" in sent[0]["arms"] and "tcp" in sent[0]["arms"]["left"]

    # 4. Dual-arm _dual_arm_ik_check_fn returns structured results for chains
    rt_ik = object.__new__(UniversalEgoRuntime)
    rt_ik.is_dual_arm = True
    rt_ik.arm_joints = {"left": ("j1", "j2", "j3")}
    rt_ik._arm_flange_link_and_bias = lambda side: (None, [0.0, 0.0, 0.0])
    fn = rt_ik._dual_arm_ik_check_fn("left")
    out = fn([[T_left.tolist(), T_goal.tolist()]])
    assert "results" in out and len(out["results"]) == 1 and len(out["results"][0]) == 2
    assert out["results"][0][0]["reachable"] is False

    # 5. robotwin_ee_port command() handles dict {"gripper": {"left": "open"}} cleanly
    ee_src = (Path(__file__).resolve().parents[1] / "benchmarks" / "robot_ports" / "robotwin_ee_port.py").read_text(encoding="utf-8")
    assert "if isinstance(g_in, dict):" in ee_src


def test_robotwin_fixed_base_prompt_priority_and_place_clamp():
    """Verify robotwin_ee_port fixedRoot, extra_prompts priority, and place_6dof into centering/clamp."""
    import types
    from steward.ego.universal_runtime import UniversalEgoRuntime, _SkillJob, _TrackedObject

    # 1. robotwin_ee_port identity advertises fixedRoot/fixedHeading + valid footprint so Universal never sends {"base": ...}
    ee_src = (Path(__file__).resolve().parents[1] / "benchmarks" / "robot_ports" / "robotwin_ee_port.py").read_text(encoding="utf-8")
    assert '"fixedRoot": True' in ee_src and '"fixedHeading": True' in ee_src and '"footprint": [0.70, 0.70]' in ee_src

    # 2. _collect_prompts places extra_prompts BEFORE static segmenter vocabulary
    rt_p = object.__new__(UniversalEgoRuntime)
    rt_p.segmenter = types.SimpleNamespace(config=types.SimpleNamespace(vocabulary={"cabinet": "cabinet", "table": "table"}, crop_prompts=("mug",)))
    rt_p._dynamic_prompts = []
    prompts, _ = rt_p._collect_prompts(["orange juice", "basket"])
    assert prompts.index("orange juice") < prompts.index("cabinet")
    assert prompts.index("basket") < prompts.index("cabinet")

    # 3. _execute_place_6dof centers "into" container drops (zero lateral offset) and clamps "on" lateral offset <= 0.04m
    def _run_place(is_into: bool):
        T_cur = np.eye(4, dtype=np.float64)
        T_cur[:3, :3] = _tool_down(0.0)
        T_cur[:3, 3] = [0.45, 0.0, 0.25]
        moves = []
        rt = object.__new__(UniversalEgoRuntime)
        rt.body = "libero-mounted-panda"
        rt._identity = {"embodiment": "libero-mounted-panda"}
        rt.is_dual_arm = False
        rt.spec = types.SimpleNamespace(grid_arm=None, fixed_base=True, lift_min=0.02)
        rt.odometry = {"x": 0.0, "y": 0.0, "yaw": 0.0}
        rt._lock = threading.RLock()
        rt.held_id = "e:1"
        rt._graspnet_embodiment = None
        rt._last_grasp_T = None
        rt._last_grasp_T_by_arm = {}
        rt._held_obj_offset_tcp = np.array([0.12, 0.0, 0.0], dtype=np.float64)
        rt._held_obj_offset_tcp_by_arm = {}
        dest = _TrackedObject(
            id="e:2", category="basket", categories={"basket": 1.0}, prompts=["basket"], prompt_scores={"basket": 1.0},
            center=np.array([0.50, 0.20, 0.05]), size=np.array([0.15, 0.15, 0.10]), yaw=0.0,
            top_z=0.10, bottom_z=0.0, interior_z=0.02, rim_z=0.10, color="brown",
            affordances=["container"], confidence=0.95, uncertainty_m=0.01, last_seen=0.0, points=None,
        )
        rt.objects = {"e:2": dest}
        rt.link = types.SimpleNamespace(ik_check=None)
        rt._read_proprio = lambda: {"gripper": {"state": "closed", "holding": True}}
        rt._arm_holding_check = lambda grip, arm: False
        rt._arm_held = lambda arm: "e:1"
        rt._current_tcp_pose = lambda header=None, arm=None: T_cur.copy()
        rt._live_scene_cloud = lambda cam_id=None: None
        rt._move_tcp_collision_free = lambda T_g, *a, **kw: moves.append(("hov", T_g.copy())) or True
        rt._move_tcp_6dof = lambda T_g, *a, **kw: moves.append(("mv", T_g.copy())) or (True, False)
        rt._set_gripper = lambda action, **kw: {"state": "open", "holding": False}
        rt._step_clock = lambda dt: None
        rt._set_arm_held = lambda arm, tid, local: setattr(rt, "held_id", tid)
        rt._safe_post_motion_reobserve = lambda **kw: None
        job = _SkillJob(id="jp", skill="place", receipt="rp")
        rt._execute_place_6dof(
            job,
            {"support": "e:2", "into": is_into, "objectSpot": [0.50, 0.20, 0.08], "gripSpot": [0.50, 0.20, 0.08], "spot": [0.50, 0.20, 0.08]},
        )
        T_pl = next(T for tag, T in moves if tag == "mv")
        return T_pl, dest

    T_into, dest_i = _run_place(True)
    assert np.allclose(T_into[:2, 3], [0.50, 0.20], atol=1e-6)
    assert dest_i.bottom_z + 0.025 - 1e-6 <= T_into[2, 3] < dest_i.top_z

    T_on, _ = _run_place(False)
    assert float(np.linalg.norm(T_on[:2, 3] - np.array([0.50, 0.20]))) <= 0.06 + 1e-6




