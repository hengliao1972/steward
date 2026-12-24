"""End-to-end mock-HTTP tests for Route-A pure-6-DoF GraspNetRuntime."""
from __future__ import annotations

import io
import json
import math
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from steward.ego.graspnet_planner import GraspNetClient, R_ST_FROM_CV
from steward.ego.graspnet_runtime import (
    Direct6DoFPort,
    GraspNetRuntime,
    _estimate_outward_normal_xy,
    _unproject_opencv_cloud,
)
from steward.math3d import matrix_from_quat


def _tool_down() -> np.ndarray:
    return np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, -1.0]], dtype=np.float64)


class _MockSam3:
    def __init__(self, masks: list[tuple[str, float, np.ndarray]]):
        self._masks = masks

    def segment(self, png: bytes, prompts: list[str], threshold: float):
        return [m for m in self._masks if m[0] in prompts and m[1] >= threshold]


def _make_mock_port(T_init: np.ndarray, T_bc: np.ndarray, depth_mm: np.ndarray, fovy: float = 45.0):
    state = {
        "T": T_init.copy(),
        "closed": False,
        "gap": 0.08,
        "t": 0.0,
        "cmds": [],
        "release_tcp": None,
        "pull_positions": [],
    }
    h, w = depth_mm.shape
    rgb = np.full((h, w, 3), 160, dtype=np.uint8)

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def _send(self, code, data, ctype="application/json"):
            raw = data if isinstance(data, bytes) else json.dumps(data).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def _proprio(self):
            half_gap = state["gap"] * 0.5
            return {
                "stamp": state["t"],
                "episode": "mock-6dof",
                "joints": {},
                "gripper": {"state": "closed" if state["closed"] else "open", "holding": None, "fingerQpos": [half_gap, -half_gap]},
                "tcp": state["T"].tolist(),
                "odometry": {"x": 0.0, "y": 0.0, "yaw": 0.0},
            }

        def do_GET(self):
            path = urlparse(self.path).path
            if path == "/identity":
                return self._send(200, {"robotId": "r1", "embodiment": "libero-mounted-panda"})
            if path == "/sensors/proprioception":
                return self._send(200, self._proprio())
            if path == "/sensors/kinematics":
                return self._send(200, {
                    "stamp": state["t"],
                    "reference_camera": "agentview",
                    "camera_axes": "opencv_x_right_y_down_z_forward",
                    "views": {
                        "agentview": {
                            "camera_to_reference": np.eye(4).tolist(),
                            "camera_to_base": T_bc.tolist(),
                            "fovy": fovy,
                            "width": w,
                            "height": h,
                        },
                        "robot0_eye_in_hand": {
                            "camera_to_reference": np.eye(4).tolist(),
                            "camera_to_base": T_bc.tolist(),
                            "fovy": 75.0,
                            "width": w,
                            "height": h,
                        },
                    },
                })
            if path == "/sensors/rgbd":
                buf = io.BytesIO()
                np.savez_compressed(
                    buf,
                    camera=np.array("agentview"),
                    rgb=rgb,
                    depth=depth_mm,
                    fovy=np.float32(fovy),
                    header=np.array(json.dumps(self._proprio())),
                )
                return self._send(200, buf.getvalue(), "application/octet-stream")
            return self._send(404, {"error": path})

        def do_POST(self):
            path = urlparse(self.path).path
            n = int(self.headers.get("Content-Length") or 0)
            body = json.loads(self.rfile.read(n) or b"{}")
            if path == "/command":
                state["cmds"].append(body)
                if "tcp" in body:
                    state["T"] = np.asarray(body["tcp"], dtype=np.float64).reshape(4, 4)
                    if state["closed"]:
                        state["pull_positions"].append(state["T"][:3, 3].copy())
                if "gripper" in body:
                    if body["gripper"] == "open" and state["closed"]:
                        state["release_tcp"] = state["T"][:3, 3].copy()
                    state["closed"] = body["gripper"] == "close"
                    state["gap"] = 0.032 if state["closed"] else 0.08
                return self._send(200, {"ok": True, "t": state["t"]})
            if path == "/ik":
                chains = body.get("chains") or []
                return self._send(200, {
                    "results": [
                        [{"reachable": True, "manipulability": 0.08, "joint_margin": 0.25} for _ in ch]
                        for ch in chains
                    ]
                })
            if path == "/clock/wait":
                state["t"] += float(body.get("seconds", 0.05))
                return self._send(200, {"t": state["t"]})
            return self._send(404, {"error": path})

    srv = HTTPServer(("127.0.0.1", 0), Handler)
    port = srv.server_address[1]
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, f"http://127.0.0.1:{port}", state


def _make_mock_cgn(grasp_provider):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            n = int(self.headers.get("Content-Length") or 0)
            req = json.loads(self.rfile.read(n) or b"{}")
            grasps = grasp_provider(req)
            body = json.dumps({
                "grasps_base": [g.tolist() for g in grasps],
                "scores": [0.90 for _ in grasps],
                "widths_m": [0.04 for _ in grasps],
                "contact_pts_base": [g[:3, 3].tolist() for g in grasps],
            }).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    srv = HTTPServer(("127.0.0.1", 0), Handler)
    port = srv.server_address[1]
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, f"http://127.0.0.1:{port}"


def test_route_a_observe_pick_place_with_rim_offset():
    T_bc = np.eye(4, dtype=np.float64)
    T_bc[:3, :3] = matrix_from_quat([0.0, -0.333168, 0.0, 0.942868]) @ R_ST_FROM_CV
    T_bc[:3, 3] = [1.3186, 0.0, 0.6983]

    depth_mm = np.full((64, 64), 2500, dtype=np.uint16)
    mask_bowl = np.zeros((64, 64), dtype=bool)
    mask_bowl[24:36, 20:32] = True
    depth_mm[mask_bowl] = 1000

    mask_plate = np.zeros((64, 64), dtype=bool)
    mask_plate[36:48, 36:48] = True
    depth_mm[mask_plate] = 1050

    _, bowl_pts = _unproject_opencv_cloud(depth_mm / 1000.0, 45.0, T_bc, mask=mask_bowl)
    bowl_center = 0.5 * (np.percentile(bowl_pts, 3, axis=0) + np.percentile(bowl_pts, 97, axis=0))
    # Grasp 4.5cm off-center on bowl rim.
    T_grasp = np.eye(4, dtype=np.float64)
    T_grasp[:3, :3] = _tool_down()
    T_grasp[:3, 3] = bowl_center + np.array([0.045, 0.0, 0.0])

    T_init = np.eye(4, dtype=np.float64)
    T_init[:3, :3] = _tool_down()
    T_init[:3, 3] = [0.40, 0.0, 0.30]

    bot_srv, bot_url, state = _make_mock_port(T_init, T_bc, depth_mm)
    cgn_srv, cgn_url = _make_mock_cgn(lambda _req: [T_grasp])
    try:
        sam = _MockSam3([("black bowl", 0.91, mask_bowl), ("plate", 0.88, mask_plate)])
        rt = GraspNetRuntime(Direct6DoFPort(bot_url), sam, GraspNetClient(cgn_url))

        obs = rt.observe(["black bowl", "plate"])
        assert len(obs["objects"]) == 2
        assert obs["som_rgb"].shape == (64, 64, 3)
        bowl_id = next(o["id"] for o in obs["objects"] if o["label"] == "black bowl")
        plate_id = next(o["id"] for o in obs["objects"] if o["label"] == "plate")
        plate_center = rt.objects[plate_id].center.copy()

        res_pick = rt.pick(bowl_id)
        assert res_pick["ok"] is True, res_pick
        assert rt.is_holding() is True
        assert rt.held_obj_offset_tcp is not None

        res_place = rt.place(plate_id, mode="on")
        assert res_place["ok"] is True, res_place
        assert state["release_tcp"] is not None
        # Rim offset (+0.045m in X) must shift release TCP by +0.045m relative to plate center.
        assert abs(float(state["release_tcp"][0]) - (plate_center[0] + 0.045)) < 0.006
        assert abs(float(state["release_tcp"][1]) - plate_center[1]) < 0.006

        # Pure 6-DoF commands only (zero planar lift/reach/base).
        for c in state["cmds"]:
            assert set(c.keys()) <= {"tcp", "gripper"}
    finally:
        bot_srv.shutdown()
        cgn_srv.shutdown()


def test_route_a_open_articulated_pulls_along_outward_normal():
    T_bc = np.eye(4, dtype=np.float64)
    T_bc[:3, :3] = matrix_from_quat([0.0, -0.333168, 0.0, 0.942868]) @ R_ST_FROM_CV
    T_bc[:3, 3] = [1.3186, 0.0, 0.6983]

    depth_mm = np.full((64, 64), 2500, dtype=np.uint16)
    mask_handle = np.zeros((64, 64), dtype=bool)
    mask_handle[26:32, 24:40] = True
    depth_mm[mask_handle] = 900

    _, handle_pts = _unproject_opencv_cloud(depth_mm / 1000.0, 45.0, T_bc, mask=mask_handle)
    h_center = 0.5 * (np.percentile(handle_pts, 3, axis=0) + np.percentile(handle_pts, 97, axis=0))
    n_out = _estimate_outward_normal_xy(handle_pts, h_center, T_bc[:3, 3])
    assert abs(n_out[2]) < 1e-12
    assert float(np.dot(n_out[:2], (T_bc[:2, 3] - h_center[:2]))) > 0.0

    T_init = np.eye(4, dtype=np.float64)
    T_init[:3, :3] = _tool_down()
    T_init[:3, 3] = [0.40, 0.0, 0.30]

    bot_srv, bot_url, state = _make_mock_port(T_init, T_bc, depth_mm)
    # Return 0 CGN grasps to exercise the outward-normal geometric handle fallback too.
    cgn_srv, cgn_url = _make_mock_cgn(lambda _req: [])
    try:
        sam = _MockSam3([("drawer handle", 0.85, mask_handle)])
        rt = GraspNetRuntime(Direct6DoFPort(bot_url), sam, GraspNetClient(cgn_url))
        obs = rt.observe(["drawer handle"])
        hid = obs["objects"][0]["id"]
        res = rt.open_articulated(hid, pull_dist_m=0.20)
        assert res["ok"] is True, res
        assert res["pulled_m"] >= 0.18
        assert res["mode"] == "geometric_handle"
    finally:
        bot_srv.shutdown()
        cgn_srv.shutdown()


def test_render_crop_grid_and_low_recall_fallback():
    T_bc = np.eye(4, dtype=np.float64)
    T_bc[:3, :3] = matrix_from_quat([0.0, -0.333168, 0.0, 0.942868]) @ R_ST_FROM_CV
    T_bc[:3, 3] = [1.3186, 0.0, 0.6983]

    depth_mm = np.full((64, 64), 2500, dtype=np.uint16)
    m_basket = np.zeros((64, 64), dtype=bool)
    m_basket[10:22, 10:22] = True
    depth_mm[m_basket] = 1000
    m_can = np.zeros((64, 64), dtype=bool)
    m_can[24:36, 24:36] = True
    depth_mm[m_can] = 1000
    m_box = np.zeros((64, 64), dtype=bool)
    m_box[38:50, 38:50] = True
    depth_mm[m_box] = 1000

    T_init = np.eye(4, dtype=np.float64)
    T_init[:3, :3] = _tool_down()
    T_init[:3, 3] = [0.40, 0.0, 0.30]

    bot_srv, bot_url, _state = _make_mock_port(T_init, T_bc, depth_mm)
    cgn_srv, cgn_url = _make_mock_cgn(lambda _req: [])
    try:
        # Specific prompt "cream cheese" returns 0; fallback generic nouns "can" & "box" recover them.
        sam = _MockSam3([("basket", 0.90, m_basket), ("can", 0.50, m_can), ("box", 0.48, m_box)])
        rt = GraspNetRuntime(Direct6DoFPort(bot_url), sam, GraspNetClient(cgn_url))
        obs = rt.observe(["cream cheese", "basket"])
        assert len(obs["objects"]) == 3
        labels = {o["label"] for o in obs["objects"]}
        assert {"basket", "can", "box"} <= labels
        assert obs["crop_grid_rgb"] is not None
        assert obs["crop_grid_rgb"].ndim == 3 and obs["crop_grid_rgb"].shape[2] == 3
    finally:
        bot_srv.shutdown()
        cgn_srv.shutdown()


def test_pick_geometric_fallback_for_small_flat_box():
    T_bc = np.eye(4, dtype=np.float64)
    T_bc[:3, :3] = matrix_from_quat([0.0, -0.333168, 0.0, 0.942868]) @ R_ST_FROM_CV
    T_bc[:3, 3] = [1.3186, 0.0, 0.6983]

    depth_mm = np.full((64, 64), 2500, dtype=np.uint16)
    m_flat = np.zeros((64, 64), dtype=bool)
    m_flat[30:35, 26:38] = True
    depth_mm[m_flat] = 1000

    T_init = np.eye(4, dtype=np.float64)
    T_init[:3, :3] = _tool_down()
    T_init[:3, 3] = [0.40, 0.0, 0.30]

    bot_srv, bot_url, _state = _make_mock_port(T_init, T_bc, depth_mm)
    # CGN returns 0 grasps -> small flat box must use minor-axis top-down geometric fallback.
    cgn_srv, cgn_url = _make_mock_cgn(lambda _req: [])
    try:
        sam = _MockSam3([("box", 0.85, m_flat)])
        rt = GraspNetRuntime(Direct6DoFPort(bot_url), sam, GraspNetClient(cgn_url))
        obs = rt.observe(["box", "can", "bottle"])
        assert len(obs["objects"]) == 1
        # Ensure flat height satisfies geometric fallback threshold.
        rt.objects[0].size[2] = 0.030
        res = rt.pick(0)
        assert res["ok"] is True, res
        assert res["stats"].get("geometric_fallback") is True
    finally:
        bot_srv.shutdown()
        cgn_srv.shutdown()


def test_flat_object_arms_minor_axis_fallback_after_cgn_misses():
    T_bc = np.eye(4, dtype=np.float64)
    T_bc[:3, :3] = matrix_from_quat([0.0, -0.333168, 0.0, 0.942868]) @ R_ST_FROM_CV
    T_bc[:3, 3] = [1.3186, 0.0, 0.6983]

    depth_mm = np.full((64, 64), 2500, dtype=np.uint16)
    m_flat = np.zeros((64, 64), dtype=bool)
    m_flat[30:35, 26:38] = True
    depth_mm[m_flat] = 1000

    _, flat_pts = _unproject_opencv_cloud(depth_mm / 1000.0, 45.0, T_bc, mask=m_flat)
    fc = 0.5 * (np.percentile(flat_pts, 3, axis=0) + np.percentile(flat_pts, 97, axis=0))
    T_c1 = np.eye(4, dtype=np.float64)
    T_c1[:3, :3] = _tool_down()
    T_c1[:3, 3] = fc + np.array([0.03, 0.0, 0.01])
    T_c2 = T_c1.copy()
    T_c2[:3, 3] = fc + np.array([-0.03, 0.0, 0.01])

    T_init = np.eye(4, dtype=np.float64)
    T_init[:3, :3] = _tool_down()
    T_init[:3, 3] = [0.40, 0.0, 0.30]

    bot_srv, bot_url, _state = _make_mock_port(T_init, T_bc, depth_mm)
    cgn_srv, cgn_url = _make_mock_cgn(lambda _req: [T_c1, T_c2])
    try:
        sam = _MockSam3([("box", 0.85, m_flat)])
        rt = GraspNetRuntime(Direct6DoFPort(bot_url), sam, GraspNetClient(cgn_url))
        obs = rt.observe(["box", "can", "bottle"])
        assert len(obs["objects"]) == 1
        rt.objects[0].size[2] = 0.030
        res = rt.pick(0)
        assert res["ok"] is True, res
        assert res["stats"].get("minor_axis_fallback_armed") is True
    finally:
        bot_srv.shutdown()
        cgn_srv.shutdown()
