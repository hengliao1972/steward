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
    _camera_horizontal_axes,
    _estimate_outward_normal_xy,
    _unproject_opencv_cloud,
    render_coord_grid,
    render_som_image,
)
from steward.math3d import matrix_from_quat


def _tool_down() -> np.ndarray:
    return np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, -1.0]], dtype=np.float64)


class _MockSam3:
    def __init__(self, masks: list[tuple[str, float, np.ndarray]]):
        self._masks = masks

    def segment(self, png: bytes, prompts: list[str], threshold: float):
        return [m for m in self._masks if m[0] in prompts and m[1] >= threshold]


def _make_mock_port(
    T_init: np.ndarray,
    T_bc: np.ndarray,
    depth_mm: np.ndarray,
    fovy: float = 45.0,
    *,
    wrist_T_bc: np.ndarray | None = None,
    wrist_depth_mm: np.ndarray | None = None,
    wrist_rgb: np.ndarray | None = None,
    wrist_fovy: float | None = None,
):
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
    w_T_bc = T_bc if wrist_T_bc is None else wrist_T_bc
    w_depth = depth_mm if wrist_depth_mm is None else wrist_depth_mm
    w_fovy = float(fovy if wrist_fovy is None else wrist_fovy)
    wh, ww = w_depth.shape
    w_rgb = np.full((wh, ww, 3), 140, dtype=np.uint8) if wrist_rgb is None else wrist_rgb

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
                            "camera_to_base": w_T_bc.tolist(),
                            "fovy": w_fovy,
                            "width": ww,
                            "height": wh,
                        },
                    },
                })
            if path == "/sensors/rgbd":
                qs = parse_qs(urlparse(self.path).query)
                cam = (qs.get("camera") or ["agentview"])[0]
                if cam == "robot0_eye_in_hand":
                    c_rgb, c_depth, c_fovy = w_rgb, w_depth, w_fovy
                else:
                    c_rgb, c_depth, c_fovy = rgb, depth_mm, fovy
                buf = io.BytesIO()
                np.savez_compressed(
                    buf,
                    camera=np.array(cam),
                    rgb=c_rgb,
                    depth=c_depth,
                    fovy=np.float32(c_fovy),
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
            raw = self.rfile.read(n) or b"{}"
            if "octet-stream" in (self.headers.get("Content-Type") or ""):
                npz = np.load(io.BytesIO(raw), allow_pickle=False)
                req = json.loads(str(npz["opts"].item())) if "opts" in npz.files else {}
                req["scene_pts_cam"] = npz["scene_pts_cam"].tolist()
                req["obj_pts_cam"] = npz["obj_pts_cam"].tolist() if "obj_pts_cam" in npz.files else None
                req["T_base_cam"] = npz["T_base_cam"].tolist()
            else:
                req = json.loads(raw)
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
        held_off = rt.held_obj_offset_tcp.copy()
        assert float(np.linalg.norm(held_off[:2])) > 0.03

        res_place = rt.place(plate_id, mode="on")
        assert res_place["ok"] is True, res_place
        assert state["release_tcp"] is not None
        # Rim offset must shift release TCP exactly by -(R_place @ held_obj_offset_tcp) relative to plate center.
        expected_xy = plate_center[:2] - (state["T"][:3, :3] @ held_off)[:2]
        assert float(np.linalg.norm(np.asarray(state["release_tcp"][:2]) - expected_xy)) < 0.006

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
        assert res["stats"].get("cgn_raw") == 0
        assert res["stats"].get("geo_raw", 0) >= 1
        assert res["attempts"][0]["source"].startswith("geometric_")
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
        assert res["stats"].get("cgn_raw") == 2
        assert res["stats"].get("geo_raw", 0) >= 1
        pca_raw = int(res["stats"].get("tilt_raw", 0)) + int(res["stats"].get("side_raw", 0))
        assert res["stats"]["raw"] == res["stats"]["cgn_raw"] + res["stats"]["geo_raw"] + pca_raw
    finally:
        bot_srv.shutdown()
        cgn_srv.shutdown()


def test_img_xy_and_relative_place_right():
    T_bc = np.eye(4, dtype=np.float64)
    T_bc[:3, :3] = matrix_from_quat([0.0, -0.333168, 0.0, 0.942868]) @ R_ST_FROM_CV
    T_bc[:3, 3] = [1.3186, 0.0, 0.6983]

    depth_mm = np.full((64, 64), 2500, dtype=np.uint16)
    m_obj = np.zeros((64, 64), dtype=bool)
    m_obj[24:34, 16:26] = True
    depth_mm[m_obj] = 1000
    m_plate = np.zeros((64, 64), dtype=bool)
    m_plate[26:38, 34:46] = True
    depth_mm[m_plate] = 1050

    _, obj_pts = _unproject_opencv_cloud(depth_mm / 1000.0, 45.0, T_bc, mask=m_obj)
    obj_c = 0.5 * (np.percentile(obj_pts, 3, axis=0) + np.percentile(obj_pts, 97, axis=0))
    T_grasp = np.eye(4, dtype=np.float64)
    T_grasp[:3, :3] = _tool_down()
    T_grasp[:3, 3] = obj_c

    T_init = np.eye(4, dtype=np.float64)
    T_init[:3, :3] = _tool_down()
    T_init[:3, 3] = [0.40, 0.0, 0.30]

    bot_srv, bot_url, state = _make_mock_port(T_init, T_bc, depth_mm)
    cgn_srv, cgn_url = _make_mock_cgn(lambda _req: [T_grasp])
    try:
        sam = _MockSam3([("pudding", 0.92, m_obj), ("plate", 0.90, m_plate)])
        rt = GraspNetRuntime(Direct6DoFPort(bot_url), sam, GraspNetClient(cgn_url))
        obs = rt.observe(["pudding", "plate"])
        by_lbl = {o["label"]: o for o in obs["objects"]}
        assert "img_xy" in by_lbl["pudding"] and "img_xy" in by_lbl["plate"]
        assert by_lbl["pudding"]["img_xy"][0] < by_lbl["plate"]["img_xy"][0]

        pudding_id = by_lbl["pudding"]["id"]
        plate_id = by_lbl["plate"]["id"]
        plate_c = rt.objects[plate_id].center.copy()
        right_xy, _ = _camera_horizontal_axes(T_bc)

        assert rt.pick(pudding_id)["ok"] is True
        res = rt.place(plate_id, mode="right")
        assert res["ok"] is True and res["mode"] == "right"
        assert state["release_tcp"] is not None
        delta_xy = state["release_tcp"][:2] - plate_c[:2]
        assert float(np.dot(delta_xy, right_xy)) > 0.06
    finally:
        bot_srv.shutdown()
        cgn_srv.shutdown()


def test_place_on_occupied_surface_shifts_to_free_spot():
    T_bc = np.eye(4, dtype=np.float64)
    T_bc[:3, :3] = matrix_from_quat([0.0, -0.333168, 0.0, 0.942868]) @ R_ST_FROM_CV
    T_bc[:3, 3] = [1.3186, 0.0, 0.6983]

    depth_mm = np.full((64, 64), 2500, dtype=np.uint16)
    m_pot = np.zeros((64, 64), dtype=bool)
    m_pot[16:26, 16:26] = True
    depth_mm[m_pot] = 1000
    m_stove = np.zeros((64, 64), dtype=bool)
    m_stove[28:48, 28:48] = True
    depth_mm[m_stove] = 1050

    _, pot_pts = _unproject_opencv_cloud(depth_mm / 1000.0, 45.0, T_bc, mask=m_pot)
    pot_c = 0.5 * (np.percentile(pot_pts, 3, axis=0) + np.percentile(pot_pts, 97, axis=0))
    T_grasp = np.eye(4, dtype=np.float64)
    T_grasp[:3, :3] = _tool_down()
    T_grasp[:3, 3] = pot_c

    T_init = np.eye(4, dtype=np.float64)
    T_init[:3, :3] = _tool_down()
    T_init[:3, 3] = [0.40, 0.0, 0.30]

    bot_srv, bot_url, state = _make_mock_port(T_init, T_bc, depth_mm)
    cgn_srv, cgn_url = _make_mock_cgn(lambda _req: [T_grasp])
    try:
        sam = _MockSam3([("moka pot", 0.90, m_pot), ("stove", 0.88, m_stove)])
        rt = GraspNetRuntime(Direct6DoFPort(bot_url), sam, GraspNetClient(cgn_url))
        obs = rt.observe(["moka pot", "stove"])
        pot_id = next(o["id"] for o in obs["objects"] if o["label"] == "moka pot")
        stove_id = next(o["id"] for o in obs["objects"] if o["label"] == "stove")

        stove = rt.objects[stove_id]
        # Make stove wide and place a simulated first moka pot blocking the exact center.
        gx, gy = np.meshgrid(np.linspace(-0.12, 0.12, 8), np.linspace(-0.12, 0.12, 8))
        stove_pts = np.column_stack([
            stove.center[0] + gx.ravel(),
            stove.center[1] + gy.ravel(),
            np.full(gx.size, stove.top_z, dtype=np.float64),
        ])
        stove.pts_base = stove_pts
        stove.size = np.array([0.24, 0.24, 0.05], dtype=np.float64)
        occ_rng = np.random.default_rng(7)
        occ_pts = np.column_stack([
            stove.center[0] + occ_rng.uniform(-0.015, 0.015, 40),
            stove.center[1] + occ_rng.uniform(-0.015, 0.015, 40),
            stove.top_z + occ_rng.uniform(0.05, 0.12, 40),
        ])
        rt.scene_pts_base = np.concatenate([rt.scene_pts_base, stove_pts, occ_pts], axis=0)

        assert rt.pick(pot_id)["ok"] is True
        res = rt.place(stove_id, mode="on")
        assert res["ok"] is True
        assert res["free_spot_shifted"] is True
        assert float(np.linalg.norm(state["release_tcp"][:2] - stove.center[:2])) > 0.03
    finally:
        bot_srv.shutdown()
        cgn_srv.shutdown()


def test_place_into_rejects_small_handle_and_inserts_horizontally_in_roofed_enclosure():
    T_bc = np.eye(4, dtype=np.float64)
    T_bc[:3, :3] = matrix_from_quat([0.0, -0.333168, 0.0, 0.942868]) @ R_ST_FROM_CV
    T_bc[:3, 3] = [1.3186, 0.0, 0.6983]

    depth_mm = np.full((64, 64), 2500, dtype=np.uint16)
    m_mug = np.zeros((64, 64), dtype=bool)
    m_mug[18:28, 18:28] = True
    depth_mm[m_mug] = 1000
    m_handle = np.zeros((64, 64), dtype=bool)
    m_handle[30:35, 30:38] = True
    depth_mm[m_handle] = 950
    m_mw = np.zeros((64, 64), dtype=bool)
    m_mw[24:46, 36:56] = True
    depth_mm[m_mw] = 1100

    _, mug_pts = _unproject_opencv_cloud(depth_mm / 1000.0, 45.0, T_bc, mask=m_mug)
    mug_c = 0.5 * (np.percentile(mug_pts, 3, axis=0) + np.percentile(mug_pts, 97, axis=0))
    T_grasp = np.eye(4, dtype=np.float64)
    T_grasp[:3, :3] = _tool_down()
    T_grasp[:3, 3] = mug_c

    T_init = np.eye(4, dtype=np.float64)
    T_init[:3, :3] = _tool_down()
    T_init[:3, 3] = [0.40, 0.0, 0.30]

    bot_srv, bot_url, state = _make_mock_port(T_init, T_bc, depth_mm)
    cgn_srv, cgn_url = _make_mock_cgn(lambda _req: [T_grasp])
    try:
        sam = _MockSam3([("mug", 0.90, m_mug), ("microwave handle", 0.85, m_handle), ("microwave", 0.88, m_mw)])
        rt = GraspNetRuntime(Direct6DoFPort(bot_url), sam, GraspNetClient(cgn_url))
        obs = rt.observe(["mug", "microwave handle", "microwave"])
        mug_id = next(o["id"] for o in obs["objects"] if o["label"] == "mug")
        handle_id = next(o["id"] for o in obs["objects"] if o["label"] == "microwave handle")
        mw_id = next(o["id"] for o in obs["objects"] if o["label"] == "microwave")

        assert rt.pick(mug_id)["ok"] is True

        # Small handle must be rejected while keeping the mug held.
        rt.objects[handle_id].size = np.array([0.04, 0.08, 0.04], dtype=np.float64)
        bad_res = rt.place(handle_id, mode="into")
        assert bad_res["ok"] is False and "handle" in bad_res["message"].lower()
        assert rt.is_holding() is True

        # Roofed enclosure must approach horizontally from +n_out standoff.
        mw = rt.objects[mw_id]
        mw.size = np.array([0.24, 0.28, 0.24], dtype=np.float64)
        mw.top_z = mw.bottom_z + 0.24
        rng = np.random.default_rng(11)
        ceil_pts = np.column_stack([
            mw.center[0] + rng.uniform(-0.04, 0.04, 30),
            mw.center[1] + rng.uniform(-0.04, 0.04, 30),
            np.full(30, mw.bottom_z + 0.20, dtype=np.float64),
        ])
        rt.scene_pts_base = np.concatenate([rt.scene_pts_base, ceil_pts], axis=0)
        n_out = _estimate_outward_normal_xy(mw.pts_base, mw.center, T_bc[:3, 3], scene_pts_base=rt.scene_pts_base)
        state["cmds"].clear()

        ok_res = rt.place(mw_id, mode="into")
        assert ok_res["ok"] is True
        assert ok_res["horizontal_insert"] is True
        tcp_positions = [np.asarray(c["tcp"])[:3, 3] for c in state["cmds"] if "tcp" in c]
        rel_z = float(state["release_tcp"][2])
        # At least one approach pose must sit well in front of the enclosure along +n_out near release Z.
        has_front_standoff = any(
            float(np.dot(p[:2] - mw.center[:2], n_out[:2])) > 0.12 and abs(float(p[2]) - rel_z) < 0.04
            for p in tcp_positions
        )
        assert has_front_standoff
    finally:
        bot_srv.shutdown()
        cgn_srv.shutdown()


def test_toggle_control_pinch_rotate_and_tangential_sweep():
    T_bc = np.eye(4, dtype=np.float64)
    T_bc[:3, :3] = matrix_from_quat([0.0, -0.333168, 0.0, 0.942868]) @ R_ST_FROM_CV
    T_bc[:3, 3] = [1.3186, 0.0, 0.6983]

    depth_mm = np.full((64, 64), 2500, dtype=np.uint16)
    m_knob = np.zeros((64, 64), dtype=bool)
    m_knob[30:35, 30:35] = True
    depth_mm[m_knob] = 1000

    T_init = np.eye(4, dtype=np.float64)
    T_init[:3, :3] = _tool_down()
    T_init[:3, 3] = [0.40, 0.0, 0.30]

    bot_srv, bot_url, state = _make_mock_port(T_init, T_bc, depth_mm)
    cgn_srv, cgn_url = _make_mock_cgn(lambda _req: [])
    try:
        sam = _MockSam3([("stove knob", 0.90, m_knob)])
        rt = GraspNetRuntime(Direct6DoFPort(bot_url), sam, GraspNetClient(cgn_url))
        obs = rt.observe(["stove knob"])
        kid = obs["objects"][0]["id"]
        right_xy, _ = _camera_horizontal_axes(T_bc)

        # Phase A: pinch & rotate when holding.
        res_on = rt.toggle_control(kid, state="on")
        assert res_on["ok"] is True and res_on["mode"] == "pinch_rotate"
        assert res_on["skill"] == "turn_on"

        # Phase B: tangential sweep fallback when knob wasn't pinched; off reverses sweep direction.
        rt.is_holding = lambda: False
        state["cmds"].clear()
        res_sw_on = rt.toggle_control(kid, state="on")
        assert res_sw_on["ok"] is True and res_sw_on["mode"] == "tangential_sweep"
        pts_on = [np.asarray(c["tcp"])[:3, 3] for c in state["cmds"] if "tcp" in c]
        max_on = max(float(np.dot(p[:2] - rt.objects[kid].center[:2], right_xy)) for p in pts_on)
        min_on = min(float(np.dot(p[:2] - rt.objects[kid].center[:2], right_xy)) for p in pts_on)
        assert max_on > 0.04 and min_on < -0.03

        state["cmds"].clear()
        res_sw_off = rt.toggle_control(kid, state="off")
        assert res_sw_off["ok"] is True and res_sw_off["skill"] == "turn_off"
        pts_off = [np.asarray(c["tcp"])[:3, 3] for c in state["cmds"] if "tcp" in c]
        # Verify final low sweep endpoint is on the -right_xy side for turn_off.
        low_off = [p for p in pts_off if p[2] < rt.objects[kid].top_z + 0.02]
        assert float(np.dot(low_off[-1][:2] - rt.objects[kid].center[:2], right_xy)) < -0.03
    finally:
        bot_srv.shutdown()
        cgn_srv.shutdown()


def test_pick_relaxed_retry_and_tall_object_geometric_fallback():
    T_bc = np.eye(4, dtype=np.float64)
    T_bc[:3, :3] = matrix_from_quat([0.0, -0.333168, 0.0, 0.942868]) @ R_ST_FROM_CV
    T_bc[:3, 3] = [1.3186, 0.0, 0.6983]

    depth_mm = np.full((64, 64), 2500, dtype=np.uint16)
    m_tall = np.zeros((64, 64), dtype=bool)
    m_tall[26:38, 28:36] = True
    depth_mm[m_tall] = 1000

    T_init = np.eye(4, dtype=np.float64)
    T_init[:3, :3] = _tool_down()
    T_init[:3, 3] = [0.40, 0.0, 0.30]

    bot_srv, bot_url, _state = _make_mock_port(T_init, T_bc, depth_mm)
    cgn_srv, cgn_url = _make_mock_cgn(lambda _req: [])
    try:
        sam = _MockSam3([("box", 0.85, m_tall)])
        rt = GraspNetRuntime(Direct6DoFPort(bot_url), sam, GraspNetClient(cgn_url))
        obs = rt.observe(["box"])
        assert len(obs["objects"]) == 1
        rt.objects[0].size = np.array([0.06, 0.07, 0.08], dtype=np.float64)
        res = rt.pick(0)
        assert res["ok"] is True, res
        assert res["stats"].get("cgn_raw") == 0
        assert res["stats"].get("geo_raw", 0) >= 1
        assert res["attempts"][0]["source"].startswith("geometric_")
    finally:
        bot_srv.shutdown()
        cgn_srv.shutdown()


def test_observe_preserves_persistent_ids_and_filters_huge_background_mask():
    T_bc = np.eye(4, dtype=np.float64)
    T_bc[:3, :3] = matrix_from_quat([0.0, -0.333168, 0.0, 0.942868]) @ R_ST_FROM_CV
    T_bc[:3, 3] = [1.3186, 0.0, 0.6983]

    depth_mm = np.full((64, 64), 2500, dtype=np.uint16)
    m_table = np.zeros((64, 64), dtype=bool)
    m_table[16:64, :] = True  # 75% of image -> must be dropped
    m_left = np.zeros((64, 64), dtype=bool)
    m_left[24:34, 10:20] = True
    depth_mm[m_left] = 1000
    m_right = np.zeros((64, 64), dtype=bool)
    m_right[24:34, 42:52] = True
    depth_mm[m_right] = 1050

    T_init = np.eye(4, dtype=np.float64)
    T_init[:3, :3] = _tool_down()
    T_init[:3, 3] = [0.40, 0.0, 0.30]

    bot_srv, bot_url, _state = _make_mock_port(T_init, T_bc, depth_mm)
    cgn_srv, cgn_url = _make_mock_cgn(lambda _req: [])
    try:
        sam1 = _MockSam3([("table", 0.99, m_table), ("left mug", 0.92, m_left), ("right mug", 0.85, m_right)])
        rt = GraspNetRuntime(Direct6DoFPort(bot_url), sam1, GraspNetClient(cgn_url))
        obs1 = rt.observe(["table", "left mug", "right mug"])
        labels1 = {o["label"]: o["id"] for o in obs1["objects"]}
        assert "table" not in labels1
        assert set(labels1.keys()) == {"left mug", "right mug"}

        # Second observe with swapped scores / ordering must preserve exact same persistent IDs.
        rt.sam_client = _MockSam3([("table", 0.99, m_table), ("right mug", 0.95, m_right), ("left mug", 0.80, m_left)])
        obs2 = rt.observe(["table", "left mug", "right mug"])
        labels2 = {o["label"]: o["id"] for o in obs2["objects"]}
        assert labels2 == labels1
    finally:
        bot_srv.shutdown()
        cgn_srv.shutdown()


def test_observe_filters_out_of_workspace_background_objects():
    T_bc = np.eye(4, dtype=np.float64)
    T_bc[:3, :3] = matrix_from_quat([0.0, -0.333168, 0.0, 0.942868]) @ R_ST_FROM_CV
    T_bc[:3, 3] = [1.3186, 0.0, 0.6983]

    depth_mm = np.full((64, 64), 2500, dtype=np.uint16)
    m_table_obj = np.zeros((64, 64), dtype=bool)
    m_table_obj[28:38, 26:36] = True
    depth_mm[m_table_obj] = 1000  # inside workspace
    m_bg_wall = np.zeros((64, 64), dtype=bool)
    m_bg_wall[4:14, 24:38] = True
    depth_mm[m_bg_wall] = 2200  # behind robot pedestal (x < 0)

    T_init = np.eye(4, dtype=np.float64)
    T_init[:3, :3] = _tool_down()
    T_init[:3, 3] = [0.40, 0.0, 0.30]

    bot_srv, bot_url, _state = _make_mock_port(T_init, T_bc, depth_mm)
    cgn_srv, cgn_url = _make_mock_cgn(lambda _req: [])
    try:
        sam = _MockSam3([("bowl", 0.92, m_table_obj), ("wall cabinet", 0.95, m_bg_wall)])
        rt = GraspNetRuntime(Direct6DoFPort(bot_url), sam, GraspNetClient(cgn_url))
        obs = rt.observe(["bowl", "wall cabinet"])
        labels = [o["label"] for o in obs["objects"]]
        assert "bowl" in labels
        assert "wall cabinet" not in labels
    finally:
        bot_srv.shutdown()
        cgn_srv.shutdown()


def test_estimate_outward_normal_points_away_from_neighbor_cabinet_mass():
    rng = np.random.default_rng(19)
    # Square drawer centered at (0.5, 0.2, 0.15) with cabinet body on its -Y side.
    drawer_pts = np.column_stack([
        0.5 + rng.uniform(-0.04, 0.04, 40),
        0.2 + rng.uniform(-0.04, 0.04, 40),
        0.15 + rng.uniform(-0.03, 0.03, 40),
    ])
    drawer_center = np.array([0.5, 0.2, 0.15], dtype=np.float64)
    cab_pts = np.column_stack([
        0.5 + rng.uniform(-0.08, 0.08, 80),
        0.02 + rng.uniform(-0.06, 0.06, 80),
        0.15 + rng.uniform(-0.05, 0.10, 80),
    ])
    # Dense tabletop floor points on the +Y side must NOT corrupt the elevated cabinet mass normal.
    table_pts = np.column_stack([
        0.5 + rng.uniform(-0.20, 0.20, 120),
        0.35 + rng.uniform(-0.10, 0.10, 120),
        np.full(120, 0.0, dtype=np.float64),
    ])
    scene_pts = np.concatenate([cab_pts, table_pts], axis=0)
    cam_pos = np.array([1.3, 0.2, 0.7], dtype=np.float64)  # camera looks along -X (orthogonal to slide axis +Y!)
    n_out = _estimate_outward_normal_xy(drawer_pts, drawer_center, cam_pos, scene_pts_base=scene_pts)
    assert n_out[1] > 0.9
    assert abs(n_out[0]) < 0.25


def test_wide_bowl_does_not_arm_center_minor_axis_fallback():
    T_bc = np.eye(4, dtype=np.float64)
    T_bc[:3, :3] = matrix_from_quat([0.0, -0.333168, 0.0, 0.942868]) @ R_ST_FROM_CV
    T_bc[:3, 3] = [1.3186, 0.0, 0.6983]

    depth_mm = np.full((64, 64), 2500, dtype=np.uint16)
    m_obj = np.zeros((64, 64), dtype=bool)
    m_obj[26:36, 26:36] = True
    depth_mm[m_obj] = 1000

    _, obj_pts = _unproject_opencv_cloud(depth_mm / 1000.0, 45.0, T_bc, mask=m_obj)
    obj_c = 0.5 * (np.percentile(obj_pts, 3, axis=0) + np.percentile(obj_pts, 97, axis=0))
    T_grasp = np.eye(4, dtype=np.float64)
    T_grasp[:3, :3] = _tool_down()
    T_grasp[:3, 3] = obj_c

    T_init = np.eye(4, dtype=np.float64)
    T_init[:3, :3] = _tool_down()
    T_init[:3, 3] = [0.40, 0.0, 0.34]

    bot_srv, bot_url, _state = _make_mock_port(T_init, T_bc, depth_mm)
    cgn_srv, cgn_url = _make_mock_cgn(lambda _req: [T_grasp])
    try:
        sam = _MockSam3([("bowl", 0.90, m_obj)])
        rt = GraspNetRuntime(Direct6DoFPort(bot_url), sam, GraspNetClient(cgn_url))
        rt.observe(["bowl"])
        rt.objects[0].size = np.array([0.22, 0.22, 0.03], dtype=np.float64)
        res_wide = rt.pick(0)
        assert res_wide["ok"] is True
        assert not res_wide["stats"].get("minor_axis_fallback_armed")
    finally:
        bot_srv.shutdown()
        cgn_srv.shutdown()


class _PerViewMockSam3:
    """Return distinct masks based on the top-left RGB pixel tag of each camera image."""

    def __init__(self, pri_masks: list[tuple[str, float, np.ndarray]], wri_masks: list[tuple[str, float, np.ndarray]]):
        self.pri_masks = pri_masks
        self.wri_masks = wri_masks

    def segment(self, png: bytes, prompts: list[str], threshold: float):
        from PIL import Image

        arr = np.asarray(Image.open(io.BytesIO(png)))
        src = self.wri_masks if int(arr[0, 0, 0]) < 150 else self.pri_masks
        return [m for m in src if m[0] in prompts and m[1] >= threshold]


def test_dual_view_fuses_matching_object_clouds_and_preserves_single_id():
    T_bc_pri = np.eye(4, dtype=np.float64)
    T_bc_pri[:3, :3] = matrix_from_quat([0.0, -0.333168, 0.0, 0.942868]) @ R_ST_FROM_CV
    T_bc_pri[:3, 3] = [1.3186, 0.0, 0.6983]

    # Wrist camera hovering above the object looking straight down (-Z_base = +Z_cv).
    T_bc_wri = np.eye(4, dtype=np.float64)
    T_bc_wri[:3, :3] = np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, -1.0]], dtype=np.float64)
    depth_pri = np.full((64, 64), 2500, dtype=np.uint16)
    m_pri = np.zeros((64, 64), dtype=bool)
    m_pri[26:36, 26:36] = True
    depth_pri[m_pri] = 1000
    _, obj_pri_pts = _unproject_opencv_cloud(depth_pri / 1000.0, 45.0, T_bc_pri, mask=m_pri)
    obj_c = np.median(obj_pri_pts, axis=0)
    T_bc_wri[:3, 3] = [obj_c[0], obj_c[1], obj_c[2] + 0.35]

    depth_wri = np.full((64, 64), 1200, dtype=np.uint16)
    m_wri = np.zeros((64, 64), dtype=bool)
    m_wri[26:38, 26:38] = True
    depth_wri[m_wri] = 350  # matches obj_c[2] exactly!

    T_init = np.eye(4, dtype=np.float64)
    T_init[:3, :3] = _tool_down()
    T_init[:3, 3] = [0.20, 0.25, 0.45]

    bot_srv, bot_url, _state = _make_mock_port(
        T_init, T_bc_pri, depth_pri, fovy=45.0,
        wrist_T_bc=T_bc_wri, wrist_depth_mm=depth_wri, wrist_fovy=60.0,
    )
    cgn_srv, cgn_url = _make_mock_cgn(lambda _req: [])
    try:
        sam = _PerViewMockSam3([("bowl", 0.88, m_pri)], [("bowl", 0.92, m_wri)])
        rt = GraspNetRuntime(Direct6DoFPort(bot_url), sam, GraspNetClient(cgn_url), enable_dual_view=True)
        obs = rt.observe(["bowl"])
        assert obs["dual_view"] is True
        assert len(obs["objects"]) == 1
        obj_info = obs["objects"][0]
        assert obj_info["views"] == ["agentview", "robot0_eye_in_hand"]
        assert obs["wrist_som_rgb"] is not None and obs["wrist_som_rgb"].shape == (64, 64, 3)
        assert obs["som_rgb"].shape == (64, 64, 3)
    finally:
        bot_srv.shutdown()
        cgn_srv.shutdown()


def test_dual_view_recovers_arm_occluded_wrist_only_object_and_picks_it():
    T_bc_pri = np.eye(4, dtype=np.float64)
    T_bc_pri[:3, :3] = matrix_from_quat([0.0, -0.333168, 0.0, 0.942868]) @ R_ST_FROM_CV
    T_bc_pri[:3, 3] = [1.3186, 0.0, 0.6983]

    # Place an object at [0.50, 0.05, 0.05], visible to wrist camera straight down.
    T_bc_wri = np.eye(4, dtype=np.float64)
    T_bc_wri[:3, :3] = np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, -1.0]], dtype=np.float64)
    T_bc_wri[:3, 3] = [0.50, 0.05, 0.40]

    depth_pri = np.full((64, 64), 2500, dtype=np.uint16)
    depth_wri = np.full((64, 64), 1200, dtype=np.uint16)
    m_wri = np.zeros((64, 64), dtype=bool)
    m_wri[26:38, 26:38] = True
    depth_wri[m_wri] = 350

    _, w_pts = _unproject_opencv_cloud(depth_wri / 1000.0, 60.0, T_bc_wri, mask=m_wri)
    w_c = 0.5 * (np.percentile(w_pts, 3, axis=0) + np.percentile(w_pts, 97, axis=0))
    T_grasp = np.eye(4, dtype=np.float64)
    T_grasp[:3, :3] = _tool_down()
    T_grasp[:3, 3] = w_c

    T_init = np.eye(4, dtype=np.float64)
    T_init[:3, :3] = _tool_down()
    T_init[:3, 3] = [0.25, -0.25, 0.40]

    bot_srv, bot_url, _state = _make_mock_port(
        T_init, T_bc_pri, depth_pri, fovy=45.0,
        wrist_T_bc=T_bc_wri, wrist_depth_mm=depth_wri, wrist_fovy=60.0,
    )
    cgn_srv, cgn_url = _make_mock_cgn(lambda _req: [T_grasp])
    try:
        # Primary camera is occluded and detects NOTHING; wrist camera recovers the mug.
        sam = _PerViewMockSam3([], [("yellow mug", 0.89, m_wri)])
        rt = GraspNetRuntime(Direct6DoFPort(bot_url), sam, GraspNetClient(cgn_url), enable_dual_view=True)
        obs = rt.observe(["yellow mug"])
        assert len(obs["objects"]) == 1
        oid = obs["objects"][0]["id"]
        assert obs["objects"][0]["views"] == ["robot0_eye_in_hand"]
        assert rt.objects[oid].primary_projected is True
        assert rt.objects[oid].wrist_box_xyxy is not None
        assert obs["crop_grid_rgb"] is not None
        assert rt.scene_pts_cv.shape[0] > 0

        res = rt.pick(oid)
        assert res["ok"] is True, res
    finally:
        bot_srv.shutdown()
        cgn_srv.shutdown()


def test_dual_view_filters_gripper_and_held_object_from_wrist_detections():
    T_bc_pri = np.eye(4, dtype=np.float64)
    T_bc_pri[:3, :3] = matrix_from_quat([0.0, -0.333168, 0.0, 0.942868]) @ R_ST_FROM_CV
    T_bc_pri[:3, 3] = [1.3186, 0.0, 0.6983]

    T_bc_wri = np.eye(4, dtype=np.float64)
    T_bc_wri[:3, :3] = np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, -1.0]], dtype=np.float64)
    T_bc_wri[:3, 3] = [0.50, 0.05, 0.40]

    depth_pri = np.full((64, 64), 2500, dtype=np.uint16)
    depth_wri = np.full((64, 64), 1200, dtype=np.uint16)
    m_grip = np.zeros((64, 64), dtype=bool)
    m_grip[26:38, 26:38] = True
    depth_wri[m_grip] = 180  # 0.50, 0.05, 0.22 -> right at TCP/held object!

    T_init = np.eye(4, dtype=np.float64)
    T_init[:3, :3] = _tool_down()
    T_init[:3, 3] = [0.50, 0.05, 0.22]

    bot_srv, bot_url, _state = _make_mock_port(
        T_init, T_bc_pri, depth_pri, fovy=45.0,
        wrist_T_bc=T_bc_wri, wrist_depth_mm=depth_wri, wrist_fovy=60.0,
    )
    cgn_srv, cgn_url = _make_mock_cgn(lambda _req: [])
    try:
        sam = _PerViewMockSam3([], [("cup", 0.91, m_grip)])
        rt = GraspNetRuntime(Direct6DoFPort(bot_url), sam, GraspNetClient(cgn_url), enable_dual_view=True)
        # Case 1: open gripper -> points inside [-0.18, 0.025] Z_tcp are dropped.
        obs_open = rt.observe(["cup"])
        assert len(obs_open["objects"]) == 0

        # Case 2: holding object just in front of TCP (+0.04m along +Z_tcp) -> also dropped.
        depth_wri[m_grip] = 220  # Z = 0.18 (0.04m in front of TCP at 0.22)
        rt.port.command({"gripper": "close"})
        rt.held_id = 99
        obs_hold = rt.observe(["cup"])
        assert len(obs_hold["objects"]) == 0
    finally:
        bot_srv.shutdown()
        cgn_srv.shutdown()


def test_dual_view_keeps_small_object_on_large_support_separate():
    T_bc_pri = np.eye(4, dtype=np.float64)
    T_bc_pri[:3, :3] = matrix_from_quat([0.0, -0.333168, 0.0, 0.942868]) @ R_ST_FROM_CV
    T_bc_pri[:3, 3] = [1.3186, 0.0, 0.6983]

    # Large support visible in primary camera (center ~ [0.50, 0.0, 0.05], wide XY ~ 0.30m).
    depth_pri = np.full((64, 64), 2500, dtype=np.uint16)
    m_support = np.zeros((64, 64), dtype=bool)
    m_support[20:44, 16:48] = True
    depth_pri[m_support] = 1000
    _, sup_pts = _unproject_opencv_cloud(depth_pri / 1000.0, 45.0, T_bc_pri, mask=m_support)
    sup_c = np.median(sup_pts, axis=0)

    # Small mug sitting on the same center in wrist view (tiny XY ~ 0.05m).
    T_bc_wri = np.eye(4, dtype=np.float64)
    T_bc_wri[:3, :3] = np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, -1.0]], dtype=np.float64)
    T_bc_wri[:3, 3] = [sup_c[0], sup_c[1], sup_c[2] + 0.35]
    depth_wri = np.full((64, 64), 1200, dtype=np.uint16)
    m_small = np.zeros((64, 64), dtype=bool)
    m_small[29:35, 29:35] = True
    depth_wri[m_small] = 350

    T_init = np.eye(4, dtype=np.float64)
    T_init[:3, :3] = _tool_down()
    T_init[:3, 3] = [0.20, 0.25, 0.45]

    bot_srv, bot_url, _state = _make_mock_port(
        T_init, T_bc_pri, depth_pri, fovy=45.0,
        wrist_T_bc=T_bc_wri, wrist_depth_mm=depth_wri, wrist_fovy=60.0,
    )
    cgn_srv, cgn_url = _make_mock_cgn(lambda _req: [])
    try:
        sam = _PerViewMockSam3([("tray", 0.90, m_support)], [("cup", 0.92, m_small)])
        rt = GraspNetRuntime(Direct6DoFPort(bot_url), sam, GraspNetClient(cgn_url), enable_dual_view=True)
        obs = rt.observe(["tray", "cup"])
        labels = {o["label"] for o in obs["objects"]}
        assert labels == {"tray", "cup"}, obs["objects"]
    finally:
        bot_srv.shutdown()
        cgn_srv.shutdown()


def test_observe_active_recenter_unoccludes_when_empty_handed():
    T_bc = np.eye(4, dtype=np.float64)
    T_bc[:3, :3] = matrix_from_quat([0.0, -0.333168, 0.0, 0.942868]) @ R_ST_FROM_CV
    T_bc[:3, 3] = [1.3186, 0.0, 0.6983]
    depth_mm = np.full((64, 64), 2500, dtype=np.uint16)

    T_home = np.eye(4, dtype=np.float64)
    T_home[:3, :3] = _tool_down()
    T_home[:3, 3] = [0.40, 0.0, 0.35]

    bot_srv, bot_url, state = _make_mock_port(T_home, T_bc, depth_mm)
    cgn_srv, cgn_url = _make_mock_cgn(lambda _req: [])
    try:
        rt = GraspNetRuntime(Direct6DoFPort(bot_url), _MockSam3([]), GraspNetClient(cgn_url))
        rt.observe(["cup"])
        assert rt._home_tcp is not None

        # Park arm far away -> active_recenter=True returns to home when empty-handed.
        T_far = T_home.copy()
        T_far[:3, 3] = [0.55, 0.25, 0.12]
        state["T"] = T_far.copy()
        rt.observe(["cup"], active_recenter=True)
        assert float(np.linalg.norm(state["T"][:3, 3] - T_home[:3, 3])) < 0.03

        # While holding an object, active_recenter=True must NOT move the arm.
        state["T"] = T_far.copy()
        rt.held_id = 1
        rt.observe(["cup"], active_recenter=True)
        assert float(np.linalg.norm(state["T"][:3, 3] - T_far[:3, 3])) < 1e-6
    finally:
        bot_srv.shutdown()
        cgn_srv.shutdown()


def test_dual_view_border_clipped_wrist_sliver_does_not_shift_plate_center():
    T_bc_pri = np.eye(4, dtype=np.float64)
    T_bc_pri[:3, :3] = matrix_from_quat([0.0, -0.333168, 0.0, 0.942868]) @ R_ST_FROM_CV
    T_bc_pri[:3, 3] = [1.3186, 0.0, 0.6983]

    # Unclipped wide plate in primary view.
    depth_pri = np.full((64, 64), 2500, dtype=np.uint16)
    m_pri = np.zeros((64, 64), dtype=bool)
    m_pri[24:40, 20:44] = True
    depth_pri[m_pri] = 1000
    _, pri_pts = _unproject_opencv_cloud(depth_pri / 1000.0, 45.0, T_bc_pri, mask=m_pri)
    pri_center = 0.5 * (np.percentile(pri_pts, 3, axis=0) + np.percentile(pri_pts, 97, axis=0))

    # Wrist camera shifted so only the far +X rim of the plate appears clipped at the bottom border.
    T_bc_wri = np.eye(4, dtype=np.float64)
    T_bc_wri[:3, :3] = np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, -1.0]], dtype=np.float64)
    T_bc_wri[:3, 3] = [pri_center[0] - 0.10, pri_center[1], pri_center[2] + 0.30]
    depth_wri = np.full((64, 64), 1200, dtype=np.uint16)
    m_wri = np.zeros((64, 64), dtype=bool)
    # Touches bottom border (y >= 0.86*64) -> flagged wrist_clipped=True.
    m_wri[48:64, 24:40] = True
    depth_wri[m_wri] = 300

    T_init = np.eye(4, dtype=np.float64)
    T_init[:3, :3] = _tool_down()
    T_init[:3, 3] = [0.20, 0.25, 0.45]

    bot_srv, bot_url, _state = _make_mock_port(
        T_init, T_bc_pri, depth_pri, fovy=45.0,
        wrist_T_bc=T_bc_wri, wrist_depth_mm=depth_wri, wrist_fovy=60.0,
    )
    cgn_srv, cgn_url = _make_mock_cgn(lambda _req: [])
    try:
        sam = _PerViewMockSam3([("plate", 0.90, m_pri)], [("plate", 0.92, m_wri)])
        rt = GraspNetRuntime(Direct6DoFPort(bot_url), sam, GraspNetClient(cgn_url), enable_dual_view=True)
        obs = rt.observe(["plate"])
        assert len(obs["objects"]) == 1, f"expected 1 fused plate, got {obs['objects']}"
        plate = rt.objects[obs["objects"][0]["id"]]
        assert plate.wrist_clipped is True
        # Border-clipped wrist sliver must not shift plate center significantly.
        shift_xy = float(np.linalg.norm(plate.center[:2] - pri_center[:2]))
        assert shift_xy < 0.012, f"clipped wrist sliver shifted plate center by {shift_xy*1000:.1f}mm"
    finally:
        bot_srv.shutdown()
        cgn_srv.shutdown()


def test_continuous_fly_through_move_path_and_tight_grasp_offset():
    T_bc = np.eye(4, dtype=np.float64)
    T_bc[:3, :3] = matrix_from_quat([0.0, -0.333168, 0.0, 0.942868]) @ R_ST_FROM_CV
    T_bc[:3, 3] = [1.3186, 0.0, 0.6983]

    depth_mm = np.full((64, 64), 2500, dtype=np.uint16)
    m_obj = np.zeros((64, 64), dtype=bool)
    m_obj[28:36, 28:36] = True
    depth_mm[m_obj] = 1000
    _, obj_pts = _unproject_opencv_cloud(depth_mm / 1000.0, 45.0, T_bc, mask=m_obj)
    obj_c = 0.5 * (np.percentile(obj_pts, 3, axis=0) + np.percentile(obj_pts, 97, axis=0))

    # Intentionally wild off-center grasp (+0.11m away in X) to verify held_obj_offset_tcp clamp.
    T_wild = np.eye(4, dtype=np.float64)
    T_wild[:3, :3] = _tool_down()
    T_wild[:3, 3] = obj_c + np.array([0.11, 0.0, 0.0])

    T_init = np.eye(4, dtype=np.float64)
    T_init[:3, :3] = _tool_down()
    T_init[:3, 3] = [0.35, -0.15, 0.30]

    bot_srv, bot_url, state = _make_mock_port(T_init, T_bc, depth_mm)
    cgn_srv, cgn_url = _make_mock_cgn(lambda _req: [T_wild])
    try:
        port = Direct6DoFPort(bot_url)
        # Verify continuous fly-through move_path_6dof traverses all waypoints in sequence.
        wp1 = T_init.copy(); wp1[:3, 3] = [0.40, 0.0, 0.38]
        wp2 = T_init.copy(); wp2[:3, 3] = [0.50, 0.10, 0.36]
        wp3 = T_init.copy(); wp3[:3, 3] = [0.55, 0.12, 0.25]
        ok_path = port.move_path_6dof([wp1, wp2, wp3], tol_pos=0.015)
        assert ok_path is True
        assert float(np.linalg.norm(state["T"][:3, 3] - wp3[:3, 3])) < 0.015
        assert len([c for c in state["cmds"] if "tcp" in c]) == 3

        # Now pick with wild grasp -> held_obj_offset_tcp XY must be tightly clamped to max(0.015, obj_xy_rad + 0.010).
        sam = _MockSam3([("cube", 0.90, m_obj)])
        rt = GraspNetRuntime(port, sam, GraspNetClient(cgn_url))
        obs = rt.observe(["cube"])
        cid = obs["objects"][0]["id"]
        obj = rt.objects[cid]
        res = rt.pick(cid)
        assert res["ok"] is True, res
        assert rt.held_obj_offset_tcp is not None
        max_xy = max(0.015, 0.5 * float(max(obj.size[0], obj.size[1])) + 0.010)
        assert float(np.linalg.norm(rt.held_obj_offset_tcp[:2])) <= max_xy + 1e-6
        assert -0.05 - 1e-6 <= float(rt.held_obj_offset_tcp[2]) <= 0.03 + 1e-6
    finally:
        bot_srv.shutdown()
        cgn_srv.shutdown()


def test_pre_grasp_eih_refinement_shifts_grasp_onto_close_up_object():
    T_bc_pri = np.eye(4, dtype=np.float64)
    T_bc_pri[:3, :3] = matrix_from_quat([0.0, -0.333168, 0.0, 0.942868]) @ R_ST_FROM_CV
    T_bc_pri[:3, 3] = [1.3186, 0.0, 0.6983]

    depth_pri = np.full((64, 64), 2500, dtype=np.uint16)
    m_pri = np.zeros((64, 64), dtype=bool)
    m_pri[28:36, 28:36] = True
    depth_pri[m_pri] = 1000
    _, pri_pts = _unproject_opencv_cloud(depth_pri / 1000.0, 45.0, T_bc_pri, mask=m_pri)
    obj_c = 0.5 * (np.percentile(pri_pts, 3, axis=0) + np.percentile(pri_pts, 97, axis=0))

    # Wrist close-up sees the real object shifted by (+0.018m, +0.012m) from the primary grasp estimate.
    T_bc_wri = np.eye(4, dtype=np.float64)
    T_bc_wri[:3, :3] = np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, -1.0]], dtype=np.float64)
    real_xy = obj_c[:2] + np.array([0.018, 0.012])
    T_bc_wri[:3, 3] = [real_xy[0], real_xy[1], obj_c[2] + 0.25]
    depth_wri = np.full((64, 64), 900, dtype=np.uint16)
    # Centered patch right under wrist camera at real_xy, ~0.04m tall around obj_c[2].
    depth_wri[24:40, 24:40] = 240  # z = obj_c[2] + 0.01

    T_grasp = np.eye(4, dtype=np.float64)
    T_grasp[:3, :3] = _tool_down()
    T_grasp[:3, 3] = obj_c

    T_init = np.eye(4, dtype=np.float64)
    T_init[:3, :3] = _tool_down()
    T_init[:3, 3] = [0.40, 0.0, 0.35]

    bot_srv, bot_url, _state = _make_mock_port(
        T_init, T_bc_pri, depth_pri, fovy=45.0,
        wrist_T_bc=T_bc_wri, wrist_depth_mm=depth_wri, wrist_fovy=60.0,
    )
    cgn_srv, cgn_url = _make_mock_cgn(lambda _req: [T_grasp])
    try:
        sam = _PerViewMockSam3([("box", 0.90, m_pri)], [])
        rt = GraspNetRuntime(Direct6DoFPort(bot_url), sam, GraspNetClient(cgn_url), enable_dual_view=True)
        obs = rt.observe(["box"])
        bid = obs["objects"][0]["id"]
        obj = rt.objects[bid]

        T_ref, updated_cxy, delta_mm = rt._refine_grasp_with_wrist(T_grasp, obj, False, obj.bottom_z - 0.01)
        assert updated_cxy is not None
        assert delta_mm > 5.0, f"expected EIH refinement > 5mm, got {delta_mm:.2f}mm"
        assert float(T_ref[0, 3]) > float(T_grasp[0, 3]) + 0.005
        assert float(T_ref[1, 3]) > float(T_grasp[1, 3]) + 0.005
        # Shift must respect the 25mm XY clamp.
        assert float(np.linalg.norm(T_ref[:2, 3] - T_grasp[:2, 3])) <= 0.025 + 1e-6
    finally:
        bot_srv.shutdown()
        cgn_srv.shutdown()


def test_128px_som_scaling_and_relative_sliver_threshold():
    T_bc_pri = np.eye(4, dtype=np.float64)
    T_bc_pri[:3, :3] = matrix_from_quat([0.0, -0.333168, 0.0, 0.942868]) @ R_ST_FROM_CV
    T_bc_pri[:3, 3] = [1.3186, 0.0, 0.6983]

    # Official Steward LIBERO 128x128 RGB-D resolution.
    depth_pri = np.full((128, 128), 2500, dtype=np.uint16)
    m_pri = np.zeros((128, 128), dtype=bool)
    m_pri[48:80, 44:84] = True
    depth_pri[m_pri] = 1000

    T_bc_wri = np.eye(4, dtype=np.float64)
    T_bc_wri[:3, :3] = np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, -1.0]], dtype=np.float64)
    T_bc_wri[:3, 3] = [0.54, 0.0, 0.40]
    depth_wri = np.full((128, 128), 1200, dtype=np.uint16)
    m_wri = np.zeros((128, 128), dtype=bool)
    m_wri[46:82, 46:82] = True
    depth_wri[m_wri] = 330

    T_init = np.eye(4, dtype=np.float64)
    T_init[:3, :3] = _tool_down()
    T_init[:3, 3] = [0.20, 0.25, 0.45]

    bot_srv, bot_url, _state = _make_mock_port(
        T_init, T_bc_pri, depth_pri, fovy=45.0,
        wrist_T_bc=T_bc_wri, wrist_depth_mm=depth_wri, wrist_fovy=60.0,
    )
    cgn_srv, cgn_url = _make_mock_cgn(lambda _req: [])
    try:
        sam = _PerViewMockSam3([("bowl", 0.90, m_pri)], [("bowl", 0.90, m_wri)])
        rt = GraspNetRuntime(
            Direct6DoFPort(bot_url), sam, GraspNetClient(cgn_url),
            enable_dual_view=True, som_min_px=384,
        )
        obs = rt.observe(["bowl"])
        assert len(obs["objects"]) == 1
        assert obs["som_rgb"].shape == (384, 384, 3)
        assert obs["wrist_som_rgb"].shape == (384, 384, 3)
        assert rt.last_rgb.shape == (128, 128, 3)
        # Default min_side=0 preserves native image size.
        raw_som = render_som_image(rt.last_rgb, list(rt.objects.values()), use_wrist=False)
        assert raw_som.shape == (128, 128, 3)
        # 128x128 uses stride=1 for full density wrist cloud.
        assert obs["n_scene_pts"] > 2000
    finally:
        bot_srv.shutdown()
        cgn_srv.shutdown()


def test_128px_sam_upscale_and_mask_downsample_alignment():
    from PIL import Image

    seen_sizes = []

    class _UpscaleCheckSam:
        def segment(self, png: bytes, prompts: list[str], threshold: float):
            arr = np.asarray(Image.open(io.BytesIO(png)))
            seen_sizes.append(arr.shape[:2])
            # Return a 512x512 mask aligned to the upscaled RGB input.
            m = np.zeros((arr.shape[0], arr.shape[1]), dtype=bool)
            m[192:320, 192:320] = True
            return [("bowl", 0.91, m)]

    T_bc_pri = np.eye(4, dtype=np.float64)
    T_bc_pri[:3, :3] = matrix_from_quat([0.0, -0.333168, 0.0, 0.942868]) @ R_ST_FROM_CV
    T_bc_pri[:3, 3] = [1.3186, 0.0, 0.6983]
    depth_pri = np.full((128, 128), 2500, dtype=np.uint16)
    depth_pri[48:80, 48:80] = 1000

    T_init = np.eye(4, dtype=np.float64)
    T_init[:3, :3] = _tool_down()
    T_init[:3, 3] = [0.20, 0.25, 0.45]

    bot_srv, bot_url, _state = _make_mock_port(T_init, T_bc_pri, depth_pri, fovy=45.0)
    cgn_srv, cgn_url = _make_mock_cgn(lambda _req: [])
    try:
        rt = GraspNetRuntime(
            Direct6DoFPort(bot_url), _UpscaleCheckSam(), GraspNetClient(cgn_url),
            enable_dual_view=False, sam_min_px=512, som_min_px=384,
        )
        obs = rt.observe(["bowl"])
        assert seen_sizes and seen_sizes[0] == (512, 512)
        assert len(obs["objects"]) == 1
        assert rt.last_rgb.shape == (128, 128, 3)
        assert obs["som_rgb"].shape == (384, 384, 3)
        # Box coords must remain mapped onto native 128x128 pixel grid (~[48, 48, 79, 79]).
        bx0, by0, bx1, by1 = rt.objects[obs["objects"][0]["id"]].box_xyxy
        assert 44 <= bx0 <= 52 and 75 <= bx1 <= 83
    finally:
        bot_srv.shutdown()
        cgn_srv.shutdown()


def test_empty_closed_residual_gap_not_holding_and_transit_drop_aborts_place():
    T_bc = np.eye(4, dtype=np.float64)
    T_bc[:3, :3] = matrix_from_quat([0.0, -0.333168, 0.0, 0.942868]) @ R_ST_FROM_CV
    T_bc[:3, 3] = [1.3186, 0.0, 0.6983]
    depth_mm = np.full((64, 64), 2500, dtype=np.uint16)
    m_obj = np.zeros((64, 64), dtype=bool)
    m_obj[24:34, 20:30] = True
    depth_mm[m_obj] = 1000
    m_plate = np.zeros((64, 64), dtype=bool)
    m_plate[34:46, 34:46] = True
    depth_mm[m_plate] = 1050

    T_init = np.eye(4, dtype=np.float64)
    T_init[:3, :3] = _tool_down()
    T_init[:3, 3] = [0.40, 0.0, 0.30]

    bot_srv, bot_url, state = _make_mock_port(T_init, T_bc, depth_mm)
    cgn_srv, cgn_url = _make_mock_cgn(lambda _req: [])
    try:
        sam = _MockSam3([("box", 0.90, m_obj), ("plate", 0.90, m_plate)])
        rt = GraspNetRuntime(Direct6DoFPort(bot_url), sam, GraspNetClient(cgn_url))
        obs = rt.observe(["box", "plate"])
        bid = next(o["id"] for o in obs["objects"] if o["label"] == "box")
        pid = next(o["id"] for o in obs["objects"] if o["label"] == "plate")

        # Residual closed gap of 6mm (< 8mm min_hold_gap_m) must NOT count as holding.
        state["closed"] = True
        state["gap"] = 0.006
        assert rt.is_holding() is False

        # Genuine grasp (gap=32mm), then drop during transit -> place() must abort with ok=False.
        state["gap"] = 0.032
        rt.held_id = bid
        rt.held_label = "box"
        rt.held_size = rt.objects[bid].size.copy()
        orig_move_cf = rt.port.move_tcp_collision_free

        def _drop_during_transit(*args, **kwargs):
            res = orig_move_cf(*args, **kwargs)
            state["gap"] = 0.005  # slipped out in mid-air!
            return res

        rt.port.move_tcp_collision_free = _drop_during_transit
        res_pl = rt.place(pid, mode="on")
        assert res_pl["ok"] is False
        assert "slipped" in res_pl["message"].lower()
        assert rt.held_id is None
    finally:
        bot_srv.shutdown()
        cgn_srv.shutdown()


def test_toggle_control_rejects_oversized_stove_body():
    T_bc = np.eye(4, dtype=np.float64)
    T_bc[:3, :3] = matrix_from_quat([0.0, -0.333168, 0.0, 0.942868]) @ R_ST_FROM_CV
    T_bc[:3, 3] = [1.3186, 0.0, 0.6983]
    depth_mm = np.full((64, 64), 2500, dtype=np.uint16)
    m_stove = np.zeros((64, 64), dtype=bool)
    m_stove[20:44, 20:44] = True
    depth_mm[m_stove] = 1000

    T_init = np.eye(4, dtype=np.float64)
    T_init[:3, :3] = _tool_down()
    T_init[:3, 3] = [0.40, 0.0, 0.30]

    bot_srv, bot_url, state = _make_mock_port(T_init, T_bc, depth_mm)
    cgn_srv, cgn_url = _make_mock_cgn(lambda _req: [])
    try:
        rt = GraspNetRuntime(Direct6DoFPort(bot_url), _MockSam3([("stove", 0.90, m_stove)]), GraspNetClient(cgn_url))
        obs = rt.observe(["stove"])
        sid = obs["objects"][0]["id"]
        rt.objects[sid].size = np.array([0.24, 0.24, 0.05], dtype=np.float64)
        state["cmds"].clear()
        res = rt.toggle_control(sid, state="on")
        assert res["ok"] is False
        assert "too wide" in res["message"].lower()
        assert len(state["cmds"]) == 0
    finally:
        bot_srv.shutdown()
        cgn_srv.shutdown()


def test_render_coord_grid_scales_128px_to_384px():
    rgb = np.full((128, 128, 3), 120, dtype=np.uint8)
    grid = render_coord_grid(rgb, (), min_side=384)
    assert grid.shape == (384, 384, 3)
    assert grid.dtype == np.uint8
    # Grid lines and numeric ticks must differ from uniform flat grey background.
    assert not np.all(grid == 120)


def test_vlm_box_point_cascade_recovers_missed_128px_object_and_rejects_floor_slice():
    from PIL import Image

    class _PromptableMockSam:
        def __init__(self):
            self.box_calls = 0

        def segment(self, png: bytes, prompts: list[str], threshold: float):
            return []  # Text segmentation completely misses 128px dark bowl!

        def segment_box(self, png: bytes, box_xyxy, label: str = "target", threshold: float = 0.25):
            self.box_calls += 1
            arr = np.asarray(Image.open(io.BytesIO(png)))
            h, w = arr.shape[:2]
            m = np.zeros((h, w), dtype=bool)
            if label == "black bowl":
                # Valid compact bowl mask in the center of the upscaled frame.
                m[int(0.42 * h) : int(0.58 * h), int(0.42 * w) : int(0.58 * w)] = True
                return [(label, 0.78, m)]
            # Wide thin tabletop/floor slice covering middle horizontal band at constant depth.
            m[int(0.60 * h) : int(0.75 * h), int(0.05 * w) : int(0.95 * w)] = True
            return [(label, 0.85, m)]

        def segment_point(self, png: bytes, u: float, v: float, label: str = "target", neg_points=None, threshold: float = 0.25):
            return []

    T_bc = np.eye(4, dtype=np.float64)
    T_bc[:3, :3] = matrix_from_quat([0.0, -0.333168, 0.0, 0.942868]) @ R_ST_FROM_CV
    T_bc[:3, 3] = [1.3186, 0.0, 0.6983]
    # True horizontal plane at z = 0.0m in world frame (constant depth on tilted camera is NOT horizontal!).
    f_px = (128 / 2.0) / math.tan(math.radians(45.0) / 2.0)
    yy, xx = np.mgrid[0:128, 0:128]
    dirs_cv = np.stack([(xx - 63.5) / f_px, (yy - 63.5) / f_px, np.ones_like(xx)], axis=-1)
    dirs_w = dirs_cv @ T_bc[:3, :3].T
    t_hit = np.where(dirs_w[..., 2] < -1e-4, -float(T_bc[2, 3]) / dirs_w[..., 2], 2.5)
    t_hit = np.clip(t_hit, 0.2, 3.0)
    depth_mm = np.round(t_hit * 1000.0).astype(np.uint16)
    # Center bowl rises 6cm above the horizontal plane.
    depth_mm[53:74, 53:74] = np.maximum(300, depth_mm[53:74, 53:74] - 60)

    T_init = np.eye(4, dtype=np.float64)
    T_init[:3, :3] = _tool_down()
    T_init[:3, 3] = [0.40, 0.0, 0.35]

    bot_srv, bot_url, _state = _make_mock_port(T_init, T_bc, depth_mm)
    cgn_srv, cgn_url = _make_mock_cgn(lambda _req: [])
    try:
        sam = _PromptableMockSam()
        rt = GraspNetRuntime(
            Direct6DoFPort(bot_url), sam, GraspNetClient(cgn_url),
            enable_dual_view=False, sam_min_px=512, som_min_px=384,
        )
        obs = rt.observe(["black bowl"])
        assert len(obs["objects"]) == 0  # text missed it completely

        gr = rt.ground_vlm_targets(
            [
                {"label": "black bowl", "box_1000": [400, 400, 600, 600], "point_1000": [500, 500]},
                {"label": "table_noise", "box_1000": [50, 600, 950, 750], "point_1000": [500, 675]},
            ],
            camera="agentview",
        )
        assert sam.box_calls >= 2
        assert gr["ok"] is True
        assert gr["n_added"] == 1
        assert gr["total_objs"] == 1
        labels = [o.label for o in rt.objects.values()]
        assert labels == ["black bowl"]
        assert len(gr["failed_points_1000"]) == 1  # rejected floor slice reported!
    finally:
        bot_srv.shutdown()
        cgn_srv.shutdown()


def test_inspect_wrist_compensates_camera_offset_fuses_incrementally_and_enforces_caps():
    # Set up live wrist camera mounted +0.05m ahead of TCP along TCP +X (base +Y for _tool_down).
    cam_off_tcp = np.array([0.05, 0.0, 0.0], dtype=np.float64)
    T_bc_pri = np.eye(4, dtype=np.float64)
    T_bc_pri[:3, :3] = matrix_from_quat([0.0, -0.333168, 0.0, 0.942868]) @ R_ST_FROM_CV
    T_bc_pri[:3, 3] = [1.3186, 0.0, 0.6983]

    depth_pri = np.full((64, 64), 2500, dtype=np.uint16)
    m_pri = np.zeros((64, 64), dtype=bool)
    m_pri[26:36, 12:22] = True
    depth_pri[m_pri] = 1000

    depth_wri = np.full((64, 64), 1200, dtype=np.uint16)
    m_wri = np.zeros((64, 64), dtype=bool)
    m_wri[26:38, 26:38] = True
    depth_wri[m_wri] = 250

    T_init = np.eye(4, dtype=np.float64)
    T_init[:3, :3] = _tool_down()
    T_init[:3, 3] = [0.40, 0.0, 0.35]

    state = {"T": T_init.copy(), "closed": False, "gap": 0.08, "t": 0.0, "cmds": []}

    def _wrist_T_from_tcp(T_tcp: np.ndarray) -> np.ndarray:
        Tw = np.eye(4, dtype=np.float64)
        Tw[:3, :3] = T_tcp[:3, :3]
        Tw[:3, 3] = T_tcp[:3, 3] + T_tcp[:3, :3] @ cam_off_tcp
        return Tw

    class DynamicWristHandler(BaseHTTPRequestHandler):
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
            hg = state["gap"] * 0.5
            return {
                "stamp": state["t"], "episode": "mock-insp", "joints": {},
                "gripper": {"state": "closed" if state["closed"] else "open", "holding": None, "fingerQpos": [hg, -hg]},
                "tcp": state["T"].tolist(), "odometry": {"x": 0.0, "y": 0.0, "yaw": 0.0},
            }

        def do_GET(self):
            path = urlparse(self.path).path
            if path == "/identity":
                return self._send(200, {"robotId": "r1", "embodiment": "libero-mounted-panda"})
            if path == "/sensors/proprioception":
                return self._send(200, self._proprio())
            if path == "/sensors/kinematics":
                Tw = _wrist_T_from_tcp(state["T"])
                return self._send(200, {
                    "stamp": state["t"], "reference_camera": "agentview",
                    "views": {
                        "agentview": {"camera_to_base": T_bc_pri.tolist(), "fovy": 45.0, "width": 64, "height": 64},
                        "robot0_eye_in_hand": {"camera_to_base": Tw.tolist(), "fovy": 60.0, "width": 64, "height": 64},
                    },
                })
            if path == "/sensors/rgbd":
                qs = parse_qs(urlparse(self.path).query)
                cam = (qs.get("camera") or ["agentview"])[0]
                c_rgb = np.full((64, 64, 3), 120 if cam == "robot0_eye_in_hand" else 160, dtype=np.uint8)
                c_dep = depth_wri if cam == "robot0_eye_in_hand" else depth_pri
                c_fov = 60.0 if cam == "robot0_eye_in_hand" else 45.0
                buf = io.BytesIO()
                np.savez_compressed(buf, camera=np.array(cam), rgb=c_rgb, depth=c_dep, fovy=np.float32(c_fov), header=np.array(json.dumps(self._proprio())))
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
                return self._send(200, {"ok": True, "t": state["t"]})
            if path == "/ik":
                chains = body.get("chains") or []
                return self._send(200, {"results": [[{"reachable": True, "manipulability": 0.08, "joint_margin": 0.25} for _ in ch] for ch in chains]})
            if path == "/clock/wait":
                state["t"] += 0.05
                return self._send(200, {"t": state["t"]})
            return self._send(404, {"error": path})

    srv = HTTPServer(("127.0.0.1", 0), DynamicWristHandler)
    bot_url = f"http://127.0.0.1:{srv.server_address[1]}"
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    cgn_srv, cgn_url = _make_mock_cgn(lambda _req: [])
    try:
        sam = _PerViewMockSam3([("plate", 0.90, m_pri)], [("stove_dial", 0.88, m_wri)])
        rt = GraspNetRuntime(Direct6DoFPort(bot_url), sam, GraspNetClient(cgn_url), enable_dual_view=True, max_wrist_inspects=2)
        obs = rt.observe(["plate"])
        assert len(obs["objects"]) == 1
        plate_id = obs["objects"][0]["id"]

        # Put a real surface depth at center pixel (500, 500) so point_1000 backprojects to [0.54, 0.0, 0.07].
        depth_pri[30:34, 30:34] = 1000
        rt._last_primary_depth = depth_pri / 1000.0
        _, ctr_pt = _unproject_opencv_cloud(rt._last_primary_depth, 45.0, T_bc_pri, mask=np.pad(np.ones((1, 1), bool), ((31, 32), (31, 32))))
        p_tgt = ctr_pt[0]

        res1 = rt.inspect_wrist(point_1000=[500, 500], prompts=["stove_dial"])
        assert res1["ok"] is True, res1
        # Live offset compensation: wrist camera (NOT TCP!) must be centered above p_tgt.
        Tw_after = _wrist_T_from_tcp(state["T"])
        assert float(np.linalg.norm(Tw_after[:2, 3] - p_tgt[:2])) < 0.025, (Tw_after[:2, 3], p_tgt[:2])
        # Existing plate must NOT be wiped when stove_dial is added incrementally.
        assert plate_id in rt.objects
        assert any(o.label == "stove_dial" for o in rt.objects.values())

        # Duplicate region (< 0.12m) must be rejected.
        res_dup = rt.inspect_wrist(point_1000=[500, 500], prompts=["stove_dial"])
        assert res_dup["ok"] is False and "already inspected" in res_dup["message"]

        # Distant region succeeds (2nd/2 inspect), then 3rd hits budget cap.
        depth_pri[20:24, 48:52] = 1000
        rt._last_primary_depth = depth_pri / 1000.0
        res2 = rt.inspect_wrist(point_1000=[780, 340], prompts=["stove_dial"])
        assert res2["ok"] is True, res2
        res3 = rt.inspect_wrist(point_1000=[200, 700], prompts=["stove_dial"])
        assert res3["ok"] is False and "budget" in res3["message"]

        # Holding check rejects inspect while holding.
        state["closed"] = True
        state["gap"] = 0.032
        res_hold = rt.inspect_wrist(point_1000=[200, 700], prompts=["stove_dial"])
        assert res_hold["ok"] is False and "holding" in res_hold["message"]
    finally:
        srv.shutdown()
        cgn_srv.shutdown()


def test_sticky_grounded_objects_survive_empty_observe_and_invalidate_on_pick_and_filter_held():
    from PIL import Image

    class _LocalPromptableMockSam:
        def segment(self, png: bytes, prompts: list[str], threshold: float):
            return []

        def segment_box(self, png: bytes, box_xyxy, label: str = "target", threshold: float = 0.25):
            arr = np.asarray(Image.open(io.BytesIO(png)))
            h, w = arr.shape[:2]
            m = np.zeros((h, w), dtype=bool)
            m[int(0.42 * h) : int(0.58 * h), int(0.42 * w) : int(0.58 * w)] = True
            return [(label, 0.80, m)]

        def segment_point(self, png: bytes, u: float, v: float, label: str = "target", neg_points=None, threshold: float = 0.25):
            return []

    T_bc = np.eye(4, dtype=np.float64)
    T_bc[:3, :3] = matrix_from_quat([0.0, -0.333168, 0.0, 0.942868]) @ R_ST_FROM_CV
    T_bc[:3, 3] = [1.3186, 0.0, 0.6983]

    f_px = (128 / 2.0) / math.tan(math.radians(45.0) / 2.0)
    yy, xx = np.mgrid[0:128, 0:128]
    dirs_cv = np.stack([(xx - 63.5) / f_px, (yy - 63.5) / f_px, np.ones_like(xx)], axis=-1)
    dirs_w = dirs_cv @ T_bc[:3, :3].T
    t_hit = np.where(dirs_w[..., 2] < -1e-4, -float(T_bc[2, 3]) / dirs_w[..., 2], 2.5)
    t_hit = np.clip(t_hit, 0.2, 3.0)
    depth_mm = np.round(t_hit * 1000.0).astype(np.uint16)
    depth_mm[53:74, 53:74] = np.maximum(300, depth_mm[53:74, 53:74] - 60)

    m_obj = np.zeros((128, 128), dtype=bool)
    m_obj[53:74, 53:74] = True
    _, obj_pts = _unproject_opencv_cloud(depth_mm / 1000.0, 45.0, T_bc, mask=m_obj)
    obj_c = 0.5 * (np.percentile(obj_pts, 3, axis=0) + np.percentile(obj_pts, 97, axis=0))

    T_grasp = np.eye(4, dtype=np.float64)
    T_grasp[:3, :3] = _tool_down()
    T_grasp[:3, 3] = obj_c

    T_init = np.eye(4, dtype=np.float64)
    T_init[:3, :3] = _tool_down()
    T_init[:3, 3] = [0.40, 0.0, 0.35]

    bot_srv, bot_url, state = _make_mock_port(T_init, T_bc, depth_mm)
    cgn_srv, cgn_url = _make_mock_cgn(lambda _req: [T_grasp])
    try:
        sam = _LocalPromptableMockSam()
        rt = GraspNetRuntime(
            Direct6DoFPort(bot_url), sam, GraspNetClient(cgn_url),
            enable_dual_view=False, sam_min_px=512, som_min_px=384,
        )
        obs0 = rt.observe(["black bowl"])
        assert len(obs0["objects"]) == 0

        # Tier-2 grounding marks recovered object sticky.
        gr = rt.ground_vlm_targets(
            [{"label": "black bowl", "box_1000": [400, 400, 600, 600], "point_1000": [500, 500]}],
            camera="agentview",
        )
        assert gr["ok"] is True and gr["n_added"] == 1
        bid = next(iter(rt.objects.keys()))
        assert rt.objects[bid].sticky_grounded is True

        # Subsequent observe() where text-SAM returns [] must preserve the sticky object and keep its ID.
        obs1 = rt.observe(["black bowl"])
        assert len(obs1["objects"]) == 1
        assert obs1["objects"][0]["id"] == bid
        assert rt.objects[bid].sticky_grounded is True

        # Picking invalidates sticky flag so observe() after pick drops it instead of ghosting.
        pick_res = rt.pick(bid)
        assert pick_res["ok"] is True, pick_res
        assert bid in rt._invalidated_sticky_ids
        assert rt.objects[bid].sticky_grounded is False

        # While holding, detections near the TCP must be suppressed as fake tabletop targets.
        sam_held = _MockSam3([("package", 0.92, m_obj)])
        rt.sam_client = sam_held
        state["T"][:3, 3] = obj_c  # TCP sits right at held object center (< 0.11m)
        state["closed"] = True
        state["gap"] = 0.032
        obs2 = rt.observe(["black bowl", "package"])
        assert len(obs2["objects"]) == 0, f"held object should be suppressed, got {obs2['objects']}"
    finally:
        bot_srv.shutdown()
        cgn_srv.shutdown()


def test_inspect_wrist_reprojects_or_clears_stale_wrist_boxes():
    cam_off_tcp = np.array([0.05, 0.0, 0.0], dtype=np.float64)
    T_bc_pri = np.eye(4, dtype=np.float64)
    T_bc_pri[:3, :3] = matrix_from_quat([0.0, -0.333168, 0.0, 0.942868]) @ R_ST_FROM_CV
    T_bc_pri[:3, 3] = [1.3186, 0.0, 0.6983]

    depth_pri = np.full((64, 64), 2500, dtype=np.uint16)
    m_pri = np.zeros((64, 64), dtype=bool)
    m_pri[26:36, 12:22] = True
    depth_pri[m_pri] = 1000
    _, pri_pts = _unproject_opencv_cloud(depth_pri / 1000.0, 45.0, T_bc_pri, mask=m_pri)
    pri_center = 0.5 * (np.percentile(pri_pts, 3, axis=0) + np.percentile(pri_pts, 97, axis=0))

    depth_wri = np.full((64, 64), 1200, dtype=np.uint16)
    m_wri = np.zeros((64, 64), dtype=bool)
    m_wri[26:38, 26:38] = True
    depth_wri[m_wri] = 250

    T_init = np.eye(4, dtype=np.float64)
    T_init[:3, :3] = _tool_down()
    T_init[:3, 3] = [0.40, 0.0, 0.35]

    state = {"T": T_init.copy(), "closed": False, "gap": 0.08, "t": 0.0}

    def _wrist_T_from_tcp(T_tcp: np.ndarray) -> np.ndarray:
        Tw = np.eye(4, dtype=np.float64)
        Tw[:3, :3] = T_tcp[:3, :3]
        Tw[:3, 3] = T_tcp[:3, 3] + T_tcp[:3, :3] @ cam_off_tcp
        return Tw

    class InspectReprojHandler(BaseHTTPRequestHandler):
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
            hg = state["gap"] * 0.5
            return {
                "stamp": state["t"], "episode": "mock-reproj", "joints": {},
                "gripper": {"state": "closed" if state["closed"] else "open", "holding": None, "fingerQpos": [hg, -hg]},
                "tcp": state["T"].tolist(), "odometry": {"x": 0.0, "y": 0.0, "yaw": 0.0},
            }

        def do_GET(self):
            path = urlparse(self.path).path
            if path == "/identity":
                return self._send(200, {"robotId": "r1", "embodiment": "libero-mounted-panda"})
            if path == "/sensors/proprioception":
                return self._send(200, self._proprio())
            if path == "/sensors/kinematics":
                Tw = _wrist_T_from_tcp(state["T"])
                return self._send(200, {
                    "stamp": state["t"], "reference_camera": "agentview",
                    "views": {
                        "agentview": {"camera_to_base": T_bc_pri.tolist(), "fovy": 45.0, "width": 64, "height": 64},
                        "robot0_eye_in_hand": {"camera_to_base": Tw.tolist(), "fovy": 60.0, "width": 64, "height": 64},
                    },
                })
            if path == "/sensors/rgbd":
                qs = parse_qs(urlparse(self.path).query)
                cam = (qs.get("camera") or ["agentview"])[0]
                c_rgb = np.full((64, 64, 3), 120 if cam == "robot0_eye_in_hand" else 160, dtype=np.uint8)
                c_dep = depth_wri if cam == "robot0_eye_in_hand" else depth_pri
                c_fov = 60.0 if cam == "robot0_eye_in_hand" else 45.0
                buf = io.BytesIO()
                np.savez_compressed(buf, camera=np.array(cam), rgb=c_rgb, depth=c_dep, fovy=np.float32(c_fov), header=np.array(json.dumps(self._proprio())))
                return self._send(200, buf.getvalue(), "application/octet-stream")
            return self._send(404, {"error": path})

        def do_POST(self):
            path = urlparse(self.path).path
            n = int(self.headers.get("Content-Length") or 0)
            body = json.loads(self.rfile.read(n) or b"{}")
            if path == "/command":
                if "tcp" in body:
                    state["T"] = np.asarray(body["tcp"], dtype=np.float64).reshape(4, 4)
                return self._send(200, {"ok": True, "t": state["t"]})
            if path == "/ik":
                chains = body.get("chains") or []
                return self._send(200, {"results": [[{"reachable": True, "manipulability": 0.08, "joint_margin": 0.25} for _ in ch] for ch in chains]})
            if path == "/clock/wait":
                state["t"] += 0.05
                return self._send(200, {"t": state["t"]})
            return self._send(404, {"error": path})

    srv = HTTPServer(("127.0.0.1", 0), InspectReprojHandler)
    bot_url = f"http://127.0.0.1:{srv.server_address[1]}"
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    cgn_srv, cgn_url = _make_mock_cgn(lambda _req: [])
    try:
        sam = _PerViewMockSam3([("plate", 0.90, m_pri)], [])
        rt = GraspNetRuntime(Direct6DoFPort(bot_url), sam, GraspNetClient(cgn_url), enable_dual_view=True)
        obs = rt.observe(["plate"])
        plate_id = obs["objects"][0]["id"]

        # Inject a second object right under the inspect target so it stays in FoV, and give the far plate a stale wrist box.
        in_fov_pts = np.stack(
            np.meshgrid(np.linspace(0.51, 0.56, 4), np.linspace(0.24, 0.29, 4), [0.02]),
            axis=-1,
        ).reshape(-1, 3)
        from steward.ego.graspnet_runtime import TrackedObj

        rt.objects[plate_id].wrist_box_xyxy = (10, 10, 30, 30)  # stale box
        rt.objects[plate_id].wrist_mask = m_wri.copy()
        rt.objects[99] = TrackedObj(
            id=99, label="target_bowl", score=0.9,
            center=np.mean(in_fov_pts, axis=0), size=np.array([0.05, 0.05, 0.02]),
            top_z=0.02, bottom_z=0.0, pts_base=in_fov_pts,
            mask=np.zeros((64, 64), dtype=bool), box_xyxy=(20, 20, 30, 30),
            wrist_box_xyxy=(0, 0, 10, 10), wrist_mask=m_wri.copy(),
        )
        rt._next_obj_id = 100

        # Ensure far plate is well outside the close-up FoV centered at [0.535, 0.265].
        assert float(np.linalg.norm(pri_center[:2] - np.array([0.535, 0.265]))) > 0.20
        res = rt.inspect_wrist(target_id=99, prompts=["target_bowl"])
        assert res["ok"] is True, res
        # Out-of-view plate must have stale wrist_box_xyxy cleared (no ghost box!).
        assert rt.objects[plate_id].wrist_box_xyxy is None
        assert rt.objects[plate_id].wrist_mask is None
        # In-view target_bowl must be reprojected into the new close-up wrist frame (stale mask cleared).
        assert rt.objects[99].wrist_box_xyxy is not None
        assert rt.objects[99].wrist_mask is None
        assert rt.objects[99].wrist_box_xyxy != (0, 0, 10, 10)
    finally:
        srv.shutdown()
        cgn_srv.shutdown()


def test_needs_tier2_grounding_catches_handle_padded_missing_target():
    from eval_libero_route_a import _needs_tier2_grounding

    # t15-like: 1 cabinet + 3 drawer handles + 1 pink plate = 5 boxes, but 0 bowls!
    t15_objs = [
        {"label": "cabinet"},
        {"label": "drawer handle"},
        {"label": "drawer handle"},
        {"label": "drawer handle"},
        {"label": "pink plate"},
    ]
    assert _needs_tier2_grounding("put the middle black bowl on top of the cabinet", t15_objs, 128) is True

    # spatial t0-like: 2 drawers + 3 handles + 1 pink plate = 6 boxes, missing bowl & ramekin!
    sp0_objs = [
        {"label": "drawer"},
        {"label": "drawer"},
        {"label": "handle"},
        {"label": "handle"},
        {"label": "handle"},
        {"label": "pink plate"},
    ]
    assert _needs_tier2_grounding(
        "pick up the black bowl between the plate and the ramekin and place it on the plate", sp0_objs, 128
    ) is True

    # Full coverage with >= 4 distinct labels -> no Tier 2 needed.
    good_objs = [
        {"label": "black bowl", "labels": {"black bowl": 0.8, "bowl": 0.7}},
        {"label": "pink plate"},
        {"label": "ramekin"},
        {"label": "drawer"},
    ]
    assert _needs_tier2_grounding(
        "pick up the black bowl between the plate and the ramekin and place it on the plate", good_objs, 128
    ) is False


def test_filter_robot_arm_points_strips_base_tcp_and_forearm_capsule_preserving_table_objects():
    from steward.ego.graspnet_planner import DEFAULT_EMBODIMENT
    from steward.ego.graspnet_runtime import _filter_robot_arm_points

    T_tcp = np.eye(4, dtype=np.float64)
    T_tcp[:3, :3] = _tool_down()
    T_tcp[:3, 3] = [0.45, 0.0, 0.25]

    pts = np.array(
        [
            [0.05, 0.02, 0.20],   # pedestal cylinder -> DROP
            [0.46, 0.01, 0.26],   # TCP sphere -> DROP
            [0.22, 0.00, 0.36],   # shoulder-to-wrist forearm capsule -> DROP
            [0.55, 0.18, 0.05],   # tabletop bowl -> KEEP
            [0.45, -0.25, 0.08],  # side plate -> KEEP
            [0.05, 0.02, 0.01],   # floor under base (z <= 0.04) -> KEEP
        ],
        dtype=np.float64,
    )
    kept = _filter_robot_arm_points(pts, T_tcp, DEFAULT_EMBODIMENT, holding=False)
    assert kept.shape == (3, 3), kept
    assert np.allclose(kept[0], [0.55, 0.18, 0.05])
    assert np.allclose(kept[1], [0.45, -0.25, 0.08])
    assert np.allclose(kept[2], [0.05, 0.02, 0.01])

    # Holding mode widens TCP sphere to >= 0.16m to strip the held object too.
    pts_held = np.array([[0.45, 0.15, 0.25], [0.65, 0.15, 0.05]], dtype=np.float64)
    kept_h = _filter_robot_arm_points(pts_held, T_tcp, DEFAULT_EMBODIMENT, holding=True)
    assert kept_h.shape == (1, 3) and np.allclose(kept_h[0], [0.65, 0.15, 0.05])


def test_move_path_6dof_subdivides_large_rotation_and_keeps_short_hops():
    T_bc = np.eye(4, dtype=np.float64)
    T_bc[:3, :3] = matrix_from_quat([0.0, -0.333168, 0.0, 0.942868]) @ R_ST_FROM_CV
    T_bc[:3, 3] = [1.3186, 0.0, 0.6983]
    depth_mm = np.full((64, 64), 2500, dtype=np.uint16)

    T_init = np.eye(4, dtype=np.float64)
    T_init[:3, :3] = _tool_down()
    T_init[:3, 3] = [0.35, 0.0, 0.30]

    bot_srv, bot_url, state = _make_mock_port(T_init, T_bc, depth_mm)
    try:
        port = Direct6DoFPort(bot_url)
        # 90-degree wrist twist over a single waypoint MUST be subdivided (> 2 TCP commands).
        R_rot90 = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64) @ _tool_down()
        T_big = T_init.copy()
        T_big[:3, :3] = R_rot90
        T_big[:3, 3] = [0.45, 0.05, 0.30]
        T_wp2 = T_big.copy()
        T_wp2[:3, 3] = [0.50, 0.08, 0.30]
        ok = port.move_path_6dof([T_big, T_wp2], tol_pos=0.02, tol_rot_rad=0.20, step_m=0.11)
        assert ok is True
        tcp_cmds = [c for c in state["cmds"] if "tcp" in c]
        assert len(tcp_cmds) >= 5, f"expected smooth SLERP subdivision >=5 cmds, got {len(tcp_cmds)}"
        assert float(np.linalg.norm(state["T"][:3, 3] - T_wp2[:3, 3])) < 0.02
    finally:
        bot_srv.shutdown()


def test_estimate_outward_normal_handle_uses_cabinet_mass_over_camera():
    # Side-facing elongated drawer handle at (0.50, -0.10, 0.22), pulling out along +Y
    # while cabinet mass sits behind it at (0.50, -0.25, 0.22) and camera sits at (1.30, 0.0, 0.70).
    hy = np.linspace(-0.105, -0.095, 4)
    hx = np.linspace(0.45, 0.55, 8)
    hz = np.linspace(0.21, 0.23, 3)
    h_grid = np.stack(np.meshgrid(hx, hy, hz), axis=-1).reshape(-1, 3)
    h_center = np.mean(h_grid, axis=0)

    # Cabinet mass behind handle in -Y (plus tabletop points at z=0.02).
    cab_x, cab_y, cab_z = np.meshgrid(
        np.linspace(0.40, 0.60, 6),
        np.linspace(-0.32, -0.18, 6),
        np.linspace(0.12, 0.32, 5),
    )
    cab_pts = np.stack([cab_x.ravel(), cab_y.ravel(), cab_z.ravel()], axis=1)
    tbl_x, tbl_y = np.meshgrid(np.linspace(0.30, 0.70, 8), np.linspace(-0.40, 0.40, 8))
    tbl_pts = np.stack([tbl_x.ravel(), tbl_y.ravel(), np.full(tbl_x.size, 0.02)], axis=1)
    scene_pts = np.concatenate([cab_pts, tbl_pts, h_grid], axis=0)

    cam_pos = np.array([1.30, -0.50, 0.70], dtype=np.float64)  # camera is on -Y side (cabinet side)!
    n_out = _estimate_outward_normal_xy(h_grid, h_center, cam_pos, scene_pts_base=scene_pts)
    # Must point in +Y (away from cabinet mass), NOT -Y (toward camera / into cabinet wall).
    assert float(n_out[1]) > 0.90, n_out


def test_verify_holding_three_tier_and_eih_vlm_thin_rim_recovery_and_geo_priority():
    from steward.ego.graspnet_planner import GraspCandidate, plan_6dof_grasps

    # 1) Verify prefer_geometric=True + max_cgn_tilt_deg=48.0 puts top-down geometric before tilted CGN.
    T_top = np.eye(4, dtype=np.float64)
    T_top[:3, :3] = _tool_down()
    T_top[:3, 3] = [0.50, 0.0, 0.10]
    c_geo = GraspCandidate(T_base_tcp=T_top.copy(), score=0.58, width_m=0.04, source="geometric_rim")

    # 30-deg tilted CGN with higher raw score (0.75) vs 70-deg crazy CGN (0.95).
    th30 = math.radians(30.0)
    T_cgn30 = T_top.copy()
    T_cgn30[:3, :3] = _tool_down() @ np.array([[math.cos(th30), 0.0, math.sin(th30)], [0.0, 1.0, 0.0], [-math.sin(th30), 0.0, math.cos(th30)]])
    th70 = math.radians(70.0)
    T_cgn70 = T_top.copy()
    T_cgn70[:3, :3] = _tool_down() @ np.array([[math.cos(th70), 0.0, math.sin(th70)], [0.0, 1.0, 0.0], [-math.sin(th70), 0.0, math.cos(th70)]])
    plans, _ = plan_6dof_grasps(
        [
            GraspCandidate(T_base_tcp=T_cgn70, score=0.95, width_m=0.04, source="cgn"),
            GraspCandidate(T_base_tcp=T_cgn30, score=0.75, width_m=0.04, source="cgn"),
            c_geo,
        ],
        np.zeros((0, 3), dtype=np.float64),
        R_ref=_tool_down(),
        prefer_geometric=True,
        max_cgn_tilt_deg=48.0,
    )
    assert len(plans) == 2  # 70-deg CGN filtered out!
    assert plans[0].meta["source"] == "geometric_rim"
    assert plans[1].meta["source"] == "cgn"

    # 2) Verify 3-tier verify_holding skips VLM on wide/flush gaps, calls EIH+VLM on thin-rim 6mm gap,
    #    and keeps place() from falsely aborting mid-air when EIH+VLM confirms holding=True.
    T_bc_pri = np.eye(4, dtype=np.float64)
    T_bc_pri[:3, :3] = matrix_from_quat([0.0, -0.333168, 0.0, 0.942868]) @ R_ST_FROM_CV
    T_bc_pri[:3, 3] = [1.3186, 0.0, 0.6983]
    depth_pri = np.full((64, 64), 2500, dtype=np.uint16)
    m_obj = np.zeros((64, 64), dtype=bool)
    m_obj[26:34, 24:32] = True
    depth_pri[m_obj] = 1000
    m_plate = np.zeros((64, 64), dtype=bool)
    m_plate[26:34, 38:46] = True
    depth_pri[m_plate] = 1000

    T_bc_wri = np.eye(4, dtype=np.float64)
    T_bc_wri[:3, :3] = np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, -1.0]], dtype=np.float64)
    T_bc_wri[:3, 3] = [0.40, 0.0, 0.30]
    depth_wri = np.full((64, 64), 800, dtype=np.uint16)

    T_init = np.eye(4, dtype=np.float64)
    T_init[:3, :3] = _tool_down()
    T_init[:3, 3] = [0.40, 0.0, 0.30]

    bot_srv, bot_url, state = _make_mock_port(
        T_init, T_bc_pri, depth_pri, fovy=45.0,
        wrist_T_bc=T_bc_wri, wrist_depth_mm=depth_wri, wrist_fovy=60.0,
    )
    cgn_srv, cgn_url = _make_mock_cgn(lambda _req: [])
    vlm_calls = {"n": 0, "verdict": True}

    def _mock_vlm_hold(w_rgb, p_rgb, label):
        vlm_calls["n"] += 1
        assert w_rgb is not None and w_rgb.shape[:2] == (64, 64)
        return vlm_calls["verdict"]

    try:
        sam = _PerViewMockSam3([("bowl", 0.90, m_obj), ("plate", 0.90, m_plate)], [])
        rt = GraspNetRuntime(
            Direct6DoFPort(bot_url), sam, GraspNetClient(cgn_url),
            enable_dual_view=True, vlm_hold_fn=_mock_vlm_hold,
        )
        obs = rt.observe(["bowl", "plate"])
        bid = next(o["id"] for o in obs["objects"] if o["label"] == "bowl")
        pid = next(o["id"] for o in obs["objects"] if o["label"] == "plate")

        # Wide gap (>= 15mm) -> True without VLM.
        state["closed"] = True
        state["gap"] = 0.032
        assert rt.verify_holding(label="bowl") == (True, "gap_wide")
        assert vlm_calls["n"] == 0

        # Flush empty gap (<= 2mm, no wrist depth) -> False without VLM.
        state["gap"] = 0.001
        assert rt.verify_holding(label="bowl") == (False, "gap_flush")
        assert vlm_calls["n"] == 0

        # Ambiguous thin-rim gap (6mm): EIH+VLM True overrides old 8mm cutoff!
        state["gap"] = 0.006
        vlm_calls["verdict"] = True
        assert rt.verify_holding(label="bowl") == (True, "eih_vlm")
        assert vlm_calls["n"] == 1

        # place() with thin-rim 6mm gap must SUCCEED (not falsely drop bowl in mid-air)!
        rt.held_id = bid
        rt.held_label = "bowl"
        rt.held_size = rt.objects[bid].size.copy()
        res_pl = rt.place(pid, mode="on")
        assert res_pl["ok"] is True, res_pl
        assert vlm_calls["n"] == 3  # entry + post-transit both verified via EIH+VLM

        # EIH+VLM False catches phantom empty hold even at 6mm gap.
        state["closed"] = True
        state["gap"] = 0.006
        vlm_calls["verdict"] = False
        assert rt.verify_holding(label="bowl") == (False, "eih_vlm")
        assert vlm_calls["n"] == 4
    finally:
        bot_srv.shutdown()
        cgn_srv.shutdown()


def test_close_articulated_uses_upright_paddle_push_and_backs_off_horizontally():
    from steward.ego.graspnet_runtime import TrackedObj

    T_bc = np.eye(4, dtype=np.float64)
    T_bc[:3, :3] = matrix_from_quat([0.0, -0.333168, 0.0, 0.942868]) @ R_ST_FROM_CV
    T_bc[:3, 3] = [1.3186, 0.0, 0.6983]
    depth_mm = np.full((64, 64), 2500, dtype=np.uint16)

    T_init = np.eye(4, dtype=np.float64)
    T_init[:3, :3] = _tool_down()
    T_init[:3, 3] = [0.40, 0.0, 0.35]

    bot_srv, bot_url, state = _make_mock_port(T_init, T_bc, depth_mm)
    cgn_srv, cgn_url = _make_mock_cgn(lambda _req: [])
    try:
        rt = GraspNetRuntime(Direct6DoFPort(bot_url), _MockSam3([]), GraspNetClient(cgn_url))
        # Open drawer pulling out toward +Y (cabinet mass behind it in -Y).
        dx, dy, dz = np.meshgrid(np.linspace(0.42, 0.54, 5), np.linspace(-0.16, -0.02, 5), np.linspace(0.10, 0.22, 4))
        drawer_pts = np.stack([dx.ravel(), dy.ravel(), dz.ravel()], axis=1)
        cx, cy, cz = np.meshgrid(np.linspace(0.40, 0.56, 6), np.linspace(-0.34, -0.22, 6), np.linspace(0.08, 0.30, 5))
        cab_pts = np.stack([cx.ravel(), cy.ravel(), cz.ravel()], axis=1)
        rt.scene_pts_base = np.concatenate([drawer_pts, cab_pts], axis=0)
        rt.T_base_cam_cv = T_bc.copy()
        rt.objects[2] = TrackedObj(
            id=2, label="open drawer", score=0.9,
            center=np.mean(drawer_pts, axis=0), size=np.array([0.12, 0.14, 0.12]),
            top_z=0.22, bottom_z=0.10, pts_base=drawer_pts,
            mask=np.zeros((64, 64), dtype=bool), box_xyxy=(10, 10, 30, 30),
            sticky_grounded=True,
        )

        res = rt.close_articulated(2, push_dist_m=0.20)
        assert res["ok"] is True, res
        assert res["mode"].startswith("upright_paddle"), res
        assert res["pushed_m"] >= 0.18, res
        assert 2 in rt._invalidated_sticky_ids

        # Every commanded TCP orientation must stay strictly upright (never 0-deg horizontal twist).
        tcp_cmds = [np.asarray(c["tcp"], dtype=np.float64) for c in state["cmds"] if "tcp" in c]
        assert tcp_cmds
        for T_c in tcp_cmds:
            assert float(T_c[2, 2]) < -0.95, f"expected upright tool-down push, got z_z={T_c[2, 2]:.3f}"
        # Last command must be lifted above the push contact height after horizontal backoff.
        assert float(tcp_cmds[-1][2, 3]) > float(tcp_cmds[-3][2, 3]) + 0.05
    finally:
        bot_srv.shutdown()
        cgn_srv.shutdown()


def test_push_object_falls_back_to_tilted_on_overhead_block_and_rejects_unreachable_start():
    from steward.ego.graspnet_runtime import TrackedObj

    T_bc = np.eye(4, dtype=np.float64)
    T_bc[:3, :3] = matrix_from_quat([0.0, -0.333168, 0.0, 0.942868]) @ R_ST_FROM_CV
    T_bc[:3, 3] = [1.3186, 0.0, 0.6983]
    depth_mm = np.full((64, 64), 2500, dtype=np.uint16)

    T_init = np.eye(4, dtype=np.float64)
    T_init[:3, :3] = _tool_down()
    T_init[:3, 3] = [0.40, 0.0, 0.35]

    bot_srv, bot_url, state = _make_mock_port(T_init, T_bc, depth_mm)
    cgn_srv, cgn_url = _make_mock_cgn(lambda _req: [])
    try:
        port = Direct6DoFPort(bot_url)
        rt = GraspNetRuntime(port, _MockSam3([]), GraspNetClient(cgn_url))
        dx, dy, dz = np.meshgrid(np.linspace(0.42, 0.54, 4), np.linspace(-0.08, 0.04, 4), np.linspace(0.08, 0.16, 4))
        drawer_pts = np.stack([dx.ravel(), dy.ravel(), dz.ravel()], axis=1)
        # Overhead lip right above the push start zone (z = 0.22..0.25) -> triggers tilted fallback!
        ox, oy, oz = np.meshgrid(np.linspace(0.44, 0.52, 4), np.linspace(-0.14, 0.06, 4), np.linspace(0.22, 0.26, 3))
        over_pts = np.stack([ox.ravel(), oy.ravel(), oz.ravel()], axis=1)
        rt.scene_pts_base = np.concatenate([drawer_pts, over_pts], axis=0)
        obj = TrackedObj(
            id=5, label="lower drawer", score=0.9,
            center=np.mean(drawer_pts, axis=0), size=np.array([0.12, 0.12, 0.08]),
            top_z=0.16, bottom_z=0.08, pts_base=drawer_pts,
            mask=np.zeros((64, 64), dtype=bool), box_xyxy=(10, 10, 30, 30),
        )

        res_tilt = rt.push_object(obj, [0.0, -1.0], distance_m=0.18)
        assert res_tilt["ok"] is True, res_tilt
        assert res_tilt["mode"].startswith(("tilted_", "forward_")), res_tilt

        # Unreachable IK across all candidates -> must return ok=False without commanding arm motion.
        state["cmds"].clear()
        orig_ik = port.ik_check
        port.ik_check = lambda chains, **kw: {"results": [[{"reachable": False} for _ in ch] for ch in chains]}
        res_ik_fail = rt.push_object(obj, [0.0, -1.0], distance_m=0.18)
        assert res_ik_fail["ok"] is False and "unreachable" in res_ik_fail["message"].lower()
        assert len(state["cmds"]) == 0

        # Arrival guard: if arm never gets close to T_start (> 5.5cm), must NOT fake pushed_m.
        port.ik_check = orig_ik
        orig_move6 = port.move_tcp_6dof
        orig_move_cf = port.move_tcp_collision_free
        port.move_tcp_collision_free = lambda *a, **kw: False
        port.move_tcp_6dof = lambda *a, **kw: (False, False)
        state["T"][:3, 3] = [0.20, 0.35, 0.40]  # far from T_start
        res_stuck = rt.push_object(obj, [0.0, -1.0], distance_m=0.18)
        assert res_stuck["ok"] is False and res_stuck["pushed_m"] == 0.0
        assert "failed to reach push start" in res_stuck["message"].lower()
        port.move_tcp_6dof = orig_move6
        port.move_tcp_collision_free = orig_move_cf
    finally:
        bot_srv.shutdown()
        cgn_srv.shutdown()


def test_non_grasp_skills_and_embodiment_port_sync():
    from steward.ego.graspnet_planner import EmbodimentSpec
    from steward.ego.graspnet_runtime import TrackedObj

    T_bc = np.eye(4, dtype=np.float64)
    T_bc[:3, 3] = [0.0, 0.2, 0.8]
    depth_mm = np.full((64, 64), 1000, dtype=np.uint16)
    T_init = np.eye(4, dtype=np.float64)
    T_init[:3, :3] = _tool_down()
    T_init[:3, 3] = [0.0, 0.60, 0.30]

    bot_srv, bot_url, state = _make_mock_port(T_init, T_bc, depth_mm)
    cgn_srv, cgn_url = _make_mock_cgn(lambda _req: [])
    try:
        emb = EmbodimentSpec(
            name="sawyer_mock",
            max_width_m=0.072,
            ws_x_range=(-0.5, 0.5),
            ws_y_range=(0.35, 1.0),
            ws_max_radius_m=1.15,
            ws_z_range=(0.02, 0.48),
            z_ceiling_m=0.45,
            orientation_controllable=False,
            width_grasp_check_reliable=False,
            finger_qpos_mode="closing_sum",
            min_hold_gap_m=0.006,
        )
        port = Direct6DoFPort(bot_url)
        rt = GraspNetRuntime(
            port,
            _MockSam3([]),
            GraspNetClient(cgn_url),
            embodiment=emb,
            enable_dual_view=False,
        )
        assert port.orientation_controllable is False
        assert port.finger_qpos_mode == "closing_sum"
        assert math.isclose(port.max_width_m, 0.072, rel_tol=1e-6)
        assert math.isclose(port.min_hold_gap_m, 0.006, rel_tol=1e-6)

        goal_pts = np.array([[0.10, 0.72, 0.20], [0.12, 0.74, 0.22], [0.08, 0.70, 0.18]])
        puck_pts = np.array([[0.00, 0.60, 0.04], [0.02, 0.62, 0.06], [-0.02, 0.58, 0.02]])
        btn_pts = np.array([[0.05, 0.75, 0.06], [0.07, 0.77, 0.08], [0.03, 0.73, 0.04]])
        rt.scene_pts_base = np.concatenate([goal_pts, puck_pts, btn_pts], axis=0)
        rt.T_base_cam_cv = T_bc.copy()
        rt.objects = {
            0: TrackedObj(
                id=0, label="red sphere", score=0.95,
                center=np.array([0.10, 0.72, 0.20]), size=np.array([0.04, 0.04, 0.04]),
                top_z=0.22, bottom_z=0.18, pts_base=goal_pts,
                mask=np.zeros((64, 64), dtype=bool), box_xyxy=(10, 10, 20, 20),
            ),
            1: TrackedObj(
                id=1, label="red puck", score=0.92,
                center=np.array([0.00, 0.60, 0.04]), size=np.array([0.04, 0.04, 0.04]),
                top_z=0.06, bottom_z=0.02, pts_base=puck_pts,
                mask=np.zeros((64, 64), dtype=bool), box_xyxy=(20, 20, 30, 30),
            ),
            2: TrackedObj(
                id=2, label="red button", score=0.90,
                center=np.array([0.05, 0.75, 0.06]), size=np.array([0.04, 0.04, 0.04]),
                top_z=0.08, bottom_z=0.04, pts_base=btn_pts,
                mask=np.zeros((64, 64), dtype=bool), box_xyxy=(30, 30, 40, 40),
            ),
        }

        res_reach = rt.reach(0)
        assert res_reach["ok"] is True and res_reach["skill"] == "reach", res_reach
        assert np.allclose(state["T"][:3, 3], [0.10, 0.72, 0.20], atol=0.015)

        res_press_down = rt.press(2, direction="down")
        assert res_press_down["ok"] is True and res_press_down["direction"] == "down", res_press_down

        res_press_push = rt.press(2, direction="push")
        assert res_press_push["ok"] is True and res_press_push["direction"] == "push", res_press_push

        res_push = rt.push_to(1, 0)
        assert res_push["ok"] is True and res_push["skill"] == "push_to", res_push

        # Verify place(mode="at") releases right at the floating goal sphere center z.
        from dataclasses import replace
        port.finger_qpos_mode = "opening_sum"
        rt.embodiment = replace(rt.embodiment, finger_qpos_mode="opening_sum")
        state["closed"] = True
        state["gap"] = 0.04
        rt.held_id = 1
        rt.held_label = "red puck"
        rt.held_size = np.array([0.04, 0.04, 0.04])
        rt.held_obj_offset_tcp = np.zeros(3)
        res_place = rt.place(0, mode="at")
        assert res_place["ok"] is True and res_place["mode"] == "at", res_place
        assert state["release_tcp"] is not None
        assert abs(float(state["release_tcp"][2]) - 0.20) <= 0.015
    finally:
        bot_srv.shutdown()
        cgn_srv.shutdown()


def test_toggle_control_vertical_face_arc_sweep_vs_horizontal_knob():
    from steward.ego.graspnet_runtime import TrackedObj
    from steward.ego.specs import get_embodiment

    T_bc = np.eye(4, dtype=np.float64)
    T_bc[:3, :3] = matrix_from_quat([0.0, -0.333168, 0.0, 0.942868]) @ R_ST_FROM_CV
    T_bc[:3, 3] = [0.55, 0.20, 0.45]
    depth_mm = np.full((64, 64), 1000, dtype=np.uint16)

    # 1. Elevated lock lever on a vertical safe door face (3-DoF Sawyer): must run vertical_arc_sweep.
    T_init_mw = np.eye(4, dtype=np.float64)
    T_init_mw[:3, :3] = np.array([[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]], dtype=np.float64)
    T_init_mw[:3, 3] = [0.0, 0.50, 0.30]
    bot_srv, bot_url, state = _make_mock_port(T_init_mw, T_bc, depth_mm)
    cgn_srv, cgn_url = _make_mock_cgn(lambda _req: [])
    try:
        sawyer = get_embodiment("metaworld_sawyer").to_planner_spec()
        rt = GraspNetRuntime(
            Direct6DoFPort(bot_url), _MockSam3([]), GraspNetClient(cgn_url),
            embodiment=sawyer, enable_dual_view=False,
        )
        # Safe door wall at y=0.73 spanning z=[0.05, 0.28], lock lever protruding at y=0.68..0.70, z=0.19..0.23.
        xs = np.linspace(-0.08, 0.08, 9)
        zs = np.linspace(0.05, 0.28, 12)
        gx, gz = np.meshgrid(xs, zs, indexing="ij")
        wall_pts = np.column_stack([gx.ravel(), np.full(gx.size, 0.73), gz.ravel()])
        lx = np.linspace(-0.02, 0.06, 5)
        ly = np.linspace(0.68, 0.70, 3)
        lz = np.linspace(0.19, 0.23, 3)
        lgx, lgy, lgz = np.meshgrid(lx, ly, lz, indexing="ij")
        lock_pts = np.column_stack([lgx.ravel(), lgy.ravel(), lgz.ravel()])
        rt.scene_pts_base = np.concatenate([wall_pts, lock_pts], axis=0)
        rt.T_base_cam_cv = np.eye(4, dtype=np.float64)
        rt.T_base_cam_cv[:3, 3] = [0.0, 0.20, 0.35]
        rt.objects = {
            3: TrackedObj(
                id=3, label="lock", score=0.95,
                center=np.array([0.02, 0.69, 0.21]), size=np.array([0.08, 0.02, 0.04]),
                top_z=0.23, bottom_z=0.19, pts_base=lock_pts,
                mask=np.zeros((64, 64), dtype=bool), box_xyxy=(20, 20, 30, 30),
            )
        }
        state["cmds"].clear()
        res_off = rt.toggle_control(3, state="off")
        assert res_off["ok"] is True and res_off["mode"] == "vertical_arc_sweep", res_off
        off_zs = [c["tcp"][2][3] for c in state["cmds"] if "tcp" in c]
        assert min(off_zs) < 0.14  # sweeps downward below lock center (0.21)

        state["cmds"].clear()
        res_on = rt.toggle_control(3, state="on")
        assert res_on["ok"] is True and res_on["mode"] == "vertical_arc_sweep", res_on
        on_zs = [c["tcp"][2][3] for c in state["cmds"] if "tcp" in c]
        assert min(on_zs) < 0.14 and max(on_zs) > min(on_zs) + 0.04  # pushes upward from below pivot without jamming
    finally:
        bot_srv.shutdown()
        cgn_srv.shutdown()

    # 2. Low horizontal stove knob on 6-DoF Panda: must keep pinch_rotate behavior when holding succeeds.
    T_init_p = np.eye(4, dtype=np.float64)
    T_init_p[:3, :3] = _tool_down()
    T_init_p[:3, 3] = [0.40, 0.0, 0.25]
    bot_srv2, bot_url2, state2 = _make_mock_port(T_init_p, T_bc, depth_mm)
    cgn_srv2, cgn_url2 = _make_mock_cgn(lambda _req: [])
    try:
        rt2 = GraspNetRuntime(
            Direct6DoFPort(bot_url2), _MockSam3([]), GraspNetClient(cgn_url2), enable_dual_view=False,
        )
        knob_pts = np.array([[0.45, 0.0, 0.02], [0.47, 0.02, 0.04], [0.43, -0.02, 0.01]])
        rt2.scene_pts_base = knob_pts.copy()
        rt2.T_base_cam_cv = np.eye(4, dtype=np.float64)
        rt2.T_base_cam_cv[:3, 3] = [1.0, 0.0, 0.5]
        rt2.objects = {
            0: TrackedObj(
                id=0, label="stove knob", score=0.95,
                center=np.array([0.45, 0.0, 0.025]), size=np.array([0.04, 0.04, 0.03]),
                top_z=0.04, bottom_z=0.01, pts_base=knob_pts,
                mask=np.zeros((64, 64), dtype=bool), box_xyxy=(20, 20, 30, 30),
            )
        }
        state2["gap"] = 0.03
        res_knob = rt2.toggle_control(0, state="on")
        assert res_knob["ok"] is True and res_knob["mode"] == "pinch_rotate", res_knob
    finally:
        bot_srv2.shutdown()
        cgn_srv2.shutdown()


def test_robocasa_extra_cam_fusion_mobile_base_and_forward_press():
    from steward.ego.graspnet_runtime import TrackedObj
    from steward.ego.specs import get_embodiment

    # Mock multi-cam server with left (primary), right (extra), wrist, and odometry.
    T_bc_left = np.eye(4, dtype=np.float64)
    T_bc_left[:3, :3] = np.array([[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]], dtype=np.float64)
    T_bc_left[:3, 3] = [0.0, 0.35, 1.50]

    T_bc_right = np.eye(4, dtype=np.float64)
    T_bc_right[:3, :3] = T_bc_left[:3, :3].copy()
    T_bc_right[:3, 3] = [0.0, -0.35, 1.50]

    depth_left = np.full((64, 64), 2000, dtype=np.uint16)
    depth_right = np.full((64, 64), 2000, dtype=np.uint16)
    # Button patch visible ONLY in right shoulder camera at depth 0.70m -> base ~ [0.70, -0.35, 1.50].
    m_btn_right = np.zeros((64, 64), dtype=bool)
    m_btn_right[26:38, 26:38] = True
    depth_right[m_btn_right] = 700

    T_init = np.eye(4, dtype=np.float64)
    T_init[:3, :3] = _tool_down()
    T_init[:3, 3] = [0.47, 0.0, 1.28]

    odom = {"x": 1.0, "y": 2.0, "yaw": 0.0}
    cmds: list[dict] = []

    class _MockMobileCamPort:
        step_dt_s = 0.05
        orientation_controllable = True
        finger_qpos_mode = "opening_sum"
        max_width_m = 0.080
        min_hold_gap_m = 0.008
        width_grasp_check_reliable = True

        def identity(self):
            return {"embodiment": "robocasa-panda-omron"}

        def kinematics(self):
            return {
                "views": {
                    "robot0_agentview_left": {"camera_to_base": T_bc_left.tolist(), "fovy": 60.0, "width": 64, "height": 64},
                    "robot0_agentview_right": {"camera_to_base": T_bc_right.tolist(), "fovy": 60.0, "width": 64, "height": 64},
                }
            }

        def rgbd(self, cam):
            d = depth_right if cam == "robot0_agentview_right" else depth_left
            return {"rgb": np.zeros((64, 64, 3), dtype=np.uint8), "depth": d / 1000.0, "fovy": 60.0, "header": {}}

        def proprioception(self):
            return {"odometry": dict(odom), "gripper": {"state": "open", "fingerQpos": [0.04, -0.04]}}

        def tcp_pose(self, header=None):
            return T_init.copy()

        def odometry(self, prop=None):
            return (odom["x"], odom["y"], odom["yaw"])

        def move_base(self, x, y, yaw, **kw):
            cmds.append({"move_base": (x, y, yaw)})
            odom["x"], odom["y"], odom["yaw"] = float(x), float(y), float(yaw)
            return True

        def ik_check(self, chains, **kw):
            return {"results": [[{"reachable": True} for _ in ch] for ch in chains]}

        def set_gripper(self, state, **kw):
            cmds.append({"gripper": state})

        def move_tcp_collision_free(self, T_tgt, *a, **kw):
            cmds.append({"tcp_cf": T_tgt.copy()})
            T_init[:] = T_tgt

        def move_tcp_6dof(self, T_tgt, *a, **kw):
            cmds.append({"tcp": T_tgt.copy()})
            T_init[:] = T_tgt

        def step(self, seconds=0.05):
            return seconds

        @staticmethod
        def finger_gap(prop, *, mode="opening_sum", max_width_m=0.080):
            return 0.08

    class _MockCamSam:
        def segment(self, png_bytes, prompts, thr):
            # Return button only for right camera by checking call order via counter.
            _MockCamSam.calls += 1
            if _MockCamSam.calls == 2:
                return [("start button", 0.94, m_btn_right)]
            return []

    _MockCamSam.calls = 0

    rc_emb = get_embodiment("robocasa_panda_omron").to_planner_spec()
    port = _MockMobileCamPort()
    rt = GraspNetRuntime(
        port,
        _MockCamSam(),
        None,
        embodiment=rc_emb,
        primary_camera="robot0_agentview_left",
        wrist_camera="robot0_eye_in_hand",
        enable_dual_view=True,
    )
    rt.capture_raw = lambda cam, kin=None: {
        **port.rgbd(cam),
        "T_base_cam_cv": T_bc_right.copy() if cam == "robot0_agentview_right" else T_bc_left.copy(),
    }

    obs = rt.observe(["start button"])
    assert len(obs["objects"]) == 1, obs["objects"]
    btn_id = obs["objects"][0]["id"]
    assert obs["objects"][0]["views"] == ["robot0_agentview_right"]
    assert "robot0_agentview_right" in obs["extra_som_rgbs"]
    btn = rt.objects[btn_id]
    old_x, old_y = float(btn.center[0]), float(btn.center[1])
    assert abs(old_y - (-0.35)) < 0.05

    # Mobile-base approach aligns lateral y~0 and rigidly updates obj.center.
    res_app = rt.approach_target(btn_id)
    assert res_app["ok"] is True
    assert abs(float(rt.objects[btn_id].center[1])) < 0.02
    assert abs(float(rt.objects[btn_id].center[0]) - old_x) < 0.02
    assert abs(odom["y"] - (2.0 + old_y)) < 0.02

    # 6-DoF press(direction="push") pitches tool +Z horizontally forward into the button (+X).
    rt.T_base_cam_cv = T_bc_right.copy()
    rt.scene_pts_base = np.vstack([
        rt.objects[btn_id].pts_base,
        np.column_stack([np.full(20, old_x + 0.05), np.linspace(-0.04, 0.04, 20), np.linspace(1.45, 1.56, 20)]),
    ])
    cmds.clear()
    res_prs = rt.press(btn_id, direction="push")
    assert res_prs["ok"] is True and res_prs["mode"] == "forward_pitch_press", res_prs
    # Verify tool +Z points forward into +X (> 0.9).
    tcp_moves = [c["tcp"] for c in cmds if "tcp" in c]
    assert tcp_moves and float(tcp_moves[0][0, 2]) > 0.9

    # 3-DoF Sawyer press(direction="push") still falls back cleanly (never forward_pitch_press).
    sawyer = get_embodiment("metaworld_sawyer").to_planner_spec()
    port.orientation_controllable = False
    rt_s = GraspNetRuntime(port, _MockCamSam(), None, embodiment=sawyer, enable_dual_view=False)
    rt_s.T_base_cam_cv = np.eye(4); rt_s.T_base_cam_cv[:3, 3] = [0.0, 0.2, 0.35]
    rt_s.scene_pts_base = np.array([[0.0, 0.60, 0.12], [0.02, 0.62, 0.14], [-0.02, 0.58, 0.10]])
    rt_s.objects = {
        0: TrackedObj(
            id=0, label="button", score=0.9,
            center=np.array([0.0, 0.60, 0.12]), size=np.array([0.04, 0.04, 0.04]),
            top_z=0.14, bottom_z=0.10, pts_base=rt_s.scene_pts_base.copy(),
            mask=np.zeros((64, 64), dtype=bool), box_xyxy=(10, 10, 20, 20),
        )
    }
    res_ps = rt_s.press(0, direction="push")
    assert res_ps.get("mode") != "forward_pitch_press"


def test_robocasa_floor_frame_regressions_after_audit():
    from steward.ego.graspnet_runtime import TrackedObj
    from steward.ego.specs import get_embodiment

    rc_emb = get_embodiment("robocasa_panda_omron").to_planner_spec()
    T_bc = np.eye(4, dtype=np.float64)
    T_bc[:3, :3] = np.array([[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]], dtype=np.float64)
    T_bc[:3, 3] = [0.0, 0.0, 1.50]

    tcp_state = {"T": np.eye(4, dtype=np.float64), "release_z": None, "holding": True}
    tcp_state["T"][:3, :3] = _tool_down()
    tcp_state["T"][:3, 3] = [0.47, 0.0, 1.28]

    class _MockRCRegPort:
        step_dt_s = 0.05
        orientation_controllable = True
        finger_qpos_mode = "opening_sum"
        max_width_m = 0.080
        min_hold_gap_m = 0.008
        width_grasp_check_reliable = True

        def proprioception(self):
            return {"gripper": {"state": "closed" if tcp_state["holding"] else "open", "fingerQpos": [0.02, -0.02]}}

        def tcp_pose(self, header=None):
            return tcp_state["T"].copy()

        def ik_check(self, chains, **kw):
            return {"results": [[{"reachable": True} for _ in ch] for ch in chains]}

        def set_gripper(self, state, **kw):
            if state == "open":
                tcp_state["release_z"] = float(tcp_state["T"][2, 3])
                tcp_state["holding"] = False
            elif state == "close":
                tcp_state["holding"] = True

        def move_tcp_collision_free(self, T_tgt, *a, **kw):
            tcp_state["T"] = T_tgt.copy()

        def move_tcp_6dof(self, T_tgt, *a, **kw):
            tcp_state["T"] = T_tgt.copy()

        def step(self, seconds=0.05):
            return seconds

        @staticmethod
        def finger_gap(prop, *, mode="opening_sum", max_width_m=0.080):
            return 0.04 if tcp_state["holding"] else 0.08

    rt = GraspNetRuntime(_MockRCRegPort(), None, None, embodiment=rc_emb, enable_dual_view=False)
    rt.T_base_cam_cv = T_bc.copy()
    rt._last_wrist_cap = {"rgb": np.zeros((4, 4, 3), dtype=np.uint8)}
    rt._last_extra_caps = {"robot0_agentview_right": {"rgb": np.zeros((4, 4, 3), dtype=np.uint8)}}

    # Bug 1 regression: _rigid_transform_scene_after_base_move recomputes scene_pts_cv and clears stale caps.
    rt.scene_pts_base = np.array([[0.60, 0.30, 0.92], [0.62, 0.32, 0.92]])
    rt.scene_pts_cv = np.array([[0.0, 0.0, 0.1]])  # stale sentinel
    rt._rigid_transform_scene_after_base_move((0.0, 0.0, 0.0), (0.0, 0.30, 0.0))
    assert rt._last_wrist_cap is None and rt._last_extra_caps == {}
    assert np.allclose(rt.scene_pts_base[:, 1], [0.0, 0.02], atol=1e-6)
    # In T_bc (x_cv = -y_base, y_cv = -z_base, z_cv = +x_base), updated y_base~0 -> x_cv~0 (not stale 0.1).
    assert rt.scene_pts_cv.shape == (2, 3) and abs(float(rt.scene_pts_cv[0, 0])) < 0.05

    # Bug 2 regression: small 5 cm coaster on countertop z=0.90m must NOT trigger is_floating_goal in place(mode="on").
    gx, gy = np.meshgrid(np.linspace(0.45, 0.65, 10), np.linspace(-0.10, 0.10, 10))
    counter = np.column_stack([gx.ravel(), gy.ravel(), np.full(gx.size, 0.90)])
    coaster_pts = np.array([[0.55, 0.0, 0.90], [0.57, 0.02, 0.94], [0.53, -0.02, 0.92]])
    rt.scene_pts_base = np.vstack([counter, coaster_pts])
    rt.objects = {
        0: TrackedObj(
            id=0, label="coaster", score=0.95,
            center=np.array([0.55, 0.0, 0.92]), size=np.array([0.05, 0.05, 0.04]),
            top_z=0.94, bottom_z=0.90, pts_base=coaster_pts,
            mask=np.zeros((64, 64), dtype=bool), box_xyxy=(10, 10, 20, 20),
        )
    }
    rt.held_id = 99
    rt.held_label = "mug"
    rt.held_size = np.array([0.06, 0.06, 0.08])
    rt.held_obj_offset_tcp = np.zeros(3)
    res_pl = rt.place(0, mode="on")
    assert res_pl["ok"] is True
    assert tcp_state["release_z"] is not None and tcp_state["release_z"] > 0.94 + 0.02

    # Bug 4 regression: countertop stove knob at z=0.92m with backsplash behind it must run pinch_rotate, not vertical_arc_sweep.
    bz, by = np.meshgrid(np.linspace(0.90, 1.15, 10), np.linspace(-0.08, 0.08, 8))
    backsplash = np.column_stack([np.full(bz.size, 0.62), by.ravel(), bz.ravel()])
    rt.scene_pts_base = np.vstack([counter, backsplash, coaster_pts])
    tcp_state["holding"] = False  # start empty-handed; toggle_control closes on knob to pinch & rotate
    res_kn = rt.toggle_control(0, state="on")
    assert res_kn["ok"] is True and res_kn["mode"] == "pinch_rotate", res_kn


def test_open_articulated_handle_axis_and_flush_miss_guard():
    from steward.ego.graspnet_runtime import TrackedObj, _estimate_handle_bar_axis, _make_handle_tool_frames
    from steward.ego.specs import get_embodiment

    rc_emb = get_embodiment("robocasa_panda_omron").to_planner_spec()
    n_out = np.array([-1.0, 0.0, 0.0], dtype=np.float64)

    # Vertical cabinet handle bar: tall in Z, narrow in Y.
    zs = np.linspace(1.46, 1.70, 16)
    ys = np.linspace(0.24, 0.26, 3)
    vy, vz = np.meshgrid(ys, zs)
    vert_pts = np.column_stack([np.full(vy.size, 0.37), vy.ravel(), vz.ravel()])
    v_bar = _estimate_handle_bar_axis(vert_pts, n_out)
    assert v_bar is not None and abs(float(v_bar[2])) > 0.95
    R_vert = _make_handle_tool_frames(-n_out, v_bar, rc_emb.R_hand_to_tool)[0]
    # Jaw opening axis (+X) must be horizontal (perpendicular to Z) to straddle a vertical bar.
    assert abs(float(R_vert[2, 0])) < 0.15

    # Horizontal drawer handle bar: wide in Y, narrow in Z.
    ys_h = np.linspace(0.35, 0.60, 16)
    zs_h = np.linspace(0.77, 0.79, 3)
    hy, hz = np.meshgrid(ys_h, zs_h)
    horiz_pts = np.column_stack([np.full(hy.size, 0.33), hy.ravel(), hz.ravel()])
    h_bar = _estimate_handle_bar_axis(horiz_pts, n_out)
    assert h_bar is not None and abs(float(h_bar[1])) > 0.95
    R_horiz = _make_handle_tool_frames(-n_out, h_bar, rc_emb.R_hand_to_tool)[0]
    # Jaw opening axis (+X) must be vertical (perpendicular to Y) to straddle a horizontal bar.
    assert abs(float(R_horiz[1, 0])) < 0.15

    # Flush-close guard in open_articulated: empty air miss returns ok=False instead of false-positive ok=True.
    st = {"T": np.eye(4, dtype=np.float64), "closed": False, "gap": 0.08, "pulls": 0}
    st["T"][:3, :3] = _tool_down()
    st["T"][:3, 3] = [0.40, 0.0, 1.40]

    class _EmptyCGN:
        def propose(self, *a, **kw):
            return []

    class _MockHandlePort:
        step_dt_s = 0.05
        orientation_controllable = True
        finger_qpos_mode = "opening_sum"
        max_width_m = 0.080
        min_hold_gap_m = 0.008

        def odometry(self):
            return (0.0, 0.0, 0.0)

        def move_base(self, *a, **kw):
            return False

        def proprioception(self):
            return {"gripper": {"state": "closed" if st["closed"] else "open", "fingerQpos": [st["gap"] * 0.5, -st["gap"] * 0.5]}}

        def tcp_pose(self, header=None):
            return st["T"].copy()

        def ik_check(self, chains, **kw):
            return {"results": [[{"reachable": True} for _ in ch] for ch in chains]}

        def set_gripper(self, s, **kw):
            st["closed"] = s == "close"
            st["gap"] = 0.0005 if st["closed"] else 0.08  # closed flush on empty air

        def move_tcp_collision_free(self, T_tgt, *a, **kw):
            st["T"] = T_tgt.copy()
            return True

        def move_tcp_6dof(self, T_tgt, *a, **kw):
            if st["closed"]:
                st["pulls"] += 1
            st["T"] = T_tgt.copy()
            return True, {}

        def move_base(self, *a, **kw):
            return True

        @staticmethod
        def finger_gap(prop, *, mode="opening_sum", max_width_m=0.080):
            return st["gap"]

    T_bc = np.eye(4, dtype=np.float64)
    T_bc[:3, :3] = np.array([[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]], dtype=np.float64)
    T_bc[:3, 3] = [0.0, 0.0, 1.60]

    rt = GraspNetRuntime(_MockHandlePort(), None, _EmptyCGN(), embodiment=rc_emb, enable_dual_view=False)
    rt.T_base_cam_cv = T_bc.copy()
    rt.scene_pts_base = vert_pts.copy()
    rt.scene_pts_cv = np.zeros((0, 3), dtype=np.float64)
    rt.objects = {
        0: TrackedObj(
            id=0, label="cabinet handle", score=0.9,
            center=np.mean(vert_pts, axis=0), size=np.array([0.02, 0.03, 0.24]),
            top_z=float(np.max(vert_pts[:, 2])), bottom_z=float(np.min(vert_pts[:, 2])),
            pts_base=vert_pts.copy(), mask=np.zeros((64, 64), dtype=bool), box_xyxy=(10, 10, 20, 40),
        )
    }
    res_miss = rt.open_articulated(0)
    assert res_miss["ok"] is False and res_miss["pulled_m"] == 0.0 and st["pulls"] == 0, res_miss
    assert abs(float(st["T"][2, 0])) < 0.15  # approached with horizontal jaw-opening axis


def test_mobile_base_offset_tracking_and_deadband():
    from steward.ego.graspnet_runtime import TrackedObj
    from steward.ego.specs import get_embodiment

    rc_emb = get_embodiment("robocasa_panda_omron").to_planner_spec()
    odom_state = {"p": (1.0, 2.0, math.pi / 2.0), "moves": 0}

    class _MockBasePort:
        step_dt_s = 0.05
        orientation_controllable = True
        finger_qpos_mode = "opening_sum"
        max_width_m = 0.080
        min_hold_gap_m = 0.008

        def odometry(self):
            return odom_state["p"]

        def move_base(self, tx, ty, tyaw, dt_s=0.05):
            odom_state["p"] = (tx, ty, tyaw)
            odom_state["moves"] += 1
            return True

        def proprioception(self):
            return {"gripper": {"state": "open", "fingerQpos": [0.04, -0.04]}}

        @staticmethod
        def finger_gap(prop, *, mode="opening_sum", max_width_m=0.080):
            return 0.08

    rt = GraspNetRuntime(_MockBasePort(), None, None, embodiment=rc_emb, enable_dual_view=False)
    rt._ensure_initial_odom()
    # Target at |cy|=0.28m is inside widened deadband (<=0.34m) -> must NOT shift base.
    obj_near = TrackedObj(
        id=0, label="handle", score=0.9,
        center=np.array([0.45, 0.28, 1.50]), size=np.array([0.02, 0.04, 0.12]),
        top_z=1.56, bottom_z=1.44, pts_base=np.zeros((10, 3)),
        mask=np.zeros((64, 64), dtype=bool), box_xyxy=(10, 10, 20, 20),
    )
    assert rt._maybe_shift_base_for_target(obj_near) is False and odom_state["moves"] == 0

    res_mv = rt.move_base_local(dx_m=0.10, dy_m=0.40, dyaw_deg=0.0)
    assert res_mv["ok"] is True and odom_state["moves"] == 1
    st_sum = rt.state_summary()
    assert "base_offset_from_start" in st_sum
    assert abs(st_sum["base_offset_from_start"]["fwd_m"] - 0.10) < 1e-2
    assert abs(st_sum["base_offset_from_start"]["left_m"] - 0.40) < 1e-2

    # Fixed-base embodiment omits base_offset_from_start.
    sawyer = get_embodiment("metaworld_sawyer").to_planner_spec()
    rt_fix = GraspNetRuntime(_MockBasePort(), None, None, embodiment=sawyer, enable_dual_view=False)
    assert "base_offset_from_start" not in rt_fix.state_summary()


def test_inspect_wrist_front_facing_fallback_for_vertical_panel():
    from steward.ego.graspnet_runtime import TrackedObj
    from steward.ego.specs import get_embodiment

    rc_emb = get_embodiment("robocasa_panda_omron").to_planner_spec()
    T_tcp0 = np.eye(4, dtype=np.float64)
    T_tcp0[:3, :3] = _tool_down()
    T_tcp0[:3, 3] = [0.40, 0.0, 1.30]
    p_cam_in_tcp = np.array([0.0, 0.05, -0.097], dtype=np.float64)
    T_bc_wri0 = np.eye(4, dtype=np.float64)
    T_bc_wri0[:3, :3] = T_tcp0[:3, :3]
    T_bc_wri0[:3, 3] = T_tcp0[:3, 3] + T_tcp0[:3, :3] @ p_cam_in_tcp
    T_tcp_cam = np.linalg.inv(T_tcp0) @ T_bc_wri0

    moved = {"T": None}
    depth = np.full((64, 64), 0.30, dtype=np.float32)
    rgb = np.full((64, 64, 3), 128, dtype=np.uint8)

    class _MockWallInspectPort:
        step_dt_s = 0.05
        orientation_controllable = True
        finger_qpos_mode = "opening_sum"
        max_width_m = 0.080
        min_hold_gap_m = 0.008

        def proprioception(self):
            return {"gripper": {"state": "open", "fingerQpos": [0.04, -0.04]}}

        def tcp_pose(self, header=None):
            return (moved["T"] if moved["T"] is not None else T_tcp0).copy()

        def kinematics(self):
            T_now = self.tcp_pose()
            T_w = T_now @ T_tcp_cam
            return {
                "views": {
                    "robot0_eye_in_hand": {"camera_to_base": T_w.tolist(), "fovy": 55.0, "width": 64, "height": 64},
                }
            }

        def rgbd(self, cam):
            return {"rgb": rgb, "depth": depth, "fovy": 55.0, "header": {}}

        def ik_check(self, chains, **kw):
            # Reject top-down poses (pointing along -Z); accept front-facing poses (camera pointing along +X).
            out = []
            for ch in chains:
                T_c = np.asarray(ch[0], dtype=np.float64).reshape(4, 4)
                T_cam_c = T_c @ T_tcp_cam
                is_front = float(T_cam_c[0, 2]) > 0.85
                out.append([{"reachable": is_front}])
            return {"results": out}

        def move_tcp_collision_free(self, T_tgt, *a, **kw):
            moved["T"] = T_tgt.copy()
            return True

        @staticmethod
        def finger_gap(prop, *, mode="opening_sum", max_width_m=0.080):
            return 0.08

    T_bc = np.eye(4, dtype=np.float64)
    T_bc[:3, :3] = np.array([[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]], dtype=np.float64)
    T_bc[:3, 3] = [0.0, 0.0, 1.55]

    rt = GraspNetRuntime(_MockWallInspectPort(), _MockSam3([]), None, embodiment=rc_emb, enable_dual_view=True)
    rt.T_base_cam_cv = T_bc.copy()
    btn_pts = np.array([[0.58, -0.10, 1.53], [0.58, -0.12, 1.52], [0.58, -0.08, 1.54]])
    wy, wz = np.meshgrid(np.linspace(-0.18, -0.02, 6), np.linspace(1.48, 1.58, 6))
    wall_pts = np.column_stack([np.full(wy.size, 0.62), wy.ravel(), wz.ravel()])
    rt.scene_pts_base = np.vstack([btn_pts, wall_pts])
    rt.objects = {
        0: TrackedObj(
            id=0, label="start button", score=0.9,
            center=np.mean(btn_pts, axis=0), size=np.array([0.01, 0.04, 0.02]),
            top_z=1.54, bottom_z=1.52, pts_base=btn_pts,
            mask=np.zeros((64, 64), dtype=bool), box_xyxy=(20, 20, 30, 30),
        )
    }
    res = rt.inspect_wrist(target_id=0, prompts=["start button"])
    assert res["ok"] is True and moved["T"] is not None, res
    T_cam_final = moved["T"] @ T_tcp_cam
    # Wrist camera optical axis (+Z) looks horizontally at wall (+X), and sits ~0.24m in front of button.
    assert float(T_cam_final[0, 2]) > 0.85
    assert abs(float(T_cam_final[0, 3]) - (0.58 - 0.24)) < 0.05


def test_place_roofed_shelf_and_press_flush_wall_guards():
    from steward.ego.graspnet_runtime import TrackedObj
    from steward.ego.specs import get_embodiment

    rc_emb = get_embodiment("robocasa_panda_omron").to_planner_spec()
    T_bc = np.eye(4, dtype=np.float64)
    T_bc[:3, :3] = np.array([[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]], dtype=np.float64)
    T_bc[:3, 3] = [0.0, 0.0, 1.60]

    st = {"T": np.eye(4, dtype=np.float64), "holding": True, "opened": False, "stall_place": False, "cmds": []}
    st["T"][:3, :3] = _tool_down()
    st["T"][:3, 3] = [0.40, 0.0, 1.30]

    class _MockShelfPort:
        step_dt_s = 0.05
        orientation_controllable = True
        finger_qpos_mode = "opening_sum"
        max_width_m = 0.080
        min_hold_gap_m = 0.008

        def proprioception(self):
            return {"gripper": {"state": "closed" if st["holding"] else "open", "fingerQpos": [0.02, -0.02]}}

        def tcp_pose(self, header=None):
            return st["T"].copy()

        def ik_check(self, chains, **kw):
            return {"results": [[{"reachable": True} for _ in ch] for ch in chains]}

        def set_gripper(self, s, **kw):
            if s == "open":
                st["opened"] = True
                st["holding"] = False
            elif s == "close":
                st["holding"] = True

        def move_tcp_collision_free(self, T_tgt, *a, **kw):
            st["T"] = T_tgt.copy()
            return True

        def move_tcp_6dof(self, T_tgt, *a, **kw):
            st["cmds"].append(T_tgt.copy())
            if not st["stall_place"]:
                st["T"] = T_tgt.copy()
            return True, {}

        def step(self, seconds=0.05):
            return seconds

        @staticmethod
        def finger_gap(prop, *, mode="opening_sum", max_width_m=0.080):
            return 0.04 if st["holding"] else 0.08

    rt = GraspNetRuntime(_MockShelfPort(), None, None, embodiment=rc_emb, enable_dual_view=False)
    rt.T_base_cam_cv = T_bc.copy()
    sx, sy = np.meshgrid(np.linspace(0.45, 0.65, 8), np.linspace(-0.15, 0.15, 8))
    shelf_pts = np.column_stack([sx.ravel(), sy.ravel(), np.full(sx.size, 1.41)])
    roof_pts = np.column_stack([sx.ravel(), sy.ravel(), np.full(sx.size, 1.70)])
    rt.scene_pts_base = np.vstack([shelf_pts, roof_pts])
    rt.objects = {
        0: TrackedObj(
            id=0, label="cabinet shelf", score=0.9,
            center=np.array([0.55, 0.0, 1.40]), size=np.array([0.20, 0.30, 0.03]),
            top_z=1.415, bottom_z=1.385, pts_base=shelf_pts,
            mask=np.zeros((64, 64), dtype=bool), box_xyxy=(10, 10, 40, 20),
        )
    }
    rt.held_id = 7
    rt.held_label = "cup"
    rt.held_size = np.array([0.06, 0.06, 0.08])
    rt.held_obj_offset_tcp = np.zeros(3)

    # Shelf with overhead roof triggers horizontal_insert and places above top_z (not bottom_z).
    res_ok = rt.place(0, mode="into")
    assert res_ok["ok"] is True and res_ok["horizontal_insert"] is True, res_ok
    assert float(st["cmds"][0][2, 3]) > 1.415 + 0.02

    # Unreachable place (err > 0.18m) keeps gripper closed and returns ok=False.
    st["holding"] = True
    st["opened"] = False
    st["stall_place"] = True
    rt.held_id = 7
    res_far = rt.place(0, mode="into")
    assert res_far["ok"] is False and st["opened"] is False and st["holding"] is True, res_far

    # Flush vertical-wall button: direction="auto" selects forward_pitch_press ("push"),
    # while explicit direction="down" is strictly honored (never overridden to "push").
    st["stall_place"] = False
    btn_pts = np.array([[0.58, 0.0, 1.53], [0.58, -0.02, 1.52], [0.58, 0.02, 1.54],
                        [0.58, -0.01, 1.53], [0.58, 0.01, 1.53], [0.58, 0.0, 1.525]])
    wy, wz = np.meshgrid(np.linspace(-0.08, 0.08, 6), np.linspace(1.48, 1.58, 6))
    wall_pts = np.column_stack([np.full(wy.size, 0.62), wy.ravel(), wz.ravel()])
    rt.scene_pts_base = np.vstack([btn_pts, wall_pts])
    rt.objects[1] = TrackedObj(
        id=1, label="start button", score=0.9,
        center=np.mean(btn_pts, axis=0), size=np.array([0.01, 0.04, 0.02]),
        top_z=1.54, bottom_z=1.52, pts_base=btn_pts,
        mask=np.zeros((64, 64), dtype=bool), box_xyxy=(10, 10, 20, 20),
    )
    res_auto = rt.press(1, direction="auto")
    assert res_auto["ok"] is True and res_auto["direction"] == "push" and res_auto["mode"] == "forward_pitch_press", res_auto
    res_down = rt.press(1, direction="down")
    assert res_down["ok"] is True and res_down["direction"] == "down", res_down


def test_open_holding_guard_and_adaptive_pull_and_hinge_arc():
    from steward.ego.graspnet_runtime import TrackedObj
    from steward.ego.specs import get_embodiment

    rc_emb = get_embodiment("robocasa_panda_omron").to_planner_spec()
    T_bc = np.eye(4, dtype=np.float64)
    T_bc[:3, :3] = np.array([[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]], dtype=np.float64)
    T_bc[:3, 3] = [0.0, 0.0, 1.50]

    st = {
        "T": np.eye(4, dtype=np.float64),
        "closed": True,
        "gap": 0.035,
        "mode": "short_drawer",
        "pull_steps": 0,
        "pull_positions": [],
        "opened": False,
    }
    st["T"][:3, :3] = _tool_down()
    st["T"][:3, 3] = [0.40, 0.0, 0.80]
    p_orig = np.array([0.50, 0.0, 0.80], dtype=np.float64)

    class _EmptyCGN:
        def propose(self, *a, **kw):
            return []

    class _MockArticPort:
        step_dt_s = 0.05
        orientation_controllable = True
        finger_qpos_mode = "opening_sum"
        max_width_m = 0.080
        min_hold_gap_m = 0.008

        def odometry(self):
            return (0.0, 0.0, 0.0)

        def move_base(self, *a, **kw):
            return False

        def proprioception(self):
            return {"gripper": {"state": "closed" if st["closed"] else "open", "fingerQpos": [st["gap"] * 0.5, -st["gap"] * 0.5]}}

        def tcp_pose(self, header=None):
            return st["T"].copy()

        def ik_check(self, chains, **kw):
            return {"results": [[{"reachable": True} for _ in ch] for ch in chains]}

        def set_gripper(self, s, **kw):
            if s == "open":
                st["opened"] = True
                st["closed"] = False
                st["gap"] = 0.08
            else:
                st["closed"] = True
                st["gap"] = 0.035

        def move_tcp_collision_free(self, T_tgt, *a, **kw):
            st["T"] = T_tgt.copy()
            return True

        def move_tcp_6dof(self, T_tgt, *a, **kw):
            T_next = T_tgt.copy()
            if st["closed"]:
                st["pull_steps"] += 1
                if st["mode"] == "short_drawer":
                    # Hard mechanical end-stop at 0.16m from p_orig (x = 0.50 -> 0.34).
                    T_next[0, 3] = max(p_orig[0] - 0.16, float(T_tgt[0, 3]))
                    T_next[1, 3] = 0.0
                elif st["mode"] == "hinge_door":
                    # Simulate pivoting door arc deflecting strongly toward +Y.
                    dx_pull = max(0.0, p_orig[0] - float(T_tgt[0, 3]))
                    T_next[0, 3] = float(T_tgt[0, 3])
                    T_next[1, 3] = float(st["T"][1, 3]) + 0.55 * max(0.0, float(st["T"][0, 3] - T_tgt[0, 3]))
                    _ = dx_pull
                st["pull_positions"].append(T_next[:3, 3].copy())
            st["T"] = T_next
            return True, {}

        def move_base(self, *a, **kw):
            return True

        @staticmethod
        def finger_gap(prop, *, mode="opening_sum", max_width_m=0.080):
            return st["gap"]

    rt = GraspNetRuntime(_MockArticPort(), None, _EmptyCGN(), embodiment=rc_emb, enable_dual_view=False)
    rt.T_base_cam_cv = T_bc.copy()
    ys = np.linspace(-0.08, 0.08, 10)
    zs = np.linspace(0.79, 0.81, 3)
    hy, hz = np.meshgrid(ys, zs)
    h_pts = np.column_stack([np.full(hy.size, 0.50), hy.ravel(), hz.ravel()])
    rt.scene_pts_base = h_pts.copy()
    rt.scene_pts_cv = np.zeros((0, 3), dtype=np.float64)
    rt.objects = {
        0: TrackedObj(
            id=0, label="drawer handle", score=0.9,
            center=p_orig.copy(), size=np.array([0.02, 0.16, 0.02]),
            top_z=0.81, bottom_z=0.79, pts_base=h_pts.copy(),
            mask=np.zeros((64, 64), dtype=bool), box_xyxy=(10, 10, 30, 20),
        )
    }

    # 1. While holding an object, open_articulated refuses without opening the gripper.
    res_hold = rt.open_articulated(0)
    assert res_hold["ok"] is False and st["opened"] is False and st["closed"] is True, res_hold

    # 2. Short drawer hits end-stop at 0.16m and stops early (does NOT march through 0.29/0.36/0.44m).
    st["closed"] = False
    st["gap"] = 0.08
    st["pull_steps"] = 0
    st["pull_positions"].clear()
    res_short = rt.open_articulated(0)
    assert res_short["ok"] is True and 0.14 <= res_short["pulled_m"] <= 0.18, res_short
    assert st["pull_steps"] <= 4, st["pull_steps"]

    # 3. Hinged door lateral deflection adapts pull direction smoothly (+Y rotation of hold pose).
    st["mode"] = "hinge_door"
    st["closed"] = False
    st["gap"] = 0.08
    st["pull_steps"] = 0
    st["pull_positions"].clear()
    res_hinge = rt.open_articulated(0)
    assert res_hinge["ok"] is True and res_hinge["pulled_m"] >= 0.30, res_hinge
    assert len(st["pull_positions"]) >= 4
    assert float(st["pull_positions"][-1][1]) > 0.08


def test_place_forward_pitch_fallback_press_palm_roll_and_distant_toggle():
    from steward.ego.graspnet_runtime import TrackedObj
    from steward.ego.specs import get_embodiment

    rc_emb = get_embodiment("robocasa_panda_omron").to_planner_spec()
    T_bc = np.eye(4, dtype=np.float64)
    T_bc[:3, :3] = np.array([[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]], dtype=np.float64)
    T_bc[:3, 3] = [0.0, 0.0, 1.55]

    st = {"T": np.eye(4, dtype=np.float64), "holding": True, "cmds": []}
    st["T"][:3, :3] = _tool_down()
    st["T"][:3, 3] = [0.46, 0.0, 1.28]

    class _MockKinPort:
        step_dt_s = 0.05
        orientation_controllable = True
        finger_qpos_mode = "opening_sum"
        max_width_m = 0.080
        min_hold_gap_m = 0.008

        def odometry(self):
            return (0.0, 0.0, 0.0)

        def move_base(self, *a, **kw):
            return False

        def proprioception(self):
            return {"gripper": {"state": "closed" if st["holding"] else "open", "fingerQpos": [0.02, -0.02]}}

        def tcp_pose(self, header=None):
            return st["T"].copy()

        def ik_check(self, chains, **kw):
            # Reject strictly top-down (R[2,2] < -0.92) for high/distant targets; allow pitched poses.
            out = []
            for ch in chains:
                c_res = []
                for T_raw in ch:
                    T_c = np.asarray(T_raw, dtype=np.float64).reshape(4, 4)
                    is_high_or_far = float(T_c[2, 3]) >= 1.38 or float(T_c[0, 3]) >= 0.80
                    ok = (not is_high_or_far) or float(T_c[2, 2]) > -0.90
                    c_res.append({"reachable": ok})
                out.append(c_res)
            return {"results": out}

        def set_gripper(self, s, **kw):
            st["holding"] = s == "close"

        def move_tcp_collision_free(self, T_tgt, *a, **kw):
            st["cmds"].append(T_tgt.copy())
            st["T"] = T_tgt.copy()
            return True

        def move_tcp_6dof(self, T_tgt, *a, **kw):
            st["cmds"].append(T_tgt.copy())
            st["T"] = T_tgt.copy()
            return True, {}

        def step(self, seconds=0.05):
            return seconds

        @staticmethod
        def finger_gap(prop, *, mode="opening_sum", max_width_m=0.080):
            return 0.04 if st["holding"] else 0.08

    rt = GraspNetRuntime(_MockKinPort(), None, None, embodiment=rc_emb, enable_dual_view=False)
    rt.T_base_cam_cv = T_bc.copy()

    # 1. place() on elevated deep shelf falls back to forward-pitched horizontal insert and succeeds.
    sx, sy = np.meshgrid(np.linspace(0.68, 0.90, 8), np.linspace(-0.15, 0.15, 6))
    shelf_pts = np.column_stack([sx.ravel(), sy.ravel(), np.full(sx.size, 1.40)])
    rt.scene_pts_base = shelf_pts.copy()
    rt.objects = {
        0: TrackedObj(
            id=0, label="cabinet shelf", score=0.9,
            center=np.array([0.82, 0.0, 1.40]), size=np.array([0.22, 0.30, 0.03]),
            top_z=1.415, bottom_z=1.385, pts_base=shelf_pts,
            mask=np.zeros((64, 64), dtype=bool), box_xyxy=(10, 10, 40, 20),
        )
    }
    rt.held_id = 7
    rt.held_label = "cup"
    rt.held_size = np.array([0.06, 0.06, 0.08])
    rt.held_obj_offset_tcp = np.zeros(3)
    res_pl = rt.place(0, mode="on")
    assert res_pl["ok"] is True and res_pl["horizontal_insert"] is True, res_pl
    assert any(float(c[2, 2]) > -0.90 for c in st["cmds"])

    # 2. press() next to protruding microwave door handle picks +-90deg vertical palm roll and retracts 0.18m.
    st["cmds"].clear()
    st["holding"] = False
    by_b, bz_b = np.meshgrid(np.linspace(-0.299, -0.269, 6), np.linspace(1.525, 1.540, 3))
    btn_pts = np.column_stack([np.full(by_b.size, 0.532), by_b.ravel(), bz_b.ravel()])
    hy, hz = np.meshgrid(np.linspace(-0.245, -0.220, 4), np.linspace(1.48, 1.62, 8))
    door_handle = np.column_stack([np.full(hy.size, 0.490), hy.ravel(), hz.ravel()])
    wy, wz = np.meshgrid(np.linspace(-0.36, -0.24, 6), np.linspace(1.48, 1.60, 6))
    wall_pts = np.column_stack([np.full(wy.size, 0.560), wy.ravel(), wz.ravel()])
    rt.scene_pts_base = np.vstack([btn_pts, door_handle, wall_pts])
    rt.objects[1] = TrackedObj(
        id=1, label="start button", score=0.9,
        center=np.array([0.532, -0.284, 1.533]), size=np.array([0.01, 0.03, 0.02]),
        top_z=1.54, bottom_z=1.525, pts_base=btn_pts,
        mask=np.zeros((64, 64), dtype=bool), box_xyxy=(10, 10, 20, 20),
    )
    res_pr = rt.press(1, direction="push")
    assert res_pr["ok"] is True and res_pr["mode"] == "forward_pitch_press", res_pr
    assert abs(float(res_pr["roll_deg"])) == 90.0, res_pr
    # Last command retracts >= 0.17m in front of button (x <= 0.532 - 0.17).
    assert float(st["cmds"][-1][0, 3]) <= 0.532 - 0.17, st["cmds"][-1][:3, 3]

    # 3. toggle_control() on distant lever (x=0.90m) falls back to forward-pitched pose when R_down fails IK.
    st["cmds"].clear()
    st["holding"] = False
    lv_pts = np.array([[0.90, 0.0, 0.98], [0.90, -0.02, 0.97], [0.90, 0.02, 1.00],
                       [0.91, 0.0, 0.98], [0.89, 0.0, 0.99], [0.90, 0.01, 0.99]])
    rt.scene_pts_base = lv_pts.copy()
    rt.objects[2] = TrackedObj(
        id=2, label="faucet handle", score=0.9,
        center=np.array([0.90, 0.0, 0.985]), size=np.array([0.03, 0.04, 0.04]),
        top_z=1.00, bottom_z=0.97, pts_base=lv_pts,
        mask=np.zeros((64, 64), dtype=bool), box_xyxy=(10, 10, 20, 20),
    )
    res_tg = rt.toggle_control(2, state="on")
    assert res_tg["ok"] is True, res_tg
    assert any(float(c[2, 2]) > -0.90 for c in st["cmds"])


def test_libero_drawer_not_roofed_mw_lock_vertical_arc_and_base_stepback():
    from steward.ego.graspnet_runtime import TrackedObj
    from steward.ego.specs import get_embodiment

    # 1. Open-top drawer (size[2]=0.11m) with stray points overhead must NOT trigger horizontal_insert (libero_90_29).
    panda = get_embodiment("franka_panda").to_planner_spec()
    T_bc = np.eye(4, dtype=np.float64)
    T_bc[:3, :3] = np.array([[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]], dtype=np.float64)
    T_bc[:3, 3] = [0.0, 0.0, 0.70]
    st = {"T": np.eye(4, dtype=np.float64), "holding": True, "odom": (0.0, 0.0, 0.0), "base_moves": 0, "gap": 0.035}
    st["T"][:3, :3] = _tool_down()
    st["T"][:3, 3] = [0.40, 0.0, 0.35]

    class _Port:
        step_dt_s = 0.05
        orientation_controllable = True
        finger_qpos_mode = "opening_sum"
        max_width_m = 0.080
        min_hold_gap_m = 0.008

        def odometry(self):
            return st["odom"]

        def move_base(self, tx, ty, tyaw, dt_s=0.05):
            st["odom"] = (tx, ty, tyaw)
            st["base_moves"] += 1
            return True

        def proprioception(self):
            return {"gripper": {"state": "closed" if st["holding"] else "open", "fingerQpos": [st["gap"] * 0.5, -st["gap"] * 0.5]}}

        def tcp_pose(self, header=None):
            return st["T"].copy()

        def ik_check(self, chains, **kw):
            return {"results": [[{"reachable": True} for _ in ch] for ch in chains]}

        def set_gripper(self, s, **kw):
            st["holding"] = s == "close"
            st["gap"] = 0.035 if st["holding"] else 0.08

        def move_tcp_collision_free(self, T_tgt, *a, **kw):
            st["T"] = T_tgt.copy()
            return True

        def move_tcp_6dof(self, T_tgt, *a, **kw):
            T_n = T_tgt.copy()
            # Stall drawer arm pull at 0.20m to test mobile-base step-back extension.
            if st.get("clamp_x", True) and st["holding"] and T_n[0, 3] < 0.30:
                T_n[0, 3] = 0.30
                st["T"] = T_n
                return False, {}
            st["T"] = T_n
            return True, {}

        def step(self, seconds=0.05):
            return seconds

        @staticmethod
        def finger_gap(prop, *, mode="opening_sum", max_width_m=0.080):
            return st["gap"]

    rt_p = GraspNetRuntime(_Port(), None, None, embodiment=panda, enable_dual_view=False)
    rt_p.T_base_cam_cv = T_bc.copy()
    dx, dy = np.meshgrid(np.linspace(0.42, 0.58, 6), np.linspace(0.05, 0.25, 6))
    drawer_pts = np.column_stack([dx.ravel(), dy.ravel(), np.full(dx.size, 0.14)])
    # Stray narrow vertical arm cluster above drawer (xy_span=0.03, z_spread=0.20).
    stray_z = np.linspace(0.32, 0.55, 20)
    stray_pts = np.column_stack([np.full(20, 0.50), np.full(20, 0.15) + np.linspace(-0.01, 0.01, 20), stray_z])
    rt_p.scene_pts_base = np.vstack([drawer_pts, stray_pts])
    rt_p.objects = {
        0: TrackedObj(
            id=0, label="drawer", score=0.9,
            center=np.array([0.50, 0.15, 0.14]), size=np.array([0.16, 0.20, 0.11]),
            top_z=0.195, bottom_z=0.085, pts_base=drawer_pts,
            mask=np.zeros((64, 64), dtype=bool), box_xyxy=(10, 10, 30, 30),
        )
    }
    rt_p.held_id = 5
    rt_p.held_label = "bowl"
    rt_p.held_size = np.array([0.08, 0.08, 0.05])
    rt_p.held_obj_offset_tcp = np.zeros(3)
    res_dr = rt_p.place(0, mode="into")
    assert res_dr["ok"] is True and res_dr["horizontal_insert"] is False, res_dr

    # 2. Tall vertical door lock (size[2]=0.09m) near table still runs vertical_arc_sweep (door-unlock-v3).
    sawyer = get_embodiment("metaworld_sawyer").to_planner_spec()
    port_s = _Port()
    port_s.orientation_controllable = False
    rt_mw = GraspNetRuntime(port_s, None, None, embodiment=sawyer, enable_dual_view=False)
    rt_mw.T_base_cam_cv = np.eye(4); rt_mw.T_base_cam_cv[:3, 3] = [0.0, 0.2, 0.35]
    tx, ty = np.meshgrid(np.linspace(-0.15, 0.15, 6), np.linspace(0.55, 0.72, 5))
    table_pts = np.column_stack([tx.ravel(), ty.ravel(), np.full(tx.size, 0.02)])
    bx, bz = np.meshgrid(np.linspace(-0.12, 0.12, 6), np.linspace(0.02, 0.20, 6))
    door_wall = np.column_stack([bx.ravel(), np.full(bx.size, 0.74), bz.ravel()])
    lock_pts = np.array([[0.0, 0.70, 0.03], [0.01, 0.70, 0.07], [-0.01, 0.70, 0.12], [0.0, 0.70, 0.09]])
    rt_mw.scene_pts_base = np.vstack([table_pts, door_wall, lock_pts])
    rt_mw.objects = {
        0: TrackedObj(
            id=0, label="grey lock handle", score=0.9,
            center=np.array([0.0, 0.70, 0.075]), size=np.array([0.02, 0.03, 0.09]),
            top_z=0.12, bottom_z=0.03, pts_base=lock_pts,
            mask=np.zeros((64, 64), dtype=bool), box_xyxy=(10, 10, 20, 30),
        )
    }
    st["holding"] = False
    st["clamp_x"] = False
    res_lk = rt_mw.toggle_control(0, state="on")
    st["clamp_x"] = True
    assert res_lk["ok"] is True and res_lk["mode"] == "vertical_arc_sweep", res_lk

    # 3. Mobile-base open_articulated steps base back when arm stalls at ~0.20m while gripping handle.
    rc_emb = get_embodiment("robocasa_panda_omron").to_planner_spec()
    class _EmptyCGN:
        def propose(self, *a, **kw):
            return []
    rt_rc = GraspNetRuntime(_Port(), None, _EmptyCGN(), embodiment=rc_emb, enable_dual_view=False)
    rt_rc.T_base_cam_cv = T_bc.copy()
    ys = np.linspace(-0.08, 0.08, 10)
    zs = np.linspace(0.79, 0.81, 3)
    hy, hz = np.meshgrid(ys, zs)
    h_pts = np.column_stack([np.full(hy.size, 0.50), hy.ravel(), hz.ravel()])
    rt_rc.scene_pts_base = h_pts.copy()
    rt_rc.scene_pts_cv = np.zeros((0, 3), dtype=np.float64)
    rt_rc.objects = {
        0: TrackedObj(
            id=0, label="drawer handle", score=0.9,
            center=np.array([0.50, 0.0, 0.80]), size=np.array([0.02, 0.16, 0.02]),
            top_z=0.81, bottom_z=0.79, pts_base=h_pts,
            mask=np.zeros((64, 64), dtype=bool), box_xyxy=(10, 10, 30, 20),
        )
    }
    st["holding"] = False
    st["gap"] = 0.08
    st["odom"] = (0.0, 0.0, 0.0)
    st["base_moves"] = 0
    res_op = rt_rc.open_articulated(0)
    assert res_op["ok"] is True and st["base_moves"] >= 1 and res_op["pulled_m"] >= 0.35, (res_op, st["base_moves"])


def test_inspect_sideways_normal_multi_stepback_and_distant_vertical_sweep():
    from steward.ego.graspnet_runtime import TrackedObj
    from steward.ego.specs import get_embodiment

    rc_emb = get_embodiment("robocasa_panda_omron").to_planner_spec()
    T_tcp0 = np.eye(4, dtype=np.float64)
    T_tcp0[:3, :3] = _tool_down()
    T_tcp0[:3, 3] = [0.46, 0.0, 1.28]
    p_cam_in_tcp = np.array([0.0, 0.05, -0.097], dtype=np.float64)
    T_bc_wri0 = np.eye(4, dtype=np.float64)
    T_bc_wri0[:3, :3] = T_tcp0[:3, :3]
    T_bc_wri0[:3, 3] = T_tcp0[:3, 3] + T_tcp0[:3, :3] @ p_cam_in_tcp
    T_tcp_cam = np.linalg.inv(T_tcp0) @ T_bc_wri0

    st = {"T": T_tcp0.copy(), "holding": False, "gap": 0.08, "odom": (0.0, 0.0, 0.0), "base_moves": 0, "cmds": [], "block_base": False}
    depth = np.full((64, 64), 0.30, dtype=np.float32)
    rgb = np.full((64, 64, 3), 128, dtype=np.uint8)

    class _MockV5Port:
        step_dt_s = 0.05
        orientation_controllable = True
        finger_qpos_mode = "opening_sum"
        max_width_m = 0.080
        min_hold_gap_m = 0.008

        def odometry(self):
            return st["odom"]

        def move_base(self, tx, ty, tyaw, dt_s=0.05):
            if st["block_base"]:
                return False
            st["odom"] = (tx, ty, tyaw)
            st["base_moves"] += 1
            return True

        def proprioception(self):
            return {"gripper": {"state": "closed" if st["holding"] else "open", "fingerQpos": [st["gap"] * 0.5, -st["gap"] * 0.5]}}

        def tcp_pose(self, header=None):
            return st["T"].copy()

        def kinematics(self):
            T_w = st["T"] @ T_tcp_cam
            return {"views": {"robot0_eye_in_hand": {"camera_to_base": T_w.tolist(), "fovy": 55.0, "width": 64, "height": 64}}}

        def rgbd(self, cam):
            return {"rgb": rgb, "depth": depth, "fovy": 55.0, "header": {}}

        def ik_check(self, chains, **kw):
            out = []
            for ch in chains:
                c_res = []
                for T_raw in ch:
                    T_c = np.asarray(T_raw, dtype=np.float64).reshape(4, 4)
                    # For inspect: only accept robot-facing camera pointing roughly along +X (not sideways).
                    # For distant vertical_arc_sweep (x >= 0.85): require pitched R[2,2] > -0.90.
                    if float(T_c[0, 3]) >= 0.85:
                        ok = float(T_c[2, 2]) > -0.90
                    elif float(T_c[2, 3]) >= 1.45:
                        T_cam_c = T_c @ T_tcp_cam
                        ok = float(T_cam_c[0, 2]) > 0.70
                    else:
                        ok = True
                    c_res.append({"reachable": ok})
                out.append(c_res)
            return {"results": out}

        def set_gripper(self, s, **kw):
            st["holding"] = s == "close"
            st["gap"] = 0.035 if st["holding"] else 0.08

        def move_tcp_collision_free(self, T_tgt, *a, **kw):
            st["cmds"].append(T_tgt.copy())
            st["T"] = T_tgt.copy()
            return True

        def move_tcp_6dof(self, T_tgt, *a, **kw):
            T_n = T_tgt.copy()
            if st["holding"] and T_n[0, 3] < 0.34:
                T_n[0, 3] = 0.34
                st["cmds"].append(T_n.copy())
                st["T"] = T_n
                return False, {}
            st["cmds"].append(T_n.copy())
            st["T"] = T_n
            return True, {}

        def step(self, seconds=0.05):
            return seconds

        @staticmethod
        def finger_gap(prop, *, mode="opening_sum", max_width_m=0.080):
            return st["gap"]

    T_bc = np.eye(4, dtype=np.float64)
    T_bc[:3, :3] = np.array([[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]], dtype=np.float64)
    T_bc[:3, 3] = [0.0, 0.0, 1.55]

    # 1. Elevated corner keypad with sideways normal still succeeds via robot-facing normal fallback.
    rt = GraspNetRuntime(_MockV5Port(), _MockSam3([]), None, embodiment=rc_emb, enable_dual_view=True)
    rt.T_base_cam_cv = T_bc.copy()
    kx, kz = np.meshgrid(np.linspace(0.50, 0.56, 4), np.linspace(1.50, 1.66, 5))
    side_pts = np.column_stack([kx.ravel(), np.full(kx.size, -0.32), kz.ravel()])
    rt.scene_pts_base = side_pts.copy()
    rt.objects = {
        0: TrackedObj(
            id=0, label="microwave control panel", score=0.9,
            center=np.array([0.53, -0.32, 1.58]), size=np.array([0.06, 0.02, 0.16]),
            top_z=1.66, bottom_z=1.50, pts_base=side_pts,
            mask=np.zeros((64, 64), dtype=bool), box_xyxy=(20, 10, 35, 30),
        )
    }
    res_ins = rt.inspect_wrist(target_id=0, prompts=["start button"])
    assert res_ins["ok"] is True, res_ins
    T_cam_end = st["T"] @ T_tcp_cam
    assert float(T_cam_end[0, 2]) > 0.70

    # 2. Multi-step mobile-base pull extension runs 2 steps when arm stalls at 0.16m while holding handle.
    class _EmptyCGN:
        def propose(self, *a, **kw):
            return []

    rt.graspnet = _EmptyCGN()
    ys = np.linspace(-0.08, 0.08, 10)
    zs = np.linspace(0.79, 0.81, 3)
    hy, hz = np.meshgrid(ys, zs)
    h_pts = np.column_stack([np.full(hy.size, 0.50), hy.ravel(), hz.ravel()])
    rt.scene_pts_base = h_pts.copy()
    rt.scene_pts_cv = np.zeros((0, 3), dtype=np.float64)
    rt.objects[1] = TrackedObj(
        id=1, label="cabinet handle", score=0.9,
        center=np.array([0.50, 0.0, 0.80]), size=np.array([0.02, 0.16, 0.02]),
        top_z=0.81, bottom_z=0.79, pts_base=h_pts,
        mask=np.zeros((64, 64), dtype=bool), box_xyxy=(10, 10, 30, 20),
    )
    st["holding"] = False
    st["gap"] = 0.08
    st["odom"] = (0.0, 0.0, 0.0)
    st["base_moves"] = 0
    res_op = rt.open_articulated(1)
    assert res_op["ok"] is True and st["base_moves"] >= 2 and res_op["pulled_m"] >= 0.40, (res_op, st["base_moves"])

    # 3. Distant compact vertical faucet lever (x=0.93m, size[2]=0.04m) falls back to forward-pitched vertical_arc_sweep.
    st["cmds"].clear()
    st["holding"] = False
    st["block_base"] = True
    wy, wz = np.meshgrid(np.linspace(-0.10, 0.10, 6), np.linspace(0.92, 1.10, 6))
    wall_pts = np.column_stack([np.full(wy.size, 0.96), wy.ravel(), wz.ravel()])
    lv_pts = np.array([[0.93, 0.0, 0.96], [0.93, -0.01, 0.98], [0.93, 0.01, 1.00], [0.93, 0.0, 0.98]])
    rt.scene_pts_base = np.vstack([wall_pts, lv_pts])
    rt.objects[2] = TrackedObj(
        id=2, label="faucet lever", score=0.9,
        center=np.array([0.93, 0.0, 0.98]), size=np.array([0.02, 0.02, 0.04]),
        top_z=1.00, bottom_z=0.96, pts_base=lv_pts,
        mask=np.zeros((64, 64), dtype=bool), box_xyxy=(10, 10, 20, 20),
    )
    res_fv = rt.toggle_control(2, state="on")
    assert res_fv["ok"] is True and res_fv["mode"] == "vertical_arc_sweep", res_fv
    assert any(float(c[2, 2]) > -0.90 for c in st["cmds"])


def test_pick_elevated_side_grasp_fallback_and_horizontal_retract():
    from steward.ego.graspnet_runtime import TrackedObj
    from steward.ego.specs import get_embodiment

    rc_emb = get_embodiment("robocasa_panda_omron").to_planner_spec()
    T_bc = np.eye(4, dtype=np.float64)
    T_bc[:3, :3] = np.array([[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]], dtype=np.float64)
    T_bc[:3, 3] = [0.0, 0.0, 1.55]

    st = {"T": np.eye(4, dtype=np.float64), "holding": False, "gap": 0.08, "high_transits": [], "moves": []}
    st["T"][:3, :3] = _tool_down()
    st["T"][:3, 3] = [0.35, 0.0, 1.35]

    class _EmptyCGN:
        def propose(self, *a, **kw):
            return []

    class _SideOnlyPort:
        step_dt_s = 0.05
        orientation_controllable = True
        finger_qpos_mode = "opening_sum"
        max_width_m = 0.080
        min_hold_gap_m = 0.008

        def odometry(self):
            return None

        def proprioception(self):
            return {"gripper": {"state": "closed" if st["holding"] else "open", "fingerQpos": [st["gap"] * 0.5, -st["gap"] * 0.5]}}

        def tcp_pose(self, header=None):
            return st["T"].copy()

        def ik_check(self, chains, **kw):
            # Reject top-down grasps (R[2,2] <= -0.50); allow horizontal side grasps only.
            out = []
            for ch in chains:
                c_res = []
                for T_raw in ch:
                    T_c = np.asarray(T_raw, dtype=np.float64).reshape(4, 4)
                    c_res.append({"reachable": float(T_c[2, 2]) > -0.50})
                out.append(c_res)
            return {"results": out}

        def set_gripper(self, s, **kw):
            st["holding"] = s == "close"
            st["gap"] = 0.045 if st["holding"] else 0.08
            return {"gap_m": st["gap"]}

        def move_tcp_collision_free(self, T_tgt, *a, **kw):
            st["high_transits"].append(bool(kw.get("prefer_high_transit", True)))
            st["moves"].append(T_tgt.copy())
            st["T"] = T_tgt.copy()
            return True

        def move_tcp_6dof(self, T_tgt, *a, **kw):
            st["moves"].append(T_tgt.copy())
            st["T"] = T_tgt.copy()
            return True, {}

        def step(self, seconds=0.05):
            return seconds

        @staticmethod
        def finger_gap(prop, *, mode="opening_sum", max_width_m=0.080):
            return st["gap"]

    rt = GraspNetRuntime(_SideOnlyPort(), None, _EmptyCGN(), embodiment=rc_emb, enable_dual_view=False)
    rt.T_base_cam_cv = T_bc.copy()
    bx, by, bz = np.meshgrid(np.linspace(0.575, 0.625, 3), np.linspace(-0.025, 0.025, 3), np.linspace(1.42, 1.56, 5))
    bottle_pts = np.column_stack([bx.ravel(), by.ravel(), bz.ravel()])
    sx, sy = np.meshgrid(np.linspace(0.50, 0.72, 6), np.linspace(-0.15, 0.15, 6))
    shelf_pts = np.column_stack([sx.ravel(), sy.ravel(), np.full(sx.size, 1.415)])
    roof_pts = np.column_stack([sx.ravel(), sy.ravel(), np.full(sx.size, 1.66)])
    rt.scene_pts_base = np.vstack([bottle_pts, shelf_pts, roof_pts])
    rt.objects = {
        2: TrackedObj(
            id=2, label="bottle", score=0.92,
            center=np.array([0.60, 0.0, 1.49]), size=np.array([0.05, 0.05, 0.14]),
            top_z=1.56, bottom_z=1.42, pts_base=bottle_pts,
            mask=np.zeros((64, 64), dtype=bool), box_xyxy=(20, 15, 30, 40),
        )
    }
    res = rt.pick(2)
    assert res["ok"] is True, res
    assert res["stats"].get("side_grasp_fallback") is True, res["stats"]
    assert res["attempts"][0]["source"] == "geometric_side", res["attempts"]
    assert st["high_transits"] == [False], st["high_transits"]
    # Jaw opening axis (+X of tool) must be horizontal (|R[2,0]| < 0.25) to straddle upright bottle.
    T_grasp_cmd = st["moves"][1]
    assert abs(float(T_grasp_cmd[2, 0])) < 0.25, T_grasp_cmd[:3, :3]
    # Inward depth offset steps past front surface (>= 0.60 + 0.015), and near-horizontal (85/75deg) ranks ahead of 60deg (-0.50).
    assert float(T_grasp_cmd[0, 3]) >= 0.60 + 0.015, T_grasp_cmd[:3, 3]
    assert float(T_grasp_cmd[2, 2]) > -0.35, T_grasp_cmd[:3, :3]
    # Two-stage shelf extraction: small vertical lift then full horizontal retract along -z_tool (~0.16m).
    T_lift_cmd = st["moves"][-1]
    assert float(T_lift_cmd[0, 3]) < float(T_grasp_cmd[0, 3]) - 0.12, (T_grasp_cmd[:3, 3], T_lift_cmd[:3, 3])
    assert float(T_lift_cmd[2, 3]) < float(T_grasp_cmd[2, 3]) + 0.08, (T_grasp_cmd[:3, 3], T_lift_cmd[:3, 3])

    # Verify start-roof transit guard: placing onto an open counter while TCP is under a shelf roof uses low transit.
    st["T"][:3, 3] = [0.60, 0.0, 1.50]
    st["high_transits"].clear()
    cx_p, cy_p = np.meshgrid(np.linspace(0.35, 0.65, 5), np.linspace(-0.45, -0.15, 5))
    ctr_pts = np.column_stack([cx_p.ravel(), cy_p.ravel(), np.full(cx_p.size, 0.92)])
    rt.scene_pts_base = np.vstack([bottle_pts, shelf_pts, roof_pts, ctr_pts])
    rt.objects[0] = TrackedObj(
        id=0, label="counter", score=0.9,
        center=np.array([0.50, -0.30, 0.90]), size=np.array([0.30, 0.30, 0.04]),
        top_z=0.92, bottom_z=0.88, pts_base=ctr_pts,
        mask=np.zeros((64, 64), dtype=bool), box_xyxy=(5, 5, 25, 25),
    )
    rt.held_id = 2
    rt.held_label = "bottle"
    rt.held_size = np.array([0.05, 0.05, 0.14])
    rt.held_obj_offset_tcp = np.zeros(3)
    st["holding"] = True
    st["gap"] = 0.045
    res_pl = rt.place(0, mode="on")
    assert res_pl["ok"] is True and st["high_transits"] == [False], (res_pl, st["high_transits"])


    # Verify multi-height side grasp selects a collision-free lower/mid height when a shelf lip sits right above top_z.
    lip_x, lip_y = np.meshgrid(np.linspace(0.55, 0.64, 5), np.linspace(-0.10, 0.10, 5))
    lip_pts = np.column_stack([lip_x.ravel(), lip_y.ravel(), np.full(lip_x.size, 1.565)])
    rt.scene_pts_base = np.vstack([bottle_pts, shelf_pts, roof_pts, lip_pts])
    st["moves"].clear()
    st["high_transits"].clear()
    st["holding"] = False
    st["gap"] = 0.08
    res_lip = rt.pick(2)
    assert res_lip["ok"] is True and res_lip["attempts"][0]["source"] == "geometric_side", res_lip
    assert float(st["moves"][1][2, 3]) <= 1.50, st["moves"][1][:3, 3]


def test_open_articulated_bottom_hinged_downward_arc_fallback():
    from steward.ego.graspnet_runtime import TrackedObj
    from steward.ego.specs import get_embodiment

    rc_emb = get_embodiment("robocasa_panda_omron").to_planner_spec()
    T_bc = np.eye(4, dtype=np.float64)
    T_bc[:3, :3] = np.array([[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]], dtype=np.float64)
    T_bc[:3, 3] = [0.0, 0.0, 1.55]

    st = {"T": np.eye(4, dtype=np.float64), "holding": False, "gap": 0.08, "cmds": [], "h_pulls": 0}
    st["T"][:3, :3] = _tool_down()
    st["T"][:3, 3] = [0.35, 0.0, 1.00]

    class _EmptyCGN:
        def propose(self, *a, **kw):
            return []

    class _OvenDoorPort:
        step_dt_s = 0.05
        orientation_controllable = True
        finger_qpos_mode = "opening_sum"
        max_width_m = 0.080
        min_hold_gap_m = 0.008

        def odometry(self):
            return (0.0, 0.0, 0.0)

        def move_base(self, *a, **kw):
            return False

        def proprioception(self):
            return {"gripper": {"state": "closed" if st["holding"] else "open", "fingerQpos": [st["gap"] * 0.5, -st["gap"] * 0.5]}}

        def tcp_pose(self, header=None):
            return st["T"].copy()

        def ik_check(self, chains, **kw):
            return {"results": [[{"reachable": True} for _ in ch] for ch in chains]}

        def set_gripper(self, s, **kw):
            st["holding"] = s == "close"
            st["gap"] = 0.032 if st["holding"] else 0.08
            return {"gap_m": st["gap"]}

        def move_tcp_collision_free(self, T_tgt, *a, **kw):
            st["T"] = T_tgt.copy()
            return True

        def move_tcp_6dof(self, T_tgt, *a, **kw):
            T_n = T_tgt.copy()
            # Simulate bottom-hinged oven door: first horizontal pull stalls at 0.025m;
            # attempting a 2nd horizontal pull (step_d >= 0.10) rips the fingers off (gap -> 0).
            if st["holding"] and float(T_n[2, 3]) >= float(st["T"][2, 3]) - 0.005 and float(st["T"][2, 3]) > 0.40:
                st["h_pulls"] += 1
                st["cmds"].append(T_n.copy())
                if st["h_pulls"] == 1:
                    T_stall = st["T"].copy()
                    T_stall[0, 3] -= 0.045  # matches OpenOven 0.045m initial flex (reached=True inside tol_pos=0.018)
                    st["T"] = T_stall
                    return True, {}
                st["gap"] = 0.001
                return False, {}
            st["cmds"].append(T_n.copy())
            st["T"] = T_n
            return True, {}

        def step(self, seconds=0.05):
            return seconds

        @staticmethod
        def finger_gap(prop, *, mode="opening_sum", max_width_m=0.080):
            return st["gap"]

    rt = GraspNetRuntime(_OvenDoorPort(), None, _EmptyCGN(), embodiment=rc_emb, enable_dual_view=False)
    rt.T_base_cam_cv = T_bc.copy()
    ys = np.linspace(-0.18, 0.18, 12)
    zs = np.linspace(0.79, 0.81, 3)
    hy, hz = np.meshgrid(ys, zs)
    h_pts = np.column_stack([np.full(hy.size, 0.52), hy.ravel(), hz.ravel()])
    rt.scene_pts_base = h_pts.copy()
    rt.scene_pts_cv = np.zeros((0, 3), dtype=np.float64)
    rt.objects = {
        1: TrackedObj(
            id=1, label="oven handle", score=0.92,
            center=np.array([0.52, 0.0, 0.80]), size=np.array([0.02, 0.36, 0.02]),
            top_z=0.81, bottom_z=0.79, pts_base=h_pts,
            mask=np.zeros((64, 64), dtype=bool), box_xyxy=(10, 20, 40, 25),
        )
    }
    res = rt.open_articulated(1)
    assert res["ok"] is True and res["pulled_m"] >= 0.30, res
    # Early orthogonal probe must trigger immediately after the 1st stalled pull (before ripping fingers off).
    assert st["h_pulls"] == 1, st["h_pulls"]
    assert res["stats"].get("probed_axis") is True, res["stats"]
    # Verify unified 3D compliant loop descended below handle height (z < 0.72) and rotated wrist pitch.
    assert any(float(c[2, 3]) < 0.72 for c in st["cmds"]), [c[:3, 3].tolist() for c in st["cmds"]]
    arc_cmds = [c for c in st["cmds"] if float(c[2, 3]) < 0.79]
    assert len(arc_cmds) >= 2 and not np.allclose(arc_cmds[0][:3, :3], arc_cmds[-1][:3, :3], atol=1e-2)


def test_press_down_rejects_large_miss_error():
    from steward.ego.graspnet_runtime import TrackedObj
    from steward.ego.specs import get_embodiment

    rc_emb = get_embodiment("robocasa_panda_omron").to_planner_spec()
    T_bc = np.eye(4, dtype=np.float64)
    T_bc[:3, :3] = np.array([[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]], dtype=np.float64)
    T_bc[:3, 3] = [0.0, 0.0, 1.55]
    st = {"T": np.eye(4, dtype=np.float64)}
    st["T"][:3, :3] = _tool_down()
    st["T"][:3, 3] = [0.45, 0.25, 1.10]

    class _MissedPressPort:
        step_dt_s = 0.05
        orientation_controllable = True
        finger_qpos_mode = "opening_sum"
        max_width_m = 0.080
        min_hold_gap_m = 0.008

        def odometry(self):
            return (0.0, 0.0, 0.0)

        def move_base(self, *a, **kw):
            return False

        def proprioception(self):
            return {"gripper": {"state": "closed", "fingerQpos": [0.0, 0.0]}}

        def tcp_pose(self, header=None):
            return st["T"].copy()

        def ik_check(self, chains, **kw):
            return {"results": [[{"reachable": True} for _ in ch] for ch in chains]}

        def set_gripper(self, s, **kw):
            return {"gap_m": 0.0}

        def move_tcp_collision_free(self, T_tgt, *a, **kw):
            st["T"] = T_tgt.copy()
            return True

        def move_tcp_6dof(self, T_tgt, *a, **kw):
            # Descend by 0.06m vertically but stall 0.25m laterally away from target.
            T_off = T_tgt.copy()
            T_off[1, 3] += 0.25
            T_off[2, 3] = float(st["T"][2, 3]) - 0.06
            st["T"] = T_off
            return False, {}

        def step(self, seconds=0.05):
            return seconds

    rt = GraspNetRuntime(_MissedPressPort(), None, None, embodiment=rc_emb, enable_dual_view=False)
    rt.T_base_cam_cv = T_bc.copy()
    pts = np.array([[0.60, 0.0, 1.00], [0.60, 0.01, 1.01], [0.61, 0.0, 1.00], [0.60, -0.01, 0.99]])
    rt.scene_pts_base = pts.copy()
    rt.objects = {
        16: TrackedObj(
            id=16, label="toaster lever", score=0.9,
            center=np.array([0.60, 0.0, 1.00]), size=np.array([0.02, 0.03, 0.02]),
            top_z=1.01, bottom_z=0.99, pts_base=pts,
            mask=np.zeros((64, 64), dtype=bool), box_xyxy=(10, 10, 20, 20),
        )
    }
    res = rt.press(16, direction="down")
    assert res["ok"] is False and res["err_m"] >= 0.20, res


def test_open_articulated_derives_pull_cap_from_embodiment_reach_and_3d_probe():
    from steward.ego.graspnet_runtime import TrackedObj
    from steward.ego.specs import get_embodiment

    panda_emb = get_embodiment("franka_panda").to_planner_spec()
    rc_emb = get_embodiment("robocasa_panda_omron").to_planner_spec()
    T_bc = np.eye(4, dtype=np.float64)
    T_bc[:3, :3] = np.array([[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]], dtype=np.float64)
    T_bc[:3, 3] = [0.0, 0.0, 1.55]

    class _EmptyCGN:
        def propose(self, *a, **kw):
            return []

    def _run_reach(emb):
        st = {"T": np.eye(4, dtype=np.float64), "holding": False, "gap": 0.08, "odom": (0.0, 0.0, 0.0), "base_moves": 0}
        st["T"][:3, :3] = _tool_down()
        st["T"][:3, 3] = [0.35, 0.0, 1.00]

        class _Port:
            step_dt_s = 0.05
            orientation_controllable = True
            finger_qpos_mode = "opening_sum"
            max_width_m = 0.080
            min_hold_gap_m = 0.008

            def odometry(self):
                return st["odom"]

            def move_base(self, tx, ty, tyaw, dt_s=0.05):
                st["odom"] = (tx, ty, tyaw)
                st["base_moves"] += 1
                return True

            def proprioception(self):
                return {"gripper": {"state": "closed" if st["holding"] else "open", "fingerQpos": [st["gap"] * 0.5, -st["gap"] * 0.5]}}

            def tcp_pose(self, header=None):
                return st["T"].copy()

            def ik_check(self, chains, **kw):
                return {"results": [[{"reachable": True} for _ in ch] for ch in chains]}

            def set_gripper(self, s, **kw):
                st["holding"] = s == "close"
                st["gap"] = 0.032 if st["holding"] else 0.08
                return {"gap_m": st["gap"]}

            def move_tcp_collision_free(self, T_tgt, *a, **kw):
                st["T"] = T_tgt.copy()
                return True

            def move_tcp_6dof(self, T_tgt, *a, **kw):
                st["T"] = T_tgt.copy()
                return True, {}

            def step(self, seconds=0.05):
                return seconds

            @staticmethod
            def finger_gap(prop, *, mode="opening_sum", max_width_m=0.080):
                return st["gap"]

        rt = GraspNetRuntime(_Port(), None, _EmptyCGN(), embodiment=emb, enable_dual_view=False)
        rt.T_base_cam_cv = T_bc.copy()
        ys = np.linspace(-0.08, 0.08, 8)
        zs = np.linspace(0.95, 1.15, 6)
        hy, hz = np.meshgrid(ys, zs)
        h_pts = np.column_stack([np.full(hy.size, 0.65), hy.ravel(), hz.ravel()])
        rt.scene_pts_base = h_pts.copy()
        rt.scene_pts_cv = np.zeros((0, 3), dtype=np.float64)
        rt.objects = {
            1: TrackedObj(
                id=1, label="door handle", score=0.9,
                center=np.array([0.65, 0.0, 1.05]), size=np.array([0.02, 0.04, 0.20]),
                top_z=1.15, bottom_z=0.95, pts_base=h_pts,
                mask=np.zeros((64, 64), dtype=bool), box_xyxy=(10, 10, 20, 30),
            )
        }
        return rt.open_articulated(1)

    res_panda = _run_reach(panda_emb)
    res_rc = _run_reach(rc_emb)
    assert res_panda["ok"] is True and 0.50 <= res_panda["pulled_m"] <= 0.56, res_panda
    assert res_rc["ok"] is True and res_rc["pulled_m"] >= 0.68, res_rc


def test_close_articulated_steps_base_back_and_falls_back_to_forward_15():
    from steward.ego.graspnet_runtime import TrackedObj
    from steward.ego.specs import get_embodiment

    rc_emb = get_embodiment("robocasa_panda_omron").to_planner_spec()
    T_bc = np.eye(4, dtype=np.float64)
    T_bc[:3, :3] = np.array([[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]], dtype=np.float64)
    T_bc[:3, 3] = [0.0, 0.0, 1.55]
    st = {"T": np.eye(4, dtype=np.float64), "odom": (0.0, 0.0, 0.0), "base_dx": []}
    st["T"][:3, :3] = _tool_down()
    st["T"][:3, 3] = [0.40, 0.0, 1.25]

    class _ClosePort:
        step_dt_s = 0.05
        orientation_controllable = True
        finger_qpos_mode = "opening_sum"
        max_width_m = 0.080
        min_hold_gap_m = 0.008

        def odometry(self):
            return st["odom"]

        def move_base(self, tx, ty, tyaw, dt_s=0.05):
            st["base_dx"].append(tx - st["odom"][0])
            st["odom"] = (tx, ty, tyaw)
            return True

        def proprioception(self):
            return {"gripper": {"state": "closed", "fingerQpos": [0.0, 0.0]}}

        def tcp_pose(self, header=None):
            return st["T"].copy()

        def ik_check(self, chains, **kw):
            # Only allow near-horizontal forward_15 push (R[2,2] > -0.35).
            out = []
            for ch in chains:
                c_res = []
                for T_raw in ch:
                    T_c = np.asarray(T_raw, dtype=np.float64).reshape(4, 4)
                    c_res.append({"reachable": float(T_c[2, 2]) > -0.35})
                out.append(c_res)
            return {"results": out}

        def set_gripper(self, s, **kw):
            return {"gap_m": 0.0}

        def move_tcp_collision_free(self, T_tgt, *a, **kw):
            st["T"] = T_tgt.copy()
            return True

        def move_tcp_6dof(self, T_tgt, *a, **kw):
            st["T"] = T_tgt.copy()
            return True, {}

        def step(self, seconds=0.05):
            return seconds

    rt = GraspNetRuntime(_ClosePort(), None, None, embodiment=rc_emb, enable_dual_view=False)
    rt.T_base_cam_cv = T_bc.copy()
    # Door front sits very close to base (x=0.35m -> front_x - 0.09 = 0.26 < 0.40m).
    dx, dy, dz = np.meshgrid(np.linspace(0.35, 0.40, 3), np.linspace(-0.15, 0.15, 6), np.linspace(1.20, 1.45, 5))
    door_pts = np.column_stack([dx.ravel(), dy.ravel(), dz.ravel()])
    cx, cy, cz = np.meshgrid(np.linspace(0.65, 0.80, 4), np.linspace(-0.20, 0.20, 5), np.linspace(1.15, 1.50, 5))
    cab_pts = np.column_stack([cx.ravel(), cy.ravel(), cz.ravel()])
    rt.scene_pts_base = np.vstack([door_pts, cab_pts])
    rt.objects[3] = TrackedObj(
        id=3, label="open door", score=0.9,
        center=np.mean(door_pts, axis=0), size=np.array([0.05, 0.30, 0.25]),
        top_z=1.45, bottom_z=1.20, pts_base=door_pts,
        mask=np.zeros((64, 64), dtype=bool), box_xyxy=(10, 10, 30, 30),
    )
    res = rt.close_articulated(3, push_dist_m=0.20)
    assert res["ok"] is True and res["mode"] == "forward_15", res
    assert len(st["base_dx"]) >= 1 and st["base_dx"][0] < -0.05, st["base_dx"]


def test_whole_body_base_ik_rescues_pick_and_close():
    from steward.ego.graspnet_runtime import TrackedObj
    from steward.ego.specs import get_embodiment

    rc_emb = get_embodiment("robocasa_panda_omron").to_planner_spec()
    T_bc = np.eye(4, dtype=np.float64)
    T_bc[:3, :3] = np.array([[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]], dtype=np.float64)
    T_bc[:3, 3] = [0.0, 0.0, 1.55]

    class _EmptyCGN:
        def propose(self, *a, **kw):
            return []

    st = {"T": np.eye(4, dtype=np.float64), "odom": (0.0, 0.0, 0.0), "base_moves": 0, "holding": False, "gap": 0.08}
    st["T"][:3, :3] = _tool_down()
    st["T"][:3, 3] = [0.40, 0.0, 1.15]

    class _CoIkPort:
        step_dt_s = 0.05
        orientation_controllable = True
        finger_qpos_mode = "opening_sum"
        max_width_m = 0.080
        min_hold_gap_m = 0.008

        def odometry(self):
            return st["odom"]

        def move_base(self, tx, ty, tyaw, dt_s=0.05):
            st["odom"] = (tx, ty, tyaw)
            st["base_moves"] += 1
            return True

        def proprioception(self):
            return {"gripper": {"state": "closed" if st["holding"] else "open", "fingerQpos": [st["gap"] * 0.5, -st["gap"] * 0.5]}}

        def tcp_pose(self, header=None):
            return st["T"].copy()

        def ik_check(self, chains, **kw):
            # Reachable ONLY when target x <= 0.62 in the current base frame.
            out = []
            for ch in chains:
                c_res = []
                for T_raw in ch:
                    T_c = np.asarray(T_raw, dtype=np.float64).reshape(4, 4)
                    c_res.append({"reachable": float(T_c[0, 3]) <= 0.62})
                out.append(c_res)
            return {"results": out}

        def set_gripper(self, s, **kw):
            st["holding"] = s == "close"
            st["gap"] = 0.04 if st["holding"] else 0.08
            return {"gap_m": st["gap"]}

        def move_tcp_collision_free(self, T_tgt, *a, **kw):
            st["T"] = T_tgt.copy()
            return True

        def move_tcp_6dof(self, T_tgt, *a, **kw):
            st["T"] = T_tgt.copy()
            return True, {}

        def step(self, seconds=0.05):
            return seconds

        @staticmethod
        def finger_gap(prop, *, mode="opening_sum", max_width_m=0.080):
            return st["gap"]

    # 1. pick() rescues arm-only ik=0 target at x=0.72 by shifting mobile base forward via _solve_base_shifted_ik.
    rt = GraspNetRuntime(_CoIkPort(), None, _EmptyCGN(), embodiment=rc_emb, enable_dual_view=False)
    rt.T_base_cam_cv = T_bc.copy()
    bx, by, bz = np.meshgrid(np.linspace(0.70, 0.74, 3), np.linspace(-0.02, 0.02, 3), np.linspace(0.92, 0.99, 4))
    obj_pts = np.column_stack([bx.ravel(), by.ravel(), bz.ravel()])
    tx, ty = np.meshgrid(np.linspace(0.55, 0.85, 6), np.linspace(-0.20, 0.20, 6))
    tbl_pts = np.column_stack([tx.ravel(), ty.ravel(), np.full(tx.size, 0.915)])
    rt.scene_pts_base = np.vstack([obj_pts, tbl_pts])
    rt.objects[5] = TrackedObj(
        id=5, label="bread", score=0.9,
        center=np.array([0.72, 0.0, 0.955]), size=np.array([0.04, 0.04, 0.07]),
        top_z=0.99, bottom_z=0.92, pts_base=obj_pts,
        mask=np.zeros((64, 64), dtype=bool), box_xyxy=(10, 10, 20, 20),
    )
    res_pk = rt.pick(5)
    assert res_pk["ok"] is True and st["base_moves"] >= 1, (res_pk, st["base_moves"])

    # 2. close_articulated() rescues push start unreachable by IK via base-shifted co-IK.
    st["holding"] = False
    st["gap"] = 0.08
    st["base_moves"] = 0
    st["odom"] = (0.0, 0.0, 0.0)
    dx, dy, dz = np.meshgrid(np.linspace(0.70, 0.76, 3), np.linspace(-0.10, 0.10, 5), np.linspace(0.85, 0.98, 4))
    door_pts = np.column_stack([dx.ravel(), dy.ravel(), dz.ravel()])
    cx, cy, cz = np.meshgrid(np.linspace(0.82, 0.92, 4), np.linspace(-0.15, 0.15, 5), np.linspace(0.82, 1.02, 4))
    cab_pts = np.column_stack([cx.ravel(), cy.ravel(), cz.ravel()])
    rt.scene_pts_base = np.vstack([door_pts, cab_pts])
    rt.objects[6] = TrackedObj(
        id=6, label="open door", score=0.9,
        center=np.mean(door_pts, axis=0), size=np.array([0.06, 0.20, 0.13]),
        top_z=0.98, bottom_z=0.85, pts_base=door_pts,
        mask=np.zeros((64, 64), dtype=bool), box_xyxy=(10, 10, 25, 25),
    )
    res_cl = rt.close_articulated(6, push_dist_m=0.14)
    assert res_cl["ok"] is True and st["base_moves"] >= 1, (res_cl, st["base_moves"])


def test_place_post_release_clearance_exceeds_gripper_far():
    from steward.ego.graspnet_runtime import TrackedObj
    from steward.ego.specs import get_embodiment

    rc_emb = get_embodiment("robocasa_panda_omron").to_planner_spec()
    st = {"T": np.eye(4, dtype=np.float64), "holding": True, "gap": 0.04}
    st["T"][:3, :3] = _tool_down()
    st["T"][:3, 3] = [0.45, 0.0, 1.15]

    class _RetractPort:
        step_dt_s = 0.05
        orientation_controllable = True
        finger_qpos_mode = "opening_sum"
        max_width_m = 0.080
        min_hold_gap_m = 0.008

        def proprioception(self):
            return {"gripper": {"state": "closed" if st["holding"] else "open", "fingerQpos": [st["gap"] * 0.5, -st["gap"] * 0.5]}}

        def tcp_pose(self, header=None):
            return st["T"].copy()

        def ik_check(self, chains, **kw):
            return {"results": [[{"reachable": True} for _ in ch] for ch in chains]}

        def set_gripper(self, s, **kw):
            st["holding"] = s == "close"
            st["gap"] = 0.04 if st["holding"] else 0.08
            return {"gap_m": st["gap"]}

        def move_tcp_collision_free(self, T_tgt, *a, **kw):
            st["T"] = T_tgt.copy()
            return True

        def move_tcp_6dof(self, T_tgt, *a, **kw):
            st["T"] = T_tgt.copy()
            return True, {}

        def step(self, seconds=0.05):
            return seconds

        @staticmethod
        def finger_gap(prop, *, mode="opening_sum", max_width_m=0.080):
            return st["gap"]

    rt = GraspNetRuntime(_RetractPort(), None, None, embodiment=rc_emb, enable_dual_view=False)
    cx, cy = np.meshgrid(np.linspace(0.45, 0.65, 5), np.linspace(-0.10, 0.10, 5))
    board_pts = np.column_stack([cx.ravel(), cy.ravel(), np.full(cx.size, 0.92)])
    rt.scene_pts_base = board_pts.copy()
    rt.objects[0] = TrackedObj(
        id=0, label="cutting board", score=0.9,
        center=np.array([0.55, 0.0, 0.91]), size=np.array([0.20, 0.20, 0.02]),
        top_z=0.92, bottom_z=0.90, pts_base=board_pts,
        mask=np.zeros((64, 64), dtype=bool), box_xyxy=(10, 10, 30, 30),
    )
    rt.held_id = 1
    rt.held_label = "bread"
    rt.held_size = np.array([0.05, 0.05, 0.05])
    rt.held_obj_offset_tcp = np.zeros(3)
    res = rt.place(0, mode="on")
    assert res["ok"] is True, res
    end_dist = float(np.linalg.norm(st["T"][:3, 3] - np.array([0.55, 0.0, 0.95])))
    assert end_dist >= 0.28, (end_dist, st["T"][:3, 3].tolist())


def test_open_articulated_reports_ok_on_end_stop_pull_slip():
    from steward.ego.graspnet_runtime import TrackedObj
    from steward.ego.specs import get_embodiment

    rc_emb = get_embodiment("robocasa_panda_omron").to_planner_spec()
    T_bc = np.eye(4, dtype=np.float64)
    T_bc[:3, :3] = np.array([[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]], dtype=np.float64)
    T_bc[:3, 3] = [0.0, 0.0, 1.55]
    st = {"T": np.eye(4, dtype=np.float64), "holding": False, "gap": 0.08}
    st["T"][:3, :3] = _tool_down()
    st["T"][:3, 3] = [0.35, 0.0, 1.05]

    class _EmptyCGN:
        def propose(self, *a, **kw):
            return []

    class _SlipAt13Port:
        step_dt_s = 0.05
        orientation_controllable = True
        finger_qpos_mode = "opening_sum"
        max_width_m = 0.080
        min_hold_gap_m = 0.008

        def odometry(self):
            return (0.0, 0.0, 0.0)

        def move_base(self, *a, **kw):
            return False

        def proprioception(self):
            return {"gripper": {"state": "closed" if st["holding"] else "open", "fingerQpos": [st["gap"] * 0.5, -st["gap"] * 0.5]}}

        def tcp_pose(self, header=None):
            return st["T"].copy()

        def ik_check(self, chains, **kw):
            return {"results": [[{"reachable": True} for _ in ch] for ch in chains]}

        def set_gripper(self, s, **kw):
            st["holding"] = s == "close"
            st["gap"] = 0.032 if st["holding"] else 0.08
            return {"gap_m": st["gap"]}

        def move_tcp_collision_free(self, T_tgt, *a, **kw):
            st["T"] = T_tgt.copy()
            return True

        def move_tcp_6dof(self, T_tgt, *a, **kw):
            st["T"] = T_tgt.copy()
            if st["holding"] and float(T_tgt[0, 3]) <= 0.40:
                st["gap"] = 0.001  # slip after pulling ~0.13m
            return True, {}

        def step(self, seconds=0.05):
            return seconds

        @staticmethod
        def finger_gap(prop, *, mode="opening_sum", max_width_m=0.080):
            return st["gap"]

    rt = GraspNetRuntime(_SlipAt13Port(), None, _EmptyCGN(), embodiment=rc_emb, enable_dual_view=False)
    rt.T_base_cam_cv = T_bc.copy()
    ys = np.linspace(-0.02, 0.02, 3)
    zs = np.linspace(0.95, 1.15, 6)
    hy, hz = np.meshgrid(ys, zs)
    h_pts = np.column_stack([np.full(hy.size, 0.52), hy.ravel(), hz.ravel()])
    rt.scene_pts_base = h_pts.copy()
    rt.scene_pts_cv = np.zeros((0, 3), dtype=np.float64)
    rt.objects[1] = TrackedObj(
        id=1, label="cabinet handle", score=0.9,
        center=np.array([0.52, 0.0, 1.05]), size=np.array([0.02, 0.04, 0.20]),
        top_z=1.15, bottom_z=0.95, pts_base=h_pts,
        mask=np.zeros((64, 64), dtype=bool), box_xyxy=(10, 10, 20, 30),
    )
    res = rt.open_articulated(1)
    assert res["ok"] is True and res["pulled_m"] >= 0.10, res


def test_clipped_extra_camera_skipped_and_open_cgn_flush_miss_retries_geo():
    from steward.ego.graspnet_planner import GraspCandidate
    from steward.ego.graspnet_runtime import TrackedObj
    from steward.ego.specs import get_embodiment

    rc_emb = get_embodiment("robocasa_panda_omron").to_planner_spec()
    T_bc = np.eye(4, dtype=np.float64)
    T_bc[:3, :3] = np.array([[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]], dtype=np.float64)
    T_bc[:3, 3] = [0.0, 0.0, 1.55]

    # 1. Near-wall clipped extra camera (>=55% depth < 0.22m) is excluded from observe() fusion.
    rgb = np.full((32, 32, 3), 120, dtype=np.uint8)
    d_pri = np.full((32, 32), 1.0, dtype=np.float32)
    d_clipped = np.full((32, 32), 0.10, dtype=np.float32)
    d_ok = np.full((32, 32), 1.2, dtype=np.float32)

    class _MultiCamPort:
        step_dt_s = 0.05
        orientation_controllable = True
        finger_qpos_mode = "opening_sum"
        max_width_m = 0.080
        min_hold_gap_m = 0.008

        def kinematics(self):
            return {
                "views": {
                    "robot0_agentview_left": {"camera_to_base": T_bc.tolist(), "fovy": 55.0, "width": 32, "height": 32},
                    "robot0_agentview_right": {"camera_to_base": T_bc.tolist(), "fovy": 55.0, "width": 32, "height": 32},
                    "robot0_eye_in_hand": {"camera_to_base": T_bc.tolist(), "fovy": 55.0, "width": 32, "height": 32},
                }
            }

        def rgbd(self, cam):
            if cam == "robot0_agentview_right":
                return {"rgb": rgb, "depth": d_clipped, "fovy": 55.0, "header": {}}
            return {"rgb": rgb, "depth": d_pri, "fovy": 55.0, "header": {}}

        def proprioception(self):
            return {"gripper": {"state": "open", "fingerQpos": [0.04, -0.04]}}

        def tcp_pose(self, header=None):
            T_t = np.eye(4, dtype=np.float64)
            T_t[:3, :3] = _tool_down()
            T_t[:3, 3] = [0.35, 0.0, 1.05]
            return T_t

        @staticmethod
        def finger_gap(prop, *, mode="opening_sum", max_width_m=0.080):
            return 0.08

    rt = GraspNetRuntime(
        _MultiCamPort(), _MockSam3([]), None,
        embodiment=rc_emb, enable_dual_view=True,
        primary_camera="robot0_agentview_left", wrist_camera="robot0_eye_in_hand",
    )
    rt.observe(["handle"])
    assert "robot0_agentview_right" not in rt._last_extra_caps
    assert "robot0_agentview_right" not in rt.last_extra_som_rgbs

    # Unclipped extra camera (depth=1.2m) is retained.
    d_clipped[:] = d_ok
    rt.observe(["handle"])
    assert "robot0_agentview_right" in rt._last_extra_caps

    # 2. open_articulated() retries with geometric_handle_retry nudged 0.015m inward after CGN closes flush.
    st = {"T": np.eye(4, dtype=np.float64), "holding": False, "gap": 0.08, "closes": 0}
    st["T"][:3, :3] = _tool_down()
    st["T"][:3, 3] = [0.35, 0.0, 1.05]

    class _FlushThenGrabPort:
        step_dt_s = 0.05
        orientation_controllable = True
        finger_qpos_mode = "opening_sum"
        max_width_m = 0.080
        min_hold_gap_m = 0.008

        def odometry(self):
            return (0.0, 0.0, 0.0)

        def move_base(self, *a, **kw):
            return False

        def proprioception(self):
            return {"gripper": {"state": "closed" if st["holding"] else "open", "fingerQpos": [st["gap"] * 0.5, -st["gap"] * 0.5]}}

        def tcp_pose(self, header=None):
            return st["T"].copy()

        def ik_check(self, chains, **kw):
            return {"results": [[{"reachable": True} for _ in ch] for ch in chains]}

        def set_gripper(self, s, **kw):
            st["holding"] = s == "close"
            if st["holding"]:
                st["closes"] += 1
                st["gap"] = 0.001 if st["closes"] == 1 else 0.032
            else:
                st["gap"] = 0.08
            return {"gap_m": st["gap"]}

        def move_tcp_collision_free(self, T_tgt, *a, **kw):
            st["T"] = T_tgt.copy()
            return True

        def move_tcp_6dof(self, T_tgt, *a, **kw):
            st["T"] = T_tgt.copy()
            return True, {}

        def step(self, seconds=0.05):
            return seconds

        @staticmethod
        def finger_gap(prop, *, mode="opening_sum", max_width_m=0.080):
            return st["gap"]

    class _OneBadCGN:
        def propose(self, *a, **kw):
            T_c = np.eye(4, dtype=np.float64)
            # col0=[0,1,0] (perpendicular to vertical bar_axis), col1=[0,0,1], col2=[1,0,0] (along -n_out), det=+1
            T_c[:3, :3] = np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float64)
            T_c[:3, 3] = [0.51, 0.0, 1.05]
            return [GraspCandidate(T_base_tcp=T_c, score=0.7, width_m=0.04)]

    rt2 = GraspNetRuntime(_FlushThenGrabPort(), None, _OneBadCGN(), embodiment=rc_emb, enable_dual_view=False)
    rt2.T_base_cam_cv = T_bc.copy()
    ys = np.linspace(-0.02, 0.02, 3)
    zs = np.linspace(0.95, 1.15, 6)
    hy, hz = np.meshgrid(ys, zs)
    h_pts = np.column_stack([np.full(hy.size, 0.52), hy.ravel(), hz.ravel()])
    rt2.scene_pts_base = h_pts.copy()
    rt2.scene_pts_cv = np.zeros((0, 3), dtype=np.float64)
    rt2.objects[1] = TrackedObj(
        id=1, label="cabinet handle", score=0.9,
        center=np.array([0.52, 0.0, 1.05]), size=np.array([0.02, 0.04, 0.20]),
        top_z=1.15, bottom_z=0.95, pts_base=h_pts,
        mask=np.zeros((64, 64), dtype=bool), box_xyxy=(10, 10, 20, 30),
    )
    res2 = rt2.open_articulated(1)
    assert res2["ok"] is True and res2["mode"] == "geometric_handle_retry" and st["closes"] == 2, (res2, st["closes"])


from steward.ego.graspnet_planner import GraspCandidate
from steward.ego.graspnet_runtime import TrackedObj


def _make_rc_emb():
    from steward.ego.specs import get_embodiment

    return get_embodiment("robocasa_panda_omron").to_planner_spec()


def _make_simple_port(state):
    class _Port:
        step_dt_s = 0.05
        orientation_controllable = True
        finger_qpos_mode = "opening_sum"
        max_width_m = 0.080
        min_hold_gap_m = 0.008

        def odometry(self):
            return tuple(state["odom"])

        def move_base(self, x, y, yaw, **kw):
            state.setdefault("base_calls", []).append((round(x - state["odom"][0], 3), round(y - state["odom"][1], 3), round(yaw - state["odom"][2], 3)))
            if state.get("block_next_y") and abs(y - state["odom"][1]) > 0.05 and abs(x - state["odom"][0]) < 0.02:
                state["block_next_y"] = False
                return False
            state["odom"] = [float(x), float(y), float(yaw)]
            return True

        def kinematics(self):
            return {
                "views": {},
                "joint_limits": state.get("joint_limits", {}),
                "initial_joints": state.get("initial_joints", {}),
            }

        def proprioception(self):
            return {
                "gripper": {
                    "state": "closed" if state["holding"] else "open",
                    "fingerQpos": [state["gap"] * 0.5, -state["gap"] * 0.5],
                },
                "joints": dict(state.get("joints", {})),
            }

        def tcp_pose(self, header=None):
            return state["T"].copy()

        def ik_check(self, chains, **kw):
            return {"results": [[{"reachable": True, "needs_unwind": bool(state.get("ik_needs_unwind", False))} for _ in ch] for ch in chains]}

        def set_gripper(self, s, **kw):
            state.setdefault("grip_calls", []).append(s)
            state["holding"] = s == "close"
            state["gap"] = state.get("close_gap", 0.04) if state["holding"] else 0.08
            return {"gap_m": state["gap"]}

        def move_tcp_collision_free(self, T_tgt, *a, **kw):
            state.setdefault("moves", []).append(T_tgt[:3, 3].copy())
            state["T"] = T_tgt.copy()
            return True

        def move_tcp_6dof(self, T_tgt, *a, **kw):
            state.setdefault("moves", []).append(T_tgt[:3, 3].copy())
            override = state.get("move_override")
            if override is not None:
                res = override(T_tgt, state)
                if res is not None:
                    return res
            state["T"] = T_tgt.copy()
            return True, False

        def step(self, seconds=0.05):
            state["steps"] = state.get("steps", 0) + 1
            return seconds

        @staticmethod
        def finger_gap(prop, *, mode="opening_sum", max_width_m=0.080):
            return state["gap"]

    return _Port()


def test_home_tcp_preserved_after_base_move():
    T0 = np.eye(4, dtype=np.float64)
    T0[:3, :3] = _tool_down()
    T0[:3, 3] = [0.40, 0.0, 1.05]
    st = {"odom": [0.0, 0.0, 0.0], "T": T0.copy(), "holding": False, "gap": 0.08}
    rt = GraspNetRuntime(_make_simple_port(st), None, None, embodiment=_make_rc_emb(), enable_dual_view=False)
    rt._home_tcp = T0.copy()
    pts = np.array([[0.60, 0.20, 0.90]], dtype=np.float64)
    rt.scene_pts_base = pts.copy()
    rt.objects[0] = TrackedObj(
        id=0, label="cup", score=0.9,
        center=np.array([0.60, 0.20, 0.90]), size=np.array([0.08, 0.08, 0.10]),
        top_z=0.95, bottom_z=0.85, pts_base=pts.copy(),
        mask=np.zeros((16, 16), dtype=bool), box_xyxy=(0, 0, 5, 5),
    )
    rt._rigid_transform_scene_after_base_move((0.0, 0.0, 0.0), (0.10, 0.25, 0.0))
    assert np.allclose(rt._home_tcp, T0)
    assert np.allclose(rt.objects[0].center, np.array([0.50, -0.05, 0.90]))


def test_place_into_deep_narrow_container_uses_rim_release():
    T0 = np.eye(4, dtype=np.float64)
    T0[:3, :3] = _tool_down()
    T0[:3, 3] = [0.40, 0.0, 1.35]
    st = {"odom": [0.0, 0.0, 0.0], "T": T0.copy(), "holding": True, "gap": 0.04}
    rt = GraspNetRuntime(_make_simple_port(st), None, None, embodiment=_make_rc_emb(), enable_dual_view=False)
    rt.held_id = 1
    rt.held_label = "ice cube"
    rt.held_size = np.array([0.03, 0.03, 0.03])
    rt.held_obj_offset_tcp = np.zeros(3)
    rt.scene_pts_base = np.zeros((0, 3), dtype=np.float64)
    # Tall narrow open container (0.18 x 0.18 x 0.38m, bottom=0.85, top=1.23)
    xs = np.linspace(0.46, 0.64, 4)
    ys = np.linspace(-0.09, 0.09, 4)
    zs = np.linspace(0.85, 1.23, 5)
    gx, gy, gz = np.meshgrid(xs, ys, zs)
    d_pts = np.column_stack([gx.ravel(), gy.ravel(), gz.ravel()])
    rt.objects[2] = TrackedObj(
        id=2, label="pitcher", score=0.9,
        center=np.array([0.55, 0.0, 1.04]), size=np.array([0.18, 0.18, 0.38]),
        top_z=1.23, bottom_z=0.85, pts_base=d_pts,
        mask=np.zeros((16, 16), dtype=bool), box_xyxy=(0, 0, 5, 5),
    )
    res = rt.place(2, mode="into")
    assert res["ok"] is True
    assert res["horizontal_insert"] is False
    # Release pose must be near top rim (1.23 - ~0.030 + 0.015 = ~1.215), NOT bottom (0.885).
    assert any(p[2] >= 1.15 for p in st["moves"])
    assert all(p[2] >= 1.10 for p in st["moves"])


def test_pick_aborts_before_close_when_unreachable_and_rejects_stuck_no_lift():
    T0 = np.eye(4, dtype=np.float64)
    T0[:3, :3] = _tool_down()
    T0[:3, 3] = [0.40, 0.0, 1.10]

    def _stall_high(T_tgt, state):
        # Refuse to descend below 1.02m (simulating arm stretched or hitting rim wall).
        if T_tgt[2, 3] < 0.96:
            T_st = T_tgt.copy()
            T_st[2, 3] = 1.02
            state["T"] = T_st
            return False, False
        return None

    st = {"odom": [0.0, 0.0, 0.0], "T": T0.copy(), "holding": False, "gap": 0.08, "move_override": _stall_high}

    class _TopCGN:
        def propose(self, *a, **kw):
            T_c = np.eye(4, dtype=np.float64)
            T_c[:3, :3] = _tool_down()
            T_c[:3, 3] = [0.55, 0.0, 0.90]
            return [GraspCandidate(T_base_tcp=T_c, score=0.6, width_m=0.04)]

    rt = GraspNetRuntime(_make_simple_port(st), None, _TopCGN(), embodiment=_make_rc_emb(), enable_dual_view=False)
    rt.scene_pts_base = np.zeros((0, 3), dtype=np.float64)
    rt.scene_pts_cv = np.zeros((0, 3), dtype=np.float64)
    o_pts = np.array([[0.55, 0.0, 0.90], [0.53, -0.02, 0.88], [0.57, 0.02, 0.92]], dtype=np.float64)
    rt.objects[1] = TrackedObj(
        id=1, label="potato", score=0.9,
        center=np.array([0.55, 0.0, 0.90]), size=np.array([0.05, 0.05, 0.05]),
        top_z=0.92, bottom_z=0.88, pts_base=o_pts,
        mask=np.zeros((16, 16), dtype=bool), box_xyxy=(0, 0, 5, 5),
    )
    res = rt.pick(1, _allow_base_ik=False)
    assert res["ok"] is False
    assert "close" not in st.get("grip_calls", [])
    assert res["attempts"][0].get("aborted_unreachable") is True

    # Now allow descent, close wide (0.045m), but block lifting (stuck on rim).
    def _stuck_on_lift(T_tgt, state):
        if state["holding"] and T_tgt[2, 3] > state["T"][2, 3] + 0.015:
            T_st = state["T"].copy()
            T_st[2, 3] += 0.01
            state["T"] = T_st
            return False, False
        return None

    st2 = {"odom": [0.0, 0.0, 0.0], "T": T0.copy(), "holding": False, "gap": 0.08, "close_gap": 0.045, "move_override": _stuck_on_lift}
    rt2 = GraspNetRuntime(_make_simple_port(st2), None, _TopCGN(), embodiment=_make_rc_emb(), enable_dual_view=False)
    rt2.scene_pts_base = np.zeros((0, 3), dtype=np.float64)
    rt2.scene_pts_cv = np.zeros((0, 3), dtype=np.float64)
    rt2.objects[1] = TrackedObj(
        id=1, label="mango", score=0.9,
        center=np.array([0.55, 0.0, 0.90]), size=np.array([0.05, 0.05, 0.05]),
        top_z=0.92, bottom_z=0.88, pts_base=o_pts,
        mask=np.zeros((16, 16), dtype=bool), box_xyxy=(0, 0, 5, 5),
    )
    res2 = rt2.pick(1, _allow_base_ik=False)
    assert res2["ok"] is False
    assert any(a.get("hold_src") == "stuck_no_lift" for a in res2["attempts"])


def test_move_base_safe_xy_decouples_lateral_before_forward():
    T0 = np.eye(4, dtype=np.float64)
    T0[:3, :3] = _tool_down()
    T0[:3, 3] = [0.40, 0.0, 1.05]
    st = {"odom": [0.0, 0.0, 0.0], "T": T0.copy(), "holding": False, "gap": 0.08, "block_next_y": True}
    rt = GraspNetRuntime(_make_simple_port(st), None, None, embodiment=_make_rc_emb(), enable_dual_view=False)
    rt.objects[3] = TrackedObj(
        id=3, label="potato", score=0.9,
        center=np.array([0.82, 0.45, 0.85]), size=np.array([0.06, 0.06, 0.06]),
        top_z=0.88, bottom_z=0.82, pts_base=np.array([[0.82, 0.45, 0.85]]),
        mask=np.zeros((16, 16), dtype=bool), box_xyxy=(0, 0, 5, 5),
    )
    res = rt.approach_target(3)
    assert res["ok"] is True
    calls = st["base_calls"]
    # First attempt is pure lateral (dx==0, dy>0), then step back (dx<0, dy==0), then retry lateral, then forward.
    assert calls[0][0] == 0.0 and calls[0][1] > 0.3
    assert calls[1][0] < 0.0 and calls[1][1] == 0.0
    assert calls[2][0] == 0.0 and calls[2][1] > 0.3
    assert calls[3][0] > 0.0 and calls[3][1] == 0.0


def test_place_lifts_above_surrounding_rim_before_base_shift():
    T0 = np.eye(4, dtype=np.float64)
    T0[:3, :3] = _tool_down()
    T0[:3, 3] = [0.50, 0.0, 0.78]
    st = {"odom": [0.0, 0.0, 0.0], "T": T0.copy(), "holding": True, "gap": 0.04}
    rt = GraspNetRuntime(_make_simple_port(st), None, None, embodiment=_make_rc_emb(), enable_dual_view=False)
    rt.held_id = 1
    rt.held_label = "apple"
    rt.held_size = np.array([0.06, 0.06, 0.06])
    rt.held_obj_offset_tcp = np.zeros(3)
    # Surrounding sink rim ring at z=0.96, radius ~0.25 around [0.50, 0.0]
    angs = np.linspace(0.0, 2.0 * np.pi, 24, endpoint=False)
    rim_pts = np.column_stack([0.50 + 0.25 * np.cos(angs), 0.25 * np.sin(angs), np.full(24, 0.96)])
    rt.scene_pts_base = rim_pts
    # Destination far sideways so base shift triggers (cy=0.55 > 0.28).
    rt.objects[8] = TrackedObj(
        id=8, label="colander", score=0.9,
        center=np.array([0.55, 0.55, 0.98]), size=np.array([0.18, 0.18, 0.10]),
        top_z=1.03, bottom_z=0.93, pts_base=np.array([[0.55, 0.55, 0.98]]),
        mask=np.zeros((16, 16), dtype=bool), box_xyxy=(0, 0, 5, 5),
    )
    rt.place(8, mode="into")
    # First TCP move (before mobile base shift) must clear rim_z + held_h + 0.10 = 1.12m.
    assert st["base_calls"], "expected base shift for far destination"
    assert st["moves"][0][2] >= 1.10


def test_push_object_detects_higher_overhead_shelf_and_uses_forward_mode():
    T0 = np.eye(4, dtype=np.float64)
    T0[:3, :3] = _tool_down()
    T0[:3, 3] = [0.38, 0.0, 1.00]
    st = {"odom": [0.0, 0.0, 0.0], "T": T0.copy(), "holding": False, "gap": 0.08}
    rt = GraspNetRuntime(_make_simple_port(st), None, None, embodiment=_make_rc_emb(), enable_dual_view=False)
    # Overhead glass shelf sitting 0.28m above push_z (~0.80m -> shelf at 1.08m).
    xs = np.linspace(0.45, 0.70, 10)
    ys = np.linspace(-0.08, 0.08, 8)
    gx, gy = np.meshgrid(xs, ys)
    shelf_pts = np.column_stack([gx.ravel(), gy.ravel(), np.full(gx.size, 1.08)])
    d_pts = np.array([[0.55, 0.0, 0.80], [0.55, -0.10, 0.82], [0.55, 0.10, 0.78],
                      [0.56, 0.0, 0.84], [0.56, -0.05, 0.76], [0.56, 0.05, 0.80],
                      [0.55, -0.02, 0.80], [0.55, 0.02, 0.80]], dtype=np.float64)
    rt.scene_pts_base = np.concatenate([shelf_pts, d_pts], axis=0)
    obj = TrackedObj(
        id=1, label="fridge drawer", score=0.9,
        center=np.array([0.60, 0.0, 0.80]), size=np.array([0.12, 0.25, 0.12]),
        top_z=0.86, bottom_z=0.74, pts_base=d_pts,
        mask=np.zeros((16, 16), dtype=bool), box_xyxy=(0, 0, 5, 5),
    )
    res = rt.push_object(obj, [1.0, 0.0], distance_m=0.20)
    assert res["ok"] is True
    assert res["mode"] == "forward_15"


def test_arm_knotted_detection_and_unwind():
    T0 = np.eye(4, dtype=np.float64)
    T0[:3, :3] = _tool_down()
    T0[:3, 3] = [0.40, 0.0, 1.05]
    lims = {f"robot0_joint{i}": [-2.0, 2.0] for i in range(1, 8)}
    init_j = {f"robot0_joint{i}": 0.0 for i in range(1, 8)}
    knotted_j = {
        "robot0_joint1": -1.96, "robot0_joint2": 1.95, "robot0_joint3": 1.2,
        "robot0_joint4": -1.2, "robot0_joint5": 1.1, "robot0_joint6": 0.9, "robot0_joint7": 0.8,
    }
    st = {
        "odom": [0.0, 0.0, 0.0], "T": T0.copy(), "holding": False, "gap": 0.08,
        "joint_limits": lims, "initial_joints": init_j, "joints": dict(knotted_j),
    }

    class _UnwindPort(type(_make_simple_port(st))):
        def move_tcp_6dof(self, T_tgt, *a, **kw):
            st.setdefault("moves", []).append(T_tgt[:3, 3].copy())
            st["T"] = T_tgt.copy()
            if np.allclose(T_tgt[:3, 3], T0[:3, 3], atol=1e-2):
                st["joints"] = dict(init_j)
            return True, False

    rt = GraspNetRuntime(_UnwindPort(), None, None, embodiment=_make_rc_emb(), enable_dual_view=False)
    rt.capture_raw(kin={"views": {}, "joint_limits": lims, "initial_joints": init_j}) if False else None
    rt._joint_limits = {k: (v[0], v[1]) for k, v in lims.items()}
    rt._initial_joints = dict(init_j)
    rt._home_tcp = T0.copy()
    knotted, reason = rt._is_arm_knotted()
    assert knotted is True and "near_limit=2" in reason
    ok = rt.unwind_arm(allow_base_backoff=False)
    assert ok is True
    assert rt._is_arm_knotted()[0] is False
    assert np.allclose(st["T"][:3, 3], T0[:3, 3])


def test_pour_tilts_verifies_vlm_and_retries_on_still_inside():
    T0 = np.eye(4, dtype=np.float64)
    T0[:3, :3] = _tool_down()
    T0[:3, 3] = [0.40, 0.0, 1.25]
    img = np.zeros((32, 32, 3), dtype=np.uint8)
    dest = TrackedObj(
        id=5, label="blender pitcher", score=0.9,
        center=np.array([0.55, 0.0, 1.05]), size=np.array([0.16, 0.16, 0.30]),
        top_z=1.20, bottom_z=0.90, pts_base=np.array([[0.55, 0.0, 1.05]]),
        mask=np.zeros((16, 16), dtype=bool), box_xyxy=(0, 0, 5, 5),
    )

    def _run_case(responses):
        st = {"odom": [0.0, 0.0, 0.0], "T": T0.copy(), "holding": True, "gap": 0.04, "rots": []}
        base_port = _make_simple_port(st)

        class _PourPort(type(base_port)):
            def move_tcp_6dof(self, T_tgt, *a, **kw):
                st["rots"].append(T_tgt[:3, :3].copy())
                st["T"] = T_tgt.copy()
                return True, False

            def rgbd(self, cam):
                return {"rgb": img, "depth": np.full((32, 32), 1000, dtype=np.uint16), "fovy": 55.0, "header": {}}

            def kinematics(self):
                return {"views": {cam: {"camera_to_base": np.eye(4).tolist(), "fovy": 55.0} for cam in ("robot0_agentview_left", "robot0_eye_in_hand")}}

        calls = []

        def _vlm(bw, aw, bp, ap, hl, dl):
            idx = len(calls)
            calls.append((hl, dl))
            return responses[min(idx, len(responses) - 1)]

        rt = GraspNetRuntime(
            _PourPort(), None, None,
            embodiment=_make_rc_emb(), enable_dual_view=True,
            primary_camera="robot0_agentview_left", wrist_camera="robot0_eye_in_hand",
            vlm_pour_fn=_vlm,
        )
        rt.held_id = 1
        rt.held_label = "bowl"
        rt.held_size = np.array([0.12, 0.12, 0.06])
        rt.held_obj_offset_tcp = np.zeros(3)
        rt.scene_pts_base = np.zeros((0, 3), dtype=np.float64)
        rt.objects[5] = dest
        res = rt.pour(5)
        return res, rt, st, calls

    # Case 1: still_inside -> automatic deeper-tilt + shake retry -> poured (still holding bowl)
    res1, rt1, st1, calls1 = _run_case([
        {"status": "still_inside", "reason": "ice cubes still in bowl"},
        {"status": "poured", "reason": "bowl emptied into pitcher"},
    ])
    assert res1["ok"] is True and res1["status"] == "poured" and res1["retried"] is True
    assert len(calls1) == 2
    assert rt1.held_id == 1
    # Verify actual tilt pitched > 90 deg (tool Z rotated past horizontal: R[2,2] > 0)
    assert any(float(R[2, 2]) > 0.0 for R in st1["rots"])

    # Case 2: spilled_outside -> ok=False with status="spilled_outside"
    res2, rt2, _st2, calls2 = _run_case([
        {"status": "spilled_outside", "reason": "cubes fell on counter"},
    ])
    assert res2["ok"] is False and res2["status"] == "spilled_outside" and res2["retried"] is False
    assert len(calls2) == 1
    assert rt2.held_id == 1


def test_pick_caps_unwind_to_once_per_call():
    T0 = np.eye(4, dtype=np.float64)
    T0[:3, :3] = _tool_down()
    T0[:3, 3] = [0.40, 0.0, 1.05]
    lims = {f"robot0_joint{i}": [-2.0, 2.0] for i in range(1, 8)}
    init_j = {f"robot0_joint{i}": 0.0 for i in range(1, 8)}
    knotted_j = {
        "robot0_joint1": -1.96, "robot0_joint2": 1.95, "robot0_joint3": 1.2,
        "robot0_joint4": -1.2, "robot0_joint5": 1.1, "robot0_joint6": 0.9, "robot0_joint7": 0.8,
    }

    def _always_far(T_tgt, state):
        if T_tgt[2, 3] < 0.96:
            T_st = T_tgt.copy()
            T_st[2, 3] = 1.04
            state["T"] = T_st
            return False, False
        return None

    st = {
        "odom": [0.0, 0.0, 0.0], "T": T0.copy(), "holding": False, "gap": 0.08,
        "joint_limits": lims, "initial_joints": init_j, "joints": dict(knotted_j),
        "move_override": _always_far,
    }

    class _ThreeCGN:
        def propose(self, *a, **kw):
            cands = []
            for dy in (-0.04, 0.0, 0.04):
                T_c = np.eye(4, dtype=np.float64)
                T_c[:3, :3] = _tool_down()
                T_c[:3, 3] = [0.55, dy, 0.90]
                cands.append(GraspCandidate(T_base_tcp=T_c, score=0.6, width_m=0.04))
            return cands

    rt = GraspNetRuntime(_make_simple_port(st), None, _ThreeCGN(), embodiment=_make_rc_emb(), enable_dual_view=False)
    rt._joint_limits = {k: (v[0], v[1]) for k, v in lims.items()}
    rt._initial_joints = dict(init_j)
    rt._home_tcp = T0.copy()
    rt.scene_pts_base = np.zeros((0, 3), dtype=np.float64)
    rt.scene_pts_cv = np.zeros((0, 3), dtype=np.float64)
    o_pts = np.array([[0.55, 0.0, 0.90], [0.53, -0.02, 0.88], [0.57, 0.02, 0.92]], dtype=np.float64)
    rt.objects[1] = TrackedObj(
        id=1, label="cup", score=0.9,
        center=np.array([0.55, 0.0, 0.90]), size=np.array([0.05, 0.05, 0.05]),
        top_z=0.92, bottom_z=0.88, pts_base=o_pts,
        mask=np.zeros((16, 16), dtype=bool), box_xyxy=(0, 0, 5, 5),
    )
    unwind_calls = []
    orig_unwind = rt.unwind_arm

    def _spy_unwind(*a, **kw):
        unwind_calls.append(1)
        return orig_unwind(*a, **kw)

    rt.unwind_arm = _spy_unwind
    res = rt.pick(1)
    assert res["ok"] is False
    assert len(unwind_calls) == 1


def test_move_base_safe_xy_clamps_forward_motion_before_open_drawer():
    T0 = np.eye(4, dtype=np.float64)
    T0[:3, :3] = _tool_down()
    T0[:3, 3] = [0.35, 0.0, 1.05]
    st = {"odom": [0.0, 0.0, 0.0], "T": T0.copy(), "holding": False, "gap": 0.08}
    rt = GraspNetRuntime(_make_simple_port(st), None, None, embodiment=_make_rc_emb(), enable_dual_view=False)
    # Open drawer front at x=0.45m, |y|<=0.20m, z=0.80m
    ys, zs = np.meshgrid(np.linspace(-0.20, 0.20, 6), np.linspace(0.75, 0.85, 4))
    rt.scene_pts_base = np.column_stack([np.full(ys.size, 0.45), ys.ravel(), zs.ravel()])
    rt._move_base_safe_xy(0.30, 0.0)
    calls = st.get("base_calls", [])
    if calls:
        assert max(c[0] for c in calls) <= 0.06, calls


def test_move_path_6dof_respects_small_step_m_for_gentle_holding_transit():
    from steward.ego.graspnet_runtime import Direct6DoFPort

    T0 = np.eye(4, dtype=np.float64)
    T0[:3, :3] = _tool_down()
    T0[:3, 3] = [0.35, 0.0, 1.00]
    cmds = []
    cur = {"T": T0.copy()}

    class _FakePort(Direct6DoFPort):
        def __init__(self):
            self.orientation_controllable = True
            self.step_dt_s = 0.05

        def tcp_pose(self, header=None):
            return cur["T"].copy()

        def command(self, body):
            T_c = np.asarray(body["tcp"], dtype=np.float64).reshape(4, 4)
            cmds.append(T_c[:3, 3].copy())
            cur["T"] = T_c

        def step(self, seconds=0.05):
            return seconds

    fp = _FakePort()
    T1 = T0.copy()
    T1[:3, 3] = [0.35, 0.15, 1.00]
    T2 = T0.copy()
    T2[:3, 3] = [0.35, 0.30, 1.00]
    assert fp.move_path_6dof([T1, T2], step_m=0.045) is True
    assert len(cmds) >= 6, len(cmds)
    pts = [T0[:3, 3], *cmds]
    max_jump = max(float(np.linalg.norm(pts[i + 1] - pts[i])) for i in range(len(pts) - 1))
    assert max_jump <= 0.055, max_jump


def test_filter_robot_body_for_object_strips_wrist_and_forearm_but_keeps_fingertip_target():
    from steward.ego.graspnet_planner import DEFAULT_EMBODIMENT
    from steward.ego.graspnet_runtime import _filter_robot_body_for_object

    T_tcp = np.eye(4, dtype=np.float64)
    T_tcp[:3, :3] = _tool_down()
    T_tcp[:3, 3] = [0.45, 0.0, 0.30]
    pts = np.array([
        [0.45, 0.0, 0.38],   # wrist cylinder behind palm -> drop
        [0.45, 0.0, 0.50],   # upper wrist/Link6 -> drop
        [0.20, 0.0, 0.45],   # forearm capsule -> drop
        [0.02, 0.01, 0.25],  # pedestal -> drop
        [0.45, 0.0, 0.18],   # tabletop target 12cm below open fingertips -> keep
        [0.48, 0.04, 0.14],  # nearby target point -> keep
    ], dtype=np.float64)
    kept = _filter_robot_body_for_object(pts, T_tcp, DEFAULT_EMBODIMENT, holding=False)
    assert kept.shape[0] == 2
    assert np.allclose(kept[:, 2], [0.18, 0.14])


def test_is_in_container_cavity_detects_bowl_not_flat_table_or_back_wall():
    from steward.ego.graspnet_runtime import TrackedObj

    cube = TrackedObj(
        id=1,
        label="ice cube",
        score=0.9,
        center=np.array([0.50, 0.0, 0.90]),
        size=np.array([0.03, 0.03, 0.03]),
        top_z=0.915,
        bottom_z=0.885,
        pts_base=np.zeros((12, 3)),
        mask=np.zeros((4, 4), dtype=bool),
        box_xyxy=(0, 0, 2, 2),
    )
    # Full circular bowl wall around the cube
    thetas = np.linspace(-math.pi, math.pi, 64, endpoint=False)
    bowl_wall = np.column_stack([
        0.50 + 0.08 * np.cos(thetas),
        0.0 + 0.08 * np.sin(thetas),
        np.full(thetas.size, 0.96),
    ])
    assert GraspNetRuntime._is_in_container_cavity(cube, bowl_wall) is True
    # Flat tabletop below cube
    table_pts = np.column_stack([
        0.50 + 0.10 * np.cos(thetas),
        0.0 + 0.10 * np.sin(thetas),
        np.full(thetas.size, 0.88),
    ])
    assert GraspNetRuntime._is_in_container_cavity(cube, table_pts) is False
    # Single flat back wall (< 180 deg)
    ys = np.linspace(-0.12, 0.12, 30)
    back_wall = np.column_stack([np.full(ys.size, 0.62), ys, np.full(ys.size, 1.00)])
    assert GraspNetRuntime._is_in_container_cavity(cube, back_wall) is False


def test_solve_base_shifted_ik_picks_best_posture_and_respects_improvement_threshold():
    T0 = np.eye(4, dtype=np.float64)
    T0[:3, :3] = _tool_down()
    T0[:3, 3] = [0.35, 0.0, 1.00]
    st = {"odom": [0.0, 0.0, 0.0], "T": T0.copy(), "holding": False, "gap": 0.08}
    port = _make_simple_port(st)

    def _ik_posture(chains, **kw):
        res = []
        for ch in chains:
            # Target x after base shift = 0.50 - dx; dx=-0.26 -> x_shifted=0.76 (cleanest posture).
            tx = ch[0][0][3]
            if tx > 0.72:
                pc, jm = 0.10, 0.22
            elif tx > 0.65:
                pc, jm = 0.18, 0.15
            else:
                pc, jm = 0.29, 0.05
            res.append([{"reachable": True, "manipulability": 0.06, "joint_margin": jm, "posture_cost": pc} for _ in ch])
        return {"results": res}

    port.ik_check = _ik_posture
    rt = GraspNetRuntime(port, None, None, embodiment=_make_rc_emb(), enable_dual_view=False)
    rt.scene_pts_base = np.zeros((0, 3))
    Tg = T0.copy()
    Tg[:3, 3] = [0.50, 0.0, 0.80]
    # Current posture is already 0.12 -> no shift beats it by >= 0.05 -> returns None.
    assert rt._solve_base_shifted_ik([[Tg]], current_best_posture=0.12) is None
    # Current posture is ugly (0.30) -> picks (-0.26, 0.0) cleanly.
    res = rt._solve_base_shifted_ik([[Tg]], current_best_posture=0.30)
    assert res is not None
    assert abs(res[1][0] - (-0.26)) < 1e-3


def test_front_obstacle_x_ignores_countertop_above_base_height():
    T0 = np.eye(4, dtype=np.float64)
    T0[:3, :3] = _tool_down()
    T0[:3, 3] = [0.35, 0.0, 1.05]
    st = {"odom": [0.0, 0.0, 0.0], "T": T0.copy(), "holding": False, "gap": 0.08}
    rt = GraspNetRuntime(_make_simple_port(st), None, None, embodiment=_make_rc_emb(), enable_dual_view=False)
    # Countertop / stove edge at z=0.90..1.05m -> must NOT block mobile base (height ~0.70m).
    ys, zs = np.meshgrid(np.linspace(-0.20, 0.20, 6), np.linspace(0.90, 1.05, 5))
    rt.scene_pts_base = np.column_stack([np.full(ys.size, 0.42), ys.ravel(), zs.ravel()])
    assert rt._front_obstacle_x() is None
    # Open lower drawer at z=0.75..0.85m -> MUST still be detected.
    ys2, zs2 = np.meshgrid(np.linspace(-0.20, 0.20, 6), np.linspace(0.75, 0.85, 5))
    rt.scene_pts_base = np.column_stack([np.full(ys2.size, 0.45), ys2.ravel(), zs2.ravel()])
    fx = rt._front_obstacle_x()
    assert fx is not None and abs(fx - 0.45) < 0.02


def test_open_articulated_aborts_instead_of_closing_when_unreachable():
    from steward.ego.graspnet_runtime import TrackedObj

    T0 = np.eye(4, dtype=np.float64)
    T0[:3, :3] = _tool_down()
    T0[:3, 3] = [0.30, 0.0, 1.00]
    st = {"odom": [0.0, 0.0, 0.0], "T": T0.copy(), "holding": False, "gap": 0.08, "grip_calls": []}
    port = _make_simple_port(st)
    # Override move_tcp_6dof so arm stops far short (20cm below handle)
    def _stuck_move(T_goal, **kw):
        p = T0.copy()
        p[:3, 3] = [0.40, 0.0, 1.05]
        st["T"] = p
        return False, False
    port.move_tcp_6dof = _stuck_move
    orig_set_grip = port.set_gripper
    def _rec_grip(action, **kw):
        st["grip_calls"].append(action)
        return orig_set_grip(action, **kw)
    port.set_gripper = _rec_grip

    class _NoCgn:
        def propose(self, *a, **kw):
            return []

    rt = GraspNetRuntime(port, None, _NoCgn(), embodiment=_make_rc_emb(), enable_dual_view=False)
    rt.scene_pts_base = np.zeros((0, 3))
    base_calls = []
    rt._solve_base_shifted_ik = lambda chains, **kw: (base_calls.append(chains) or None)
    handle = TrackedObj(
        id=7, label="cabinet door handle", score=0.9,
        center=np.array([0.55, 0.0, 1.35]), size=np.array([0.04, 0.04, 0.14]),
        top_z=1.42, bottom_z=1.28, pts_base=np.tile(np.array([0.55, 0.0, 1.35]), (12, 1)),
        mask=np.zeros((4, 4), dtype=bool), box_xyxy=(0, 0, 2, 2),
    )
    rt.objects = {7: handle}
    res = rt.open_articulated(7)
    assert res["ok"] is False
    assert "could not reach handle" in res["message"]
    assert "close" not in st["grip_calls"]
    assert len(base_calls) >= 1


def test_observe_retains_mobile_container_for_two_misses():
    from steward.ego.graspnet_runtime import TrackedObj

    T0 = np.eye(4, dtype=np.float64)
    T0[:3, :3] = _tool_down()
    T0[:3, 3] = [0.35, 0.0, 1.00]
    st = {"odom": [0.0, 0.0, 0.0], "T": T0.copy(), "holding": False, "gap": 0.08}
    port = _make_simple_port(st)
    h, w = 32, 32
    rgb = np.full((h, w, 3), 120, dtype=np.uint8)
    depth = np.full((h, w), 1.0, dtype=np.float64)
    T_bc = np.eye(4, dtype=np.float64)
    T_bc[:3, 3] = [0.0, 0.0, 1.2]
    port.kinematics = lambda: {"views": {"robot0_agentview_left": {"fovy": 45.0, "pose": {"p": [0.0, 0.0, 1.2], "q": [0.0, 0.0, 0.0, 1.0]}}}}
    port.rgbd = lambda camera="agentview": {"rgb": rgb, "depth": depth, "fovy": 45.0, "header": port.proprioception()}
    rt = GraspNetRuntime(port, _MockSam3([]), None, embodiment=_make_rc_emb(), enable_dual_view=False)
    rt.capture_raw = lambda cam=None, kin=None: {"rgb": rgb, "depth": depth, "fovy": 45.0, "T_base_cam_cv": T_bc, "header": port.proprioception()}
    bowl = TrackedObj(
        id=4, label="colander", score=0.9,
        center=np.array([0.55, 0.10, 0.90]), size=np.array([0.20, 0.20, 0.10]),
        top_z=0.95, bottom_z=0.85, pts_base=np.tile(np.array([0.55, 0.10, 0.90]), (12, 1)),
        mask=np.zeros((h, w), dtype=bool), box_xyxy=(2, 2, 10, 10),
    )
    rt.objects = {4: bowl}
    rt._next_obj_id = 5
    rt.observe(["colander"])
    assert 4 in rt.objects and rt.objects[4].missed_obs == 1
    rt.observe(["colander"])
    assert 4 in rt.objects and rt.objects[4].missed_obs == 2
    rt.observe(["colander"])
    assert 4 not in rt.objects


def test_press_down_triggers_base_shifted_ik_when_unreachable():
    from steward.ego.graspnet_runtime import TrackedObj

    T0 = np.eye(4, dtype=np.float64)
    T0[:3, :3] = _tool_down()
    T0[:3, 3] = [0.35, 0.0, 1.00]
    st = {"odom": [0.0, 0.0, 0.0], "T": T0.copy(), "holding": False, "gap": 0.08}
    port = _make_simple_port(st)
    ik_calls = {"n": 0}
    def _ik_fn(chains, **kw):
        ik_calls["n"] += 1
        ok = ik_calls["n"] >= 2
        return {"results": [[{"reachable": ok, "manipulability": 0.05, "joint_margin": 0.15} for _ in ch] for ch in chains]}
    port.ik_check = _ik_fn
    rt = GraspNetRuntime(port, None, None, embodiment=_make_rc_emb(), enable_dual_view=False)
    rt.scene_pts_base = np.zeros((0, 3))
    shifted = []
    rt._solve_base_shifted_ik = lambda chains, **kw: (shifted.append(chains) or (0, (0.16, 0.0)))
    btn = TrackedObj(
        id=9, label="stand mixer head", score=0.9,
        center=np.array([0.85, 0.0, 1.05]), size=np.array([0.10, 0.10, 0.08]),
        top_z=1.09, bottom_z=1.01, pts_base=np.tile(np.array([0.85, 0.0, 1.05]), (12, 1)),
        mask=np.zeros((4, 4), dtype=bool), box_xyxy=(0, 0, 2, 2),
    )
    rt.objects = {9: btn}
    rt.press(9, direction="down")
    assert len(shifted) == 1


def test_continuous_ik_wrapper_tracks_linear_path():
    from steward.ego.continuous_ik import ContinuousCartesianIKWrapper

    class _Planar2Link:
        indices = np.array([0, 1], dtype=int)
        lower = np.array([-3.0, -3.0], dtype=np.float64)
        upper = np.array([3.0, 3.0], dtype=np.float64)
        revolute = np.array([True, True], dtype=bool)
        dt = 0.01

        def fk(self, q):
            q0, q1 = float(q[0]), float(q[1])
            T = np.eye(4, dtype=np.float64)
            T[0, 3] = 0.4 * math.cos(q0) + 0.4 * math.cos(q0 + q1)
            T[1, 3] = 0.4 * math.sin(q0) + 0.4 * math.sin(q0 + q1)
            c, s = math.cos(q0 + q1), math.sin(q0 + q1)
            T[:2, :2] = [[c, -s], [s, c]]
            return T

        def plan_grippers(self, a, b):
            return {"num_step": 1, "result": [b]}

    base = _Planar2Link()
    wrap = ContinuousCartesianIKWrapper(base, joint_lower=[-2.0, -2.5], joint_upper=[2.0, 2.5])
    assert np.allclose(wrap.lower, [-2.0, -2.5])
    assert np.allclose(wrap.upper, [2.0, 2.5])
    q0 = np.array([0.4, 0.6], dtype=np.float64)
    q_tgt = np.array([0.55, 0.45], dtype=np.float64)
    T_tgt = wrap.fk(q_tgt)
    res = wrap.plan_path(q0, T_tgt, arms_tag="left")
    assert res["status"] == "Success"
    assert res["position"].shape[1] == 2
    assert res["ik"]["position_error_m"] <= 0.002


def test_robotwin_opencv_steward_pose_roundtrip_and_depth_mask():
    sys.path.insert(0, str(ROOT / "benchmarks" / "robot_ports"))
    from scipy.spatial.transform import Rotation
    from steward.ego.graspnet_planner import steward_cam_pose_to_opencv_T
    from robotwin_ee_port import extract_sapien_depth_m, opencv_T_to_steward_pose

    T_bc = np.eye(4, dtype=np.float64)
    T_bc[:3, :3] = Rotation.from_euler("xyz", [25.0, -18.0, 42.0], degrees=True).as_matrix()
    T_bc[:3, 3] = [0.22, -0.14, 0.91]
    pose = opencv_T_to_steward_pose(T_bc)
    T_back = steward_cam_pose_to_opencv_T(pose)
    assert np.allclose(T_back, T_bc, atol=1e-10)

    pos_buf = np.zeros((2, 2, 4), dtype=np.float64)
    pos_buf[0, 0] = [0.0, 0.0, -0.75, 0.5]   # valid hit at 0.75m
    pos_buf[0, 1] = [0.0, 0.0, -1.20, 1.0]   # background w==1.0 -> masked
    pos_buf[1, 0] = [0.0, 0.0, 0.30, 0.5]    # behind camera -> masked
    pos_buf[1, 1] = [0.0, 0.0, -0.42, 0.0]   # valid hit at 0.42m
    d = extract_sapien_depth_m(pos_buf)
    assert np.allclose(d, [[0.75, 0.0], [0.0, 0.42]], atol=1e-12)


def test_direct_port_trajectory_mode_and_bimanual():
    T_l = np.eye(4, dtype=np.float64)
    T_l[:3, :3] = _tool_down()
    T_l[:3, 3] = [0.40, 0.25, 0.85]
    T_r = T_l.copy()
    T_r[:3, 3] = [0.40, -0.25, 0.85]
    cmds: list[dict] = []
    steps = {"n": 0}
    arm_state = {
        "left": {"tcp": T_l.copy(), "closed": False, "gap": 0.08},
        "right": {"tcp": T_r.copy(), "closed": True, "gap": 0.045},
    }

    port = Direct6DoFPort("http://127.0.0.1:0")
    port._trajectory_mode = True
    port.active_arm = "left"

    def _post(path, payload, timeout=None):
        if path == "/command":
            cmds.append(dict(payload))
            arm = payload.get("arm", "left")
            if "tcp" in payload:
                arm_state[arm]["tcp"] = np.asarray(payload["tcp"], dtype=np.float64)
            if "gripper" in payload:
                arm_state[arm]["closed"] = payload["gripper"] == "close"
                arm_state[arm]["gap"] = 0.045 if payload["gripper"] == "close" else 0.08
            return {"ok": True}
        if path == "/clock/wait":
            steps["n"] += 1
            return {"t": float(steps["n"]) * 0.05}
        return {}

    def _prop():
        return {
            "stamp": float(steps["n"]) * 0.05,
            "controller_mode": "trajectory",
            "arms": {
                k: {
                    "tcp_root": v["tcp"].tolist(),
                    "gripper_closed_cmd": v["closed"],
                    "gripper_width_m": v["gap"],
                    "finger_qpos": [0.5 * v["gap"], -0.5 * v["gap"]],
                }
                for k, v in arm_state.items()
            },
            "grippers": {
                k: {
                    "state": "closed" if v["closed"] else "open",
                    "fingerQpos": [0.5 * v["gap"], -0.5 * v["gap"]],
                }
                for k, v in arm_state.items()
            },
            "gripper": {"state": "closed" if arm_state["left"]["closed"] else "open", "fingerQpos": [0.5 * arm_state["left"]["gap"], -0.5 * arm_state["left"]["gap"]]},
            "tcp": arm_state["left"]["tcp"].tolist(),
        }

    port._post = _post
    port.proprioception = _prop

    # 1 command + 1 step in trajectory mode
    T_tgt = T_l.copy()
    T_tgt[:3, 3] = [0.50, 0.25, 0.80]
    ok, contact = port.move_tcp_6dof(T_tgt)
    assert ok is True and contact is False
    assert steps["n"] == 1 and cmds[-1]["arm"] == "left"

    g_res = port.set_gripper("close")
    assert steps["n"] == 2 and g_res["holding"] is True and np.isclose(g_res["gap_m"], 0.045)

    # Switch to right arm and verify independent state reading
    port.active_arm = "right"
    assert np.allclose(port.tcp_pose()[:3, 3], [0.40, -0.25, 0.85])
    assert np.isclose(port.finger_gap(port.proprioception(), arm="right"), 0.045)
    assert port.gripper_state(port.proprioception(), arm="right") == "closed"
    g_open = port.set_gripper("open")
    assert steps["n"] == 3 and cmds[-1]["arm"] == "right" and g_open["holding"] is False
    assert arm_state["left"]["closed"] is True  # left untouched


def test_bimanual_use_arm_retract_home_and_adaptive_place_entry():
    from steward.ego.graspnet_runtime import TrackedObj
    from steward.ego.specs import get_embodiment

    emb = get_embodiment("robotwin_aloha_agilex").to_planner_spec(control_dt_s=0.05)
    T_l = np.eye(4, dtype=np.float64)
    T_l[:3, :3] = _tool_down()
    T_l[:3, 3] = [0.42, 0.24, 0.86]
    T_r = T_l.copy()
    T_r[:3, 3] = [0.42, -0.24, 0.86]
    arm_state = {
        "left": {"tcp": T_l.copy(), "closed": True, "gap": 0.04},
        "right": {"tcp": T_r.copy(), "closed": False, "gap": 0.08},
    }

    port = Direct6DoFPort("http://127.0.0.1:0")
    port._trajectory_mode = True
    port.proprioception = lambda: {
        "controller_mode": "trajectory",
        "arms": {
            k: {
                "tcp_root": v["tcp"].tolist(),
                "gripper_closed_cmd": v["closed"],
                "gripper_width_m": v["gap"],
                "finger_qpos": [0.5 * v["gap"], -0.5 * v["gap"]],
            }
            for k, v in arm_state.items()
        },
        "grippers": {
            k: {"state": "closed" if v["closed"] else "open", "fingerQpos": [0.5 * v["gap"], -0.5 * v["gap"]]}
            for k, v in arm_state.items()
        },
        "gripper": {"state": "open", "fingerQpos": [0.04, -0.04]},
        "tcp": arm_state["left"]["tcp"].tolist(),
    }

    def _move(T_goal, **_kw):
        arm_state[port.active_arm]["tcp"] = np.asarray(T_goal, dtype=np.float64).copy()
        return True, False

    port.move_tcp_6dof = _move
    port.move_tcp_collision_free = lambda T_goal, *_a, **_kw: _move(T_goal)[0]
    port.step = lambda *a, **kw: 0.05
    port.set_gripper = lambda action, **_kw: (
        arm_state[port.active_arm].update(closed=(action == "close"), gap=0.04 if action == "close" else 0.08)
        or {"state": action, "gap_m": 0.04 if action == "close" else 0.08, "holding": action == "close"}
    )

    rt = GraspNetRuntime(
        port, None, None, primary_camera="head_camera", wrist_camera="left_camera", embodiment=emb, enable_dual_view=False
    )
    rt._arm_home_tcp = {"left": T_l.copy(), "right": T_r.copy()}
    rt._home_tcp = T_l.copy()
    rt.held_id = 1
    rt.held_label = "red block"
    rt.held_size = np.array([0.05, 0.05, 0.05])
    rt._save_arm_held()

    sw = rt.use_arm("right")
    assert sw["ok"] and sw["active_arm"] == "right" and rt.wrist_camera == "right_camera" and rt.held_id is None
    ss = rt.state_summary()
    assert ss["active_arm"] == "right" and ss["arms"]["left"]["holding"] is True and ss["arms"]["right"]["holding"] is False

    # Move right arm away and retract home
    arm_state["right"]["tcp"][:3, 3] = [0.60, -0.05, 0.78]
    rh = rt.retract_home()
    assert rh["ok"] and np.allclose(arm_state["right"]["tcp"][:3, 3], T_r[:3, 3], atol=1e-4)

    # Switch back to left and verify place() succeeds with adaptive approach-height step-down
    rt.use_arm("left")
    assert rt.held_id == 1 and rt.wrist_camera == "left_camera"
    checked_app_zs: list[float] = []

    def _ik_step_down(chains, **_kw):
        res = []
        for ch in chains:
            app_z = float(ch[0][2][3])
            checked_app_zs.append(app_z)
            # Reject high approach >= 0.87, accept stepped-down approach
            ok = app_z < 0.87
            res.append([{"reachable": ok, "manipulability": 0.05, "joint_margin": 0.2} for _ in ch])
        return {"results": res}

    port.ik_check = _ik_step_down
    dest = TrackedObj(
        id=2, label="green block", score=0.9,
        center=np.array([0.48, 0.05, 0.79]), size=np.array([0.05, 0.05, 0.05]),
        top_z=0.815, bottom_z=0.765, pts_base=np.tile(np.array([0.48, 0.05, 0.79]), (12, 1)),
        mask=np.zeros((4, 4), dtype=bool), box_xyxy=(0, 0, 2, 2),
    )
    rt.objects = {2: dest}
    pl = rt.place(2, mode="on")
    assert pl["ok"] is True
    assert any(z >= 0.88 for z in checked_app_zs) and any(z < 0.87 for z in checked_app_zs)
    assert rt.held_id is None and rt._arm_held["left"]["held_id"] is None


def test_continuous_ik_check_pose_parity():
    from steward.ego.continuous_ik import ContinuousCartesianIKWrapper

    class _Planar2Link:
        indices = np.array([0, 1], dtype=int)
        lower = np.array([-3.0, -3.0], dtype=np.float64)
        upper = np.array([3.0, 3.0], dtype=np.float64)
        revolute = np.array([True, True], dtype=bool)
        dt = 0.01

        def fk(self, q):
            q0, q1 = float(q[0]), float(q[1])
            T = np.eye(4, dtype=np.float64)
            T[0, 3] = 0.4 * math.cos(q0) + 0.4 * math.cos(q0 + q1)
            T[1, 3] = 0.4 * math.sin(q0) + 0.4 * math.sin(q0 + q1)
            c, s = math.cos(q0 + q1), math.sin(q0 + q1)
            T[:2, :2] = [[c, -s], [s, c]]
            return T

        def plan_grippers(self, a, b):
            return {"num_step": 1, "result": [b]}

    wrap = ContinuousCartesianIKWrapper(_Planar2Link())
    q0 = np.array([0.4, 0.6], dtype=np.float64)
    q_tgt = np.array([0.55, 0.45], dtype=np.float64)
    T_tgt = wrap.fk(q_tgt)
    fast = wrap.check_pose_ik(q0, T_tgt)
    full = wrap.plan_path(q0, T_tgt)
    assert fast["status"] == "Success" and full["status"] == "Success"
    assert np.allclose(fast["q_end"], full["position"][-1], atol=1e-2)
    assert fast["pos_err_m"] <= 0.002

    # Clearly unreachable target fails quickly
    T_far = np.eye(4, dtype=np.float64)
    T_far[:3, 3] = [2.5, 0.0, 0.0]
    bad = wrap.check_pose_ik(q0, T_far)
    assert bad["status"] == "Fail"


def test_bimanual_place_at_and_table_center_xy():
    from steward.ego.specs import get_embodiment

    emb = get_embodiment("robotwin_aloha_agilex").to_planner_spec(control_dt_s=0.05)
    T_l = np.eye(4, dtype=np.float64)
    T_l[:3, :3] = _tool_down()
    T_l[:3, 3] = [0.42, 0.24, 0.86]
    T_r = T_l.copy()
    T_r[:3, 3] = [0.42, -0.24, 0.86]
    arm_state = {
        "left": {"tcp": T_l.copy(), "closed": True, "gap": 0.04},
        "right": {"tcp": T_r.copy(), "closed": False, "gap": 0.08},
    }

    port = Direct6DoFPort("http://127.0.0.1:0")
    port._trajectory_mode = True
    port.proprioception = lambda: {
        "controller_mode": "trajectory",
        "arms": {
            k: {
                "tcp_root": v["tcp"].tolist(),
                "gripper_closed_cmd": v["closed"],
                "gripper_width_m": v["gap"],
                "finger_qpos": [0.5 * v["gap"], -0.5 * v["gap"]],
            }
            for k, v in arm_state.items()
        },
        "grippers": {
            k: {"state": "closed" if v["closed"] else "open", "fingerQpos": [0.5 * v["gap"], -0.5 * v["gap"]]}
            for k, v in arm_state.items()
        },
        "gripper": {"state": "open", "fingerQpos": [0.04, -0.04]},
        "tcp": arm_state["left"]["tcp"].tolist(),
    }
    def _move(T_goal, **_kw):
        arm_state[port.active_arm]["tcp"] = np.asarray(T_goal, dtype=np.float64).copy()
        return True, False
    port.move_tcp_6dof = _move
    port.move_tcp_collision_free = lambda T_goal, *_a, **_kw: _move(T_goal)[0]
    port.step = lambda *a, **kw: 0.05
    port.set_gripper = lambda action, **_kw: (
        arm_state[port.active_arm].update(closed=(action == "close"), gap=0.04 if action == "close" else 0.08)
        or {"state": action, "gap_m": 0.04 if action == "close" else 0.08, "holding": action == "close"}
    )
    ik_flags: list[bool] = []
    port.ik_check = lambda chains, **kw: (
        ik_flags.append(bool(kw.get("stop_on_first_reachable", False)))
        or {"results": [[{"reachable": True, "manipulability": 0.05, "joint_margin": 0.2} for _ in ch] for ch in chains]}
    )

    rt = GraspNetRuntime(
        port, None, None, primary_camera="head_camera", wrist_camera="left_camera", embodiment=emb, enable_dual_view=False
    )
    rt._arm_home_tcp = {"left": T_l.copy(), "right": T_r.copy()}
    rt._home_tcp = T_l.copy()
    rt.held_id = 1
    rt.held_label = "red block"
    rt.held_size = np.array([0.05, 0.05, 0.05])
    rt._save_arm_held()
    # Provide a flat tabletop cloud around z = 0.76m
    gx, gy = np.meshgrid(np.linspace(0.45, 0.70, 6), np.linspace(-0.10, 0.10, 6))
    rt.scene_pts_base = np.column_stack([gx.ravel(), gy.ravel(), np.full(gx.size, 0.76)])

    ss = rt.state_summary()
    assert ss["table_center_xy"] == [round(0.5 * (emb.ws_x_range[0] + emb.ws_x_range[1]), 2), 0.0]

    res = rt.place_at(0.58, 0.0, arm="left")
    assert res["ok"] is True and res["skill"] == "place_at"
    assert abs(res["table_z"] - 0.76) < 0.01
    assert res["target_xy"] == [0.58, 0.0]
    assert rt.objects == {}  # temporary target cleanly removed
    assert any(ik_flags)  # stop_on_first_reachable forwarded


def _make_bimanual_mock(arm_state: dict):
    from steward.ego.specs import get_embodiment

    emb = get_embodiment("robotwin_aloha_agilex").to_planner_spec(control_dt_s=0.05)
    port = Direct6DoFPort("http://127.0.0.1:0")
    port._trajectory_mode = True
    cmds: list[dict] = []

    def _prop():
        return {
            "controller_mode": "trajectory",
            "arms": {
                k: {
                    "tcp_root": v["tcp"].tolist(),
                    "gripper_closed_cmd": v["closed"],
                    "gripper_width_m": v["gap"],
                    "finger_qpos": [0.5 * v["gap"], -0.5 * v["gap"]],
                }
                for k, v in arm_state.items()
            },
            "grippers": {
                k: {"state": "closed" if v["closed"] else "open", "fingerQpos": [0.5 * v["gap"], -0.5 * v["gap"]]}
                for k, v in arm_state.items()
            },
            "gripper": {"state": "open", "fingerQpos": [0.04, -0.04]},
            "tcp": arm_state["left"]["tcp"].tolist(),
        }

    def _move(T_goal, **_kw):
        cmds.append({"arm": port.active_arm, "tcp": np.asarray(T_goal, dtype=np.float64).copy()})
        arm_state[port.active_arm]["tcp"] = np.asarray(T_goal, dtype=np.float64).copy()
        return True, False

    def _cmd(body):
        cmds.append(dict(body))
        if "arms" in body:
            for s, sub in body["arms"].items():
                if "tcp" in sub:
                    arm_state[s]["tcp"] = np.asarray(sub["tcp"], dtype=np.float64).copy()
        return {"ok": True}

    port.proprioception = _prop
    port.move_tcp_6dof = _move
    port.move_tcp_collision_free = lambda T_goal, *_a, **_kw: _move(T_goal)[0]
    port.command = _cmd
    port.step = lambda *a, **kw: 0.05
    port.set_gripper = lambda action, **_kw: (
        arm_state[port.active_arm].update(closed=(action == "close"), gap=0.04 if action == "close" else 0.08)
        or {"state": action, "gap_m": 0.04 if action == "close" else 0.08, "holding": action == "close"}
    )
    port.ik_check = lambda chains, **_kw: {
        "results": [[{"reachable": True, "manipulability": 0.05, "joint_margin": 0.2} for _ in ch] for ch in chains]
    }
    rt = GraspNetRuntime(
        port, None, None, primary_camera="head_camera", wrist_camera="left_camera", embodiment=emb, enable_dual_view=False
    )
    rt._arm_home_tcp = {k: v["tcp"].copy() for k, v in arm_state.items()}
    rt._home_tcp = arm_state["left"]["tcp"].copy()
    return rt, port, cmds


def test_move_held_lift_and_upright_pca():
    T_l = np.eye(4, dtype=np.float64)
    T_l[:3, :3] = _tool_down()
    T_l[:3, 3] = [0.45, 0.20, 0.78]
    T_r = T_l.copy()
    T_r[:3, 3] = [0.45, -0.20, 0.78]
    arm_state = {
        "left": {"tcp": T_l.copy(), "closed": True, "gap": 0.045},
        "right": {"tcp": T_r.copy(), "closed": False, "gap": 0.08},
    }
    rt, _port, _cmds = _make_bimanual_mock(arm_state)
    rt.held_id = 1
    rt.held_label = "bottle"
    rt.held_size = np.array([0.18, 0.06, 0.06])
    # Horizontal principal axis in world (+X) -> converted to TCP frame
    axis_tcp = T_l[:3, :3].T @ np.array([1.0, 0.0, 0.0])
    rt.held_principal_axis_tcp = axis_tcp
    rt._save_arm_held()
    rt.scene_pts_base = np.array([[0.45, 0.20, 0.74]] * 12)

    r_lift = rt.move_held(dz_m=0.14)
    assert r_lift["ok"] is True and r_lift["tcp_pos"][2] >= 0.91

    r_up = rt.move_held(upright=True)
    assert r_up["ok"] is True and r_up["holding"] is True
    v_world_after = arm_state["left"]["tcp"][:3, :3] @ axis_tcp
    assert abs(float(v_world_after[2])) > 0.98  # aligned to world +/-Z


def test_shake_horizontal_oscillation():
    T_l = np.eye(4, dtype=np.float64)
    T_l[:3, :3] = _tool_down()
    T_l[:3, 3] = [0.45, 0.10, 0.85]
    T_r = T_l.copy()
    T_r[:3, 3] = [0.45, -0.20, 0.85]
    arm_state = {
        "left": {"tcp": T_l.copy(), "closed": True, "gap": 0.045},
        "right": {"tcp": T_r.copy(), "closed": False, "gap": 0.08},
    }
    rt, _port, cmds = _make_bimanual_mock(arm_state)
    rt.held_id = 1
    rt.held_label = "bottle"
    rt.held_size = np.array([0.06, 0.06, 0.18])
    rt._save_arm_held()
    rt.scene_pts_base = np.array([[0.45, 0.10, 0.74]] * 12)

    res = rt.shake(axis="horizontal", amplitude_m=0.08, cycles=2)
    assert res["ok"] is True and res["cycles"] == 2 and res["amplitude_m"] == 0.08
    ys = [float(c["tcp"][1, 3]) for c in cmds if "tcp" in c]
    assert max(ys) >= 0.175 and min(ys) <= 0.025


def test_dual_arm_move_simultaneous_command():
    T_l = np.eye(4, dtype=np.float64)
    T_l[:3, :3] = _tool_down()
    T_l[:3, 3] = [0.48, 0.22, 0.78]
    T_r = T_l.copy()
    T_r[:3, 3] = [0.48, -0.22, 0.78]
    arm_state = {
        "left": {"tcp": T_l.copy(), "closed": True, "gap": 0.03},
        "right": {"tcp": T_r.copy(), "closed": True, "gap": 0.03},
    }
    rt, _port, cmds = _make_bimanual_mock(arm_state)
    res = rt.dual_arm_move(dz_m=0.12)
    assert res["ok"] is True and res["scale"] == 1.0
    dual_cmds = [c for c in cmds if "arms" in c]
    assert len(dual_cmds) == 2
    assert np.isclose(dual_cmds[0]["arms"]["left"]["tcp"][2][3], 0.84, atol=1e-4)
    assert np.isclose(dual_cmds[0]["arms"]["right"]["tcp"][2][3], 0.84, atol=1e-4)
    assert np.isclose(dual_cmds[1]["arms"]["left"]["tcp"][2][3], 0.90, atol=1e-4)
    assert np.isclose(dual_cmds[1]["arms"]["right"]["tcp"][2][3], 0.90, atol=1e-4)


def test_press_and_reach_bimanual_auto_arm_and_place_yaw():
    from steward.ego.graspnet_runtime import TrackedObj

    T_l = np.eye(4, dtype=np.float64)
    T_l[:3, :3] = _tool_down()
    T_l[:3, 3] = [0.45, 0.22, 0.85]
    T_r = T_l.copy()
    T_r[:3, 3] = [0.45, -0.22, 0.85]
    arm_state = {
        "left": {"tcp": T_l.copy(), "closed": False, "gap": 0.08},
        "right": {"tcp": T_r.copy(), "closed": False, "gap": 0.08},
    }
    rt, port, _cmds = _make_bimanual_mock(arm_state)
    obj_r = TrackedObj(
        id=1, label="bell", score=0.9,
        center=np.array([0.48, -0.18, 0.77]), size=np.array([0.06, 0.06, 0.05]),
        top_z=0.795, bottom_z=0.745, pts_base=np.tile(np.array([0.48, -0.18, 0.77]), (12, 1)),
        mask=np.zeros((4, 4), dtype=bool), box_xyxy=(0, 0, 2, 2),
    )
    rt.objects = {1: obj_r}
    pr = rt.press(1, direction="down")
    assert pr["ok"] is True and rt.active_arm == "right"

    rt.use_arm("left")
    rr = rt.reach(1, arm="right")
    assert rr["ok"] is True and rt.active_arm == "right"

    # Verify place(..., yaw_deg=90) submits ~90 deg rotated first candidate
    arm_state["right"]["closed"] = True
    arm_state["right"]["gap"] = 0.04
    rt.held_id = 2
    rt.held_label = "pad"
    rt.held_size = np.array([0.08, 0.08, 0.02])
    rt._save_arm_held()
    first_yaw_R: list[np.ndarray] = []

    def _ik_cap(chains, **_kw):
        if chains and chains[0]:
            first_yaw_R.append(np.asarray(chains[0][1], dtype=np.float64)[:3, :3])
        return {"results": [[{"reachable": True, "manipulability": 0.05, "joint_margin": 0.2} for _ in ch] for ch in chains]}

    port.ik_check = _ik_cap
    pl = rt.place(1, mode="on", yaw_deg=90.0)
    assert pl["ok"] is True and len(first_yaw_R) >= 1
    # Rotating _tool_down() by +90 deg around world Z maps +X axis ([0,1,0]) -> [-1,0,0]
    assert np.allclose(first_yaw_R[0][:, 0], [-1.0, 0.0, 0.0], atol=1e-2)


def test_robotwin_ee_port_clears_pending_tcp_and_preserves_gripper():
    sys.path.insert(0, str(ROOT / "benchmarks" / "robot_ports"))
    from types import SimpleNamespace
    from robotwin_ee_port import RoboTwinEEPort

    actions: list[np.ndarray] = []
    gripper_commands = []
    cur_l = np.array([0.1, 0.2, 0.3, 1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    cur_r = np.array([0.4, 0.5, 0.6, 1.0, 0.0, 0.0, 0.0], dtype=np.float64)

    bot = RoboTwinEEPort.__new__(RoboTwinEEPort)
    bot.steps = 0
    bot.max_steps = 100
    bot.success_step = None
    bot.success_now = False
    bot.settle_steps = 1
    bot.dt = 0.05
    bot.sim_t = 0.0
    bot.frame_dt = 0.0
    bot._dirty_cmd = False
    bot._pending_arms = {"left": {}, "right": {}}
    bot._last_gripper_cmd = {"left": None, "right": None}
    bot._last_plan_status = {
        "left": {"status": "Idle", "sym_flipped": False, "reason": ""},
        "right": {"status": "Idle", "sym_flipped": False, "reason": ""},
    }
    bot._img_cache = {}
    bot._render_synced_step = -1
    bot._dump = lambda: None
    bot._score = lambda: None
    bot._select_best_sym_tcp_base = lambda _arm, T, **kw: (T, True, False, "")
    bot._arm_ee_pose7_world_from_tcp_base = lambda arm, T: np.array([T[0, 3], T[1, 3], T[2, 3], 1.0, 0.0, 0.0, 0.0])
    bot._gripper_val = lambda _arm: 1.0
    bot.env = SimpleNamespace(
        robot=SimpleNamespace(
            get_left_ee_pose=lambda: cur_l.copy(),
            get_right_ee_pose=lambda: cur_r.copy(),
            set_gripper=lambda value, side: gripper_commands.append((side, value)),
        ),
        take_action=lambda act, action_type="ee": actions.append(np.asarray(act, dtype=np.float64).copy()),
        scene=SimpleNamespace(step=lambda: None),
    )

    T_l = np.eye(4, dtype=np.float64)
    T_l[:3, 3] = [0.5, 0.2, 0.8]
    bot.command({"arm": "left", "tcp": T_l.tolist(), "gripper": "close"})
    bot.wait_until(None, 0.05, 5.0)
    assert bot._pending_arms["left"] == {} and bot._pending_arms["right"] == {}
    assert np.allclose(actions[-1][:3], [0.5, 0.2, 0.8]) and actions[-1][7] == 0.0
    assert gripper_commands == [("left", 0.0)] * 40
    gripper_commands.clear()

    # Right arm command must NOT replay stale left TCP, and MUST preserve left gripper=0.0
    T_r = np.eye(4, dtype=np.float64)
    T_r[:3, 3] = [0.6, -0.2, 0.8]
    bot.command({"arm": "right", "tcp": T_r.tolist()})
    bot.wait_until(None, 0.05, 5.0)
    assert np.allclose(actions[-1][:3], cur_l[:3])  # live left EE pose, NOT stale [0.5, 0.2, 0.8]
    assert actions[-1][7] == 0.0  # preserved closed left gripper
    assert np.allclose(actions[-1][8:11], [0.6, -0.2, 0.8])
    assert not gripper_commands

    # An idle wait maintains the last explicit target without replaying a TCP command.
    bot.wait_until(None, 0.05, 5.0)
    assert len(actions) == 2
    assert gripper_commands == [("left", 0.0)] * 10


def test_pca_axes_and_place_auto_align_axis_match_dest():
    from steward.ego.graspnet_runtime import TrackedObj, _compute_obj_pca_axes

    # Horizontal mouse (elongated along X) and vertical mat (elongated along Y)
    gx_m, gy_m = np.meshgrid(np.linspace(-0.06, 0.06, 8), np.linspace(-0.025, 0.025, 4))
    mouse_pts = np.column_stack([0.45 + gx_m.ravel(), 0.20 + gy_m.ravel(), np.full(gx_m.size, 0.76)])
    gx_d, gy_d = np.meshgrid(np.linspace(-0.03, 0.03, 4), np.linspace(-0.10, 0.10, 8))
    mat_pts = np.column_stack([0.52 + gx_d.ravel(), 0.15 + gy_d.ravel(), np.full(gx_d.size, 0.74)])

    m_xy, m_yaw, m_el, _ = _compute_obj_pca_axes(mouse_pts)
    d_xy, d_yaw, d_el, _ = _compute_obj_pca_axes(mat_pts)
    assert m_xy is not None and abs(m_yaw) < 2.0 and m_el > 1.8
    assert d_xy is not None and abs(abs(d_yaw) - 90.0) < 2.0 and d_el > 2.5

    T_l = np.eye(4, dtype=np.float64)
    T_l[:3, :3] = _tool_down()
    T_l[:3, 3] = [0.45, 0.20, 0.85]
    T_r = T_l.copy()
    T_r[:3, 3] = [0.45, -0.20, 0.85]
    arm_state = {
        "left": {"tcp": T_l.copy(), "closed": True, "gap": 0.045},
        "right": {"tcp": T_r.copy(), "closed": False, "gap": 0.08},
    }
    rt, port, _cmds = _make_bimanual_mock(arm_state)
    rt.held_id = 1
    rt.held_label = "mouse"
    rt.held_size = np.array([0.12, 0.05, 0.04])
    rt.held_major_axis_xy_tcp = T_l[:3, :3].T @ np.array([float(m_xy[0]), float(m_xy[1]), 0.0])
    rt.held_elongation = m_el
    rt._save_arm_held()

    dest_mat = TrackedObj(
        id=2, label="mat", score=0.95,
        center=np.array([0.52, 0.15, 0.74]), size=np.array([0.06, 0.20, 0.01]),
        top_z=0.745, bottom_z=0.735, pts_base=mat_pts,
        mask=np.zeros((4, 4), dtype=bool), box_xyxy=(0, 0, 2, 2),
        major_axis_xy=d_xy, axis_yaw_deg=d_yaw, elongation=d_el,
    )
    assert dest_mat.to_summary()["axis_yaw_deg"] == d_yaw
    rt.objects = {2: dest_mat}

    first_R: list[np.ndarray] = []
    def _ik_rec(chains, **_kw):
        if chains and chains[0]:
            first_R.append(np.asarray(chains[0][1], dtype=np.float64)[:3, :3])
        return {"results": [[{"reachable": True, "manipulability": 0.05, "joint_margin": 0.2} for _ in ch] for ch in chains]}
    port.ik_check = _ik_rec

    res = rt.place(2, mode="on")  # auto match_dest!
    assert res["ok"] is True and len(first_R) >= 1
    aligned_xy = (first_R[0] @ rt._arm_held["left"]["held_major_axis_xy_tcp"])[:2] if rt._arm_held["left"]["held_major_axis_xy_tcp"] is not None else (first_R[0] @ (T_l[:3, :3].T @ np.array([1.0, 0.0, 0.0])))[:2]
    assert abs(float(np.dot(aligned_xy / np.linalg.norm(aligned_xy), d_xy))) > 0.995


def test_move_held_align_normal_up():
    from scipy.spatial.transform import Rotation

    T_l = np.eye(4, dtype=np.float64)
    T_l[:3, :3] = _tool_down()
    T_l[:3, 3] = [0.45, 0.20, 0.80]
    T_r = T_l.copy()
    T_r[:3, 3] = [0.45, -0.20, 0.80]
    arm_state = {
        "left": {"tcp": T_l.copy(), "closed": True, "gap": 0.03},
        "right": {"tcp": T_r.copy(), "closed": False, "gap": 0.08},
    }
    rt, _port, _cmds = _make_bimanual_mock(arm_state)
    rt.held_id = 1
    rt.held_label = "plate"
    rt.held_size = np.array([0.15, 0.15, 0.02])
    n_world_init = Rotation.from_euler("y", 45.0, degrees=True).apply([0.0, 0.0, 1.0])
    n_tcp = T_l[:3, :3].T @ n_world_init
    rt.held_normal_tcp = n_tcp
    rt._save_arm_held()
    rt.scene_pts_base = np.array([[0.45, 0.20, 0.74]] * 12)

    res = rt.move_held(align_normal="up")
    assert res["ok"] is True
    n_after = arm_state["left"]["tcp"][:3, :3] @ n_tcp
    assert abs(float(n_after[2])) > 0.998


def test_side_grasp_fallback_uses_shoulder_azimuth_spread():
    from steward.ego.graspnet_runtime import TrackedObj

    T_l = np.eye(4, dtype=np.float64)
    T_l[:3, :3] = _tool_down()
    T_l[:3, 3] = [0.45, 0.25, 0.85]
    T_r = T_l.copy()
    T_r[:3, 3] = [0.45, -0.25, 0.85]
    arm_state = {
        "left": {"tcp": T_l.copy(), "closed": False, "gap": 0.08},
        "right": {"tcp": T_r.copy(), "closed": False, "gap": 0.08},
    }
    rt, port, _cmds = _make_bimanual_mock(arm_state)
    assert rt.embodiment.ws_max_radius_m >= 1.05
    assert rt.embodiment.arm_shoulder_y_m == pytest.approx(0.30)

    bottle_pos = np.array([0.90, 0.18, 0.85])
    assert rt._in_workspace(bottle_pos) is True

    class _EmptyGraspnet:
        def propose(self, *_a, **_kw):
            return []

    rt.graspnet = _EmptyGraspnet()
    # Provide sparse tall bottle cloud so geometric top-down grasps aren't feasible;
    # record all side-grasp IK approach azimuths.
    zs = np.linspace(0.75, 0.95, 6)
    xs = np.linspace(0.88, 0.92, 3)
    bpts = np.array([[x, 0.18 + (0.02 if i % 2 else -0.02), z] for i, (x, z) in enumerate((x, z) for x in xs for z in zs)])
    rt.scene_pts_base = bpts.copy()
    rt.T_base_cam_cv = np.eye(4, dtype=np.float64)
    bottle = TrackedObj(
        id=1, label="bottle", score=0.9,
        center=bottle_pos, size=np.array([0.05, 0.05, 0.20]),
        top_z=0.95, bottom_z=0.75, pts_base=bpts,
        mask=np.zeros((4, 4), dtype=bool), box_xyxy=(0, 0, 2, 2),
    )
    rt.objects = {1: bottle}
    seen_az_deg: list[float] = []
    def _ik_fail_top_record_side(chains, **_kw):
        res = []
        for ch in chains:
            T_g = np.asarray(ch[1], dtype=np.float64)
            z_ax = T_g[:3, 2]
            if z_ax[2] > -0.85:  # side grasp candidate
                seen_az_deg.append(math.degrees(math.atan2(float(z_ax[1]), float(z_ax[0]))))
            res.append([{"reachable": False, "manipulability": 0.0, "joint_margin": 0.0} for _ in ch])
        return {"results": res}
    port.ik_check = _ik_fail_top_record_side
    rt.pick(1, arm="left")
    assert len(seen_az_deg) >= 3
    assert (max(seen_az_deg) - min(seen_az_deg)) >= 40.0  # -25..+25 deg azimuth spread survived NMS


def test_wrist_refine_side_preserves_z_and_centers_laterally():
    from steward.ego.graspnet_runtime import TrackedObj

    T_l = np.eye(4, dtype=np.float64)
    T_l[:3, :3] = _tool_down()
    T_l[:3, 3] = [0.38, 0.20, 0.84]
    T_r = T_l.copy()
    T_r[:3, 3] = [0.38, -0.20, 0.84]
    arm_state = {
        "left": {"tcp": T_l.copy(), "closed": False, "gap": 0.08},
        "right": {"tcp": T_r.copy(), "closed": False, "gap": 0.08},
    }
    rt, _port, _cmds = _make_bimanual_mock(arm_state)
    rt.enable_dual_view = True
    cap_calls = 0

    def _cap_side(_cam):
        nonlocal cap_calls
        cap_calls += 1
        # Synthetic forward-looking wrist camera at [0.35, 0.20, 0.84] seeing a vertical
        # cylinder centered at [0.55, 0.215, 0.84] (shifted +15mm in Y relative to T_side).
        h, w = 64, 64
        fovy = 50.0
        fy = (0.5 * h) / math.tan(math.radians(0.5 * fovy))
        fx = fy
        cx, cy = 0.5 * w, 0.5 * h
        R_wc = np.array([[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]], dtype=np.float64)
        p_cam = np.array([0.35, 0.20, 0.84], dtype=np.float64)
        T_wc = np.eye(4, dtype=np.float64)
        T_wc[:3, :3] = R_wc
        T_wc[:3, 3] = p_cam
        d = np.full((h, w), 0.90, dtype=np.float64)
        cyl_x, cyl_y, cyl_r = 0.55, 0.215, 0.025
        for v in range(h):
            for u in range(w):
                dc = np.array([(u - cx) / fx, (v - cy) / fy, 1.0], dtype=np.float64)
                dw = R_wc @ dc
                a = dw[0] ** 2 + dw[1] ** 2
                ox, oy = p_cam[0] - cyl_x, p_cam[1] - cyl_y
                b = 2.0 * (ox * dw[0] + oy * dw[1])
                c = ox ** 2 + oy ** 2 - cyl_r ** 2
                disc = b * b - 4.0 * a * c
                if a > 1e-9 and disc >= 0.0:
                    t = (-b - math.sqrt(disc)) / (2.0 * a)
                    pz = p_cam[2] + t * dw[2]
                    if t > 0.05 and 0.74 <= pz <= 0.94:
                        d[v, u] = t
        return {"depth": d, "fovy": fovy, "T_base_cam_cv": T_wc, "header": _port.proprioception()}

    rt.capture_raw = _cap_side
    obj = TrackedObj(
        id=1, label="bottle", score=0.9,
        center=np.array([0.55, 0.20, 0.84]), size=np.array([0.05, 0.05, 0.20]),
        top_z=0.94, bottom_z=0.74, pts_base=np.array([[0.55, 0.20, 0.84]] * 10),
        mask=np.zeros((4, 4), dtype=bool), box_xyxy=(0, 0, 2, 2),
    )

    rad_p = math.radians(85.0)
    z_app = np.array([math.sin(rad_p), 0.0, -math.cos(rad_p)], dtype=np.float64)
    x_jaw = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    y_ax = np.cross(z_app, x_jaw)
    T_side = np.eye(4, dtype=np.float64)
    T_side[:3, :3] = np.column_stack([x_jaw, y_ax, z_app])
    T_side[:3, 3] = [0.55, 0.20, 0.84]
    T_ref, _cxy, delta_side = rt._refine_grasp_with_wrist(T_side, obj, False, 0.74)
    assert cap_calls == 1
    assert delta_side > 5.0
    assert T_ref[2, 3] == pytest.approx(T_side[2, 3], abs=1e-9)  # Z strictly untouched!
    assert (T_ref[1, 3] - T_side[1, 3]) == pytest.approx(0.015, abs=0.004)  # centered onto shifted cylinder

    # Top-down branch still runs normally
    T_top = np.eye(4, dtype=np.float64)
    T_top[:3, :3] = _tool_down()
    T_top[:3, 3] = [0.55, 0.20, 0.84]
    rt._refine_grasp_with_wrist(T_top, obj, False, 0.74)
    assert cap_calls == 2


def test_side_grasp_open_air_lifts_vertically_while_roofed_retracts():
    from steward.ego.graspnet_runtime import TrackedObj

    def _run_case(with_roof: bool) -> np.ndarray:
        T_l = np.eye(4, dtype=np.float64)
        T_l[:3, :3] = _tool_down()
        T_l[:3, 3] = [0.45, 0.25, 0.85]
        T_r = T_l.copy()
        T_r[:3, 3] = [0.45, -0.25, 0.85]
        arm_state = {
            "left": {"tcp": T_l.copy(), "closed": False, "gap": 0.08},
            "right": {"tcp": T_r.copy(), "closed": False, "gap": 0.08},
        }
        rt, port, _cmds = _make_bimanual_mock(arm_state)
        rt.enable_dual_view = False

        class _EmptyGraspnet:
            def propose(self, *_a, **_kw):
                return []

        rt.graspnet = _EmptyGraspnet()
        zs = np.linspace(0.75, 0.95, 6)
        xs = np.linspace(0.68, 0.72, 3)
        bpts = np.array([[x, 0.20 + (0.02 if i % 2 else -0.02), z] for i, (x, z) in enumerate((x, z) for x in xs for z in zs)])
        if with_roof:
            gx, gy = np.meshgrid(np.linspace(0.64, 0.76, 5), np.linspace(0.14, 0.26, 5))
            roof = np.column_stack([gx.ravel(), gy.ravel(), np.full(gx.size, 1.05)])
            rt.scene_pts_base = np.vstack([bpts, roof])
        else:
            rt.scene_pts_base = bpts.copy()
        rt.T_base_cam_cv = np.eye(4, dtype=np.float64)
        bottle = TrackedObj(
            id=1, label="bottle", score=0.9,
            center=np.array([0.70, 0.20, 0.85]), size=np.array([0.05, 0.05, 0.20]),
            top_z=0.95, bottom_z=0.75, pts_base=bpts,
            mask=np.zeros((4, 4), dtype=bool), box_xyxy=(0, 0, 2, 2),
        )
        rt.objects = {1: bottle}
        port.ik_check = lambda chains, **_kw: {
            "results": [
                [{"reachable": bool(np.asarray(ch[1], dtype=np.float64)[2, 2] > -0.50), "manipulability": 0.04, "joint_margin": 0.2} for _ in ch]
                for ch in chains
            ]
        }
        moves: list[np.ndarray] = []
        orig_move = port.move_tcp_6dof

        def _rec_move(T_goal, **kw):
            moves.append(np.asarray(T_goal, dtype=np.float64).copy())
            return orig_move(T_goal, **kw)

        port.move_tcp_6dof = _rec_move
        rt.port.set_gripper = lambda action, **_kw: (
            arm_state[rt.active_arm].__setitem__("gap", 0.048 if action == "close" else 0.08)
            or arm_state[rt.active_arm].__setitem__("closed", action == "close")
            or {"state": action, "gap_m": 0.048 if action == "close" else 0.08, "holding": action == "close"}
        )
        res = rt.pick(1, arm="left")
        assert res["ok"] is True
        return moves[-1][:3, 3] - moves[0][:3, 3]

    d_open = _run_case(with_roof=False)
    assert abs(float(d_open[0])) < 1e-4 and abs(float(d_open[1])) < 1e-4
    assert float(d_open[2]) >= 0.08

    d_roof = _run_case(with_roof=True)
    assert float(d_roof[0]) < -0.08


def test_tilted_pca_grasp_fallback_for_far_lying_object():
    from steward.ego.graspnet_runtime import TrackedObj

    T_l = np.eye(4, dtype=np.float64)
    T_l[:3, :3] = _tool_down()
    T_l[:3, 3] = [0.45, 0.25, 0.85]
    T_r = T_l.copy()
    T_r[:3, 3] = [0.45, -0.25, 0.85]
    arm_state = {
        "left": {"tcp": T_l.copy(), "closed": False, "gap": 0.08},
        "right": {"tcp": T_r.copy(), "closed": False, "gap": 0.08},
    }
    rt, port, _cmds = _make_bimanual_mock(arm_state)

    class _EmptyGraspnet:
        def propose(self, *_a, **_kw):
            return []

    rt.graspnet = _EmptyGraspnet()
    # Elongated lying bottle perpendicular to shoulder ray so w_perp > max_width_m (0.090)
    ys = np.linspace(-0.10, 0.10, 10)
    xs = np.linspace(0.86, 0.90, 3)
    bpts = np.array([[x, -0.18 + y, 0.76 + (0.02 if i % 2 else 0.0)] for i, (x, y) in enumerate((x, y) for x in xs for y in ys)])
    rt.scene_pts_base = bpts.copy()
    rt.T_base_cam_cv = np.eye(4, dtype=np.float64)
    bottle = TrackedObj(
        id=2, label="green bottle", score=0.9,
        center=np.array([0.88, -0.18, 0.77]), size=np.array([0.05, 0.20, 0.05]),
        top_z=0.79, bottom_z=0.75, pts_base=bpts,
        mask=np.zeros((4, 4), dtype=bool), box_xyxy=(0, 0, 2, 2),
        major_axis_xy=np.array([0.0, 1.0], dtype=np.float64), axis_yaw_deg=90.0, elongation=4.0,
    )
    rt.objects = {2: bottle}
    rt.port.set_gripper = lambda action, **_kw: (
        arm_state[rt.active_arm].__setitem__("gap", 0.048 if action == "close" else 0.08)
        or arm_state[rt.active_arm].__setitem__("closed", action == "close")
        or {"state": action, "gap_m": 0.048 if action == "close" else 0.08, "holding": action == "close"}
    )

    def _ik_only_tilted(chains, **_kw):
        res = []
        for ch in chains:
            T_g = np.asarray(ch[1], dtype=np.float64)
            ok = bool(T_g[2, 2] > -0.90)  # reject pure top-down; accept tilted approaches
            res.append([{"reachable": ok, "manipulability": 0.04, "joint_margin": 0.15} for _ in ch])
        return {"results": res}

    port.ik_check = _ik_only_tilted
    res = rt.pick(2, arm="right")
    assert res["ok"] is True
    assert res["stats"].get("tilted_grasp_fallback") is True
    assert "geometric_tilted" in res["message"]


def test_move_held_free_yaw_tilt_relaxation_and_rotated_size():
    from steward.ego.graspnet_runtime import TrackedObj

    T_l = np.eye(4, dtype=np.float64)
    T_l[:3, :3] = _tool_down()
    T_l[:3, 3] = [0.58, 0.0, 0.85]
    T_r = T_l.copy()
    T_r[:3, 3] = [0.58, -0.02, 0.85]
    arm_state = {
        "left": {"tcp": T_l.copy(), "closed": False, "gap": 0.08},
        "right": {"tcp": T_r.copy(), "closed": True, "gap": 0.025},
    }
    rt, port, _cmds = _make_bimanual_mock(arm_state)
    rt.use_arm("right")
    rt.held_id = 1
    rt.held_label = "microphone"
    rt.held_size = np.array([0.04, 0.20, 0.04], dtype=np.float64)
    rt.held_principal_axis_tcp = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    rt._save_arm_held()
    rt.scene_pts_base = np.array([[0.58, -0.02, 0.74]] * 12)

    # Reject straight-down poses at high Z (like ARX5 wrist limit), accept tilted >= 30 deg
    def _ik_tilt_only(chains, **_kw):
        res = []
        for ch in chains:
            T_c = np.asarray(ch[0], dtype=np.float64)
            ok = bool(T_c[2, 2] > -0.88)
            res.append([{"reachable": ok, "manipulability": 0.04, "joint_margin": 0.2} for _ in ch])
        return {"results": res}

    port.ik_check = _ik_tilt_only
    res = rt.move_held(dy_m=-0.20, dz_m=0.14, arm="right")
    assert res["ok"] is True
    assert arm_state["right"]["tcp"][2, 3] >= 0.96
    assert arm_state["right"]["tcp"][2, 2] > -0.88  # used wrist-tilt relaxation

    # Now explicitly orient upright -> held_reoriented=True, held_size rotates, and place() preserves R_place
    port.ik_check = lambda chains, **_kw: {
        "results": [[{"reachable": True, "manipulability": 0.05, "joint_margin": 0.2} for _ in ch] for ch in chains]
    }
    arm_state["right"]["tcp"][:3, :3] = _tool_down()
    rt.held_size = np.array([0.20, 0.04, 0.04], dtype=np.float64)
    res_up = rt.move_held(upright=True, arm="right")
    assert res_up["ok"] is True
    assert rt.held_reoriented is True
    assert float(rt.held_size[2]) > 0.15  # 20cm axis rotated into Z

    R_held = arm_state["right"]["tcp"][:3, :3].copy()
    dest_pts = np.array([[0.55, -0.20, 0.74], [0.59, -0.20, 0.74], [0.55, -0.16, 0.74], [0.59, -0.16, 0.74],
                         [0.57, -0.18, 0.74], [0.57, -0.18, 0.74]])
    rt.objects = {
        5: TrackedObj(
            id=5, label="pad", score=0.9,
            center=np.array([0.57, -0.18, 0.74]), size=np.array([0.08, 0.08, 0.01]),
            top_z=0.745, bottom_z=0.735, pts_base=dest_pts,
            mask=np.zeros((2, 2), dtype=bool), box_xyxy=(0, 0, 1, 1),
        )
    }
    placed_R: list[np.ndarray] = []
    def _ik_rec_place(chains, **_kw):
        if chains and chains[0]:
            placed_R.append(np.asarray(chains[0][1], dtype=np.float64)[:3, :3])
        return {"results": [[{"reachable": True, "manipulability": 0.05, "joint_margin": 0.2} for _ in ch] for ch in chains]}
    port.ik_check = _ik_rec_place
    res_pl = rt.place(5, mode="on", arm="right")
    assert res_pl["ok"] is True
    assert np.allclose(placed_R[0], R_held, atol=1e-4)  # NOT flattened back by level_approach_rotation
    assert rt.held_reoriented is False


def test_find_free_place_xy_avoids_occupied_center_and_keeps_empty_center():
    from steward.ego.graspnet_runtime import TrackedObj, _find_free_place_xy

    gx, gy = np.meshgrid(np.linspace(0.42, 0.70, 10), np.linspace(-0.18, 0.18, 12))
    tray_pts = np.column_stack([gx.ravel(), gy.ravel(), np.full(gx.size, 0.74)])
    # Add raised outer rims so old 70th-percentile logic would miss flat objects
    rim_mask = (np.abs(tray_pts[:, 0] - 0.56) > 0.12) | (np.abs(tray_pts[:, 1]) > 0.16)
    tray_pts[rim_mask, 2] = 0.765
    tray = TrackedObj(
        id=1, label="tray", score=0.95,
        center=np.array([0.56, 0.0, 0.745]), size=np.array([0.28, 0.36, 0.03]),
        top_z=0.765, bottom_z=0.735, pts_base=tray_pts,
        mask=np.zeros((4, 4), dtype=bool), box_xyxy=(0, 0, 2, 2),
    )
    tcp = np.array([0.40, -0.25, 0.90])

    # Empty tray -> dead center
    ox0, oy0, sh0 = _find_free_place_xy(tray, tray_pts, tcp, 0.08, "on")
    assert sh0 is False and abs(ox0 - 0.56) < 1e-6 and abs(oy0 - 0.0) < 1e-6

    # Flat burger (2.5cm above tray interior) + prior placement at center -> shifts cleanly to right arm's side (-Y)
    burger_pts = np.column_stack([
        np.random.default_rng(0).uniform(0.53, 0.59, 30),
        np.random.default_rng(1).uniform(-0.03, 0.03, 30),
        np.full(30, 0.765),
    ])
    scene = np.vstack([tray_pts, burger_pts])
    ox1, oy1, sh1 = _find_free_place_xy(
        tray, scene, tcp, 0.08, "on",
        occupied_xys=[np.array([0.56, 0.0])],
        prefer_side_y=-1.0,
    )
    assert sh1 is True
    assert math.hypot(ox1 - 0.56, oy1 - 0.0) >= 0.065
    assert oy1 < -0.02  # prefers right side (-Y)

    # Prior placement alone (even without scene points) triggers shifting
    ox2, oy2, sh2 = _find_free_place_xy(
        tray, np.zeros((0, 3)), tcp, 0.08, "on",
        occupied_xys=[np.array([0.56, 0.0])],
        prefer_side_y=1.0,
    )
    assert sh2 is True
    assert math.hypot(ox2 - 0.56, oy2 - 0.0) >= 0.065
    assert oy2 > 0.02  # prefers left side (+Y)


def test_place_records_dest_id_zero_and_dual_arm_move_inward_y():
    from steward.ego.graspnet_runtime import TrackedObj

    gx, gy = np.meshgrid(np.linspace(0.42, 0.70, 8), np.linspace(-0.18, 0.18, 10))
    tray_pts = np.column_stack([gx.ravel(), gy.ravel(), np.full(gx.size, 0.74)])
    tray = TrackedObj(
        id=0, label="tray", score=0.95,
        center=np.array([0.56, 0.0, 0.74]), size=np.array([0.28, 0.36, 0.02]),
        top_z=0.75, bottom_z=0.73, pts_base=tray_pts,
        mask=np.zeros((4, 4), dtype=bool), box_xyxy=(0, 0, 2, 2),
    )

    T_l = np.eye(4, dtype=np.float64)
    T_l[:3, :3] = _tool_down()
    T_l[:3, 3] = [0.85, 0.16, 0.88]
    T_r = T_l.copy()
    T_r[:3, 3] = [0.85, -0.16, 0.88]
    arm_state = {
        "left": {"tcp": T_l.copy(), "closed": True, "gap": 0.04},
        "right": {"tcp": T_r.copy(), "closed": True, "gap": 0.04},
    }
    rt, _port, _cmds = _make_bimanual_mock(arm_state)
    rt.objects = {0: tray}

    # First place on dest_id=0 must record [0.56, 0.0] in _placed_spots
    rt.held_id = 1
    rt.held_label = "burger"
    rt.held_size = np.array([0.08, 0.08, 0.05])
    rt._save_arm_held()
    res1 = rt.place(0, mode="on", arm="left")
    assert res1["ok"] is True
    assert 0 in rt._placed_spots and len(rt._placed_spots[0]) == 1

    # Second place on dest_id=0 must shift away from the recorded spot
    rt.use_arm("right")
    rt.held_id = 2
    rt.held_label = "fries"
    rt.held_size = np.array([0.08, 0.08, 0.08])
    rt._save_arm_held()
    res2 = rt.place(0, mode="on", arm="right")
    assert res2["ok"] is True and res2["free_spot_shifted"] is True

    # Reset arm poses and verify dual_arm_move inward_y_m converges symmetrically and clamps >= 0.04
    arm_state["left"]["tcp"][:3, 3] = [0.85, 0.16, 0.88]
    arm_state["right"]["tcp"][:3, 3] = [0.85, -0.16, 0.88]
    res_mv = rt.dual_arm_move(dx_m=-0.30, dz_m=0.10, inward_y_m=0.08)
    assert res_mv["ok"] is True
    assert res_mv["left_pos"][0] == pytest.approx(0.55, abs=1e-2)
    assert res_mv["right_pos"][0] == pytest.approx(0.55, abs=1e-2)
    assert res_mv["left_pos"][1] == pytest.approx(0.08, abs=1e-2)
    assert res_mv["right_pos"][1] == pytest.approx(-0.08, abs=1e-2)
    assert res_mv["left_pos"][2] == pytest.approx(0.98, abs=1e-2)

    # Excessive inward_y_m must clamp safely to y >= +0.04 / y <= -0.04
    res_clamp = rt.dual_arm_move(inward_y_m=0.50)
    assert res_clamp["ok"] is True
    assert res_clamp["left_pos"][1] >= 0.04 - 1e-4
    assert res_clamp["right_pos"][1] <= -0.04 + 1e-4


def test_patch_transforms3d_numpy2_handles_float32(monkeypatch):
    import sys
    import types
    import robotwin_ee_port as rtp

    def _strict_mat2euler(mat, axes="sxyz"):
        if np.asarray(mat).dtype != np.float64:
            raise ValueError("Unable to avoid copy while creating an array as requested.")
        return (0.0, 0.0, 0.0)

    fake_euler = types.SimpleNamespace(mat2euler=_strict_mat2euler)
    fake_pkg = types.SimpleNamespace(euler=fake_euler)
    monkeypatch.setitem(sys.modules, "transforms3d", fake_pkg)
    monkeypatch.setitem(sys.modules, "transforms3d.euler", fake_euler)

    rtp._patch_transforms3d_numpy2()
    assert fake_euler.mat2euler(np.eye(3, dtype=np.float32)) == (0.0, 0.0, 0.0)
    # Idempotent when called a second time
    first_fn = fake_euler.mat2euler
    rtp._patch_transforms3d_numpy2()
    assert fake_euler.mat2euler is first_fn


def test_aloha_urdf_pinch_floor_clamp_and_bimanual_roof_filter():
    from steward.ego.graspnet_planner import GraspCandidate, plan_6dof_grasps
    from steward.ego.graspnet_runtime import TrackedObj, _filter_robot_arm_points, _find_free_place_xy
    from steward.ego.specs import get_embodiment

    aloha = get_embodiment("robotwin_aloha_agilex")
    assert aloha.gripper.finger_z_max_m == pytest.approx(0.036)
    assert aloha.gripper.pinch_center_z_m == pytest.approx(0.016)
    assert aloha.gripper.finger_z_min_m == pytest.approx(-0.050)
    assert aloha.gripper.finger_y_half_m == pytest.approx(0.016)
    aloha_spec = aloha.to_planner_spec()

    # plan_6dof_grasps maps tabletop pinch (z=0.750) to fingertip-safe TCP >= 0.778 (0.740 + 0.036 + 0.002)
    T_pinch = np.eye(4)
    T_pinch[:3, :3] = np.diag([1.0, -1.0, -1.0])
    T_pinch[:3, 3] = [0.58, 0.0, 0.748]
    plans, _ = plan_6dof_grasps(
        [GraspCandidate(T_base_tcp=T_pinch, score=0.8, width_m=0.04, source="geometric_solid")],
        np.zeros((0, 3)),
        R_ref=T_pinch[:3, :3],
        floor_clamp_z=0.744,
        embodiment=aloha_spec,
    )
    assert len(plans) == 1
    assert float(plans[0].T_grasp[2, 3]) >= 0.740 + 0.036 + 0.002 - 1e-6

    # _filter_robot_arm_points removes parked/capture-time second arm cloud without removing tabletop objects
    rng = np.random.default_rng(7)
    table_pts = np.column_stack([rng.uniform(0.50, 0.65, 40), rng.uniform(-0.15, 0.15, 40), np.full(40, 0.76)])
    parked_r_pts = np.column_stack([rng.uniform(0.42, 0.50, 30), rng.uniform(-0.34, -0.26, 30), np.full(30, 0.94)])
    T_left = np.eye(4); T_left[:3, 3] = [0.55, 0.25, 0.80]
    T_right = np.eye(4); T_right[:3, 3] = [0.46, -0.30, 0.94]
    kept = _filter_robot_arm_points(
        np.vstack([table_pts, parked_r_pts]),
        T_left,
        aloha_spec,
        shoulder_y_m=0.30,
        extra_arms=[(T_right, -0.30, False)],
    )
    # All tabletop points remain; parked right-arm cluster at z=0.94 is stripped
    assert int(np.count_nonzero(kept[:, 2] < 0.80)) == 40
    assert int(np.count_nonzero(kept[:, 2] > 0.90)) == 0

    # _find_free_place_xy shifts drop point off an overhead basket crossbar in mode='into'
    bx, by = np.meshgrid(np.linspace(0.48, 0.68, 8), np.linspace(-0.10, 0.10, 8))
    basket_pts = np.column_stack([bx.ravel(), by.ravel(), np.full(bx.size, 0.74)])
    bar_pts = np.column_stack([np.full(30, 0.58), np.linspace(-0.08, 0.08, 30), np.full(30, 0.86)])
    basket = TrackedObj(
        id=0, label="basket", score=0.95,
        center=np.array([0.58, 0.0, 0.80]), size=np.array([0.20, 0.20, 0.14]),
        top_z=0.87, bottom_z=0.73, pts_base=basket_pts,
        mask=np.zeros((4, 4), dtype=bool), box_xyxy=(0, 0, 2, 2),
    )
    ox, oy, shifted = _find_free_place_xy(
        basket, np.vstack([basket_pts, bar_pts]), np.array([0.40, -0.25, 0.95]), 0.06, "into"
    )
    assert shifted is True
    assert abs(ox - 0.58) >= 0.03


def test_cooperative_pick_no_lift_dual_arm_2step_and_hinged_lid_flip():
    from steward.ego.graspnet_runtime import TrackedObj
    from steward.ego.specs import get_embodiment

    aloha = get_embodiment("robotwin_aloha_agilex").to_planner_spec()
    R_down = np.diag([1.0, -1.0, -1.0])
    arm_state = {
        "left": {"tcp": np.eye(4), "gap": 0.04, "closed": True},
        "right": {"tcp": np.eye(4), "gap": 0.04, "closed": True},
    }
    arm_state["left"]["tcp"][:3, :3] = R_down
    arm_state["left"]["tcp"][:3, 3] = [0.55, 0.18, 0.82]
    arm_state["right"]["tcp"][:3, :3] = R_down
    arm_state["right"]["tcp"][:3, 3] = [0.55, -0.18, 0.82]
    cmds = []

    class _CoopPort:
        _trajectory_mode = True
        def proprioception(self):
            return {
                "arms": {
                    k: {
                        "tcp_root": v["tcp"].copy(),
                        "finger_qpos": [v["gap"]],
                        "gripper_closed_cmd": bool(v["closed"]),
                    }
                    for k, v in arm_state.items()
                }
            }
        def tcp_pose(self, hdr=None):
            return arm_state[rt.active_arm]["tcp"].copy()
        def finger_gap(self, prop, *, mode="opening_sum", max_width_m=0.09, arm=None):
            return arm_state[arm or rt.active_arm]["gap"]
        def ik_check(self, chains, **kw):
            return {"results": [[{"reachable": True} for _ in ch] for ch in chains]}
        def command(self, cmd):
            cmds.append(cmd)
            if "arms" in cmd:
                for side, cd in cmd["arms"].items():
                    if "tcp" in cd:
                        arm_state[side]["tcp"] = np.asarray(cd["tcp"], dtype=np.float64)
            return {}
        def set_gripper(self, st, min_hold_gap_m=0.0):
            arm_state[rt.active_arm]["closed"] = (st == "close")
            arm_state[rt.active_arm]["gap"] = 0.025 if st == "close" else 0.09
            return {"gap_m": arm_state[rt.active_arm]["gap"]}
        def move_tcp_collision_free(self, T, *a, **kw):
            cmds.append({"cf": np.asarray(T).copy()})
            arm_state[rt.active_arm]["tcp"] = np.asarray(T, dtype=np.float64).copy()
            return True
        def move_tcp_6dof(self, T, *a, **kw):
            cmds.append({"m6": np.asarray(T).copy()})
            arm_state[rt.active_arm]["tcp"] = np.asarray(T, dtype=np.float64).copy()
            return True, {}
        def step(self, seconds=0.05):
            return seconds

    class _StubCGN:
        def propose(self, *a, **kw):
            return []

    rt = GraspNetRuntime(_CoopPort(), None, _StubCGN(), embodiment=aloha, enable_dual_view=False)
    rt.use_arm("left")
    # 1. Verify 2-step smooth vertical lift in dual_arm_move when dz_m > 0.08 and inward_y_m == 0
    res_mv = rt.dual_arm_move(dz_m=0.14)
    assert res_mv["ok"] is True
    dual_cmds = [c for c in cmds if isinstance(c, dict) and "arms" in c]
    assert len(dual_cmds) == 2
    assert dual_cmds[0]["arms"]["left"]["tcp"][2][3] == pytest.approx(0.89, abs=1e-3)
    assert dual_cmds[1]["arms"]["left"]["tcp"][2][3] == pytest.approx(0.96, abs=1e-3)

    # 2. Verify pick(..., lift=False) skips lift and holds cleanly in place
    rng = np.random.default_rng(3)
    handle_pts = np.column_stack([rng.uniform(0.56, 0.60, 25), rng.uniform(0.16, 0.20, 25), rng.uniform(0.80, 0.84, 25)])
    rt.scene_pts_base = handle_pts.copy()
    rt.objects = {
        0: TrackedObj(
            id=0, label="pot handle", score=0.9,
            center=np.array([0.58, 0.18, 0.82]), size=np.array([0.04, 0.04, 0.04]),
            top_z=0.84, bottom_z=0.80, pts_base=handle_pts,
            mask=np.zeros((4, 4), dtype=bool), box_xyxy=(0, 0, 2, 2),
        )
    }
    arm_state["left"]["closed"] = False
    arm_state["left"]["gap"] = 0.09
    res_pk = rt.pick(0, arm="left", lift=False)
    assert res_pk["ok"] is True
    assert rt.held_id == 0
    assert res_pk["attempts"][0]["holding"] is True

    # 3. Verify open_articulated triggers hinged_lid_flip on flat tabletop laptop (and skips tall drawer)
    rt.held_id = None
    rt._save_arm_held()
    arm_state["left"]["closed"] = False
    arm_state["left"]["gap"] = 0.09
    arm_state["right"]["closed"] = False
    arm_state["right"]["gap"] = 0.09
    lx, ly = np.meshgrid(np.linspace(0.50, 0.72, 8), np.linspace(-0.14, 0.14, 8))
    laptop_pts = np.column_stack([lx.ravel(), ly.ravel(), np.full(lx.size, 0.76)])
    rt.scene_pts_base = laptop_pts.copy()
    rt.objects = {
        1: TrackedObj(
            id=1, label="laptop", score=0.95,
            center=np.array([0.61, 0.0, 0.75]), size=np.array([0.22, 0.28, 0.03]),
            top_z=0.765, bottom_z=0.735, pts_base=laptop_pts,
            mask=np.zeros((4, 4), dtype=bool), box_xyxy=(0, 0, 2, 2),
        )
    }
    cmds.clear()
    res_lid = rt.open_articulated(1, arm="left")
    assert res_lid["mode"] == "hinged_lid_flip"
    m6_zs = [float(c["m6"][2, 3]) for c in cmds if isinstance(c, dict) and "m6" in c]
    assert len(m6_zs) >= 4 and max(m6_zs) > min(m6_zs) + 0.08

    # Tall drawer must NOT trigger hinged_lid_flip
    dx, dy = np.meshgrid(np.linspace(0.50, 0.70, 6), np.linspace(-0.12, 0.12, 6))
    drawer_pts = np.column_stack([dx.ravel(), dy.ravel(), np.full(dx.size, 0.90)])
    drawer = TrackedObj(
        id=2, label="drawer", score=0.95,
        center=np.array([0.60, 0.0, 0.84]), size=np.array([0.20, 0.24, 0.18]),
        top_z=0.93, bottom_z=0.75, pts_base=drawer_pts,
        mask=np.zeros((4, 4), dtype=bool), box_xyxy=(0, 0, 2, 2),
    )
    assert rt._try_flip_horizontal_hinged_lid(drawer, drawer_pts, np.zeros((0, 3)), 2) is None


def test_cgn_unchained_analytic_floor_rigid_body_place_and_dual_pullback():
    from steward.ego.graspnet_planner import GraspCandidate, plan_6dof_grasps
    from steward.ego.graspnet_runtime import TrackedObj
    from steward.ego.specs import get_embodiment

    aloha = get_embodiment("robotwin_aloha_agilex").to_planner_spec()

    # 1. CGN 65-deg oblique grasp beats lower-scoring geometric vertical grasp; analytic support_z rejects sub-table tips
    rad = math.radians(65.0)
    z_obl = np.array([math.sin(rad), 0.0, -math.cos(rad)])
    x_obl = np.array([0.0, 1.0, 0.0])
    y_obl = np.cross(z_obl, x_obl)
    T_cgn_ok = np.eye(4)
    T_cgn_ok[:3, :3] = np.column_stack([x_obl, y_obl, z_obl])
    T_cgn_ok[:3, 3] = [0.58, 0.0, 0.80]
    T_cgn_sub = np.eye(4)
    T_cgn_sub[:3, :3] = np.diag([1.0, -1.0, -1.0])
    T_cgn_sub[:3, 3] = [0.58, 0.0, 0.72]  # fingertips slam into table at 0.74
    T_geo_low = np.eye(4)
    T_geo_low[:3, :3] = np.diag([1.0, -1.0, -1.0])
    T_geo_low[:3, 3] = [0.58, 0.0, 0.82]

    plans, _ = plan_6dof_grasps(
        [
            GraspCandidate(T_base_tcp=T_cgn_ok, score=0.78, width_m=0.04, source="cgn"),
            GraspCandidate(T_base_tcp=T_cgn_sub, score=0.95, width_m=0.04, source="cgn"),
            GraspCandidate(T_base_tcp=T_geo_low, score=0.50, width_m=0.04, source="geometric_solid"),
        ],
        np.zeros((0, 3)),
        R_ref=np.diag([1.0, -1.0, -1.0]),
        support_z=0.74,
        max_cgn_tilt_deg=88.0,
        embodiment=aloha,
    )
    assert len(plans) >= 1
    assert plans[0].meta["source"] == "cgn"
    assert float(plans[0].T_grasp[2, 3]) >= 0.79  # sub-table T_cgn_sub rejected analytically

    # 2. Pure rigid-body place() preserves 70-deg side-grasp tilt and lands rotated bottom at dest.top_z + 0.008
    rad70 = math.radians(70.0)
    z70 = np.array([math.sin(rad70), 0.0, -math.cos(rad70)])
    x70 = np.array([0.0, 1.0, 0.0])
    y70 = np.cross(z70, x70)
    T_held = np.eye(4)
    T_held[:3, :3] = np.column_stack([x70, y70, z70])
    T_held[:3, 3] = [0.55, 0.15, 0.90]
    placed_cmds = []

    class _RBPort:
        _trajectory_mode = True
        def __init__(self):
            self.arm = {
                "left": {"tcp": T_held.copy(), "closed": True, "gap": 0.035},
                "right": {"tcp": np.eye(4), "closed": False, "gap": 0.09},
            }
            self.arm["right"]["tcp"][:3, 3] = [0.45, -0.25, 0.92]
        def proprioception(self):
            return {
                "arms": {
                    k: {"tcp_root": v["tcp"].copy(), "finger_qpos": [v["gap"]], "gripper_closed_cmd": v["closed"]}
                    for k, v in self.arm.items()
                }
            }
        def tcp_pose(self, hdr=None):
            return self.arm[rt.active_arm]["tcp"].copy()
        def finger_gap(self, prop, *, mode="opening_sum", max_width_m=0.09, arm=None):
            return self.arm[arm or rt.active_arm]["gap"]
        def ik_check(self, chains, arm=None, **kw):
            # Force pullback test on dual_arm_move when left TCP tries straight up at x>=0.58, z>=0.98
            out = []
            for ch in chains:
                ok_all = []
                for p in ch:
                    pm = np.asarray(p, dtype=np.float64)
                    reachable = not (pm[0, 3] >= 0.57 and pm[2, 3] >= 0.98)
                    ok_all.append({"reachable": reachable})
                out.append(ok_all)
            return {"results": out}
        def command(self, cmd):
            if "arms" in cmd:
                for side, cd in cmd["arms"].items():
                    if "tcp" in cd:
                        self.arm[side]["tcp"] = np.asarray(cd["tcp"], dtype=np.float64)
            return {}
        def set_gripper(self, st, min_hold_gap_m=0.0):
            self.arm[rt.active_arm]["closed"] = (st == "close")
            self.arm[rt.active_arm]["gap"] = 0.035 if st == "close" else 0.09
            return {"gap_m": self.arm[rt.active_arm]["gap"]}
        def move_tcp_collision_free(self, T, *a, **kw):
            self.arm[rt.active_arm]["tcp"] = np.asarray(T, dtype=np.float64).copy()
            return True
        def move_tcp_6dof(self, T, *a, **kw):
            placed_cmds.append(np.asarray(T, dtype=np.float64).copy())
            self.arm[rt.active_arm]["tcp"] = np.asarray(T, dtype=np.float64).copy()
            return True, {}
        def step(self, seconds=0.05):
            return seconds

    port_rb = _RBPort()
    rt = GraspNetRuntime(port_rb, None, None, embodiment=aloha, enable_dual_view=False)
    rt.use_arm("left")
    # Bottle extending 0.06m below TCP in world frame at T_held
    pts_w = np.array([[0.55, 0.15, 0.90 + dz] for dz in np.linspace(-0.06, 0.06, 12)], dtype=np.float64)
    rt.held_id = 1
    rt.held_label = "bottle"
    rt.held_size = np.array([0.05, 0.05, 0.12])
    rt.held_obj_offset_tcp = np.zeros(3)
    rt.held_pts_tcp = (pts_w - T_held[:3, 3]) @ T_held[:3, :3]
    rt._save_arm_held()
    rt.objects = {
        0: TrackedObj(
            id=0, label="pad", score=0.95,
            center=np.array([0.55, 0.0, 0.745]), size=np.array([0.14, 0.14, 0.01]),
            top_z=0.750, bottom_z=0.740,
            pts_base=np.array([[0.55, 0.0, 0.75]] * 10),
            mask=np.zeros((4, 4), dtype=bool), box_xyxy=(0, 0, 2, 2),
        )
    }
    res_pl = rt.place(0, mode="on", arm="left")
    assert res_pl["ok"] is True
    assert res_pl["horizontal_insert"] is False
    T_drop = placed_cmds[0]
    # 70-deg tilt preserved (z[2] = -cos(70°) ≈ -0.342, NOT forced to -cos(40°) ≈ -0.766!)
    assert abs(float(T_drop[2, 2]) - (-math.cos(rad70))) < 0.05
    # Bottom lands at dest.top_z + 0.008 + 0.06 = 0.818
    assert float(T_drop[2, 3]) == pytest.approx(0.750 + 0.008 + 0.06, abs=0.005)

    # 3. dual_arm_move pulls back along -X when straight-up lift at extended X fails IK
    port_rb.arm["left"]["tcp"][:3, 3] = [0.60, 0.15, 0.88]
    port_rb.arm["right"]["tcp"][:3, 3] = [0.60, -0.15, 0.88]
    res_du = rt.dual_arm_move(dz_m=0.14)
    assert res_du["ok"] is True
    assert res_du["left_pos"][0] < 0.57
    assert res_du["left_pos"][2] >= 1.00









