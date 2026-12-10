"""Unit + mock-HTTP integration tests for Arm C (UniversalEgoRuntime)."""

from __future__ import annotations

import base64
import copy
import io
import json
import math
import os
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import numpy as np
import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from steward.ego.universal_runtime import UniversalEgoRuntime, DirectRobotLink, _build_body_spec, _is_valid_vlm_annotation
from steward.ego.segmenter import Sam3Client, Segmenter, SegmenterConfig
from steward.math3d import matrix_from_quat, pose_compose, pose_inverse, wrap_angle
from steward.net import call
from steward.perception_services import Endpoint, Service


# ---------------------------------------------------------------------------
# Helpers: synthetic pin-hole rendering + mock HTTP Robot Port & SAM 3 servers
# ---------------------------------------------------------------------------
def _encode_mask_b64(mask: np.ndarray) -> str:
    buf = io.BytesIO()
    Image.fromarray((mask.astype(np.uint8) * 255)).save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _encode_jpeg_b64(rgb: np.ndarray) -> str:
    buf = io.BytesIO()
    Image.fromarray(rgb.astype(np.uint8)).save(buf, format="JPEG")
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def _box_points_grid(centre: tuple[float, float, float], size: tuple[float, float, float],
                     *, hollow_interior_z: float | None = None, step: float = 0.003) -> tuple[np.ndarray, np.ndarray]:
    """Generate a dense surface point cloud of a 3D box (or hollow bin) in Steward map frame."""
    cx, cy, cz = centre
    sx, sy, sz = size
    xs = np.arange(cx - sx / 2.0, cx + sx / 2.0 + 1e-6, step)
    ys = np.arange(cy - sy / 2.0, cy + sy / 2.0 + 1e-6, step)
    gx, gy = np.meshgrid(xs, ys)
    gx, gy = gx.ravel(), gy.ravel()
    if hollow_interior_z is not None:
        inner = (np.abs(gx - cx) <= 0.35 * sx) & (np.abs(gy - cy) <= 0.35 * sy)
        gz = np.where(inner, hollow_interior_z, cz + sz / 2.0)
    else:
        gz = np.full_like(gx, cz + sz / 2.0)
    pts = np.stack([gx, gy, gz], axis=1)
    zs = np.arange(cz - sz / 2.0, cz + sz / 2.0 + 1e-6, step)
    for dx in (-sx / 2.0, sx / 2.0):
        yy, zz = np.meshgrid(ys, zs)
        pts = np.vstack([pts, np.stack([np.full(yy.size, cx + dx), yy.ravel(), zz.ravel()], axis=1)])
    for dy in (-sy / 2.0, sy / 2.0):
        xx, zz = np.meshgrid(xs, zs)
        pts = np.vstack([pts, np.stack([xx.ravel(), np.full(xx.size, cy + dy), zz.ravel()], axis=1)])
    return pts, pts[:, :3]


def _render_objects_rgbd(
    cam_pose: dict,
    width: int,
    height: int,
    fovy_deg: float,
    scene_objs: list[dict],
) -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray]]:
    """Project synthetic 3D boxes into an OpenCV-style Steward camera (+x fwd, +y left, +z up)."""
    rgb = np.full((height, width, 3), 210, dtype=np.uint8)
    depth = np.full((height, width), 12.0, dtype=np.float32)
    owner = np.full((height, width), -1, dtype=np.int32)
    f = (height / 2.0) / math.tan(math.radians(fovy_deg) / 2.0)
    cx, cy = (width - 1) / 2.0, (height - 1) / 2.0
    rot = matrix_from_quat(cam_pose["q"])
    origin = np.asarray(cam_pose["p"], float)

    for obj_idx, obj in enumerate(scene_objs):
        pts, _ = _box_points_grid(
            obj["center"], obj["size"], hollow_interior_z=obj.get("interior_z"), step=0.0025
        )
        local = (pts - origin) @ rot
        fwd = local[:, 0]
        ok = fwd > 0.1
        if not ok.any():
            continue
        local = local[ok]
        fwd = local[:, 0]
        u = np.rint(cx - local[:, 1] * f / fwd).astype(int)
        v = np.rint(cy - local[:, 2] * f / fwd).astype(int)
        inb = (u >= 0) & (u < width) & (v >= 0) & (v < height)
        u, v, fwd = u[inb], v[inb], fwd[inb]
        col = np.asarray(obj["rgb"], dtype=np.uint8)
        for ui, vi, di in zip(u, v, fwd):
            if di <= depth[vi, ui]:
                depth[vi, ui] = di
                rgb[vi, ui] = col
                owner[vi, ui] = obj_idx
    masks = {obj["mask_key"]: (owner == idx) for idx, obj in enumerate(scene_objs)}
    return rgb, depth, masks


class _MockSam3Server:
    def __init__(self, masks_provider, *, fail_status: int | None = None):
        self.masks_provider = masks_provider
        self.fail_status = fail_status
        self.requests: list[dict] = []
        self.httpd: HTTPServer | None = None
        self.thread: threading.Thread | None = None
        self.url = ""

    def start(self) -> str:
        parent = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_POST(self):
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(length)
                # Extract options JSON part from multipart body
                text = raw.decode("latin1")
                marker = 'name="options"\r\n\r\n'
                idx = text.find(marker)
                assert idx >= 0
                end = text.find("\r\n--", idx + len(marker))
                opts = json.loads(text[idx + len(marker):end])
                prompts = [p["text"] for p in opts["prompts"]]
                # Decode PNG from multipart
                fmarker = 'name="file"; filename="frame.png"\r\nContent-Type: image/png\r\n\r\n'
                fidx = raw.find(fmarker.encode())
                fend = raw.find(b"\r\n--", fidx + len(fmarker))
                png_bytes = raw[fidx + len(fmarker):fend]
                img = Image.open(io.BytesIO(png_bytes)).convert("RGB")
                rgb = np.asarray(img)
                parent.requests.append({
                    "prompts": prompts,
                    "threshold": opts["threshold"],
                    "size": (int(rgb.shape[0]), int(rgb.shape[1])),
                })

                if parent.fail_status is not None:
                    err = json.dumps({"detail": "OutOfMemoryError: NPU out of memory"}).encode()
                    self.send_response(parent.fail_status)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(err)))
                    self.end_headers()
                    self.wfile.write(err)
                    return

                avail = parent.masks_provider(rgb)
                results = []
                for p in prompts:
                    if p in avail:
                        score, mask = avail[p]
                        results.append({
                            "prompt": {"text": p},
                            "scores": [float(score)],
                            "masks": [_encode_mask_b64(mask)],
                        })
                payload = json.dumps({"results": results}).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

        self.httpd = HTTPServer(("127.0.0.1", 0), Handler)
        port = self.httpd.server_address[1]
        self.url = f"http://127.0.0.1:{port}"
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)
        self.thread.start()
        return self.url

    def stop(self):
        if self.httpd:
            self.httpd.shutdown()
            self.httpd.server_close()


class _MockRobotPort:
    def __init__(
        self,
        body: str,
        cameras: list[tuple[str, int, int, float]],
        scene_objs: list[dict],
        *,
        identity_extra: dict | None = None,
        contact_stall_lift: float | None = None,
        close_holds_near: tuple[float, float, float] | None = None,
        close_holds_predicate=None,
        holding_always: bool | None = None,
        serve_cameras_routes: bool = True,
        proprio_has_odom: bool = True,
        odom_max_x: float | None = None,
    ):
        self.body = body
        self.cameras = cameras
        self.scene_objs = scene_objs
        self.identity = {"robotId": "robot-1", "embodiment": body, **(identity_extra or {})}
        self.spec, self.robot_model = _build_body_spec(body, self.identity)
        self.odometry = {"x": 0.0, "y": 0.0, "yaw": 0.0}
        self.joints = {
            "lift": self.spec.home_lift,
            "reach": self.spec.home_reach,
            "wrist_yaw": 0.0,
            "wrist_roll": 0.0,
            "wrist_pitch": 0.0,
        }
        self.target_joints = dict(self.joints)
        self.target_odom = dict(self.odometry)
        self.gripper_closed = False
        self.holding = False
        self.holding_always = holding_always
        self.close_holds_near = close_holds_near
        self.close_holds_predicate = close_holds_predicate
        self.contact_stall_lift = contact_stall_lift
        self.serve_cameras_routes = serve_cameras_routes
        self.proprio_has_odom = proprio_has_odom
        self.odom_max_x = odom_max_x
        self.t = 0.0
        self.clock_waits = 0
        self.commands: list[dict] = []
        self.httpd: HTTPServer | None = None
        self.thread: threading.Thread | None = None
        self.url = ""

    def _cam_pose(self, cam_id: str) -> dict:
        # Compute map-frame pose of camera using UniversalEgoRuntime kinematics
        dummy = UniversalEgoRuntime.__new__(UniversalEgoRuntime)
        dummy.estimator = type("_Est", (), {"robot_model": self.robot_model})()
        dummy._joint_tree = UniversalEgoRuntime._index_joint_tree(self.robot_model)
        dummy._cameras = UniversalEgoRuntime._index_cameras(self.robot_model)
        dummy._primary_camera = next(iter(dummy._cameras))
        dummy.odometry = self.odometry
        dummy.joints = self.joints
        return dummy._camera_pose(cam_id, joints=self.joints, odometry=self.odometry)

    def current_masks_for_rgb(self, rgb: np.ndarray) -> dict[str, tuple[float, np.ndarray]]:
        # Render exact masks from current camera(s) matching requested RGB size (or 2x upscaled 128px size)
        h, w = rgb.shape[:2]
        for cam_id, cw, ch, fovy in self.cameras:
            if (cw, ch) == (w, h) or (cw * 2, ch * 2) == (w, h):
                _, _, masks = _render_objects_rgbd(self._cam_pose(cam_id), w, h, fovy, self.scene_objs)
                out = {}
                for o in self.scene_objs:
                    m = masks[o["mask_key"]]
                    if m.sum() >= 8:
                        for prompt_name, score in o.get("sam_scores", {o["mask_key"]: 0.85}).items():
                            out[prompt_name] = (score, m)
                return out
        return {}

    def _tcp_pos(self) -> tuple[float, float, float]:
        yaw = self.odometry["yaw"]
        c, s = math.cos(yaw), math.sin(yaw)
        r = self.spec.tool_offset + self.joints["reach"]
        return (
            self.odometry["x"] + c * r - s * self.spec.lateral,
            self.odometry["y"] + s * r + c * self.spec.lateral,
            self.joints["lift"],
        )

    def _step_physics(self, dt: float) -> None:
        self.t += max(0.01, float(dt))
        for k in ("x", "y", "yaw"):
            cur, tgt = self.odometry[k], self.target_odom[k]
            step = 0.08 if k != "yaw" else 0.45
            diff = wrap_angle(tgt - cur) if k == "yaw" else (tgt - cur)
            nxt = tgt if abs(diff) <= step else (wrap_angle(cur + math.copysign(step, diff)) if k == "yaw" else cur + math.copysign(step, diff))
            if k == "x" and self.odom_max_x is not None:
                nxt = min(float(self.odom_max_x), nxt)
            self.odometry[k] = nxt

        for k in ("lift", "reach", "wrist_yaw", "wrist_roll", "wrist_pitch"):
            cur, tgt = self.joints[k], self.target_joints[k]
            diff = tgt - cur
            step = 0.025 if k in ("lift", "reach") else 0.4
            nxt = tgt if abs(diff) <= step else cur + math.copysign(step, diff)
            # Simulate physical contact floor if lowering below contact_stall_lift
            if k == "lift" and self.contact_stall_lift is not None and tgt < cur:
                nxt = max(float(self.contact_stall_lift), nxt)
            self.joints[k] = nxt

    def _sensor_header(self) -> dict:
        grip = {
            "state": "closed" if self.gripper_closed else "open",
            "holding": self.holding,
            "fingerQpos": [0.025, 0.025] if self.holding else ([0.0, 0.0] if self.gripper_closed else [0.04, 0.04]),
        }
        return {
            "stamp": round(self.t, 4),
            "episode": "test-ep",
            "odometry": {**self.odometry, "sigma": {"pos": 0.0, "yaw": 0.0}},
            "joints": dict(self.joints),
            "gripper": grip,
            "grippers": {self.spec.gripper_link: grip},
            "cameras": [{"id": cid, "intrinsics": {"width": w, "height": h, "fovy": fovy}}
                        for cid, w, h, fovy in self.cameras],
            "imaging": "rgbd",
            "masks": False,
        }

    def start(self) -> str:
        port_obj = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def _send_json(self, code: int, obj: dict):
                raw = json.dumps(obj).encode()
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def do_GET(self):
                parsed = urlparse(self.path)
                qs = parse_qs(parsed.query)
                if parsed.path == "/identity":
                    return self._send_json(200, port_obj.identity)
                if parsed.path == "/sensors":
                    return self._send_json(200, port_obj._sensor_header())
                if parsed.path == "/sensors/proprioception":
                    hdr = port_obj._sensor_header()
                    if not port_obj.proprio_has_odom:
                        hdr.pop("odometry", None)
                    return self._send_json(200, hdr)
                if parsed.path == "/sensors/rgbd":
                    cam = (qs.get("camera") or [port_obj.cameras[0][0]])[0]
                    cid, w, h, fovy = next(c for c in port_obj.cameras if c[0] == cam)
                    rgb, depth, _ = _render_objects_rgbd(port_obj._cam_pose(cid), w, h, fovy, port_obj.scene_objs)
                    mm = np.rint(depth * 1000.0)
                    depth_mm = np.where((mm > 0) & (mm <= 65535), mm, 0).astype(np.uint16)
                    header = port_obj._sensor_header()
                    header.pop("imaging", None)
                    buf = io.BytesIO()
                    np.savez_compressed(buf, camera=np.array(cid), rgb=rgb, depth=depth_mm,
                                        fovy=np.float32(fovy), header=np.array(json.dumps(header)))
                    data = buf.getvalue()
                    self.send_response(200)
                    self.send_header("Content-Type", "application/octet-stream")
                    self.send_header("Content-Length", str(len(data)))
                    self.end_headers()
                    self.wfile.write(data)
                    return
                if parsed.path in ("/sensors/cameras/calibration", "/sensors/cameras"):
                    if not port_obj.serve_cameras_routes:
                        return self._send_json(404, {"error": f"no route GET {parsed.path}"})
                if parsed.path in ("/sensors/cameras/calibration", "/sensors/kinematics", "/sensors/cameras"):
                    ref = "head_camera" if any(c[0] == "head_camera" for c in port_obj.cameras) else port_obj.cameras[0][0]
                    views = {}
                    ref_inv = np.eye(4)
                    for cid, w, h, fovy in port_obj.cameras:
                        f = (h / 2.0) / math.tan(math.radians(fovy) / 2.0)
                        K = [[f, 0.0, (w - 1) / 2.0], [0.0, f, (h - 1) / 2.0], [0.0, 0.0, 1.0]]
                        entry = {"width": w, "height": h, "K": K, "camera_to_reference": ref_inv.tolist()}
                        if parsed.path == "/sensors/cameras":
                            rgb, _, _ = _render_objects_rgbd(port_obj._cam_pose(cid), w, h, fovy, port_obj.scene_objs)
                            entry["image"] = _encode_jpeg_b64(rgb)
                        elif parsed.path == "/sensors/kinematics":
                            entry = {"camera_to_reference": ref_inv.tolist(), "width": w, "height": h}
                        views[cid] = entry
                    pkt = {
                        "stamp": round(port_obj.t, 4),
                        "reference_camera": ref,
                        "calibration_source": "rig_calibration",
                        "camera_axes": "opencv_x_right_y_down_z_forward",
                        "joint_encoders": {**port_obj.joints, **{"lift": port_obj.joints["lift"], "reach": port_obj.joints["reach"]}},
                        "views": views,
                    }
                    return self._send_json(200, pkt)
                if parsed.path == "/camera/rgb":
                    cam = (qs.get("camera") or [port_obj.cameras[0][0]])[0]
                    cid, w, h, fovy = next(c for c in port_obj.cameras if c[0] == cam)
                    rgb, _, _ = _render_objects_rgbd(port_obj._cam_pose(cid), w, h, fovy, port_obj.scene_objs)
                    buf = io.BytesIO()
                    Image.fromarray(rgb).save(buf, format="PNG")
                    data = buf.getvalue()
                    self.send_response(200)
                    self.send_header("Content-Type", "image/png")
                    self.send_header("Content-Length", str(len(data)))
                    self.end_headers()
                    self.wfile.write(data)
                    return
                self.send_error(404)

            def do_POST(self):
                length = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(length) or b"{}")
                if self.path == "/command":
                    port_obj.commands.append(dict(body))
                    if "base" in body:
                        bx, by, byaw = (float(v) for v in body["base"])
                        if port_obj.spec.fixed_base and math.hypot(bx, by) > 0.02:
                            return self._send_json(400, {"error": "fixed base cannot translate"})
                        port_obj.target_odom = {"x": bx, "y": by, "yaw": wrap_angle(byaw)}
                    for k in ("lift", "reach", "wrist_yaw", "wrist_roll", "wrist_pitch"):
                        if k in body:
                            port_obj.target_joints[k] = float(body[k])
                    if "gripper" in body:
                        g = body["gripper"]
                        closed = (next(iter(g.values())) if isinstance(g, dict) else g) == "close"
                        port_obj.gripper_closed = closed
                        if not closed:
                            port_obj.holding = False
                        else:
                            if port_obj.close_holds_predicate is not None:
                                port_obj.holding = bool(port_obj.close_holds_predicate(port_obj._tcp_pos(), port_obj.joints, port_obj.odometry))
                            elif port_obj.holding_always is not None:
                                port_obj.holding = bool(port_obj.holding_always)
                            elif port_obj.close_holds_near is not None:
                                tx, ty, tz = port_obj._tcp_pos()
                                cx, cy, cz = port_obj.close_holds_near
                                port_obj.holding = (math.hypot(tx - cx, ty - cy) <= 0.08 and abs(tz - cz) <= 0.08)
                            else:
                                port_obj.holding = True
                    return self._send_json(200, {"ok": True, "t": round(port_obj.t, 4)})
                if self.path == "/clock/wait":
                    port_obj.clock_waits += 1
                    until = body.get("until")
                    dt = 0.06 if until is None else max(0.01, float(until) - port_obj.t)
                    port_obj._step_physics(dt)
                    return self._send_json(200, {"t": round(port_obj.t, 4)})
                self.send_error(404)

        self.httpd = HTTPServer(("127.0.0.1", 0), Handler)
        port = self.httpd.server_address[1]
        self.url = f"http://127.0.0.1:{port}"
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)
        self.thread.start()
        return self.url

    def stop(self):
        if self.httpd:
            self.httpd.shutdown()
            self.httpd.server_close()


def _make_test_segmenter(sam_url: str, extra_vocab: dict[str, str] | None = None, crop_prompts: tuple[str, ...] = ()):
    vocab = {"table": "table", "box": "box", "cube": "cube", "bin": "bin", **(extra_vocab or {})}
    # Force >32 total prompts when extra_vocab is large so chunking is exercised
    cfg = SegmenterConfig(
        service="sam3",
        threshold=0.20,
        min_pixels=8,
        crop_prompts=crop_prompts,
        vocabulary=vocab,
    )
    svc = Service(
        name="sam3",
        title="Mock SAM3",
        kind="segmenter",
        urls=(sam_url,),
        docs="/docs",
        health="/health",
        timeout_s=10.0,
        endpoints={"segment": Endpoint("POST", "/api/segment")},
    )
    return Segmenter(cfg, Sam3Client(svc))


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------
def test_single_frame_promotion_sam3_chunking_and_dynamic_prompts(monkeypatch, tmp_path):
    monkeypatch.setenv("STEWARD_EGO_ENGINE", "universal")
    scene_objs = [
        {
            "mask_key": "mickey",
            "center": (0.42, 0.14, 0.25),
            "size": (0.07, 0.07, 0.10),
            "rgb": (210, 40, 40),
            "sam_scores": {"mickey": 0.81},
        },
        {
            "mask_key": "box",
            "center": (0.46, -0.14, 0.24),
            "size": (0.20, 0.20, 0.05),
            "interior_z": 0.220,
            "rgb": (50, 90, 210),
            "sam_scores": {"box": 0.88, "giftbox seen": 0.62, "giftbox": 0.62},
        },
        {
            "mask_key": "wand",
            "center": (0.40, 0.00, 0.23),
            "size": (0.10, 0.04, 0.04),
            "rgb": (235, 200, 40),
            "sam_scores": {"magic wand": 0.45},
        },
    ]
    port = _MockRobotPort("vlabench-franka", [("forward", 160, 160, 50.0)], scene_objs)
    sam = _MockSam3Server(port.current_masks_for_rgb)
    robot_url = port.start()
    sam_url = sam.start()
    try:
        # 42 prompts -> forces strict <=32 prompt batching
        many_vocab = {f"distractor_{i}": f"distractor_{i}" for i in range(38)}
        many_vocab["mickey"] = "mickey"
        many_vocab["box"] = "box"
        seg = _make_test_segmenter(sam_url, extra_vocab=many_vocab)

        had_mujoco = "mujoco" in sys.modules
        from steward.cli import _start_ego
        runtime, api = _start_ego(robot_url, 0, tmp_path / "ego", segmenter=seg, body="vlabench-franka")
        try:
            if not had_mujoco:
                assert "mujoco" not in sys.modules
            assert "steward.ego.estimator" not in sys.modules
            assert "steward.ego.esim" not in sys.modules
            assert "steward.ego.skills" not in sys.modules
            assert all(len(req["prompts"]) <= 32 for req in sam.requests)
            assert len(sam.requests) >= 2  # verified multi-chunk batching!

            ident = call("GET", f"{api.url}/ego/identity")
            assert ident["embodiment"] == "vlabench-franka"
            assert ident["fixedBase"] is True
            assert ident["prediction"] is True
            assert "pick" in ident["skills"] and "place" in ident["skills"]

            # 1-frame immediate promotion: BOTH mickey and box already promoted before extra calls!
            summary = call("GET", f"{api.url}/ego/summary")
            cats = {o["category"]: o for o in summary["objects"]}
            assert "mickey" in cats
            assert "box" in cats
            assert "graspable" in cats["mickey"]["affordances"]
            assert "container" in cats["box"]["affordances"]
            assert cats["box"]["interiorZM"] < cats["box"]["rimM"]

            # Query with alias/substring & near filter
            q_gift = call("GET", f"{api.url}/ego/query?category=giftbox")
            assert len(q_gift["objects"]) == 1 and q_gift["objects"][0]["category"] == "box"

            # Dynamic prompts via POST /ego/observe
            obs_dyn = call("POST", f"{api.url}/ego/observe", {"prompts": ["magic wand"]})
            assert any(v["category"] == "magic_wand" for v in obs_dyn["visible"])
            summary2 = call("GET", f"{api.url}/ego/summary")
            assert any(o["category"] == "magic_wand" for o in summary2["objects"])

            # Verify zero idle clock drift calls during perception/queries!
            assert port.clock_waits == 0
        finally:
            api.stop()
            runtime.stop()
    finally:
        port.stop()
        sam.stop()


def test_metaworld_base_pivot_envelope_cap_pick_and_contact_stop_place(monkeypatch, tmp_path):
    monkeypatch.setenv("STEWARD_EGO_ENGINE", "universal")
    # In MetaWorld Steward map frame (relative to pivot=[0, 0.7]):
    # cube sits at [0.10, -0.14, 0.03], blue bin at [-0.08, -0.02, 0.05] (interior at z=0.020, rim at z=0.075).
    cube_pos = (0.10, -0.14, 0.03)
    bin_pos = (-0.08, -0.02, 0.05)
    scene_objs = [
        {
            "mask_key": "green cube",
            "center": cube_pos,
            "size": (0.045, 0.045, 0.045),
            "rgb": (30, 180, 45),
            "sam_scores": {"green cube": 0.85, "cube": 0.85},
        },
        {
            "mask_key": "blue bin",
            "center": bin_pos,
            "size": (0.14, 0.14, 0.055),
            "interior_z": 0.020,
            "rgb": (35, 75, 220),
            "sam_scores": {"blue bin": 0.90, "bin": 0.90},
        },
    ]
    # Simulate a contact stall at lift=0.055 m while placing into the bin
    port = _MockRobotPort(
        "metaworld-sawyer",
        [("corner", 180, 180, 45.0)],
        scene_objs,
        close_holds_near=cube_pos,
        contact_stall_lift=None,
    )
    sam = _MockSam3Server(port.current_masks_for_rgb)
    robot_url = port.start()
    sam_url = sam.start()
    try:
        seg = _make_test_segmenter(sam_url, extra_vocab={"green cube": "cube", "blue bin": "bin"})
        from steward.cli import _start_ego
        runtime, api = _start_ego(robot_url, 0, tmp_path / "ego_mw", segmenter=seg, body="metaworld-sawyer")
        try:
            summary = call("GET", f"{api.url}/ego/summary")
            by_cat = {o["category"]: o for o in summary["objects"]}
            assert "cube" in by_cat and "bin" in by_cat
            cube_id, bin_id = by_cat["cube"]["id"], by_cat["bin"]["id"]
            # Backprojected cube position matches pivot-relative coordinates cleanly
            assert abs(by_cat["cube"]["position"][0] - cube_pos[0]) < 0.04
            assert abs(by_cat["cube"]["position"][1] - cube_pos[1]) < 0.04

            # Predict pick: must succeed with low risk and body-envelope-capped approach (< 0.44m, NEVER 0.85m!)
            rcpt_pick = call("POST", f"{api.url}/ego/predict", {"skill": "pick", "params": {"target": cube_id}})
            assert rcpt_pick["feasible"] is True
            assert rcpt_pick["risk"] <= 0.35
            assert rcpt_pick["withinRiskLimit"] is True
            assert rcpt_pick["expiresAt"] - rcpt_pick["createdAt"] >= 200.0
            assert rcpt_pick["plan"]["approachLift"] <= 0.43

            # Verify dsh-robot-safety receipt endpoint
            rcpt_get = call("GET", f"{api.url}/ego/receipt?id={rcpt_pick['id']}")
            assert rcpt_get["used"] is False and rcpt_get["expired"] is False

            # Run pick
            job1 = call("POST", f"{api.url}/skill/run", {"receipt": rcpt_pick["id"]})
            res1 = call("POST", f"{api.url}/skill/wait", {"job": job1["id"], "timeoutS": 30.0})
            assert res1["state"] == "succeeded", res1
            assert res1["postcondition"]["holding"] is True
            # No command exceeded metaworld-sawyer lift_max=0.44m
            assert all(c["lift"] <= 0.44 for c in port.commands if "lift" in c)

            # Now test contact-stop release on place into blue bin
            rcpt_place = call("POST", f"{api.url}/ego/predict", {"skill": "place", "params": {"on": bin_id}})
            assert rcpt_place["feasible"] is True
            assert rcpt_place["risk"] <= 0.35
            assert rcpt_place["plan"]["into"] is True
            assert rcpt_place["plan"]["approachLift"] <= 0.43
            target_sz = rcpt_place["plan"]["spot"][2]
            # Trigger physical stall 2.5 cm above target place Z to verify contact-stop release!
            port.contact_stall_lift = target_sz + 0.025

            job2 = call("POST", f"{api.url}/skill/run", {"receipt": rcpt_place["id"]})
            res2 = call("POST", f"{api.url}/skill/wait", {"job": job2["id"], "timeoutS": 30.0})
            assert res2["state"] == "succeeded", res2
            assert res2["postcondition"]["contactStop"] is True
            assert port.gripper_closed is False
            assert port.holding is False
        finally:
            api.stop()
            runtime.stop()
    finally:
        port.stop()
        sam.stop()


def test_refusal_safety_contract_and_dsh_schema_routes(monkeypatch, tmp_path):
    monkeypatch.setenv("STEWARD_EGO_ENGINE", "universal")
    scene_objs = [
        {
            "mask_key": "table",
            "center": (0.55, 0.0, 0.40),
            "size": (0.80, 1.00, 0.80),
            "rgb": (170, 130, 95),
            "sam_scores": {"table": 0.92},
        },
        {
            "mask_key": "far_mug",
            "center": (2.20, 0.0, 0.85),
            "size": (0.08, 0.08, 0.10),
            "rgb": (200, 45, 45),
            "sam_scores": {"mug": 0.85},
        },
        {
            "mask_key": "near_cup",
            "center": (0.52, 0.04, 0.84),
            "size": (0.07, 0.07, 0.08),
            "rgb": (40, 140, 220),
            "sam_scores": {"cup": 0.88},
        },
    ]
    # Mobile steward-bot port with head_camera to validate camera_calibration / gripper_pose / capture schema
    port = _MockRobotPort(
        "steward-bot",
        [("head_camera", 180, 135, 60.0), ("wide_camera", 160, 120, 100.0)],
        scene_objs,
        holding_always=True,
    )
    sam = _MockSam3Server(port.current_masks_for_rgb)
    robot_url = port.start()
    sam_url = sam.start()
    try:
        seg = _make_test_segmenter(sam_url, extra_vocab={"cup": "cup", "mug": "mug"})
        link = DirectRobotLink(robot_url)
        runtime = UniversalEgoRuntime(link, body="steward-bot", out_dir=tmp_path / "ego_bot", segmenter=seg)
        from steward.ego.server import ego_api
        runtime.start()
        api = ego_api(runtime, port=0, robot_identity=port.identity).start()
        try:
            # Fixed-base refusal check on a second fixed-base runtime
            spec_mw, _ = _build_body_spec("calvin-panda", None)
            rt_cv = UniversalEgoRuntime(link, body="calvin-panda", segmenter=seg)
            rt_cv.objects = copy.deepcopy(runtime.objects)
            summary_cv = rt_cv.summary()
            far_id = next(o["id"] for o in summary_cv["objects"] if o["category"] == "mug")
            bad_pick = rt_cv.predict("pick", {"target": far_id})
            assert bad_pick["feasible"] is False and bad_pick["risk"] >= 0.90
            bad_nav = rt_cv.predict("navigate", {"x": 1.0, "y": 0.0})
            assert bad_nav["feasible"] is False and bad_nav["risk"] >= 0.90

            # Unknown skill
            bad_sk = call("POST", f"{api.url}/ego/predict", {"skill": "teleport", "params": {}})
            assert bad_sk["feasible"] is False and bad_sk["risk"] >= 0.90

            # Receipt replay / infeasible execution rejection (HTTP 409)
            near_id = next(o["id"] for o in call("GET", f"{api.url}/ego/summary")["objects"] if o["category"] == "cup")
            ok_rcpt = call("POST", f"{api.url}/ego/predict", {"skill": "pick", "params": {"target": near_id}})
            assert ok_rcpt["feasible"] is True
            job = call("POST", f"{api.url}/skill/run", {"receipt": ok_rcpt["id"]})
            call("POST", f"{api.url}/skill/wait", {"job": job["id"], "timeoutS": 20.0})
            with pytest.raises(Exception):
                call("POST", f"{api.url}/skill/run", {"receipt": ok_rcpt["id"]})

            # Strict dsh-ego-runtime-client sensor packet contracts
            calib = call("GET", f"{api.url}/ego/cameras/calibration")
            assert calib["reference_camera"] == "head_camera"
            assert calib["calibration_source"] == "rig_calibration"
            assert calib["camera_axes"] == "opencv_x_right_y_down_z_forward"
            assert "head_camera" in calib["views"] and len(calib["views"]["head_camera"]["K"]) == 3

            gpose = call("GET", f"{api.url}/ego/gripper/pose")
            assert gpose["pose_source"] == "joint_encoders_and_robot_model"
            assert gpose["gripper_frame"] == "gripper"
            assert gpose["gripper_axes"] == "x_forward_y_left_z_up"
            assert "lift" in gpose["joint_positions"] and "reach" in gpose["joint_positions"]

            cap = call("POST", f"{api.url}/ego/cameras/capture", {})
            assert cap["stamp"] == cap["gripper_pose"]["stamp"]
            assert cap["views"]["head_camera"]["image"].startswith("data:image/jpeg;base64,")

            # Other Ego API routes compatibility checks
            cands = call("POST", f"{api.url}/ego/candidates", {"name": "cup"})
            assert len(cands["candidates"]) >= 1
            refl = call("POST", f"{api.url}/ego/reflect", {"tool": "ego_predict", "message": "not found", "name": "cup"})
            assert "cause" in refl
            insp = call("POST", f"{api.url}/ego/inspect", {"entity": near_id, "px": 8})
            assert insp["entity"] == near_id and len(insp["rows"]) == 8
            ann = call("POST", f"{api.url}/ego/annotate", {"entity": near_id, "label": "espresso_cup"})
            assert ann["category"] == "espresso_cup"
            call("POST", f"{api.url}/ego/plan", {"goal": "pick cup", "steps": [{"name": "pick", "status": "active"}]})
            assert call("GET", f"{api.url}/ego/plan")["plan"]["goal"] == "pick cup"
            ctrl = call("POST", f"{api.url}/ego/control", {"action": "acquire", "owner": "agent-1"})
            assert ctrl["owner"] == "agent-1"
            assert call("GET", f"{api.url}/ego/segmentation")["active"] is True
            assert call("GET", f"{api.url}/ego/localization")["enabled"] is False
            state_full = call("GET", f"{api.url}/ego/state")
            assert state_full["self"] == "e:self"

            # Explore + alert + forget + candidates dynamic prompt
            exp_job = call("POST", f"{api.url}/ego/explore", {"owner": "agent-1"})
            assert call("POST", f"{api.url}/skill/wait", {"job": exp_job["id"], "timeoutS": 20.0})["state"] == "succeeded"
            al = call("POST", f"{api.url}/ego/alert", {"message": "test alert", "source": "agent", "level": "warning"})
            assert len(call("GET", f"{api.url}/ego/alerts")["active"]) >= 1
            call("POST", f"{api.url}/ego/alerts/ack", {"id": al["id"]})
            assert len(call("GET", f"{api.url}/ego/alerts")["active"]) == 0
            # Release control, forget an unheld object, verify /ego/dropped
            call("POST", f"{api.url}/ego/control", {"action": "release", "owner": "agent-1"})
            tbl_id = next(o["id"] for o in call("GET", f"{api.url}/ego/summary")["objects"] if o["category"] == "table")
            call("POST", f"{api.url}/ego/forget", {"entity": tbl_id, "reason": "false detection test"})
            assert any(d["id"] == tbl_id for d in call("GET", f"{api.url}/ego/dropped")["dropped"])
        finally:
            api.stop()
            runtime.stop()
    finally:
        port.stop()
        sam.stop()


def test_calvin_stackable_pick_place_and_grid_arm_snapping(monkeypatch, tmp_path):
    monkeypatch.setenv("STEWARD_EGO_ENGINE", "universal")
    # Playtable sits near [0.18, 0.53, 0.05] in CALVIN's static camera FOV (10 deg)
    red_pos = (0.18, 0.48, 0.05)
    blue_pos = (0.18, 0.58, 0.05)
    scene_objs = [
        {
            "mask_key": "red block",
            "center": red_pos,
            "size": (0.05, 0.05, 0.05),
            "rgb": (210, 35, 35),
            "sam_scores": {"red block": 0.90},
        },
        {
            "mask_key": "blue block",
            "center": blue_pos,
            "size": (0.05, 0.05, 0.05),
            "rgb": (35, 65, 220),
            "sam_scores": {"blue block": 0.88},
        },
    ]
    port = _MockRobotPort("calvin-panda", [("static", 200, 200, 10.0)], scene_objs, holding_always=True)
    sam = _MockSam3Server(port.current_masks_for_rgb)
    robot_url = port.start()
    sam_url = sam.start()
    try:
        # Leave red block / blue block OUT of initial vocabulary to verify candidates dynamic SAM 3 query!
        seg = _make_test_segmenter(sam_url, extra_vocab={})
        from steward.cli import _start_ego
        runtime, api = _start_ego(robot_url, 0, tmp_path / "ego_cv", segmenter=seg, body="calvin-panda")
        try:
            assert call("GET", f"{api.url}/ego/summary")["objects"] == []
            c_red = call("POST", f"{api.url}/ego/candidates", {"name": "red block"})
            assert len(c_red["candidates"]) >= 1
            c_blue = call("POST", f"{api.url}/ego/candidates", {"name": "blue block"})
            assert len(c_blue["candidates"]) >= 1
            red_id = c_red["candidates"][0]["id"]
            blue_id = c_blue["candidates"][0]["id"]

            r_pick = call("POST", f"{api.url}/ego/predict", {"skill": "pick", "params": {"target": red_id}})
            assert r_pick["feasible"] is True
            j1 = call("POST", f"{api.url}/skill/run", {"receipt": r_pick["id"]})
            assert call("POST", f"{api.url}/skill/wait", {"job": j1["id"], "timeoutS": 20.0})["state"] == "succeeded"

            r_place = call("POST", f"{api.url}/ego/predict", {"skill": "place", "params": {"on": blue_id}})
            assert r_place["feasible"] is True and r_place["plan"]["into"] is False
            j2 = call("POST", f"{api.url}/skill/run", {"receipt": r_place["id"]})
            res2 = call("POST", f"{api.url}/skill/wait", {"job": j2["id"], "timeoutS": 20.0})
            assert res2["state"] == "succeeded"
            assert res2["postcondition"]["on"] == blue_id
        finally:
            api.stop()
            runtime.stop()
    finally:
        port.stop()
        sam.stop()


def test_universal_runtime_subprocess_has_zero_legacy_or_mujoco_imports():
    import subprocess

    env = dict(os.environ, PYTHONPATH=str(ROOT / "src"), STEWARD_EGO_ENGINE="universal", PYTHONDONTWRITEBYTECODE="1")
    code = (
        "import sys; "
        "from steward.ego import server; "
        "from steward.ego.universal_runtime import UniversalEgoRuntime, DirectRobotLink; "
        "from steward import cli; "
        "forbidden = ('mujoco', 'steward.ego.estimator', 'steward.ego.esim', 'steward.ego.skills', 'steward.ego.runtime'); "
        "loaded = [m for m in forbidden if m in sys.modules]; "
        "assert not loaded, f'unexpected modules loaded: {loaded}'"
    )
    subprocess.run([sys.executable, "-c", code], env=env, check=True)


def test_robocasa_mobile_navigate_open_close_press_and_stall(monkeypatch, tmp_path):
    monkeypatch.setenv("STEWARD_EGO_ENGINE", "universal")
    scene_objs = [
        {
            "mask_key": "drawer",
            "center": (1.40, 0.00, 0.85),
            "size": (0.45, 0.50, 0.16),
            "rgb": (150, 120, 90),
            "sam_scores": {"drawer": 0.90},
        },
        {
            "mask_key": "microwave",
            "center": (1.42, -0.55, 1.35),
            "size": (0.40, 0.50, 0.34),
            "rgb": (190, 195, 200),
            "sam_scores": {"microwave": 0.91},
        },
        {
            "mask_key": "start_button",
            "center": (1.22, 0.55, 1.30),
            "size": (0.04, 0.04, 0.04),
            "rgb": (40, 200, 70),
            "sam_scores": {"button": 0.88},
        },
    ]
    # Exact RoboCasa contract: /sensors/proprioception omits odometry, no /sensors/cameras route.
    port = _MockRobotPort(
        "robocasa-panda-omron",
        [("robot0_agentview_left", 256, 256, 60.0), ("robot0_agentview_right", 256, 256, 60.0)],
        scene_objs,
        holding_always=True,
        serve_cameras_routes=False,
        proprio_has_odom=False,
    )
    sam = _MockSam3Server(port.current_masks_for_rgb)
    robot_url = port.start()
    sam_url = sam.start()
    try:
        seg = _make_test_segmenter(
            sam_url,
            extra_vocab={"drawer": "drawer", "microwave": "microwave", "button": "button"},
        )
        from steward.cli import _start_ego
        runtime, api = _start_ego(robot_url, 0, tmp_path / "ego_rc", segmenter=seg, body="robocasa-panda-omron")
        try:
            ident = call("GET", f"{api.url}/ego/identity")
            assert ident.get("fixedBase", False) is False
            for req_sk in ("navigate", "open", "close", "pick", "place"):
                assert req_sk in ident["skills"]

            summary = call("GET", f"{api.url}/ego/summary")
            by_cat = {o["category"]: o for o in summary["objects"]}
            assert "drawer" in by_cat and "microwave" in by_cat and "button" in by_cat

            # 1) Navigate + open drawer (stand-off base drive + incremental 4 cm pulls)
            r_nav = call("POST", f"{api.url}/ego/predict", {"skill": "navigate", "params": {"x": 0.25, "y": 0.0, "yaw": 0.0}})
            assert r_nav["feasible"] is True
            j_nav = call("POST", f"{api.url}/skill/run", {"receipt": r_nav["id"]})
            assert call("POST", f"{api.url}/skill/wait", {"job": j_nav["id"], "timeoutS": 20.0})["state"] == "succeeded"
            assert abs(port.odometry["x"] - 0.25) < 0.03

            cmd_start = len(port.commands)
            r_open = call("POST", f"{api.url}/ego/predict", {"skill": "open", "params": {"target": by_cat["drawer"]["id"]}})
            assert r_open["feasible"] is True
            # Optimal stand-off (~0.55-0.65m from front face at ~1.18m => x ~ 0.55m)
            assert 0.45 <= r_open["plan"]["dock"][0] <= 0.72
            j_open = call("POST", f"{api.url}/skill/run", {"receipt": r_open["id"]})
            res_open = call("POST", f"{api.url}/skill/wait", {"job": j_open["id"], "timeoutS": 25.0})
            assert res_open["state"] == "succeeded"
            open_cmds = port.commands[cmd_start:]
            assert any("base" in c for c in open_cmds)
            # Incremental 4 cm pull steps produce monotonic decreasing reach commands
            reaches_open = [c["reach"] for c in open_cmds if "reach" in c]
            assert len(reaches_open) >= 6

            # 2) Close hinged microwave door WITHOUT requiring a grasp first (holding=False)!
            port.holding_always = False
            cmd_start = len(port.commands)
            r_close = call("POST", f"{api.url}/ego/predict", {"skill": "close", "params": {"target": by_cat["microwave"]["id"]}})
            assert r_close["feasible"] is True
            j_close = call("POST", f"{api.url}/skill/run", {"receipt": r_close["id"]})
            res_close = call("POST", f"{api.url}/skill/wait", {"job": j_close["id"], "timeoutS": 25.0})
            assert res_close["state"] == "succeeded"
            close_cmds = port.commands[cmd_start:]
            # Closed gripper poke posture BEFORE push (no grasp attempt needed!)
            assert close_cmds[0].get("gripper") == "close" or any(c.get("gripper") == "close" for c in close_cmds[:3])

            # 3) Press button (poke posture + forward wrist_pitch + press + >0.15m retract)
            cmd_start = len(port.commands)
            r_press = call("POST", f"{api.url}/ego/predict", {"skill": "press", "params": {"target": by_cat["button"]["id"]}})
            assert r_press["feasible"] is True
            j_press = call("POST", f"{api.url}/skill/run", {"receipt": r_press["id"]})
            res_press = call("POST", f"{api.url}/skill/wait", {"job": j_press["id"], "timeoutS": 25.0})
            assert res_press["state"] == "succeeded"
            press_cmds = port.commands[cmd_start:]
            assert any(c.get("wrist_pitch", 0.0) > 1.0 for c in press_cmds)
            reaches_press = [c["reach"] for c in press_cmds if "reach" in c]
            assert max(reaches_press) - reaches_press[-1] >= 0.15  # retracted > 0.15m

            # 4) Contact-safe stall when base encounters counter/obstacle
            port.odom_max_x = port.odometry["x"] + 0.05
            r_stall = call("POST", f"{api.url}/ego/predict", {"skill": "navigate", "params": {"x": port.odometry["x"] + 1.2, "y": 0.0}})
            assert r_stall["feasible"] is True
            j_stall = call("POST", f"{api.url}/skill/run", {"receipt": r_stall["id"]})
            res_stall = call("POST", f"{api.url}/skill/wait", {"job": j_stall["id"], "timeoutS": 20.0})
            assert res_stall["state"] == "failed" and "stalled" in res_stall["message"]
        finally:
            api.stop()
            runtime.stop()
    finally:
        port.stop()
        sam.stop()


def test_hollow_bowl_rim_grasp_and_128px_sam3_upscale(monkeypatch, tmp_path):
    monkeypatch.setenv("STEWARD_EGO_ENGINE", "universal")
    bowl_center = (0.58, 0.16, 0.022)
    plate_center = (0.62, -0.16, 0.010)
    scene_objs = [
        {
            "mask_key": "black bowl",
            "center": bowl_center,
            "size": (0.11, 0.11, 0.044),
            "interior_z": 0.004,
            "rgb": (25, 25, 28),
            "sam_scores": {"bowl": 0.90, "black bowl": 0.90},
        },
        {
            "mask_key": "plate",
            "center": plate_center,
            "size": (0.18, 0.18, 0.015),
            "rgb": (225, 225, 225),
            "sam_scores": {"plate": 0.90},
        },
    ]

    # Gripper ONLY holds if closing on the bowl's perimeter rim (NOT hollow center!) and yaw straddles rim!
    def _rim_only_hold(tcp, joints, odom):
        dist_c = math.hypot(tcp[0] - bowl_center[0], tcp[1] - bowl_center[1])
        return 0.032 <= dist_c <= 0.068 and 0.010 <= tcp[2] <= 0.042 and abs(joints.get("wrist_yaw", 0.0)) >= 0.4

    port = _MockRobotPort(
        "libero-mounted-panda",
        [("agentview", 128, 128, 45.0), ("robot0_eye_in_hand", 128, 128, 75.0)],
        scene_objs,
        close_holds_predicate=_rim_only_hold,
        serve_cameras_routes=False,
    )
    sam = _MockSam3Server(port.current_masks_for_rgb)
    robot_url = port.start()
    sam_url = sam.start()
    try:
        seg = _make_test_segmenter(sam_url, extra_vocab={"bowl": "bowl", "plate": "plate"})
        from steward.cli import _start_ego
        runtime, api = _start_ego(robot_url, 0, tmp_path / "ego_lb", segmenter=seg, body="libero-mounted-panda")
        try:
            # Verify 128x128 RGB was upscaled 2x -> (256, 256) when sent to SAM 3!
            assert any(req["size"] == (256, 256) for req in sam.requests)

            summary = call("GET", f"{api.url}/ego/summary")
            by_cat = {o["category"]: o for o in summary["objects"]}
            assert "bowl" in by_cat and "plate" in by_cat
            bowl_id, plate_id = by_cat["bowl"]["id"], by_cat["plate"]["id"]

            r_pick = call("POST", f"{api.url}/ego/predict", {"skill": "pick", "params": {"target": bowl_id}})
            assert r_pick["feasible"] is True
            assert r_pick["plan"]["rimGrasp"] is True
            gx, gy, gz = r_pick["plan"]["targetP"]
            # Grasp point MUST be on perimeter rim, NOT empty center!
            assert math.hypot(gx - bowl_center[0], gy - bowl_center[1]) >= 0.030
            assert abs(r_pick["plan"]["wristYaw"]) >= 0.4

            j1 = call("POST", f"{api.url}/skill/run", {"receipt": r_pick["id"]})
            res1 = call("POST", f"{api.url}/skill/wait", {"job": j1["id"], "timeoutS": 25.0})
            assert res1["state"] == "succeeded", res1
            assert res1["postcondition"]["holding"] is True
            assert res1["postcondition"]["rimGrasp"] is True

            # Verify bowl center offset is compensated cleanly when placing onto plate
            r_place = call("POST", f"{api.url}/ego/predict", {"skill": "place", "params": {"on": plate_id}})
            assert r_place["feasible"] is True
            j2 = call("POST", f"{api.url}/skill/run", {"receipt": r_place["id"]})
            res2 = call("POST", f"{api.url}/skill/wait", {"job": j2["id"], "timeoutS": 25.0})
            assert res2["state"] == "succeeded"
        finally:
            api.stop()
            runtime.stop()
    finally:
        port.stop()
        sam.stop()


def test_dsh_sensor_routes_and_schema_validation_without_head_camera(monkeypatch, tmp_path):
    monkeypatch.setenv("STEWARD_EGO_ENGINE", "universal")
    import re as _re

    def _assert_dsh_calibration(calib: dict) -> None:
        assert calib["reference_camera"] == "head_camera"
        assert calib["calibration_source"] == "rig_calibration"
        assert calib["camera_axes"] == "opencv_x_right_y_down_z_forward"
        views = calib["views"]
        ids = list(views.keys())
        assert "head_camera" in ids and all(_re.fullmatch(r"[a-z][a-z0-9_]*", k) for k in ids)
        for v in views.values():
            assert isinstance(v["width"], int) and v["width"] > 0
            assert isinstance(v["height"], int) and v["height"] > 0
            K = np.asarray(v["K"], float)
            assert K.shape == (3, 3) and K[0, 0] > 0 and K[1, 1] > 0 and list(K[2]) == [0.0, 0.0, 1.0]
            T = np.asarray(v["camera_to_reference"], float)
            assert T.shape == (4, 4) and np.allclose(T[3], [0, 0, 0, 1], atol=1e-9)
            assert np.allclose(T[:3, :3].T @ T[:3, :3], np.eye(3), atol=1e-9)
            assert abs(np.linalg.det(T[:3, :3]) - 1.0) <= 1e-9

    def _assert_dsh_gripper_pose(gp: dict) -> None:
        assert isinstance(gp["stamp"], (int, float)) and math.isfinite(gp["stamp"]) and gp["stamp"] >= 0
        assert gp["pose_source"] == "joint_encoders_and_robot_model"
        assert gp["gripper_frame"] == "gripper"
        assert gp["gripper_axes"] == "x_forward_y_left_z_up"
        assert gp["camera_axes"] == "opencv_x_right_y_down_z_forward"
        assert all(isinstance(gp["joint_positions"][k], (int, float)) and math.isfinite(gp["joint_positions"][k]) for k in ("lift", "reach"))
        cams = gp["gripper_to_camera"]
        assert "head_camera" in cams and all(_re.fullmatch(r"[a-z][a-z0-9_]*", k) for k in cams)
        assert gp["gripper_to_base"][3] == [0.0, 0.0, 0.0, 1.0]
        for mat in cams.values():
            assert mat[3] == [0.0, 0.0, 0.0, 1.0]

    def _assert_dsh_capture(cap: dict) -> None:
        assert cap["reference_camera"] == "head_camera"
        assert cap["calibration_source"] == "rig_calibration"
        assert cap["camera_axes"] == "opencv_x_right_y_down_z_forward"
        assert "head_camera" in cap["views"] and all(_re.fullmatch(r"[a-z][a-z0-9_]*", k) for k in cap["views"])
        _assert_dsh_gripper_pose(cap["gripper_pose"])
        assert cap["gripper_pose"]["stamp"] == cap["stamp"]
        for v in cap["views"].values():
            assert v["image"].startswith("data:image/jpeg;base64,")
            raw = base64.b64decode(v["image"].split(",", 1)[1])
            assert raw[:3] == b"\xff\xd8\xff"
            assert v["camera_to_reference"][3] == [0.0, 0.0, 0.0, 1.0]

    # Exercise MetaWorld with camelCase `gripperPOV` and NO `/sensors/cameras` routes on Robot Port
    port = _MockRobotPort(
        "metaworld-sawyer",
        [("corner", 180, 180, 45.0), ("gripperPOV", 180, 180, 60.0)],
        [],
        serve_cameras_routes=False,
    )
    robot_url = port.start()
    try:
        from steward.cli import _start_ego
        runtime, api = _start_ego(robot_url, 0, tmp_path / "ego_mw_cam", segmenter=None, body="metaworld-sawyer")
        try:
            for path in ("/ego/cameras/calibration", "/ego/camera-calibration"):
                _assert_dsh_calibration(call("GET", f"{api.url}{path}"))
            for path in ("/ego/gripper/pose", "/ego/gripper-pose"):
                _assert_dsh_gripper_pose(call("GET", f"{api.url}{path}"))
            for method, path, body in (
                ("POST", "/ego/cameras/capture", {}),
                ("POST", "/ego/capture-cameras", {}),
                ("GET", "/sensors/cameras", None),
            ):
                _assert_dsh_capture(call(method, f"{api.url}{path}", body))
        finally:
            api.stop()
            runtime.stop()
    finally:
        port.stop()


def test_sam3_chunking_max8_and_500_oom_failover(monkeypatch, tmp_path):
    monkeypatch.setenv("STEWARD_EGO_ENGINE", "universal")
    scene_objs = [
        {
            "mask_key": "coke can",
            "center": (0.55, 0.00, 0.90),
            "size": (0.06, 0.06, 0.12),
            "rgb": (210, 35, 35),
            "sam_scores": {"coke can": 0.90},
        },
    ]
    port = _MockRobotPort("simplerenv-google-robot", [("overhead_camera", 256, 256, 50.0)], scene_objs)
    bad_sam = _MockSam3Server(port.current_masks_for_rgb, fail_status=500)
    good_sam = _MockSam3Server(port.current_masks_for_rgb)
    robot_url = port.start()
    bad_url = bad_sam.start()
    good_url = good_sam.start()
    # Unreachable port to ensure connection errors also fail over cleanly
    dead_url = "http://127.0.0.1:1"
    try:
        vocab = {f"item_{i}": f"item_{i}" for i in range(19)}
        vocab["coke can"] = "coke_can"
        cfg = SegmenterConfig(service="sam3", threshold=0.20, min_pixels=8, vocabulary=vocab)
        svc = Service(
            name="sam3",
            title="Failover SAM3",
            kind="segmenter",
            urls=(bad_url, dead_url, good_url),
            docs="/docs",
            health="/health",
            timeout_s=5.0,
            endpoints={"segment": Endpoint("POST", "/api/segment")},
        )
        seg = Segmenter(cfg, Sam3Client(svc))
        from steward.cli import _start_ego
        runtime, api = _start_ego(robot_url, 0, tmp_path / "ego_sx", segmenter=seg, body="simplerenv-google-robot")
        try:
            summary = call("GET", f"{api.url}/ego/summary")
            assert any(o["category"] == "coke_can" for o in summary["objects"])
            # Every chunk must be <= 8 prompts!
            assert len(good_sam.requests) >= 3
            assert all(len(r["prompts"]) <= 8 for r in good_sam.requests)
            bad_hits_first = len(bad_sam.requests)
            assert bad_hits_first == 1  # failed once, immediately deprioritized!

            # Subsequent observe with fresh prompt hits good_url directly without retrying bad_url!
            call("POST", f"{api.url}/ego/observe", {"prompts": ["soda can"]})
            assert len(bad_sam.requests) == bad_hits_first
        finally:
            api.stop()
            runtime.stop()
    finally:
        port.stop()
        bad_sam.stop()
        good_sam.stop()


def test_robocasa_v3_lateral_align_press_hold_hinged_arc_and_open_fridge_close(monkeypatch, tmp_path):
    monkeypatch.setenv("STEWARD_EGO_ENGINE", "universal")
    from steward.ego.universal_runtime import _TrackedObject

    # 1) Lateral align + decisive press without contact_stop_xy + EpisodeOver(success True)
    scene_objs = [
        {
            "mask_key": "button",
            "center": (1.22, 0.038, 0.78),  # 3.8cm off-center laterally + low z (<1.15 -> wy=pi, wp=-1.40)
            "size": (0.04, 0.04, 0.04),
            "rgb": (90, 95, 100),
            "sam_scores": {"button": 0.90},
        },
        {
            "mask_key": "drawer",
            "center": (1.40, 0.45, 0.76),
            "size": (0.45, 0.50, 0.14),
            "rgb": (150, 120, 90),
            "sam_scores": {"drawer": 0.92},
        },
        {
            "mask_key": "cabinet_door",
            "center": (1.40, -0.55, 0.62),
            "size": (0.04, 0.62, 0.60),
            "rgb": (50, 80, 160),
            "sam_scores": {"cabinet door": 0.91},
        },
    ]
    port = _MockRobotPort(
        "robocasa-panda-omron",
        [("robot0_agentview_left", 256, 256, 60.0), ("robot0_agentview_right", 256, 256, 60.0)],
        scene_objs,
        holding_always=True,
        serve_cameras_routes=False,
        proprio_has_odom=False,
    )
    sam = _MockSam3Server(port.current_masks_for_rgb)
    robot_url = port.start()
    sam_url = sam.start()
    try:
        seg = _make_test_segmenter(
            sam_url,
            extra_vocab={"button": "button", "drawer": "drawer", "cabinet door": "cabinet_door"},
        )
        from steward.cli import _start_ego
        runtime, api = _start_ego(robot_url, 0, tmp_path / "ego_v3", segmenter=seg, body="robocasa-panda-omron")
        try:
            by_cat = {o["category"]: o for o in call("GET", f"{api.url}/ego/summary")["objects"]}

            # Test lateral slide helper directly when starting 4 cm off-center
            port.odometry = {"x": 0.57, "y": 0.0, "yaw": 0.0}
            port.target_odom = dict(port.odometry)
            assert runtime._align_base_lateral(1.22, 0.038) is True
            assert abs(port.odometry["y"] - 0.038) <= 0.005

            # Test low-Z press (z=0.78 < 1.15 -> wy=pi, wp=-1.40, decisive push + hold >= 3s + >0.15m retract)
            cmd_idx = len(port.commands)
            wait_idx = port.clock_waits
            r_p = call("POST", f"{api.url}/ego/predict", {"skill": "press", "params": {"target": by_cat["button"]["id"]}})
            j_p = call("POST", f"{api.url}/skill/run", {"receipt": r_p["id"]})
            res_p = call("POST", f"{api.url}/skill/wait", {"job": j_p["id"], "timeoutS": 25.0})
            assert res_p["state"] == "succeeded"
            p_cmds = port.commands[cmd_idx:]
            assert any(c.get("wrist_pitch", 0.0) < -1.0 and abs(c.get("wrist_yaw", 0.0)) > 2.5 for c in p_cmds)
            assert (port.clock_waits - wait_idx) >= 80  # includes 3.2s hold + 1.5s retract
            reaches_p = [c["reach"] for c in p_cmds if "reach" in c]
            assert max(reaches_p) - reaches_p[-1] >= 0.15

            # Test drawer linear open uses vertical pinch (+pi/2, 0, -pi/2) + base backoff
            cmd_idx = len(port.commands)
            r_d = call("POST", f"{api.url}/ego/predict", {"skill": "open", "params": {"target": by_cat["drawer"]["id"]}})
            j_d = call("POST", f"{api.url}/skill/run", {"receipt": r_d["id"]})
            res_d = call("POST", f"{api.url}/skill/wait", {"job": j_d["id"], "timeoutS": 25.0})
            assert res_d["state"] == "succeeded"
            d_cmds = port.commands[cmd_idx:]
            assert any(abs(c.get("wrist_yaw", 0.0) - math.pi / 2.0) < 0.05 and abs(c.get("wrist_roll", 0.0) + math.pi / 2.0) < 0.05 for c in d_cmds)
            # Base backoff happened during drawer pull
            assert any("base" in c and "reach" in c for c in d_cmds)

            # Test hinged cabinet door executes fixed-base-yaw holonomic arc with rotating wrist_yaw
            cmd_idx = len(port.commands)
            r_c = call("POST", f"{api.url}/ego/predict", {"skill": "open", "params": {"target": by_cat["cabinet_door"]["id"]}})
            j_c = call("POST", f"{api.url}/skill/run", {"receipt": r_c["id"]})
            res_c = call("POST", f"{api.url}/skill/wait", {"job": j_c["id"], "timeoutS": 25.0})
            assert res_c["state"] == "succeeded"
            c_cmds = port.commands[cmd_idx:]
            sync_yaws = [c["wrist_yaw"] for c in c_cmds if "base" in c and "wrist_yaw" in c]
            assert len(sync_yaws) >= 8 and max(sync_yaws) - min(sync_yaws) >= 0.8

            # Test post-open verification rejects slipped empty pull when holding=False and no displacement
            port.holding_always = False
            r_fail = call("POST", f"{api.url}/ego/predict", {"skill": "open", "params": {"target": by_cat["drawer"]["id"]}})
            j_fail = call("POST", f"{api.url}/skill/run", {"receipt": r_fail["id"]})
            res_fail = call("POST", f"{api.url}/skill/wait", {"job": j_fail["id"], "timeoutS": 25.0})
            assert res_fail["state"] == "failed" and "slipped" in res_fail["message"]

            # Test elongated open door broad-face outward normal selection (away from neighbor appliance cavity)
            xs_pts = np.linspace(4.90, 5.34, 15)
            ys_pts = np.linspace(-1.92, -1.85, 5)
            zs_pts = np.linspace(0.75, 1.50, 8)
            gx, gy, gz = np.meshgrid(xs_pts, ys_pts, zs_pts)
            door_pts = np.stack([gx.ravel(), gy.ravel(), gz.ravel()], axis=1)
            open_door = _TrackedObject(
                id="e:door", category="cabinet", categories={"cabinet": 0.9}, prompts=["cabinet"],
                prompt_scores={"cabinet": 0.9}, center=np.array([5.11, -1.885, 1.12]),
                size=np.array([0.46, 0.07, 1.12]), yaw=0.0, top_z=1.50, bottom_z=0.38,
                interior_z=None, rim_z=None, color="gray", affordances=["pullable"],
                confidence=0.9, uncertainty_m=0.01, last_seen=0.5, points=door_pts,
            )
            cavity = _TrackedObject(
                id="e:cav", category="cabinet", categories={"cabinet": 0.9}, prompts=["cabinet"],
                prompt_scores={"cabinet": 0.9}, center=np.array([5.35, -1.40, 0.90]),
                size=np.array([0.85, 0.70, 1.70]), yaw=0.0, top_z=1.75, bottom_z=0.05,
                interior_z=None, rim_z=None, color="gray", affordances=["support-surface"],
                confidence=0.9, uncertainty_m=0.01, last_seen=0.5, points=None,
            )
            runtime.objects["e:door"] = open_door
            runtime.objects["e:cav"] = cavity
            runtime.odometry = {"x": 4.45, "y": -1.69, "yaw": 0.0}
            _, _, hz_d, nx_d, ny_d = runtime._select_front_point(open_door, prefer_protrusion=False)
            assert ny_d < -0.9 and abs(nx_d) < 0.2 and hz_d >= 0.85

            # Test EpisodeOver(..., success True) HTTP 409 converts cleanly into succeeded job
            from steward.net import HttpError
            orig_wait = runtime.link.wait_until
            def _ep_over(*args, **kwargs):
                raise HttpError(409, "episode over at step 169 (horizon 750, success True)")
            runtime.link.wait_until = _ep_over
            try:
                r_ep = call("POST", f"{api.url}/ego/predict", {"skill": "press", "params": {"target": by_cat["button"]["id"]}})
                j_ep = call("POST", f"{api.url}/skill/run", {"receipt": r_ep["id"]})
                res_ep = call("POST", f"{api.url}/skill/wait", {"job": j_ep["id"], "timeoutS": 10.0})
                assert res_ep["state"] == "succeeded" and "success True" in res_ep["message"]
            finally:
                runtime.link.wait_until = orig_wait
        finally:
            api.stop()
            runtime.stop()
    finally:
        port.stop()
        sam.stop()


def test_robocasa_v31_parent_normal_p98_handle_core_cup_and_fast_abort(monkeypatch, tmp_path):
    monkeypatch.setenv("STEWARD_EGO_ENGINE", "universal")
    from steward.ego.universal_runtime import _TrackedObject

    scene_objs = [
        {
            "mask_key": "counter",
            "center": (1.55, -0.35, 0.88),
            "size": (0.80, 0.70, 0.06),
            "rgb": (210, 185, 150),
            "sam_scores": {"counter": 0.92},
        },
        {
            "mask_key": "button",
            "center": (5.287, -3.249, 1.463),
            "size": (0.04, 0.04, 0.04),
            "rgb": (130, 130, 135),
            "sam_scores": {"button": 0.90},
        },
    ]
    hold_seq = {"calls": 0}
    port = _MockRobotPort(
        "robocasa-panda-omron",
        [("robot0_agentview_left", 256, 256, 60.0), ("robot0_agentview_right", 256, 256, 60.0)],
        scene_objs,
        holding_always=True,
        serve_cameras_routes=False,
        proprio_has_odom=False,
    )
    sam = _MockSam3Server(port.current_masks_for_rgb)
    robot_url = port.start()
    sam_url = sam.start()
    try:
        seg = _make_test_segmenter(
            sam_url,
            extra_vocab={"counter": "counter", "button": "button"},
            crop_prompts=("bowl", "cup"),
        )
        from steward.cli import _start_ego
        runtime, api = _start_ego(robot_url, 0, tmp_path / "ego_v31", segmenter=seg, body="robocasa-panda-omron")
        try:
            # 1) Small control inherits enclosing flat appliance normal (-1, 0) instead of robot sightline angle
            xs_m, ys_m, zs_m = np.meshgrid(
                np.linspace(5.26, 5.30, 4), np.linspace(-3.30, -2.65, 16), np.linspace(1.30, 1.65, 8)
            )
            mw_pts = np.stack([xs_m.ravel(), ys_m.ravel(), zs_m.ravel()], axis=1)
            xs_b, ys_b, zs_b = np.meshgrid(
                np.linspace(5.28, 5.29, 3), np.linspace(-3.26, -3.24, 5), np.linspace(1.45, 1.48, 4)
            )
            btn_pts = np.stack([xs_b.ravel(), ys_b.ravel(), zs_b.ravel()], axis=1)
            runtime.objects["e:mw"] = _TrackedObject(
                id="e:mw", category="microwave", categories={"microwave": 0.9}, prompts=["microwave"],
                prompt_scores={"microwave": 0.9}, center=np.array([5.28, -2.97, 1.47]),
                size=np.array([0.65, 0.05, 0.35]), yaw=math.pi / 2.0, top_z=1.65, bottom_z=1.30,
                interior_z=None, rim_z=None, color="black", affordances=["pressable"],
                confidence=0.9, uncertainty_m=0.01, last_seen=0.5, points=mw_pts,
            )
            btn_obj = _TrackedObject(
                id="e:btn", category="button", categories={"button": 0.9}, prompts=["button"],
                prompt_scores={"button": 0.9}, center=np.array([5.287, -3.249, 1.463]),
                size=np.array([0.04, 0.04, 0.04]), yaw=0.0, top_z=1.48, bottom_z=1.45,
                interior_z=None, rim_z=None, color="gray", affordances=["pressable"],
                confidence=0.9, uncertainty_m=0.01, last_seen=0.5, points=btn_pts,
            )
            runtime.objects["e:btn"] = btn_obj
            runtime.odometry = {"x": 4.76, "y": -2.93, "yaw": -0.50}
            _, _, _, bnx, bny = runtime._select_front_point(btn_obj, prefer_protrusion=False)
            assert bnx < -0.95 and abs(bny) < 0.08

            # 2) p98 - 0.015 isolates pure horizontal handle bar (-0.660, z=0.762) rejecting drawer wood (-0.618, z=0.785)
            wd_x, wd_z = np.meshgrid(np.linspace(2.75, 3.15, 22), np.linspace(0.71, 0.85, 10))
            wood = np.stack([wd_x.ravel(), np.full(wd_x.size, -0.618), wd_z.ravel()], axis=1)
            hb_x = np.linspace(2.90, 3.00, 14)
            handle_bar = np.stack([hb_x, np.full_like(hb_x, -0.660), np.full_like(hb_x, 0.762)], axis=1)
            drawer_pts = np.vstack([wood, handle_bar])
            drawer_obj = _TrackedObject(
                id="e:drw", category="drawer", categories={"drawer": 0.9}, prompts=["drawer"],
                prompt_scores={"drawer": 0.9}, center=np.array([2.95, -0.625, 0.78]),
                size=np.array([0.40, 0.05, 0.14]), yaw=math.pi / 2.0, top_z=0.85, bottom_z=0.71,
                interior_z=None, rim_z=None, color="blue", affordances=["pullable"],
                confidence=0.9, uncertainty_m=0.01, last_seen=0.5, points=drawer_pts,
            )
            runtime.odometry = {"x": 2.95, "y": -1.28, "yaw": math.pi / 2.0}
            dhx, dhy, dhz, _, _ = runtime._select_front_point(drawer_obj, prefer_protrusion=True)
            assert abs(dhx - 2.95) <= 0.02 and dhy <= -0.655 and abs(dhz - 0.762) <= 0.01

            # 3) Dense body core rejects thin 10cm handle tail on 8.4cm measuring cup
            ang = np.linspace(0.0, 2.0 * math.pi, 36, endpoint=False)
            rad = np.linspace(0.015, 0.041, 4)
            aa, rr = np.meshgrid(ang, rad)
            cup_x = 1.52 + rr.ravel() * np.cos(aa.ravel())
            cup_y = -0.35 + rr.ravel() * np.sin(aa.ravel())
            cup_z = np.full_like(cup_x, 0.955)
            cup_body = np.stack([cup_x, cup_y, cup_z], axis=1)
            handle_y = np.linspace(-0.40, -0.495, 14)
            handle_tail = np.stack([np.full_like(handle_y, 1.56), handle_y, np.full_like(handle_y, 0.97)], axis=1)
            cup_obj = _TrackedObject(
                id="e:cup", category="pot", categories={"pot": 0.9}, prompts=["pot"],
                prompt_scores={"pot": 0.9}, center=np.array([1.535, -0.415, 0.96]),
                size=np.array([0.11, 0.19, 0.06]), yaw=0.0, top_z=0.985, bottom_z=0.925,
                interior_z=0.935, rim_z=0.985, color="gray", affordances=["graspable"],
                confidence=0.9, uncertainty_m=0.01, last_seen=0.5, points=np.vstack([cup_body, handle_tail]),
            )
            runtime.odometry = {"x": 1.00, "y": -0.35, "yaw": 0.0}
            gx_c, gy_c, _, _, rim_c = runtime._select_grasp_pose(cup_obj)
            assert rim_c is False
            assert abs(gx_c - 1.52) <= 0.025 and abs(gy_c + 0.35) <= 0.025

            # 4) Fast-abort on open before empty 13-step pull when holding=False before pull
            runtime.objects["e:drw"] = drawer_obj
            runtime.odometry = {"x": 2.95, "y": -1.28, "yaw": math.pi / 2.0}
            port.odometry = dict(runtime.odometry)
            port.target_odom = dict(runtime.odometry)
            port.holding_always = False
            cmd0 = len(port.commands)
            r_fast = call("POST", f"{api.url}/ego/predict", {"skill": "open", "params": {"target": "e:drw"}})
            j_fast = call("POST", f"{api.url}/skill/run", {"receipt": r_fast["id"]})
            res_fast = call("POST", f"{api.url}/skill/wait", {"job": j_fast["id"], "timeoutS": 25.0})
            assert res_fast["state"] == "failed" and "slipped" in res_fast["message"]
            assert (len(port.commands) - cmd0) < 95

            # 5) Mid-pull slip (holding=True initially, then False before release) rejects zero displacement
            port.holding_always = True
            orig_close = runtime._is_holding_now
            def _slip_mid_pull(grip=None):
                if grip is None:
                    hold_seq["calls"] += 1
                    if hold_seq["calls"] >= 1:
                        return False
                return orig_close(grip)
            monkeypatch.setattr(runtime, "_is_holding_now", _slip_mid_pull)
            r_slip = call("POST", f"{api.url}/ego/predict", {"skill": "open", "params": {"target": "e:drw"}})
            j_slip = call("POST", f"{api.url}/skill/run", {"receipt": r_slip["id"]})
            res_slip = call("POST", f"{api.url}/skill/wait", {"job": j_slip["id"], "timeoutS": 25.0})
            assert res_slip["state"] == "failed" and "slipped" in res_slip["message"]

            # 6) _crop_small_object_pass skips vertical cabinets when unprompted & uses extra_prompts only when provided
            rgb_z = np.zeros((256, 256, 3), dtype=np.uint8)
            depth_z = np.ones((256, 256), dtype=np.float32)
            cab_mask = np.zeros((256, 256), dtype=bool)
            cab_mask[40:140, 40:140] = True
            asked_batches: list[list[str]] = []
            with monkeypatch.context() as mp6:
                mp6.setattr(
                    runtime,
                    "_run_sam3_roi_crop",
                    lambda r, y0, y1, x0, x1, req, th, **kw: (asked_batches.append(list(req)) or []),
                )
                runtime._crop_small_object_pass(rgb_z, depth_z, [("cabinet", 0.9, cab_mask)], {"cabinet": "cabinet", "bowl": "bowl", "cup": "cup"}, [], 0.25)
                assert asked_batches == []
                runtime._crop_small_object_pass(rgb_z, depth_z, [("cabinet", 0.9, cab_mask)], {"cabinet": "cabinet", "bowl": "bowl", "cup": "cup"}, ["measuring cup"], 0.25)
                assert asked_batches and all("bowl" not in b for b in asked_batches)

            # 7) Flat membrane keypad button (0.8mm depth thickness) survives _compute_instance_record
            xb, zb = np.meshgrid(np.linspace(-3.26, -3.24, 5), np.linspace(1.45, 1.47, 5))
            flat_pts = np.stack([np.full(xb.size, 5.287) + (np.arange(xb.size) % 2) * 0.0005, xb.ravel(), zb.ravel()], axis=1)
            flat_rec = runtime._compute_instance_record({"button": 0.67}, {"button": "button"}, flat_pts, np.array([0.4, 0.4, 0.4]), 0.65, 0.0, "cam")
            assert flat_rec is not None and flat_rec["category"] == "button"

            # 8) Paired double-door vertical handles (7cm gap) isolate left door handle (x=3.15) instead of empty 3.185 center
            wx, wz = np.meshgrid(np.linspace(2.60, 3.16, 15), np.linspace(0.25, 0.80, 12))
            door_wood = np.stack([wx.ravel(), np.full(wx.size, -0.597), wz.ravel()], axis=1)
            hz_grid = np.linspace(0.42, 0.62, 10)
            h_left = np.stack([np.full_like(hz_grid, 3.15), np.full_like(hz_grid, -0.635), hz_grid], axis=1)
            h_right = np.stack([np.full_like(hz_grid, 3.22), np.full_like(hz_grid, -0.635), hz_grid], axis=1)
            dbl_door = _TrackedObject(
                id="e:dbl", category="cabinet_door", categories={"cabinet_door": 0.9}, prompts=["cabinet door"],
                prompt_scores={"cabinet_door": 0.9}, center=np.array([2.87, -0.60, 0.52]),
                size=np.array([0.62, 0.04, 0.56]), yaw=math.pi / 2.0, top_z=0.80, bottom_z=0.25,
                interior_z=None, rim_z=None, color="blue", affordances=["pullable"],
                confidence=0.9, uncertainty_m=0.01, last_seen=0.5, points=np.vstack([door_wood, h_left, h_right]),
            )
            runtime.odometry = {"x": 2.95, "y": -1.28, "yaw": math.pi / 2.0}
            chx, chy, _, _, _ = runtime._select_front_point(dbl_door, prefer_protrusion=True)
            assert abs(chx - 3.15) <= 0.015 and chy <= -0.628

            # 9) Target-based predict('navigate', {'target': ...}) yields perpendicular standoff facing target
            runtime.objects["e:drw"] = drawer_obj
            runtime.odometry = {"x": 3.44, "y": -1.15, "yaw": math.pi / 2.0}
            r_nav_t = call("POST", f"{api.url}/ego/predict", {"skill": "navigate", "params": {"target": "e:drw"}})
            assert r_nav_t["feasible"] is True
            assert abs(r_nav_t["plan"]["x"] - 2.95) <= 0.06 and abs(r_nav_t["plan"]["yaw"] - math.pi / 2.0) <= 0.12

            # 10) _resolve_open_handle resolves tracked handle on flat cabinet door (with zero own handle pts)
            flat_door = _TrackedObject(
                id="e:flat_door", category="cabinet_door", categories={"cabinet_door": 0.9}, prompts=["cabinet door"],
                prompt_scores={"cabinet_door": 0.9}, center=np.array([2.87, -0.60, 0.52]),
                size=np.array([0.62, 0.019, 0.56]), yaw=math.pi / 2.0, top_z=0.80, bottom_z=0.25,
                interior_z=None, rim_z=None, color="blue", affordances=["pullable"],
                confidence=0.9, uncertainty_m=0.01, last_seen=0.5, points=door_wood,
            )
            cab_handle = _TrackedObject(
                id="e:h_cab", category="cabinet_handle", categories={"cabinet_handle": 0.9}, prompts=["cabinet handle"],
                prompt_scores={"cabinet_handle": 0.9}, center=np.array([3.15, -0.635, 0.52]),
                size=np.array([0.04, 0.03, 0.20]), yaw=math.pi / 2.0, top_z=0.62, bottom_z=0.42,
                interior_z=None, rim_z=None, color="brown", affordances=["pullable"],
                confidence=0.9, uncertainty_m=0.01, last_seen=0.5, points=h_left,
            )
            runtime.objects["e:flat_door"] = flat_door
            runtime.objects["e:h_cab"] = cab_handle
            runtime.odometry = {"x": 2.95, "y": -1.28, "yaw": math.pi / 2.0}
            hhx, hhy, _, hnx, hny = runtime._resolve_open_handle(flat_door, prefer_protrusion=True, allow_sam=False)
            assert abs(hhx - 3.15) <= 0.015 and hhy <= -0.628 and hny < -0.9

            # 11) _refine_panel_button_eye_in_hand selects unclipped START over overlapping STOP
            runtime._cameras["robot0_eye_in_hand"] = {"fovy": 60.0}
            monkeypatch.setattr(runtime, "_camera_pose", lambda *a, **kw: {"p": [5.12, -3.21, 1.47], "q": [1.0, 0.0, 0.0, 0.0]})
            monkeypatch.setattr(runtime, "_body_boxes", lambda *a, **kw: [])
            eye_rgb = np.zeros((256, 256, 3), dtype=np.uint8)
            eye_d = np.full((256, 256), 170, dtype=np.uint16)
            buf_rgbd = io.BytesIO()
            np.savez_compressed(buf_rgbd, camera=np.array("robot0_eye_in_hand"), rgb=eye_rgb, depth=eye_d,
                                fovy=np.float32(60.0), header=np.array("{}"))
            monkeypatch.setattr(runtime.link, "rgbd", lambda cam: buf_rgbd.getvalue())
            m_clip = np.zeros((256, 256), dtype=bool); m_clip[0:12, 20:50] = True
            m_stop = np.zeros((256, 256), dtype=bool); m_stop[185:205, 160:190] = True
            m_start = np.zeros((256, 256), dtype=bool); m_start[185:205, 118:138] = True
            monkeypatch.setattr(
                runtime,
                "_run_sam3_chunked",
                lambda *a, **kw: [
                    ("start button", 0.50, m_clip),
                    ("start button", 0.43, m_stop), ("stop button", 0.30, m_stop),
                    ("start button", 0.55, m_start), ("stop button", 0.18, m_start),
                ],
            )
            ref = runtime._refine_panel_button_eye_in_hand(btn_obj, 5.29, -3.21, 1.50)
            assert ref is not None and abs(ref[0] - 5.29) <= 0.02 and abs(ref[1] + 3.21) <= 0.02
        finally:
            api.stop()
            runtime.stop()
    finally:
        port.stop()
        sam.stop()


def test_robocasa_v34_keypad_tall_handles_and_shelf_place(monkeypatch, tmp_path):
    monkeypatch.setenv("STEWARD_EGO_ENGINE", "universal")
    from steward.ego.universal_runtime import _TrackedObject

    scene_objs = [
        {
            "mask_key": "counter",
            "center": (1.55, -0.35, 0.88),
            "size": (0.80, 0.70, 0.06),
            "rgb": (210, 185, 150),
            "sam_scores": {"counter": 0.92},
        },
        {
            "mask_key": "button",
            "center": (5.29, -3.21, 1.46),
            "size": (0.04, 0.04, 0.04),
            "rgb": (130, 130, 135),
            "sam_scores": {"button": 0.90},
        },
    ]
    port = _MockRobotPort(
        "robocasa-panda-omron",
        [("robot0_agentview_left", 256, 256, 60.0), ("robot0_agentview_right", 256, 256, 60.0)],
        scene_objs,
        holding_always=True,
        serve_cameras_routes=False,
        proprio_has_odom=False,
    )
    sam = _MockSam3Server(port.current_masks_for_rgb)
    robot_url = port.start()
    sam_url = sam.start()
    try:
        seg = _make_test_segmenter(sam_url, extra_vocab={"counter": "counter", "button": "button"})
        from steward.cli import _start_ego
        runtime, api = _start_ego(robot_url, 0, tmp_path / "ego_v34", segmenter=seg, body="robocasa-panda-omron")
        try:
            # 1) Stage-2 zoomed keypad disambiguation picks START/ENTER even when Stage-1 "start button" scores higher on STOP/CLEAR
            runtime._cameras["robot0_eye_in_hand"] = {"fovy": 60.0}
            monkeypatch.setattr(runtime, "_camera_pose", lambda *a, **kw: {"p": [5.12, -3.21, 1.47], "q": [1.0, 0.0, 0.0, 0.0]})
            monkeypatch.setattr(runtime, "_body_boxes", lambda *a, **kw: [])
            eye_rgb = np.zeros((256, 256, 3), dtype=np.uint8)
            eye_d = np.full((256, 256), 170, dtype=np.uint16)
            buf_rgbd = io.BytesIO()
            np.savez_compressed(buf_rgbd, camera=np.array("robot0_eye_in_hand"), rgb=eye_rgb, depth=eye_d,
                                fovy=np.float32(60.0), header=np.array("{}"))
            monkeypatch.setattr(runtime.link, "rgbd", lambda cam: buf_rgbd.getvalue())

            m_start = np.zeros((256, 256), dtype=bool); m_start[132:146, 72:92] = True
            m_stop = np.zeros((256, 256), dtype=bool); m_stop[132:146, 110:130] = True
            eye_rgb[132:146, 72:92, 0] = 200
            eye_rgb[132:146, 110:130, 2] = 200
            buf_rgbd = io.BytesIO()
            np.savez_compressed(buf_rgbd, camera=np.array("robot0_eye_in_hand"), rgb=eye_rgb, depth=eye_d,
                                fovy=np.float32(60.0), header=np.array("{}"))
            monkeypatch.setattr(runtime.link, "rgbd", lambda cam: buf_rgbd.getvalue())

            def _mock_sam3(img, prompts_req, threshold, **kw):
                if "START ENTER" in prompts_req:
                    full_lbl = np.ones((256, 256), dtype=bool)
                    is_start = int(img[:, :, 0].max()) > 100
                    if is_start:
                        return [("START", 0.32, full_lbl), ("STOP CLEAR", 0.29, full_lbl)]
                    return [("START", 0.32, full_lbl), ("STOP CLEAR", 0.60, full_lbl)]
                return [
                    ("start button", 0.54, m_start),
                    ("start button", 0.63, m_stop),
                    ("STOP CLEAR button", 0.45, m_start),
                    ("STOP CLEAR button", 0.75, m_stop),
                ]

            monkeypatch.setattr(runtime, "_run_sam3_chunked", _mock_sam3)
            btn_obj = _TrackedObject(
                id="e:btn", category="start_button", categories={"start_button": 0.9}, prompts=["start button"],
                prompt_scores={"start button": 0.9}, center=np.array([5.29, -3.21, 1.46]),
                size=np.array([0.04, 0.04, 0.04]), yaw=0.0, top_z=1.48, bottom_z=1.44,
                interior_z=None, rim_z=None, color="gray", affordances=["pressable"],
                confidence=0.9, uncertainty_m=0.01, last_seen=0.5, points=np.array([[5.29, -3.21, 1.46]]),
            )
            ref = runtime._refine_panel_button_eye_in_hand(btn_obj, 5.29, -3.21, 1.46)
            # m_start xs=72..92 (left of cx=127.5 -> +Y in robot cam frame), so ref[1] > -3.21 (start) vs < -3.21 (stop)
            assert ref is not None and ref[1] > -3.20

            # 1b) Low-res eye-in-hand fallback (no "start button" >=0.30, Stage-2 OCR quiet) uses bottom keypad pair + STOP CLEAR penalty
            m_dig2 = np.zeros((256, 256), dtype=bool); m_dig2[88:100, 123:140] = True
            with monkeypatch.context() as mp_low:
                mp_low.setattr(
                    runtime,
                    "_run_sam3_chunked",
                    lambda img, req, th, **kw: (
                        [("STOP CLEAR", 0.05, np.ones((256, 256), dtype=bool))] if "START ENTER" in req else [
                            ("button", 0.70, m_dig2),
                            ("button", 0.74, m_start),
                            ("button", 0.73, m_stop),
                            ("STOP CLEAR button", 0.24, m_start),
                            ("STOP CLEAR button", 0.36, m_stop),
                        ]
                    ),
                )
                ref_low = runtime._refine_panel_button_eye_in_hand(btn_obj, 5.29, -3.21, 1.65)
                assert ref_low is not None and ref_low[1] > -3.20

            # 2) drawer_front rejects lower vertical cabinet handle & selects horizontal drawer_handle + linear posture
            runtime.odometry = {"x": 2.94, "y": -1.28, "yaw": math.pi / 2.0}
            df_x, df_z = np.meshgrid(np.linspace(2.76, 3.12, 10), np.linspace(0.64, 0.80, 6))
            df_pts = np.stack([df_x.ravel(), np.full(df_x.size, -0.616), df_z.ravel()], axis=1)
            drw_front = _TrackedObject(
                id="e:df", category="drawer_front", categories={"drawer_front": 0.55}, prompts=["drawer front"],
                prompt_scores={"drawer_front": 0.55}, center=np.array([2.94, -0.616, 0.72]),
                size=np.array([0.367, 0.056, 0.16]), yaw=math.pi / 2.0, top_z=0.80, bottom_z=0.64,
                interior_z=None, rim_z=None, color="blue", affordances=["pullable"],
                confidence=0.55, uncertainty_m=0.01, last_seen=0.5, points=df_pts,
            )
            vh_z = np.linspace(0.506, 0.638, 8)
            lower_vert_h = _TrackedObject(
                id="e:vh", category="drawer_handle", categories={"drawer_handle": 0.38}, prompts=["drawer handle"],
                prompt_scores={"drawer_handle": 0.38}, center=np.array([3.155, -0.624, 0.572]),
                size=np.array([0.044, 0.023, 0.132]), yaw=math.pi / 2.0, top_z=0.638, bottom_z=0.506,
                interior_z=None, rim_z=None, color="brown", affordances=["pullable"],
                confidence=0.38, uncertainty_m=0.01, last_seen=0.5,
                points=np.stack([np.full_like(vh_z, 3.155), np.full_like(vh_z, -0.644), vh_z], axis=1),
            )
            runtime.objects["e:df"] = drw_front
            runtime.objects["e:vh"] = lower_vert_h
            # Add wide drawer handle on e:df (matching e:wh below at z=0.768)
            xs_dfh = np.linspace(2.85, 3.05, 10)
            df_bar = np.stack([xs_dfh, np.full_like(xs_dfh, -0.650), np.full_like(xs_dfh, 0.765)], axis=1)
            runtime.objects["e:dfh"] = _TrackedObject(
                id="e:dfh", category="drawer_handle", categories={"drawer_handle": 0.35}, prompts=["drawer handle"],
                prompt_scores={"drawer_handle": 0.35}, center=np.array([2.95, -0.630, 0.765]),
                size=np.array([0.20, 0.04, 0.04]), yaw=math.pi / 2.0, top_z=0.785, bottom_z=0.745,
                interior_z=None, rim_z=None, color="gold", affordances=["pullable"],
                confidence=0.35, uncertainty_m=0.01, last_seen=0.5, points=df_bar,
            )
            dfhx, _, dfhz, dfnx, dfny = runtime._resolve_open_handle(drw_front, prefer_protrusion=True, allow_sam=False)
            assert abs(dfhz - 0.765) <= 0.025 and runtime._classify_open_posture(drw_front, dfhx, -0.650, dfhz, dfnx, dfny)[0] is True

            # 2c) Drawer rejects <8.5cm corner mounting stud near top_z & downward linear probe grabs hanging U-bar at z-0.024
            stud_pts = np.array([[2.98, -0.648, 0.788], [2.98, -0.645, 0.788], [2.99, -0.648, 0.786], [2.99, -0.645, 0.786]])
            stud_obj = _TrackedObject(
                id="e:stud", category="gold_handle", categories={"gold_handle": 0.25}, prompts=["gold handle"],
                prompt_scores={"gold_handle": 0.25}, center=np.array([2.98, -0.645, 0.788]),
                size=np.array([0.05, 0.03, 0.02]), yaw=math.pi / 2.0, top_z=0.798, bottom_z=0.778,
                interior_z=None, rim_z=None, color="gold", affordances=["pullable"],
                confidence=0.25, uncertainty_m=0.01, last_seen=0.5, points=stud_pts,
            )
            with monkeypatch.context() as mp_stud:
                mp_stud.setitem(runtime.objects, "e:stud", stud_obj)
                mp_stud.delitem(runtime.objects, "e:dfh", raising=False)
                stx, _, stz, _, _ = runtime._resolve_open_handle(drw_front, prefer_protrusion=True, allow_sam=False)
                assert stz <= 0.775
            # Simulate missed primary grasp at z=0.788 where downward probe (z=0.764) holds cleanly
            port.odometry = {"x": 2.94, "y": -1.28, "yaw": math.pi / 2.0}
            port.target_odom = dict(port.odometry)
            runtime.odometry = dict(port.odometry)
            with monkeypatch.context() as mp_uh:
                mp_uh.setitem(runtime.objects, "e:uh", stud_obj)
                mp_uh.setattr(port, "holding_always", None)
                mp_uh.setattr(port, "close_holds_predicate", lambda tcp, j, o: j["lift"] <= 0.770)
                r_uh = call("POST", f"{api.url}/ego/predict", {"skill": "open", "params": {"target": "e:uh"}})
                j_uh = call("POST", f"{api.url}/skill/run", {"receipt": r_uh["id"]})
                res_uh = call("POST", f"{api.url}/skill/wait", {"job": j_uh["id"], "timeoutS": 25.0})
                assert res_uh["state"] == "succeeded"

            # 2b) Tall drawer (merged with lower door, size_z=0.74) selects upper handle band & overlapping wide drawer_handle
            runtime.odometry = {"x": 3.00, "y": -1.28, "yaw": math.pi / 2.0}
            xs_d, zs_d = np.meshgrid(np.linspace(2.85, 3.25, 12), np.linspace(0.11, 0.85, 16))
            tall_pts = np.stack([xs_d.ravel(), np.full(xs_d.size, -0.61), zs_d.ravel()], axis=1)
            xs_h = np.linspace(2.90, 3.20, 12)
            top_bar = np.stack([xs_h, np.full_like(xs_h, -0.648), np.full_like(xs_h, 0.768)], axis=1)
            low_bar = np.stack([xs_h, np.full_like(xs_h, -0.652), np.full_like(xs_h, 0.35)], axis=1)
            tall_drawer = _TrackedObject(
                id="e:tdrw", category="left_drawer", categories={"left_drawer": 0.85}, prompts=["left drawer"],
                prompt_scores={"left drawer": 0.85}, center=np.array([3.09, -0.615, 0.48]),
                size=np.array([0.42, 0.05, 0.74]), yaw=math.pi / 2.0, top_z=0.85, bottom_z=0.11,
                interior_z=None, rim_z=None, color="blue", affordances=["pullable"],
                confidence=0.85, uncertainty_m=0.01, last_seen=0.5, points=np.vstack([tall_pts, low_bar, top_bar]),
            )
            wide_handle = _TrackedObject(
                id="e:wh", category="drawer_handle", categories={"drawer_handle": 0.80}, prompts=["drawer handle"],
                prompt_scores={"drawer_handle": 0.80}, center=np.array([2.92, -0.648, 0.768]),
                size=np.array([0.39, 0.04, 0.04]), yaw=math.pi / 2.0, top_z=0.79, bottom_z=0.75,
                interior_z=None, rim_z=None, color="gold", affordances=["pullable"],
                confidence=0.80, uncertainty_m=0.01, last_seen=0.5, points=top_bar,
            )
            runtime.objects["e:tdrw"] = tall_drawer
            runtime.objects["e:wh"] = wide_handle
            _, _, shz, _, _ = runtime._select_front_point(tall_drawer, prefer_protrusion=True)
            assert shz >= 0.70
            ohx, ohy, ohz, _, _ = runtime._resolve_open_handle(tall_drawer, prefer_protrusion=True, allow_sam=False)
            assert abs(ohz - 0.768) <= 0.03 and ohy <= -0.64

            # 3) Tall cabinet door prefers vertical gold_handle over decoy horizontal top drawer bar & clears twin handles
            wx, wz = np.meshgrid(np.linspace(1.90, 2.50, 12), np.linspace(0.25, 0.80, 12))
            door_wood = np.stack([wx.ravel(), np.full(wx.size, -0.597), wz.ravel()], axis=1)
            cab_d = _TrackedObject(
                id="e:cabd", category="cabinet_door", categories={"cabinet_door": 0.90}, prompts=["cabinet door"],
                prompt_scores={"cabinet_door": 0.90}, center=np.array([2.20, -0.60, 0.52]),
                size=np.array([0.60, 0.04, 0.55]), yaw=math.pi / 2.0, top_z=0.80, bottom_z=0.25,
                interior_z=None, rim_z=None, color="white", affordances=["pullable"],
                confidence=0.90, uncertainty_m=0.01, last_seen=0.5, points=door_wood,
            )
            hz_v = np.linspace(0.45, 0.60, 10)
            gh_pts = np.stack([np.full_like(hz_v, 2.245), np.full_like(hz_v, -0.635), hz_v], axis=1)
            gh_r_pts = np.stack([np.full_like(hz_v, 2.154), np.full_like(hz_v, -0.635), hz_v], axis=1)
            hx_d = np.linspace(2.35, 2.55, 10)
            decoy_pts = np.stack([hx_d, np.full_like(hx_d, -0.645), np.full_like(hx_d, 0.84)], axis=1)
            gold_l = _TrackedObject(
                id="e:gl", category="gold_handle", categories={"gold_handle": 0.75}, prompts=["gold handle"],
                prompt_scores={"gold_handle": 0.75}, center=np.array([2.245, -0.635, 0.524]),
                size=np.array([0.025, 0.025, 0.15]), yaw=math.pi / 2.0, top_z=0.60, bottom_z=0.45,
                interior_z=None, rim_z=None, color="gold", affordances=["pullable"],
                confidence=0.75, uncertainty_m=0.01, last_seen=0.5, points=gh_pts,
            )
            gold_r = _TrackedObject(
                id="e:gr", category="gold_handle", categories={"gold_handle": 0.74}, prompts=["gold handle"],
                prompt_scores={"gold_handle": 0.74}, center=np.array([2.154, -0.635, 0.524]),
                size=np.array([0.025, 0.025, 0.15]), yaw=math.pi / 2.0, top_z=0.60, bottom_z=0.45,
                interior_z=None, rim_z=None, color="gold", affordances=["pullable"],
                confidence=0.74, uncertainty_m=0.01, last_seen=0.5, points=gh_r_pts,
            )
            decoy_drw = _TrackedObject(
                id="e:ddrw", category="drawer_handle", categories={"drawer_handle": 0.92}, prompts=["drawer handle"],
                prompt_scores={"drawer_handle": 0.92}, center=np.array([2.442, -0.645, 0.84]),
                size=np.array([0.20, 0.03, 0.03]), yaw=math.pi / 2.0, top_z=0.855, bottom_z=0.825,
                interior_z=None, rim_z=None, color="gold", affordances=["pullable"],
                confidence=0.92, uncertainty_m=0.01, last_seen=0.5, points=decoy_pts,
            )
            runtime.objects["e:cabd"] = cab_d
            runtime.objects["e:gl"] = gold_l
            runtime.objects["e:gr"] = gold_r
            runtime.objects["e:ddrw"] = decoy_drw
            runtime.odometry = {"x": 2.20, "y": -1.28, "yaw": math.pi / 2.0}
            chx, _, chz, _, _ = runtime._resolve_open_handle(cab_d, prefer_protrusion=True, allow_sam=False)
            assert abs(chz - 0.524) <= 0.04 and chx > 2.248  # shifted 6mm away from twin e:gr

            # 4) place(into=True) rejects thin vertical open door panel & places inside high cabinet_shelf cleanly
            mug = _TrackedObject(
                id="e:mug", category="mug", categories={"mug": 0.9}, prompts=["mug"],
                prompt_scores={"mug": 0.9}, center=np.array([1.50, -0.40, 0.95]),
                size=np.array([0.08, 0.08, 0.10]), yaw=0.0, top_z=1.00, bottom_z=0.90,
                interior_z=None, rim_z=None, color="white", affordances=["graspable"],
                confidence=0.9, uncertainty_m=0.01, last_seen=0.5, points=np.array([[1.50, -0.40, 0.95]]),
            )
            open_door = _TrackedObject(
                id="e:open_door", category="open_cabinet", categories={"open_cabinet": 0.85}, prompts=["open cabinet"],
                prompt_scores={"open_cabinet": 0.85}, center=np.array([1.075, -0.787, 1.332]),
                size=np.array([0.342, 0.080, 0.799]), yaw=0.0, top_z=1.73, bottom_z=0.93,
                interior_z=None, rim_z=None, color="white", affordances=["pullable"],
                confidence=0.85, uncertainty_m=0.01, last_seen=0.5, points=np.array([[1.075, -0.787, 1.332]]),
            )
            sx_s, sy_s = np.meshgrid(np.linspace(1.68, 2.16, 10), np.linspace(-0.37, -0.14, 6))
            shelf_pts = np.stack([sx_s.ravel(), sy_s.ravel(), np.full(sx_s.size, 1.407)], axis=1)
            cab_shelf = _TrackedObject(
                id="e:cab_shelf", category="cabinet_shelf", categories={"cabinet_shelf": 0.88}, prompts=["cabinet shelf"],
                prompt_scores={"cabinet_shelf": 0.88}, center=np.array([1.923, -0.254, 1.407]),
                size=np.array([0.486, 0.233, 0.026]), yaw=math.pi / 2.0, top_z=1.420, bottom_z=1.394,
                interior_z=None, rim_z=None, color="brown", affordances=["support"],
                confidence=0.88, uncertainty_m=0.01, last_seen=0.5, points=shelf_pts,
            )
            runtime.objects["e:mug"] = mug
            runtime.objects["e:open_door"] = open_door
            runtime.objects["e:cab_shelf"] = cab_shelf
            port.gripper_closed = True
            port.holding = True
            runtime.held_id = "e:mug"
            runtime.odometry = {"x": 1.92, "y": -0.95, "yaw": math.pi / 2.0}
            port.odometry = dict(runtime.odometry)
            port.target_odom = dict(runtime.odometry)
            r_bad = call("POST", f"{api.url}/ego/predict", {"skill": "place", "params": {"into": "e:open_door"}})
            assert r_bad["feasible"] is False and any("thin vertical panel" in s for s in r_bad["issues"])
            r_shelf = call("POST", f"{api.url}/ego/predict", {"skill": "place", "params": {"into": "e:cab_shelf"}})
            assert r_shelf["feasible"] is True
            assert r_shelf["plan"]["frontNormal"] is not None
            assert r_shelf["plan"]["approachLift"] <= cab_shelf.top_z + 0.13
            assert r_shelf["plan"]["spot"][1] > float(cab_shelf.center[1]) + 0.02
            r_shelf_on = call("POST", f"{api.url}/ego/predict", {"skill": "place", "params": {"on": "e:cab_shelf"}})
            assert r_shelf_on["feasible"] is True and r_shelf_on["plan"]["frontNormal"] is not None

            # 5) Upright wide-top figurine (wide hat/ears at top, narrow symmetric trunk) grasps torso center, not edge
            tz = np.linspace(0.90, 1.12, 22)
            fig_pts_list = []
            for z_val in tz:
                rad_xy = 0.085 if z_val > 1.06 else (0.075 if z_val < 0.925 else 0.022)
                for ox in np.linspace(-rad_xy, rad_xy, 5):
                    for oy in (-0.015, 0.0, 0.015):
                        fig_pts_list.append([0.46 + ox + (0.04 if z_val > 1.06 else 0.0), 0.27 + oy, z_val])
            fig_pts = np.array(fig_pts_list, dtype=float)
            tall_fig = _TrackedObject(
                id="e:tfig", category="figurine", categories={"figurine": 0.92}, prompts=["figurine"],
                prompt_scores={"figurine": 0.92}, center=np.array([0.46, 0.27, 1.01]),
                size=np.array([0.21, 0.07, 0.22]), yaw=0.0, top_z=1.12, bottom_z=0.90,
                interior_z=None, rim_z=None, color="beige", affordances=["graspable"],
                confidence=0.92, uncertainty_m=0.01, last_seen=0.5, points=fig_pts,
            )
            runtime.odometry = {"x": 0.0, "y": 0.0, "yaw": 0.0}
            gx_f, gy_f, gz_f, wy_f, is_rim_f = runtime._select_grasp_pose(tall_fig)
            assert is_rim_f is False
            assert abs(gx_f - 0.46) <= 0.018 and abs(gy_f - 0.27) <= 0.018
            assert 0.97 <= gz_f <= 1.03 and abs(wy_f) <= 0.10

            # 6) Twin merged double-door (0.64m panel + twin handles) splits single leaf (~0.32m) & avoids +-pi wrist_yaw jump
            wx2, wz2 = np.meshgrid(np.linspace(2.55, 3.19, 20), np.linspace(0.25, 0.80, 12))
            dbl_wood2 = np.stack([wx2.ravel(), np.full(wx2.size, -0.597), wz2.ravel()], axis=1)
            merged_dbl = _TrackedObject(
                id="e:mdbl", category="cabinet_door", categories={"cabinet_door": 0.9}, prompts=["cabinet door"],
                prompt_scores={"cabinet_door": 0.9}, center=np.array([2.87, -0.60, 0.52]),
                size=np.array([0.64, 0.03, 0.56]), yaw=math.pi / 2.0, top_z=0.80, bottom_z=0.25,
                interior_z=None, rim_z=None, color="blue", affordances=["pullable"],
                confidence=0.9, uncertainty_m=0.01, last_seen=0.5, points=dbl_wood2,
            )
            runtime._twin_handle_seps["e:mdbl"] = 0.065  # twin handle to +x -> hinge is to -x
            hx_m, hy_m, sgn_m = runtime._estimate_hinge_and_sign(merged_dbl, 3.15, -0.635, 0.0, -1.0)
            assert 2.75 <= hx_m <= 2.92 and abs(3.15 - hx_m) <= 0.40 and sgn_m < 0.0
            # Verify positive-arc door near wrist_yaw=+pi selects -pi before closing (never jumping 6.28 rad)
            runtime._twin_handle_seps["e:mdbl"] = -0.065
            _, _, sgn_pos = runtime._estimate_hinge_and_sign(merged_dbl, 2.59, -0.635, 0.0, -1.0)
            assert sgn_pos > 0.0
            # Test smooth arc trajectory when runtime opens a left-edge positive-swing door
            left_door = _TrackedObject(
                id="e:ldoor", category="cabinet_door", categories={"cabinet_door": 0.9}, prompts=["cabinet door"],
                prompt_scores={"cabinet_door": 0.9}, center=np.array([2.87, -0.60, 0.52]),
                size=np.array([0.64, 0.03, 0.56]), yaw=math.pi / 2.0, top_z=0.80, bottom_z=0.25,
                interior_z=None, rim_z=None, color="blue", affordances=["pullable"],
                confidence=0.9, uncertainty_m=0.01, last_seen=0.5, points=dbl_wood2,
            )
            hz_t = np.linspace(0.42, 0.62, 10)
            lh_pts = np.stack([np.full_like(hz_t, 2.59), np.full_like(hz_t, -0.635), hz_t], axis=1)
            rh_pts = np.stack([np.full_like(hz_t, 2.525), np.full_like(hz_t, -0.635), hz_t], axis=1)
            runtime.objects["e:ldoor"] = left_door
            runtime.objects["e:lh_t"] = _TrackedObject(
                id="e:lh_t", category="gold_handle", categories={"gold_handle": 0.85}, prompts=["gold handle"],
                prompt_scores={"gold_handle": 0.85}, center=np.array([2.59, -0.635, 0.52]),
                size=np.array([0.025, 0.025, 0.20]), yaw=math.pi / 2.0, top_z=0.62, bottom_z=0.42,
                interior_z=None, rim_z=None, color="gold", affordances=["pullable"],
                confidence=0.85, uncertainty_m=0.01, last_seen=0.5, points=lh_pts,
            )
            runtime.objects["e:rh_t"] = _TrackedObject(
                id="e:rh_t", category="gold_handle", categories={"gold_handle": 0.80}, prompts=["gold handle"],
                prompt_scores={"gold_handle": 0.80}, center=np.array([2.525, -0.635, 0.52]),
                size=np.array([0.025, 0.025, 0.20]), yaw=math.pi / 2.0, top_z=0.62, bottom_z=0.42,
                interior_z=None, rim_z=None, color="gold", affordances=["pullable"],
                confidence=0.80, uncertainty_m=0.01, last_seen=0.5, points=rh_pts,
            )
            runtime.held_id = None
            port.holding = False
            port.gripper_closed = False
            runtime.odometry = {"x": 2.59, "y": -1.25, "yaw": math.pi / 2.0}
            port.odometry = dict(runtime.odometry)
            port.target_odom = dict(runtime.odometry)
            port.holding_always = True
            cmd_start_arc = len(port.commands)
            r_ld = call("POST", f"{api.url}/ego/predict", {"skill": "open", "params": {"target": "e:ldoor"}})
            j_ld = call("POST", f"{api.url}/skill/run", {"receipt": r_ld["id"]})
            res_ld = call("POST", f"{api.url}/skill/wait", {"job": j_ld["id"], "timeoutS": 25.0})
            assert res_ld["state"] == "succeeded"
            wys_arc = [c["wrist_yaw"] for c in port.commands[cmd_start_arc:] if "wrist_yaw" in c][:-1]
            assert max(abs(b - a) for a, b in zip(wys_arc[:-1], wys_arc[1:])) <= 0.35

            # 7) Low-res (128x128) tabletop crop pass uses lowered threshold for unmatched requested target
            rgb_low = np.zeros((128, 128, 3), dtype=np.uint8)
            depth_low = np.ones((128, 128), dtype=np.float32)
            desk_m = np.zeros((128, 128), dtype=bool); desk_m[40:127, 0:128] = True
            roi_thresholds: list[float] = []
            runtime._dynamic_prompts = ["red cube"]
            with monkeypatch.context() as mp_lowres:
                mp_lowres.setattr(
                    runtime,
                    "_run_sam3_roi_crop",
                    lambda r, y0, y1, x0, x1, req, th, **kw: (roi_thresholds.append(float(th)) or []),
                )
                runtime._crop_small_object_pass(
                    rgb_low, depth_low, [("desk", 0.70, desk_m)],
                    {"desk": "counter", "red cube": "red_cube"}, [], 0.20,
                )
                assert roi_thresholds and max(roi_thresholds) <= 0.14

            # 8) Multi-tier support Z-gap split separates counter (0.91m) + upper shelf (1.42m), wide doors don't steal outside handles
            c_pts = np.stack([
                np.linspace(1.4, 2.2, 30),
                np.linspace(-0.5, -0.2, 30),
                np.full(30, 0.91),
            ], axis=1)
            s_pts = np.stack([
                np.linspace(1.5, 2.1, 24),
                np.linspace(-0.4, -0.1, 24),
                np.full(24, 1.42),
            ], axis=1)
            split_out = runtime._split_multitier_support_pts(np.vstack([c_pts, s_pts]), {"desk": 0.9}, {"desk": "counter"})
            assert len(split_out) == 2
            assert split_out[0][1][:, 2].max() < 1.0 and split_out[1][1][:, 2].min() > 1.3 and "shelf" in split_out[1][0]
            # Continuous 0.05m counter must NOT split
            assert len(runtime._split_multitier_support_pts(c_pts, {"desk": 0.9}, {"desk": "counter"})) == 1
            # Full-width cabinet door (0.47m) ignores external handle 8cm outside left edge (does not match adjacent cabinet handle)
            adj_pts = np.stack([np.full(10, 3.144), np.full(10, -0.64), np.linspace(0.45, 0.62, 10)], axis=1)
            cab_r = _TrackedObject(
                id="e:cab_r", category="cabinet_door", categories={"cabinet_door": 0.9}, prompts=["cabinet door"],
                prompt_scores={"cabinet door": 0.9}, center=np.array([3.45, -0.60, 0.45]),
                size=np.array([0.47, 0.04, 0.58]), yaw=math.pi / 2.0, top_z=0.74, bottom_z=0.16,
                interior_z=None, rim_z=None, color="blue", affordances=["pullable"],
                confidence=0.9, uncertainty_m=0.01, last_seen=0.5,
                points=np.stack([np.linspace(3.22, 3.68, 12), np.full(12, -0.60), np.linspace(0.20, 0.70, 12)], axis=1),
            )
            ext_h = _TrackedObject(
                id="e:ext_h", category="handle", categories={"handle": 0.95}, prompts=["handle"],
                prompt_scores={"handle": 0.95}, center=np.array([3.144, -0.64, 0.53]),
                size=np.array([0.02, 0.03, 0.17]), yaw=math.pi / 2.0, top_z=0.62, bottom_z=0.45,
                interior_z=None, rim_z=None, color="gold", affordances=["pullable"],
                confidence=0.95, uncertainty_m=0.01, last_seen=0.5, points=adj_pts,
            )
            with monkeypatch.context() as mp_adj:
                mp_adj.setitem(runtime.objects, "e:cab_r", cab_r)
                mp_adj.setitem(runtime.objects, "e:ext_h", ext_h)
                runtime.odometry = {"x": 3.45, "y": -1.25, "yaw": math.pi / 2.0}
                rhx, _, _, _, _ = runtime._resolve_open_handle(cab_r, prefer_protrusion=True, allow_sam=False)
                assert rhx >= 3.20

            # 9) Asymmetric T-pose figurine (wide protruding arm) keeps grasp center on trunk & transit clears tall neighbor
            torso_grid = np.array([
                [0.205 + ox, 0.295 + oy, z_v]
                for z_v in np.linspace(0.01, 0.075, 10)
                for ox in (-0.012, 0.0, 0.012)
                for oy in (-0.010, 0.0, 0.010)
            ], dtype=float)
            arm_outlier = np.array([[0.275, 0.290, z_v] for z_v in np.linspace(0.035, 0.055, 10)], dtype=float)
            tpose_pts = np.vstack([torso_grid, arm_outlier])
            tpose_fig = _TrackedObject(
                id="e:tpose", category="mickey", categories={"mickey": 0.95}, prompts=["mickey"],
                prompt_scores={"mickey": 0.95}, center=np.array([0.215, 0.295, 0.04]),
                size=np.array([0.145, 0.058, 0.106]), yaw=0.0, top_z=0.09, bottom_z=-0.016,
                interior_z=None, rim_z=None, color="black", affordances=["graspable"],
                confidence=0.95, uncertainty_m=0.01, last_seen=0.5, points=tpose_pts,
            )
            gx_tp, gy_tp, _, _, _ = runtime._select_grasp_pose(tpose_fig)
            assert abs(gx_tp - 0.205) <= 0.015 and abs(gy_tp - 0.295) <= 0.015

            # Verify tall appliance (fridge) adds floor footprint even when bottom_z > base_top_z
            fridge_tall = _TrackedObject(
                id="e:frg_tall", category="closed_fridge_door", categories={"closed_fridge_door": 0.9},
                prompts=["closed fridge door"], prompt_scores={"closed fridge door": 0.9},
                center=np.array([1.21, -0.64, 1.26]), size=np.array([0.52, 0.20, 0.90]),
                yaw=0.0, top_z=1.71, bottom_z=0.81, interior_z=None, rim_z=None,
                color="gray", affordances=["pullable"], confidence=0.9, uncertainty_m=0.01, last_seen=0.5,
            )
            with monkeypatch.context() as mp_frg:
                mp_frg.setitem(runtime.objects, "e:frg_tall", fridge_tall)
                fps = runtime._support_footprints_xy()
                assert any(abs(fp[0] - 1.21) < 0.02 and abs(fp[1] - (-0.64)) < 0.02 for fp in fps)

            # 10) Compact wide-head figurine with outstretched multi-voxel glove stays centered on head+trunk (not glove tip)
            compact_head_trunk = np.array([
                [0.207 + ox, 0.295 + oy, z_v]
                for z_v in np.linspace(0.015, 0.085, 10)
                for ox in (-0.015, 0.0, 0.015)
                for oy in (-0.012, 0.0, 0.012)
            ], dtype=float)
            outstretched_glove = np.array([
                [gx_g, 0.285 + gy_o, 0.042]
                for gx_g in (0.245, 0.258, 0.270)
                for gy_o in (-0.005, 0.005)
            ], dtype=float)
            mickey_compact = _TrackedObject(
                id="e:mick", category="mickey", categories={"mickey": 0.95}, prompts=["mickey"],
                prompt_scores={"mickey": 0.95}, center=np.array([0.220, 0.295, 0.04]),
                size=np.array([0.145, 0.058, 0.106]), yaw=0.0, top_z=0.087, bottom_z=-0.019,
                interior_z=None, rim_z=None, color="black", affordances=["graspable"],
                confidence=0.95, uncertainty_m=0.01, last_seen=0.5,
                points=np.vstack([compact_head_trunk, outstretched_glove]),
            )
            gx_mk, gy_mk, _, _, _ = runtime._select_grasp_pose(mickey_compact)
            assert abs(gx_mk - 0.207) <= 0.015 and abs(gy_mk - 0.295) <= 0.015

            # 11) cabinet_shelf retains 'cabinet' category & thin shelf box across vertical-merge refreshes
            with monkeypatch.context() as mp_sh:
                sh_pts = np.array([
                    [x_v, y_v, 1.406]
                    for x_v in np.linspace(1.30, 2.20, 8)
                    for y_v in np.linspace(-0.36, -0.06, 5)
                ], dtype=float)
                sh_obj = _TrackedObject(
                    id="e:cab_sh_keep", category="cabinet_shelf",
                    categories={"shelf": 1.0, "cabinet_shelf": 0.92, "cabinet": 0.78},
                    prompts=["shelf"], prompt_scores={"shelf": 0.9},
                    center=np.array([1.75, -0.21, 1.406]), size=np.array([0.90, 0.31, 0.028]),
                    yaw=0.0, top_z=1.42, bottom_z=1.392, interior_z=None, rim_z=None,
                    color="brown", affordances=["support-surface"], confidence=0.92,
                    uncertainty_m=0.01, last_seen=0.5, points=sh_pts,
                    vlm_label="cabinet_shelf", vlm_verified=True,
                )
                mp_sh.setitem(runtime.objects, "e:cab_sh_keep", sh_obj)
                rec_thin = runtime._compute_instance_record(
                    {"shelf": 0.88}, {"shelf": "shelf"}, sh_pts, np.array([0.5, 0.4, 0.3]), 0.88, 0.0, "cam_l"
                )
                assert rec_thin is not None
                runtime._fuse_frame_instances([rec_thin], 1.5)
                assert sh_obj.categories.get("cabinet", 0.0) >= 0.78
                merged_wall_pts = np.vstack([sh_pts, sh_pts - np.array([0.0, 0.0, 0.48])])
                rec_merged = runtime._compute_instance_record(
                    {"shelf": 0.85}, {"shelf": "shelf"}, merged_wall_pts, np.array([0.5, 0.4, 0.3]), 0.85, 0.0, "cam_l"
                )
                assert rec_merged is not None
                runtime._fuse_frame_instances([rec_merged], 2.5)
                assert float(sh_obj.size[2]) < 0.10 and sh_obj.categories.get("cabinet", 0.0) >= 0.78

            # 12) Adjacent door handle touching door edge bbox margin (pmax+0.035) is rejected when its center sits outside door
            left_p = _TrackedObject(
                id="e:lp", category="cabinet_door", categories={"cabinet_door": 0.9}, prompts=["cabinet door"],
                prompt_scores={"cabinet_door": 0.9}, center=np.array([2.408, -0.395, 1.591]),
                size=np.array([0.468, 0.02, 0.362]), yaw=math.pi / 2.0, top_z=1.77, bottom_z=1.41,
                interior_z=None, rim_z=None, color="blue", affordances=["pullable"],
                confidence=0.9, uncertainty_m=0.01, last_seen=0.5,
                points=np.stack([np.linspace(2.174, 2.642, 12), np.full(12, -0.395), np.linspace(1.42, 1.76, 12)], axis=1),
            )
            adj_right_h = _TrackedObject(
                id="e:arh", category="handle", categories={"handle": 0.95}, prompts=["handle"],
                prompt_scores={"handle": 0.95}, center=np.array([2.693, -0.446, 1.578]),
                size=np.array([0.050, 0.030, 0.16]), yaw=math.pi / 2.0, top_z=1.66, bottom_z=1.50,
                interior_z=None, rim_z=None, color="gold", affordances=["pullable"],
                confidence=0.95, uncertainty_m=0.01, last_seen=0.5,
                points=np.array([[x_h, -0.446, z_h] for x_h in (2.670, 2.693, 2.716) for z_h in (1.50, 1.58, 1.66)]),
            )
            with monkeypatch.context() as mp_adj2:
                mp_adj2.setitem(runtime.objects, "e:lp", left_p)
                mp_adj2.setitem(runtime.objects, "e:arh", adj_right_h)
                runtime.odometry = {"x": 2.40, "y": -1.20, "yaw": math.pi / 2.0}
                hx_l, _, _, _, _ = runtime._resolve_open_handle(left_p, prefer_protrusion=True, allow_sam=False)
                assert hx_l <= 2.65

            # 13) Active hinged door retains single-leaf bounds when cross-camera refresh merges adjacent doors (>=1.5x width)
            with monkeypatch.context() as mp_act:
                mp_act.setitem(runtime.objects, "e:lp", left_p)
                runtime._active_motion_tid = "e:lp"
                merged_door_pts = np.stack([
                    np.linspace(2.174, 3.135, 24),
                    np.full(24, -0.395),
                    np.linspace(1.42, 1.76, 24),
                ], axis=1)
                rec_dbl = runtime._compute_instance_record(
                    {"cabinet door": 0.9}, {"cabinet door": "cabinet_door"},
                    merged_door_pts, np.array([0.5, 0.4, 0.3]), 0.9, 0.0, "cam_l",
                )
                assert rec_dbl is not None
                runtime._fuse_frame_instances([rec_dbl], 3.5)
                assert float(left_p.size[0]) < 0.55
                # Pass-2 active door re-association allows category 'cabinet' when swung open >0.18m
                swung_pts = np.stack([
                    np.full(12, 2.60),
                    np.linspace(-0.75, -0.40, 12),
                    np.linspace(1.42, 1.76, 12),
                ], axis=1)
                rec_swung = runtime._compute_instance_record(
                    {"cabinet": 0.85}, {"cabinet": "cabinet"},
                    swung_pts, np.array([0.5, 0.4, 0.3]), 0.85, 0.0, "cam_l",
                )
                assert rec_swung is not None
                runtime._fuse_frame_instances([rec_swung], 4.5)
                assert float(left_p.center[1]) < -0.50
                runtime._active_motion_tid = None

            # 14) Heavy full-height fridge carcass cannot be tagged as open_fridge_door (keeps 'refrigerator')
            carcass_pts = np.array([
                [x_v, y_v, z_v]
                for x_v in (4.90, 5.79)
                for y_v in (-2.10, -1.42)
                for z_v in (0.20, 1.66)
            ], dtype=float)
            rec_carc = runtime._compute_instance_record(
                {"open fridge door": 0.90}, {"open fridge door": "open_fridge_door"},
                carcass_pts, np.array([0.5, 0.5, 0.5]), 0.9, 0.0, "cam_l",
            )
            assert rec_carc is not None and rec_carc["category"] == "refrigerator"
            carc_obj = _TrackedObject(
                id="e:carc", category="refrigerator", categories={"refrigerator": 0.9},
                prompts=["refrigerator"], prompt_scores={"refrigerator": 0.9},
                center=np.array([5.33, -1.76, 0.93]), size=np.array([0.89, 0.68, 1.46]),
                yaw=0.0, top_z=1.66, bottom_z=0.20, interior_z=None, rim_z=None,
                color="gray", affordances=["pullable"], confidence=0.9, uncertainty_m=0.01, last_seen=0.5,
            )
            leaf_obj = _TrackedObject(
                id="e:leaf_f", category="cabinet", categories={"cabinet": 0.9},
                prompts=["cabinet"], prompt_scores={"cabinet": 0.9},
                center=np.array([5.08, -1.88, 0.70]), size=np.array([0.39, 0.07, 0.88]),
                yaw=0.0, top_z=1.14, bottom_z=0.26, interior_z=None, rim_z=None,
                color="gray", affordances=["pullable"], confidence=0.9, uncertainty_m=0.01, last_seen=0.5,
            )
            assert _is_valid_vlm_annotation("open_fridge_door", "open_fridge_door", carc_obj) is False
            assert _is_valid_vlm_annotation("open_fridge_door", "open_fridge_door", leaf_obj) is True

            # 15) Bilateral wide figurine with skewed camera side density stays centered on torso
            asym_right_side = np.array([
                [0.242 + ox, 0.285 + oy, z_v]
                for z_v in np.linspace(0.025, 0.055, 4)
                for ox in np.linspace(-0.020, 0.039, 5)
                for oy in (-0.010, 0.0, 0.010)
            ], dtype=float)
            left_ear_side = np.array([
                [0.145 + ox, 0.295 + oy, z_v]
                for z_v in np.linspace(0.025, 0.085, 5)
                for ox in (0.0, 0.015)
                for oy in (-0.008, 0.008)
            ], dtype=float)
            center_col = np.array([
                [0.207 + ox, 0.295 + oy, z_v]
                for z_v in np.linspace(0.005, 0.111, 12)
                for ox in (-0.012, 0.0, 0.012)
                for oy in (-0.012, 0.0, 0.012)
            ], dtype=float)
            bilat_pts = np.vstack([center_col, asym_right_side, left_ear_side])
            bilat_fig = _TrackedObject(
                id="e:bilat", category="mickey", categories={"mickey": 0.95}, prompts=["mickey"],
                prompt_scores={"mickey": 0.95}, center=np.array([0.207, 0.295, 0.033]),
                size=np.array([0.147, 0.058, 0.106]), yaw=0.0, top_z=0.111, bottom_z=0.005,
                interior_z=None, rim_z=None, color="black", affordances=["graspable"],
                confidence=0.95, uncertainty_m=0.01, last_seen=0.5, points=bilat_pts,
            )
            gx_bl, gy_bl, _, _, _ = runtime._select_grasp_pose(bilat_fig)
            assert abs(gx_bl - 0.207) <= 0.016 and abs(gy_bl - 0.295) <= 0.016
            low_bilat_pts = bilat_pts.copy()
            low_bilat_pts[:, 2] *= 0.6
            low_bilat = _TrackedObject(
                id="e:low_bilat", category="mickey", categories={"mickey": 0.95}, prompts=["mickey"],
                prompt_scores={"mickey": 0.95}, center=np.array([0.207, 0.295, 0.030]),
                size=np.array([0.147, 0.058, 0.065]), yaw=0.0, top_z=0.066, bottom_z=0.002,
                interior_z=None, rim_z=None, color="black", affordances=["graspable"],
                confidence=0.95, uncertainty_m=0.01, last_seen=0.5, points=low_bilat_pts,
            )
            gx_lb, gy_lb, _, _, _ = runtime._select_grasp_pose(low_bilat)
            assert abs(gx_lb - 0.207) <= 0.016 and abs(gy_lb - 0.295) <= 0.016

            # 16) Shelved place lifts vertically keeping drop_pitch BEFORE horizontal retract out of cabinet
            runtime.objects["e:mug"] = mug
            runtime.objects["e:cab_shelf"] = cab_shelf
            port.gripper_closed = True
            port.holding = True
            runtime.held_id = "e:mug"
            runtime.odometry = {"x": 1.92, "y": -0.95, "yaw": math.pi / 2.0}
            port.odometry = dict(runtime.odometry)
            port.target_odom = dict(runtime.odometry)
            r_sh_run = call("POST", f"{api.url}/ego/predict", {"skill": "place", "params": {"into": "e:cab_shelf"}})
            assert r_sh_run["feasible"] is True
            cmd_sh0 = len(port.commands)
            j_sh = call("POST", f"{api.url}/skill/run", {"receipt": r_sh_run["id"]})
            res_sh = call("POST", f"{api.url}/skill/wait", {"job": j_sh["id"], "timeoutS": 25.0})
            assert res_sh["state"] == "succeeded"
            open_idx = next(i for i, c in enumerate(port.commands[cmd_sh0:]) if c.get("gripper") == "open")
            after_open = [c for c in port.commands[cmd_sh0 + open_idx + 1:] if "reach" in c and "lift" in c]
            assert after_open and after_open[0]["lift"] > r_sh_run["plan"]["spot"][2] + 0.03
            assert abs(after_open[0]["reach"] - max(c["reach"] for c in port.commands[cmd_sh0:cmd_sh0 + open_idx] if "reach" in c)) <= 0.025
        finally:
            api.stop()
            runtime.stop()
    finally:
        port.stop()
        sam.stop()


def test_housing_outward_normal_and_fixed_base_press(tmp_path):
    """Buttons near fixed-base pivot inherit outward normal away from housing and press in world XY."""
    from steward.ego.universal_runtime import _TrackedObject

    btn_pts, _ = _box_points_grid((0.005, -0.013, 0.118), (0.075, 0.022, 0.075), step=0.006)
    box_pts, _ = _box_points_grid((0.0, 0.175, 0.122), (0.22, 0.188, 0.226), step=0.015)

    class _PressLink:
        def __init__(self):
            self.t = 0.0
            self.odom = {"x": 0.0, "y": 0.0, "yaw": 0.0}
            self.joints = {"lift": 0.15, "reach": 0.10, "wrist_yaw": 0.0, "wrist_roll": 0.0, "wrist_pitch": 0.0}
            self.tcp_hist: list[tuple[float, float, float]] = []

        def proprioception(self):
            return {
                "stamp": self.t,
                "odometry": dict(self.odom),
                "joints": dict(self.joints),
                "gripper": {"state": "closed", "holding": False, "fingerQpos": [0.0, 0.0]},
            }

        def command(self, cmd):
            if "base" in cmd:
                self.odom["yaw"] = float(cmd["base"][2])
            for k in ("lift", "reach", "wrist_yaw", "wrist_roll", "wrist_pitch"):
                if k in cmd:
                    self.joints[k] = float(cmd[k])
            y = self.odom["yaw"]
            r = self.joints["reach"]
            self.tcp_hist.append((r * math.cos(y), r * math.sin(y), self.joints["lift"]))
            return {"ok": True, "t": self.t}

        def wait_until(self, t_target):
            self.t = float(t_target)
            return self.t

    link = _PressLink()
    rt = UniversalEgoRuntime(link, body="metaworld-sawyer", out_dir=tmp_path / "press")
    rt.objects["e:box"] = _TrackedObject(
        id="e:box", category="box", categories={"box": 0.9}, prompts=["box"],
        prompt_scores={"box": 0.9}, center=np.array([0.0, 0.175, 0.122]),
        size=np.array([0.22, 0.188, 0.226]), yaw=0.0, top_z=0.235, bottom_z=0.009,
        interior_z=None, rim_z=None, color="yellow", affordances=["graspable"],
        confidence=0.9, uncertainty_m=0.01, last_seen=0.0, points=box_pts,
    )
    rt.objects["e:btn"] = _TrackedObject(
        id="e:btn", category="button", categories={"button": 0.9}, prompts=["button"],
        prompt_scores={"button": 0.9}, center=np.array([0.005, -0.013, 0.118]),
        size=np.array([0.075, 0.022, 0.075]), yaw=0.0, top_z=0.155, bottom_z=0.080,
        interior_z=None, rim_z=None, color="red", affordances=["pressable"],
        confidence=0.9, uncertainty_m=0.01, last_seen=0.0, points=btn_pts,
    )
    hx, hy, hz, nx, ny = rt._select_front_point(rt.objects["e:btn"], prefer_protrusion=False)
    assert ny < -0.9 and abs(nx) < 0.2
    rcpt = rt.predict("close", {"target": "e:btn"})
    assert rcpt["feasible"] is True
    j = rt.run(rcpt["id"])
    job = rt.wait(j["id"], timeout=30.0)
    assert job["state"] == "succeeded"
    ys_moved = [p[1] for p in link.tcp_hist]
    assert min(ys_moved) <= -0.10 and max(ys_moved) >= 0.07


def test_fixed_base_drawer_open_top_down_and_same_object_dedup(tmp_path):
    """Fixed-base downward-wrist open pulls across pivot in world XY and merges cross-support duplicates."""
    from steward.ego.universal_runtime import _TrackedObject

    # 1) Cross-category same-object dedup merges 'cabinet' + 'box/drawer' at identical 3D bounds
    pts_box, _ = _box_points_grid((0.004, 0.191, 0.088), (0.226, 0.182, 0.161), step=0.015)

    class _DrawerLink:
        def __init__(self):
            self.t = 0.0
            self.odom = {"x": 0.0, "y": 0.0, "yaw": 0.0}
            self.joints = {"lift": 0.15, "reach": 0.10, "wrist_yaw": 0.0, "wrist_roll": 0.0, "wrist_pitch": 0.0}
            self.grip_closed = False
            self.pull_y = 0.102
            self.phase_min_y = 0.99

        def sensors(self):
            return self.proprioception()

        def proprioception(self):
            return {
                "stamp": self.t,
                "odometry": dict(self.odom),
                "joints": dict(self.joints),
                "gripper": {"state": "closed" if self.grip_closed else "open", "holding": False, "fingerQpos": [0.04, -0.03]},
            }

        def command(self, cmd):
            if "base" in cmd:
                self.odom["yaw"] = float(cmd["base"][2])
            for k in ("lift", "reach", "wrist_yaw", "wrist_roll", "wrist_pitch"):
                if k in cmd:
                    self.joints[k] = float(cmd[k])
            if "gripper" in cmd:
                self.grip_closed = cmd["gripper"] == "close"
            tcp_y = self.joints["reach"] * math.sin(self.odom["yaw"])
            # Simulate open-jaw fallback succeeding once hooked around y=0.04 and pulled past y=-0.10
            if not self.grip_closed and self.joints["lift"] <= 0.085 and tcp_y <= -0.08:
                self.pull_y = -0.06
            self.phase_min_y = min(self.phase_min_y, tcp_y)
            return {"ok": True, "t": self.t}

        def wait_until(self, t_target):
            self.t = float(t_target)
            return self.t

    link = _DrawerLink()
    rt = UniversalEgoRuntime(link, body="metaworld-sawyer", out_dir=tmp_path / "drawer")
    recs = [
        {
            "category": "drawer", "categories": {"drawer": 0.7, "box": 0.6}, "confidence": 0.7,
            "prompts": ["drawer", "box"], "prompt_scores": {"drawer": 0.7, "box": 0.6},
            "center": np.array([0.004, 0.191, 0.088]), "size": np.array([0.226, 0.182, 0.161]),
            "yaw": 0.0, "top_z": 0.168, "bottom_z": 0.008, "interior_z": None, "rim_z": None,
            "color": "green", "affordances": ["pullable"], "range": 1.7, "camera": "corner",
            "uncertainty_m": 0.01, "points": pts_box,
        },
        {
            "category": "cabinet", "categories": {"cabinet": 0.65}, "confidence": 0.65,
            "prompts": ["cabinet"], "prompt_scores": {"cabinet": 0.65},
            "center": np.array([0.004, 0.191, 0.088]), "size": np.array([0.226, 0.183, 0.161]),
            "yaw": 0.0, "top_z": 0.168, "bottom_z": 0.008, "interior_z": None, "rim_z": None,
            "color": "green", "affordances": ["support-surface"], "range": 1.7, "camera": "corner",
            "uncertainty_m": 0.01, "points": pts_box,
        },
    ]
    promoted = rt._fuse_frame_instances(recs, 0.5)
    assert len(promoted) == 1

    # Add drawer handle and verify top-down open pulls past pivot behind y=0
    drw_pts, _ = _box_points_grid((0.009, 0.04, 0.09), (0.10, 0.02, 0.02), step=0.005)
    rt.objects["e:drw"] = _TrackedObject(
        id="e:drw", category="drawer", categories={"drawer": 0.9}, prompts=["drawer"],
        prompt_scores={"drawer": 0.9}, center=np.array([0.009, 0.04, 0.09]),
        size=np.array([0.197, 0.10, 0.119]), yaw=0.0, top_z=0.15, bottom_z=0.03,
        interior_z=None, rim_z=None, color="green", affordances=["pullable"],
        confidence=0.9, uncertainty_m=0.01, last_seen=0.5, points=drw_pts,
    )
    orig_reobs = rt._safe_post_motion_reobserve

    def _sync_drw(*, run_vlm=False):
        with rt._lock:
            rt.objects["e:drw"].center[1] = link.pull_y
            new_pts, _ = _box_points_grid((0.009, link.pull_y, 0.09), (0.10, 0.02, 0.02), step=0.005)
            rt.objects["e:drw"].points = new_pts
        return link.t

    rt._safe_post_motion_reobserve = _sync_drw
    rt._refresh_perception = lambda **kw: {"t": link.t, "visible": [], "objects": []}
    rcpt = rt.predict("open", {"target": "e:drw"})
    assert rcpt["feasible"] is True
    j = rt.run(rcpt["id"])
    job = rt.wait(j["id"], timeout=30.0)
    assert job["state"] == "succeeded"
    assert job["postcondition"]["handle_displacement_m"] >= 0.08
    assert link.phase_min_y <= -0.14
    rt._safe_post_motion_reobserve = orig_reobs


def test_floating_target_place_height_vs_resting_block(tmp_path):
    """Floating mid-air targets place at target center Z; resting blocks stack on top."""
    from steward.ego.universal_runtime import _TrackedObject

    cnt_pts, _ = _box_points_grid((0.0, 0.0, 0.0), (1.0, 0.7, 0.02), step=0.05)
    sph_pts, _ = _box_points_grid((-0.02, 0.18, 0.18), (0.04, 0.04, 0.04), step=0.01)
    blk_pts, _ = _box_points_grid((0.08, 0.12, 0.03), (0.05, 0.05, 0.05), step=0.01)
    cyl_pts, _ = _box_points_grid((0.0, 0.0, 0.02), (0.04, 0.04, 0.04), step=0.01)

    class _DummyLink:
        def proprioception(self):
            return {
                "stamp": 0.1,
                "odometry": {"x": 0.0, "y": 0.0, "yaw": 0.0},
                "joints": {"lift": 0.15, "reach": 0.10, "wrist_yaw": 0.0, "wrist_roll": 0.0, "wrist_pitch": 0.0},
                "gripper": {"state": "closed", "holding": True, "fingerQpos": [0.02, -0.02]},
            }

    rt = UniversalEgoRuntime(_DummyLink(), body="metaworld-sawyer", out_dir=tmp_path / "float")
    rt.objects["e:cnt"] = _TrackedObject(
        id="e:cnt", category="counter", categories={"counter": 0.9}, prompts=["counter"],
        prompt_scores={"counter": 0.9}, center=np.array([0.0, 0.0, 0.04]),
        size=np.array([1.0, 0.7, 0.14]), yaw=0.0, top_z=0.11, bottom_z=-0.03,
        interior_z=None, rim_z=None, color="beige", affordances=["support-surface"],
        confidence=0.9, uncertainty_m=0.01, last_seen=0.1, points=cnt_pts,
    )
    rt.objects["e:goal"] = _TrackedObject(
        id="e:goal", category="sphere", categories={"sphere": 0.9}, prompts=["blue sphere"],
        prompt_scores={"blue sphere": 0.9}, center=np.array([-0.02, 0.18, 0.18]),
        size=np.array([0.04, 0.04, 0.04]), yaw=0.0, top_z=0.20, bottom_z=0.16,
        interior_z=None, rim_z=None, color="blue", affordances=["graspable"],
        confidence=0.9, uncertainty_m=0.01, last_seen=0.1, points=sph_pts,
    )
    rt.objects["e:blk"] = _TrackedObject(
        id="e:blk", category="block", categories={"block": 0.9}, prompts=["block"],
        prompt_scores={"block": 0.9}, center=np.array([0.08, 0.12, 0.03]),
        size=np.array([0.05, 0.05, 0.05]), yaw=0.0, top_z=0.055, bottom_z=0.005,
        interior_z=None, rim_z=None, color="green", affordances=["graspable", "support-surface"],
        confidence=0.9, uncertainty_m=0.01, last_seen=0.1, points=blk_pts,
    )
    rt.objects["e:cyl"] = _TrackedObject(
        id="e:cyl", category="cylinder", categories={"cylinder": 0.9}, prompts=["red cylinder"],
        prompt_scores={"red cylinder": 0.9}, center=np.array([0.0, 0.0, 0.02]),
        size=np.array([0.04, 0.04, 0.04]), yaw=0.0, top_z=0.04, bottom_z=0.0,
        interior_z=None, rim_z=None, color="red", affordances=["graspable"],
        confidence=0.9, uncertainty_m=0.01, last_seen=0.1, points=cyl_pts,
    )
    rt.held_id = "e:cyl"
    r_float = rt.predict("place", {"on": "e:goal"})
    assert r_float["feasible"] is True
    assert abs(r_float["plan"]["spot"][2] - 0.18) <= 0.005

    r_stack = rt.predict("place", {"on": "e:blk"})
    assert r_stack["feasible"] is True
    assert r_stack["plan"]["spot"][2] >= 0.085


def test_rim_grasp_uses_actual_clamped_tcp_and_recent_placed_reassociates(tmp_path):
    """Reach-clamped rim pick computes offset from actual TCP; post-place re-associates up to 18cm."""
    from steward.ego.universal_runtime import _TrackedObject

    bowl_pts, _ = _box_points_grid((0.64, -0.215, 0.80), (0.12, 0.12, 0.06), hollow_interior_z=0.78, step=0.008)

    class _ClampLink:
        def __init__(self):
            self.t = 0.0
            self.odom = {"x": -0.322, "y": -0.047, "yaw": -0.125}
            self.joints = {"lift": 0.90, "reach": 0.50, "wrist_yaw": 0.0, "wrist_roll": 0.0, "wrist_pitch": 0.0}
            self.holding = False
            self.closed = False

        def proprioception(self):
            return {
                "stamp": self.t,
                "odometry": dict(self.odom),
                "joints": dict(self.joints),
                "gripper": {"state": "closed" if self.closed else "open", "holding": self.holding},
            }

        def command(self, cmd):
            if "base" in cmd:
                self.odom["x"] = min(-0.322, float(cmd["base"][0]))
                self.odom["y"] = float(cmd["base"][1])
                self.odom["yaw"] = float(cmd["base"][2])
            for k in ("lift", "reach", "wrist_yaw", "wrist_roll", "wrist_pitch"):
                if k in cmd:
                    # Simulate steward-bot reach limit at 0.70m clamping TCP around x~0.630
                    val = float(cmd[k])
                    if k == "reach":
                        val = min(val, 0.70)
                    self.joints[k] = val
            if "gripper" in cmd:
                self.closed = cmd["gripper"] == "close"
                self.holding = self.closed
            return {"ok": True, "t": self.t}

        def wait_until(self, t_target):
            self.t = float(t_target)
            return self.t

    link = _ClampLink()
    rt = UniversalEgoRuntime(link, body="steward-bot", out_dir=tmp_path / "rim")
    rt.odometry = dict(link.odom)
    rt.objects["e:cup"] = _TrackedObject(
        id="e:cup", category="cup", categories={"cup": 0.9}, prompts=["cup"],
        prompt_scores={"cup": 0.9}, center=np.array([0.642, -0.215, 0.801]),
        size=np.array([0.12, 0.12, 0.06]), yaw=0.0, top_z=0.831, bottom_z=0.771,
        interior_z=0.78, rim_z=0.831, color="red", affordances=["graspable", "container"],
        confidence=0.9, uncertainty_m=0.01, last_seen=0.0, points=bowl_pts,
    )
    rt.objects["e:plate"] = _TrackedObject(
        id="e:plate", category="plate", categories={"plate": 0.9}, prompts=["plate"],
        prompt_scores={"plate": 0.9}, center=np.array([1.038, -0.008, 0.765]),
        size=np.array([0.27, 0.27, 0.02]), yaw=0.0, top_z=0.775, bottom_z=0.755,
        interior_z=None, rim_z=None, color="white", affordances=["support-surface"],
        confidence=0.9, uncertainty_m=0.01, last_seen=0.0, points=np.array([[1.038, -0.008, 0.765]]),
    )
    # Force select_grasp_pose to request unreachable far rim (0.684, -0.176)
    rt._select_grasp_pose = lambda o, **kw: (0.684, -0.176, 0.812, 0.07, True)
    rcpt = rt.predict("pick", {"target": "e:cup"})
    assert rcpt["feasible"] is True
    j = rt.run(rcpt["id"])
    job = rt.wait(j["id"], timeout=30.0)
    assert job["state"] == "succeeded"
    # Measured TCP at close is ~0.630 (reach_max=0.70), NOT 0.684 -> local dx_c must be > 0, not < 0!
    assert rt._held_grasp_local is not None and rt._held_grasp_local[0] > 0.0

    # Recent-placed continuity re-associates e:cup up to 16cm away without spawning duplicate track
    rt._recent_placed = ("e:cup", 3.0, np.array([1.04, 0.0, 0.80]), "cup")
    rt.held_id = None
    rt.objects["e:cup"].center = np.array([1.04, 0.0, 0.80])
    moved_pts, _ = _box_points_grid((1.17, -0.02, 0.80), (0.12, 0.12, 0.06), step=0.02)
    res_obs = rt._fuse_frame_instances([
        {
            "category": "bowl", "categories": {"bowl": 0.85}, "confidence": 0.85,
            "prompts": ["bowl"], "prompt_scores": {"bowl": 0.85},
            "center": np.array([1.17, -0.02, 0.80]), "size": np.array([0.12, 0.12, 0.06]),
            "yaw": 0.0, "top_z": 0.83, "bottom_z": 0.77, "interior_z": None, "rim_z": None,
            "color": "red", "affordances": ["graspable", "container"], "range": 1.2,
            "camera": "head_camera", "uncertainty_m": 0.01, "points": moved_pts,
        }
    ], 4.0)
    assert len(res_obs) == 1 and res_obs[0].id == "e:cup"
    assert len([o for o in rt.objects.values() if o.category in ("cup", "bowl")]) == 1

    # Shallow plate placement uses top surface height cleanly even if bottom_z is depth-clipped
    rt.held_id = "e:cup"
    rt._held_grasp_local = None
    rt.objects["e:plate"].center = np.array([1.038, -0.008, 0.768])
    rt.objects["e:plate"].size = np.array([0.27, 0.27, 0.010])
    rt.objects["e:plate"].top_z = 0.773
    rt.objects["e:plate"].bottom_z = 0.763
    pl_plate = rt.predict("place", {"on": "e:plate"})
    assert pl_plate["feasible"] is True
    assert 0.798 <= pl_plate["plan"]["spot"][2] <= 0.808

    # Hollow-bowl fallback / off-center center-grasp still records _held_grasp_local from ring midpoint
    ring_pts, _ = _box_points_grid((1.05, 0.0, 0.80), (0.12, 0.12, 0.06), hollow_interior_z=0.78, step=0.008)
    rt.held_id = None
    rt._held_grasp_local = None
    rt.objects["e:cup"].center = np.array([1.05, 0.0, 0.80])
    rt.objects["e:cup"].points = ring_pts
    rt.odometry = {"x": 0.96, "y": 0.79, "yaw": -1.43}
    link.odom = dict(rt.odometry)
    rt._select_grasp_pose = lambda o, **kw: (1.072, -0.015, 0.805, 0.0, False)
    rcpt_off = rt.predict("pick", {"target": "e:cup"})
    assert rcpt_off["feasible"] is True
    j_off = rt.run(rcpt_off["id"])
    job_off = rt.wait(j_off["id"], timeout=30.0)
    assert job_off["state"] == "succeeded"
    assert rt._held_grasp_local is not None and math.hypot(*rt._held_grasp_local) >= 0.015


def test_open_drawer_close_outer_face_protruding_handle_and_forward_probe(tmp_path):
    """Open drawer close locates outer front slab, accepts protruding handle, and probes forward cleanly."""
    from steward.ego.universal_runtime import _TrackedObject

    open_drw_pts, _ = _box_points_grid((-0.55, 0.85, 0.65), (0.53, 0.52, 0.12), step=0.025)

    class _DrawerCloseLink:
        def __init__(self):
            self.t = 0.0
            self.odom = {"x": -0.55, "y": 0.0, "yaw": math.pi / 2.0}
            self.joints = {"lift": 0.68, "reach": 0.25, "wrist_yaw": 0.0, "wrist_roll": 0.0, "wrist_pitch": 0.0}
            self.grip_closed = False
            self.holding = False
            self.handle_y = 0.525  # Protrudes 6.5cm in front of segmented front slab y=0.59

        def proprioception(self):
            return {
                "stamp": self.t,
                "odometry": dict(self.odom),
                "joints": dict(self.joints),
                "gripper": {"state": "closed" if self.grip_closed else "open", "holding": self.holding},
            }

        def command(self, cmd):
            if "base" in cmd:
                self.odom["x"] = float(cmd["base"][0])
                self.odom["y"] = float(cmd["base"][1])
                self.odom["yaw"] = float(cmd["base"][2])
            for k in ("lift", "reach", "wrist_yaw", "wrist_roll", "wrist_pitch"):
                if k in cmd:
                    self.joints[k] = float(cmd[k])
            tcp_y = self.odom["y"] + (0.265 + self.joints["reach"]) * math.sin(self.odom["yaw"])
            if "gripper" in cmd:
                closing = (cmd["gripper"] == "close")
                if closing and not self.grip_closed:
                    self.holding = abs(tcp_y - self.handle_y) <= 0.055 and abs(self.joints["lift"] - 0.68) <= 0.05
                elif not closing:
                    self.holding = False
                self.grip_closed = closing
            if self.holding:
                self.handle_y = max(self.handle_y, tcp_y)
            return {"ok": True, "t": self.t}

        def wait_until(self, t_target):
            self.t = float(t_target)
            return self.t

    link = _DrawerCloseLink()
    rt = UniversalEgoRuntime(link, body="steward-bot", out_dir=tmp_path / "drw_close")
    rt.odometry = dict(link.odom)
    drw_obj = _TrackedObject(
        id="e:drw", category="drawer", categories={"drawer": 0.95}, prompts=["drawer"],
        prompt_scores={"drawer": 0.95}, center=np.array([-0.55, 0.85, 0.65]),
        size=np.array([0.53, 0.52, 0.12]), yaw=0.0, top_z=0.71, bottom_z=0.59,
        interior_z=None, rim_z=None, color="white", affordances=["pullable"],
        confidence=0.95, uncertainty_m=0.01, last_seen=0.0, points=open_drw_pts,
        front_normal=(0.0, -1.0), handle_z=0.68,
    )
    rt.objects["e:drw"] = drw_obj

    # 1) Outer front face selection stays near leading edge (y<=0.62), never deep inside cavity
    _, hy_front, _, _, _ = rt._select_front_point(drw_obj, prefer_protrusion=False)
    assert hy_front <= 0.625

    # 2) Protruding handle 6.5cm ahead of drawer slab is accepted while deep interior decoy is rejected
    bar_pts = np.array([[x_v, 0.525, 0.68] for x_v in np.linspace(-0.65, -0.45, 7)], dtype=float)
    rear_pts = np.array([[x_v, 0.78, 0.68] for x_v in np.linspace(-0.65, -0.45, 7)], dtype=float)
    rt.objects["e:bar"] = _TrackedObject(
        id="e:bar", category="drawer_handle", categories={"drawer_handle": 0.85}, prompts=["drawer handle"],
        prompt_scores={"drawer handle": 0.85}, center=np.array([-0.55, 0.525, 0.68]),
        size=np.array([0.20, 0.02, 0.02]), yaw=0.0, top_z=0.69, bottom_z=0.67,
        interior_z=None, rim_z=None, color="black", affordances=["pullable"],
        confidence=0.85, uncertainty_m=0.01, last_seen=0.0, points=bar_pts,
    )
    rt.objects["e:rear"] = _TrackedObject(
        id="e:rear", category="drawer_handle", categories={"drawer_handle": 0.99}, prompts=["drawer handle"],
        prompt_scores={"drawer handle": 0.99}, center=np.array([-0.55, 0.78, 0.68]),
        size=np.array([0.20, 0.02, 0.02]), yaw=0.0, top_z=0.69, bottom_z=0.67,
        interior_z=None, rim_z=None, color="black", affordances=["pullable"],
        confidence=0.99, uncertainty_m=0.01, last_seen=0.0, points=rear_pts,
    )
    _, hy_h, _, _, _ = rt._resolve_open_handle(drw_obj, prefer_protrusion=True, allow_sam=False)
    assert abs(hy_h - 0.525) <= 0.02

    # 3) Even without tracked handle object, close forward-probe captures protruding handle and shuts drawer
    del rt.objects["e:bar"]
    del rt.objects["e:rear"]
    rt._refresh_perception = lambda **kw: {"t": link.t, "visible": [], "objects": []}

    def _sync_close(*, run_vlm=False):
        with rt._lock:
            shift = link.handle_y - 0.525
            drw_obj.center[1] = 0.85 + shift
            pts_n, _ = _box_points_grid((-0.55, float(drw_obj.center[1]), 0.65), (0.53, 0.52, 0.12), step=0.025)
            drw_obj.points = pts_n
        return link.t

    rt._safe_post_motion_reobserve = _sync_close
    rcpt_c = rt.predict("close", {"target": "e:drw"})
    assert rcpt_c["feasible"] is True
    j_c = rt.run(rcpt_c["id"])
    job_c = rt.wait(j_c["id"], timeout=30.0)
    assert job_c["state"] == "succeeded"
    assert job_c["postcondition"]["handle_displacement_m"] >= 0.12
    assert link.handle_y >= 0.72


def test_container_bleed_outlier_and_half_rim_preservation(tmp_path):
    """Distant 2% bleed tails must not collapse hollow bowls to one wall or shift unheld symmetric bounds."""
    from steward.ego.universal_runtime import _TrackedObject

    class _DummyLink:
        def proprioception(self):
            return {
                "stamp": 0.0,
                "odometry": {"x": -0.27, "y": -0.10, "yaw": -0.12},
                "joints": {"lift": 0.80, "reach": 0.30, "wrist_yaw": 0.0, "wrist_roll": 0.0, "wrist_pitch": 0.0},
                "gripper": {"state": "open", "holding": False},
            }

    rt = UniversalEgoRuntime(_DummyLink(), body="steward-bot", out_dir=tmp_path / "bleed")
    rt.odometry = {"x": -0.27, "y": -0.10, "yaw": -0.12}
    bowl_pts, _ = _box_points_grid((0.65, -0.21, 0.80), (0.12, 0.12, 0.06), hollow_interior_z=0.78, step=0.008)
    bleed = np.array([[0.90, -0.21, 0.76], [0.91, -0.20, 0.76]], dtype=float)  # <2% distant tabletop bleed
    noisy_pts = np.vstack([bowl_pts, bleed])

    rec = rt._compute_instance_record(
        {"cup": 0.92}, {"cup": "cup"}, noisy_pts, np.array([0.8, 0.1, 0.1]), 1.0, 0.0, "head_camera"
    )
    assert rec is not None
    assert float(rec["points"][:, 0].max()) < 0.75
    rt._fuse_frame_instances([rec], 0.5)
    cup = next(iter(rt.objects.values()))

    # Even if raw TrackedObject points carry 2% distant bleed, _select_grasp_pose keeps rim grasp cleanly
    cup.points = noisy_pts
    gx, gy, _, _, is_rim = rt._select_grasp_pose(cup)
    assert is_rim is True and math.hypot(gx - 0.65, gy - (-0.21)) >= 0.03
    cup.points = rec["points"]

    # Partial oblique close-up re-observation (<82% area, <=6cm shift) preserves unheld full container center
    half_pts = bowl_pts[bowl_pts[:, 0] >= 0.65]
    rec_half = {
        "category": "cup", "categories": {"cup": 0.90}, "confidence": 0.90,
        "prompts": ["cup"], "prompt_scores": {"cup": 0.90},
        "center": np.array([0.685, -0.21, 0.80]), "size": np.array([0.06, 0.115, 0.06]),
        "yaw": 0.0, "top_z": 0.83, "bottom_z": 0.77, "interior_z": None, "rim_z": None,
        "color": "red", "affordances": ["graspable", "support-surface", "container"],
        "range": 0.95, "camera": "head_camera", "uncertainty_m": 0.01, "points": half_pts,
    }
    rt._fuse_frame_instances([rec_half], 1.5)
    assert abs(float(cup.center[0]) - 0.65) <= 0.015
    assert float(cup.size[0]) >= 0.105


def test_base_escape_from_overhang_object_spot_points_translation_and_linear_open_probes(tmp_path):
    """Under-table escape, place object-spot semantics with points sync, and mobile linear open probes."""
    from steward.ego.universal_runtime import _TrackedObject

    class _BasePlaceLink:
        def __init__(self):
            self.t = 0.0
            self.odom = {"x": 0.34, "y": 0.0, "yaw": 0.0}
            self.joints = {"lift": 0.60, "reach": 0.10, "wrist_yaw": 0.0, "wrist_roll": 0.0, "wrist_pitch": 0.0}
            self.holding = False
            self.handle_y = 0.775
            self.cmd_log = []
            self.probe_events = []

        def proprioception(self):
            return {
                "stamp": self.t,
                "odometry": dict(self.odom),
                "joints": dict(self.joints),
                "gripper": {"state": "closed" if self.holding else "open", "holding": self.holding},
            }

        def command(self, cmd):
            self.cmd_log.append(dict(cmd))
            if "base" in cmd:
                bx, by, byaw = cmd["base"]
                self.odom = {"x": float(bx), "y": float(by), "yaw": float(byaw)}
            for k in ("lift", "reach", "wrist_yaw", "wrist_roll", "wrist_pitch"):
                if k in cmd:
                    self.joints[k] = float(cmd[k])
            if cmd.get("gripper") == "close":
                c, s = math.cos(self.odom["yaw"]), math.sin(self.odom["yaw"])
                r_eff = 0.26 + self.joints["reach"]
                tx = self.odom["x"] + c * r_eff
                ty = self.odom["y"] + s * r_eff
                self.probe_events.append((ty, self.joints["wrist_yaw"], self.joints["lift"]))
                # Handle only catches when deeper reach probe advances >= 0.773 at horizontal wrist
                if abs(self.joints["wrist_yaw"] - math.pi / 2.0) < 0.2 and ty >= 0.773 and abs(self.joints["lift"] - 0.68) <= 0.03:
                    self.holding = True
            elif cmd.get("gripper") == "open":
                self.holding = False
            if self.holding and "reach" in cmd and self.joints["reach"] < 0.45:
                self.handle_y = min(self.handle_y, 0.58)
            return {"ok": True, "t": self.t}

        def wait_until(self, t_target):
            self.t = float(t_target)
            return self.t

    link = _BasePlaceLink()
    rt = UniversalEgoRuntime(link, body="steward-bot", out_dir=tmp_path / "r4")
    rt._refresh_perception = lambda **kw: {"t": link.t, "visible": [], "objects": []}
    rt._safe_post_motion_reobserve = lambda **kw: link.t

    # 1) Escaping from under a table overhang backs perpendicularly out first instead of cutting legs
    supports = [(0.81, 0.0, 0.56, 0.38, 0.0)]
    path = rt._plan_base_path_2d(0.34, 0.0, -0.14, -0.33, supports)
    assert len(path) >= 2
    assert path[0][0] < 0.05 and abs(path[0][1]) <= 0.05
    assert path[-1] == (-0.14, -0.33)

    # 2) Place plan exposes object Spot in plan['spot'] & gripSpot separately, and translates obj.points cleanly
    bowl_pts, _ = _box_points_grid((0.64, -0.21, 0.80), (0.12, 0.12, 0.06), hollow_interior_z=0.78, step=0.01)
    plate_pts, _ = _box_points_grid((1.04, 0.03, 0.76), (0.28, 0.28, 0.02), step=0.02)
    rt.objects["e:cup"] = _TrackedObject(
        id="e:cup", category="cup", categories={"cup": 0.92}, prompts=["cup"], prompt_scores={"cup": 0.92},
        center=np.array([0.64, -0.21, 0.80]), size=np.array([0.12, 0.12, 0.06]), yaw=0.0,
        top_z=0.83, bottom_z=0.77, interior_z=0.78, rim_z=0.83, color="red",
        affordances=["graspable", "support-surface", "container"], confidence=0.92, uncertainty_m=0.01,
        last_seen=0.0, points=bowl_pts,
    )
    rt.objects["e:plate"] = _TrackedObject(
        id="e:plate", category="plate", categories={"plate": 0.92}, prompts=["plate"], prompt_scores={"plate": 0.92},
        center=np.array([1.04, 0.03, 0.76]), size=np.array([0.28, 0.28, 0.02]), yaw=0.0,
        top_z=0.77, bottom_z=0.75, interior_z=None, rim_z=None, color="white",
        affordances=["support-surface"], confidence=0.92, uncertainty_m=0.01, last_seen=0.0, points=plate_pts,
    )
    link.holding = True
    rt.held_id = "e:cup"
    rt._held_grasp_local = (0.055, 0.015)
    rcpt_pl = rt.predict("place", {"on": "e:plate"})
    assert rcpt_pl["feasible"] is True, rcpt_pl
    assert math.hypot(rcpt_pl["plan"]["spot"][0] - 1.04, rcpt_pl["plan"]["spot"][1] - 0.03) < 0.02
    assert math.hypot(rcpt_pl["plan"]["gripSpot"][0] - rcpt_pl["plan"]["spot"][0],
                      rcpt_pl["plan"]["gripSpot"][1] - rcpt_pl["plan"]["spot"][1]) >= 0.04
    j_pl = rt.run(rcpt_pl["id"])
    res_pl = rt.wait(j_pl["id"], timeout=30.0)
    assert res_pl["state"] == "succeeded"
    assert abs(float(rt.objects["e:cup"].points[:, 0].mean()) - float(rt.objects["e:cup"].center[0])) < 0.04
    gx_repick, gy_repick, _, _, _ = rt._select_grasp_pose(rt.objects["e:cup"])
    assert math.hypot(gx_repick - float(rt.objects["e:cup"].center[0]), gy_repick - float(rt.objects["e:cup"].center[1])) < 0.10

    # 3) Linear drawer open on non-grid mobile robot preserves horizontal wy and catches with deeper reach probe
    link.holding = False
    link.odom = {"x": -0.55, "y": 0.18, "yaw": math.pi / 2.0}
    rt.odometry = dict(link.odom)
    drw_pts, _ = _box_points_grid((-0.55, 0.78, 0.68), (0.54, 0.04, 0.16), step=0.02)
    drw_obj = _TrackedObject(
        id="e:drw", category="drawer", categories={"drawer": 0.92}, prompts=["drawer"], prompt_scores={"drawer": 0.92},
        center=np.array([-0.55, 0.78, 0.68]), size=np.array([0.54, 0.04, 0.16]), yaw=0.0,
        top_z=0.76, bottom_z=0.60, interior_z=None, rim_z=None, color="beige",
        affordances=["openable"], confidence=0.92, uncertainty_m=0.01, last_seen=0.0, points=drw_pts,
    )
    rt.objects["e:drw"] = drw_obj
    rt._resolve_open_handle = lambda *a, **kw: (-0.55, 0.752, 0.68, 0.0, -1.0)
    def _sync_open(*, run_vlm=False):
        with rt._lock:
            shift = link.handle_y - 0.775
            drw_obj.center[1] = 0.78 + shift
            pts_o, _ = _box_points_grid((-0.55, float(drw_obj.center[1]), 0.68), (0.54, 0.04, 0.16), step=0.02)
            drw_obj.points = pts_o
        return link.t
    rt._safe_post_motion_reobserve = _sync_open
    link.probe_events.clear()
    rcpt_op = rt.predict("open", {"target": "e:drw"})
    assert rcpt_op["feasible"] is True
    j_op = rt.run(rcpt_op["id"])
    res_op = rt.wait(j_op["id"], timeout=30.0)
    assert res_op["state"] == "succeeded"
    assert any(abs(wy_e - math.pi / 2.0) < 0.2 and ty_e >= 0.773 for ty_e, wy_e, _ in link.probe_events)

    # 4) Post-reobserve handle refinement in (0.06, 0.15] on mobile open re-drives & aligns laterally onto handle
    reobs_calls = {"n": 0}
    link.holding = False
    link.handle_y = 0.775
    link.odom = {"x": -0.71, "y": 0.18, "yaw": math.pi / 2.0}
    rt.odometry = dict(link.odom)
    drw_obj.center = np.array([-0.68, 0.78, 0.68])
    drw_obj.size = np.array([0.36, 0.04, 0.16])
    drw_obj.points, _ = _box_points_grid((-0.68, 0.78, 0.68), (0.36, 0.04, 0.16), step=0.02)

    orig_cmd = link.command

    def _x_checked_cmd(cmd):
        if cmd.get("gripper") == "close":
            r_eff = rt.spec.tool_offset + link.joints["reach"]
            c_b, s_b = math.cos(link.odom["yaw"]), math.sin(link.odom["yaw"])
            gx_w = link.odom["x"] + c_b * r_eff - s_b * rt.spec.lateral
            gy_w = link.odom["y"] + s_b * r_eff + c_b * rt.spec.lateral
            link.cmd_log.append(dict(cmd))
            link.gripper_cmd = "close"
            link.probe_events.append((gy_w, link.joints["wrist_yaw"], link.joints["lift"]))
            if abs(gx_w - (-0.57)) <= 0.03 and gy_w >= 0.773 and abs(link.joints["lift"] - 0.68) <= 0.03:
                link.holding = True
            return {"ok": True, "t": link.t}
        return orig_cmd(cmd)

    link.command = _x_checked_cmd
    rt._resolve_open_handle = lambda *a, **kw: (
        (-0.57, 0.752, 0.68, 0.0, -1.0) if reobs_calls["n"] >= 1 else (-0.71, 0.78, 0.68, 0.0, -1.0)
    )

    def _sync_refine(*, run_vlm=False):
        reobs_calls["n"] += 1
        with rt._lock:
            shift = link.handle_y - 0.775
            drw_obj.center = np.array([-0.55, 0.78 + shift, 0.68])
            drw_obj.size = np.array([0.54, 0.04, 0.16])
            drw_obj.points, _ = _box_points_grid((-0.55, 0.78 + shift, 0.68), (0.54, 0.04, 0.16), step=0.02)
        return link.t

    rt._safe_post_motion_reobserve = _sync_refine
    link.probe_events.clear()
    rcpt_ref = rt.predict("open", {"target": "e:drw"})
    assert rcpt_ref["feasible"] is True
    j_ref = rt.run(rcpt_ref["id"])
    res_ref = rt.wait(j_ref["id"], timeout=30.0)
    assert res_ref["state"] == "succeeded", res_ref
    assert abs(link.odom["x"] - (-0.57)) < 0.03

    # 5) Navigating while holding an object retracts extended reach first, then lifts clear above tabletops
    link.command = orig_cmd
    link.holding = True
    rt.held_id = "e:cup"
    link.joints.update({"reach": 0.42, "lift": 0.72, "wrist_yaw": 0.0, "wrist_roll": 0.0, "wrist_pitch": 0.0})
    rt.joints.update(link.joints)
    link.odom = {"x": -0.57, "y": 0.18, "yaw": math.pi / 2.0}
    rt.odometry = dict(link.odom)
    link.cmd_log.clear()
    rcpt_nav_h = rt.predict("navigate", {"x": 0.54, "y": -0.45, "yaw": math.pi / 2.0})
    assert rcpt_nav_h["feasible"] is True
    j_nav_h = rt.run(rcpt_nav_h["id"])
    res_nav_h = rt.wait(j_nav_h["id"], timeout=30.0)
    assert res_nav_h["state"] == "succeeded", res_nav_h
    first_base_idx = next(i for i, c in enumerate(link.cmd_log) if "base" in c and (abs(c["base"][0] - (-0.57)) > 0.02 or abs(c["base"][1] - 0.18) > 0.02))
    pre_drive_cmds = link.cmd_log[:first_base_idx]
    assert any(c.get("reach", 1.0) <= 0.15 for c in pre_drive_cmds), pre_drive_cmds
    assert any(c.get("lift", 0.0) >= 0.84 for c in pre_drive_cmds), pre_drive_cmds

    # 6) Raw navigate goal colliding with a support OBB projects cleanly outside the nearest face
    tbl_pts, _ = _box_points_grid((0.81, 0.0, 0.46), (1.13, 0.76, 0.58), step=0.05)
    rt.objects["e:tbl"] = _TrackedObject(
        id="e:tbl", category="table", categories={"table": 0.95}, prompts=["table"], prompt_scores={"table": 0.95},
        center=np.array([0.81, 0.0, 0.46]), size=np.array([1.13, 0.76, 0.58]), yaw=0.0,
        top_z=0.75, bottom_z=0.17, interior_z=None, rim_z=None, color="beige",
        affordances=["support-surface"], confidence=0.95, uncertainty_m=0.01, last_seen=0.0, points=tbl_pts,
    )
    rcpt_nav_cl = rt.predict("navigate", {"x": 0.55, "y": -0.35, "yaw": math.pi / 2.0})
    assert rcpt_nav_cl["feasible"] is True
    assert abs(rcpt_nav_cl["plan"]["x"] - 0.55) < 0.02
    assert rcpt_nav_cl["plan"]["y"] <= -0.68
    assert rt._base_clears_supports(
        rcpt_nav_cl["plan"]["x"], rcpt_nav_cl["plan"]["y"], math.pi / 2.0, rt._support_footprints_xy(), clearance=0.05
    )







def test_obb_slab_front_normal_and_fixed_base_cartesian_push(tmp_path):
    """L-shaped front+side drawer view resolves perpendicular normal and pushes linearly without pre-turn swing."""
    from steward.ego.universal_runtime import _TrackedObject

    # Drawer+case at x=-0.083 (left of base (0,0)) with BOTH front handle/panel (y=-0.12..-0.05) AND visible +x side wall
    xs_f, zs_f = np.meshgrid(np.linspace(-0.18, 0.01, 10), np.linspace(0.02, 0.14, 6))
    front_wall = np.stack([xs_f.ravel(), np.full(xs_f.size, -0.05), zs_f.ravel()], axis=1)
    xs_h, zs_h = np.meshgrid(np.linspace(-0.13, -0.03, 8), np.linspace(0.07, 0.11, 3))
    handle_bar = np.stack([xs_h.ravel(), np.full(xs_h.size, -0.115), zs_h.ravel()], axis=1)
    ys_r, zs_r = np.meshgrid(np.linspace(-0.05, 0.21, 12), np.linspace(0.02, 0.16, 6))
    right_wall = np.stack([np.full(ys_r.size, 0.02), ys_r.ravel(), zs_r.ravel()], axis=1)
    l_pts = np.vstack([front_wall, handle_bar, right_wall])

    class _LinearCheckLink:
        def __init__(self):
            self.t = 0.0
            self.odom = {"x": 0.0, "y": 0.0, "yaw": 0.0}
            self.joints = {"lift": 0.15, "reach": 0.10, "wrist_yaw": 0.0, "wrist_roll": 0.0, "wrist_pitch": 0.0}
            self.pure_base_turns = 0
            self.pts_moved: list[tuple[float, float, float]] = []

        def proprioception(self):
            return {
                "stamp": self.t,
                "odometry": dict(self.odom),
                "joints": dict(self.joints),
                "gripper": {"state": "closed", "holding": False, "fingerQpos": [0.02, -0.02]},
            }

        def command(self, cmd):
            if "base" in cmd and "reach" not in cmd:
                self.pure_base_turns += 1
            if "base" in cmd:
                self.odom["yaw"] = float(cmd["base"][2])
            for k in ("lift", "reach", "wrist_yaw", "wrist_roll", "wrist_pitch"):
                if k in cmd:
                    self.joints[k] = float(cmd[k])
            y = self.odom["yaw"]
            r = self.joints["reach"]
            self.pts_moved.append((r * math.cos(y), r * math.sin(y), self.joints["lift"]))
            return {"ok": True, "t": self.t}

        def wait_until(self, t_target):
            self.t = float(t_target)
            return self.t

    link = _LinearCheckLink()
    rt = UniversalEgoRuntime(link, body="metaworld-sawyer", out_dir=tmp_path / "lin_close")
    l_obj = _TrackedObject(
        id="e:drw_l", category="box", categories={"box": 0.9}, prompts=["box"],
        prompt_scores={"box": 0.9}, center=np.array([-0.083, 0.05, 0.09]),
        size=np.array([0.33, 0.21, 0.15]), yaw=math.pi / 2.0, top_z=0.165, bottom_z=0.015,
        interior_z=None, rim_z=None, color="beige", affordances=["pullable"],
        confidence=0.9, uncertainty_m=0.01, last_seen=0.0, points=l_pts,
    )
    rt.objects["e:drw_l"] = l_obj
    hx, hy, hz, nx, ny = rt._select_front_point(l_obj, prefer_protrusion=False)
    assert abs(nx) < 0.15 and ny < -0.95
    assert abs(hx - (-0.083)) <= 0.03 and hy <= -0.095

    rcpt = rt.predict("close", {"target": "e:drw_l"})
    assert rcpt["feasible"] is True
    j = rt.run(rcpt["id"])
    job = rt.wait(j["id"], timeout=30.0)
    assert job["state"] == "succeeded"
    assert link.pure_base_turns == 0
    # Must lift above top_z clearance (0.165 + 0.05 = 0.215) before moving laterally to standoff and never swing far left
    assert max(p[2] for p in link.pts_moved) >= 0.210
    assert min(p[0] for p in link.pts_moved) >= -0.115


def test_sparse_bg_depth_tail_trim_preserves_compact_marker():
    """Sparse (<=12%) air-gapped background bleed is trimmed, while continuous tilted surfaces stay intact."""
    fg_d = np.linspace(1.724, 1.743, 137)
    bleed_d = np.array([1.949, 1.954, 1.971])
    dv_bleed = np.concatenate([fg_d, bleed_d])
    keep = UniversalEgoRuntime._trim_sparse_bg_depth_tail(dv_bleed, min_points=6)
    assert keep is not None
    assert int(keep.sum()) == 137
    assert float(dv_bleed[keep].max()) <= 1.75

    # Continuous tilted surface (>6cm over median..p85 without air cliff) is untouched
    dv_tilt = np.linspace(1.00, 1.25, 140)
    assert UniversalEgoRuntime._trim_sparse_bg_depth_tail(dv_tilt, min_points=6) is None


def test_drawer_own_planar_normal_linear_stroke_and_hinged_arc_overflow(tmp_path):
    """Verify wide drawer keeps own planar normal over skewed counter, extended linear stroke, 96-deg arc, and R2-R12 kitchen guards."""
    from steward.ego.universal_runtime import _TrackedObject, _is_pure_pressable_obj

    class _DoorDrawerLink:
        def __init__(self):
            self.cmds = []
            self.odom = {"x": 3.20, "y": -1.35, "yaw": math.pi / 2.0}
            self.joints = {"lift": 1.52, "reach": 0.45, "wrist_yaw": 0.0, "wrist_roll": 0.0, "wrist_pitch": 0.0}
            self.t = 0.0
            self.closed = False

        def proprioception(self):
            return {
                "stamp": self.t,
                "odometry": dict(self.odom),
                "joints": dict(self.joints),
                "gripper": {"state": "closed" if self.closed else "open", "holding": True if self.closed else None},
            }

        def command(self, cmd):
            self.cmds.append(dict(cmd))
            if "base" in cmd:
                b = cmd["base"]
                self.odom = {"x": float(b[0]), "y": float(b[1]), "yaw": float(b[2])}
            for k in ("lift", "reach", "wrist_yaw", "wrist_roll", "wrist_pitch"):
                if k in cmd:
                    self.joints[k] = float(cmd[k])
            if "gripper" in cmd:
                self.closed = cmd["gripper"] == "close"
            return {"ok": True, "t": self.t}

        def wait_until(self, t_target):
            self.t = float(t_target)
            return self.t

    link = _DoorDrawerLink()
    rt = UniversalEgoRuntime(link, body="robocasa-panda-omron", out_dir=tmp_path / "drw_arc")
    rt.odometry = {"x": 3.44, "y": -1.15, "yaw": math.pi / 2.0}

    xs_c, ys_c = np.meshgrid(np.linspace(2.60, 4.20, 14), np.linspace(-0.70, -0.25, 8))
    ang_c = math.radians(21.2)
    rot_xy = np.stack([
        3.45 + (xs_c.ravel() - 3.45) * math.cos(ang_c) - (ys_c.ravel() + 0.49) * math.sin(ang_c),
        -0.49 + (xs_c.ravel() - 3.45) * math.sin(ang_c) + (ys_c.ravel() + 0.49) * math.cos(ang_c),
        np.full(xs_c.size, 0.78),
    ], axis=1)
    rt.objects["e:ctr"] = _TrackedObject(
        id="e:ctr", category="counter", categories={"counter": 0.9}, prompts=["counter"],
        prompt_scores={"counter": 0.9}, center=np.array([3.45, -0.49, 0.54]),
        size=np.array([1.70, 0.46, 0.75]), yaw=ang_c, top_z=0.92, bottom_z=0.17,
        interior_z=None, rim_z=None, color="purple", affordances=["support-surface"],
        confidence=0.9, uncertainty_m=0.01, last_seen=0.5, points=rot_xy,
    )
    dx_g, dz_g = np.meshgrid(np.linspace(2.74, 3.14, 14), np.linspace(0.71, 0.85, 6))
    drw_pts = np.stack([dx_g.ravel(), np.full(dx_g.size, -0.618), dz_g.ravel()], axis=1)
    drw = _TrackedObject(
        id="e:drw", category="drawer", categories={"drawer": 0.95}, prompts=["drawer"],
        prompt_scores={"drawer": 0.95}, center=np.array([2.94, -0.618, 0.78]),
        size=np.array([0.40, 0.04, 0.14]), yaw=0.0, top_z=0.85, bottom_z=0.71,
        interior_z=None, rim_z=None, color="blue", affordances=["pullable"],
        confidence=0.95, uncertainty_m=0.01, last_seen=0.5, points=drw_pts,
    )
    rt.objects["e:drw"] = drw
    _, _, _, dnx, dny = rt._select_front_point(drw, prefer_protrusion=True)
    assert abs(dnx) < 0.08 and dny < -0.99

    link.odom = {"x": 2.94, "y": -1.25, "yaw": math.pi / 2.0}
    rt.odometry = dict(link.odom)
    rcpt_d = rt.predict("open", {"target": "e:drw"})
    jd = rt.run(rcpt_d["id"])
    res_d = rt.wait(jd["id"], timeout=20.0)
    assert res_d["state"] == "succeeded"
    base_y_cmds = [c["base"][1] for c in link.cmds if "base" in c and "reach" in c]
    assert len(base_y_cmds) >= 9 and (max(base_y_cmds) - min(base_y_cmds)) >= 0.30

    link.cmds.clear()
    cx_g, cz_g = np.meshgrid(np.linspace(2.68, 3.12, 14), np.linspace(1.40, 1.70, 8))
    cab_pts = np.stack([cx_g.ravel(), np.full(cx_g.size, -0.40), cz_g.ravel()], axis=1)
    cab = _TrackedObject(
        id="e:cab", category="cabinet_door", categories={"cabinet_door": 0.95}, prompts=["cabinet door"],
        prompt_scores={"cabinet door": 0.95}, center=np.array([2.90, -0.40, 1.55]),
        size=np.array([0.44, 0.03, 0.30]), yaw=0.0, top_z=1.70, bottom_z=1.40,
        interior_z=None, rim_z=None, color="blue", affordances=["pullable"],
        confidence=0.95, uncertainty_m=0.01, last_seen=0.5, points=cab_pts,
    )
    rt.objects["e:cab"] = cab
    link.odom = {"x": 2.70, "y": -1.07, "yaw": math.pi / 2.0}
    rt.odometry = dict(link.odom)
    rcpt_c = rt.predict("open", {"target": "e:cab"})
    jc = rt.run(rcpt_c["id"])
    res_c = rt.wait(jc["id"], timeout=20.0)
    assert res_c["state"] == "succeeded"
    arc_cmds = [c for c in link.cmds if "base" in c and "wrist_yaw" in c and "reach" in c]
    tot_ee_dyaw = max(abs((c["base"][2] - math.pi / 2.0) + c["wrist_yaw"]) for c in arc_cmds)
    assert tot_ee_dyaw >= math.radians(94.0)
    assert max(abs(c["wrist_yaw"]) for c in arc_cmds) <= float(rt.spec.wrist_yaw_max) - 0.05
    assert max(abs(wrap_angle(c["base"][2] - math.pi / 2.0)) for c in arc_cmds) >= 0.12

    # Geometric guards & hollow L-counter
    sub_carc = _TrackedObject(
        id="e:subc", category="refrigerator", categories={"refrigerator": 0.9}, prompts=["refrigerator"],
        prompt_scores={"refrigerator": 0.9}, center=np.array([5.41, -1.56, 0.61]),
        size=np.array([1.04, 0.67, 0.92]), yaw=0.0, top_z=1.07, bottom_z=0.15,
        interior_z=None, rim_z=None, color="gray", affordances=["pullable"],
        confidence=0.9, uncertainty_m=0.01, last_seen=0.5,
    )
    assert _is_valid_vlm_annotation("fridge_door", "fridge_door", sub_carc) is False
    big_drw = _TrackedObject(
        id="e:bdrw", category="drawer", categories={"drawer": 0.9}, prompts=["drawer"],
        prompt_scores={"drawer": 0.9}, center=np.array([5.29, -3.02, 0.49]),
        size=np.array([0.37, 0.06, 0.24]), yaw=0.0, top_z=0.61, bottom_z=0.37,
        interior_z=None, rim_z=None, color="white", affordances=["pullable"],
        confidence=0.9, uncertainty_m=0.01, last_seen=0.5,
    )
    assert _is_valid_vlm_annotation("start_button", "start button", big_drw) is False
    upper_cab = _TrackedObject(
        id="e:ucab", category="cabinet", categories={"cabinet": 0.9}, prompts=["cabinet"],
        prompt_scores={"cabinet": 0.9}, center=np.array([3.11, -0.27, 1.55]),
        size=np.array([0.45, 0.21, 0.28]), yaw=0.0, top_z=1.69, bottom_z=1.41,
        interior_z=None, rim_z=None, color="blue", affordances=["pullable"],
        confidence=0.9, uncertainty_m=0.01, last_seen=0.5,
    )
    assert _is_valid_vlm_annotation("left_drawer", "left drawer", upper_cab) is False

    rt.objects.clear()
    back_xs = np.linspace(1.85, 4.80, 16)
    back_leg = np.stack([back_xs, np.full_like(back_xs, -0.55), np.full_like(back_xs, 0.90)], axis=1)
    side_ys = np.linspace(-2.25, -0.55, 14)
    side_leg = np.stack([np.full_like(side_ys, 4.65), side_ys, np.full_like(side_ys, 0.90)], axis=1)
    rt.objects["e:lctr"] = _TrackedObject(
        id="e:lctr", category="counter", categories={"counter": 0.9}, prompts=["counter"],
        prompt_scores={"counter": 0.9}, center=np.array([3.34, -1.40, 0.46]),
        size=np.array([3.00, 1.79, 0.92]), yaw=0.0, top_z=0.92, bottom_z=0.0,
        interior_z=None, rim_z=None, color="beige", affordances=["support-surface"],
        confidence=0.9, uncertainty_m=0.01, last_seen=0.5, points=np.vstack([back_leg, side_leg]),
    )
    supp_l = rt._support_footprints_xy()
    assert len(supp_l) >= 4
    assert rt._base_clears_supports(1.78, -1.19, math.pi / 2.0, supp_l, clearance=0.05, rotation_safe=True) is True

    # Tall vertical door -> cabinet_door; overhanging counter drawer handle; spatial side ranking; open microwave vs button; bleed core clip
    tall_drw_pts, tall_drw_cols = _box_points_grid((3.10, -0.60, 0.46), (0.21, 0.02, 0.74), step=0.05)
    rec_td = rt._compute_instance_record(
        {"left drawer": 0.85, "drawer": 0.90}, {"left drawer": "left_drawer", "drawer": "drawer"},
        tall_drw_pts, tall_drw_cols, 1.0, 0.0, "head_camera",
    )
    assert rec_td is not None and rec_td["category"] == "cabinet_door"

    rt.objects.clear()
    rt.odometry = {"x": 3.44, "y": -1.16, "yaw": math.pi / 2.0}
    ctr_pts, _ = _box_points_grid((3.35, -0.42, 0.89), (1.40, 0.46, 0.04), step=0.05)
    rt.objects["e:ctr_ov"] = _TrackedObject(
        id="e:ctr_ov", category="counter", categories={"counter": 0.95}, prompts=["counter"],
        prompt_scores={"counter": 0.95}, center=np.array([3.35, -0.42, 0.89]),
        size=np.array([1.40, 0.46, 0.04]), yaw=0.0, top_z=0.91, bottom_z=0.87,
        interior_z=None, rim_z=None, color="gray", affordances=["support-surface"],
        confidence=0.95, uncertainty_m=0.01, last_seen=0.5, points=ctr_pts,
    )
    px_d, pz_d = np.meshgrid(np.linspace(3.26, 3.66, 12), np.linspace(0.695, 0.890, 10))
    face_pts = np.stack([px_d.ravel(), np.full(px_d.size, -0.610), pz_d.ravel()], axis=1)
    hx_d = np.linspace(3.40, 3.52, 8)
    hdl_pts = np.stack([hx_d, np.full(hx_d.size, -0.642), np.full(hx_d.size, 0.782)], axis=1)
    lx_d = np.linspace(3.26, 3.66, 12)
    lip_pts = np.stack([lx_d, np.full(lx_d.size, -0.655), np.full(lx_d.size, 0.885)], axis=1)
    drw_lip = _TrackedObject(
        id="e:drw_right", category="drawer", categories={"drawer": 1.0}, prompts=["drawer", "left drawer"],
        prompt_scores={"drawer": 1.0, "left drawer": 0.30},
        center=np.array([3.46, -0.625, 0.793]), size=np.array([0.41, 0.06, 0.20]),
        yaw=0.0, top_z=0.893, bottom_z=0.694, interior_z=None, rim_z=None,
        color="beige", affordances=["pullable"], confidence=1.0, uncertainty_m=0.01, last_seen=0.5,
        points=np.vstack([face_pts, hdl_pts, lip_pts]),
    )
    drw_left = _TrackedObject(
        id="e:drw_left", category="drawer", categories={"drawer": 1.0}, prompts=["drawer"],
        prompt_scores={"drawer": 1.0}, center=np.array([2.92, -0.620, 0.780]), size=np.array([0.40, 0.05, 0.14]),
        yaw=0.0, top_z=0.850, bottom_z=0.710, interior_z=None, rim_z=None,
        color="beige", affordances=["pullable"], confidence=1.0, uncertainty_m=0.01, last_seen=0.5,
    )
    d_far = _TrackedObject(
        id="e:far_l", category="drawer", categories={"drawer": 0.9}, prompts=["drawer"],
        prompt_scores={"drawer": 0.9}, center=np.array([1.26, -0.60, 0.58]),
        size=np.array([0.50, 0.05, 0.16]), yaw=0.0, top_z=0.66, bottom_z=0.50,
        interior_z=None, rim_z=None, color="purple", affordances=["pullable"], confidence=0.9, uncertainty_m=0.01, last_seen=0.5,
    )
    rt.objects["e:drw_right"] = drw_lip
    rt.objects["e:drw_left"] = drw_left
    rt.objects["e:far_l"] = d_far
    _, _, h_lip_z, _, _ = rt._select_front_point(drw_lip, prefer_protrusion=True)
    assert 0.75 <= h_lip_z <= 0.82
    cands_ld = rt.candidates({"name": "left drawer", "limit": 5})["candidates"]
    assert cands_ld and cands_ld[0]["id"] == "e:drw_left"
    qry_ld = rt.query(category="left drawer")
    assert qry_ld and qry_ld[0]["id"] == "e:drw_left"
    _, s_ranks = rt._spatial_side_ranks([d_far, drw_left, drw_lip], "left drawer")
    assert "e:drw_left" in s_ranks and "e:far_l" not in s_ranks

    mw_obj = _TrackedObject(
        id="e:mw", category="microwave", categories={"microwave": 0.9}, prompts=["microwave"],
        prompt_scores={"microwave": 0.9}, center=np.array([4.6, -2.1, 1.4]),
        size=np.array([0.68, 0.05, 0.27]), yaw=0.0, top_z=1.54, bottom_z=1.27,
        interior_z=None, rim_z=None, color="black", affordances=["pullable", "pressable"],
        confidence=0.9, uncertainty_m=0.01, last_seen=0.5,
    )
    btn_obj = _TrackedObject(
        id="e:btn", category="button", categories={"button": 0.9}, prompts=["button"],
        prompt_scores={"button": 0.9}, center=np.array([4.85, -2.1, 1.35]),
        size=np.array([0.04, 0.02, 0.04]), yaw=0.0, top_z=1.37, bottom_z=1.33,
        interior_z=None, rim_z=None, color="gray", affordances=["pressable"],
        confidence=0.9, uncertainty_m=0.01, last_seen=0.5,
    )
    assert _is_pure_pressable_obj(mw_obj) is False
    assert _is_pure_pressable_obj(btn_obj) is True

    bleed_door_pts, _ = _box_points_grid((2.724, -0.391, 1.554), (0.793, 0.035, 0.298), step=0.04)
    bleed_pts = np.vstack([bleed_door_pts, np.array([[2.10, -0.446, 1.58], [2.10, -0.45, 1.58], [2.10, -0.442, 1.58]])])
    bleed_door = _TrackedObject(
        id="e:bleed", category="cabinet_door", categories={"cabinet_door": 0.95}, prompts=["cabinet door"],
        prompt_scores={"cabinet door": 0.95}, center=np.array([2.724, -0.391, 1.554]),
        size=np.array([0.793, 0.035, 0.298]), yaw=0.0, top_z=1.703, bottom_z=1.405,
        interior_z=None, rim_z=None, color="blue", affordances=["pullable"],
        confidence=0.95, uncertainty_m=0.01, last_seen=0.5, points=bleed_pts,
    )
    rt.objects.clear()
    rt.odometry = {"x": 2.95, "y": -1.01, "yaw": math.pi / 2.0}
    bhx, _, _, _, _ = rt._select_front_point(bleed_door, prefer_protrusion=True)
    assert bhx >= 2.28


def test_explore_zero_turn_early_exit_progressive_sweep_and_body_stop(monkeypatch, tmp_path):
    """Verify ego_explore uses 0 turns when wrist/head sees objects, sweeps (+35,-35,+90,-90) stopping early, and aborts cleanly on body_stop."""
    class _ExploreLink:
        def __init__(self, *, visible_yaws_deg: set[float] | None = None, block_ev: threading.Event | None = None):
            self.t = 0.0
            self.odom = {"x": 0.0, "y": 0.0, "yaw": 0.0}
            self.joints = {"lift": 0.85, "reach": 0.45, "wrist_yaw": 0.0, "wrist_roll": 0.0, "wrist_pitch": 0.0}
            self.base_cmds: list[list[float]] = []
            self.visible_yaws_deg = visible_yaws_deg if visible_yaws_deg is not None else {0.0}
            self.block_ev = block_ev
            self.entered_rgbd = threading.Event()
            self.rgbd_cams_called: list[str] = []

        def sensors(self):
            return {
                "stamp": self.t,
                "imaging": "rgbd",
                "cameras": [{"id": "fetch_head"}, {"id": "fetch_hand"}],
                "odometry": dict(self.odom),
                "joints": dict(self.joints),
                "gripper": {"state": "open", "holding": False},
            }

        def proprioception(self):
            return {
                "stamp": self.t,
                "odometry": dict(self.odom),
                "joints": dict(self.joints),
                "gripper": {"state": "open", "holding": False},
            }

        def rgbd(self, cam_id):
            self.rgbd_cams_called.append(cam_id)
            if self.block_ev is not None:
                self.entered_rgbd.set()
                self.block_ev.wait(timeout=5.0)
            deg_now = round(math.degrees(wrap_angle(self.odom["yaw"])), 1)
            see_mug = cam_id == "fetch_hand" and any(
                abs(wrap_angle(math.radians(deg_now - target_d))) <= math.radians(6.0)
                for target_d in self.visible_yaws_deg
            )
            rgb = np.full((128, 128, 3), 211 if see_mug else 120, dtype=np.uint8)
            depth_mm = np.full((128, 128), 700, dtype=np.uint16)
            buf = io.BytesIO()
            np.savez_compressed(
                buf,
                camera=np.array(cam_id),
                rgb=rgb,
                depth=depth_mm,
                fovy=np.float32(60.0),
                header=np.array(json.dumps(self.proprioception())),
            )
            return buf.getvalue()

        def command(self, cmd):
            if "base" in cmd:
                b = [float(x) for x in cmd["base"]]
                self.base_cmds.append(b)
                self.odom = {"x": b[0], "y": b[1], "yaw": wrap_angle(b[2])}
            return {"ok": True, "t": self.t}

        def wait_until(self, t_target):
            self.t = float(t_target)
            return self.t

    def _wire_mug_seg(rt_inst: UniversalEgoRuntime) -> None:
        mug_mask = np.zeros((128, 128), dtype=bool)
        mug_mask[44:84, 44:84] = True
        monkeypatch.setattr(rt_inst, "_sam_client", lambda: object())
        monkeypatch.setattr(
            rt_inst,
            "_run_sam3_chunked",
            lambda rgb_in, prompts, th, **kw: (
                (rt_inst._check_stop(bool(kw.get("abort_on_stop", False))))
                or ([("mug", 0.95, mug_mask)] if int(rgb_in[0, 0, 0]) == 211 else [])
            ),
        )

    # Case 1: Wrist camera ('fetch_hand') already sees mug at pose 0 -> 0 base turns!
    link0 = _ExploreLink(visible_yaws_deg={0.0})
    rt0 = UniversalEgoRuntime(link0, body="maniskill3-fetch", out_dir=tmp_path / "exp0")
    _wire_mug_seg(rt0)
    j0 = rt0.explore("agent-1")
    res0 = rt0.wait(j0["id"], timeout=10.0)
    assert res0["state"] == "succeeded"
    assert len(link0.base_cmds) == 0
    assert "fetch_head" in link0.rgbd_cams_called and "fetch_hand" in link0.rgbd_cams_called
    assert any(o.category == "mug" for o in rt0.objects.values())

    # Case 2: Nothing at 0 deg or +35 deg, mug appears at -35 deg -> progressive sweep stops at -35 deg (never turns +90 or 360)!
    link_sw = _ExploreLink(visible_yaws_deg={-35.0})
    rt_sw = UniversalEgoRuntime(link_sw, body="maniskill3-fetch", out_dir=tmp_path / "expsw")
    _wire_mug_seg(rt_sw)
    jsw = rt_sw.explore("agent-1")
    res_sw = rt_sw.wait(jsw["id"], timeout=10.0)
    assert res_sw["state"] == "succeeded"
    yaws_visited = [round(math.degrees(wrap_angle(b[2])), 0) for b in link_sw.base_cmds]
    assert yaws_visited == [35.0, -35.0]

    # Case 3: body_stop (stop_motion) cancels explore cleanly inside _refresh_perception in <1s without breaking observe()
    gate = threading.Event()
    link_stop = _ExploreLink(visible_yaws_deg={-90.0}, block_ev=gate)
    rt_stop = UniversalEgoRuntime(link_stop, body="maniskill3-fetch", out_dir=tmp_path / "expstop")
    _wire_mug_seg(rt_stop)
    jstop = rt_stop.explore("agent-1")
    assert link_stop.entered_rgbd.wait(timeout=2.0)
    t_s0 = time.monotonic()
    threading.Timer(0.05, gate.set).start()
    stop_res = rt_stop.stop_motion()
    dt_stop = time.monotonic() - t_s0
    res_stop = rt_stop.wait(jstop["id"], timeout=2.0)
    assert dt_stop < 1.0
    assert stop_res["stopped"] == jstop["id"]
    assert res_stop["state"] == "stopped"
    # Post-stop acquire_control/observe continues working without _SkillAborted leak
    link_stop.block_ev = None
    link_stop.visible_yaws_deg = {0.0}
    obs_after = rt_stop.observe()
    assert any(v["category"] == "mug" for v in obs_after["visible"])


def test_mobile_base_stall_guard_pick_and_open_close(tmp_path):
    """Verify stalled mobile base aborts pick and open/close cleanly with diagnostics when target is out of reach."""
    from steward.ego.universal_runtime import _TrackedObject

    class _StallBaseLink:
        def __init__(self, *, allow_move: bool = False):
            self.t = 0.0
            self.odom = {"x": 0.0, "y": 0.0, "yaw": 0.0}
            self.joints = {"lift": 0.85, "reach": 0.25, "wrist_yaw": 0.0, "wrist_roll": 0.0, "wrist_pitch": 0.0}
            self.arm_cmds: list[dict] = []
            self.gripper_cmds: list[str] = []
            self.allow_move = allow_move

        def proprioception(self):
            return {
                "stamp": self.t,
                "odometry": dict(self.odom),
                "joints": dict(self.joints),
                "gripper": {"state": "open", "holding": False},
            }

        def command(self, cmd):
            if "base" in cmd and self.allow_move:
                b = cmd["base"]
                self.odom = {"x": float(b[0]), "y": float(b[1]), "yaw": float(b[2])}
            if any(k in cmd for k in ("reach", "lift", "wrist_yaw", "wrist_pitch", "wrist_roll")):
                self.arm_cmds.append(dict(cmd))
            if "gripper" in cmd:
                self.gripper_cmds.append(str(cmd["gripper"]))
            return {"ok": True, "t": self.t}

        def wait_until(self, t_target):
            self.t = float(t_target)
            return self.t

    # Out-of-reach pick when mobile base stalls 1.35m from mug (eff_max ~ 0.81m -> threshold 0.93m)
    link_pk = _StallBaseLink(allow_move=False)
    rt_pk = UniversalEgoRuntime(link_pk, body="maniskill3-fetch", out_dir=tmp_path / "stall_pick")
    rt_pk.objects["e:mug_far"] = _TrackedObject(
        id="e:mug_far", category="mug", categories={"mug": 0.95}, prompts=["mug"],
        prompt_scores={"mug": 0.95}, center=np.array([1.35, 0.0, 0.85]),
        size=np.array([0.08, 0.08, 0.10]), yaw=0.0, top_z=0.90, bottom_z=0.80,
        interior_z=None, rim_z=None, color="red", affordances=["graspable"],
        confidence=0.95, uncertainty_m=0.01, last_seen=0.0,
    )
    rcpt_pk = rt_pk.predict("pick", {"target": "e:mug_far"})
    jp = rt_pk.run(rcpt_pk["id"])
    res_pk = rt_pk.wait(jp["id"], timeout=10.0)
    assert res_pk["state"] == "failed"
    assert res_pk["postcondition"]["base_stalled"] is True
    assert res_pk["postcondition"]["base_to_target_m"] > res_pk["postcondition"]["arm_reach_max_m"] + 0.12
    assert "base_stalled=True" in res_pk["message"]
    assert len(link_pk.arm_cmds) == 0 and len(link_pk.gripper_cmds) == 0

    # Out-of-reach open when mobile base stalls 1.40m from cabinet door
    link_op = _StallBaseLink(allow_move=False)
    rt_op = UniversalEgoRuntime(link_op, body="maniskill3-fetch", out_dir=tmp_path / "stall_open")
    rt_op.objects["e:door_far"] = _TrackedObject(
        id="e:door_far", category="cabinet_door", categories={"cabinet_door": 0.95}, prompts=["cabinet door"],
        prompt_scores={"cabinet door": 0.95}, center=np.array([1.40, 0.0, 0.90]),
        size=np.array([0.04, 0.42, 0.50]), yaw=0.0, top_z=1.15, bottom_z=0.65,
        interior_z=None, rim_z=None, color="blue", affordances=["pullable"],
        confidence=0.95, uncertainty_m=0.01, last_seen=0.0,
    )
    rcpt_op = rt_op.predict("open", {"target": "e:door_far"})
    jo = rt_op.run(rcpt_op["id"])
    res_op = rt_op.wait(jo["id"], timeout=10.0)
    assert res_op["state"] == "failed"
    assert res_op["postcondition"]["base_stalled"] is True
    assert res_op["postcondition"]["base_to_target_m"] > res_op["postcondition"]["arm_reach_max_m"] + 0.12
    assert len(link_op.arm_cmds) == 0

    # Near-reach control: stalled drive within eff_max + 0.12m still proceeds into arm execution
    link_near = _StallBaseLink(allow_move=False)
    rt_near = UniversalEgoRuntime(link_near, body="maniskill3-fetch", out_dir=tmp_path / "stall_near")
    rt_near.objects["e:mug_near"] = _TrackedObject(
        id="e:mug_near", category="mug", categories={"mug": 0.95}, prompts=["mug"],
        prompt_scores={"mug": 0.95}, center=np.array([0.85, 0.0, 0.85]),
        size=np.array([0.08, 0.08, 0.10]), yaw=0.0, top_z=0.90, bottom_z=0.80,
        interior_z=None, rim_z=None, color="red", affordances=["graspable"],
        confidence=0.95, uncertainty_m=0.01, last_seen=0.0,
    )
    rcpt_nr = rt_near.predict("pick", {"target": "e:mug_near"})
    jn = rt_near.run(rcpt_nr["id"])
    res_nr = rt_near.wait(jn["id"], timeout=10.0)
    assert not res_nr["postcondition"].get("base_stalled")
    assert len(link_near.arm_cmds) > 0 and len(link_near.gripper_cmds) > 0


def test_ego_pixel_to_3d_and_move_tcp_delta_routes(tmp_path):
    """Verify POST /ego/pixel-to-3d unprojection accuracy/guards and POST /ego/move-tcp-delta bounded TCP recovery."""
    from steward.ego.server import ego_api
    from steward.net import HttpError

    port = _MockRobotPort("maniskill3-fetch", [("fetch_head", 128, 128, 60.0), ("fetch_hand", 128, 128, 60.0)], [])
    r_url = port.start()
    try:
        link = DirectRobotLink(r_url)
        runtime = UniversalEgoRuntime(link, out_dir=tmp_path / "atomic_routes", body="maniskill3-fetch")
        api = ego_api(runtime, port=0)
        api.start()
        try:
            # 1. Exact depth unprojection on center pixel & non-center pixel + 'head_camera' alias
            depth_d = 1.25
            h, w, fovy = 128, 128, 60.0
            f = (h / 2.0) / math.tan(math.radians(fovy) / 2.0)
            u_off, v_off = 80, 50
            depth_arr = np.full((h, w), depth_d, dtype=np.float32)
            depth_arr[0, 0] = float("nan")
            runtime._last_rgbd["fetch_head"] = {
                "rgb": np.zeros((h, w, 3), dtype=np.uint8),
                "depth": depth_arr,
                "fovy": fovy,
                "header": {"stamp": 0.0, "odometry": dict(port.odometry), "joints": dict(port.joints)},
            }
            cam_pose = runtime._camera_pose("fetch_head", joints=port.joints, odometry=port.odometry)
            local_exp = np.array([
                depth_d,
                -(u_off - (w - 1) / 2.0) * depth_d / f,
                -(v_off - (h - 1) / 2.0) * depth_d / f,
            ], dtype=np.float64)
            world_exp = matrix_from_quat(cam_pose["q"]) @ local_exp + np.asarray(cam_pose["p"], dtype=np.float64)

            p3d = call("POST", f"{api.url}/ego/pixel-to-3d", {"camera": "head_camera", "u": u_off, "v": v_off, "refresh": False})
            assert p3d["ok"] is True
            assert p3d["camera"] == "fetch_head"
            assert abs(p3d["depth_m"] - depth_d) < 1e-3
            assert np.allclose(p3d["point_map"], world_exp, atol=2e-3)

            # Invalid NaN depth & out-of-bounds return ok=False cleanly
            bad_nan = call("POST", f"{api.url}/ego/pixel-to-3d", {"camera": "fetch_head", "u": 0, "v": 0, "refresh": False})
            assert bad_nan["ok"] is False and bad_nan["point_map"] is None
            bad_oob = call("POST", f"{api.url}/ego/pixel-to-3d", {"camera": "fetch_head", "u": 200, "v": 10, "refresh": False})
            assert bad_oob["ok"] is False and bad_oob["point_map"] is None

            # 2. Bounded /ego/move-tcp-delta executes small delta without driving base
            port.joints["lift"] = 0.85
            port.joints["reach"] = 0.50
            port.target_joints = dict(port.joints)
            base_before = dict(port.odometry)
            mv_res = call("POST", f"{api.url}/ego/move-tcp-delta", {"dx": 0.04, "dy": 0.0, "dz": 0.05})
            assert mv_res["ok"] is True
            assert abs(mv_res["delta_achieved"][0] - 0.04) <= 0.015
            assert abs(mv_res["delta_achieved"][2] - 0.05) <= 0.015
            assert math.hypot(port.odometry["x"] - base_before["x"], port.odometry["y"] - base_before["y"]) < 1e-4

            # Oversized delta (|d| > 0.15m) rejected with HTTP 409 and sends no commands
            cmds_before = len(port.commands)
            with pytest.raises(HttpError) as exc_info:
                call("POST", f"{api.url}/ego/move-tcp-delta", {"dx": 0.12, "dy": 0.12, "dz": 0.0})
            assert exc_info.value.status == 409
            assert len(port.commands) == cmds_before
        finally:
            api.stop()
            runtime.stop()
    finally:
        port.stop()


def test_dual_camera_distinct_wrist_fallback_never_collides_entity_ids(monkeypatch, tmp_path):
    """Dual-camera fusion and wrist fallback preserve primary e:1 and assign a fresh ID to spatially distinct (>0.04m) objects."""
    from steward.ego.vlm_grounder import VlmBoxAnnotation, VlmConfig, VlmGroundResult

    scene_objs = [
        {
            "mask_key": "red cube",
            "center": (1.05, -0.03, 1.02),
            "size": (0.07, 0.07, 0.07),
            "rgb": (220, 40, 40),
            "sam_scores": {"cube": 0.91},
        },
        {
            "mask_key": "green cube",
            "center": (1.05, 0.03, 1.02),
            "size": (0.07, 0.07, 0.07),
            "rgb": (40, 200, 40),
            "sam_scores": {"cube": 0.90},
        },
    ]
    port = _MockRobotPort(
        "maniskill3-fetch",
        [("fetch_head", 160, 160, 75.0), ("fetch_hand", 160, 160, 75.0)],
        scene_objs,
    )
    port.joints["lift"] = 0.85
    port.joints["reach"] = 0.35
    port.target_joints = dict(port.joints)

    r_url = port.start()
    try:
        link = DirectRobotLink(r_url)
        rt = UniversalEgoRuntime(link, out_dir=tmp_path / "dual_cam_vlm", body="maniskill3-fetch")
        try:
            head_pose = port._cam_pose("fetch_head")
            hand_pose = port._cam_pose("fetch_hand")
            rgb_head, _, masks_head = _render_objects_rgbd(head_pose, 160, 160, 75.0, scene_objs)
            rgb_hand, _, masks_hand = _render_objects_rgbd(hand_pose, 160, 160, 75.0, scene_objs)
            assert int(masks_head["red cube"].sum()) >= 8 and int(masks_hand["green cube"].sum()) >= 8

            monkeypatch.setattr(VlmConfig, "from_env", classmethod(lambda cls: VlmConfig(base_url="http://127.0.0.1:1", model="mock-vlm")))
            monkeypatch.setattr(rt, "_sam_client", lambda: object())

            def _fake_sam3(rgb_in, prompts, threshold, **kw):
                if np.array_equal(rgb_in, rgb_head):
                    # Primary head view sees only the red cube; green cube is missed here.
                    return [("cube", 0.92, masks_head["red cube"])] if "cube" in prompts else []
                if np.array_equal(rgb_in, rgb_hand):
                    # Wrist camera sees green cube only on targeted rescan (threshold <= 0.18).
                    if float(threshold) <= 0.18:
                        return [("cube", 0.91, masks_hand["green cube"])]
                return []

            monkeypatch.setattr(rt, "_run_sam3_chunked", _fake_sam3)

            vlm_calls: list[tuple[list[str], list[str]]] = []

            def _fake_vlm_ground(rgb_in, som_boxes, req_prompts, **kw):
                eids = [b.entity_id for b in som_boxes]
                vlm_calls.append((eids, [b.category for b in som_boxes]))
                if np.array_equal(rgb_in, rgb_head):
                    return VlmGroundResult(
                        annotations={
                            som_boxes[0].entity_id: VlmBoxAnnotation(label="red cube", color="red", note="red cube")
                        },
                        missing_prompts=("green cube",),
                    )
                if np.array_equal(rgb_in, rgb_hand):
                    # Even if wrist call ever saw an already-verified head cube, it must not overwrite it;
                    # for any newly spawned wrist detection it grounds green cube cleanly.
                    anns = {}
                    for b in som_boxes:
                        anns[b.entity_id] = VlmBoxAnnotation(label="green cube", color="green", note="green cube")
                    return VlmGroundResult(annotations=anns, missing_prompts=())
                return VlmGroundResult(annotations={}, missing_prompts=())

            monkeypatch.setattr(rt._vlm_grounder, "ground", _fake_vlm_ground)

            obs = rt.observe({"prompts": ["red cube", "green cube"]})
            assert obs["visible"]
            objs_by_id = {o["id"]: o for o in rt.summary()["objects"]}
            assert len(objs_by_id) == 2
            assert objs_by_id["e:1"]["category"] == "red_cube"
            green_objs = [o for o in objs_by_id.values() if o["category"] == "green_cube"]
            assert len(green_objs) == 1
            assert green_objs[0]["id"] != "e:1"
            assert float(np.linalg.norm(
                np.asarray(objs_by_id["e:1"]["position"]) - np.asarray(green_objs[0]["position"])
            )) > 0.04
            # Verify primary e:1 was never overwritten by a wrist fallback call
            assert not any("e:1" in eids for eids in [c[0] for c in vlm_calls[1:]])

            # Explicit adversarial check: even if _apply_vlm_grounding is forced onto secondary wrist cam (fetch_hand)
            # and returns "green cube" for e:1, e:1 stays "red_cube" (never overwritten).
            rt._apply_vlm_grounding(
                {"fetch_hand": (rgb_hand, hand_pose, 75.0)},
                [rt.objects["e:1"]],
                ["red cube", "green cube"],
                {"red cube": "red_cube", "green cube": "green_cube"},
                threshold=0.20,
                allow_rescan=True,
            )
            assert rt.objects["e:1"].category == "red_cube"
            assert rt.objects["e:1"].color == "red"

            # Negative control: re-observing the SAME red cube on fetch_hand within <= 0.04m merges cleanly into e:1
            e1_obj = rt.objects["e:1"]
            same_c = e1_obj.center + np.array([0.0, 0.012, 0.0], dtype=float)
            same_sz = e1_obj.size.copy()
            same_rec = {
                "category": "cube",
                "categories": {"cube": 0.90},
                "confidence": 0.90,
                "prompts": ["cube"],
                "prompt_scores": {"cube": 0.90},
                "center": same_c,
                "size": same_sz,
                "yaw": 0.0,
                "top_z": float(same_c[2] + 0.5 * same_sz[2]),
                "bottom_z": float(same_c[2] - 0.5 * same_sz[2]),
                "interior_z": None,
                "rim_z": None,
                "color": "red",
                "affordances": ["graspable"],
                "range": 0.35,
                "camera": "fetch_hand",
                "uncertainty_m": 0.01,
                "points": np.array([same_c], dtype=float),
            }
            merged = rt._fuse_frame_instances([same_rec], 1.0)
            assert [m.id for m in merged] == ["e:1"]
            assert len(rt.objects) == 2
        finally:
            rt.stop()
    finally:
        port.stop()


def test_mobile_pick_post_grasp_lift_clearance_with_headroom(tmp_path):
    """Verify RBY1M extended counter reach (~0.80m) and clean mobile post-grasp lift clearance (>=0.14-0.16m)."""
    from steward.ego.universal_runtime import _TrackedObject

    # 1. Verify RBY1M regenerated envelope reaches counter objects at 0.76m with bumper stalled at counter front
    port_rby = _MockRobotPort(
        "molmospaces-rby1m",
        [("head_camera", 128, 128, 60.0)],
        [],
        odom_max_x=0.0,
    )
    url_rby = port_rby.start()
    try:
        link_rby = DirectRobotLink(url_rby)
        rt_rby = UniversalEgoRuntime(link_rby, out_dir=tmp_path / "rby_reach", body="molmospaces-rby1m")
        try:
            assert rt_rby.spec.reach_max == pytest.approx(0.82, abs=1e-4)
            assert rt_rby._effective_reach_max(0.90) >= 0.78

            # Bowl 0.76m forward (+0.0 lateral offset = -0.22) on a 0.90m counter; Round 1 capped at 0.565m!
            bowl_ctr = (0.76, float(rt_rby.spec.lateral), 0.90)
            bowl_pts, _ = _box_points_grid(bowl_ctr, (0.18, 0.18, 0.08), hollow_interior_z=0.87, step=0.02)
            rt_rby.objects["e:bowl"] = _TrackedObject(
                id="e:bowl", category="bowl", categories={"bowl": 0.96}, prompts=["bowl"],
                prompt_scores={"bowl": 0.96}, center=np.array(bowl_ctr, dtype=float),
                size=np.array([0.18, 0.18, 0.08], dtype=float), yaw=0.0,
                top_z=0.94, bottom_z=0.86, interior_z=0.87, rim_z=0.94,
                color="white", affordances=["graspable", "support-surface", "container"],
                confidence=0.96, uncertainty_m=0.01, last_seen=0.0, points=bowl_pts,
            )
            rcpt = rt_rby.predict("pick", {"target": "e:bowl"})
            job = rt_rby.run(rcpt["id"])
            res = rt_rby.wait(job["id"], timeout=15.0)
            assert res["state"] == "succeeded"
            assert res["postcondition"]["holding"] is True
            assert res["postcondition"]["lifted_dz_m"] >= 0.16
        finally:
            rt_rby.stop()
    finally:
        port_rby.stop()

    # 2. If the first upward lift stalls short at +0.105m (mimicking PickTask collision sag),
    #    post-grasp clearance lift drives it cleanly above >=0.14-0.16m when lift headroom permits.
    port_clr = _MockRobotPort("maniskill3-fetch", [("fetch_head", 128, 128, 60.0)], [])
    short_lift_once = {"armed": True}
    orig_step = port_clr._step_physics

    def _step_with_short_first_lift(dt: float) -> None:
        prev_l = float(port_clr.joints["lift"])
        orig_step(dt)
        if short_lift_once["armed"] and port_clr.holding and port_clr.joints["lift"] > prev_l:
            # Cap the very first post-close lift burst at ~0.105m above grasp (~0.90 -> 1.005)
            port_clr.joints["lift"] = min(float(port_clr.joints["lift"]), 1.005)
            if abs(float(port_clr.target_joints["lift"]) - float(port_clr.joints["lift"])) <= 0.08 and port_clr.joints["lift"] >= 1.005 - 1e-6:
                short_lift_once["armed"] = False

    port_clr._step_physics = _step_with_short_first_lift
    url_clr = port_clr.start()
    try:
        link_clr = DirectRobotLink(url_clr)
        rt_clr = UniversalEgoRuntime(link_clr, out_dir=tmp_path / "clr_lift", body="maniskill3-fetch")
        try:
            rt_clr.objects["e:bowl_clr"] = _TrackedObject(
                id="e:bowl_clr", category="bowl", categories={"bowl": 0.96}, prompts=["bowl"],
                prompt_scores={"bowl": 0.96}, center=np.array([0.65, 0.0, 0.90], dtype=float),
                size=np.array([0.18, 0.18, 0.08], dtype=float), yaw=0.0,
                top_z=0.94, bottom_z=0.86, interior_z=None, rim_z=None,
                color="white", affordances=["graspable"],
                confidence=0.96, uncertainty_m=0.01, last_seen=0.0,
            )
            rcpt_c = rt_clr.predict("pick", {"target": "e:bowl_clr"})
            job_c = rt_clr.run(rcpt_c["id"])
            res_c = rt_clr.wait(job_c["id"], timeout=15.0)
            assert res_c["state"] == "succeeded"
            assert res_c["postcondition"]["holding"] is True
            assert res_c["postcondition"]["lifted_dz_m"] >= 0.15
        finally:
            rt_clr.stop()
    finally:
        port_clr.stop()

    # 3. Tight lift ceiling (<0.16m headroom) clamps lift cleanly to lift_max
    port_cap = _MockRobotPort(
        "molmospaces-rby1m",
        [("head_camera", 128, 128, 60.0)],
        [],
        identity_extra={"arm": {"lift": [0.22, 1.00]}},
    )
    url_cap = port_cap.start()
    try:
        link_cap = DirectRobotLink(url_cap)
        rt_cap = UniversalEgoRuntime(
            link_cap,
            identity={"robotId": "robot-1", "embodiment": "molmospaces-rby1m", "arm": {"lift": [0.22, 1.00]}},
            out_dir=tmp_path / "clr_cap",
            body="molmospaces-rby1m",
        )
        try:
            rt_cap.objects["e:bowl_cap"] = _TrackedObject(
                id="e:bowl_cap", category="bowl", categories={"bowl": 0.96}, prompts=["bowl"],
                prompt_scores={"bowl": 0.96}, center=np.array([0.65, float(rt_cap.spec.lateral), 0.90], dtype=float),
                size=np.array([0.16, 0.16, 0.08], dtype=float), yaw=0.0,
                top_z=0.94, bottom_z=0.86, interior_z=None, rim_z=None,
                color="white", affordances=["graspable"],
                confidence=0.96, uncertainty_m=0.01, last_seen=0.0,
            )
            rcpt_cap = rt_cap.predict("pick", {"target": "e:bowl_cap"})
            job_cap = rt_cap.run(rcpt_cap["id"])
            res_cap = rt_cap.wait(job_cap["id"], timeout=15.0)
            assert res_cap["state"] == "succeeded"
            assert res_cap["postcondition"]["target_pos_after"][2] <= 1.00 + 0.015
        finally:
            rt_cap.stop()
    finally:
        port_cap.stop()


# ---------------------------------------------------------------------------
# Dual-Arm Support Tests (RoboTwin ALOHA-AgileX, ALOHA-ViperX, Mobile RBY1M)
# ---------------------------------------------------------------------------
class _MockDualArmPort:
    """Configurable HTTP Robot Port supporting dual TCP, RoboTwin joint+link, or ALOHA joint+side modes."""

    def __init__(
        self,
        body: str,
        *,
        mode: str = "tcp",  # "tcp" | "robotwin" | "aloha"
        cameras: list[tuple[str, int, int, float]] | None = None,
        close_holds_by_arm: dict[str, tuple[float, float, float]] | None = None,
        identity_extra: dict | None = None,
    ):
        self.body = body
        self.mode = mode
        self.cameras = cameras or [("head_camera", 128, 128, 60.0)]
        self.identity = {"robotId": "robot-1", "embodiment": body, **(identity_extra or {})}
        self.spec, self.robot_model = _build_body_spec(body, self.identity)
        self.odometry = {"x": 0.0, "y": 0.0, "yaw": 0.0}
        self.target_odom = dict(self.odometry)
        self.t = 0.0
        self.clock_waits = 0
        self.commands: list[dict] = []
        self.rejected_commands: list[tuple[dict, str]] = []
        self.close_holds_by_arm = dict(close_holds_by_arm or {})
        self.gripper_closed = {"left": False, "right": False}
        self.holding = {"left": False, "right": False}

        if mode == "robotwin":
            self.joints = {f"fl_joint{i}": 0.0 for i in range(1, 7)}
            self.joints.update({f"fr_joint{i}": 0.0 for i in range(1, 7)})
            self.target_joints = dict(self.joints)
            self.tcp = {
                "left": np.array([0.4562, 0.297, 0.885], float),
                "right": np.array([0.4572, -0.3063, 0.885], float),
            }
        elif mode == "aloha":
            self.joints = {
                "vx300s_left/waist": 0.0, "vx300s_left/shoulder": 0.0, "vx300s_left/elbow": 0.0,
                "vx300s_left/forearm_roll": 0.0, "vx300s_left/wrist_angle": 0.0, "vx300s_left/wrist_rotate": 0.0,
                "vx300s_left/left_finger": 0.04, "vx300s_left/right_finger": 0.04,
                "vx300s_right/waist": 0.0, "vx300s_right/shoulder": 0.0, "vx300s_right/elbow": 0.0,
                "vx300s_right/forearm_roll": 0.0, "vx300s_right/wrist_angle": 0.0, "vx300s_right/wrist_rotate": 0.0,
                "vx300s_right/left_finger": 0.04, "vx300s_right/right_finger": 0.04,
            }
            self.target_joints = dict(self.joints)
            self.tcp = {
                "left": np.array([0.35, 0.25, 0.85], float),
                "right": np.array([0.35, -0.25, 0.85], float),
            }
        else:
            ml = self.spec.arm_mounts.get("left", (self.spec.tool_offset, 0.25, self.spec.home_lift))
            mr = self.spec.arm_mounts.get("right", (self.spec.tool_offset, -0.25, self.spec.home_lift))
            self.joints = {}
            self.target_joints = {}
            self.tcp = {
                "left": np.array([ml[0] + self.spec.home_reach, ml[1], self.spec.home_lift], float),
                "right": np.array([mr[0] + self.spec.home_reach, mr[1], self.spec.home_lift], float),
            }
        self.target_tcp = {k: v.copy() for k, v in self.tcp.items()}
        self.httpd: HTTPServer | None = None
        self.thread: threading.Thread | None = None
        self.url = ""

    def _fk_tcp_map(self, side: str) -> np.ndarray:
        if self.mode == "robotwin":
            dummy = UniversalEgoRuntime.__new__(UniversalEgoRuntime)
            dummy.estimator = type("_Est", (), {"robot_model": self.robot_model})()
            dummy._joint_tree = UniversalEgoRuntime._index_joint_tree(self.robot_model)
            poses = dummy._link_poses(joints=self.joints, odometry=self.odometry)
            flange = "model/fl_link6" if side == "left" else "model/fr_link6"
            tcp_p = pose_compose(poses[flange], {"p": [0.12, 0.0, 0.0], "q": [1.0, 0.0, 0.0, 0.0]})["p"]
            return np.asarray(tcp_p, dtype=float)
        if self.mode == "aloha":
            prefix = "vx300s_left/" if side == "left" else "vx300s_right/"
            waist = self.joints[f"{prefix}waist"]
            sh = self.joints[f"{prefix}shoulder"]
            elb = self.joints[f"{prefix}elbow"]
            l1, l2 = 0.28, 0.28
            r_hor = l1 * math.cos(sh) + l2 * math.cos(sh + elb)
            rz = l1 * math.sin(sh) + l2 * math.sin(sh + elb)
            rx = r_hor * math.cos(waist)
            ry = r_hor * math.sin(waist)
            lat = 0.25 if side == "left" else -0.25
            return np.array([self.spec.tool_offset + rx, lat + ry, self.spec.home_lift + rz], float)
        return self.tcp[side]

    def _step_physics(self, dt: float) -> None:
        self.t += max(0.01, float(dt))
        for k in ("x", "y", "yaw"):
            cur, tgt = self.odometry[k], self.target_odom[k]
            step = 0.12 if k != "yaw" else 0.5
            diff = wrap_angle(tgt - cur) if k == "yaw" else (tgt - cur)
            self.odometry[k] = tgt if abs(diff) <= step else (
                wrap_angle(cur + math.copysign(step, diff)) if k == "yaw" else cur + math.copysign(step, diff)
            )
        for jn in list(self.joints):
            cur, tgt = self.joints[jn], self.target_joints[jn]
            diff = tgt - cur
            step = 0.35 if "finger" not in jn else 0.04
            self.joints[jn] = tgt if abs(diff) <= step else cur + math.copysign(step, diff)
        for side in ("left", "right"):
            diff_v = self.target_tcp[side] - self.tcp[side]
            d = float(np.linalg.norm(diff_v))
            if d <= 0.05:
                self.tcp[side] = self.target_tcp[side].copy()
            else:
                self.tcp[side] = self.tcp[side] + (diff_v / d) * 0.05

    def _grippers_payload(self) -> dict:
        if self.mode == "robotwin":
            return {
                f"{short}_link6": {
                    "state": "closed" if self.gripper_closed[side] else "open",
                    "holding": self.holding[side],
                    "openingM": 0.03 if self.holding[side] else (0.0 if self.gripper_closed[side] else 0.08),
                }
                for side, short in (("left", "L"), ("right", "R"))
            }
        if self.mode == "aloha":
            out = {}
            for side in ("left", "right"):
                prefix = f"vx300s_{side}/"
                fg = [self.joints[f"{prefix}left_finger"], self.joints[f"{prefix}right_finger"]]
                out[side] = {
                    "state": "closed" if self.gripper_closed[side] else "open",
                    "holding": None,  # Mimics aloha_port.py: inferred from fingerQpos!
                    "fingerQpos": fg,
                }
            return out
        return {
            side: {
                "state": "closed" if self.gripper_closed[side] else "open",
                "holding": self.holding[side],
            }
            for side in ("left", "right")
        }

    def _proprio(self) -> dict:
        hdr = {
            "stamp": round(self.t, 4),
            "episode": "dual-test-ep",
            "odometry": {**self.odometry, "sigma": {"pos": 0.0, "yaw": 0.0}},
            "joints": dict(self.joints),
            "grippers": self._grippers_payload(),
            "cameras": [{"id": cid, "intrinsics": {"width": w, "height": h, "fovy": fovy}}
                        for cid, w, h, fovy in self.cameras],
        }
        if self.mode == "tcp":
            hdr["tcp_left"] = [round(float(v), 5) for v in self.tcp["left"]]
            hdr["tcp_right"] = [round(float(v), 5) for v in self.tcp["right"]]
        elif self.mode == "aloha":
            hdr["gripper"] = hdr["grippers"]["left"]
        return hdr

    def _update_gripper_close(self, side: str, val: str) -> None:
        closed = str(val).lower() in ("close", "closed")
        self.gripper_closed[side] = closed
        if not closed:
            self.holding[side] = False
            if self.mode == "aloha":
                self.target_joints[f"vx300s_{side}/left_finger"] = 0.04
                self.target_joints[f"vx300s_{side}/right_finger"] = 0.04
                self.joints[f"vx300s_{side}/left_finger"] = 0.04
                self.joints[f"vx300s_{side}/right_finger"] = 0.04
            return
        cur_p = self._fk_tcp_map(side)
        tgt_p = self.close_holds_by_arm.get(side)
        if tgt_p is None:
            near = True
        else:
            near = bool(np.linalg.norm(cur_p - np.asarray(tgt_p, float)) <= 0.12)
        self.holding[side] = near
        if self.mode == "aloha":
            f_val = 0.015 if near else 0.002  # sum=0.030 > FINGER_HOLD_GAP_M(0.014) vs 0.004
            self.target_joints[f"vx300s_{side}/left_finger"] = f_val
            self.target_joints[f"vx300s_{side}/right_finger"] = f_val

    def start(self) -> str:
        port_obj = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def _send_json(self, code: int, obj: dict):
                raw = json.dumps(obj).encode()
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def _reject(self, body_d: dict, msg: str):
                port_obj.rejected_commands.append((dict(body_d), msg))
                return self._send_json(400, {"error": msg})

            def do_GET(self):
                path = urlparse(self.path).path
                if path == "/identity":
                    return self._send_json(200, port_obj.identity)
                if path in ("/sensors", "/sensors/proprioception"):
                    return self._send_json(200, port_obj._proprio())
                self.send_error(404)

            def do_POST(self):
                length = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(length) or b"{}")
                if self.path == "/command":
                    port_obj.commands.append(dict(body))
                    if port_obj.mode == "robotwin":
                        extra = set(body) - {"joints", "gripper", "base"}
                        if extra:
                            return self._reject(body, f"no RoboTwin action for {sorted(extra)}")
                        for jn, jv in (body.get("joints") or {}).items():
                            if jn in port_obj.target_joints:
                                port_obj.target_joints[jn] = float(jv)
                        if isinstance(body.get("gripper"), dict):
                            for gk, gv in body["gripper"].items():
                                side = "left" if ("l_" in gk.lower() or "fl_" in gk.lower() or gk.lower() == "l") else "right"
                                port_obj._update_gripper_close(side, str(gv))
                        return self._send_json(200, {"ok": True, "t": round(port_obj.t, 4)})

                    if port_obj.mode == "aloha":
                        extra = set(body) - {"joints", "gripper", "action"}
                        if extra:
                            return self._reject(body, f"not translatable to ALOHA action: {sorted(extra)}")
                        if isinstance(body.get("joints"), dict):
                            for jn, jv in body["joints"].items():
                                if jn not in port_obj.target_joints:
                                    return self._reject(body, f"unknown ALOHA joint: {jn}")
                                port_obj.target_joints[jn] = float(jv)
                        if "gripper" in body:
                            g = body["gripper"]
                            if not isinstance(g, dict) or not set(g).issubset({"left", "right"}):
                                return self._reject(body, "gripper must be dict keyed by left/right")
                            for side, gv in g.items():
                                port_obj._update_gripper_close(side, str(gv))
                        return self._send_json(200, {"ok": True, "t": round(port_obj.t, 4)})

                    if "base" in body:
                        bx, by, byaw = (float(v) for v in body["base"])
                        port_obj.target_odom = {"x": bx, "y": by, "yaw": wrap_angle(byaw)}
                    for side in ("left", "right"):
                        key = f"tcp_{side}"
                        if key in body:
                            arr = np.asarray(body[key], dtype=float)
                            if arr.shape == (4, 4):
                                p_w = pose_compose(
                                    {"p": [port_obj.odometry["x"], port_obj.odometry["y"], 0.0],
                                     "q": [math.cos(port_obj.odometry["yaw"] / 2), 0.0, 0.0, math.sin(port_obj.odometry["yaw"] / 2)]},
                                    {"p": arr[:3, 3].tolist(), "q": [1.0, 0.0, 0.0, 0.0]},
                                )["p"]
                                port_obj.target_tcp[side] = np.asarray(p_w, dtype=float)
                            else:
                                port_obj.target_tcp[side] = np.asarray(arr.ravel()[:3], dtype=float)
                        if f"gripper_{side}" in body:
                            port_obj._update_gripper_close(side, str(body[f"gripper_{side}"]))
                    return self._send_json(200, {"ok": True, "t": round(port_obj.t, 4)})

                if self.path == "/clock/wait":
                    port_obj.clock_waits += 1
                    until = body.get("until")
                    dt = 0.05 if until is None else max(0.01, float(until) - port_obj.t)
                    port_obj._step_physics(dt)
                    return self._send_json(200, {"t": round(port_obj.t, 4)})
                self.send_error(404)

        self.httpd = HTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.httpd.server_address[1]}"
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)
        self.thread.start()
        return self.url

    def stop(self):
        if self.httpd:
            self.httpd.shutdown()
            self.httpd.server_close()


def test_dual_arm_build_body_spec_and_dynamic_detection():
    """Verify dual-arm profile & proprioception detection without regressing single-arm embodiments."""
    from steward.ego.universal_runtime import _detect_dual_arm_from_header

    spec_rt, _ = _build_body_spec(
        "robotwin-aloha-agilex",
        {
            "robotId": "robot-1",
            "embodiment": "robotwin-aloha-agilex",
            "grippers": {"left": "fl_link6", "right": "fr_link6"},
            "action": "RoboTwin take_action(qpos, 14)",
        },
    )
    assert spec_rt.is_dual_arm is True
    assert spec_rt.selectable_arms == ("L", "R")
    assert spec_rt.arm_mounts["left"][1] > 0.20
    assert spec_rt.arm_mounts["right"][1] < -0.20
    assert spec_rt.arm_grippers == {"left": "fl_link6", "right": "fr_link6"}
    assert spec_rt.arm_joints["left"] == ("fl_joint1", "fl_joint2", "fl_joint3", "fl_joint4", "fl_joint5", "fl_joint6")
    assert spec_rt.arm_joints["right"] == ("fr_joint1", "fr_joint2", "fr_joint3", "fr_joint4", "fr_joint5", "fr_joint6")

    # Single-arm bodies must NOT be falsely promoted to dual-arm
    for single_body in ("molmospaces-rby1m", "maniskill3-fetch", "vlabench-franka", "robocasa-panda-omron"):
        spec_s, _ = _build_body_spec(single_body, {"robotId": "robot-1", "embodiment": single_body})
        assert spec_s.is_dual_arm is False
        assert spec_s.selectable_arms == ()

    # Single-gripper RBY1M header carrying inactive left_arm_*/right_arm_* joint encoders must stay single-arm
    det_single, _, _ = _detect_dual_arm_from_header({
        "joints": {"left_arm_0": 0.0, "right_arm_0": 0.0, "torso_0": 0.0},
        "grippers": {"gripper": {"state": "open", "holding": False}},
    })
    assert det_single is False

    # Port-level dual-arm headers (ALOHA ViperX and bimanual RBY1M) promote cleanly
    det_aloha, g_aloha, j_aloha = _detect_dual_arm_from_header({
        "joints": {"vx300s_left/waist": 0.0, "vx300s_left/shoulder": 0.0, "vx300s_right/waist": 0.0, "vx300s_right/shoulder": 0.0},
        "grippers": {"left": {"state": "open", "holding": None}, "right": {"state": "open", "holding": None}},
    })
    assert det_aloha is True
    assert g_aloha == {"left": "left", "right": "right"}
    assert j_aloha["left"][0].startswith("vx300s_left/") and j_aloha["right"][0].startswith("vx300s_right/")

    det_rby, g_rby, j_rby = _detect_dual_arm_from_header({
        "joints": {"left_arm_0": 0.0, "right_arm_0": 0.0},
        "grippers": {"left": {"state": "open", "holding": False}, "right": {"state": "open", "holding": False}},
    })
    assert det_rby is True
    assert g_rby == {"left": "left", "right": "right"}
    assert j_rby == {"left": ("left_arm_0",), "right": ("right_arm_0",)}

    spec_bi, _ = _build_body_spec(
        "molmospaces-rby1m",
        {
            "robotId": "robot-1",
            "embodiment": "molmospaces-rby1m",
            "grippers": {"left": "left_gripper", "right": "right_gripper"},
            "mounts": {"left": [0.22, 0.24, 1.05], "right": [0.22, -0.24, 1.05]},
        },
    )
    assert spec_bi.is_dual_arm is True
    assert spec_bi.selectable_arms == ("L", "R")
    assert spec_bi.arm_mounts["left"] == pytest.approx((0.22, 0.24, 1.05))
    assert spec_bi.arm_mounts["right"] == pytest.approx((0.22, -0.24, 1.05))


def test_dual_arm_auto_selection_proximity_and_holding(tmp_path):
    """Verify _select_arm_for_target respects explicit arm, empty-for-pick / holding-for-place, and rotated mounts."""
    port = _MockDualArmPort("robotwin-aloha-agilex", mode="robotwin")
    url = port.start()
    try:
        link = DirectRobotLink(url)
        rt = UniversalEgoRuntime(link, out_dir=tmp_path / "sel", body="robotwin-aloha-agilex")
        try:
            assert rt.is_dual_arm is True
            assert rt.selectable_arms == ("L", "R")

            # Empty hands: pick selects arm whose shoulder mount is closer in robot base frame
            assert rt._select_arm_for_target((0.45, 0.25, 0.85), action="pick") == "left"
            assert rt._select_arm_for_target((0.45, -0.25, 0.85), action="pick") == "right"

            # Explicit overrides (including 'L'/'R' aliases and invalid value check)
            assert rt._select_arm_for_target((0.45, 0.25, 0.85), requested_arm="R", action="pick") == "right"
            assert rt._select_arm_for_target((0.45, -0.25, 0.85), requested_arm="left", action="pick") == "left"
            with pytest.raises(ValueError, match="unknown arm"):
                rt._select_arm_for_target((0.45, 0.0, 0.85), requested_arm="middle", action="pick")

            # Holding bias: left holding -> pick prefers free right arm even for +Y target; place prefers left
            rt.holding_left = "e:cube_l"
            assert rt._select_arm_for_target((0.45, 0.30, 0.85), action="pick") == "right"
            assert rt._select_arm_for_target((0.45, 0.30, 0.85), action="open") == "right"
            assert rt._select_arm_for_target((0.45, 0.30, 0.85), action="press") == "right"
            assert rt._select_arm_for_target((0.45, -0.30, 0.85), action="place") == "left"

            # Right holding only -> pick prefers left; place prefers right
            rt.holding_left = None
            rt.holding_right = "e:cube_r"
            assert rt._select_arm_for_target((0.45, -0.30, 0.85), action="pick") == "left"
            assert rt._select_arm_for_target((0.45, 0.30, 0.85), action="place") == "right"

            # Rotated base (yaw = +90 deg): robot-left is map -X, robot-right is map +X
            rt.holding_right = None
            odom_rot = {"x": 1.0, "y": 2.0, "yaw": math.pi / 2.0}
            assert rt._select_arm_for_target((0.75, 2.45, 0.85), action="pick", base_odom=odom_rot) == "left"
            assert rt._select_arm_for_target((1.25, 2.45, 0.85), action="pick", base_odom=odom_rot) == "right"
        finally:
            rt.stop()
    finally:
        port.stop()


def test_dual_arm_tcp_dispatch_simultaneous_pick_place_press_move_tcp_delta_and_state(monkeypatch, tmp_path):
    """End-to-end dual-arm HTTP workflow: auto dual-pick, independent release, press/open/move_tcp_delta, and ego/state."""
    monkeypatch.setenv("STEWARD_EGO_ENGINE", "universal")
    from steward.ego.universal_runtime import _TrackedObject
    from steward.scene.validate import validate_ego

    port = _MockDualArmPort(
        "robotwin-aloha-agilex",
        mode="tcp",
        close_holds_by_arm={"left": (0.45, 0.28, 0.82), "right": (0.45, 0.18, 0.82)},
    )
    url = port.start()
    try:
        from steward.cli import _start_ego
        runtime, api = _start_ego(url, 0, tmp_path / "dual_tcp", body="robotwin-aloha-agilex")
        try:
            ident = call("GET", f"{api.url}/ego/identity")
            assert ident["arms"] == ["L", "R"]

            # Populate scene with 2 graspable cubes, 1 tray, 1 button, and 1 drawer
            def _mk(oid, cat, xyz, size=(0.045, 0.045, 0.045), aff=("graspable",)):
                cx, cy, cz = xyz
                sx, sy, sz = size
                pts, _ = _box_points_grid(xyz, size, step=0.01)
                runtime.objects[oid] = _TrackedObject(
                    id=oid, category=cat, categories={cat: 0.95}, prompts=[cat],
                    prompt_scores={cat: 0.95}, center=np.array(xyz, float),
                    size=np.array(size, float), yaw=0.0,
                    top_z=cz + sz / 2.0, bottom_z=cz - sz / 2.0,
                    interior_z=None, rim_z=None, color="red",
                    affordances=list(aff), confidence=0.95, uncertainty_m=0.01,
                    last_seen=0.0, points=pts,
                )

            _mk("e:cube_l", "cube", (0.45, 0.28, 0.82))
            _mk("e:cube_r", "cube", (0.45, 0.18, 0.82))
            _mk("e:cube_extra", "cube", (0.45, -0.25, 0.82))
            _mk("e:tray", "tray", (0.46, 0.0, 0.78), size=(0.24, 0.22, 0.04), aff=("support-surface", "container"))
            _mk("e:btn", "button", (0.44, -0.28, 0.84), size=(0.05, 0.05, 0.04), aff=("pressable",))
            _mk("e:drawer", "drawer", (0.46, -0.18, 0.80), size=(0.22, 0.22, 0.10), aff=("pullable",))

            # 1) Auto pick left-most cube -> chooses left, sends tcp_left + gripper_left
            cmd_idx0 = len(port.commands)
            rc1 = call("POST", f"{api.url}/ego/predict", {"skill": "pick", "params": {"target": "e:cube_l"}})
            assert rc1["feasible"] is True and rc1["plan"]["arm"] == "left"
            j1 = call("POST", f"{api.url}/skill/run", {"receipt": rc1["id"]})
            res1 = call("POST", f"{api.url}/skill/wait", {"job": j1["id"], "timeoutS": 15.0})
            assert res1["state"] == "succeeded"
            assert res1["postcondition"]["arm"] == "left"
            assert runtime.holding_left == "e:cube_l" and runtime.holding_right is None
            c1 = port.commands[cmd_idx0:]
            assert any("tcp_left" in c for c in c1) and any("gripper_left" in c for c in c1)
            assert not any("tcp_right" in c or "gripper_right" in c for c in c1)

            # 2) Auto pick 2nd cube (even at +0.18 Y!) -> auto picks free right arm simultaneously!
            cmd_idx1 = len(port.commands)
            rc2 = call("POST", f"{api.url}/ego/predict", {"skill": "pick", "params": {"target": "e:cube_r"}})
            assert rc2["feasible"] is True and rc2["plan"]["arm"] == "right"
            j2 = call("POST", f"{api.url}/skill/run", {"receipt": rc2["id"]})
            res2 = call("POST", f"{api.url}/skill/wait", {"job": j2["id"], "timeoutS": 15.0})
            assert res2["state"] == "succeeded"
            assert res2["postcondition"]["arm"] == "right"
            assert runtime.holding_left == "e:cube_l" and runtime.holding_right == "e:cube_r"
            c2 = port.commands[cmd_idx1:]
            assert any("tcp_right" in c for c in c2) and any("gripper_right" in c for c in c2)

            # 3) Verify /ego/state dual-arm stateVars/relations & /ego/summary
            st = call("GET", f"{api.url}/ego/state")
            assert st["mode"] == "ego" and st["self"] == "e:self"
            assert [e for e in validate_ego(st) if "stateVars" in e or "relations" in e] == []
            me_vars = next(e for e in st["entities"] if e["id"] == "e:self")["stateVars"]
            assert me_vars["holding"]["value"] is True
            assert me_vars["left_holding"]["value"] is True
            assert me_vars["right_holding"]["value"] is True
            assert me_vars["gripper"]["value"] == {
                "state": "closed",
                "holding": True,
                "left_holding": True,
                "right_holding": True,
                "left_held": "e:cube_l",
                "right_held": "e:cube_r",
            }
            attached_links = {
                r["a"]["entity"]: r["b"]["link"]
                for r in st["relations"]
                if r["type"] == "attached"
            }
            assert attached_links == {"e:cube_l": "fl_link6", "e:cube_r": "fr_link6"}

            summ = call("GET", f"{api.url}/ego/summary")
            assert summ["self"]["holdingLeft"] == "e:cube_l"
            assert summ["self"]["holdingRight"] == "e:cube_r"
            assert summ["self"]["holdingByGripper"] == {"fl_link6": "e:cube_l", "fr_link6": "e:cube_r"}
            assert summ["self"]["gripper"] == {"holding": True, "left_holding": True, "right_holding": True}

            # 4) 3rd pick while both grippers full fails feasibility cleanly
            rc_full = call("POST", f"{api.url}/ego/predict", {"skill": "pick", "params": {"target": "e:cube_extra"}})
            assert rc_full["feasible"] is False

            # 5) Explicit arm='right' place releases ONLY e:cube_r while keeping e:cube_l held!
            rc_pl_r = call("POST", f"{api.url}/ego/predict", {"skill": "place", "params": {"on": "e:tray", "arm": "right"}})
            assert rc_pl_r["feasible"] is True and rc_pl_r["plan"]["arm"] == "right"
            j_pl_r = call("POST", f"{api.url}/skill/run", {"receipt": rc_pl_r["id"]})
            res_pl_r = call("POST", f"{api.url}/skill/wait", {"job": j_pl_r["id"], "timeoutS": 15.0})
            assert res_pl_r["state"] == "succeeded"
            assert runtime.holding_right is None and runtime.holding_left == "e:cube_l"

            # 6) Free right arm runs press, close & move_tcp_delta; busy left arm rejects close
            rc_oc_bad = call("POST", f"{api.url}/ego/predict", {"skill": "close", "params": {"target": "e:drawer", "arm": "left"}})
            assert rc_oc_bad["feasible"] is False
            rc_cl = call("POST", f"{api.url}/ego/predict", {"skill": "close", "params": {"target": "e:drawer"}})
            assert rc_cl["feasible"] is True and rc_cl["plan"]["arm"] == "right"
            j_cl = call("POST", f"{api.url}/skill/run", {"receipt": rc_cl["id"]})
            res_cl = call("POST", f"{api.url}/skill/wait", {"job": j_cl["id"], "timeoutS": 15.0})
            assert res_cl["state"] == "succeeded" and res_cl["postcondition"]["arm"] == "right"

            rc_pr = call("POST", f"{api.url}/ego/predict", {"skill": "press", "params": {"target": "e:btn"}})
            assert rc_pr["feasible"] is True and rc_pr["plan"]["arm"] == "right"
            j_pr = call("POST", f"{api.url}/skill/run", {"receipt": rc_pr["id"]})
            res_pr = call("POST", f"{api.url}/skill/wait", {"job": j_pr["id"], "timeoutS": 15.0})
            assert res_pr["state"] == "succeeded" and res_pr["postcondition"]["arm"] == "right"

            d_left = call("POST", f"{api.url}/ego/move-tcp-delta", {"dx": 0.0, "dy": 0.0, "dz": -0.04, "arm": "left"})
            assert d_left["ok"] is True and d_left["arm"] == "left"
            assert d_left["delta_achieved"][2] == pytest.approx(-0.04, abs=0.015)
            d_right = call("POST", f"{api.url}/ego/move-tcp-delta", {"dx": 0.03, "dy": 0.0, "dz": 0.0, "arm": "R"})
            assert d_right["ok"] is True and d_right["arm"] == "right"
            assert d_right["delta_achieved"][0] == pytest.approx(0.03, abs=0.015)
            with pytest.raises(Exception):
                call("POST", f"{api.url}/ego/move-tcp-delta", {"dx": 0.01, "arm": "middle"})

            # 7) Auto place with only left arm holding selects left and empties both hands
            rc_pl_l = call("POST", f"{api.url}/ego/predict", {"skill": "place", "params": {"on": "e:tray"}})
            assert rc_pl_l["feasible"] is True and rc_pl_l["plan"]["arm"] == "left"
            j_pl_l = call("POST", f"{api.url}/skill/run", {"receipt": rc_pl_l["id"]})
            res_pl_l = call("POST", f"{api.url}/skill/wait", {"job": j_pl_l["id"], "timeoutS": 15.0})
            assert res_pl_l["state"] == "succeeded"
            assert runtime.holding_left is None and runtime.holding_right is None

            st_end = call("GET", f"{api.url}/ego/state")
            me_end = next(e for e in st_end["entities"] if e["id"] == "e:self")["stateVars"]
            assert me_end["holding"]["value"] is False
            assert me_end["left_holding"]["value"] is False
            assert me_end["right_holding"]["value"] is False
        finally:
            api.stop()
            runtime.stop()
    finally:
        port.stop()


def test_dual_arm_robotwin_and_aloha_joints_gripper_fallback(tmp_path):
    """Verify joint IK + gripper-dict fallback dispatch against strict RoboTwin and ALOHA Robot Ports."""
    from steward.ego.universal_runtime import _TrackedObject

    # Part A: RoboTwin ALOHA-AgileX (only accepts joints + gripper {fl_link6|fr_link6|L_link6|R_link6})
    rt_tgt = (0.42, 0.29, 0.85)
    port_rt = _MockDualArmPort(
        "robotwin-aloha-agilex",
        mode="robotwin",
        close_holds_by_arm={"left": rt_tgt},
        identity_extra={
            "action": "RoboTwin take_action(qpos, 14)",
            "grippers": {"left": "fl_link6", "right": "fr_link6"},
        },
    )
    url_rt = port_rt.start()
    try:
        rt = UniversalEgoRuntime(DirectRobotLink(url_rt), out_dir=tmp_path / "rt_joints", body="robotwin-aloha-agilex")
        try:
            rt.objects["e:cube"] = _TrackedObject(
                id="e:cube", category="cube", categories={"cube": 0.95}, prompts=["cube"],
                prompt_scores={"cube": 0.95}, center=np.array(rt_tgt, float),
                size=np.array([0.05, 0.05, 0.05], float), yaw=0.0,
                top_z=rt_tgt[2] + 0.025, bottom_z=rt_tgt[2] - 0.025,
                interior_z=None, rim_z=None, color="blue", affordances=["graspable"],
                confidence=0.95, uncertainty_m=0.01, last_seen=0.0,
            )
            rcpt = rt.predict("pick", {"target": "e:cube", "arm": "L"})
            assert rcpt["feasible"] is True
            job = rt.run(rcpt["id"])
            res = rt.wait(job["id"], timeout=15.0)
            assert res["state"] == "succeeded"
            assert res["postcondition"]["arm"] == "left"
            assert rt.holding_left == "e:cube"
            assert port_rt.rejected_commands == []
            assert any("joints" in c and "fl_joint1" in c["joints"] for c in port_rt.commands)
            assert any(
                isinstance(c.get("gripper"), dict) and any(k in c["gripper"] for k in ("fl_link6", "L_link6"))
                for c in port_rt.commands
            )
            assert not any("tcp_left" in c or "gripper_left" in c for c in port_rt.commands)
        finally:
            rt.stop()
    finally:
        port_rt.stop()

    # Part B: ALOHA ViperX (no YAML profile; dynamically promoted from vx300s_* joints + grippers {left, right})
    aloha_tgt = (0.50, -0.35, 0.85)
    port_al = _MockDualArmPort(
        "aloha-vx300s",
        mode="aloha",
        close_holds_by_arm={"right": aloha_tgt},
    )
    url_al = port_al.start()
    try:
        rt_al = UniversalEgoRuntime(DirectRobotLink(url_al), out_dir=tmp_path / "aloha_joints", body="aloha-vx300s")
        try:
            assert rt_al.is_dual_arm is True
            assert rt_al.selectable_arms == ("L", "R")
            assert set(rt_al.arm_joints) == {"left", "right"}

            rt_al.objects["e:peg"] = _TrackedObject(
                id="e:peg", category="peg", categories={"peg": 0.95}, prompts=["peg"],
                prompt_scores={"peg": 0.95}, center=np.array(aloha_tgt, float),
                size=np.array([0.04, 0.04, 0.08], float), yaw=0.0,
                top_z=aloha_tgt[2] + 0.04, bottom_z=aloha_tgt[2] - 0.04,
                interior_z=None, rim_z=None, color="red", affordances=["graspable"],
                confidence=0.95, uncertainty_m=0.01, last_seen=0.0,
            )
            rcpt_a = rt_al.predict("pick", {"target": "e:peg", "arm": "right"})
            assert rcpt_a["feasible"] is True
            job_a = rt_al.run(rcpt_a["id"])
            res_a = rt_al.wait(job_a["id"], timeout=15.0)
            assert res_a["state"] == "succeeded"
            assert res_a["postcondition"]["arm"] == "right"
            assert rt_al.holding_right == "e:peg"
            assert port_al.clock_waits > 0  # Verified clock-stepped convergence for non-URDF joints_map!
            assert any("joints" in c and "vx300s_right/waist" in c["joints"] for c in port_al.commands)
            assert any(isinstance(c.get("gripper"), dict) and "right" in c["gripper"] for c in port_al.commands)
        finally:
            rt_al.stop()
    finally:
        port_al.stop()


def test_dual_arm_mobile_bimanual_rby1m(tmp_path):
    """Verify bimanual mobile RBY1M uses symmetric left/right lateral mounts and dual simultaneous holds."""
    from steward.ego.universal_runtime import _TrackedObject

    left_obj = (1.35, 0.22, 0.90)
    right_obj = (1.35, -0.22, 0.90)
    port_rby = _MockDualArmPort(
        "molmospaces-rby1m",
        mode="tcp",
        close_holds_by_arm={"left": left_obj, "right": right_obj},
        identity_extra={
            "arms": {
                "left": {"tool_offset": 0.0, "lateral": 0.22, "z": 1.0},
                "right": {"tool_offset": 0.0, "lateral": -0.22, "z": 1.0},
            },
            "grippers": {"left": "left", "right": "right"},
        },
    )
    url_rby = port_rby.start()
    try:
        rt = UniversalEgoRuntime(DirectRobotLink(url_rby), out_dir=tmp_path / "rby_bimanual", body="molmospaces-rby1m")
        try:
            assert rt.fixed_base is False
            assert rt.is_dual_arm is True
            assert rt._arm_lateral("left") == pytest.approx(0.22, abs=1e-4)
            assert rt._arm_lateral("right") == pytest.approx(-0.22, abs=1e-4)

            for oid, xyz in (("e:item_l", left_obj), ("e:item_r", right_obj)):
                rt.objects[oid] = _TrackedObject(
                    id=oid, category="cup", categories={"cup": 0.95}, prompts=["cup"],
                    prompt_scores={"cup": 0.95}, center=np.array(xyz, float),
                    size=np.array([0.07, 0.07, 0.09], float), yaw=0.0,
                    top_z=xyz[2] + 0.045, bottom_z=xyz[2] - 0.045,
                    interior_z=None, rim_z=None, color="white", affordances=["graspable"],
                    confidence=0.95, uncertainty_m=0.01, last_seen=0.0,
                )

            r_l = rt.predict("pick", {"target": "e:item_l"})
            assert r_l["feasible"] is True and r_l["plan"]["arm"] == "left"
            res_l = rt.wait(rt.run(r_l["id"])["id"], timeout=15.0)
            assert res_l["state"] == "succeeded" and rt.holding_left == "e:item_l"

            r_r = rt.predict("pick", {"target": "e:item_r"})
            assert r_r["feasible"] is True and r_r["plan"]["arm"] == "right"
            res_r = rt.wait(rt.run(r_r["id"])["id"], timeout=15.0)
            assert res_r["state"] == "succeeded"
            assert rt.holding_left == "e:item_l" and rt.holding_right == "e:item_r"
        finally:
            rt.stop()
    finally:
        port_rby.stop()

