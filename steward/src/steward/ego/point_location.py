"""Read-only, single-frame target localization for the Ego API and robot bridge."""

from __future__ import annotations

import base64
import hashlib
import http.client
import io
import json
import math
import os
import re
import threading

import numpy as np
from PIL import Image

from steward.math3d import matrix_from_quat, pose_compose
from steward.net import HttpError

LOCATE = ("POST", "/ego/perception/locate")
_MAX_REPLY = 8 * 1024 * 1024
_TARGET = re.compile(r"[A-Za-z0-9][A-Za-z0-9 '-]{0,94}")


def calibrated_frame(runtime, camera):
    """Read one camera packet. Only color, depth and acquisition-time calibration are used."""
    with np.load(io.BytesIO(runtime.link.rgbd(camera)), allow_pickle=False) as packet:
        if "camera" not in packet or str(packet["camera"]) != camera:
            raise ValueError("Camera packet does not match the requested view")
        rgb, depth = packet["rgb"], packet["depth"]
        header = json.loads(str(packet["header"]))
        fovy = float(packet["fovy"])
    if not 0 < fovy < 180:
        raise ValueError("Invalid vertical field of view")
    h, w = depth.shape
    f = h / (2 * math.tan(math.radians(fovy) / 2))
    link, sensor = runtime.estimator.cameras[camera]
    pose = runtime.estimator.link_pose(link, header["joints"], header["odometry"])
    mount = pose_compose(pose, sensor["mount"])
    # Optical right/down/forward axes in the robot's forward/left/up camera mount.
    transform = np.eye(4)
    transform[:3, :3] = matrix_from_quat(mount["q"]) @ np.array([[0, 0, 1], [-1, 0, 0], [0, -1, 0]])
    transform[:3, 3] = mount["p"]
    intrinsics = np.array([[f, 0, (w - 1) / 2], [0, f, (h - 1) / 2], [0, 0, 1]])
    return header["episode"], dict(rgb=rgb, depth_mm=depth, camera=camera, stamp=header["stamp"],
                                   K=intrinsics, T_odom_camera=transform)


def _request(port, rgb, target):
    image = io.BytesIO()
    Image.fromarray(rgb).save(image, format="PNG")
    payload = dict(target=target, image=base64.b64encode(image.getvalue()).decode("ascii"))
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=40)
    try:
        conn.request("POST", "/locate", json.dumps(payload).encode(), {"Content-Type": "application/json"})
        response = conn.getresponse()
        if response.status == 429:
            raise HttpError(429, "Point segmentation is busy. Retry after the current request.")
        if response.status == 504:
            raise HttpError(504, "Point segmentation timed out")
        if response.status != 200:
            raise HttpError(502, "Point segmentation failed. Check the local SAM and VLM services.")
        data = response.read(_MAX_REPLY + 1)
        if len(data) > _MAX_REPLY:
            raise HttpError(502, "Point segmentation response too large")
        return data
    except TimeoutError:
        raise HttpError(504, "Point segmentation timed out") from None
    except (OSError, http.client.HTTPException):
        raise HttpError(503, "Point segmentation unavailable. Check STEWARD_POINT_SAM_PORT.") from None
    finally:
        conn.close()


def _count(value, low, high):
    return type(value) is int and low <= value <= high


def _validated_result(raw, rgb, target):
    """Reject stale frames, malformed masks and inconsistent review outcomes."""
    h, w = rgb.shape[:2]
    try:
        reply = json.loads(raw)
        if (not isinstance(reply, dict) or reply["ok"] is not True or reply["target"] != target
                or (reply["height"], reply["width"]) != (h, w)
                or reply["rgb_sha256"] != hashlib.sha256(rgb.tobytes()).hexdigest()
                or not re.fullmatch("[0-9a-f]{32}", reply["trace_id"])
                or not _count(reply["rounds"], 1, 3)
                or not _count(reply["sam_calls"], 0, reply["rounds"])
                or not _count(reply["vlm_calls"], 0, 13)):
            raise ValueError
        with Image.open(io.BytesIO(base64.b64decode(reply["mask"], validate=True)), formats=["PNG"]) as png:
            if png.mode != "L" or png.size != (w, h) or png.is_animated or "transparency" in png.info:
                raise ValueError
            mask = np.asarray(png)
        if mask.max() > 1:
            raise ValueError
        point, score, accepted = reply["point_xy"], reply["quality"], reply["accepted_round"]
        if reply["review"] == "abstain":
            if (mask.any() or any(v is not None for v in (point, score, accepted, reply["box_xyxy"]))
                    or not isinstance(reply["reason"], str) or not re.fullmatch("[a-zA-Z -]{1,80}", reply["reason"])):
                raise ValueError
        else:
            if (reply["review"] not in ("confirmed", "mixed", "relative")
                    or not _count(accepted, 1, reply["rounds"]) or reply["sam_calls"] < 1 or not reply["vlm_calls"]
                    or not isinstance(point, list) or len(point) != 2
                    or not _count(point[0], 0, w - 1) or not _count(point[1], 0, h - 1)
                    or not mask[point[1], point[0]] or reply["reason"] is not None
                    or type(score) not in (int, float) or not math.isfinite(score) or score < 0.5):
                raise ValueError
        return reply, mask
    except (ValueError, TypeError, KeyError, OverflowError, OSError, SyntaxError, RecursionError,
            Image.DecompressionBombError):
        raise HttpError(502, "Invalid point segmentation result for this RGB frame") from None


def _measure(mask, depth, k, transform):
    """Pick the measured foreground surface pixel nearest its median in camera coordinates."""
    y, x = np.nonzero(mask)
    if not x.size:
        return None, None, None
    box = [int(x.min()), int(y.min()), int(x.max()) + 1, int(y.max()) + 1]
    mm = depth[y, x]
    valid = (mm != 0) & (mm != 65535)
    if not valid.any():
        return box, None, None
    z = mm[valid] / 1000.
    points = np.column_stack(((x[valid] - k[0, 2]) * z / k[0, 0],
                              (y[valid] - k[1, 2]) * z / k[1, 1], z))
    delta = points - np.median(points, axis=0)
    xyz = points[np.argmin(np.einsum("ij,ij->i", delta, delta))]
    odom = transform[:3, :3] @ xyz + transform[:3, 3]
    return box, xyz.round(6).tolist(), odom.round(6).tolist()


def _runs(mask):
    flat = mask.ravel()
    edges = np.flatnonzero(flat[1:] != flat[:-1]) + 1
    n = len(edges) + 1 + int(flat[0])
    if n > 2048:
        return dict(size_hw=list(mask.shape), counts=dict(rawSamplesOmitted=True, elementCount=n, shape=[n]))
    counts = np.diff(edges, prepend=0, append=flat.size).tolist()
    if flat[0]:
        counts.insert(0, 0)
    return dict(size_hw=list(mask.shape), counts=counts)


class PointLocator:
    """Serialize frame capture and feedback per robot, without holding the control loop lock."""

    def __init__(self, port, cameras, primary, capture):
        self.port = port
        self.cameras = tuple(cameras)
        self.primary = primary
        self.capture = capture
        self.busy = threading.Lock()

    @classmethod
    def configured(cls, cameras, primary, capture):
        """Return an optional locator bound to an operator-selected loopback port."""
        port = os.environ.get("STEWARD_POINT_SAM_PORT")
        if port is None:
            return None
        if not re.fullmatch("[0-9]{1,5}", port) or not 1 <= int(port) <= 65535:
            raise ValueError("STEWARD_POINT_SAM_PORT must be a local port in 1..65535")
        if not cameras or primary not in cameras:
            raise ValueError("Point segmentation needs a calibrated RGB-D camera")
        return cls(int(port), cameras, primary, capture)

    def capabilities(self):
        return dict(pointSegmentation=True, rgbdCameras=list(self.cameras))

    def locate(self, body):
        if not isinstance(body, dict) or set(body) - {"target", "camera"}:
            raise ValueError("Specify only target and optional camera")
        target = body.get("target")
        if not isinstance(target, str) or not _TARGET.fullmatch(target):
            raise ValueError("Use a short English object description, such as red shoe")
        camera = body.get("camera", self.primary)
        if not isinstance(camera, str) or camera not in self.cameras:
            raise ValueError(f"Available RGB-D cameras: {', '.join(self.cameras)}")
        if not self.busy.acquire(blocking=False):
            raise HttpError(429, "Point segmentation is already running on this robot")
        try:
            sample = self.capture(camera)
            rgb, depth = sample["rgb"], sample["depth_mm"]
            k = np.asarray(sample["K"], dtype=float)
            transform = np.asarray(sample["T_odom_camera"], dtype=float)
            stamp = float(sample["stamp"])
            if (str(sample["camera"]) != camera or not math.isfinite(stamp) or depth.ndim != 2
                    or not 1 <= min(depth.shape) <= max(depth.shape) <= 2048 or depth.dtype != np.uint16
                    or rgb.shape != (*depth.shape, 3) or rgb.dtype != np.uint8 or k.shape != (3, 3)
                    or not np.isfinite(k).all() or k[0, 0] <= 0 or k[1, 1] <= 0
                    or transform.shape != (4, 4) or not np.isfinite(transform).all()):
                raise ValueError("Invalid calibrated RGB-D frame")
            reply, mask = _validated_result(_request(self.port, rgb, target), rgb, target)
            box, xyz, odom = _measure(mask, depth, k, transform)
            return dict(ok=True, target=target, camera=camera, stamp=stamp,
                        status=reply["review"], found=box is not None, bbox_xyxy=box,
                        position_camera_m=xyz, position_odom_m=odom, pixel_count=int(mask.sum()),
                        mask=_runs(mask), **{key: reply[key] for key in (
                            "point_xy", "quality", "reason", "rounds", "accepted_round",
                            "sam_calls", "vlm_calls", "trace_id")})
        finally:
            self.busy.release()


def add_location_routes(runtime, routes):
    """Register only on RGB-D runtimes. Never apply observations to a later episode."""
    if "STEWARD_POINT_SAM_PORT" not in os.environ:
        return

    def capture(camera):
        episode, sample = calibrated_frame(runtime, camera)
        with runtime._lock:
            if runtime._episode is not None and episode != runtime._episode:
                raise ValueError("The robot episode changed during capture")
        return sample

    estimator = runtime.estimator
    selected = runtime.config.cameras
    cameras = [name for name in estimator.cameras if selected is None or name in selected]
    if not cameras:
        return
    primary = estimator.primary_camera if estimator.primary_camera in cameras else cameras[0]
    locator = PointLocator.configured(cameras, primary, capture)

    def locate(q, body):
        with runtime._lock:
            generation = runtime._generation
        result = locator.locate(body)
        with runtime._lock:
            if generation != runtime._generation:
                raise ValueError("The robot episode changed during localization")
        return result

    control = routes["GET", "/ego/control"]
    routes["GET", "/ego/control"] = lambda q, b: {**control(q, b), **locator.capabilities()}
    summary = routes["GET", "/ego/summary"]

    def state(query, body):
        report = summary(query, body)
        if "entity" in query:
            return report
        return {**report, "rgbdCameras": list(locator.cameras)}

    routes["GET", "/ego/summary"] = state
    routes[LOCATE] = locate
