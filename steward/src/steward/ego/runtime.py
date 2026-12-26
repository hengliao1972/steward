"""Ego Runtime (ER): perception loop, Ego-State store, ESim receipts, skill execution and the
operator view of the Ego-State (rendered on its own thread, see :mod:`steward.viewloop`).

The runtime talks to the world only through the robot port (sensors, actuator commands,
telemetry). It never holds World State identifiers or ground truth.
"""

from __future__ import annotations

from steward.assembly_profile import enabled as _assembly_enabled


if _assembly_enabled():
    from steward.ego import capabilities
    from steward.ego import decision_observation as decision_views

    from steward.ego.phase_timing import timed

import base64
if _assembly_enabled():
    from copy import deepcopy
import collections
import copy
import io
import contextlib
import itertools
import json
import math
import os
import sys
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from collections.abc import Callable
from concurrent.futures import CancelledError
from dataclasses import dataclass, field, replace
if _assembly_enabled():
    from functools import cached_property
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
from PIL import Image

from steward.ego.perception import (PerceptionConfig, box_of, decimated, decode_rgbd, face_colour_stats, match_face, resample_face, segments,
                                    top_face,
                                    top_face_array,
                                    world_up_face)
from steward.ego.kinematics import gripper_pose
from steward.ego.arm import Arm
from steward.ego.cobot_arm import PiperArm
from steward.ego.esim import Esim, EsimConfig, PredictionError

FIXED_BASE_NOTE = ("fixed in place: this robot cannot move its base (navigate is refused); it turns its arm about "
                   "where it stands and works only within the arm's reach from here; its cameras do not turn with "
                   "the arm, so there is no look_around")
FIXED_HEADING_NOTE = ("fixed in place and cannot turn: this robot cannot move or turn its base (navigate is refused); "
                      "each arm works only along the line it stands with, within its reach from here; pick the arm "
                      "whose line passes through the target; its cameras are fixed, so there is no look_around")
from steward.ego.estimator import SELF_ID, EgoEstimator, _CONTENT
from steward.ego.localization_feedback import LocalizationFeedback
from steward.ego.motion_errors import TaskCompleted
from steward.ego import reflection
from steward.ego.reflection import ReflectionConfig
from steward.ego.roles import RoleConfig, assign_roles
if _assembly_enabled():
    from steward.ego.public import public_json
from steward.ego.segmenter import DepthClusters, Segmentation, Segmenter, SegmenterError
from steward.ego.segmentation_preview import SegmentationPreview
from steward.ego.skills import MotionConfig, SkillExecutor, SkillFailed
from steward.math3d import matrix_from_quat, pose_compose, pose_inverse, quat_rotate, wrap_angle, yaw_from_quat
from steward.net import HttpError, call, robot_command_timeout_s
from steward.scene.schema import SceneState
from steward.viewloop import ViewLoop

if TYPE_CHECKING:
    from steward.ego.view import EgoViewRenderer



def _top_face_pitch(points, yaw: float):
    """Opt-in, STEWARD_BODY_TILT_FIX=1: pitch (rad) of a long body's top
    face along its heading ``yaw``, from world RGB-D points: the 90th-percentile height in ten bins along
    the long axis, Theil-Sen slope (a fin or a part on top fills at most two bins). Returns
    ``(pitch, yaw)`` or None when the points span under 10 cm, too few bins, or the fit is loose.
    Positive pitch: the top face rises toward +heading."""
    if points.ndim != 2 or points.shape[0] < 80 or points.shape[1] != 3:
        return None
    u = points[:, 0] * math.cos(yaw) + points[:, 1] * math.sin(yaw)
    lo, hi = float(np.quantile(u, .02)), float(np.quantile(u, .98))
    if hi - lo < .10:
        return None
    edges = np.linspace(lo, hi, 11)
    bins = []
    for a, b in zip(edges[:-1], edges[1:]):
        m = (u >= a) & (u < b)
        if int(m.sum()) >= 8:
            bins.append((float((a + b) / 2), float(np.quantile(points[m, 2], .9))))
    if len(bins) < 6:
        return None
    slopes = [(z2 - z1) / (u2 - u1) for (u1, z1), (u2, z2) in itertools.combinations(bins, 2) if u2 - u1 > 1e-6]
    slope = float(np.median(slopes))
    zs = np.array([z - slope * c for c, z in bins])
    resid = np.abs(zs - np.median(zs))
    if float(np.median(resid)) > .003:
        return None
    pitch = math.atan(slope)
    if abs(pitch) < math.radians(2.0) or abs(pitch) > math.radians(30.0):
        return (0.0, yaw) if abs(pitch) < math.radians(2.0) else None
    return (pitch, yaw)


def _tilt_from_quat(quat, v):
    """Opt-in, STEWARD_BODY_TILT_FIX=1: turn ``v`` by the minimal
    rotation that takes straight up to the detected body's z axis (whichever sign points up); no
    change past 30 deg (not a resting tilt)."""
    from steward.math3d import quat_rotate
    u = np.asarray(quat_rotate(quat, [0.0, 0.0, 1.0]), float)
    if u[2] < 0:
        u = -u
    angle = math.acos(max(-1.0, min(1.0, float(u[2]))))
    if angle < math.radians(1.0) or angle > math.radians(30.0):
        return list(v)
    axis = np.cross([0.0, 0.0, 1.0], u)
    axis /= np.linalg.norm(axis)
    v = np.asarray(v, float)
    c, s_ = math.cos(angle), math.sin(angle)
    return (v * c + np.cross(axis, v) * s_ + axis * float(axis @ v) * (1 - c)).tolist()


def _pitch_vector(v, pitch: float, yaw: float):
    """Rotate ``v`` as a top-face normal is turned by a ``pitch`` that raises the face toward ``yaw``."""
    v = np.asarray(v, float)
    if pitch == 0.0:
        return v.tolist()
    axis = np.array([-math.sin(yaw), math.cos(yaw), 0.0])
    angle = -pitch  # turning +z about the across axis by -pitch tips it toward -heading (face rising toward +heading)
    c, s_ = math.cos(angle), math.sin(angle)
    out = v * c + np.cross(axis, v) * s_ + axis * float(axis @ v) * (1 - c)
    return out.tolist()

# Age and distance limits for accepting an upright screw view at a hole.
FRESH_SEAT_TIP_S = 60.0
FRESH_SEAT_TIP_M = 0.005
SEAT_TIP_RELAX_M = 0.015  # STEWARD_SEAT_TIP_RELAX_FIX: a standing screw this close to a hole is seated on it


@dataclass(frozen=True)
class FaceMatchSnapshot:
    """Copied robot observations for pure matching after the input/world-clock hold is released."""

    reference: str
    rgb: np.ndarray
    size: np.ndarray
    yaw: float
    faces: dict[str, tuple | str]
    entities: list[str]
    px: int
    stamp: float


@dataclass
class RuntimeConfig:
    if _assembly_enabled():
        perception_hz: float = float(capabilities.get('STEWARD_PERCEPTION_HZ'))
    else:
        perception_hz: float = 10.0
    telemetry_hz: float = 2.0
    appearance_cell_m: float = 0.002  # cell size of the remembered top faces (~2 mm; a 5.75 cm piece is ~29 cells)
    appearance_max_m: float = 0.6  # larger objects' faces are remembered only when asked for
    appearance_range_m: float = 1.5  # faces farther from the camera are not looked at
    detail_px: int = 24  # pixels across a face in the source image below which ego_inspect says to come closer
    appearance_interval_s: float = 0.5  # world time between two automatic looks at one face
    appearance_poll_s: float = 1.0  # wall time between camera images fetched for faces with detections
    appearance_min_coverage: float = 0.25  # a view showing less of a face is not kept
    max_risk: float = 0.35
    # A grasp verifies itself and a miss costs one retreat, so a pick may be tried at a risk that
    # would be reckless for a move through the room or a release over a surface.
    max_pick_risk: float = 0.6
    # A fresh look taken for an imminent pick may restate the target's position when the new
    # reading agrees with the belief this closely; farther readings are different objects.
    relocate_max_jump_m: float = 0.35
    relocate_min_points: int = 30
    relocate_fallback_m: float = 0.6  # beyond the agree-gate: accept the nearest confident reading
    relocate_fallback_score: float = 0.55
    relocate_max_dz_m: float = 0.12  # an instance this far off in height is a different thing
    fresh_look_every_s: float = 10.0  # a retried pick of the same target reuses the last look
    block_max_actions: int = 32
    block_navigation_span_m: float = 30.0
    block_linear_tol_m: float = 0.01
    block_angular_tol_rad: float = 0.01
    block_aperture_tol_m: float = 0.002
    block_settle_s: float = 12.0  # simulated seconds for a body setpoint to reach its encoder target
    redock_max_m: float = 0.12  # a correction this small is folded into the plan; larger re-plans
    # Robot-side segmentation (frames without instance masks): a frame is segmented when the camera
    # moved or turned this much since the last segmented frame and at least ``keyframe_min_s`` of
    # world time passed, or after ``keyframe_max_s`` in any case. Other perception periods only
    # follow the robot's own state; the world waits while a frame is segmented.
    keyframe_move_m: float = 0.15
    keyframe_turn_rad: float = 0.1
    keyframe_arm_turn_rad: float = 0.3
    keyframe_min_s: float = 0.0
    keyframe_max_s: float = 4.0
    keyframe_still_s: float = 0.4
    """Segment again after the base has been still this long, when the pose has changed at all
    since the last segmented frame. A look-around stops on a heading the fast turn did not sample."""
    # Arm motion also makes the near camera's frame a keyframe, while the base stands still: a
    # prismatic joint moved ``keyframe_arm_m``, a revolute joint turned ``keyframe_arm_turn_rad``, or
    # the gripper opened, closed, took or let go of something.
    keyframe_arm_m: float = 0.05
    hold_renew_s: float = 0.5  # below the world's hold lease (HOLD_LEASE_S)
    perception_rows_per_degree: float = 8.0
    """Most image rows per degree of a camera's vertical field of view in an RGB-D frame that is
    segmented and fused; a finer frame is reduced by the smallest whole factor that fits
    (:func:`steward.ego.perception.decimated`). The wide camera's 360 rows over 100 degrees pass
    unchanged and the head camera's 1920 rows over 60 degrees become 480. The head camera's full
    frame is for reading a face up close (:meth:`EgoRuntime.inspect`) and for the segmenter's
    enlarged crops, which both keep it whole; segmenting and fusing every one of its five million
    pixels takes some twenty seconds a frame. The rows left over are not thrown away: each depth
    of the reduced frame is the mean of a block of them, with a quarter of the noise at four rows
    to one."""
    depth_join: float = 0.02
    """Greatest difference in depth, as a share of the depth, between the pixels of a block that
    are averaged into one depth of the reduced frame; farther apart, they are two surfaces."""
    # Cameras perception uses (sensor ids of the robot model); None: every camera the model has.
    # A frame from each is fused every perception period, so each camera adds its rendering (and,
    # with robot-side segmentation, its segmentation requests) to the period's cost.
    cameras: tuple[str, ...] | None = None
    # Division of labour between the frames of one instant: the near camera (None: the camera with
    # the widest vertical field of view when perception uses several) is in charge of regions
    # nearer than ``near_range_m``, the other cameras of the farther ones. A region is fused from a
    # camera not in charge of its range only when no camera in charge has it in view (inside its
    # image by ``handoff_margin`` of the image size), so each object is one observation per instant.
    near_camera: str | None = None
    # The kitchen robot's: from its head at 1.5 m, a table top up to ~1.3 m ahead. None: the body's own, the distance
    # from its primary camera to the farthest grasp point its arm reaches (``EgoRuntime._body_near_range``).
    near_range_m: float | None = 1.5
    handoff_margin: float = 0.05
    esim: EsimConfig = field(default_factory=EsimConfig)
    motion: MotionConfig = field(default_factory=MotionConfig)
    roles: RoleConfig = field(default_factory=RoleConfig)
    reflection: ReflectionConfig = field(default_factory=ReflectionConfig)
    if _assembly_enabled():
        decision_observation: bool = field(default_factory=lambda: capabilities.get('STEWARD_DECISION_OBSERVATION') != '0')
    localization_config: str | None = None
    """Opt-in segmented-depth localization TOML; diagnostic unless localization_apply is enabled."""
    localization_apply: bool = False
    """Use localization's map frame for perception, live body reads and skill planning."""
    localization_interval_s: float = 1.0
    """Simulation seconds between localization observations when feedback is enabled."""


def body_ok(category: str) -> bool:
    """A text prompt needs a real name; unknown things have nothing to ask for."""
    return bool(category) and category != "unknown"


# A category is one word of the robot's vocabulary; what a person would call the thing may be
# another. The class name alone misses a mug asked for as a cup, so a second name is tried.
PICK_PROMPTS: dict[str, tuple[str, ...]] = {
    "cup": ("cup", "mug"),
    "mug": ("mug", "cup"),
    "wine_glass": ("wine glass", "glass"),
    "bowl": ("bowl", "dish"),
    "pot": ("pot", "saucepan"),
    "plate": ("plate", "dish"),
}


def _fresh_look_prompts(category: str, color: str | None) -> tuple[str, ...]:
    """Text prompts to try for one track, best first.

    SAM3's text head needs more than a category to find tableware from above: at 0.95 m "red
    bowl" scores 0.89 and "bowl" nothing at all on the same frame, and the same holds for "black
    mug" against "mug". The colour is the robot's own reading of the object, so putting it in
    front of the name is not being told the answer — it is using the description it already has.
    """
    name = category.replace("_", " ")
    out = []
    if color and color not in ("clear", "unknown"):
        out.append(f"{color} {name}")
    out.append(name)
    out.extend(p for p in PICK_PROMPTS.get(category, ()) if p != name)
    return tuple(dict.fromkeys(out))[:3]  # three prompts at most: each one is a segmenter round trip


def _anonymous_reading(frame: dict, cam: dict, believed: np.ndarray, cfg) -> np.ndarray | None:
    """The world-frame centre of the anonymous instance that stands where ``believed`` says, or None.

    Without a robot-side segmenter the world's frames carry class-agnostic instance masks whose ids
    are shuffled every frame and carry no identity, so the instance meant is chosen geometrically,
    exactly like a segmented look: of the instances whose depth reads, the nearest to the belief
    that also agrees in height (``relocate_max_dz_m``) and stays within ``relocate_max_jump_m``.
    The reading is the depth's own median, not the plan's spot."""
    mask, depth = frame.get("mask"), frame["depth"]
    if mask is None:
        return None
    h, w = depth.shape
    f = (h / 2.0) / math.tan(math.radians(frame["fovy"]) / 2.0)
    cx, cy = (w - 1) / 2.0, (h - 1) / 2.0
    rot = matrix_from_quat(cam["q"])
    origin = np.asarray(cam["p"], float)
    ys, xs = np.nonzero(mask)
    labels = mask[ys, xs]
    best, best_d = None, cfg.relocate_max_jump_m
    for label in np.unique(labels):
        sel = labels == label
        dd = depth[ys[sel], xs[sel]].astype(np.float32)
        ok = (dd > 0.05) & (dd < 6.0)
        if int(ok.sum()) < cfg.relocate_min_points:
            continue
        pts = np.stack([dd[ok], -(xs[sel][ok] - cx) * dd[ok] / f, -(ys[sel][ok] - cy) * dd[ok] / f], axis=1)
        centre = np.median(pts @ rot.T + origin, axis=0)
        if abs(float(centre[2]) - float(believed[2])) > cfg.relocate_max_dz_m:
            continue  # an instance at another height is another thing (a table edge, the floor)
        dist = float(np.linalg.norm(centre - believed[:3]))
        if dist < best_d:
            best, best_d = centre, dist
    return best


def _detection_reading(frame: dict, cams: dict, believed: np.ndarray, cfg) -> np.ndarray | None:
    """The world-frame centre of the detection standing where ``believed`` says, or None.

    Ideal-mode frames carry the detector's own noisy boxes instead of masks, so the fresh look
    reads them too: of the detections, the nearest to the belief that agrees in height
    (``relocate_max_dz_m``) and stays within ``relocate_max_jump_m`` — the same gates as a masked
    look, applied to the same noisy sensor channel the fusion consumes, placed exactly as
    :meth:`EgoEstimator.update` places them. ``cams`` maps the frame's camera ids to their poses."""
    best, best_d = None, cfg.relocate_max_jump_m
    for det in frame.get("detections", []):
        cam = cams.get(det.get("camera", next(iter(cams), None)))
        if cam is None:
            continue
        centre = np.asarray(pose_compose(cam, det["pose"])["p"], float)
        if abs(float(centre[2]) - float(believed[2])) > cfg.relocate_max_dz_m:
            continue  # a detection at another height is another thing (a table edge, the floor)
        dist = float(np.linalg.norm(centre - believed[:3]))
        if dist < best_d:
            best, best_d = centre, dist
    return best


def _sam_keyframe_throttle() -> tuple[float, float] | None:
    """``STEWARD_SAM_KEYFRAME_THROTTLE=min_s,max_s`` turns on
    :meth:`EgoRuntime._keyframe_due_throttled`; unset (the default) keeps Steward's keyframes."""
    raw = os.environ.get("STEWARD_SAM_KEYFRAME_THROTTLE")
    if not raw:
        return None
    min_s, max_s = (float(v) for v in raw.split(","))
    return min_s, max_s


class RobotLink:
    """HTTP client of one robot port: the only path between the Ego System and the world."""

    def __init__(self, url: str):
        self.url = url.rstrip("/")
        self.closed = False  # set on shutdown: clock waits stop retrying

    if _assembly_enabled():
        def _motion_call(self, method, path, body=None, timeout=10.):
            from steward.ego.look_timeout import remaining, active
            left = remaining(timeout)
            from steward.ego.fasten_sequence import active as drive_active
            if path == '/clock/wait' and (active() or drive_active()):
                body = dict(body, timeoutS=min(body.get('timeoutS', left), left))
            try:
                result = call(method, self.url+path, body, timeout=left)
            except Exception:
                remaining(math.inf)  # convert an exhausted transport budget to partial completion
                raise
            remaining(math.inf)
            return result

    def identity(self) -> dict:
        """The registered embodiment on this robot port, without scene or object state."""
        return call("GET", f"{self.url}/identity")

    def require_body(self, body: str) -> dict:
        """Return the connected robot identity after checking its controller model."""
        identity = self.identity()
        actual = identity["embodiment"]
        if actual != body:
            raise ValueError(f"Controller for {body!r} cannot drive {actual!r}; use steward ego --body {actual}")
        return identity

    def sensors(self) -> dict:
        if _assembly_enabled():
            return self._motion_call("GET", "/sensors")
        else:
            return call("GET", f"{self.url}/sensors")

    def proprioception(self) -> dict:
        """Joint encoders and gripper states only, without drawing a perception sample."""
        if _assembly_enabled():
            return self._motion_call("GET", "/sensors/proprioception")
        else:
            return call("GET", f"{self.url}/sensors/proprioception")

    if _assembly_enabled():
        def rgbd(self, camera: str | None = None, *, timeout: float = 10.) -> bytes:
            """One RGB-D frame (``npz``) of ``camera`` (None: the primary one) when the world provides
            raw imaging instead of detections."""
            return call("GET", f"{self.url}/sensors/rgbd" + ("" if camera is None else f"?camera={camera}"), timeout=timeout)
    else:
        def rgbd(self, camera: str | None = None) -> bytes:
            """One RGB-D frame (``npz``) of ``camera`` (None: the primary one) when the world provides
            raw imaging instead of detections."""
            return call("GET", f"{self.url}/sensors/rgbd" + ("" if camera is None else f"?camera={camera}"))

    def rgbd_snapshot(self, camera: str) -> bytes:
        """Request one synchronized frame without starting a streaming camera worker."""
        return call("GET", f"{self.url}/sensors/rgbd/snapshot?camera={camera}", timeout=60.0)

    def command(self, cmd: dict) -> None:
        cmd_timeout = robot_command_timeout_s()
        if _assembly_enabled():
            self._motion_call("POST", "/command", cmd, timeout=cmd_timeout)
        else:
            call("POST", f"{self.url}/command", cmd, timeout=cmd_timeout)

    def telemetry(self, scene: dict) -> None:
        call("POST", f"{self.url}/telemetry", scene)

    def camera_png(self, width: int = 320, height: int = 240, camera: str | None = None) -> bytes:
        return call("GET", f"{self.url}/camera/rgb?width={width}&height={height}" + ("" if camera is None else f"&camera={camera}"))

    def cameras(self) -> dict:
        """Synchronized three-camera RGB with relative rig calibration."""
        return call("GET", f"{self.url}/sensors/cameras")

    def kinematics(self) -> dict:
        """Joint encoders and relative camera calibration from one sensor timestamp."""
        return call("GET", f"{self.url}/sensors/kinematics")

    def camera_calibration(self) -> dict:
        """Fixed RGB intrinsics and camera-to-middle-RGB extrinsics, without image capture."""
        return call("GET", f"{self.url}/sensors/cameras/calibration")

    def rgb_recording_start(self, body: dict) -> dict:
        return call("POST", f"{self.url}/sensors/rgb/record/start", body)

    def rgb_recording_status(self, id: str) -> dict:
        from urllib.parse import urlencode
        return call("GET", f"{self.url}/sensors/rgb/record/status?{urlencode({'recording_id': id})}")

    def rgb_recording_stop(self, id: str, cancel: bool) -> dict:
        return call("POST", f"{self.url}/sensors/rgb/record/stop", {"recording_id": id, "cancel": cancel}, timeout=25)

    def rgb_recording_result(self, id: str) -> dict:
        from urllib.parse import urlencode
        return call("GET", f"{self.url}/sensors/rgb/record/result?{urlencode({'recording_id': id})}")

    def rgb_pose(self) -> dict:
        return call("GET", f"{self.url}/sensors/rgb/pose")

    def wait_until(self, t: float | None = None, hold: str | None = None, rank: int = 0, pulls: bool = True) -> float:
        """Wait until the world clock reaches ``t`` (``None``: now) and, with ``hold``, the world lets
        this control loop or input run (:meth:`WorldSim.wait_until`); return the world time then.
        Passive waits can remain idle indefinitely; pulling waits time out after 60 seconds."""
        body = {"hold": hold, "rank": rank, "pulls": pulls, **({} if t is None else {"until": t})}
        # Opt-in, STEWARD_CLOCK_WAIT_S: lengthens this wait. With
        # robot-side SAM shared by several cases one keyframe can hold the world for over a minute.
        limit = float(os.environ.get("STEWARD_CLOCK_WAIT_S") or 60.0)
        deadline = time.monotonic() + limit
        last = ""
        while True:
            try:
                if _assembly_enabled():
                    return self._motion_call("POST", "/clock/wait", body, timeout=6)["t"]
                return call("POST", f"{self.url}/clock/wait", body, timeout=6)["t"]
            except HttpError as exc:
                if exc.status != 504 or self.closed:
                    raise
                last = str(exc)
                if pulls and time.monotonic() >= deadline:
                    raise SkillFailed(f"robot clock wait timed out after {limit:g} s" +
                                      (f" ({last})" if "paused" in last else "")) from exc

    def arm(self, hold: str, t: float | None = None, rank: int = 0, pulls: bool = True) -> None:
        """Register ``hold`` at world time ``t`` (``None``: now) without waiting, so the world stops for
        it before its owner first waits."""
        if _assembly_enabled():
            try:
                self._motion_call("POST", "/clock/wait", {"hold": hold, "rank": rank, "pulls": pulls, "timeoutS": 0.0,
                                                         **({} if t is None else {"until": t})})
            except HttpError as exc:
                if exc.status != 504:
                    raise
        else:
            try:
                call("POST", f"{self.url}/clock/wait", {"hold": hold, "rank": rank, "pulls": pulls, "timeoutS": 0.0,
                                                         **({} if t is None else {"until": t})})
            except HttpError as exc:
                if exc.status != 504:
                    raise

    def sleep(self, seconds: float) -> float:
        """Let ``seconds`` of world time pass and return the world time then."""
        return self.wait_until(self.wait_until() + seconds)

    def release(self, hold: str) -> None:
        if _assembly_enabled():
            self._motion_call("POST", "/clock/release", {"hold": hold})
        else:
            call("POST", f"{self.url}/clock/release", {"hold": hold})

    def renew(self, hold: str) -> None:
        call("POST", f"{self.url}/clock/renew", {"hold": hold})


class CommandStepLink(RobotLink):
    """Check a synchronous port's verdict after every command, before checking joint targets."""

    def __init__(self, url, task_completed):
        super().__init__(url)
        self._task_completed = task_completed
        self._motion = threading.Lock()
        self.episode_completed = False

    def command(self, cmd: dict) -> None:
        with self._motion:
            if self.closed or self.episode_completed:
                raise HttpError(409, "本回合已结束")
            try:
                super().command(cmd)
            except HttpError as exc:
                if exc.status != 409:
                    raise
                self._check_completion()
                raise
            self._check_completion()

    def _check_completion(self):
        if self._task_completed():
            self.episode_completed = True
            raise TaskCompleted()


ALERT_TEXT_MAX = 1500
QUERY_MIN_PROBABILITY = 0.2
MATCH_REFERENCE_CELLS_MAX = 192  # cells along a reference side for match_face
MATCH_MIN_COVERAGE = 0.5  # share of a face that must have been seen to match it
ACTIVITY_MAX = 300
PLAN_STEP_STATES = frozenset({"pending", "active", "done", "failed", "skipped"})
VIEW_HINT_COVERAGE = 0.95  # a face seen less than this gets a hint saying why


def view_hint(cam: dict, intrinsics: dict, centre: np.ndarray, top: float, range_m: float) -> str:
    """Why the camera at ``cam`` (looking along its +x) does not see all of a top face at
    ``centre`` whose top is at height ``top``: behind or beside the view, below it (too close for the
    camera's downward reach at that height), farther than ``range_m``, or hidden or cut off."""
    x, y, z = pose_compose(pose_inverse(cam), {"p": [float(v) for v in centre], "q": [1.0, 0.0, 0.0, 0.0]})["p"]
    half_v = math.radians(intrinsics["fovy"]) / 2
    half_h = math.atan(math.tan(half_v) * intrinsics["width"] / intrinsics["height"])
    ahead = math.hypot(float(centre[0]) - cam["p"][0], float(centre[1]) - cam["p"][1])
    if x <= 0.05:
        return "it is behind the camera: turn towards it"
    side = math.atan2(y, x)
    if abs(side) > half_h:
        return (f"it lies {math.degrees(abs(side)):.0f}° to the {'left' if side > 0 else 'right'} of the camera's "
                f"{math.degrees(half_h):.0f}° half view: turn towards it")
    if math.atan2(z, x) < -half_v:
        forward = quat_rotate(cam["q"], [1.0, 0.0, 0.0])
        lowest = math.asin(max(-1.0, min(1.0, -forward[2]))) + half_v
        nearest = (cam["p"][2] - top) / math.tan(lowest) if lowest < math.pi / 2 else 0.0
        return (f"too close: {ahead:.2f} m ahead of the camera it lies below the view, which reaches a surface at "
                f"this height only from {nearest:.2f} m ahead: step back")
    if math.atan2(z, x) > half_v:
        return "it lies above the camera's view"
    distance = math.dist(cam["p"], [float(v) for v in centre])
    if distance > range_m:
        return f"{distance:.2f} m from the camera, farther than {range_m:.2f} m: move closer"
    return "in view but hidden by something nearer or cut off at the image edge: look from another side"


def in_view(cam: dict, intrinsics: dict, point: np.ndarray, margin: float) -> bool:
    """Whether ``point`` projects into the image of the pinhole camera at ``cam`` (looking along
    its +x), at least ``margin`` of the image width and height inside its edges."""
    x, y, z = pose_compose(pose_inverse(cam), {"p": [float(v) for v in point], "q": [1.0, 0.0, 0.0, 0.0]})["p"]
    if x <= 0.05:
        return False
    w, h = intrinsics["width"], intrinsics["height"]
    f = (h / 2.0) / math.tan(math.radians(intrinsics["fovy"]) / 2.0)
    u, v = w / 2.0 - y * f / x, h / 2.0 - z * f / x
    return margin * w <= u <= (1.0 - margin) * w and margin * h <= v <= (1.0 - margin) * h


# Opt-in, STEWARD_HANDOFF_PIXELS_FIX: fewest pixels a camera in charge
# must image a region's box with (at its perception resolution) to take the region over: three
# times a region's ``PerceptionConfig.min_points``.
HANDOFF_MIN_PIXELS = 3 * PerceptionConfig().min_points


def _imaged_pixels(cam: dict, intrinsics: dict, corners: np.ndarray, rows_per_degree: float) -> float:
    """Pixels of the image rectangle around ``corners`` (eight box corners in the map frame) in the
    pinhole camera at ``cam``, at the resolution perception segments that camera's frames at
    (:func:`steward.ego.perception.decimated` to ``rows_per_degree`` rows per degree of ``fovy``)."""
    h = int(intrinsics["height"])
    step = -(-h // max(1, math.ceil(rows_per_degree * float(intrinsics["fovy"]))))
    rows = h // step if step > 1 else h
    f = (rows / 2.0) / math.tan(math.radians(intrinsics["fovy"]) / 2.0)
    inv = pose_inverse(cam)
    us, vs = [], []
    for c in corners:
        x, y, z = pose_compose(inv, {"p": [float(v) for v in c], "q": [1.0, 0.0, 0.0, 0.0]})["p"]
        if x <= 0.05:
            return 0.0
        us.append(-y * f / x)
        vs.append(-z * f / x)
    return (max(us) - min(us)) * (max(vs) - min(vs))


class EgoRuntime:
    if _assembly_enabled():
        @cached_property
        def observation_audit(self):
            return decision_views.Audit()

        @cached_property
        def _observation_io(self):
            return threading.RLock()
    def __init__(self, link: RobotLink, robot_model: dict, config: RuntimeConfig | None = None,
                 out_dir: Path | None = None, segmenter: Segmenter | None = None, arm: Arm | None = None):
        """``arm`` is the body's planar arm (:mod:`steward.ego.arm`); without one the body is the
        mobile kitchen robot, whose lift, reach slide and wrist are the planar arm itself."""
        self.link = link
        self.config = config or RuntimeConfig()
        if _assembly_enabled():
            self.capability_configuration = capabilities.snapshot()
            self.capability_configuration['runtime'] = dict(perceptionHz=self.config.perception_hz,
                decisionObservation=self.config.decision_observation)
            self._configuration_pending = True
            import json
            print('STEWARD_CAPABILITIES ' + json.dumps(self.capability_configuration, sort_keys=True), file=sys.stderr, flush=True)
            from steward.ego.receipt_log import configuration
            configuration(self.capability_configuration)
        if self.config.localization_apply and self.config.localization_config is None:
            raise ValueError("localization_apply requires localization_config")
        if not math.isfinite(self.config.localization_interval_s) or self.config.localization_interval_s <= 0:
            raise ValueError("localization_interval_s must be finite and positive")
        self._feedback = LocalizationFeedback()
        self._next_localization = 0.0
        self._localization_epoch = None
        self._localization_error = None
        self._fusion_stats = {"mappedHeaders": 0, "visualFrames": 0, "acceptedVisual": 0,
                              "independentSamRequests": 0, "visualErrors": 0}
        self._localization_segmenter = None
        self.estimator = EgoEstimator(robot_model=robot_model)
        self.localizer = None
        self._localization_status = {"enabled": False}
        if self.config.localization_config is not None:
            from steward.ego.distance_localization import LocalizationConfig, SegmentedLocalizer
            self.localizer = SegmentedLocalizer(robot_model, LocalizationConfig.load(Path(self.config.localization_config)))
            self._localization_status = {"enabled": True, "state": "waiting"}
            if self.config.localization_apply:
                self._localization_segmenter = segmenter or Segmenter.from_files(
                    cache_dir=None if out_dir is None else out_dir/"localization-sam-cache")
        unknown = [c for c in self.config.cameras or () if c not in self.estimator.cameras]
        if unknown:
            raise ValueError(f"RuntimeConfig.cameras {unknown} are not cameras of the robot model "
                             f"({', '.join(self.estimator.cameras)})")
        self.near_camera = self._resolve_near_camera()
        self._arm_joints = {j["id"]: j["type"]["value"] for j in robot_model["body"]["joints"]
                            if j["type"]["value"] in ("prismatic", "revolute")}
        self.segmenter = segmenter
        self.segmentation_preview = SegmentationPreview()
        self.capture_observation = None
        self.camera_mounts = {}
        if segmenter is not None:
            self.estimator.config.semantic_shape_weight = segmenter.config.shape_weight
            self.estimator.config.semantic_label_floor = segmenter.config.label_floor
        self._keyframe: dict[str, dict] = {}  # camera → sensor header of its last segmented frame
        if _assembly_enabled():
            self._observation_io = threading.RLock()
            self.observation_audit = decision_views.Audit()
            self._decision_frames = {}
            self._previous_decision_frames = {}
            self._fused_stamps = {}
            self._latest_segmented_frames = {}
            self._decision_samples = {}
            self.decision_motion = {}
            self._observation_reason = 'periodic'
            self._observation_skill = None
        self._pose_sample: tuple[float, float, float] | None = None
        self._still_since: float | None = None
        self._missing_cameras: frozenset[str] = frozenset()
        self.segmentation = {"frames": 0, "cached": 0, "skipped": 0, "failures": 0, "lastSeconds": None,
                             "lastError": None}
        self.esim = Esim(robot_model, self.config.esim, arm)
        self.arm = self.esim.arm
        if self.config.near_range_m is None:
            self.config = replace(self.config, near_range_m=self._body_near_range())
        self._arm_esims: dict[str, Esim] = {}
        if isinstance(self.arm, PiperArm):
            for side in ("L", "R"):
                planner = (self.esim if side == self.arm.config.arm else
                           Esim(robot_model, self.config.esim,
                                PiperArm(robot_model, replace(self.arm.config, arm=side))))
                planner._ids = self.esim._ids
                self._arm_esims[side] = planner
        self._arm_selection_lock = threading.RLock()
        self.out_dir = out_dir
        if _assembly_enabled():
            self.estimator.precision_probe_path = out_dir / 'precision_probe.jsonl' if out_dir is not None else None
        self._lock = threading.RLock()
        self._running = False
        self._thread: threading.Thread | None = None
        self.receipts: dict[str, dict] = {}
        self.last_error: str | None = None
        self._last_clock_alert: str | None = None
        self.control_owner: str | None = None
        self.perception_mode: str | None = None
        self.alerts: list[dict] = []
        self.plan: dict | None = None
        self._episode: int | None = None  # the world's episode number of the last sensor frame
        self._generation = 0  # counts restarts: state read in one episode is not applied in the next
        self._receipt_generation: dict[str, int] = {}  # receipt id -> the generation it was predicted in
        self._looked_at: dict[str, float] = {}  # target id -> body stamp of its last fresh look
        self._roles: dict[str, str] = {}  # the latest role assignment, kept unless clearly outweighed
        self.activity: collections.deque[dict] = collections.deque(maxlen=ACTIVITY_MAX)
        self._activity_ids = itertools.count(1)
        self.body_controls = None
        self.boot = uuid.uuid4().hex  # a console drops the activity it shows when this changes
        self._input_lock = threading.Lock()
        self.inputs: list[dict] = []  # Ego API requests as applied, with their world time (:meth:`apply`)
        self._alert_ids = itertools.count(1)
        if _assembly_enabled():
            self.executor = SkillExecutor(lambda cmd: self.link.command(self.arm.command(cmd)), self._motion_state,
                                          self._mark_held, self.config.motion,
                                          shift=self._shift_track, on_error=lambda msg: self.alert(msg, "skill"),
                                          on_finish=self._skill_finished, on_release=self._released,
                                          posterior=self._posterior_look,
                                          placement_evidence=self._placement_evidence,
                                          on_release_target=self._released,
                                          assemble_onto=self._assemble_onto,
                                          fasten=self._fasten,
                                          validate_placement=self._validate_placement,
                                          prepare_place_surface=self._prepare_place_surface,
                                          on_begin=self._skill_begin, clock=self.link,
                                          closed_drawers=self._closed_drawer_ids, drawer_plan=self._drawer_plan,
                                          pin=self._pin_track, furniture=self._furniture_id,
                                          contents=self._content_ids, content_positions=self._content_positions,
                                          resettle=self._resettle_contents,
                                          home_empty=lambda tick: self.arm.home_empty(self.link.command, tick),
                                          deploy_working=(lambda tick: self.arm.deploy_working(self.link.command, tick)
                                                          if callable(getattr(self.arm, "deploy_working", None))
                                                          else None),
                                          motion_policy=self.arm.motion_policy)
            from steward.ego.assembly_release_height import enforce_floor
            self.executor._assembly_release_floor = lambda plan: enforce_floor(self, plan)
            self.executor._frame_period_s = self.config.keyframe_max_s
            self.executor._observe_decision = self._observe_decision
            from steward.ego.grasp_diagnostics import after_lift
            self.executor._grasp_diagnostic_after_lift = lambda eid: after_lift(self, eid)
            from steward.ego.hand_observation import after_lift as inspect_hand
            self.executor._inspect_hand_after_lift = lambda eid, **kw: inspect_hand(self, eid, **kw)
            from steward.ego.grasp_binding import after_lift as verify_load, receipt as load_receipt
            self.executor._verify_load_after_lift = lambda eid, job, plan, pickup: verify_load(self, eid, job, plan, pickup)
            self.executor._load_binding_receipt = lambda eid: load_receipt(self.estimator, eid)
            def remember_binding_target(plan):
                from steward.ego.grasp_binding import enabled
                if enabled():
                    with self._lock:
                        self.estimator._binding_pickup_snapshot = deepcopy(self.estimator.tracks.get(plan['target']))
            self.executor._prepare_load_binding = remember_binding_target
            from steward.ego.memory_checkpoint import create
            self._memory_checkpoint = create(self)
        else:
            self.executor = SkillExecutor(lambda cmd: self.link.command(self.arm.command(cmd)), self._motion_state,
                                          self._mark_held, self.config.motion,
                                          shift=self._shift_track, on_error=lambda msg: self.alert(msg, "skill"),
                                          on_finish=self._skill_finished, on_release=self._released,
                                          posterior=self._posterior_look, fastened=self._fastened,
                                          placement_evidence=self._placement_evidence,
                                          on_release_target=self._released,
                                          assemble_onto=self._assemble_onto,
                                          fasten=self._fasten,
                                          validate_placement=self._validate_placement,
                                          on_begin=self._skill_begin, clock=self.link,
                                          closed_drawers=self._closed_drawer_ids, drawer_plan=self._drawer_plan,
                                          pin=self._pin_track, furniture=self._furniture_id,
                                          contents=self._content_ids, content_positions=self._content_positions,
                                          resettle=self._resettle_contents,
                                          home_empty=lambda tick: self.arm.home_empty(self.link.command, tick),
                                          deploy_working=(lambda tick: self.arm.deploy_working(self.link.command, tick)
                                                          if callable(getattr(self.arm, "deploy_working", None))
                                                          else None),
                                          verify_screw_seat=self._verify_screw_seat,
                                          replan_pick=self._replan_pick,
                                          replan_insert_place=self._replan_insert_place,
                                          motion_policy=self.arm.motion_policy)
        self._view_scene: tuple[dict, int, float] | None = None  # (ES dict, version, stamp) for the view
        # The belief part of the motion state, recorded under ``_lock`` at each read and around each
        # perception update; :meth:`_motion_state` falls back on it while another thread holds the lock.
        self._motion_belief: dict | None = None
        self._latest_frame: dict | None = None  # the perception loop's latest primary camera frame, for fresh looks
        self.face_error: str | None = None  # why the latest camera image for faces could not be fetched
        self._face_thread: threading.Thread | None = None
        from steward.ego.view import EgoViewRenderer
        renderer = EgoViewRenderer()
        self.view = ViewLoop("ego", lambda settings: self._render_view(renderer, settings), renderer.close)

    # --------------------------------------------------------------- lifecycle
    def start(self) -> None:
        """Start perception in a worker thread. The first frame is taken there too: RGB-D frames
        are rendered on the world's main thread, which may be the caller."""
        self._running = True
        self.link.arm("perception", pulls=False)
        self._thread = threading.Thread(target=self._loop, name="ego-perception", daemon=True)
        self._thread.start()
        self._face_thread = threading.Thread(target=self._face_loop, name="ego-faces", daemon=True)
        self._face_thread.start()
        self.view.start()

    def stop(self) -> None:
        self._running = False
        self.link.closed = True
        self.view.stop()
        for thread in (self._thread, self._face_thread):
            if thread is not None:
                thread.join(timeout=2.0)
        if _assembly_enabled():
            memory = getattr(self, '_memory_checkpoint', None)
            if memory is not None:
                # Lifecycle barrier only; control/perception never wait for disk.
                try: memory.flush(timeout=2.0)
                except TimeoutError: pass

    if _assembly_enabled():
        def _poll_once(self, decision=None) -> None:
            # Worker and action-boundary captures share one IO owner. A decision
            # already holds the input/skill clock, so it must not wait for the worker.
            with self._observation_io:
                old = getattr(self, '_observation_reason', 'periodic')
                if not hasattr(self, '_keyframe'):
                    self._keyframe = {}
                if not hasattr(self, '_fused_stamps'):
                    self._fused_stamps = {}
                if not hasattr(self, '_latest_segmented_frames'):
                    self._latest_segmented_frames = {}
                self._observation_reason = decision or 'periodic'
                try:
                    self._poll_observation(decision)
                    memory = getattr(self, "_memory_checkpoint", None)
                    if memory is not None:
                        with self._lock:
                            memory.after_observation()
                finally:
                    self._observation_reason = old
    else:
        def _poll_once(self) -> None:
            frame = self.link.sensors()
            if frame.get("imaging") != "rgbd":
                mode = "detections"
            else:
                mode = "rgbd" if frame.get("masks", True) else "rgbd-segmenter"
            # A fast look-around steps farther than the heading window in which a long table is fully
            # inside the head camera, and a border-truncated region does not start a track. Slow the
            # turn only while perception keeps keyframes; fusing every frame already samples that window.
            self.executor._keyframed = mode == "rgbd-segmenter"
            if mode != self.perception_mode:
                with self._lock:
                    if self.perception_mode is not None:
                        # The sensors changed kind (a phase switch): objects are perceived afresh with
                        # the new pipeline; what the gripper holds and the running skill are kept.
                        self.estimator.forget_objects()
                    self.perception_mode = mode
                    for planner in self._arm_esims.values():
                        planner.piper_detections = planner.arm.config if mode == "detections" else None
                    self.segmentation_preview.clear()
                    self._keyframe = {}
                    self._pose_sample = None
                    self._still_since = None
            cameras = self._cameras(frame)
            if mode in ("rgbd", "rgbd-segmenter"):
                due = [c for c in cameras if mode == "rgbd" or self._keyframe_due(frame, c)]
                whole = [decode_rgbd(self.link.rgbd(camera)) for camera in due]
                if mode == "rgbd" and whole:
                    # Keep the primary camera's frame for fresh looks: renders stay on this thread
                    # alone. One fetched from a skill thread starves against that skill's own clock
                    # hold (the world does not pump while pinned) and interleaves its mask-shuffle
                    # draws with perception's, so a recorded run would no longer replay exactly.
                    self._latest_frame = whole[0]
                if mode == "rgbd-segmenter":
                    whole = [rgbd for rgbd in whole if not self._idle_near_frame(rgbd)]
                pairs = [(decimated(rgbd, self._perception_rows(rgbd), self.config.depth_join), rgbd) for rgbd in whole]
                unmasked = [pair for pair in pairs if pair[0]["mask"] is None]
                if unmasked and not self._segment(unmasked):
                    pairs = [pair for pair in pairs if pair[0]["mask"] is not None]
                self._fuse_camera_frames(frame, pairs)
                return
            frame = {**frame, "cameras": [c for c in frame.get("cameras", []) if c["id"] in cameras],
                     "detections": [d for d in frame.get("detections", []) if d.get("camera") in cameras]}
            localization_frames = self._localization_frames(frame, [])
            self._latest_frame = frame  # fresh looks read this frame; renders stay on this thread alone
            with self._lock:
                if self._stale_frame(frame):
                    return
                if self._new_episode(frame):
                    self._restart()
                self._advance_localization(frame, localization_frames)
                frame = self._feedback_header(frame)
                self._keep_motion_belief()  # what a motion loop reads while this update runs
                self.estimator.update(frame)
                self._publish_view_scene()
                self._keep_motion_belief()

    def _fuse_camera_frames(self, frame, pairs):
        """Publish synchronized camera estimates and return the fused pairs, or None for a stale batch."""
        frames = [rgbd for rgbd, _whole in pairs]
        localization_frames = self._localization_frames(frame, frames)
        with self._lock:
            if self._stale_frame(frame):
                self._redraw_stale_keyframe(frame, pairs)
                return None
            if self._new_episode(frame):
                self._restart()
            self._advance_localization(frame, localization_frames)
            frame = self._feedback_header(frame)
            pairs = [(self._feedback_frame(rgbd), self._feedback_frame(full)) for rgbd, full in pairs]
            frames = [rgbd for rgbd, _whole in pairs]
            self._keep_motion_belief()  # what a motion loop reads while this update runs
            if not frames:
                self.estimator.update_body(frame)
            for rgbd, full in pairs:
                self.estimator.update_rgbd(rgbd, defer=self._handoff(rgbd, frames))
                self._look_at_faces(full)
            self._publish_view_scene()
            self._keep_motion_belief()
        return pairs

    if _assembly_enabled():
        def _observe_decision(self, reason, skill=None):
            if not decision_views.enabled(self) or not getattr(self, '_running', False):
                return
            if (self.executor._stop.is_set() and
                    getattr(self.executor, '_observation_thread', None) == threading.get_ident()):
                return
            with self._observation_io:
                old = self._observation_skill
                self._observation_skill = skill
                try:
                    from steward.ego.assembly_session import check_budget
                    check_budget()
                    # Reuse the caller's hold; acquiring a second clock hold here
                    # would deadlock behind the action that requested this look.
                    _, _, owner = decision_views.context(self.executor)
                    on_worker = owner == threading.get_ident() or getattr(
                        self.executor, '_observation_thread', None) == threading.get_ident()
                    hold = (self.executor._hold if on_worker else 'input') or 'input'
                    with self._holding(hold):
                        self._poll_once(decision=reason)
                except Exception as exc:
                    # A missing frame adds no new admission/confirmation gate.
                    self.observation_audit.errors += 1
                    self.observation_audit.emit('error', reason=reason, error=type(exc).__name__)
                finally:
                    self._observation_skill = old

        def _observation_context(self):
            skill, phase, _ = decision_views.context(self.executor)
            return dict(skill=getattr(self, '_observation_skill', None) or skill, phase=phase,
                        reason=getattr(self, '_observation_reason', 'periodic'))

        def _poll_observation(self, decision=None) -> None:
            frame = self.link.sensors()
            memory = getattr(self, "_memory_checkpoint", None)
            if memory is not None:
                memory.before_observation(frame)
            with self._lock:
                if self._new_episode(frame):
                    self._restart()
            if frame.get("imaging") != "rgbd":
                mode = "detections"
            else:
                mode = "rgbd" if frame.get("masks", True) else "rgbd-segmenter"
            # A fast look-around steps farther than the heading window in which a long table is fully
            # inside the head camera, and a border-truncated region does not start a track. Slow the
            # turn only while perception keeps keyframes; fusing every frame already samples that window.
            self.executor._keyframed = mode == "rgbd-segmenter"
            if mode != self.perception_mode:
                with self._lock:
                    if self.perception_mode is not None:
                        # The sensors changed kind (a phase switch): objects are perceived afresh with
                        # the new pipeline; what the gripper holds and the running skill are kept.
                        self.estimator.forget_objects()
                    self.perception_mode = mode
                    self.segmentation_preview.clear()
                    self._keyframe = {}
                    self._fused_stamps = {}
                    self._latest_segmented_frames = {}
                    self._decision_frames, self._previous_decision_frames = {}, {}
                    self._decision_samples, self.decision_motion = {}, {}
                    self.observation_audit.latest.clear()
                    self._pose_sample = None
                    self._still_since = None
            cameras = self._cameras(frame)
            if mode in ("rgbd", "rgbd-segmenter"):
                sparse = decision_views.enabled(self) and getattr(self, '_running', False)
                _, phase, _ = decision_views.context(self.executor)
                request = getattr(self, '_precision_view_request', None)
                requested = (sparse and request and request.get('cameras') and not request.get('captured')
                             and frame['stamp'] > request['after'])
                force = decision or requested
                periodic_anchors = dict(self._keyframe) if force else {}
                due = [c for c in cameras if (
                    (force and (self._fused_stamps.get(c) != frame['stamp']
                               or requested and c in request['cameras']))
                    or (not force and (mode == 'rgbd' and (not sparse or phase in ('precision', 'survey'))
                                         or self._keyframe_due(frame, c))))]
                targeted = set(request['cameras']) & set(due) if request and not request.get('captured') and frame['stamp'] > request['after'] else set()
                if targeted:
                    self._observation_reason = 'targeted_request'
                whole = [decode_rgbd(self.link.rgbd(camera)) for camera in due]
                if mode == "rgbd" and whole:
                    self._latest_frame = whole[0]
                self._latest_native_frames = {**getattr(self, '_latest_native_frames', {}),
                                              **{f['camera']: f for f in whole}}
                if targeted:
                    request['captured'] = True
                    self._precision_native_frames = {f['camera']: f for f in whole if f['camera'] in targeted}
                    request['nativeResolutions'] = {f['camera']: [int(f['rgb'].shape[1]), int(f['rgb'].shape[0])]
                        for f in whole if f['camera'] in targeted and 'rgb' in f}
                if mode == "rgbd-segmenter" and not force:
                    whole = [rgbd for rgbd in whole if rgbd['camera'] in targeted or not self._idle_near_frame(rgbd)]
                pairs = [(rgbd if rgbd['camera'] in targeted else
                          decimated(rgbd, self._perception_rows(rgbd), self.config.depth_join), rgbd) for rgbd in whole]
                unmasked = [pair for pair in pairs if pair[0]["mask"] is None]
                if unmasked and not self._segment(unmasked):
                    pairs = [pair for pair in pairs if pair[0]["mask"] is not None]
                # Additional decision views must not postpone a fine phase's next
                # periodic view. Only the originally requested cameras replace the
                # periodic anchor, as they did before decision scheduling.
                for camera, anchor in periodic_anchors.items():
                    if camera not in targeted:
                        self._keyframe[camera] = anchor
                frames = [rgbd for rgbd, _whole in pairs]
                localization_frames = self._localization_frames(frame, frames)
                with self._lock:
                    if self._stale_frame(frame):
                        self._redraw_stale_keyframe(frame, pairs)
                        return
                    if self._new_episode(frame):
                        self._restart()
                    self._advance_localization(frame, localization_frames)
                    frame = self._feedback_header(frame)
                    pairs = [(self._feedback_frame(rgbd), self._feedback_frame(full)) for rgbd, full in pairs]
                    frames = [rgbd for rgbd, _whole in pairs]
                    self._keep_motion_belief()  # what a motion loop reads while this update runs
                    if not frames:
                        self.estimator.update_body(frame)
                        self.observation_audit.body_updates += 1
                    precision_samples, recovered = {}, 0
                    for rgbd, full in pairs:
                        from steward.ego.support_registration import motion_due, observe_motion
                        if motion_due(self, full):
                            # Reuse the existing anonymous mask at native RGB-D scale;
                            # small recesses must not vanish in the ordinary decimator.
                            motion_frame = full
                            if full.get('mask') is None and rgbd.get('mask') is not None:
                                native_mask = np.asarray(Image.fromarray(rgbd['mask'].astype(np.int32)).resize(
                                    (full['rgb'].shape[1], full['rgb'].shape[0]), Image.Resampling.NEAREST))
                                motion_frame = dict(full, mask=native_mask)
                            observe_motion(self, motion_frame)
                        precision_targets = tuple(request.get('entities', ())) if rgbd['camera'] in targeted else ()
                        if precision_targets:
                            result = self.estimator.update_rgbd(rgbd, precision_targets=precision_targets)
                            recovered += (result or {}).get('associationRecoveredCount', 0)
                            for eid in precision_targets:
                                track = self.estimator.tracks.get(eid)
                                if track is not None and track.manipulation_view is not None:
                                    precision_samples[eid] = track.manipulation_view
                        else:
                            self.estimator.update_rgbd(rgbd, defer=None if rgbd['camera'] in targeted else self._handoff(rgbd, frames))
                        from steward.ego.grasp_diagnostics import cache_views
                        cache_views(self, rgbd, full)
                        self._look_at_faces(full)
                        if rgbd['camera'] not in periodic_anchors or rgbd['camera'] in targeted:
                            self._keyframe[rgbd['camera']] = rgbd['header']
                        full['_observation_id'] = self.observation_audit.processed(
                            rgbd, **self._observation_context(), fused=True)
                        self._fused_stamps[rgbd['camera']] = rgbd['header']['stamp']
                        self._latest_segmented_frames[rgbd['camera']] = rgbd
                    if decision or targeted:
                        self._remember_decision_frames([(f, f) for c, f in self._latest_native_frames.items()
                            if self._fused_stamps.get(c) == f['header']['stamp']])
                    if targeted:
                        # A later camera without this target must not erase a valid
                        # independently assigned view from another camera in the batch.
                        for eid in request.get('entities', ()):
                            track = self.estimator.tracks.get(eid)
                            if track is not None:
                                track.manipulation_view = precision_samples.get(eid)
                        if request.get('entities'):
                            request.update(associationMode='independent_masks_v1',
                                targetViewCount=len(precision_samples), associationRecoveredCount=recovered)
                        request['completed'] = True
                        request['frameStamps'] = [rgbd['header']['stamp'] for rgbd in frames if rgbd['camera'] in targeted]
                    self._publish_view_scene()
                    self._keep_motion_belief()
                return
            frame = {**frame, "cameras": [c for c in frame.get("cameras", []) if c["id"] in cameras],
                     "detections": [d for d in frame.get("detections", []) if d.get("camera") in cameras]}
            localization_frames = self._localization_frames(frame, [])
            self._latest_frame = frame
            with self._lock:
                if self._stale_frame(frame):
                    return
                if self._new_episode(frame):
                    self._restart()
                self._advance_localization(frame, localization_frames)
                frame = self._feedback_header(frame)
                self._keep_motion_belief()  # what a motion loop reads while this update runs
                self.estimator.update(frame)
                self._publish_view_scene()
                self._keep_motion_belief()

        def _remember_decision_frames(self, pairs):
            # Keep each camera's previous decision, not the previous encoder tick.
            # Native pixels carry their own pose/stamp; existing feature-motion
            # checks still compare against their saved registration at this instant.
            if not hasattr(self, '_decision_frames'):
                self._decision_frames, self._previous_decision_frames = {}, {}
            for raw, full in pairs:
                camera = raw['camera']
                previous = self._decision_frames.get(camera)
                if previous is not None and previous['header']['stamp'] != full['header']['stamp']:
                    self._previous_decision_frames[camera] = previous
                full['_observation_id'] = raw.get('_observation_id')
                self._decision_frames[camera] = full
            # Object motion is measured between observations, never against the
            # encoder clock advanced by sparse updates. Held objects are followed
            # by FK and are not independently measured object velocities.
            previous = getattr(self, '_decision_samples', {})
            current, motion = {}, {}
            stamps = {full['header']['stamp'] for _, full in pairs}
            for track in self.estimator.tracks.values():
                if track.held or track.last_seen not in stamps:
                    continue
                point = np.asarray(track.pos, float).copy()
                current[track.id] = (track.last_seen, point)
                prior = previous.get(track.id)
                if prior is not None and track.last_seen > prior[0]:
                    dt = track.last_seen - prior[0]
                    motion[track.id] = dict(previousAt=prior[0], observedAt=track.last_seen,
                        displacementM=(point-prior[1]).tolist(), velocityMps=((point-prior[1])/dt).tolist(),
                        source='decision_observation_pair')
            if current:
                # Co-timed nested action boundaries reuse the same pair.
                if any(k not in previous or v[0] != previous[k][0] for k,v in current.items()):
                    self.decision_motion = motion
                    self._decision_samples = current

        def decision_history(self, camera):
            """Current and previous decision pixels, with their original pose/stamp."""
            with self._lock:
                frames = (getattr(self, '_previous_decision_frames', {}).get(camera),
                          getattr(self, '_decision_frames', {}).get(camera))
                self.observation_audit.consume(decision_views.context(self.executor)[0],
                    [f['_observation_id'] for f in frames if f is not None and f.get('_observation_id')],
                    'decision_history_read')
                return frames

    def localization_status(self) -> dict:
        """Snapshot of optional continuous localization, including prediction/rejection status.

        Feedback is used by Ego-State and skills only with ``localization_apply`` enabled.
        """
        with self._lock:
            return copy.deepcopy(self._localization_status)

    def localization_preview(self, episode: str | None, version: str | None) -> dict:
        """Return the latest estimate and zero-distance cells if the viewer's map is older."""
        with self._lock:
            status = self._localization_status
            if self.localizer is None or "stamp" not in status:
                return {"enabled": status["enabled"]}
            result = {k: status[k] for k in ("enabled", "stamp", "episode", "pose", "state", "mapVersion", "mapClearedCells")}
            tracker = self.localizer.tracker
            if tracker.origin is None or (str(status["episode"]) == episode and str(status["mapVersion"]) == version):
                return result
            grid = status["mapGrid"]
            occupied = tracker.occupied
            heights = tracker.config.height_edges_m
        # Insertions publish a fresh occupancy array. Readers can encode a snapshot outside the lock.
        return result | {"grid": grid, "heightEdgesM": heights,
                         "zeroCells": [np.argwhere(layer).ravel().tolist() for layer in occupied]}

    def _feedback_header(self, header: dict | None) -> dict | None:
        if header is None or not self.config.localization_apply:
            return header
        projected = self._feedback.project(header)
        if projected is not header:
            self._fusion_stats["mappedHeaders"] += 1
        return projected

    def _feedback_frame(self, frame: dict) -> dict:
        if not self.config.localization_apply:
            return frame
        return {**frame, "header": self._feedback_header(frame["header"])}

    def _localization_frames(self, header: dict, frames: list[dict]) -> list[dict]:
        if not self.config.localization_apply:
            return frames
        if header.get("episode") != self._localization_epoch:
            self._localization_epoch, self._next_localization = header.get("episode"), 0.0
        if header["stamp"] + 1e-9 < self._next_localization:
            return []
        camera = self.localizer.selector.config.camera
        selected = next((f for f in frames if f["camera"] == camera), None)
        if selected is None:
            available = {c["id"] for c in header.get("cameras", [])}
            if camera not in available:
                self._localization_error = f"localization camera unavailable: {camera}"
                return []
            selected = decode_rgbd(self.link.rgbd(camera))
        self._next_localization = selected["header"]["stamp"] + self.config.localization_interval_s
        if "labels" not in selected:
            self._fusion_stats["independentSamRequests"] += 1
            try:
                prediction = self._localization_segmenter.segment(selected["rgb"])
            except SegmenterError as error:
                self._fusion_stats["visualErrors"] += 1
                if self._localization_error is None:
                    self.alert(f"融合定位分割失败，继续里程计预测：{error}", "localization")
                self._localization_error = str(error)
                return []
            selected = {**selected, "mask": prediction.mask, "labels": prediction.labels}
        self._localization_error = None
        return [selected]

    def _advance_localization(self, header: dict, frames: list[dict]) -> None:
        if self.localizer is None:
            return
        camera = self.localizer.selector.config.camera
        selected = next((f for f in frames if f["camera"] == camera), None)
        sample = header if selected is None else selected["header"]
        tracker = self.localizer.tracker
        if tracker.episode == sample["episode"] and tracker.stamp is not None and sample["stamp"] <= tracker.stamp:
            return
        result = self.localizer.predict(sample) if selected is None else self.localizer.observe(selected)
        self._localization_status = {"enabled": True, **result}
        if self.config.localization_apply:
            self._feedback.publish(result)
            self._fusion_stats["visualFrames"] += int(selected is not None)
            self._fusion_stats["acceptedVisual"] += int(result["accepted"])
            self._localization_status.update(applied=True, visualError=self._localization_error)
        if self.out_dir is not None:
            self.out_dir.mkdir(parents=True, exist_ok=True)
            with (self.out_dir / "localization.jsonl").open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(self._localization_status, allow_nan=False) + "\n")

    def _cameras(self, frame: dict) -> list[str]:
        """The cameras to perceive with: those of the robot model (or ``RuntimeConfig.cameras``) that
        the world's robot provides, primary first. A camera the world lacks (its scene was built
        with an older robot model) is reported once as an operator alert."""
        if _assembly_enabled():
            wanted = [c for c, (_, sensor) in self.estimator.cameras.items()
                      if not sensor.get("onDemand") and (self.config.cameras is None or c in self.config.cameras)]
        else:
            wanted = [c for c in self.estimator.cameras if self.config.cameras is None or c in self.config.cameras]
        provided = {c["id"] for c in frame.get("cameras", [])}
        if _assembly_enabled():
            self._provided_camera_ids = provided
        missing = frozenset(c for c in wanted if c not in provided)
        if missing and missing != self._missing_cameras:
            self.alert(f"世界中的机器人没有相机 {', '.join(sorted(missing))}：场景可能按旧的机器人模型构建，"
                       "运行 steward build-kitchen 重建", "runtime")
        self._missing_cameras = missing
        return [c for c in wanted if c in provided]

    def _body_near_range(self) -> float:
        """Distance from the primary camera, at the model's initial posture with the base at the origin, to the
        farthest grasp point the arm reaches: ``tool_offset + reach_max`` ahead, ``lateral`` aside, at ``lift_min``."""
        g = self.arm.geometry
        cam = np.asarray(self.estimator.camera_pose({"x": 0.0, "y": 0.0, "yaw": 0.0})["p"], float)
        far = np.array([g.tool_offset + g.reach_max, g.lateral, g.lift_min], float)
        return float(np.linalg.norm(far - cam))

    def _resolve_near_camera(self) -> str | None:
        """The camera in charge of near regions (:attr:`RuntimeConfig.near_camera`); None when
        perception uses a single camera. Raises ``ValueError`` for a camera perception does not use."""
        if _assembly_enabled():
            used = [c for c, (_, sensor) in self.estimator.cameras.items()
                    if not sensor.get("onDemand") and (self.config.cameras is None or c in self.config.cameras)]
        else:
            used = [c for c in self.estimator.cameras if self.config.cameras is None or c in self.config.cameras]
        if self.config.near_camera is not None:
            if self.config.near_camera not in used:
                raise ValueError(f"RuntimeConfig.near_camera {self.config.near_camera!r} is not a camera perception "
                                 f"uses ({', '.join(used)})")
            return self.config.near_camera
        if len(used) < 2:
            return None
        return max(used, key=lambda c: self.estimator.camera_intrinsics(c)["fovy"])

    def _note_pose(self, frame: dict) -> None:
        """Remember whether the base has stayed still since the previous polled pose."""
        odo = frame["odometry"]
        pose = (float(odo["x"]), float(odo["y"]), float(odo["yaw"]))
        prev, stamp = self._pose_sample, float(frame["stamp"])
        self._pose_sample = pose
        if prev is None or stamp < (self._still_since or stamp):
            self._still_since = stamp
            return
        shifted = math.hypot(pose[0] - prev[0], pose[1] - prev[1]) >= 0.01 \
            or abs(wrap_angle(pose[2] - prev[2])) >= 0.02
        if shifted:
            self._still_since = stamp

    if _assembly_enabled():
        def request_precision_view(self, targets, after):
            """One local RGB-D acquisition; camera choice uses only robot calibration.

            The normal perception worker owns camera/segmenter IO. A request forces
            fresh keyframes without starting a second segmentation service call.
            """
            with self._lock:
                est = self.estimator
                configured = getattr(self.config, 'cameras', None)
                used = [c for c, (_, sensor) in est.cameras.items()
                        if not sensor.get("onDemand") and (configured is None or c in configured)]
                cameras = [c for c in used if any(
                    np.linalg.norm(np.asarray(p)-est.camera_pose(camera=c)['p']) <= .8 and
                    in_view(est.camera_pose(camera=c), est.camera_intrinsics(c), p, 0.) for p in targets)]
                request = dict(after=after, cameras=cameras, requested=True,
                               reason='targeted_fresh_frame' if cameras else 'no_close_camera_in_fov')
                self._precision_view_request = request
                return request

        def finish_precision_view(self, request):
            with self._lock:
                if getattr(self, '_precision_view_request', None) is request:
                    self._precision_view_request = None

    def _keyframe_due(self, frame: dict, camera: str) -> bool:
        if _assembly_enabled():
            request = getattr(self, '_precision_view_request', None)
            if (request and camera in request['cameras'] and not request.get('captured')
                    and frame['stamp'] > request['after']):
                return True
        cfg, last = self.config, self._keyframe.get(camera)
        self._note_pose(frame)
        if _assembly_enabled():
            if (decision_views.enabled(self) and getattr(self, '_running', False) and last is not None
                    and decision_views.context(self.executor)[1] in ('transport', 'idle')
                    and not self.executor._look):
                return False
        if last is None:
            return True
        odo, was = frame["odometry"], last["odometry"]
        elapsed = float(frame["stamp"]) - float(last["stamp"])
        throttle = _sam_keyframe_throttle()
        if throttle is not None:
            return self._keyframe_due_throttled(frame, camera, last, elapsed, *throttle)
        if elapsed < 0 or elapsed >= cfg.keyframe_max_s:
            return True
        moved = math.hypot(odo["x"] - was["x"], odo["y"] - was["y"]) >= cfg.keyframe_move_m
        handled = camera == self.near_camera and self._arm_moved(last, frame)
        # A closed look dwells within a degree of a frame taken while the base was still
        # moving. That stop is its own image. A look that goes on to open drawers keeps the
        # coarser stop: those drawers are approached from the estimate the turn already made.
        closed_look = self.executor._look and not self.executor.config.inspect_closed_drawers
        yaw_eps = 0.005 if closed_look else 0.02
        # The same closed look samples the turn every 0.04 rad. The coarser step is the one
        # a drawer visit keeps, so that approach stays on the frames it already measured.
        turn_rad = 0.04 if closed_look else cfg.keyframe_turn_rad
        turned = abs(wrap_angle(odo["yaw"] - was["yaw"])) >= turn_rad
        changed = math.hypot(odo["x"] - was["x"], odo["y"] - was["y"]) >= 0.02 \
            or abs(wrap_angle(odo["yaw"] - was["yaw"])) >= yaw_eps
        settled = self._still_since is not None and float(frame["stamp"]) - self._still_since >= cfg.keyframe_still_s \
            and changed
        return elapsed >= cfg.keyframe_min_s and (moved or turned or handled or settled)

    def _keyframe_due_throttled(self, frame: dict, camera: str, last: dict, elapsed: float,
                                min_s: float, max_s: float) -> bool:
        """Opt-in, ``STEWARD_SAM_KEYFRAME_THROTTLE=min_s,max_s``:
        :meth:`_keyframe_due` with fewer keyframes outside a look-around. Each keyframe costs the
        remote SAM service ~5 s of its four workers (15 s when several cases share it) while the
        world waits, and driving or arm motion made every perception period a keyframe.

        - A look-around keeps Steward's own sampling (every period while it turns, a stop on
          each dwell): it is how a small cup is found.
        - Otherwise a move, turn or arm motion makes a keyframe only ``min_s`` of world time
          after the last one; the base or arm coming to rest still makes one at once (the view a
          pick or place is planned from).
        - A robot that has not moved at all since the last keyframe is segmented again only
          every ``max_s`` instead of ``keyframe_max_s``: nothing in these scenes moves by itself,
          and the agent thinking for a minute cost several identical keyframes."""
        cfg = self.config
        if elapsed < 0:
            return True
        odo, was = frame["odometry"], last["odometry"]
        look = bool(self.executor._look)
        closed_look = look and not self.executor.config.inspect_closed_drawers
        yaw_eps = 0.005 if closed_look else 0.02
        turn_rad = 0.04 if closed_look else cfg.keyframe_turn_rad
        moved = math.hypot(odo["x"] - was["x"], odo["y"] - was["y"]) >= cfg.keyframe_move_m
        turned = abs(wrap_angle(odo["yaw"] - was["yaw"])) >= turn_rad
        handled = camera == self.near_camera and self._arm_moved(last, frame)
        changed = math.hypot(odo["x"] - was["x"], odo["y"] - was["y"]) >= 0.02 \
            or abs(wrap_angle(odo["yaw"] - was["yaw"])) >= yaw_eps
        still = self._still_since is not None and float(frame["stamp"]) - self._still_since >= cfg.keyframe_still_s
        if look:
            return elapsed >= cfg.keyframe_max_s or moved or turned or handled or (still and changed)
        arm_at_rest = camera == self.near_camera and not self._arm_moving(frame) and self._arm_moved(last, frame)
        if still and (changed or arm_at_rest):
            return True  # come to rest somewhere new: the view the next plan is made from
        if moved or turned or handled:
            return elapsed >= min_s
        return elapsed >= max_s

    def _arm_moving(self, frame: dict) -> bool:
        """Whether the arm's joints changed since the
        previous polled frame (by a tenth of the keyframe step), for :meth:`_keyframe_due_throttled`."""
        prev, self._arm_sample = getattr(self, "_arm_sample", None), dict(frame.get("joints", {}))
        if prev is None:
            return True
        for jid, kind in self._arm_joints.items():
            if jid in prev and jid in frame.get("joints", {}):
                dq = frame["joints"][jid] - prev[jid]
                step = self.config.keyframe_arm_m if kind == "prismatic" else self.config.keyframe_arm_turn_rad
                if abs(dq if kind == "prismatic" else wrap_angle(dq)) >= 0.1 * step:
                    return True
        return False

    def _arm_moved(self, last: dict, frame: dict) -> bool:
        """Whether arm motion or any gripper's state changed enough for a near-camera keyframe."""
        current, previous = dict(frame.get("grippers") or {}), dict(last.get("grippers") or {})
        if "gripper" in frame or "gripper" in last:
            current[""] = frame.get("gripper") or {}
            previous[""] = last.get("gripper") or {}
        if current.keys() != previous.keys():
            return True
        for link, grip in current.items():
            was = previous[link]
            if (grip.get("state") != was.get("state")
                    or any(bool(grip.get(k)) != bool(was.get(k)) for k in ("holding", "holdingHandle"))):
                return True
        for jid, kind in self._arm_joints.items():
            if jid not in frame["joints"] or jid not in last["joints"]:
                continue
            dq = frame["joints"][jid] - last["joints"][jid]
            if (abs(dq) >= self.config.keyframe_arm_m if kind == "prismatic"
                    else abs(wrap_angle(dq)) >= self.config.keyframe_arm_turn_rad):
                return True
        return False

    def _handoff(self, rgbd: dict, batch: list[dict]):
        """The regions of ``rgbd`` that a camera in charge of their range fuses instead
        (:attr:`RuntimeConfig.near_camera`): a predicate on the corners of a region's box, true
        when a camera in charge has the whole box in view; or None to fuse all. A camera in charge
        that sees only part of the box (a long table up close) leaves the region to this one."""
        others = [f for f in batch if f is not rgbd]
        if self.near_camera is None or not others:
            return None
        cfg, est = self.config, self.estimator
        near = rgbd["camera"] == self.near_camera
        cam_p = np.asarray(est.camera_pose(rgbd["header"]["odometry"], rgbd["camera"])["p"], float)
        views = [(f["camera"] == self.near_camera, est.camera_pose(f["header"]["odometry"], f["camera"]),
                  est.camera_intrinsics(f["camera"])) for f in others]

        def defer(corners: np.ndarray) -> bool:
            near_region = float(np.linalg.norm(corners.mean(axis=0) - cam_p)) < cfg.near_range_m
            if near_region == near:
                return False
            return any(all(in_view(pose, intrinsics, c, cfg.handoff_margin) for c in corners)
                       and (not resolve or _imaged_pixels(pose, intrinsics, corners, rows_per_degree) >= HANDOFF_MIN_PIXELS)
                       for is_near, pose, intrinsics in views if is_near == near_region)
        # Opt-in, STEWARD_HANDOFF_PIXELS_FIX=1: hands a region over only to
        # a camera in charge that images it with enough pixels to measure it. The wide near camera
        # (480x360, 100 deg) shows a 2 cm screw head a metre away as a few pixels, under a region's
        # ``min_points``: the head camera deferred every screw to it and the screws never got a track.
        resolve = os.environ.get("STEWARD_HANDOFF_PIXELS_FIX") == "1"
        rows_per_degree = cfg.perception_rows_per_degree
        return defer

    def _perception_rows(self, rgbd: dict) -> int:
        """Most image rows ``rgbd`` is segmented and fused at
        (:attr:`RuntimeConfig.perception_rows_per_degree`)."""
        return max(1, math.ceil(self.config.perception_rows_per_degree * rgbd["fovy"]))

    def _idle_near_frame(self, rgbd: dict) -> bool:
        """Whether ``rgbd`` is a frame of the near camera with nothing in the range that camera is
        in charge of: fewer pixels than a region needs lie nearer than ``near_range_m`` once the
        floor and the robot's own links are left out. Such a frame is not segmented (it is counted
        as ``skipped``); what it shows farther away is the other cameras' to measure, and they
        see it with several times the pixels."""
        if rgbd["camera"] != self.near_camera:
            return False
        limits = PerceptionConfig()
        _ys, _xs, points, on_body = self._seen_points(rgbd, self.config.near_range_m)
        with self._lock:
            cam = np.asarray(self.estimator.camera_pose(rgbd["header"]["odometry"], rgbd["camera"])["p"], float)
        near = ~on_body & (points[:, 2] > limits.floor_cut) & (np.linalg.norm(points - cam, axis=1) < self.config.near_range_m)
        if int(near.sum()) >= limits.min_points:
            return False
        self._keyframe[rgbd["camera"]] = rgbd["header"]
        self.segmentation["skipped"] += 1
        return True

    def _seen_points(self, rgbd: dict, max_depth: float | None = None,
                     ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """The pixels of ``rgbd`` with a depth (under ``max_depth`` when given) as map-frame points.

        :returns: ``(ys, xs, points, on_body)``: pixel rows and columns, the N×3 points, and which
            of them lie on the robot's own links as the frame's header reports the body."""
        depth = rgbd["depth"]
        valid = np.isfinite(depth) & (depth > 0.05)
        if max_depth is not None:
            valid &= depth < max_depth
        ys, xs = np.nonzero(valid)
        h, w = depth.shape
        f = (h / 2.0) / math.tan(math.radians(rgbd["fovy"]) / 2.0)
        d = depth[ys, xs].astype(np.float64)
        local = np.stack([d, -(xs - (w - 1) / 2.0) * d / f, -(ys - (h - 1) / 2.0) * d / f], axis=1)
        with self._lock:
            cam = self.estimator.camera_pose(rgbd["header"]["odometry"], rgbd["camera"])
            points = local @ matrix_from_quat(cam["q"]).T + np.asarray(cam["p"], float)
            on_body = self.estimator.on_body_at(points, rgbd["header"])
        return ys, xs, points, on_body

    def _depth_without_body(self, rgbd: dict) -> np.ndarray:
        """The depth of ``rgbd`` with the pixels on the robot's own links set to 0, for the
        geometric fill: depth clustering, unlike a world mask, cannot tell the arm from an object
        standing on the table under it. Only pixels within the body's reach of the camera are tested."""
        depth = np.array(rgbd["depth"], dtype=np.float32, copy=True)
        with self._lock:
            reach = self.estimator.body_reach(self.estimator.camera_pose(camera=rgbd["camera"])["p"])
        ys, xs, _points, on_body = self._seen_points(rgbd, reach)
        depth[ys[on_body], xs[on_body]] = 0.0
        return depth

    def _depth_clusters(self, rgbd: dict) -> tuple[np.ndarray, np.ndarray, DepthClusters]:
        """For one frame: its depth without the robot's body, the world's up direction in its
        camera frame, and the segmenter's depth clusters of it (:meth:`Segmenter.clusters`)."""
        with self._lock:
            cam = self.estimator.camera_pose(rgbd["header"]["odometry"], rgbd["camera"])
        up_cam = matrix_from_quat(cam["q"]).T @ np.array([0.0, 0.0, 1.0])
        depth = self._depth_without_body(rgbd)
        if self.fixed_base:
            import inspect
            if "fixed_base" in inspect.signature(self.segmenter.clusters).parameters:
                return depth, up_cam, self.segmenter.clusters(depth, rgbd["fovy"], up_cam, fixed_base=True)
        return depth, up_cam, self.segmenter.clusters(depth, rgbd["fovy"], up_cam)

    def _capture_segmentation(self, rgbd: dict, base: Segmentation, result: Segmentation) -> None:
        """Keep SAM instances before depth processing for a recorded named camera."""
        if "_stride" not in rgbd:
            return
        cfg = self.segmenter.config
        rgbd["_sam"] = dict(mask=result.mask.copy(), labels=result.labels.copy(),
                            backend=cfg.service,
                            cache_hit=base.cached and result.zoom_cached is not False,
                            base_cached=base.cached, zoom_cached=result.zoom_cached)

    def _segment(self, pairs: list[tuple[dict, dict]]) -> bool:
        """Fill ``mask`` and ``labels`` of the frames of one instant from the robot's segmenter.

        :param pairs: ``(frame, whole)`` per camera: the frame perception fuses and the frame as
            the camera took it, from which the segmenter enlarges its crops.
        :returns: False (and an operator alert on the first failure in a row) when the frames
            could not be segmented; none of them is filled then."""
        for rgbd, _whole in pairs:
            self._keyframe[rgbd["camera"]] = rgbd["header"]
        stats = self.segmentation
        if _assembly_enabled():
            if self.segmenter is None:
                error = "this phase level sends no instance masks and the robot has no segmenter (steward ego --segmentation-config)"
            else:
                try:
                    # What the depth alone shows is worked out while the service is asked about the
                    # colours: the wait for its answer is otherwise idle, and longer than this work.
                    with ThreadPoolExecutor(max_workers=len(pairs), thread_name_prefix="depth") as pool:
                        ahead = [pool.submit(self._depth_clusters, rgbd) for rgbd, _whole in pairs]
                        results = self.segmenter.segment_frames(
                            [(rgbd["rgb"], None if whole is rgbd else whole["rgb"]) for rgbd, whole in pairs])
                        views = [future.result() for future in ahead]
                    zoomed = self.segmenter.zoom_frames(
                        [(result, rgbd["rgb"], depth, rgbd["fovy"], up_cam, None if whole is rgbd else whole["rgb"])
                         for (rgbd, whole), result, (depth, up_cam, _clusters) in zip(pairs, results, views)],
                        [clusters for _depth, _up_cam, clusters in views])
                    for (rgbd, _whole), base, result, (depth, up_cam, clusters) in zip(pairs, results, zoomed, views):
                        self._capture_segmentation(rgbd, base, result)
                        result = self.segmenter.fill(result, depth, rgbd["fovy"], up_cam, clusters)
                        result = self.segmenter.peel(result, rgbd["rgb"], depth, rgbd["fovy"])
                        rgbd["mask"], rgbd["labels"] = result.mask, result.labels
                except SegmenterError as exc:
                    error = str(exc)
                    for rgbd, _whole in pairs:
                        rgbd["mask"] = None
                else:
                    stats["frames"] += len(results)
                    stats["cached"] += sum(result.cached for result in results)
                    asked = [result.seconds for result in results if not result.cached]
                    if asked:
                        stats["lastSeconds"] = round(max(asked), 2)
                    stats["lastError"] = None
                    for rgbd, _ in pairs:
                        self.observation_audit.processed(rgbd, **self._observation_context())
                    return True
        else:
            if self.segmenter is None:
                error = "this phase level sends no instance masks and the robot has no segmenter (steward ego --segmentation-config)"
            else:
                try:
                    # What the depth alone shows is worked out while the service is asked about the
                    # colours: the wait for its answer is otherwise idle, and longer than this work.
                    with ThreadPoolExecutor(max_workers=len(pairs), thread_name_prefix="depth") as pool:
                        ahead = [pool.submit(self._depth_clusters, rgbd) for rgbd, _whole in pairs]
                        results = self.segmenter.segment_frames(
                            [(rgbd["rgb"], None if whole is rgbd else whole["rgb"]) for rgbd, whole in pairs])
                        views = [future.result() for future in ahead]
                    zoomed = self.segmenter.zoom_frames(
                        [(result, rgbd["rgb"], depth, rgbd["fovy"], up_cam, None if whole is rgbd else whole["rgb"])
                         for (rgbd, whole), result, (depth, up_cam, _clusters) in zip(pairs, results, views)],
                        [clusters for _depth, _up_cam, clusters in views])
                    for (rgbd, _whole), base, result, (depth, up_cam, clusters) in zip(pairs, results, zoomed, views):
                        self._capture_segmentation(rgbd, base, result)
                        result = self.segmenter.fill(result, depth, rgbd["fovy"], up_cam, clusters)
                        result = self.segmenter.peel(result, rgbd["rgb"], depth, rgbd["fovy"])
                        rgbd["mask"], rgbd["labels"] = result.mask, result.labels
                except SegmenterError as exc:
                    error = str(exc)
                    for rgbd, _whole in pairs:
                        rgbd["mask"] = None
                else:
                    for (rgbd, _whole), result in zip(pairs, zoomed):
                        self.segmentation_preview.publish(rgbd["camera"], rgbd["header"]["stamp"], rgbd["rgb"], result)
                    stats["frames"] += len(results)
                    stats["cached"] += sum(result.cached for result in results)
                    asked = [result.seconds for result in results if not result.cached]
                    if asked:
                        stats["lastSeconds"] = round(max(asked), 2)
                    stats["lastError"] = None
                    return True
        stats["failures"] += len(pairs)
        if stats["lastError"] is None:
            self.alert(f"图像分割失败，本帧只更新机器人自身状态：{error}", "runtime")
        stats["lastError"] = error
        return False

    @contextlib.contextmanager
    def _holding(self, hold: str):
        """Renew ``hold`` every ``hold_renew_s`` wall seconds while the block runs, so the world
        stays stopped for a woken loop that works longer than its hold lease."""
        done = threading.Event()

        def renew() -> None:
            while not done.wait(self.config.hold_renew_s):
                try:
                    self.link.renew(hold)
                except (HttpError, OSError):
                    pass  # the world is gone or restarting; the next wait reports it

        thread = threading.Thread(target=renew, name=f"renew-{hold}", daemon=True)
        thread.start()
        try:
            yield
        finally:
            done.set()
            thread.join()

    def _face_loop(self) -> None:
        """With detections, which carry no colours, fetch a camera image every ``appearance_poll_s``
        wall seconds while an object whose face is remembered lies within range, and remember the
        faces it shows. It holds no world clock: perception and control never wait for it."""
        while self._running:
            time.sleep(self.config.appearance_poll_s)
            if self.perception_mode != "detections":
                continue
            with self._lock:
                cam_p = np.asarray(self.estimator.camera_pose()["p"], float)
                due = any(not t.held and t.footprint <= self.config.appearance_max_m
                          and float(np.linalg.norm(t.pos - cam_p)) <= self.config.appearance_range_m
                          for t in self.estimator.tracks.values())
            if not due:
                continue
            try:
                frames = self._camera_frames()
            except (HttpError, OSError) as exc:
                self.face_error = f"camera image for faces unavailable: {exc}"
                continue
            with self._lock:
                for rgbd in frames:
                    self._look_at_faces(rgbd)
            self.face_error = None

    def _camera_frames(self) -> list[dict]:
        """One fresh decoded RGB-D frame from each camera perception uses, primary first."""
        return [self._feedback_frame(decode_rgbd(self.link.rgbd(c))) for c in self._cameras(self.link.sensors())]

    def _telemetry_scene(self) -> dict:
        """The Ego-State sent as telemetry, each object carrying its scene-level role as the state
        variable ``role`` (``src: inferred``) next to its perceived category."""
        roles = {o["id"]: (o["role"], o["roleConfidence"]) for o in self.summary()["objects"]}
        scene = self.ego_state().to_dict()
        for ent in scene["entities"]:
            if ent["id"] in roles:
                role, p = roles[ent["id"]]
                ent.setdefault("stateVars", {})["role"] = {"value": role, "unc": {"kind": "categorical", "p": {role: p}},
                                                           "src": "inferred"}
        return scene

    def _publish_view_scene(self) -> None:
        """Hand the view a copy of the Ego-State taken right after a perception update (the caller
        holds the lock), so rendering never waits for the next update to finish."""
        self._view_scene = (self.estimator.to_scene().to_dict(), self.estimator.version, self.estimator.stamp)

    def _render_view(self, renderer: EgoViewRenderer, settings) -> tuple[bytes, str, dict]:
        scene = self._view_scene
        if scene is None:
            with self._lock:
                self._publish_view_scene()
            scene = self._view_scene
        ego, version, stamp = scene
        return renderer.render(ego, settings), "image/jpeg", {"esVersion": version, "t": round(stamp, 3)}

    def _redraw_stale_keyframe(self, frame: dict, pairs: list) -> None:
        """Return a discarded keyframe's slot so the next poll can segment the view. Leave a slot already
        booked by a newer frame alone."""
        for rgbd, _whole in pairs:
            camera, header = rgbd["camera"], rgbd["header"]
            booked = self._keyframe.get(camera)
            if booked is not None and (booked is header or booked.get("stamp") == header.get("stamp")):
                del self._keyframe[camera]
                self.segmentation["redrawn"] = int(self.segmentation.get("redrawn", 0)) + 1

    def _stale_frame(self, frame: dict) -> bool:
        """Skip out-of-order updates within a numbered episode.

        Without episode numbers, a clock rollback of at least five seconds signals a reset.
        A change in numbering always goes through the normal episode transition.
        """
        if frame.get("episode") != self._episode:
            return False
        lag = float(self.estimator.stamp) - float(frame["stamp"])
        if lag > 1e-6 and (self._episode is not None or lag < 5.0):
            self.stale_frames_skipped = getattr(self, "stale_frames_skipped", 0) + 1
            return True
        return False

    def _new_episode(self, frame: dict) -> bool:
        """Whether ``frame`` is from a new episode (the console's reset action or a scenario load): its
        ``episode`` differs from the last frame's, or, from a world that numbers none, its clock
        went backwards. A reset at the very start of an episode leaves the clock where it was."""
        episode, self._episode = self._episode, frame.get("episode")
        if episode is not None and frame.get("episode") != episode:
            return True
        return frame["stamp"] < self.estimator.stamp - 1e-6

    def _restart(self) -> None:
        """A new episode started, which the robot experiences as a reboot: forget the whole
        Ego-State and everything derived from it (receipts, roles, looks, keyframes) and
        cancel any running skill. Track ids start again at ``e:1``."""
        self.executor.cancel()
        if _assembly_enabled():
            from steward.ego.action_budget import Clock
            self.executor._action_clock = Clock()
        self._generation += 1
        if _assembly_enabled():
            memory = getattr(self, "_memory_checkpoint", None)
            if memory is not None:
                memory.reset()
        self.estimator = EgoEstimator(robot_model=self.estimator.robot_model, config=self.estimator.config)
        if _assembly_enabled():
            self.estimator.precision_probe_path = self.out_dir / 'precision_probe.jsonl' if self.out_dir is not None else None
            self._support_hole_watch = None
            self._precision_view_request = None
            self._precision_native_frames = {}
            self._latest_native_frames = {}
            self._decision_frames = {}
            self._previous_decision_frames = {}
            self._fused_stamps = {}
            self._latest_segmented_frames = {}
            self._decision_samples = {}
            self.decision_motion = {}
            self.observation_audit = decision_views.Audit()
        self.receipts.clear()
        self._receipt_generation.clear()  # skills predicted before now are of another episode
        self._roles.clear()
        self._looked_at.clear()
        self._keyframe = {}
        self.segmentation_preview.clear()
        self._pose_sample = None
        self._still_since = None
        self._motion_belief = None
        if self.localizer is not None:
            self.localizer.tracker.reset()
            self._localization_status = {"enabled": True, "state": "waiting"}
        self._feedback.reset()
        self._next_localization = 0.0
        self._localization_epoch = None
        self._localization_error = None
        self._latest_frame = None  # another episode's pixels say nothing about this one's objects

    def _loop(self) -> None:
        """Perceive every ``1 / perception_hz`` seconds of world time, from the time the runtime started;
        the world waits for each update but does not step for it alone (``freeze_idle``).
        Each episode's first successful update is reported immediately, even while idle."""
        period = 1.0 / self.config.perception_hz
        telemetry_every = max(1, int(self.config.perception_hz / self.config.telemetry_hz))
        k = 0
        telemetry_episode = object()
        t: float | None = None
        while self._running:
            try:
                t = self.link.wait_until(None if t is None else t + period, "perception", pulls=False)
            except (HttpError, OSError) as exc:
                self.last_error = f"robot port unavailable: {exc}"
                time.sleep(period)
                continue
            except SkillFailed as exc:
                # A paused world (a perception fault waiting for the operator) or a slow clock must not
                # kill perception for the rest of the episode: log it once, keep waiting, resume on ack.
                self.last_error = f"robot clock: {exc}"
                if self.last_error != self._last_clock_alert:
                    self._last_clock_alert = self.last_error
                    self.alert(f"感知循环等待世界时钟失败：{exc}", "runtime")
                time.sleep(period)
                continue
            try:
                # The whole update runs under the hold, not only the remote request: a fill, peel
                # or fusion longer than the lease would let the world step mid-update, and the
                # frames a look samples would then depend on this machine's speed.
                with self._holding("perception"):
                    self._poll_once()
                k += 1
                if self._episode != telemetry_episode or k % telemetry_every == 0:
                    self.link.telemetry(self._telemetry_scene())
                    telemetry_episode = self._episode
                self.last_error = None
                self._last_clock_alert = None
            except (HttpError, OSError) as exc:
                self.last_error = f"robot port unavailable: {exc}"
            except Exception as exc:  # noqa: BLE001 - perception must keep running; the operator is alerted
                self.last_error = f"{type(exc).__name__}: {exc}"
                self.alert(f"感知循环出现异常：{type(exc).__name__}: {exc}", "runtime")
        try:
            self.link.release("perception")
        except (HttpError, OSError):
            pass  # the world is gone or restarting; its hold lease expires on its own

    def apply(self, request: dict, fn, at: float | None = None, then: float | None = None):
        """Apply one Ego API request (``method``, ``path``, ``query``, ``body``) at a world instant, after
        the control loops due then, and append it with that time to :attr:`inputs`. A replay
        (:func:`steward.ego.server.replay`) passes the recorded time ``at`` and the next one, ``then``,
        at which the world stops for the next request."""
        with self._input_lock:
            try:
                t = self.link.wait_until(at, "input", rank=1)
            except (HttpError, OSError):
                return fn()  # no world clock (the robot port is unreachable): applied now, not recorded
            try:
                return fn()
            finally:
                self.inputs.append({"t": t, **request})
                if then is None:
                    self.link.release("input")
                else:
                    self.link.arm("input", then, rank=1)

    # --------------------------------------------------------------- state
    def ego_state(self) -> SceneState:
        """The belief, with the robot itself as it is now: objects are as old as the last
        perception update, but the body's own pose and joints are read live. With a slow segmenter
        the last update can be tens of seconds and a whole drive old, and a plan made from that
        self pose (a dock, a place height from the load in the hand) belongs to where the robot
        no longer is."""
        # The body is read after waiting out an RGB-D update in progress (seconds under load) --
        # read before it, the self pose and the load in the hand were already that old when
        # composed -- but not while holding the lock, so a slow sensor service does not stall
        # perception. A belief that moved on meanwhile (another update, or a reset) has a body at
        # least as new as the one read: that one is the answer then.
        with self._lock:
            generation = self._generation
        if _assembly_enabled():
            try:
                live = self.link.sensors()
                memory = getattr(self, "_memory_checkpoint", None)
                if memory is not None:
                    memory.before_observation(live)
            except Exception:  # noqa: BLE001 - the belief's own self pose is a usable answer when the body cannot be reached
                live = None
            with self._lock:
                est = self.estimator
                if live is not None and (generation != self._generation
                                         or live.get("odometry") is None or live.get("stamp") is None
                                         or live["stamp"] < est.stamp - 1e-6
                                         or (live.get("episode") is not None and self._episode is not None
                                             and live["episode"] != self._episode)):
                    live = None  # older than the belief, or another episode's body: the belief's own
                skill, _, owner = decision_views.context(self.executor)
                if owner == threading.get_ident():
                    self.observation_audit.consume(skill)
                return est.to_scene(self._feedback_header(live))
        else:
            try:
                live = self.link.sensors()
            except Exception:  # noqa: BLE001 - the belief's own self pose is a usable answer when the body cannot be reached
                live = None
            with self._lock:
                est = self.estimator
                if live is not None and (generation != self._generation
                                         or live.get("odometry") is None or live.get("stamp") is None
                                         or live["stamp"] < est.stamp - 1e-6
                                         or (live.get("episode") is not None and self._episode is not None
                                             and live["episode"] != self._episode)):
                    live = None  # older than the belief, or another episode's body: the belief's own
                return est.to_scene(self._feedback_header(live))

    def _motion_state(self) -> dict:
        """What the body is doing now, for the motion loop.

        Odometry, joints and the gripper come from the robot's live sensor header, not from the
        belief: with a real segmenter the next RGB-D frame can be seconds or tens of seconds
        away, and a motion loop that grades its progress on the perception clock either stalls
        or reads a frame rendered before it started and calls the turn failed. Objects stay the
        estimate they are — the body only needs to know where it is.

        Nor may the loop wait for the belief's lock: an RGB-D update holds it for its whole
        duration (seconds on a loaded host), the world clock goes on once the loop's hold lapses,
        and a turn or drive that set its ramp before the wait finds its deadline passed with the
        base still at the first set point. While another thread holds the lock, the objects are
        those recorded when the perception update in progress began (everything changed before
        it is in there) or at the last read, whichever came later."""
        if _assembly_enabled():
            if self._lock.acquire(blocking=False):
                try:
                    belief = self._keep_motion_belief()
                finally:
                    self._lock.release()
            else:
                belief = self._motion_belief
                if belief is None:  # obey the exploration budget even on the first belief read
                    from steward.ego.look_timeout import active, remaining, LookExpired
                    from steward.ego.fasten_sequence import active as drive_active
                    acquired = self._lock.acquire(timeout=remaining(math.inf)) if active() or drive_active() else self._lock.acquire()
                    if not acquired:
                        remaining(math.inf)
                        raise LookExpired('exploration waiting for initial belief')
                    try:
                        belief = self._keep_motion_belief()
                    finally:
                        self._lock.release()
        else:
            if self._lock.acquire(blocking=False):
                try:
                    belief = self._keep_motion_belief()
                finally:
                    self._lock.release()
            else:
                belief = self._motion_belief
                if belief is None:  # nothing recorded yet: nothing to fall back on but waiting
                    with self._lock:
                        belief = self._keep_motion_belief()
        state = {key: dict(value) if isinstance(value, dict) else value for key, value in belief.items()}
        if _assembly_enabled():
            ids = state.pop('_observation_frames', ())
            skill = decision_views.context(self.executor)[0]
            state['entities'] = decision_views.Evidence(state['entities'],
                lambda: self.observation_audit.consume(skill, ids, 'motion_entities_read'))
        state.pop("generation", None)
        try:
            live = self.link.sensors()
        except Exception:  # noqa: BLE001 - the belief is still a usable answer when the body cannot be reached
            return self.arm.virtualize(state)
        # A body from another episode than the objects (a reset race: a clock behind the belief's,
        # or another episode number) is not mixed in: the body and the objects of one answer
        # belong to one episode, so the belief is returned whole.
        if (live.get("stamp") is not None and belief.get("stamp") is not None and live["stamp"] < belief["stamp"] - 1e-6) \
                or (live.get("episode") is not None and belief.get("episode") is not None
                    and live["episode"] != belief["episode"]) or belief.get("generation") != self._generation:
            return self.arm.virtualize(state)
        live = self._feedback_header(live)
        if _assembly_enabled():
            memory = getattr(self, "_memory_checkpoint", None)
            if memory is not None:
                memory.note_body(live)
        for key in ("stamp", "odometry", "joints", "gripper", "grippers"):
            if live.get(key) is not None:
                state[key] = live[key]
        return self.arm.virtualize(state)

    def _keep_motion_belief(self) -> dict:
        """Record (and return) the belief part of the motion state; the caller holds ``_lock``."""
        est = self.estimator
        if _assembly_enabled():
            self._motion_belief = {
                "generation": self._generation, "episode": self._episode, "stamp": est.stamp, "odometry": dict(est.odometry), "joints": dict(est.joints),
                "gripper": dict(est.gripper), "grippers": dict(est.grippers), "posed": est.posed,
                "_observation_frames": tuple(self.observation_audit.latest.values()),
                "entities": {t.id: {"p": t.pos.tolist(), "category":t.category, "lastSeenAt":t.last_seen}
                             for t in est.tracks.values()}}
        else:
            self._motion_belief = {
                "generation": self._generation, "episode": self._episode, "stamp": est.stamp, "odometry": dict(est.odometry), "joints": dict(est.joints),
                "gripper": dict(est.gripper), "grippers": dict(est.grippers), "posed": est.posed,
                "entities": {t.id: {"p": t.pos.tolist()} for t in est.tracks.values()}}
        return self._motion_belief

    def _mark_held(self, track_id: str) -> str:
        """Record the grasp the skill just felt, measured against the body as it is now: the last
        perception update can be a slow segmentation old, from before the base docked and the arm
        reached down, and an offset taken against it leaves the load believed half a metre from
        the hand (every place then plans its height from there)."""
        generation, at, body = self._skill_generation(), self.estimator.stamp, None
        try:
            body = self.link.sensors()
            at = float(body.get("stamp", at))  # the body's clock, now
        except Exception:  # noqa: BLE001 - the belief's own clock and pose are a usable second best
            body = None
        if _assembly_enabled():
            with self._lock:
                if not self._same_episode(generation, body):  # the skill or the body is another episode's
                    return track_id
                body = self._feedback_header(body)
                held = self.estimator.mark_held(track_id, at, gripper=self.arm.geometry.gripper, body=body, verify_binding=True)
                track = getattr(self.estimator, 'tracks', {}).get(held)
                if track is not None and track.held_tool_feature is not None:
                    virtual = self.arm.joints_of((body or {}).get('joints', self.estimator.joints),
                                                (body or {}).get('odometry', self.estimator.odometry))
                    track.held_tool_feature['graspWrist'] = {k:virtual.get(k,0.) for k in ('wrist_roll','wrist_pitch')}
                if track is not None:
                    from steward.ego.grasp_diagnostics import closed
                    closed(self, track, body)
                return held
        else:
            with self._lock:
                if not self._same_episode(generation, body):  # the skill or the body is another episode's
                    return track_id
                body = self._feedback_header(body)
                held = self.estimator.mark_held(track_id, at, gripper=self.arm.geometry.gripper, body=body)
                track = getattr(self.estimator, 'tracks', {}).get(held)
                if track is not None and track.held_tool_feature is not None:
                    virtual = self.arm.joints_of((body or {}).get('joints', self.estimator.joints),
                                                (body or {}).get('odometry', self.estimator.odometry))
                    track.held_tool_feature['graspWrist'] = {k:virtual.get(k,0.) for k in ('wrist_roll','wrist_pitch')}
                return held

    if _assembly_enabled():
        def _released(self, track_id: str, spot: list[float], target: dict | None = None) -> None:
            """A place knows where it let go; the belief is told, not left to infer it later -- at the
            height the hand is at now, not the carry height the last perception update saw."""
            generation = self._skill_generation()
            try:
                body = self.link.sensors()
            except Exception:  # noqa: BLE001 - the last estimated height is a usable second best
                body = None
            with self._lock:
                if not self._same_episode(generation, body):  # the skill or the body is another episode's
                    return
                self.estimator.release_at(track_id, spot, body=self._feedback_header(body), target=target)
                memory = getattr(self, "_memory_checkpoint", None)
                if memory is not None:
                    memory.note_body(body)
                from steward.ego.memory_checkpoint import event
                event(self, "release_completed")
    else:
        def _released(self, track_id: str, spot: list[float], target: dict | None = None,
                      tip_roll: float | None = None) -> None:
            """A place knows where it let go; the belief is told, not left to infer it later -- at the
            height the hand is at now, not the carry height the last perception update saw."""
            generation = self._skill_generation()
            try:
                body = self.link.sensors()
            except Exception:  # noqa: BLE001 - the last estimated height is a usable second best
                body = None
            with self._lock:
                if not self._same_episode(generation, body):  # the skill or the body is another episode's
                    return
                self.estimator.release_at(track_id, spot, body=self._feedback_header(body), target=target, tip_roll=tip_roll)

    def _posterior_look(self, object_id: str, _plan: dict) -> dict:
        """After a place or tighten, take the look a pick gets and report what the belief now says
        about the object: its observed height and settled state, and whether the position it stands
        at is still the release plan's prediction rather than an observation."""
        self._fresh_look(object_id)  # the raw look, not the pick's throttle: this one is the evidence
        with self._lock:
            # A merge mid-skill can have replaced the id; the old name still names the object.
            track = self.estimator.tracks.get(self.estimator.canonical_id(object_id))
            if track is None:
                return {"observed": False, "note": f"{object_id} is no longer believed"}
            return {"observed": track.predicted_spot is None, "settled": bool(track.settled),
                    "existence": round(float(track.existence), 2),
                    "z": round(float(track.pos[2]), 3),
                    "p": [round(float(v), 3) for v in track.pos],
                    "predictedSpot": None if track.predicted_spot is None
                    else [round(float(v), 3) for v in track.predicted_spot]}

    def _fastened(self, screw_id: str, part_id: str, hole_id: str | None) -> None:
        """A tighten finished: the screw stops being a separate object and its hole is marked done."""
        generation = self._skill_generation()
        with self._lock:
            if generation != self._generation:  # the skill belongs to another episode's belief
                return
            if self.estimator.mark_fastened(screw_id, part_id, hole_id):
                self._publish_view_scene()

    def _skill_generation(self) -> int:
        """The generation the running skill was predicted in: a callback reached after a reset (the
        old skill thread paused past it) belongs to that skill's episode, not to the current one.
        Outside a skill thread, the current generation."""
        name = threading.current_thread().name
        job = self.executor.jobs.get(name[len("skill-"):]) if name.startswith("skill-") else None
        if job is None:
            return self._generation
        return self._receipt_generation.get(job.receipt, -1)

    def _placement_evidence(self, track_id: str) -> dict:
        with self._lock:
            if self._skill_generation() != self._generation:
                return {"ok": None, "status": "unknown", "entity": track_id,
                        "reason": "sensor session changed since the action"}
            return self.estimator.placement_evidence(track_id)

    def _same_episode(self, generation: int, body: dict | None) -> bool:
        """Whether a skill event of ``generation``, with ``body`` read for it, belongs to the
        current episode; the caller holds ``_lock``."""
        if generation != self._generation:
            return False
        return not (body is not None and body.get("episode") is not None and self._episode is not None
                    and body["episode"] != self._episode)

    def _shift_track(self, track_id: str, delta: list[float]) -> None:
        with self._lock:
            self.estimator.shift(track_id, delta)

    def _pin_track(self, track_id: str, pinned: bool) -> None:
        """Keep a track's box still while a drawer in it is opened and closed.

        A drawer keeps the name ``drawer`` while it is pinned, so a view of the open drawer
        cannot rename it and make the close refuse. Furniture is only held still: its name stays."""
        with self._lock:
            track = self.estimator.tracks.get(track_id)
            if track is None:
                return
            if pinned and not track.pinned:
                track.pin_observed_age = max(0., self.estimator.stamp - track.last_seen)
            elif not pinned:
                track.pin_observed_age = None
            track.pinned = pinned
            if pinned and track.category == "drawer":
                track.label = "drawer"

    def _furniture_id(self, drawer_id: str) -> str | None:
        """The floor-standing piece whose footprint holds ``drawer_id``, if one is known."""
        with self._lock:
            drawer = self.estimator.tracks.get(drawer_id)
            if drawer is None:
                return None
            host = self.estimator._furniture_of(drawer)
            return None if host is None else host.id

    def _content_ids(self, drawer_id: str) -> list[str]:
        """Small tracks on a drawer's floor, held still while the robot looks along the drawer."""
        with self._lock:
            drawer = self.estimator.tracks.get(drawer_id)
            if drawer is None:
                return []
            # Only the bear, pistol and bottles. A bowl born on the first side step
            # is not held: pinning it froze a wrong name onto the pistol.
            return [tid for tid in self.estimator._near_drawer(drawer)
                    if self.estimator.tracks[tid].category in _CONTENT]

    def _content_positions(self, drawer_id: str) -> dict[str, list[float]]:
        """Positions of those tracks just before the drawer is pushed back."""
        with self._lock:
            return self.estimator.content_positions(drawer_id)

    def _resettle_contents(self, drawer_id: str, delta: list[float], before: dict[str, list[float]]) -> list[str]:
        """Bring back contents a late view of the open drawer left in front of it."""
        with self._lock:
            return self.estimator.resettle(drawer_id, np.asarray(delta, float), before)

    # ------------------------------------------------------------- Ego API
    @property
    def selectable_arms(self) -> tuple[str, ...]:
        """Arm names accepted by prediction and skill execution."""
        return tuple(self._arm_esims)

    @property
    def fixed_base(self) -> bool:
        """The body's root never moves (``EsimConfig.fixed_root``): navigate is refused."""
        return bool(self.config.esim.fixed_root)

    @property
    def fixed_heading(self) -> bool:
        """The body's root cannot turn either (``EsimConfig.fixed_heading``): every turn is refused."""
        return bool(self.config.esim.fixed_root and self.config.esim.fixed_heading)

    def _base_view(self) -> dict:
        """What the model must know about a base that cannot move, in its own state view; nothing otherwise."""
        if not self.fixed_base:
            return {}
        return {"base": FIXED_HEADING_NOTE if self.fixed_heading else FIXED_BASE_NOTE}

    def summary(self) -> dict:
        if _assembly_enabled():
            from steward.ego import supply_reliability as sr
        es = self.ego_state()
        me = es.entity(SELF_ID)
        p = me.pose.value
        holding_by_gripper = {r.b.get("link", "gripper"): r.a["entity"]
                              for r in es.relations if r.type == "attached"}
        held = holding_by_gripper.get(self.arm.geometry.gripper, holding_by_gripper.get("gripper"))
        supports = {r.a["entity"]: r.b["entity"] for r in es.relations if r.type == "supported-by"}
        objects = []
        for ent in es.entities:
            if ent.id == SELF_ID:
                continue
            cov = ent.pose.unc["cov"]
            size = ent.rigid.links[0].geometry["collision"][0]["size"]
            aff = list(ent.rigid.links[0].affordances)
            strings = [a.value for a in aff if isinstance(a.value, str)]
            holes = self._screw_holes_view(aff)
            objects.append({
                "id": ent.id,
                "category": ent.category.value,
                "categoryConfidence": round(ent.category.unc["p"].get(ent.category.value, 1.0), 3),
                "categories": ent.category.unc["p"],
                "position": [round(v, 3) for v in ent.pose.value["p"]],
                "yawDeg": round(math.degrees(yaw_from_quat(ent.pose.value["q"])), 1),
                **({"orientation": ent.state_vars["orientation"].value} if "orientation" in ent.state_vars else {}),
                **({'fasteningEvidence':ent.state_vars['fasteningEvidence'].value} if 'fasteningEvidence' in ent.state_vars else {}),
                "uncertaintyM": round(math.sqrt((cov[0] + cov[7]) / 2), 4),
                "sizeM": [round(v, 3) for v in size],
                "on": supports.get(ent.id),
                "existence": ent.existence,
                "lastSeenAgoS": round(es.stamp - (ent.pose.t or es.stamp), 2),
                "affordances": strings,
                "color": ent.state_vars["color"].value if "color" in ent.state_vars else None,
                "extentM": self._extent(ent.id),
                **({"screwHoles": holes} if holes else {}),
                **({"unsupported": True} if self._unsupported(ent.id) else {}),
                **({"openingM": round(self._opening(ent.id), 3)} if ent.category.value == "drawer" else {}),
                **self._front(ent),
                **self._appearance(ent.id),
            })
        with self._lock:
            for obj in objects:
                track = self.estimator.tracks.get(obj["id"])
                if track is not None and self.body_controls is not None:
                    obj["observedAt"] = track.last_seen
                if track is not None and track.held and track.grasp_association is not None:
                    obj["graspAssociation"] = dict(track.grasp_association)
                if track is not None and track.placement is not None:
                    evidence = self.estimator.placement_evidence(track.id)
                    # Keep repeated state reads compact; the job carries the full explanation.
                    obj["placementEvidence"] = {k: evidence[k] for k in
                                                ("ok", "status", "releasedAt", "deltaXYM", "orientation", "correction") if k in evidence}
                    if "observation" in evidence:
                        obj["placementEvidence"]["observedAt"] = evidence["observation"]["stamp"]
            roles = assign_roles(objects, self.config.roles, self._roles)
            self._roles = {oid: role for oid, (role, _) in roles.items()}
        for obj in objects:
            obj["role"], confidence = roles[obj["id"]]
            obj["roleConfidence"] = round(confidence, 3)
        job = self.executor.current.to_dict() if self.executor.current else None
        dropped = self.dropped()[-20:]
        if _assembly_enabled():
            from steward.ego.memory_checkpoint import result_fields
            return public_json({
                **result_fields(self),
                "version": es.version,
                "t": round(es.stamp, 3),
                "self": {**self._base_view(), "x": round(p["p"][0], 3), "y": round(p["p"][1], 3),
                         "yawDeg": round(math.degrees(yaw_from_quat(p["q"])), 1),
                         "holding": held, "joints": {k: round(v, 3) for k, v in self.arm.joints_of(
                             {j.id: j.q.value[0] for j in me.rigid.joints if j.q.value},
                             {"x": p["p"][0], "y": p["p"][1], "yaw": yaw_from_quat(p["q"])}).items()}},
                "objects": objects,
                "dropped": dropped,
                "currentSkill": job,
                "perception": self.perception_mode,
                "observationAccounting": self.observation_audit.snapshot(),
                **({"segmentation": dict(self.segmentation)} if self.perception_mode == "rgbd-segmenter" else {}),
                **({"geometryRejections":list(getattr(self.estimator,"geometry_rejections",[])),
                    "holdingBelief":getattr(self.estimator,"holding_belief",None)}
                    if sr.holding_enabled() or sr.size_enabled() or sr.role_enabled() else {}),
                "runtimeError": self.last_error,
                "faceCaptureError": self.face_error,
            })
        else:
            return {
                "version": es.version,
                "t": round(es.stamp, 3),
                "self": {**self._base_view(), "x": round(p["p"][0], 3), "y": round(p["p"][1], 3),
                         "yawDeg": round(math.degrees(yaw_from_quat(p["q"])), 1),
                         "holding": held, "holdingByGripper": holding_by_gripper, "joints": {k: round(v, 3) for k, v in self.arm.joints_of(
                             {j.id: j.q.value[0] for j in me.rigid.joints if j.q.value},
                             {"x": p["p"][0], "y": p["p"][1], "yaw": yaw_from_quat(p["q"])}).items()}},
                "objects": objects,
                "dropped": dropped,
                "currentSkill": job,
                "perception": self.perception_mode,
                **({"segmentation": dict(self.segmentation)} if self.perception_mode == "rgbd-segmenter" else {}),
                "runtimeError": self.last_error,
                "faceCaptureError": self.face_error,
            }

    def dropped(self) -> list[dict]:
        """Every recent removal from the Ego-State, oldest first, with its reason."""
        with self._lock:
            return list(self.estimator.dropped)

    def _extent(self, track_id: str) -> list[float] | None:
        """Estimated physical size of a track, without the uncertainty margin added to ``sizeM``."""
        with self._lock:
            track = self.estimator.tracks.get(track_id)
            return [round(float(v), 3) for v in track.size] if track is not None else None

    @staticmethod
    def _screw_holes_view(affordances) -> list[dict]:
        """Public screw-hole markers: id, body-frame ``p``/``n``, frame/provenance, observation source."""
        out = []
        if _assembly_enabled():
            for aff in affordances:
                value = aff.value
                if not (isinstance(value, dict) and "screw-hole" in value):
                    continue
                hole = value["screw-hole"]
                out.append({**hole, "id": str(hole["id"]), "p": [round(float(v), 4) for v in hole["p"][:3]],
                            "source": aff.src or "prior",
                            "frame": hole.get("frame", "entity" if aff.src == "observed" else "unregistered")})
        else:
            for aff in affordances:
                value = aff.value
                if not (isinstance(value, dict) and "screw-hole" in value):
                    continue
                hole = value["screw-hole"]
                item = {**hole, "id": str(hole["id"]), "p": [round(float(v), 4) for v in hole["p"][:3]],
                        "source": aff.src or "prior",
                        "frame": hole.get("frame", "entity" if aff.src == "observed" else "unregistered")}
                if hole.get("n") is not None:
                    item["n"] = [round(float(v), 4) for v in hole["n"][:3]]
                out.append(item)
        return out

    if not _assembly_enabled():
        def screw_holes(self, entity: str) -> dict:
            """Locate an object's screw holes in the world frame and report which face upward.

            Pulls one fresh sensor frame first so tip comes from the detected pose, not from a place
            ``wristRoll`` claim (arm roll is not body tip). Facing uses the observed tip only
            (``tipSource=observed``); until then ``holesFaceUp`` is false.

            :param entity: Ego-State object id.
            :returns: ``{entity, tipRollDeg, tipSource, holesFaceUp, holes:[...]}``.
            :raises KeyError: unknown object.
            """
            from steward.math3d import quat_rotate

            # Refresh belief from the cameras before reading tip / hole facing.
            try:
                self._poll_once()
            except Exception:  # noqa: BLE001 - still answer from the last belief when sensors fail
                pass
            es = self.ego_state()
            ent = es.find(entity)
            if ent is None:
                raise KeyError(f"unknown object {entity!r}")
            with self._lock:
                track = self.estimator.tracks.get(entity)
                tip = float(track.tip_roll) if track is not None else 0.0
                tip_source = track.tip_roll_source if track is not None else "unknown"
            q = ent.pose.value["q"]
            origin = ent.pose.value["p"]
            tilt = None
            det_tilt = None
            if (os.environ.get("STEWARD_BODY_TILT_FIX") == "1"
                    and ent.category.value in ("airplane_fuselage", "toy_airplane")):
                with self._lock:
                    view = getattr(track, "manipulation_view", None) if track is not None else None
                    held = bool(getattr(track, "held", False)) if track is not None else False
                    stamp = float(self.estimator.stamp)
                if view is not None and not held and stamp - float(view["stamp"]) <= 5.0:
                    from steward.math3d import yaw_from_quat
                    tilt = _top_face_pitch(np.asarray(view["points"], float), yaw_from_quat(q))
                with self._lock:
                    raw = dict(getattr(track, "raw_det", None) or {}) if track is not None else {}
                if (tilt is None and not held and raw.get("quat") is not None
                        and stamp - float(raw.get("stamp", -1e9)) <= 5.0):
                    det_tilt = raw["quat"]
            holes = []
            for aff in ent.rigid.links[0].affordances:
                value = aff.value
                if not (isinstance(value, dict) and "screw-hole" in value):
                    continue
                hole = value["screw-hole"]
                body_p = [float(v) for v in hole["p"][:3]]
                body_n = [float(v) for v in hole["n"][:3]] if hole.get("n") is not None else [0.0, 0.0, 1.0]
                through = bool(hole.get("through"))
                world_p = [origin[i] + quat_rotate(q, body_p)[i] for i in range(3)]
                world_n = quat_rotate(q, body_n)
                if tilt is not None:
                    world_n = _pitch_vector(world_n, *tilt)
                elif det_tilt is not None:
                    # Detection orientation: only its tilt off vertical (the record frame keeps the sense).
                    world_n = _tilt_from_quat(det_tilt, world_n)
                up_dot = float(world_n[2])
                # Through-holes are insertable from either face when the axis is vertical.
                if through:
                    facing = "up" if abs(up_dot) > 0.7 else "side"
                elif up_dot > 0.7:
                    facing = "up"
                elif up_dot < -0.7:
                    facing = "down"
                else:
                    facing = "side"
                item = {
                    "id": str(hole["id"]),
                    "bodyP": [round(v, 4) for v in body_p],
                    "worldP": [round(v, 4) for v in world_p],
                    "worldN": [round(v, 4) for v in world_n],
                    "upDot": round(up_dot, 3),
                    "facing": facing,
                    "source": aff.src or "prior",
                }
                if through:
                    item["through"] = True
                holes.append(item)
            observed = tip_source == "observed"
            any_up = observed and any(h["facing"] == "up" for h in holes)
            if not holes:
                hint = None
            elif not observed:
                hint = "tip not yet confirmed by camera; wait/observe again before trusting holesFaceUp"
            elif not any_up:
                if any(h.get("through") for h in holes):
                    hint = "through-hole axis not vertical; lay the part flat (either face), then look again"
                else:
                    hint = "no screw hole faces up; tip the part onto its side with place roll=±π/2, then look again"
            else:
                hint = None
            return {
                "entity": entity,
                "category": ent.category.value,
                "tipRollDeg": round(math.degrees(tip), 1),
                "tipSource": tip_source,
                "holesFaceUp": any_up,
                "holes": holes,
                "hint": hint,
                **({"observedPitchDeg": round(math.degrees(tilt[0]), 2)} if tilt is not None else {}),
                **({"tiltSource": "points" if tilt is not None else "detection"}
                   if tilt is not None or det_tilt is not None else {}),
            }

        def _drive_screw_tip_gate(self, target: object) -> str | None:
            """Refuse drive_screw until the screw's tip is camera-confirmed upright (head up).

            :param target: screw entity id from predict params.
            :returns: refusal message, or None when the tip is observed upright.
            """
            if not isinstance(target, str) or not target:
                return "drive_screw needs target: id of the seated screw"
            with self._lock:
                track = self.estimator.tracks.get(target)
                if track is None:
                    return f"unknown screw target {target!r}"
                tip_source = track.tip_roll_source
                tip = float(track.tip_roll)
                raw = dict(track.raw_det) if getattr(track, "raw_det", None) else None
                stamp = float(self.estimator.stamp)
                category = track.category
            if (tip_source != "observed" and os.environ.get("STEWARD_FRESH_SEAT_TIP_FIX") == "1"
                    and category == "toy_screw" and self._fresh_seat_tip(target, raw, stamp)):
                # A fresh upright view at a hole can establish the tip even if the fused track has not
                # confirmed it.
                self.fresh_seat_tips = getattr(self, "fresh_seat_tips", 0) + 1
                return None
            if (tip_source != "observed" and os.environ.get("STEWARD_SEAT_TIP_RELAX_FIX") == "1"
                    and category == "toy_screw"):
                seat = self._standing_seat_tip(target)
                if seat is None:
                    self.relaxed_seat_tips = getattr(self, "relaxed_seat_tips", 0) + 1
                    return None
                return (
                    f"{target} tip not yet confirmed by camera (tipSource={tip_source}; {seat}); "
                    "ego_observe / ego_screw_holes until tipSource=observed and the screw stands "
                    "tip-down in the hole with head up, then drive_screw again")
            if tip_source != "observed":
                return (
                    f"{target} tip not yet confirmed by camera (tipSource={tip_source}); "
                    "ego_observe / ego_screw_holes until tipSource=observed and the screw stands "
                    "tip-down in the hole with head up, then drive_screw again")
            if abs(tip) > 0.35:
                return (
                    f"{target} is not upright tip-down (tipRollDeg={math.degrees(tip):.0f}); "
                    "insert_screw_into_hole (or place tip-down) into the hole with head up, then observe again")
            return None

        def _standing_seat_tip(self, target: str) -> str | None:
            """Allow an unheld, standing screw on a hole without a confirmed tip. Keep the tilt limit for
            previously observed tips."""
            with self._lock:
                track = self.estimator.tracks.get(target)
                if track is None:
                    return "unknown track"
                if track.held or track.carried:
                    return "held"
                size = np.asarray(track.size, float)
                pos = np.asarray(track.pos, float)
            if float(size[2]) < float(max(size[0], size[1])):
                return f"box {size.round(3).tolist()} not taller than wide"
            es = self.ego_state()
            screw = es.find(target)
            mate = self.esim._holed_part_under_screw(es, screw) if screw is not None else None
            if mate is None or mate.category.value == "toy_screw":
                return "no holed part under it"
            from steward.math3d import matrix_from_quat
            mp = np.asarray(mate.pose.value["p"], float)
            mr = matrix_from_quat(mate.pose.value["q"])
            gaps = [float(np.hypot(*((mp + mr @ np.asarray(h["p"][:3], float))[:2] - pos[:2])))
                    for h in self.esim._screw_holes(mate)]
            if not gaps or min(gaps) > SEAT_TIP_RELAX_M:
                return f"{min(gaps) if gaps else float('nan'):.3f} m from the nearest hole of {mate.id}"
            return None

        def _fresh_seat_tip(self, target: str, raw: dict | None, stamp: float) -> bool:
            """Whether the latest raw RGB-D view is fresh, upright and close to a hole on the mate."""
            if raw is None or raw.get("tip") is None or abs(float(raw["tip"])) > 0.1:
                return False
            if stamp - float(raw.get("stamp", -1e9)) > FRESH_SEAT_TIP_S:
                return False
            es = self.ego_state()
            screw = es.find(target)
            mate = self.esim._holed_part_under_screw(es, screw) if screw is not None else None
            if mate is None or mate.category.value == "toy_screw":
                return False
            from steward.math3d import matrix_from_quat
            mp = np.asarray(mate.pose.value["p"], float)
            mr = matrix_from_quat(mate.pose.value["q"])
            pos = np.asarray(raw["pos"], float)
            for hole in self.esim._screw_holes(mate):
                hp = mp + mr @ np.asarray(hole["p"][:3], float)
                if float(np.hypot(*(hp[:2] - pos[:2]))) <= FRESH_SEAT_TIP_M:
                    return True
            return False

        def _insert_screw_tip_gate(self, screw_id: object | None = None, gripper: str | None = None) -> str | None:
            """Refuse insert until the held screw's tip end is camera-confirmed.

            Without ``tipSource=observed``, ES treats an unknown tip as upright and skips the stand
            roll — the screw is then placed sideways / head-down. Observe after pick first.

            :param screw_id: optional expected screw id (defaults to the held track).
            :returns: refusal message, or None when the held screw tip is observed.
            """
            with self._lock:
                load = self.estimator.holding_for(None if gripper == "gripper" else gripper) if gripper else None
                held_id = load.id if load else (self.estimator.held_id if gripper is None else None)
                if not held_id:
                    return "insert_screw_into_hole needs a toy_screw in the gripper"
                track = self.estimator.tracks.get(held_id)
                if track is None:
                    return f"unknown held screw {held_id!r}"
                if track.category != "toy_screw":
                    return (
                        f"insert_screw_into_hole needs a toy_screw in the gripper, got {held_id} "
                        f"({track.category})")
                if isinstance(screw_id, str) and screw_id and screw_id != held_id:
                    return f"gripper holds {held_id}, not {screw_id}"
                tip_source = track.tip_roll_source
            if tip_source != "observed":
                return (
                    f"{held_id} tip not yet confirmed by camera (tipSource={tip_source}); "
                    "after pick, ego_observe / ego_screw_holes until tipSource=observed so the skill "
                    "knows which end is the tip and can stand it tip-down into the hole")
            return None

        def _verify_screw_seat(self, screw_id: str) -> tuple[bool, str]:
            """After an insert place: poll cameras and confirm the screw stands tip-down in a hole.

            :param screw_id: released screw track id.
            :returns: ``(ok, message)`` — ok when seated head-up in a hole; message explains a miss.
            """
            try:
                self._poll_once()
            except Exception:  # noqa: BLE001 - verify from last belief when sensors fail
                pass
            if os.environ.get("STEWARD_HONEST_RECEIPTS") == "1":
                # Only a view taken after the release counts.
                with self._lock:
                    after = float(self.estimator.stamp)
                state, msg, _raw = self.honest_seat(screw_id, after - 1e-6)
                if state is not True:
                    return False, msg
                return True, msg
            es = self.ego_state()
            target = es.find(screw_id)
            if target is None:
                return False, f"unknown screw {screw_id!r} after place"
            with self._lock:
                track = self.estimator.tracks.get(screw_id)
                tip_source = track.tip_roll_source if track is not None else "unknown"
                tip = float(track.tip_roll) if track is not None else 0.0
            try:
                _mate, issues = self.esim._ensure_screw_seated_for_drive(es, target)
            except PredictionError as exc:
                return False, str(exc)
            if tip_source == "observed" and abs(tip) > 0.35:
                return False, (
                    f"{screw_id} tipped over after place (tipRollDeg={math.degrees(tip):.0f}); "
                    "re-pick and insert tip-down again")
            return True, issues[0] if issues else f"{screw_id} seated tip-down in hole"

        def _replan_pick(self, screw_id: str) -> dict | None:
            """Fresh pick plan for a screw that missed its hole (insert retry).

            :param screw_id: screw to grasp again.
            :returns: pick plan dict, or None when pick is infeasible.
            """
            receipt = self.esim.predict(self.ego_state(), "pick", {"target": screw_id})
            if not receipt.get("feasible"):
                return None
            return receipt.get("plan") or None

        def _replan_insert_place(self, insert: dict) -> dict | None:
            """Fresh tip-down insert place after re-picking a missed screw.

            Polls cameras and requires ``tipSource=observed`` on the held screw so the stand roll
            knows which end is the tip.

            :param insert: ``insertParams`` from the original plan (``object``, ``on``, optional ``hole``).
            :returns: insert plan dict, or None when insert predict is infeasible.
            """
            try:
                self._poll_once()
            except Exception:  # noqa: BLE001 - replan from last belief when sensors fail
                pass
            if self._insert_screw_tip_gate(insert.get("object")) is not None:
                return None
            params: dict = {"on": insert.get("on")}
            if insert.get("hole") is not None:
                params["hole"] = insert["hole"]
            if insert.get("maxAttempts") is not None:
                params["maxAttempts"] = insert["maxAttempts"]
            receipt = self.esim.predict(self.ego_state(), "insert_screw_into_hole", params)
            if not receipt.get("feasible"):
                return None
            return receipt.get("plan") or None

    def _fresh_raw_detection(self, track_id: str, after: float, wait_s: float = 2.5) -> dict | None:
        """Poll the cameras until ``track_id`` has a raw
        detection newer than ``after`` (estimator stamp), for at most ``wait_s`` wall seconds."""
        end = time.monotonic() + wait_s
        while True:
            try:
                self._poll_once()
            except Exception:  # noqa: BLE001 - judge by what was seen
                pass
            with self._lock:
                track = self.estimator.tracks.get(track_id)
                raw = getattr(track, "raw_det", None) if track is not None else None
                if raw is not None and raw["stamp"] > after:
                    return dict(raw)
            if time.monotonic() > end:
                return None
            time.sleep(0.15)

    def honest_seat(self, screw_id: str, after: float) -> tuple[bool | None, str, dict | None]:
        """Opt-in, STEWARD_HONEST_RECEIPTS=1: judge of a screw in a
        hole from a detection newer than ``after``: (True, msg, raw) seen upright over a hole;
        (False, msg, raw) seen fallen / off the hole; (None, msg, None) not seen."""
        raw = self._fresh_raw_detection(screw_id, after)
        if raw is None:
            return None, f"{screw_id} not seen after the motion; seat unverified", None
        if raw.get("tip") is not None and abs(float(raw["tip"])) > math.radians(20):
            return False, (f"{screw_id} seen lying or upside down after the motion "
                           f"(fresh tipRollDeg={math.degrees(float(raw['tip'])):.0f})"), raw
        es = self.ego_state()
        target = es.find(screw_id)
        mate = self.esim._holed_part_under_screw(es, target) if target is not None else None
        if mate is None:
            return False, f"{screw_id} seen, but not on a part with screw holes", raw
        from steward.math3d import matrix_from_quat
        mp = np.asarray(mate.pose.value["p"], float)
        mr = matrix_from_quat(mate.pose.value["q"])
        holes = [(h["id"], mp + mr @ np.asarray(h["p"][:3], float)) for h in self.esim._screw_holes(mate)]
        if not holes:
            return False, f"{screw_id} seen, but {mate.id} has no screw holes", raw
        pos = np.asarray(raw["pos"], float)
        facing_fix = os.environ.get("STEWARD_HOLE_FACING_FIX") == "1"
        hole_up: dict[tuple[str, str], float] = {}
        if facing_fix:
            # Rank holes that open upward first; height breaks
            # planar ties (a car on its side has an up and a down hole at one xy).
            for _e in es.entities:
                if _e.role == "self":
                    continue
                for _h in self.esim._screw_holes(_e):
                    hole_up[(_e.id, str(_h["id"]))] = self.esim._hole_access_up_dot(_e, _h)

        def _hole_key(kv) -> float:
            d = float(np.hypot(*(kv[1][:2] - pos[:2])))
            if facing_fix:
                owner = kv[2] if len(kv) == 3 else mate
                if hole_up.get((owner.id, str(kv[0])), 1.0) < 0.5:
                    d += 1.0
                d += 0.25 * abs(float(kv[1][2]) - float(pos[2]))
            return d

        if os.environ.get("STEWARD_FASTENED_PARTS_FIX") == "1":
            # The support relation can name a stale duplicate
            # part track; judge against the nearest hole of any holed part at the screw's height.
            from steward.ego.planner import entity_box as _ebox
            for ent in es.entities:
                if ent.id in (mate.id, screw_id) or ent.role == "self" or not self.esim._screw_holes(ent):
                    continue
                try:
                    _b, _bot, etop = _ebox(ent)
                except Exception:  # noqa: BLE001
                    continue
                if not (etop - 0.04 <= pos[2] <= etop + 0.08):
                    continue
                ep = np.asarray(ent.pose.value["p"], float)
                er = matrix_from_quat(ent.pose.value["q"])
                for h in self.esim._screw_holes(ent):
                    holes.append((h["id"], ep + er @ np.asarray(h["p"][:3], float), ent))
            holes = [h if len(h) == 3 else (h[0], h[1], mate) for h in holes]
            hid, hw, mate = min(holes, key=_hole_key)
            raw = {**raw, "mateId": mate.id, "holeId": hid}
        else:
            hid, hw = min(holes, key=_hole_key)
        dist = float(np.hypot(*(hw[:2] - pos[:2])))
        tol = 0.05 if target.category.value != "toy_screw" or max(
            target.rigid.links[0].geometry["collision"][0]["size"]) > 0.04 else 0.020
        if dist > tol:
            return False, (f"{screw_id} seen {dist * 100:.1f} cm from {mate.id}/{hid} after the motion "
                           f"(max {tol * 100:.1f} cm)"), raw
        if pos[2] < hw[2] - 0.025:
            return False, (f"{screw_id} seen {1000 * (hw[2] - pos[2]):.0f} mm below the {hid} entry: "
                           "fallen beside the hole"), raw
        return True, f"{screw_id} seen upright over {mate.id}/{hid} ({dist * 1000:.0f} mm)", raw

    def _fastens_part(self, es, part_id: str, screw_id: str) -> bool | None:
        """Opt-in, STEWARD_FASTENED_PARTS_FIX=1: whether the screw
        ``screw_id`` stands in one of the part's own holes: within 12 mm of it in plan and from 25 mm
        below to 35 mm above it. Only such a screw fastens the part (or the mating pair it joins);
        None when the part or the screw is not in the Ego state. In toy-assembly the welded wing
        screw e:11 named the landing gear e:24 in its drive record, every pick of the gear was refused,
        and the gear was never mounted. A wing screw is 2 cm from the fuselage's gear holes in plan."""
        part, screw = es.find(part_id), es.find(screw_id)
        if part is None or screw is None:
            return None
        sp = np.asarray(screw.pose.value["p"], float)
        pp = np.asarray(part.pose.value["p"], float)
        pr = matrix_from_quat(part.pose.value["q"])
        for h in self.esim._screw_holes(part):
            hw = pp + pr @ np.asarray(h["p"][:3], float)
            if float(np.hypot(*(hw[:2] - sp[:2]))) <= 0.012 and -0.025 <= float(sp[2] - hw[2]) <= 0.035:
                return True
        return False

    def _unsupported(self, track_id: str) -> bool:
        """Whether the object floats where it is believed to be (:meth:`EgoEstimator.unsupported`)."""
        with self._lock:
            track = self.estimator.tracks.get(track_id)
            return track is not None and self.estimator.unsupported(track)

    def _front(self, ent) -> dict:
        """Heading of the face looking into the room, for furniture and drawers."""
        affordances = [a.value for a in ent.rigid.links[0].affordances]
        if "support-surface" not in affordances and "pullable" not in affordances:
            return {}
        with self._lock:
            track = self.estimator.tracks.get(ent.id)
            if track is None:
                return {}
            box = self.estimator.front(track)
        return {"frontDeg": round(math.degrees(box.yaw), 1), "frontHalfM": round(box.hx, 3)}

    def _opening(self, track_id: str) -> float:
        with self._lock:
            track = self.estimator.tracks.get(track_id)
            return self.estimator.drawer_opening(track) if track is not None else 0.0

    def query(self, category: str | None = None, near: str | None = None, radius: float | None = None) -> list[dict]:
        """Objects matching a category by role or, failing that, by probability (best match first),
        optionally within ``radius`` of another object."""
        objs = self.summary()["objects"]
        if category:
            score = lambda o: 2.0 if o["role"] == category else o["categories"].get(category, 0.0)  # noqa: E731
            objs = sorted((o for o in objs if score(o) >= QUERY_MIN_PROBABILITY), key=score, reverse=True)
        if near:
            anchor = next((o for o in self.summary()["objects"] if o["id"] == near), None)
            if anchor is None:
                raise ValueError(f"unknown entity {near!r}")
            r = radius if radius is not None else 1.0
            objs = [o for o in objs if o["id"] != near and math.dist(o["position"][:2], anchor["position"][:2]) <= r]
        return objs

    def _naming(self) -> tuple[list[dict], dict[str, reflection.Evidence], dict[str, list[str]]]:
        """Summary objects, the perception evidence of each track and the segmenter prompt words per category."""
        objects = self.summary()["objects"]
        with self._lock:
            evidence = {}
            for tid, track in self.estimator.tracks.items():
                total = sum(track.category_counts.values())
                perceived = {k: v / total for k, v in track.category_counts.items()} if total else {}
                segmenter = ({k: v / track.semantic_views for k, v in track.semantic_counts.items()}
                             if track.semantic_views else {})
                evidence[tid] = reflection.Evidence(perceived, segmenter, track.label)
        words: dict[str, list[str]] = {}
        if self.segmenter is not None:
            for prompt, category in self.segmenter.config.vocabulary.items():
                words.setdefault(category, []).append(prompt)
        return objects, evidence, words

    def candidates(self, request: dict) -> dict:
        """Objects that could be what a name and approximate size refer to, with the naming evidence
        and doubts of each (see :mod:`steward.ego.reflection`).

        :param request: ``{name?, size?, exclude?, limit?}``; without ``name`` and ``size`` the
            doubtfully named objects.
        :returns: ``{candidates}``.
        :raises ValueError: malformed fields."""
        name, size, exclude, limit = (request.get(k) for k in ("name", "size", "exclude", "limit"))
        if name is not None and (not isinstance(name, str) or not name.strip()):
            raise ValueError("name must be a non-empty string")
        if size is not None and (not isinstance(size, list) or not 1 <= len(size) <= 3
                                 or not all(isinstance(v, (int, float)) and v > 0 for v in size)):
            raise ValueError("size must list one to three positive dimensions in metres")
        if exclude is not None and (not isinstance(exclude, list) or not all(isinstance(e, str) for e in exclude)):
            raise ValueError("exclude must be a list of entity ids")
        if limit is not None and (not isinstance(limit, int) or limit < 1):
            raise ValueError("limit must be a positive integer")
        objects, evidence, words = self._naming()
        return {"candidates": reflection.candidates(objects, evidence, words, self.config.reflection,
                                                    name, size, exclude or (), limit)}

    def reflect(self, failure: dict) -> dict:
        """Evidence for reflecting on a failed step: its cause, the objects it was about and
        candidates for the object the instruction meant (see :func:`steward.ego.reflection.reflect`).

        :param failure: ``{tool?, arguments?, message, name?, size?}``.
        :returns: ``{cause, sought, targets, missing, candidates}``; a ``reflection`` activity entry
            records it for the console.
        :raises ValueError: malformed fields."""
        if failure.get("arguments") is not None and not isinstance(failure["arguments"], dict):
            raise ValueError("arguments must be an object")
        size = failure.get("size")
        if size is not None and (not isinstance(size, list) or not all(isinstance(v, (int, float)) and v > 0 for v in size)):
            raise ValueError("size must list positive dimensions in metres")
        objects, evidence, words = self._naming()
        result = reflection.reflect(objects, evidence, words, self.config.reflection, failure)
        self._log("reflection", reflection.activity_text(failure, result))
        return result

    def capture_cameras(self) -> dict:
        """Capture the existing robot RGB views without moving or changing the perception loop.

        The packet contains sensor images, intrinsics, fixed camera-to-reference calibration
        and gripper kinematics computed from the same encoder sample. It does not provide an
        absolute camera pose.
        """
        packet = self.link.cameras()
        return {key: value for key, value in packet.items() if key != "joint_encoders"} | {"gripper_pose": self._gripper_pose(packet)}

    def gripper_pose(self) -> dict:
        """Current gripper-link pose relative to the base and the robot cameras, without imaging."""
        return self._gripper_pose(self.link.kinematics())

    def _gripper_pose(self, packet: dict) -> dict:
        """The pose of the gripper the arm works with, its joints read as the arm's virtual joints."""
        return gripper_pose(self.estimator.robot_model, packet, self.arm.geometry.gripper,
                            self.arm.joints_of(packet["joint_encoders"], {"x": 0.0, "y": 0.0, "yaw": 0.0}))

    def camera_calibration(self) -> dict:
        """Read fixed camera calibration through the robot sensor port, with no absolute poses."""
        return self.link.camera_calibration()

    def prepare_novelanything(self, id: str, source_count: int | None = None) -> dict:
        """Export measured evidence and a current gripper target; no motion or inference is performed."""
        from steward.ego.novelanything_scene import prepare_gripper_scene
        return prepare_gripper_scene(self.estimator.robot_model, self.link.rgb_recording_result(id),
                                     self.link.rgb_pose(), source_count)

    def recording_evidence(self, id: str) -> dict:
        """Export all measured RGB evidence and a synchronized current gripper target frame."""
        from steward.ego.recording_evidence import recording_evidence
        return recording_evidence(self.estimator.robot_model, self.link.rgb_recording_result(id), self.link.rgb_pose())

    def inspect(self, entity: str, px: int = 24) -> dict:
        """The top face of an Ego-State object as the head camera sees it now, resampled to a
        ``px`` × ``px`` grid in the object's own frame: column = local +x to the right, row 0 = local
        +y (the far edge seen from above). Each cell is ``[r, g, b]`` or ``None`` where the face is
        out of view or hidden by something nearer. ``worldRows`` is the same grid turned
        ``worldTurnDeg`` counter-clockwise (:func:`world_up_face`) so that row 0 faces the map's +y.
        Reads one fresh RGB-D frame; no World State.

        :param entity: Ego-State object id.
        :param px: grid size, 4 to 128.
        :returns: ``{entity, px, yawDeg, sizeM, coverage, sourcePx, spread, interiorSpread,
            interiorCoverage, rows, worldRows, worldTurnDeg, stamp}``, ``hint`` (:func:`view_hint`)
            when less than :data:`VIEW_HINT_COVERAGE` of the face is seen, and ``detailHint`` when the
            face's shorter side spans fewer than ``detail_px`` pixels of the camera image
            (``sourcePx``): a finer grid than that only interpolates. ``plain`` / ``interiorColors``
            tell a cardboard back from a printed face (lighting makes ``interiorSpread`` look high
            on a plain back; do not use spread alone).
        :raises KeyError: unknown object; :raises ValueError: ``px`` out of range."""
        if not 4 <= px <= 128:
            raise ValueError("px must be between 4 and 128")
        with self._lock:
            track = self.estimator.tracks.get(entity)
            if track is None:
                raise KeyError(f"unknown object {entity!r}")
            centre, size, yaw, top = track.pos.copy(), track.size.copy(), float(track.yaw), track.top()
        frames = self._camera_frames()
        best = None
        with self._lock:
            for frame in frames:
                self._look_at_faces(frame, [entity])
        for frame in frames:
            cam = self.estimator.camera_pose(frame["header"]["odometry"], frame["camera"])
            rows = top_face(frame, cam, centre, size, yaw, top, px)
            coverage = sum(cell is not None for row in rows for cell in row) / (px * px)
            if best is None or coverage > best[0]:
                best = (coverage, rows, frame)
        coverage, rows, frame = best
        world_rows, turn = world_up_face(rows, yaw)
        hint = {} if coverage >= VIEW_HINT_COVERAGE else {"hint": self._view_hint(frame["header"]["odometry"], centre, top)}
        intrinsics = self.estimator.camera_intrinsics(frame["camera"])
        focal = intrinsics["height"] / (2 * math.tan(math.radians(intrinsics["fovy"]) / 2))
        cam_p = np.asarray(self.estimator.camera_pose(frame["header"]["odometry"], frame["camera"])["p"], float)
        side, distance = float(min(size[0], size[1])), float(np.linalg.norm(np.array([*centre[:2], top]) - cam_p))
        source_px = focal * side / max(distance, 1e-3)
        if source_px < self.config.detail_px:
            within = focal * side / self.config.detail_px
            hint["detailHint"] = (f"the face spans only {source_px:.0f} px of the {frame['camera']} image from "
                                  f"{distance:.2f} m; its picture is reliable within {within:.2f} m of the camera")
        return {"entity": entity, "px": px, "camera": frame["camera"], "yawDeg": round(math.degrees(yaw), 2),
                "sizeM": [round(float(v), 3) for v in size], "coverage": round(coverage, 3),
                "sourcePx": round(source_px, 1), **face_colour_stats(rows), **hint,
                "rows": rows, "worldRows": world_rows, "worldTurnDeg": turn, "stamp": frame["header"]["stamp"]}

    def _view_hint(self, odometry: dict, centre: np.ndarray, top: float) -> str:
        """:func:`view_hint` for every camera perception uses at ``odometry``, one clause each."""
        est = self.estimator
        cameras = [c for c in est.cameras if c not in self._missing_cameras
                   and (self.config.cameras is None or c in self.config.cameras)]
        hints = [(c, view_hint(est.camera_pose(odometry, c), est.camera_intrinsics(c), centre, top,
                               self.config.appearance_range_m)) for c in cameras]
        return hints[0][1] if len(hints) == 1 else "; ".join(f"{c}: {h}" for c, h in hints)

    def _look_at_faces(self, frame: dict, ids: list[str] | None = None) -> None:
        """Remember the top faces one decoded RGB-D frame shows (the caller holds the lock): of
        ``ids`` of any size, or of every object no larger than ``appearance_max_m`` whose face was
        not looked at for ``appearance_interval_s``. Only objects within ``appearance_range_m`` are
        looked at (a distant view would overwrite a sharp one), and a view showing less than
        ``appearance_min_coverage`` of a face is not kept."""
        cfg, est = self.config, self.estimator
        cam = est.camera_pose(frame["header"]["odometry"], frame["camera"])
        cam_p = np.asarray(cam["p"], float)
        stamp = float(frame["header"]["stamp"])
        for track in list(est.tracks.values()) if ids is None else [est.tracks[i] for i in ids if i in est.tracks]:
            if track.held:
                continue
            known = track.appearance
            if float(np.linalg.norm(track.pos - cam_p)) > cfg.appearance_range_m:
                continue
            if ids is None and (track.footprint > cfg.appearance_max_m
                                or (known is not None and not known.stale and stamp - known.stamp < cfg.appearance_interval_s)):
                continue
            cols, rows = est.face_grid(track, cfg.appearance_cell_m)
            rgb = top_face_array(frame, cam, track.pos, track.size, float(track.yaw), track.top(), cols, rows)
            if np.isfinite(rgb[..., 0]).mean() >= cfg.appearance_min_coverage:
                est.remember_face(track.id, rgb, stamp)

    def _appearance(self, entity: str) -> dict:
        with self._lock:
            track = self.estimator.tracks.get(entity)
            known = track.appearance if track is not None else None
            if known is None:
                return {"appearance": None}
            return {"appearance": {"seenAgoS": round(self.estimator.stamp - known.stamp, 1),
                                   "coverage": round(known.coverage, 2), "spread": round(known.spread, 1),
                                   "interiorSpread": round(known.interior_spread, 1),
                                   "interiorColors": known.interior_colors, "plain": known.plain,
                                   "stale": known.stale}}

    def match_face(self, entities: list[str], reference: str, px: int = 24) -> dict:
        """Where the top face of each of ``entities`` appears on the top face of ``reference``
        printed at the same scale (puzzle pieces on the picture of their box, tiles on a pattern),
        from the faces the robot remembers (:meth:`_look_at_faces`), refreshed first with one fresh
        RGB-D frame for those in view. Each face is resampled to ``px`` cells across its shorter
        side and the reference to cells of the same size, then compared by :func:`match_face`.

        :param entities: Ego-State ids of the objects whose faces are sought.
        :param reference: Ego-State id of the object showing the whole picture.
        :param px: cells across each object's shorter side, 4 to 32.
        :returns: ``{reference, referenceCoverage, results, stamp}``; each result holds ``entity``,
            ``cellM``, ``spread``, ``interiorSpread``, ``faceCoverage``, ``seenAgoS`` and ``matches``
            (``offsetM``: the face centre's place in the reference frame from its centre; ``turnDeg``:
            quarter turns counter-clockwise that align the face with the reference; ``placeYawDeg``:
            the object heading that does so with the reference's heading; ``score``: correlation, 1 =
            identical), or ``entity`` and ``error`` when its face is not known well enough.
        :raises KeyError: unknown object; :raises ValueError: ``px`` out of range or the reference
            face not known well enough."""
        return self.compute_face_match(self.prepare_face_match(entities, reference, px))

    def prepare_face_match(self, entities: list[str], reference: str, px: int = 24) -> FaceMatchSnapshot:
        """Refresh and copy observed faces at one input instant, without doing correlation.

        :param entities: nonempty Ego IDs to compare.
        :param reference: Ego ID with the reference print.
        :param px: cells across a piece's shorter side, 4 to 32.
        :returns: independent pixel/pose copies; later perception and motion cannot change them.
        :raises KeyError: unknown ID; :raises ValueError: invalid input or insufficient reference.
        """
        if not isinstance(entities, list) or not entities or not all(isinstance(e, str) for e in entities):
            raise ValueError("entities must be a non-empty list of object ids")
        if not 4 <= px <= 32:
            raise ValueError("px must be between 4 and 32")
        frames = self._camera_frames()
        frame = frames[0]
        with self._lock:
            est = self.estimator
            missing = [eid for eid in [*entities, reference] if eid not in est.tracks]
            if missing:
                raise KeyError(f"unknown object {missing[0]!r}")
            for each in frames:
                self._look_at_faces(each, [*entities, reference])
            odometry = frame["header"]["odometry"]

            def why(track) -> str:
                return self._view_hint(odometry, track.pos, track.top())

            ref_track = est.tracks[reference]
            ref = ref_track.appearance
            if ref is None or ref.stale or ref.coverage < MATCH_MIN_COVERAGE:
                raise ValueError(f"the face of {reference} is not known well enough "
                                 f"({0 if ref is None else round(ref.coverage, 2)} seen): {why(ref_track)}")
            ref_rgb, ref_size, ref_yaw = ref.rgb.copy(), ref_track.size.copy(), float(ref_track.yaw)
            faces = {}
            for eid in entities:
                track = est.tracks[eid]
                known = track.appearance
                if known is None or known.stale:
                    faces[eid] = f"its face has not been seen since it was last put down: {why(track)}"
                elif known.coverage < MATCH_MIN_COVERAGE:
                    faces[eid] = f"only {known.coverage:.0%} of its face has been seen: {why(track)}"
                else:
                    faces[eid] = (known.rgb.copy(), track.size.copy(), round(est.stamp - known.stamp, 1),
                                  known.spread, known.interior_spread)
        return FaceMatchSnapshot(reference, ref_rgb, ref_size, ref_yaw, faces, list(entities), px, frame["header"]["stamp"])

    @staticmethod
    def compute_face_match(snapshot: FaceMatchSnapshot, cancelled: Callable[[], bool] | None = None) -> dict:
        """Correlate frozen observations without holding input, estimator or world-clock locks.

        :param snapshot: copied observations returned by :meth:`prepare_face_match`.
        :param cancelled: peer-disconnect check, or None to run to completion (including replay).
        :returns: matches in the reference pose at ``snapshot.stamp``, not its later pose.
        :raises CancelledError: cancellation observed between pieces/rotations; no partial result.
        """
        reference, ref_rgb, ref_size, ref_yaw = snapshot.reference, snapshot.rgb, snapshot.size, snapshot.yaw
        px = snapshot.px
        results = []
        for eid in snapshot.entities:
            face = snapshot.faces[eid]
            if cancelled is not None and cancelled():
                raise CancelledError("face matching cancelled")
            if isinstance(face, str):
                results.append({"entity": eid, "error": face})
                continue
            rgb, size, ago, spread, interior = face
            cell = float(min(size[0], size[1])) / px
            ox, oy = max(1, round(size[0] / cell)), max(1, round(size[1] / cell))
            rx, ry = round(ref_size[0] / cell), round(ref_size[1] / cell)
            if rx <= max(ox, oy) or ry <= max(ox, oy):
                results.append({"entity": eid, "error": f"{reference} is not larger than {eid}"})
                continue
            if max(rx, ry) > MATCH_REFERENCE_CELLS_MAX:
                results.append({"entity": eid, "error": f"{reference} spans more than {MATCH_REFERENCE_CELLS_MAX} "
                                                        f"cells of {cell:.3f} m; use a smaller px"})
                continue
            found = match_face(resample_face(rgb, ox, oy), resample_face(ref_rgb, rx, ry), cancelled=cancelled)
            matches = [{"offsetM": [round(float((m["col"] - rx / 2) * ref_size[0] / rx), 3),
                                    round(float((ry / 2 - m["row"]) * ref_size[1] / ry), 3)],
                        "turnDeg": 90 * m["turns"],
                        "placeYawDeg": round(math.degrees(wrap_angle(ref_yaw + m["turns"] * math.pi / 2)), 1),
                        "score": m["score"]} for m in found["matches"]]
            results.append({"entity": eid, "cellM": round(cell, 4), "spread": round(spread, 1),
                            "interiorSpread": round(interior, 1),
                            "faceCoverage": round(float(np.isfinite(rgb[..., 0]).mean()), 2), "seenAgoS": ago,
                            "matches": matches})
        return {"reference": reference, "referenceCoverage": round(float(np.isfinite(ref_rgb[..., 0]).mean()), 2),
                "results": results, "stamp": snapshot.stamp}

    if _assembly_enabled():
        def prerelease_snapshots(self, *, cached=False) -> dict:
            """Raw sensor PNGs only; no segmentation, observation wait or model image payload."""
            result = dict(files={}, errors={})
            if self.out_dir is None:
                result['errors']['directory'] = 'runtime_output_directory_unavailable'
                return result
            # Evidence snapshots retain the periodic rig; optional wrist capture is scoped to assembly.
            for camera, (_, sensor) in self.estimator.cameras.items():
                if sensor.get('onDemand'):
                    continue
                try:
                    raw = (getattr(self, '_latest_native_frames', {}).get(camera) if cached
                           else decode_rgbd(self.link.rgbd(camera, timeout=2.)))
                    if raw is None:
                        result['errors'][camera] = 'no_cached_native_frame'
                        continue
                    self.out_dir.mkdir(parents=True, exist_ok=True)
                    stamp = raw['header']['stamp']
                    path = self.out_dir / f"prerelease-{stamp:.6f}-{camera}.png"
                    Image.fromarray(raw['rgb']).save(path, format='PNG')
                    result['files'][camera] = dict(filename=path.name, stamp=stamp,
                        width=int(raw['rgb'].shape[1]), height=int(raw['rgb'].shape[0]),
                        cached=cached, ageS=float(self.estimator.stamp-stamp))
                except Exception as exc:
                    result['errors'][camera] = type(exc).__name__
            return result

    def _visible_segments(self, rgbd, camera, pose=None):
        """Describe size-classified objects visible in a single RGB-D observation."""
        visible = []
        if pose is None:
            with self._lock:
                pose = self.estimator.camera_pose(rgbd["header"]["odometry"], camera)
        for seg in segments(rgbd, pose):
            centre, size, _ = box_of(seg.points)
            probs = self.estimator.category_probs(size, centre[2] - size[2] / 2, seg.color, seg.invalid_frac,
                                                  True, seg.semantics)
            best = max(probs, key=probs.get)
            visible.append({"category": best, "confidence": round(probs[best], 2), "categories": probs,
                            "visibleExtentM": [round(float(v), 3) for v in size], "rangeM": round(seg.range, 2),
                            "camera": camera})
        return visible

    def _camera_objects(self, frame, full, pose=None):
        """Share a single measured inventory between named and multi-camera reads."""
        from steward.ego.rsi_objects import camera_objects

        if pose is None:
            with self._lock:
                pose = self.estimator.camera_pose(full["header"]["odometry"], full["camera"])
        return camera_objects(frame, full, pose, self.estimator,
                              embodiment=self.body_controls.embodiment if self.body_controls else None,
                              mount=self.camera_mounts.get(full["camera"]),
                              landmarks=hasattr(self, "surface_landmarks"))

    def _camera_observation(self, frame, full, pose=None):
        """Pair the unannotated RGB attachment with measurements of that exposure."""
        objects = self._camera_objects(frame, full, pose)
        picture = Image.fromarray(full["rgb"])
        picture.thumbnail((640, 480))
        with io.BytesIO() as encoded:
            picture.save(encoded, format="JPEG")
            return {"t": full["header"]["stamp"], "camera": full["camera"], **objects,
                    "jpeg": base64.b64encode(encoded.getvalue()).decode("ascii")}

    def observe_camera(self, camera):
        """Read one named RGB camera with detections from the same exposure."""
        return self.observe_cameras([camera])["views"][0]

    @staticmethod
    def _validate_cameras(cameras, refresh):
        if not isinstance(refresh, bool):
            raise ValueError("refresh must be a boolean")
        if (not isinstance(cameras, list) or not cameras or not all(isinstance(c, str) and c for c in cameras)
                or len(set(cameras)) != len(cameras)):
            raise ValueError("Choose a nonempty list of distinct camera names")

    def observe_cameras(self, cameras, *, refresh=False):
        """Read the requested RGB-D frames before segmenting them together. Retain each port timestamp."""
        self._validate_cameras(cameras, refresh)
        if refresh:
            raise ValueError("This body reads live cameras and does not support refresh")
        active = self._cameras(self.link.sensors())
        for camera in cameras:
            if camera not in active:
                raise ValueError(f"Unknown active camera {camera!r}")
        capture = getattr(self, "capture_observation", None)
        pairs = []
        for camera in cameras:
            full = decode_rgbd(self.link.rgbd(camera))
            if full["camera"] != camera:
                raise RuntimeError(f"Received the wrong frame for {camera}")
            rows = self._perception_rows(full)
            frame = decimated(full, rows, self.config.depth_join)
            if capture:
                frame["_stride"] = -(-full["depth"].shape[0] // rows)
            pairs.append((frame, full))
        unmasked = [(frame, full) for frame, full in pairs if frame["mask"] is None]
        if unmasked and not self._segment(unmasked):
            raise RuntimeError("Segmentation unavailable for " + ", ".join(f["camera"] for f, _ in unmasked))
        views = []
        for frame, full in pairs:
            sample = self._camera_observation(self._feedback_frame(frame), full)
            if capture:
                sample["trajectoryCapture"] = capture(sample, frame, full)
            views.append(sample)
        return {"views": views}

    def observe(self) -> dict:
        if self.body_controls:
            from steward.ego.rsi_objects import add_view

            body = self.link.sensors()
            inventory = {"t": body["stamp"], "objects": [], "views": {}}
            for camera in self._cameras(body):
                whole = decode_rgbd(self.link.rgbd(camera))
                frame = decimated(whole, self._perception_rows(whole), self.config.depth_join)
                if frame["mask"] is None and not self._segment([(frame, whole)]):
                    raise RuntimeError(f"Segmentation unavailable for {camera}: {self.segmentation['lastError']}")
                add_view(inventory, camera, self._camera_objects(self._feedback_frame(frame), whole),
                         whole["header"]["stamp"])
            return inventory
        if _assembly_enabled():
            with self._observation_io:
                old = getattr(self, '_observation_reason', 'periodic'), getattr(self, '_observation_skill', None)
                self._observation_reason, self._observation_skill = 'explicit_observe', 'observe'
                try:
                    with self._holding('input'):
                        return self._observe_visible()
                finally:
                    self._observation_reason, self._observation_skill = old
        else:
            frame = self.link.sensors()
            cameras = self._cameras(frame)
            if frame.get("imaging") == "rgbd":
                visible = []
                for camera in cameras:
                    whole = decode_rgbd(self.link.rgbd(camera))
                    rgbd = decimated(whole, self._perception_rows(whole), self.config.depth_join)
                    if rgbd["mask"] is None and not self._segment([(rgbd, whole)]):
                        raise RuntimeError(f"the {camera} image could not be segmented: {self.segmentation['lastError']}")
                    rgbd = self._feedback_frame(rgbd)
                    visible.extend(self._visible_segments(rgbd, camera))
            else:
                visible = []
                for d in frame["detections"]:
                    if d.get("camera") not in cameras:
                        continue
                    item = {"category": d["category"], "rangeM": round(d["range"], 2), "camera": d.get("camera")}
                    if d.get("screwHoles"):
                        item["screwHoles"] = [{"id": h["id"], "p": list(h["p"])} for h in d["screwHoles"]]
                    visible.append(item)
            out = {"t": frame["stamp"], "visible": visible}
            if self.out_dir is not None:
                self.out_dir.mkdir(parents=True, exist_ok=True)
                out["imagePaths"] = {}
                for camera in cameras:
                    path = self.out_dir / f"observe-{frame['stamp']:.2f}-{camera}.png"
                    path.write_bytes(self.link.camera_png(camera=camera))
                    out["imagePaths"][camera] = str(path)
            return out

    def _planner_for(self, params: dict) -> Esim:
        """Resolve an explicit arm or retain the working arm; unsupported selections fail."""
        if "arm" not in params:
            return self.esim
        side = params["arm"]
        if not isinstance(side, str) or side not in self._arm_esims:
            raise ValueError("arm must be L or R on a dual-arm body; omit arm on a single-arm body")
        return self._arm_esims[side]

    def _arm_load_issue(self, planner: Esim) -> str | None:
        """Drawer-handle following is shared; object loads belong to individual hands."""
        gripper = planner.arm.geometry.gripper
        with self._lock:
            other = next((g for g, report in self.estimator.grippers.items()
                          if g != gripper and report.get("holdingHandle")), None)
        if other is not None:
            return f"{other} holds a drawer handle; release it before selecting {gripper}"
        return None

    if _assembly_enabled():
        def _observe_visible(self) -> dict:
            frame = self.link.sensors()
            cameras = self._cameras(frame)
            if frame.get("imaging") == "rgbd":
                visible = []
                if decision_views.enabled(self) and getattr(self, '_running', False):
                    # Explicit observation is a decision too. Reuse/fuse its one
                    # batch so the immediately following prediction needs no second
                    # segmentation of identical pixels.
                    self._poll_once(decision='explicit_observe')
                    pairs = [(self._latest_segmented_frames[c], self._latest_native_frames[c])
                             for c in cameras if self._fused_stamps.get(c) == frame['stamp']]
                    if len(pairs) != len(cameras):
                        raise RuntimeError(f"images could not be segmented: {self.segmentation['lastError']}")
                else:
                    whole = [decode_rgbd(self.link.rgbd(camera)) for camera in cameras]
                    pairs = [(decimated(raw, self._perception_rows(raw), self.config.depth_join), raw) for raw in whole]
                    unmasked = [pair for pair in pairs if pair[0]['mask'] is None]
                    batches = [unmasked] if decision_views.enabled(self) else [[pair] for pair in unmasked]
                    for batch in batches:
                        if batch and not self._segment(batch):
                            raise RuntimeError(f"images could not be segmented: {self.segmentation['lastError']}")
                for rgbd, full in pairs:
                    camera = rgbd['camera']
                    identity = self.observation_audit.processed(rgbd, **self._observation_context())
                    with self._lock:
                        cam = self.estimator.camera_pose(rgbd["header"]["odometry"], camera)
                    for seg in segments(rgbd, cam):
                        centre, size, _ = box_of(seg.points)
                        probs = self.estimator.category_probs(size, centre[2] - size[2] / 2, seg.color, seg.invalid_frac,
                                                              True, seg.semantics)
                        best = max(probs, key=probs.get)
                        visible.append({"category": best, "confidence": round(probs[best], 2), "rangeM": round(seg.range, 2),
                                        "camera": camera})
                    self.observation_audit.consume('observe', [identity], 'visible_objects_read')
                self._remember_decision_frames(pairs)
            else:
                visible = []
                for d in frame["detections"]:
                    if d.get("camera") not in cameras:
                        continue
                    item = {"category": d["category"], "rangeM": round(d["range"], 2), "camera": d.get("camera")}
                    if d.get("screwHoles"):
                        item["screwHoles"] = [{"id": h["id"], "p": list(h["p"])} for h in d["screwHoles"]]
                    visible.append(item)
            out = {"t": frame["stamp"], "visible": visible}
            if self.out_dir is not None:
                self.out_dir.mkdir(parents=True, exist_ok=True)
                out["imagePaths"] = {}
                for camera in cameras:
                    path = self.out_dir / f"observe-{frame['stamp']:.2f}-{camera}.png"
                    path.write_bytes(self.link.camera_png(camera=camera))
                    out["imagePaths"][camera] = str(path)
            return out

    def _canonical_params(self, params: dict) -> dict:
        """Ids the belief merged away still name the same thing: resolve them at the door.

        A merge during a skill replaces a track's id with the survivor's (:meth:`EgoEstimator
        .canonical_id`); callers holding the old name would miss everywhere the plan looks it up.
        """
        with self._lock:
            canon = self.estimator.canonical_id
            out = dict(params)
            for key in ("target", "object", "on", "part", "body", "seatBody", "support"):
                v = out.get(key)
                if isinstance(v, str):
                    out[key] = canon(v)
            return out

    if _assembly_enabled():
        @timed("prediction")
        def predict(self, skill: str, params: dict) -> dict:
            self._observe_decision('prediction', skill)
            self.observation_audit.consume(skill, reason='prediction')
            params = {k:v for k,v in params.items() if k != 'preconditionContext'}
            params = self._canonical_params(params)
            es = self.ego_state()
            from steward.ego import placement_support_margin
            protected = placement_support_margin.guard(self.estimator.stationary_assemblies.records, skill, params)
            if skill == "close":
                # The drawer the robot pulled open is closed by that pull (handle, axis, distance)
                # unless the caller names another: views of the open drawer box it deeper than it is.
                params = {**self.executor.pull_of(str(params.get("target", ""))), **params}
            from steward.ego.preconditions import evaluate, blocked, SKILLS
            checks = evaluate(self, skill, params)
            reasons = blocked(checks)
            from steward.ego import session_inventory
            ownership = session_inventory.guard(self, skill, params)
            if ownership:
                reasons = [*reasons, ownership['message']]
            if protected and skill != 'flip_assembly':
                reasons = [protected['guidance']]
            receipt = (self.esim._receipt(es, skill, params, 0., reasons, {}, feasible=False)
                       if reasons else self._predict_assembly_session(es, params) if skill == 'complete_assembly'
                       else self.esim.predict(es, skill, params))
            if any(issue.startswith("unknown skill ") for issue in receipt['issues']):
                from steward.ego.skill_catalog import PUBLIC_SKILLS
                receipt['issues'] = [f"unknown skill {skill!r}; known: {', '.join(PUBLIC_SKILLS)}"]
            if skill in SKILLS:
                checks = evaluate(self, skill, params, receipt.get('plan')) if not reasons else checks
                reasons = blocked(checks)
                receipt['preconditions'] = checks
                if reasons:
                    receipt['feasible'] = False
                    receipt['issues'] = list(dict.fromkeys([*reasons, *receipt['issues']]))
                context_params = {k:params[k] for k in ('part', 'body', 'on', 'hole', 'heldHole',
                                  'seatBody', 'seatHole', 'operation') if k in params}
                receipt['plan']['preconditionContext'] = dict(skill=skill, params=context_params, receipt=receipt['id'])
            from steward.ego.mating_face import admit
            receipt = admit(self, es, skill, params, receipt)
            from steward.ego.procedure_advice import apply as procedure_advice
            receipt = procedure_advice(self.esim, es, skill, params, receipt)
            if ownership:
                receipt.update(feasible=False, resumeSession=ownership['session'],
                               sessionProtection=ownership)
            if protected and skill != 'flip_assembly':
                receipt.update(protected, feasible=False)
            limit = self.config.max_pick_risk if receipt.get("skill") == "pick" else self.config.max_risk
            receipt["withinRiskLimit"] = receipt["feasible"] and receipt["risk"] <= limit
            receipt["maxRisk"] = limit
            if getattr(self, '_configuration_pending', False):
                receipt['capabilityConfiguration'] = deepcopy(self.capability_configuration)
                self._configuration_pending = False
            from steward.ego.memory_checkpoint import result_fields
            receipt.update(result_fields(self))
            with self._lock:
                self.receipts[receipt["id"]] = receipt
                self._receipt_generation[receipt["id"]] = self._generation
            from steward.ego.assembly_session import current
            if current() is not None:
                current().emit('primitive_predict', skill=skill, receipt=deepcopy(receipt))
            return receipt
    else:
        def predict(self, skill: str, params: dict) -> dict:
            params = self._canonical_params(params)
            planner = self._planner_for(params)
            if isinstance(planner.arm, PiperArm):
                params = {**params, "arm": planner.arm.config.arm}
            if skill in ("drive_screw", "insert_screw_into_hole"):
                # Refresh cameras before trusting screw tip / head-up (same as ego_screw_holes).
                try:
                    self._poll_once()
                except Exception:  # noqa: BLE001 - still predict from the last belief when sensors fail
                    pass
            es = self.ego_state()
            issue = self._arm_load_issue(planner)
            if issue is not None:
                receipt = planner._receipt(es, skill, params, 1.0, [issue], {}, feasible=False)
                receipt.update(withinRiskLimit=False, maxRisk=self.config.max_risk)
                with self._lock:
                    self.receipts[receipt["id"]] = receipt
                    self._receipt_generation[receipt["id"]] = self._generation
                return receipt
            if skill == "close":
                # The drawer the robot pulled open is closed by that pull (handle, axis, distance)
                # unless the caller names another: views of the open drawer box it deeper than it is.
                params = {**self.executor.pull_of(str(params.get("target", ""))), **params}
            if skill == "drive_screw":
                gate = self._drive_screw_tip_gate(params.get("target"))
                if gate is not None:
                    receipt = planner._receipt(
                        es, "drive_screw", params, 1.0, [gate], {}, feasible=False)
                    limit = self.config.max_risk
                    receipt["withinRiskLimit"] = False
                    receipt["maxRisk"] = limit
                    with self._lock:
                        self.receipts[receipt["id"]] = receipt
                        self._receipt_generation[receipt["id"]] = self._generation
                    return receipt
            if skill == "pick" and os.environ.get("STEWARD_FASTENED_PARTS_FIX") == "1":
                # Never lift one piece of a fastened assembly.
                tid = str(params.get("target", ""))
                with self._lock:
                    driven = dict(getattr(self.estimator, "driven_screws", None) or {})
                why = None
                tent = es.find(tid)
                body_like = tent is not None and tent.category.value in ("car_body", "airplane_fuselage", "toy_airplane")
                for sid, d in driven.items():
                    if d.get("lying") or not d.get("weldProxy") or body_like:
                        continue
                    if tid == sid:
                        why = f"{tid} was driven and its head sank ({d.get('status')})"
                    elif (tid in (d.get("mate"), d.get("seenOver"), *(d.get("stack") or []))
                          and self._fastens_part(es, tid, sid) is not False):
                        why = f"{tid} is held by {sid}, driven with its head sunk"
                if why is not None:
                    receipt = planner._receipt(
                        es, "pick", params, 1.0, [f"[FASTENED_PARTS_FIX] {why}: picking it would lift the "
                                                  "whole fastened assembly; leave it on the body"], {}, feasible=False)
                    receipt["withinRiskLimit"] = False
                    receipt["maxRisk"] = self.config.max_risk
                    with self._lock:
                        self.receipts[receipt["id"]] = receipt
                        self._receipt_generation[receipt["id"]] = self._generation
                    return receipt
            if skill == "insert_screw_into_hole":
                gate = self._insert_screw_tip_gate(params.get("object") or params.get("target"), planner.arm.geometry.gripper)
                if gate is not None:
                    receipt = planner._receipt(
                        es, "insert_screw_into_hole", params, 1.0, [gate], {}, feasible=False)
                    limit = self.config.max_risk
                    receipt["withinRiskLimit"] = False
                    receipt["maxRisk"] = limit
                    with self._lock:
                        self.receipts[receipt["id"]] = receipt
                        self._receipt_generation[receipt["id"]] = self._generation
                    return receipt
            receipt = planner.predict(es, skill, params)
            limit = self.config.max_pick_risk if receipt.get("skill") == "pick" else self.config.max_risk
            receipt["withinRiskLimit"] = receipt["feasible"] and receipt["risk"] <= limit
            receipt["maxRisk"] = limit
            with self._lock:
                self.receipts[receipt["id"]] = receipt
                self._receipt_generation[receipt["id"]] = self._generation
            return receipt

    def annotate(self, request: dict) -> dict:
        """Name an Ego-State object as the robot's agent identified it (``label``, ``affordances``).

        :param request: ``{entity, label?, affordances?}``.
        :returns: the object's summary entry.
        :raises ValueError: malformed fields; :raises KeyError: no such object."""
        entity, label, affordances = request.get("entity"), request.get("label"), request.get("affordances")
        if not isinstance(entity, str):
            raise ValueError("annotate needs an entity id")
        if label is not None and (not isinstance(label, str) or not label.strip()):
            raise ValueError("label must be a non-empty string")
        if affordances is not None and (not isinstance(affordances, list) or not all(isinstance(a, str) for a in affordances)):
            raise ValueError("affordances must be a list of strings")
        with self._lock:
            if entity not in self.estimator.tracks:
                raise KeyError(f"unknown object {entity!r}")
            self.estimator.annotate(entity, label, affordances)
            self._publish_view_scene()
        return next(o for o in self.summary()["objects"] if o["id"] == entity)

    def stage_protect(self, request: dict) -> dict:
        """Protect a mission-staged spot from furniture false-positive drops.

        Chores parks drawer items on a sideboard top; without an anchor the pistol heuristic
        drops anything there taller than the drawer band. The anchor is XY-based so a renumbered
        track at the same spot stays protected without freezing fusion (unlike ``pinned``).
        ``clear: true`` removes an anchor.

        :param request: ``{xy, role?, radius?, clear?}``. ``xy`` is world XY; with ``clear`` it
            selects which anchor to remove (omit ``xy`` to clear all). Optional ``pin``+``entity``
            pins a live track for a short window (fusion freezes while pinned).
        :returns: ``{anchors, cleared?, pinned?}``.
        """
        clear = bool(request.get("clear"))
        xy = request.get("xy")
        with self._lock:
            if clear:
                cleared = self.estimator.clear_stage_spot(xy if isinstance(xy, (list, tuple)) else None)
                return {"anchors": list(self.estimator._stage_protect), "cleared": cleared}
            if not isinstance(xy, (list, tuple)) or len(xy) < 2:
                raise ValueError("stage-protect needs xy=[x, y]")
            role = request.get("role")
            if role is not None and (not isinstance(role, str) or not role.strip()):
                raise ValueError("role must be a non-empty string")
            radius = request.get("radius")
            if radius is None:
                anchor = self.estimator.protect_stage_spot(xy, role=role)
            else:
                anchor = self.estimator.protect_stage_spot(xy, role=role, radius=float(radius))
            pinned = False
            entity = request.get("entity")
            if request.get("pin") and isinstance(entity, str):
                track = self.estimator.tracks.get(entity)
                if track is not None:
                    if not track.pinned:
                        track.pin_observed_age = max(0., self.estimator.stamp - track.last_seen)
                    track.pinned = True
                    if role:
                        track.label = role
                    pinned = True
            return {"anchors": list(self.estimator._stage_protect), "anchor": anchor, "pinned": pinned}

    def forget(self, request: dict) -> dict:
        """Remove an Ego-State object the robot's agent judged a false perception: implausible where
        it is believed to be and not perceived again on a fresh look at its place.

        :param request: ``{entity, reason}``.
        :returns: the removal record as it appears in ``dropped``.
        :raises ValueError: malformed fields, or the object is held or was seen recently;
            :raises KeyError: no such object."""
        entity, reason = request.get("entity"), request.get("reason")
        if not isinstance(entity, str):
            raise ValueError("forget needs an entity id")
        if not isinstance(reason, str) or not reason.strip():
            raise ValueError("forget needs a reason: what made the object implausible and how it was looked for again")
        with self._lock:
            if entity not in self.estimator.tracks:
                raise KeyError(f"unknown object {entity!r}")
            self.estimator.forget(entity, reason.strip())
            self._publish_view_scene()
            return dict(self.estimator.dropped[-1])

    def receipt(self, receipt_id: str) -> dict:
        """A Prediction Receipt with the robot clock now, so a caller can see whether it has expired."""
        if receipt_id not in self.receipts:
            raise KeyError(f"unknown receipt {receipt_id!r}")
        receipt = dict(self.receipts[receipt_id])
        now = float(self.estimator.stamp)
        receipt["now"] = round(now, 3)
        receipt["expired"] = now > float(receipt["expiresAt"])
        return receipt

    # ------------------------------------------------------------------ alerts
    def alert(self, message: str, source: str, level: str = "error", goal: str = "", step: str = "",
              diagnosis: str = "") -> dict:
        """Record a situation the robot cannot resolve by itself (an unexpected exception, or a
        problem its agent or mission reports) with the goal and step it was pursuing and the
        reporter's own diagnosis. A goal or step left empty is taken from the published plan. A
        repeat of an unacknowledged message only bumps its count."""
        message = message[:ALERT_TEXT_MAX]
        with self._lock:
            plan = self.plan or {}
            for existing in reversed(self.alerts):
                if not existing["acknowledged"] and existing["message"] == message:
                    existing["count"] += 1
                    existing["t"] = round(self.estimator.stamp, 2)
                    return existing
            record = {"id": next(self._alert_ids), "t": round(self.estimator.stamp, 2), "level": level,
                      "source": source, "message": message, "count": 1, "acknowledged": False,
                      "goal": (goal or plan.get("goal", ""))[:ALERT_TEXT_MAX],
                      "step": (step or plan.get("current", ""))[:ALERT_TEXT_MAX],
                      "diagnosis": diagnosis[:ALERT_TEXT_MAX]}
            self.alerts.append(record)
            del self.alerts[:-50]
        self._log("alert", message)
        return record

    def alerts_view(self) -> dict:
        with self._lock:
            return {"alerts": [dict(a) for a in self.alerts],
                    "active": [dict(a) for a in self.alerts if not a["acknowledged"]]}

    def acknowledge(self, alert_id: int | None = None) -> dict:
        with self._lock:
            for record in self.alerts:
                if alert_id is None or record["id"] == alert_id:
                    record["acknowledged"] = True
        return self.alerts_view()

    # ---------------------------------------------------------------- activity
    def _log(self, kind: str, text: str) -> None:
        """Append to the activity record the console shows below the Ego-State view: ``step``,
        ``difficulty``, ``state``, ``skill``, ``alert`` and ``reflection`` entries, newest last."""
        with self._lock:
            self.activity.append({"id": next(self._activity_ids), "t": round(self.estimator.stamp, 1),
                                  "kind": kind, "text": text[:ALERT_TEXT_MAX]})

    def _skill_begin(self, skill: str, receipt: dict) -> None:
        """Run inside the job thread, right before the skill moves.

        A pick takes one fresh look at its target from where the robot stands; that is worth a
        few seconds, but not on the request path of ``run``. The look moves the belief, and the
        receipt's dock pose was derived from the old position: a small correction is folded into
        the plan here, a large one invalidates it — the mission re-plans from the corrected
        belief instead of the robot driving to a pose that belongs to an object that is no
        longer there."""
        if _assembly_enabled():
            from steward.ego import placement_support_margin
            protected = placement_support_margin.guard(self.estimator.stationary_assemblies.records, skill, receipt.get('params', receipt.get('plan', {})))
            if protected and skill != 'flip_assembly':
                raise SkillFailed(protected['guidance'])
            self._check_skill_preconditions(receipt.get('plan', {}), phase='begin')
        plan = (receipt.get("plan") or {}) if skill == "pick" else {}
        if plan.get('assemblyGrip'):
            return  # commanded release/frozen body frame; inspect after the grasp
        target, before = plan.get("target"), plan.get("targetP")
        if not target or before is None:
            return
        # An anonymous detection near the centre of a box can be one of its contents.
        # A precise Piper rim grasp uses the fused track and still checks for displacement.
        if not plan.get("piperRim") and not self._fresh_look_once(target):
            return  # no new observation, so the plan is still as good as the belief
        track = self.estimator.tracks.get(target)
        if track is None:
            if plan.get("piperRim"):
                raise SkillFailed(f"lost rim target {target} before docking; re-plan")
            return
        moved = float(np.linalg.norm(track.pos[:2] - np.asarray(before[:2])))
        if moved <= 0.02:
            return
        if moved > self.config.redock_max_m:
            raise SkillFailed(f"target {target} moved {moved * 100:.0f} cm since planning; re-plan")
        heading = (math.cos(plan["yaw"]), math.sin(plan["yaw"]))
        backoff = math.hypot(plan["dock"][0] - plan["predock"][0], plan["dock"][1] - plan["predock"][1])
        reach = float(plan.get("reach", 0.35)) + self.esim.tool_offset
        side = self.esim.lateral  # the arm's line is that far left of the base centre
        ox, oy = plan.get("graspOffset") or (0.0, 0.0)  # an edge grasp closes off the centre
        dock = [float(track.pos[0]) + ox - heading[0] * reach + heading[1] * side,
                float(track.pos[1]) + oy - heading[1] * reach - heading[0] * side]
        predock = [dock[0] - heading[0] * backoff, dock[1] - heading[1] * backoff]
        plan.update({"targetP": [float(v) for v in track.pos], "dock": dock, "predock": predock})
        if plan.get("path"):
            plan["path"][-1] = predock
        print(f"ego: pick plan for {target} re-docked after a {moved * 100:.0f} cm correction",
              file=sys.stderr, flush=True)

    def _skill_finished(self, job) -> None:
        if _assembly_enabled():
            from steward.ego.preconditions import publish
            publish(job)
        result = {"succeeded": "完成", "failed": "失败", "stopped": "被停止"}.get(job.state, job.state)
        self._log("skill", f"{job.skill} {result}" + (f"：{job.message}" if job.state != "succeeded" else ""))
        if _assembly_enabled():
            memory = getattr(self, "_memory_checkpoint", None)
            if memory is not None:
                memory.skill_finished(job)
        if (os.environ.get("STEWARD_UNGRASPABLE_GHOST_FIX") == "1" and job.skill == "pick"
                and job.state == "failed" and job.message.startswith("grasp missed ")):
            # Every probe of the grasp closed on nothing.
            with self._lock:
                self.estimator.note_grasp_miss(job.message.split()[2])

    def activity_since(self, since: int = 0) -> list[dict]:
        """Activity entries with an id above ``since``, oldest first.

        :param since: the id of the newest entry the caller already has.
        :returns: the newer entries.
        """
        with self._lock:
            return [dict(e) for e in self.activity if e["id"] > since]

    # -------------------------------------------------------------------- plan
    def set_plan(self, plan: dict) -> dict:
        """Publish what the robot is trying to achieve: a goal, its steps with their status, the
        step in progress and the latest difficulty. A client (a mission script, the robot agent)
        owns its content; the runtime only stores the latest one and stamps it."""
        goal = plan.get("goal")
        steps = plan.get("steps", [])
        if not isinstance(goal, str) or not goal.strip():
            raise ValueError("a plan needs a goal")
        if not isinstance(steps, list) or not all(isinstance(st, dict) and isinstance(st.get("name"), str)
                                                   and st.get("status") in PLAN_STEP_STATES for st in steps):
            raise ValueError(f"plan steps need a name and a status in {sorted(PLAN_STEP_STATES)}")
        if _assembly_enabled():
            requirements = plan.get('assemblyRequirements', [])
            if not isinstance(requirements, list) or not all(isinstance(r, dict) and all(
                    isinstance(r.get(k), str) and r[k] for k in ('part', 'body', 'hole')) for r in requirements):
                raise ValueError('assemblyRequirements needs part, body and hole interface selector strings')
        record = {"goal": goal[:300], "source": str(plan.get("source", "agent"))[:60],
                  "steps": [{"name": st["name"][:200], "status": st["status"]} for st in steps[:30]],
                  "round": plan.get("round"), "current": str(plan.get("current") or "")[:400],
                  "difficulty": str(plan.get("difficulty") or "")[:600], "state": str(plan.get("state") or "running")[:40],
                  "t": round(self.estimator.stamp, 2)}
        if _assembly_enabled():
            record['assemblyRequirements'] = [{k:r[k] for k in ('part', 'body', 'hole')} for r in requirements]
        with self._lock:
            previous, self.plan = self.plan or {}, record
        if record["current"] and record["current"] != previous.get("current"):
            self._log("step", record["current"])
        if record["difficulty"] and record["difficulty"] != previous.get("difficulty"):
            self._log("difficulty", record["difficulty"])
        if record["state"] != previous.get("state", "running"):
            self._log("state", record["state"])
        return record

    def plan_view(self, since: int = 0) -> dict:
        """The latest published plan (``None`` before any), the skill running now and the activity
        entries newer than ``since``.

        :param since: the id of the newest activity entry the caller already has.
        :returns: ``{"plan", "skill", "activity", "activityLast", "boot", "t"}`` (``activityLast`` is
            the newest id, lower than ``since`` after the runtime restarted; ``boot`` names this
            runtime process, so a client tells a new process from the one it was reading).
        """
        running = next((j for j in reversed(list(self.executor.jobs.values())) if j.state == "running"), None)
        with self._lock:
            plan = dict(self.plan) if self.plan else None
        with self._lock:
            newest = self.activity[-1]["id"] if self.activity else 0
        return {"plan": plan, "skill": running.to_dict() if running else None, "activity": self.activity_since(since),
                "activityLast": newest, "boot": self.boot, "t": round(self.estimator.stamp, 2)}

    # ----------------------------------------------------------------- control
    def control(self) -> dict:
        return {"owner": self.control_owner}

    def acquire_control(self, owner: str) -> dict:
        """Give ``owner`` exclusive use of skills until it releases control; the running skill stops.
        Clients that are not the owner cannot start skills meanwhile, but anyone may still stop."""
        if not owner:
            raise ValueError("control needs an owner name")
        with self._lock:
            if self.control_owner not in (None, owner):
                raise PermissionError(f"the robot is already controlled by {self.control_owner}")
            self.control_owner = owner
        self.stop_motion()
        return self.control()

    def release_control(self, owner: str) -> dict:
        with self._lock:
            if self.control_owner == owner:
                self.control_owner = None
        return self.control()

    def _check_control(self, owner: str | None) -> None:
        if self.control_owner is not None and owner != self.control_owner:
            raise PermissionError(f"the robot is controlled by {self.control_owner}; wait until it releases control")

    def _fresh_look_once(self, target_id: str) -> bool:
        """At most one fresh look per target per few seconds of body time.

        :returns: whether a look was taken (and so whether the belief may have moved).
        """
        now = self.estimator.stamp
        if now - self._looked_at.get(target_id, -1e9) < self.config.fresh_look_every_s:
            return False
        self._looked_at[target_id] = now
        return self._fresh_look(target_id)

    def _fresh_look(self, target_id: str) -> bool:
        """Re-place the pick's target from a segmentation taken right now.

        An accumulated position can be biased by the partial views it was fused from — a rim arc
        read as confidently as the bowl itself. The action deserves the best single look there is,
        and this is it: the robot stands beside the object and the camera points at it. With a
        robot-side segmenter the class name is the robot's own prior (another name for the same
        thing is tried too, because a mug is a cup to half the world); without one the frame's own
        anonymous instance masks are the segmentation. The believed position only decides which
        returned instance is the one meant. The track keeps its identity; only where it stands is
        restated."""
        url = os.environ.get("STEWARD_SEGMENTER_URL")
        # The belief may have merged this id away mid-skill; the old name still names the object.
        target_id = self.estimator.canonical_id(target_id)
        track = self.estimator.tracks.get(target_id)
        if track is None or not body_ok(track.category):
            print(f"ego: fresh look for {target_id} skipped (track={'known' if track else 'unknown'})",
                  file=sys.stderr, flush=True)
            return False
        if url is None:
            # No robot-side segmenter: the world's own frame geometry (anonymous masks in phase1,
            # the detector's noisy boxes in phase0) is the segmentation channel, read from the
            # perception loop's latest frame.
            return self._fresh_look_latest(target_id, track)
        try:
            frame = decode_rgbd(self.link.rgbd())
            cam = self.estimator.camera_pose()
            buf = io.BytesIO()
            Image.fromarray(frame["rgb"]).save(buf, format="PNG")
            image = base64.b64encode(buf.getvalue()).decode("ascii")
            h, w = frame["depth"].shape
            f = (h / 2.0) / math.tan(math.radians(frame["fovy"]) / 2.0)
            cx, cy = (w - 1) / 2.0, (h - 1) / 2.0
            rot = matrix_from_quat(cam["q"])
            origin = np.asarray(cam["p"], float)

            def found_in(body: dict) -> list[tuple[np.ndarray, float]]:
                """World centre and score of every instance the depth can place."""
                out = []
                if not body.get("mask_png_base64"):
                    return out
                labels = np.array(Image.open(io.BytesIO(base64.b64decode(body["mask_png_base64"]))))
                for info in body.get("instances", []):
                    ys, xs = np.nonzero(labels == int(info["id"]))
                    dd = frame["depth"][ys, xs].astype(np.float32)  # decode_rgbd gives metres
                    ok = (dd > 0.05) & (dd < 6.0)
                    if os.environ.get("STEWARD_FRESH_LOOK_DEBUG"):
                        print(f"ego dbg: instance {info['id']} score {info['score']:.2f} "
                              f"px {len(ys)} depth-valid {int(ok.sum())} "
                              f"depth range {float(dd.min()) if len(dd) else -1:.2f}..{float(dd.max()) if len(dd) else -1:.2f}",
                              file=sys.stderr, flush=True)
                    if int(ok.sum()) < self.config.relocate_min_points:
                        continue
                    cam_pts = np.stack([dd[ok], -(xs[ok] - cx) * dd[ok] / f,
                                        -(ys[ok] - cy) * dd[ok] / f], axis=1)
                    out.append((np.median(cam_pts @ rot.T + origin, axis=0), float(info["score"])))
                return out

            prompts = _fresh_look_prompts(track.category, track.color)
            found: list[tuple[np.ndarray, float]] = []
            asked = []
            for prompt in prompts:
                body = call("POST", f"{url.rstrip('/')}/segment_text",
                            {"image_base64": image, "text_prompt": prompt, "min_score": 0.4},
                            timeout=30.0)
                asked.append(f"{prompt}:{len(body.get('instances', []))}")
                found += found_in(body)
            best, best_d = None, self.config.relocate_max_jump_m
            distances = []
            for centre, score in found:
                dist = float(np.linalg.norm(centre - track.pos[:3]))
                distances.append(f"{dist * 100:.0f}cm z{centre[2]:.2f}(score {score:.2f})")
                if abs(float(centre[2]) - float(track.pos[2])) > self.config.relocate_max_dz_m:
                    continue  # an instance at another height is another thing (a table edge, the floor)
                if dist < best_d:
                    best, best_d = centre, dist
            fallback = self.config.relocate_fallback_m
            if best is None and found:
                # The belief itself can be the wrong thing here (a rim fragment decimetres from
                # the bowl it belongs to). A confidently segmented nearest instance farther away
                # is still the best reading of where this object stands.
                best, best_d = None, fallback
                for centre, score in found:
                    dist = float(np.linalg.norm(centre - track.pos[:3]))
                    if abs(float(centre[2]) - float(track.pos[2])) > self.config.relocate_max_dz_m:
                        continue
                    if dist <= fallback and score >= self.config.relocate_fallback_score and dist < best_d:
                        best, best_d = centre, dist
            if best is None:
                # Text prompts die at dock range, where the robot often stands after a first
                # failed attempt. There the point sweep is at its best instead: the object fills
                # the frame, so prompt the pixels around where the belief says it projects.
                rel = track.pos[:3] - origin
                cam_rel = rel @ rot
                if cam_rel[0] > 0.15:
                    u = int(round(cx - cam_rel[1] * f / cam_rel[0]))
                    v = int(round(cy - cam_rel[2] * f / cam_rel[0]))
                    if 0 <= u < w and 0 <= v < h:
                        points = [[u + du, v + dv] for du in (-10, 0, 10) for dv in (-10, 0, 10)]
                        near = call("POST", f"{url.rstrip('/')}/segment_instances",
                                    {"image_base64": image, "points": points, "min_score": 0.4},
                                    timeout=40.0)
                        best, best_d = None, fallback
                        for centre, _score in found_in(near):
                            dist = float(np.linalg.norm(centre - track.pos[:3]))
                            if dist < best_d:
                                best, best_d = centre, dist
            if best is None:
                print(f"ego: fresh look for {target_id} ({track.category}/{track.color}): "
                      f"{len(found)} text instances from [{', '.join(asked)}], "
                      f"none within {fallback:.2f} m of the belief "
                      f"({', '.join(distances) or 'none returned'})", file=sys.stderr, flush=True)
                return False

            with self._lock:
                moved = self.estimator.relocate(target_id, best)
            if moved:
                print(f"ego: fresh look placed {target_id} at ({best[0]:.3f}, {best[1]:.3f}, {best[2]:.3f})",
                      file=sys.stderr, flush=True)
            return bool(moved)
        except Exception as exc:
            print(f"ego: fresh look for {target_id} failed: {exc}", file=sys.stderr, flush=True)
            return False

    if _assembly_enabled():
        def _check_skill_preconditions(self, plan, *, phase='release'):
            context = plan.get('preconditionContext')
            if not context:
                return
            from steward.ego.preconditions import evaluate, blocked, record_job
            checks = evaluate(self, context['skill'], context['params'], plan)
            receipt = self.receipts.get(context['receipt'])
            if receipt is not None:
                receipt['preconditions'] = checks
            job = self.executor.current
            if job is not None:
                record_job(job, checks, context['receipt']+':'+phase)
            reasons = blocked(checks)
            if reasons:
                if receipt is not None:
                    receipt.update(feasible=False, withinRiskLimit=False,
                        issues=list(dict.fromkeys([*reasons, *receipt.get('issues', [])])))
                raise SkillFailed('; '.join(reasons))

        def _prepare_place_surface(self, job, plan):
            from steward.ego.assemble import AssembleOnto
            from steward.ego.place_surface import refresh
            context = plan.get('preconditionContext', {})
            receipt = self.receipts.get(context.get('receipt'), {})
            params = receipt.get('params')
            if params is None:
                return plan
            controller = AssembleOnto(self)
            controller._observation_job = job
            return refresh(controller, job, plan, params)

    def _fresh_look_latest(self, target_id: str, track, camera_pose=None) -> bool:
        """Re-place the target from the perception loop's latest frame, read by itself.

        Without a segmenter URL there is no service to ask: phase1 worlds send anonymous instance
        masks with every frame and phase0 worlds the detector's own noisy boxes, so the latest
        primary frame carries the geometry (never a render from this skill thread — see
        :meth:`_poll_once`). The instance standing where the belief says is the fresh reading,
        under the same gates as a segmented look."""
        try:
            frame = self._latest_frame
            if frame is None:
                print(f"ego: fresh look for {target_id} skipped (no perception frame to read)",
                      file=sys.stderr, flush=True)
                return False
            believed = np.asarray(track.pos, float)
            if frame.get("mask") is not None:
                what = "the frame's own masks"
                centre = _anonymous_reading(frame, camera_pose or self.estimator.camera_pose(), believed, self.config)
            else:
                what = "the frame's own detections"
                cameras = [c["id"] for c in frame.get("cameras", []) if c["id"] in self.estimator.cameras] \
                    or [self.estimator.primary_camera]
                cams = {c: self.estimator.camera_pose(camera=c) for c in cameras}
                centre = _detection_reading(frame, cams, believed, self.config)
            if centre is None:
                print(f"ego: fresh look for {target_id} ({track.category}): no instance in {what} "
                      f"within {self.config.relocate_max_jump_m:.2f} m of the belief",
                      file=sys.stderr, flush=True)
                return False
            with self._lock:
                moved = self.estimator.relocate(target_id, centre)
            if moved:
                print(f"ego: fresh look placed {target_id} at ({centre[0]:.3f}, {centre[1]:.3f}, {centre[2]:.3f})",
                      file=sys.stderr, flush=True)
            return bool(moved)
        except Exception as exc:
            print(f"ego: fresh look for {target_id} failed: {exc}", file=sys.stderr, flush=True)
            return False

    def _validate_placement(self, plan):
        if _assembly_enabled():
            self._check_skill_preconditions(plan)
        if os.environ.get("STEWARD_PRE_RELEASE_SEAT_FIX") == "1" and plan.get("insert"):
            self._pre_release_seat(plan)
        ref = (plan.get('placementTarget') or {}).get('mateReference', {})
        if _assembly_enabled():
            with self._lock:
                memory = self.estimator.stationary_assemblies
                memory.update(self.estimator.tracks, self.estimator.stamp)
                from steward.ego.assembly_destination import validate as validate_destination
                validate_destination(self, plan)
                from steward.ego.place_surface import validate as validate_surface
                validate_surface(self, plan)
                from steward.ego.component_registration import validate_target
                validate_target(self, plan)
                record = memory.records.get(ref.get('entity'))
                if record is not None and record['status'] != 'frozen':
                    memory.warn(record, 'body_moved_during_approach_continue', detail=record.get('reason'))
                    record.update(status='frozen', hardMotion=False, motionSamples={})
        else:
            with self._lock:
                memory = self.estimator.stationary_assemblies
                memory.update(self.estimator.tracks, self.estimator.stamp)
                record = memory.records.get(ref.get('entity'))
                if record is not None and record['status'] != 'frozen':
                    memory.warn(record, 'body_moved_during_approach_continue', detail=record.get('reason'))
                    record.update(status='frozen', hardMotion=False, motionSamples={})

    if _assembly_enabled():
        def _predict_assembly_session(self, es, params):
            from steward.ego.assembly_session import predict
            return predict(self, es, params)

    PRE_RELEASE_SEAT_M = 0.01

    def _pre_release_seat(self, plan):
        """Keep the screw if its believed centre is more than 1 cm from the hole immediately before
        release."""
        insert = plan.get("insertParams") or {}
        screw_id = str(insert.get("object") or plan.get("object") or "")
        try:
            self._poll_once()
        except Exception:  # noqa: BLE001 - judge by the last belief
            pass
        es = self.ego_state()
        screw = es.find(screw_id)
        mate = es.find(str(plan.get("alignTo") or insert.get("on") or ""))
        if screw is None or mate is None:
            return
        from steward.math3d import matrix_from_quat
        mp = np.asarray(mate.pose.value["p"], float)
        mr = matrix_from_quat(mate.pose.value["q"])
        holes = [(h["id"], mp + mr @ np.asarray(h["p"][:3], float)) for h in self.esim._screw_holes(mate)]
        if not holes:
            return
        want = str(insert.get("hole") or "")
        named = [h for h in holes if h[0] == want] or [h for h in holes if want and want in h[0]]
        sp = np.asarray(screw.pose.value["p"], float)
        hid, hp = min(named or holes, key=lambda h: float(np.hypot(*(h[1][:2] - sp[:2]))))
        gap = float(np.hypot(*(hp[:2] - sp[:2])))
        if gap > self.PRE_RELEASE_SEAT_M:
            raise SkillFailed(f"[PRE_RELEASE_SEAT] {screw_id} would be released {gap * 100:.1f} cm from {mate.id} {hid} "
                              f"(limit {self.PRE_RELEASE_SEAT_M * 100:.0f} cm); kept in the gripper, re-plan the insert")

    def _fasten(self, job, plan):
        if _assembly_enabled():
            if plan.get('sessionGoal') is not None or plan.get('resumeSession'):
                from steward.ego.assembly_session import Session
                return Session(self).run(job, plan)
        from steward.ego.fasten import Fasten
        Fasten(self).run(job, plan)

    def _assemble_onto(self, job, plan):
        from steward.ego.assemble import AssembleOnto
        AssembleOnto(self).run(job, plan)

    def _consume_receipt(self, receipt):
        receipt_id = receipt['id']
        if _assembly_enabled():
            from steward.ego import session_inventory
            ownership = session_inventory.guard(self, receipt.get('skill'), receipt.get('params', {}))
            if ownership:
                raise PermissionError(ownership['message'])
        if self._receipt_generation.get(receipt_id) != self._generation:
            raise PermissionError('receipt belongs to a different sensor session')
        now = self.estimator.stamp
        if receipt.get("used"):
            raise PermissionError(f"receipt {receipt_id} was already executed; predict again")
        if not receipt["feasible"]:
            raise PermissionError(f"receipt {receipt_id} is not feasible: {'; '.join(receipt['issues'])}")
        if now > receipt["expiresAt"]:
            raise PermissionError(f"receipt {receipt_id} expired at t={receipt['expiresAt']:.1f}s; predict again")
        limit = receipt.get("maxRisk", self.config.max_risk)
        if receipt["risk"] > limit:
            raise PermissionError(f"receipt risk {receipt['risk']:.2f} exceeds the limit {limit:.2f}")
        if _assembly_enabled():
            self._check_skill_preconditions(receipt['plan'], phase='consume')
        receipt["used"] = True
        if _assembly_enabled():
            from steward.ego.assembly_session import current
            if current() is not None:
                current().emit('primitive_consume', skill=receipt['skill'], receipt=receipt_id,
                               predictedAt=receipt.get('createdAt'), consumedAt=now)
        return receipt['plan']

    def run(self, receipt_id: str, owner: str | None = None) -> dict:
        """Execute a predicted plan. The runtime re-checks the receipt here, where the motion happens."""
        self._check_control(owner)
        with self._arm_selection_lock:
            current = self.executor.current
            if current is not None and current.state == "running":
                raise RuntimeError(f"skill {current.skill} ({current.id}) is still running")
            receipt = self.receipt(receipt_id)
            planner = self._planner_for(receipt.get("params") or {})
            issue = self._arm_load_issue(planner)
            if issue is not None:
                raise PermissionError(issue)
            # Perception may have merged an id away between predict and run; the receipt's
            # names are resolved against the current belief before the skill consumes them.
            receipt["params"] = self._canonical_params(receipt.get("params") or {})
            self._consume_receipt(receipt)
            if planner.arm is not self.arm and isinstance(planner.arm, PiperArm):
                planner.arm.invalidate_target()
            self.esim, self.arm = planner, planner.arm
            with self._lock:
                self.estimator.select_gripper(self.arm.geometry.gripper)
            job = self.executor.start(receipt["skill"], receipt).to_dict()
        if _assembly_enabled():
            from steward.ego.memory_checkpoint import result_fields
            job.update(result_fields(self))
        params = receipt.get("params") or {}
        target = params.get("target") or params.get("on") or (f"({params['x']:.2f}, {params['y']:.2f})" if "x" in params else "")
        self._log("skill", f"{receipt['skill']} 开始" + (f"：{target}" if target else ""))
        return job

    if _assembly_enabled():
        def explore(self, owner: str | None = None, timeout_s: float = 120.) -> dict:
            """Look around in place. Rotation without translation needs no receipt.

            With ASSEMBLY_ACTION_BUDGET, timeout_s bounds simulation time; the measured wall watchdog only
            guards stalled IO. With ASSEMBLY_ACTION_BUDGET disabled it bounds wall lifetime. On expiry it
            returns the accumulated Ego observations. The bounded scan does not append drawer
            inspection or arm homing; STEWARD_LOOK_TIMEOUT=0 retains the legacy behaviour."""
            self._check_control(owner)
            plan: dict = {"timeoutS": timeout_s}
            if os.environ.get("STEWARD_LOOK_CLEAR_FIX") == "1" or os.environ.get("STEWARD_LOST_GRASP_FIX") == "1":
                plan = {**self._look_clear_plan(), **plan}
            with self._arm_selection_lock:
                return self.executor.start("look_around", {"id": "look-around", "plan": plan}).to_dict()
    else:
        def explore(self, owner: str | None = None) -> dict:
            """Look around in place. Rotation without translation needs no receipt.

            When ``MotionConfig.inspect_closed_drawers`` is set, each closed drawer is opened, looked
            into, and closed afterwards. Those visits are planned from the ego state at the time and
            skipped when they are not feasible."""
            self._check_control(owner)
            plan: dict = {}
            if os.environ.get("STEWARD_LOOK_CLEAR_FIX") == "1" or os.environ.get("STEWARD_LOST_GRASP_FIX") == "1":
                plan = self._look_clear_plan()
            with self._arm_selection_lock:
                return self.executor.start("look_around", {"id": "look-around", "plan": plan}).to_dict()

    def _look_clear_plan(self) -> dict:
        """Plan a straight move clear of furniture before turning, or flag a physical hold not booked in
        the belief. A failed check does not prevent the look."""
        plan: dict = {}
        if os.environ.get("STEWARD_LOOK_CLEAR_FIX") == "1":
            try:
                plan = dict(self.esim.look_clear_spot(self.ego_state()))
            except Exception as exc:  # noqa: BLE001 - a look must not fail on its own safety check
                print(f"[LOOK_CLEAR] no turn check: {exc!r}", file=sys.stderr, flush=True)
                plan = {}
            if plan:
                print(f"[LOOK_CLEAR] look-around: {plan}", file=sys.stderr, flush=True)
        if os.environ.get("STEWARD_LOST_GRASP_FIX") == "1":
            try:
                body = self.link.sensors()
                grip = (body.get("grippers") or {}).get(self.arm.geometry.gripper) or body.get("gripper") or {}
                with self._lock:
                    booked = self.estimator.held_id
                if grip.get("holding") and not booked:
                    plan["unbookedHold"] = True
                    print("[LOST_GRASP] look-around: the gripper reports a hold, the belief books none",
                          file=sys.stderr, flush=True)
            except Exception as exc:  # noqa: BLE001 - as above
                print(f"[LOST_GRASP] no hold check: {exc!r}", file=sys.stderr, flush=True)
        return plan

    def _closed_drawer_ids(self) -> list[str]:
        """Closed pullable drawers already seen enough times to open, nearest first."""
        with self._lock:
            est = self.estimator
            ox, oy = float(est.odometry.get("x", 0.0)), float(est.odometry.get("y", 0.0))
            found = [t for t in est.tracks.values()
                     if t.category == "drawer" and "pullable" in t.affordances
                     and t.existence >= 0.5 and t.observations >= 3
                     and est.drawer_opening(t) < 0.08]
            found.sort(key=lambda t: math.hypot(float(t.pos[0]) - ox, float(t.pos[1]) - oy))
            return [t.id for t in found]

    def _drawer_plan(self, skill: str, target: str, distance: float | None = None,
                     handle: list[float] | None = None, axis: list[float] | None = None) -> tuple[dict | None, str]:
        """Plan for opening or closing ``target``, or why that plan cannot be run.

        ``distance`` is how far a close must travel when the track no longer shows the opening
        that was just pulled. ``handle`` and ``axis`` are that pull, so the close does not follow
        a box the look has shifted."""
        from steward.ego.esim import PredictionError
        params: dict = {"target": target}
        if distance is not None:
            params["distance"] = distance
        if handle is not None:
            params["handle"] = handle
        if axis is not None:
            params["axis"] = axis
        try:
            receipt = self.predict(skill, params)
        except PredictionError as exc:
            return None, str(exc)
        plan = receipt.get("plan")
        if not receipt.get("feasible") or not plan:
            return None, "; ".join(receipt.get("issues") or ["not feasible"])
        receipt["used"] = True
        if receipt.get("withinRiskLimit"):
            return plan, ""
        return plan, "; ".join(receipt.get("issues") or ["risk above the limit"])

    def job(self, job_id: str) -> dict:
        if job_id not in self.executor.jobs:
            raise KeyError(f"unknown job {job_id!r}")
        return self.executor.jobs[job_id].to_dict()

    def wait(self, job_id: str, timeout: float = 120.0) -> dict:
        return self.executor.wait(job_id, timeout).to_dict()

    def stop_motion(self) -> dict:
        """Stop the executor without sending a base hold to an already completed simulator."""
        return self.executor.stop(hold_base=not getattr(self.link, "episode_completed", False))
