"""WSim: the authoritative World State simulation.

WorldSim owns the MuJoCo model built from a World State scene, advances it at a fixed timestep
(paced against wall time by ``speed``, ``math.inf`` for as fast as possible, or stepped explicitly),
keeps the clock robot control loops and client inputs wait on (:meth:`WorldSim.wait_until`), executes robot actuator commands,
performs Phase 0 ideal grasping, generates each robot's sensor readings, and reads the physics
state back as a World State ``SceneState``.

Phase 0 perception is an *ideal detector*: for every entity (or environment link) visible from a
robot camera, it reports the category and a noisy oriented bounding box in the camera mount
frame. It never reports World State identifiers.
"""

from __future__ import annotations

from steward.assembly_profile import enabled as _assembly_enabled


import contextlib
import copy
import io
import itertools
import json
import math
import os
import queue
import threading
import time
import zlib
import uuid
import zipfile
from collections.abc import Sequence
from dataclasses import dataclass, field, replace

import mujoco
import numpy as np

from steward.glrender import close_renderer, encode_image, free_camera
from steward.math3d import matrix_from_quat, pose_compose, pose_inverse, quat_from_yaw, quat_mul, quat_normalize, yaw_from_quat
from steward.scene.extent import entity_body_ids, entity_obb
from steward.scene.fasteners import FastenConfig
from steward.world import DEFAULT_WORLD_APPEARANCE
from steward.world.episode_goal import KIND as EPISODE_CHECKS, EpisodeGoal
from steward.world.cleaning import SurfaceCleaning
from steward.world.fastening import Fastening
from steward.world.goals import evaluate as evaluate_goal
if _assembly_enabled():
    from steward.world.support_fixture import SupportFixture, enabled_from_env, reserve as reserve_support_fixtures
    from steward.scene.mjcf import FINGER_DISPLAY_TAG, MjcfBuild, build_mjcf
else:
    from steward.scene.mjcf import MjcfBuild, build_mjcf
from steward.scene.imported_mjcf import ImportedMjcf
from steward.world.imported_kitchen_goal import ImportedKitchenGoal
from steward.world.pandaomron_drive import PANDAOMRON_ACTION_DT, PandaOmronDrive
from steward.world.pandaomron_observation import policy_state
from steward.scene.schema import Relation, RigidTree, SceneState, exact
from steward.world.odometry import OdometryTrack
from steward.world.rendering import world_renderer

_COLLISION_GROUPS = np.array([1, 0, 0, 1, 0, 0], dtype=np.uint8)
HIDDEN_GROUP = 4  # not drawn by MuJoCo's default visualisation options
HOLD_LEASE_S = 2.0  # wall seconds a hold may go unseen (its owner neither waiting nor done) before the world ignores it
_JOINT_WIDTH = {int(mujoco.mjtJoint.mjJNT_FREE): (7, 6), int(mujoco.mjtJoint.mjJNT_BALL): (4, 3),
                int(mujoco.mjtJoint.mjJNT_SLIDE): (1, 1), int(mujoco.mjtJoint.mjJNT_HINGE): (1, 1)}
# Shared by every simulation of the process, so a newly loaded scenario never repeats a number.
_EPISODES = itertools.count(1)


_COLOR_NAMES = {
    "red": (0.85, 0.15, 0.15), "green": (0.15, 0.70, 0.25), "blue": (0.15, 0.35, 0.90), "black": (0.06, 0.06, 0.07),
    "white": (0.95, 0.95, 0.96), "gray": (0.60, 0.62, 0.65), "brown": (0.58, 0.40, 0.24), "beige": (0.80, 0.67, 0.50),
    "yellow": (0.90, 0.85, 0.20),
}


def _npz(arrays: dict[str, np.ndarray]) -> bytes:
    """``arrays`` as the bytes of an ``npz`` archive (read with ``np.load``), deflated at the fastest
    level. A head-camera frame (2560 x 1920 colour and depth) packs in about 0.2 s to the 5 MB that
    ``np.savez_compressed`` (level 6) takes 0.75 s for, and a robot that segments its own images
    waits for every frame it asks for."""
    buf = io.BytesIO()
    if _assembly_enabled():
        stored = __import__("os").environ.get("STEWARD_RGBD_STORED") == "1"
        with zipfile.ZipFile(buf, "w", zipfile.ZIP_STORED if stored else zipfile.ZIP_DEFLATED,
                             compresslevel=None if stored else 1) as archive:
            for name, value in arrays.items():
                with archive.open(f"{name}.npy", "w", force_zip64=True) as member:
                    np.lib.format.write_array(member, np.asanyarray(value), allow_pickle=False)
    else:
        with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED, compresslevel=1) as archive:
            for name, value in arrays.items():
                with archive.open(f"{name}.npy", "w", force_zip64=True) as member:
                    np.lib.format.write_array(member, np.asanyarray(value), allow_pickle=False)
    return buf.getvalue()


def speed_json(speed: float) -> float | str:
    """``speed`` as JSON: a multiple of real time, or ``"max"`` for as fast as possible."""
    return "max" if speed == math.inf else speed


def color_name(rgba) -> str:
    """Nearest named colour of an RGBA value."""
    rgb = np.asarray(rgba[:3], float)
    return min(_COLOR_NAMES, key=lambda k: float(np.sum((rgb - np.asarray(_COLOR_NAMES[k])) ** 2)))


class EditError(ValueError):
    """A live World State edit was rejected; the world is unchanged."""


@dataclass
class PerceptionConfig:
    # "ideal": the robot receives detections (category and box with noise); "rgbd": the robot
    # receives RGB, depth and anonymous instance masks and must detect and estimate by itself.
    mode: str = "ideal"
    masks: bool = True  # with "rgbd": whether frames carry the anonymous instance masks; without
    # them the robot segments the images itself
    max_range: float = 8.0
    depth_sigma_base: float = 0.0012
    depth_sigma_quadratic: float = 0.0019
    transparent_depth_drop: float = 0.4
    transparent_depth_noise: float = 3.0
    mask_erode_prob: float = 0.3
    min_mask_pixels: int = 25
    pos_sigma_base: float = 0.01
    pos_sigma_per_m: float = 0.02
    pos_sigma_rows: int = 240  # image rows the pos_sigma_* figures hold for: a camera with more rows localises finer in proportion
    size_sigma_rel: float = 0.03
    yaw_sigma: float = 0.05
    odom_pos_sigma: float = 0.003
    odom_yaw_sigma: float = 0.003
    odom_scale_error: float = 0.0
    """Fractional translation calibration error; zero preserves ideal odometry."""
    odom_yaw_drift_per_m: float = 0.0
    """Signed heading drift in radians per metre, integrated at physics steps, not sensor reads."""
    confusion: dict[str, list[str]] = field(default_factory=lambda: {"cup": ["bowl"], "bowl": ["cup"]})
    confusion_prob: float = 0.03
    transparent_detect_prob: float = 0.6
    # With "ideal": categories always reported under another name (category → reported name),
    # in place of the random confusion.
    misnames: dict[str, str] = field(default_factory=dict)

    def with_odometry_drift(self, enabled: bool) -> PerceptionConfig:
        """Apply or clear the experiment's cumulative bias and preserve instantaneous noise."""
        return replace(self, odom_scale_error=0.01 if enabled else 0.0,
                       odom_yaw_drift_per_m=0.005 if enabled else 0.0)

    def __post_init__(self):
        if not math.isfinite(self.odom_scale_error) or self.odom_scale_error <= -1:
            raise ValueError("odom_scale_error must be finite and greater than -1")
        if not math.isfinite(self.odom_yaw_drift_per_m):
            raise ValueError("odom_yaw_drift_per_m must be finite")


@dataclass
class GraspConfig:
    # 6 cm left Cobot Magic drawer closes missing when the planar tip report was already on the
    # handle but the USD pinch still sat a few centimetres out; 8 cm matches the tip noise.
    capture_radius: float = 0.08
    handle_kp: float = 3000.0
    handle_kd: float = 120.0


FINGER_THICKNESS_M = 0.015


def _at_edge(obb, point: np.ndarray, band: float = 0.03, finger: float = FINGER_THICKNESS_M) -> bool:
    """Whether fingers closing at ``point`` close on an oriented box's edge, the wall between them:
    inside it no deeper than ``band`` (a gripper's width) from a side face -- deeper, they close on
    what lies inside it -- or outside it by no more than a finger's thickness."""
    local = np.abs(matrix_from_quat(obb.quat).T @ (np.asarray(point, float) - np.asarray(obb.center)))
    half = np.asarray(obb.size) / 2
    outside = float(np.linalg.norm(np.maximum(local - half, 0.0)))
    if outside > 0.0:
        return outside <= finger
    return float(np.min(half[:2] - local[:2])) <= band


def _under(obb, point: np.ndarray) -> bool:
    """Whether ``point`` lies over the footprint of an oriented box."""
    local = matrix_from_quat(obb.quat).T @ (np.asarray(point, float) - np.asarray(obb.center))
    return abs(local[0]) <= obb.size[0] / 2 and abs(local[1]) <= obb.size[1] / 2


def _is_pourable(ent) -> bool:
    """A free object whose root link is ``pourable``: a container carried and tipped with its contents."""
    return ent.rigid.root.value == "free" and any(a.value == "pourable" for a in ent.rigid.links[0].affordances)


@dataclass
class _RenderRequest:
    camera: str | dict
    width: int
    height: int
    fmt: str = "png"
    robot: str | None = None
    sensor: str | None = None  # with ``robot``: which of its cameras
    done: threading.Event = field(default_factory=threading.Event)
    png: bytes = b""
    error: Exception | None = None


@dataclass
class _Hold:
    """A robot control loop or client input the world clock waits for (see :meth:`WorldSim.wait_until`)."""
    step: int  # index of the world step it wakes at
    rank: int
    pulls: bool = True  # with ``freeze_idle``, a waiting hold that pulls lets the world step towards it
    woken: bool = False
    seen: float = field(default_factory=time.monotonic)  # wall time its owner last waited or woke


@dataclass
class _GripState:
    """Per-gripper ideal-grasp state; a robot has one entry per ``grasp-point`` link."""
    closed: bool = False
    aperture: float | None = None  # commanded spacing when using calibrated position control
    finger_travel: tuple = ()  # (id, closed, open) for this parallel jaw pair
    attached: str | None = None
    rel: dict | None = None
    saved_contacts: dict[int, tuple[int, int]] = field(default_factory=dict)
    handle: dict | None = None  # articulated grasp: {"entity", "link", "dof", ..., "gripper": link id}


@dataclass
class _RobotState:
    entity_id: str
    grippers: dict[str, _GripState] = field(default_factory=dict)

    def holding_any(self, entity_id: str) -> bool:
        return any(g.attached == entity_id or (g.handle is not None and g.handle["entity"] == entity_id)
                   for g in self.grippers.values())

    @property
    def attached(self) -> str | None:
        """The object the robot is holding, for a body with one gripper (the arm's own state is
        the authority for a multi-gripper body: read ``grippers[link].attached``)."""
        held = [g.attached for g in self.grippers.values() if g.attached is not None]
        return held[0] if len(held) == 1 else None


def _gripper_links(ent) -> list[str]:
    return [link.id for link in ent.rigid.links if any(a.value == "grasp-point" for a in link.affordances)]


def _finger_joints(ent, gripper_link: str) -> list[tuple[str, float, float]]:
    """Finger joints of a gripper: ``(joint id, closed target, open target)``.

    A finger is a prismatic joint whose parent is the gripper link. Its closed position is 0 when
    the range contains it (the Piper URDF has 0..0.05 and -0.05..0), so the open position is the
    range end farthest from 0."""
    out = []
    for joint in ent.rigid.joints:
        if joint.parent != gripper_link or joint.type.value != "prismatic":
            continue
        lo, hi = joint.limits.value["lo"], joint.limits.value["hi"]
        closed = 0.0 if lo <= 0.0 <= hi else (lo if abs(lo) < abs(hi) else hi)
        out.append((joint.id, closed, hi if closed == lo else lo))
    return out


if _assembly_enabled():
    FINGER_CLOSE_S = 0.25      # simulated seconds the displayed jaws take to travel
    FINGER_MIN_GAP_M = 0.002   # displayed jaws never meet closer than this
    FINGER_PROBE_M = 0.30      # how far outside a jaw the held part is looked for


    @contextlib.contextmanager
    def shown_fingers(model, data, plan: list[tuple[int, int, float]]):
        """Draw the moving display jaws instead of the fixed ones for ``update_scene`` calls inside the block.

        ``plan`` comes from :meth:`WorldSim.finger_display`: ``(display geom, fixed geom, shift along the
        gripper link's y axis)``. Only the draw group and the derived world position of non-colliding,
        massless geoms change, and both are restored on exit."""
        saved = [(d, f, int(model.geom_group[d]), int(model.geom_group[f]), data.geom_xpos[d].copy()) for d, f, _ in plan]
        try:
            for d, f, shift in plan:
                model.geom_group[d] = model.geom_group[f]
                model.geom_group[f] = HIDDEN_GROUP
                axis = data.xmat[model.geom_bodyid[f]].reshape(3, 3)[:, 1]
                data.geom_xpos[d] = data.geom_xpos[f] + shift * axis
            yield
        finally:
            for d, f, gd, gf, xpos in saved:
                model.geom_group[d], model.geom_group[f] = gd, gf
                data.geom_xpos[d] = xpos


def _robot_state(ent) -> _RobotState:
    return _RobotState(ent.id, {lid: _GripState(finger_travel=tuple(_finger_joints(ent, lid)))
                                for lid in _gripper_links(ent)})


if _assembly_enabled():
    _FASTEN_EVERY = max(1, int(__import__('os').environ.get('STEWARD_FASTEN_EVERY', '1')))


class WorldSim:
    if _assembly_enabled():
        def __init__(self, scene: dict, *, timestep: float = 0.002, speed: float = 1.0, seed: int = 0,
                     perception: PerceptionConfig | None = None, grasp: GraspConfig | None = None,
                     overview_camera: dict | None = None, freeze_idle: bool = False, appearance: str = DEFAULT_WORLD_APPEARANCE,
                     fasten: FastenConfig | None = None, support_fixture: bool | None = None, goal: dict | None = None,
                     imported_model: ImportedMjcf | None = None):
            self._imported_model = imported_model
            self._initial_scene = copy.deepcopy(scene)
            self.timestep = timestep
            self.speed = speed
            # The world stands still while no one waits for world time to pass: no robot acts and no
            # client sleeps, e.g. while the agents think.
            self.freeze_idle = freeze_idle
            self._pulling_waits = 0  # callers of wait_until without a hold, waiting for a later step
            # Steps per locked batch when the loop is behind: short batches keep robot commands within
            # 50 ms of simulated time even when the physics cannot keep up with the requested speed.
            self.max_batch = 25
            self.perception = perception or PerceptionConfig()
            # Opt-in, STEWARD_HOLE_FRAME_FIX=1: reports detected screw-hole
            # markers about the detection pose (the OBB centre) instead of the body origin. Read once here.
            self._hole_frame_fix = os.environ.get("STEWARD_HOLE_FRAME_FIX") == "1"
            self.grasp = grasp or GraspConfig()
            self.fasten = fasten if fasten is not None else FastenConfig.from_env()
            self.support_fixture = enabled_from_env() if support_fixture is None else support_fixture
            self._seed = seed
            self._overview = overview_camera
            self.appearance = appearance
            self.lock = threading.RLock()
            self._clock = threading.Condition(self.lock)
            self._lease_lock = threading.Lock()
            self._thread: threading.Thread | None = None
            self._running = False
            self.paused = False
            self.events: list[dict] = []
            self._render_requests: queue.Queue[_RenderRequest] = queue.Queue()
            self._realsegs: dict = {}  # robot id -> world.realseg.RealSegmenter, when enabled
            self._step_listeners = []
            self._load(self._initial_scene)
            self._start_goal(goal)
    else:
        def __init__(self, scene: dict, *, timestep: float = 0.002, speed: float = 1.0, seed: int = 0,
                     perception: PerceptionConfig | None = None, grasp: GraspConfig | None = None,
                     overview_camera: dict | None = None, freeze_idle: bool = False, appearance: str = DEFAULT_WORLD_APPEARANCE,
                     fasten: FastenConfig | None = None, goal: dict | None = None,
                     imported_model: ImportedMjcf | None = None):
            self._imported_model = imported_model
            self._initial_scene = copy.deepcopy(scene)
            self.timestep = timestep
            self.speed = speed
            # The world stands still while no one waits for world time to pass: no robot acts and no
            # client sleeps, e.g. while the agents think.
            self.freeze_idle = freeze_idle
            self._pulling_waits = 0  # callers of wait_until without a hold, waiting for a later step
            # Steps per locked batch when the loop is behind: short batches keep robot commands within
            # 50 ms of simulated time even when the physics cannot keep up with the requested speed.
            self.max_batch = 25
            self.perception = perception or PerceptionConfig()
            # Opt-in, STEWARD_HOLE_FRAME_FIX=1: reports detected screw-hole
            # markers about the detection pose (the OBB centre) instead of the body origin. Read once here.
            self._hole_frame_fix = os.environ.get("STEWARD_HOLE_FRAME_FIX") == "1"
            self.grasp = grasp or GraspConfig()
            self.fasten = fasten if fasten is not None else FastenConfig.from_env()
            self._seed = seed
            self._overview = overview_camera
            self.appearance = appearance
            self.lock = threading.RLock()
            self._clock = threading.Condition(self.lock)
            self._lease_lock = threading.Lock()
            self._thread: threading.Thread | None = None
            self._running = False
            self.paused = False
            self.events: list[dict] = []
            self._render_requests: queue.Queue[_RenderRequest] = queue.Queue()
            self._realsegs: dict = {}  # robot id -> world.realseg.RealSegmenter, when enabled
            self._step_listeners = []
            self._load(self._initial_scene)
            self._start_goal(goal)

    def _start_goal(self, goal: dict | None) -> None:
        self.subscribe_steps(self._step_cleaning)
        self._goal = goal
        self._kitchen_goal = ImportedKitchenGoal(goal, self) if goal and goal.get("kind") == "imported-kitchen" else None
        self._episode_goal = EpisodeGoal(goal, self) if goal and goal.get("kind") == EPISODE_CHECKS else None
        if self._episode_goal is not None:
            self.subscribe_steps(self._episode_goal.sample)

    def _step_cleaning(self) -> None:
        self.cleaning.step()

    def goal_progress(self) -> dict | None:
        """Return World-side scoring for this episode, or None when it has no goal."""
        with self.lock:
            if self._episode_goal is not None:
                return self._episode_goal.report()
            if self._kitchen_goal is not None:
                return self._kitchen_goal.report()
            return evaluate_goal(self._goal, self._entity_pose) if self._goal is not None else None

    # ------------------------------------------------------------------ setup
    def _build_scene(self, appearance: str) -> MjcfBuild:
        cameras = [self._overview or self._default_overview()]
        if self._imported_model is not None:
            return self._imported_model.build(self.template, cameras, appearance)
        return build_mjcf(self.template, timestep=self.timestep, extra_cameras=cameras,
                          appearance=appearance, fasteners=self.fasten.mode != "off")

    def world_view_build(self, appearance: str) -> MjcfBuild:
        """Build the scene for a private World State renderer. The caller holds the simulation lock."""
        build = self._build_scene(appearance)
        if _assembly_enabled():
            reserve_support_fixtures(build, self.template, self.support_fixture and self._imported_model is None)
        return build

    def _load(self, scene_dict: dict) -> None:
        self.episode = next(_EPISODES)
        self.template = SceneState.from_dict(scene_dict)
        self.build = self._build_scene(self.appearance)
        if _assembly_enabled():
            fixture_slots = reserve_support_fixtures(self.build, self.template,
                                                     self.support_fixture and self._imported_model is None)
        self.model = self.build.compile()
        self.timestep = float(self.model.opt.timestep)
        self.data = mujoco.MjData(self.model)
        self.build.apply_initial(self.model, self.data)
        self._pandaomron_drive: PandaOmronDrive | None = None
        self.robots = {e.id: _robot_state(e) for e in self.template.entities if e.role == "robot"}
        for renderer in getattr(self, "_renderers", {}).values():
            close_renderer(renderer)
        self._epoch = getattr(self, "_epoch", 0) + 1
        self.odometry_frame_id = uuid.uuid4().hex
        with self._lease_lock:
            self._holds: dict[str, _Hold] = {}
        self._renderers: dict[tuple[int, int], mujoco.Renderer] = {}
        self._index_bodies()
        self.cleaning = SurfaceCleaning(self, HIDDEN_GROUP)
        if _assembly_enabled():
            self._index_finger_display()
        self._fastening = Fastening(self)
        if _assembly_enabled():
            self._support_fixture = SupportFixture(self, fixture_slots)
        self.step_count = 0
        if _assembly_enabled():
            from .start_state import apply_start_state
            apply_start_state(self)
        self._odometry_tracks: dict[str, OdometryTrack] = {}
        self._advance_odometry()

    def _index_bodies(self) -> None:
        self._body_entity: dict[int, str] = {}
        self._body_link: dict[int, str] = {}
        for eid, names in self.build.names.items():
            for bid in entity_body_ids(self.model, names):
                self._body_entity[bid] = eid
            for link_id, body_name in names.bodies.items():
                self._body_link[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, body_name)] = link_id

    if _assembly_enabled():
        def _index_finger_display(self) -> None:
            """Observer-only display jaws (STEWARD_FINGER_VISUAL=1; empty otherwise): per gripper the
            ``(display geom, fixed geom, open local y)`` pairs and the displayed travel state."""
            self._finger_display: dict[tuple[str, str], dict] = {}
            for rid, rs in self.robots.items():
                for link_id in rs.grippers:
                    body_name = self.build.names[rid].bodies[link_id]
                    bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, body_name)
                    pairs = []
                    for gid in range(self.model.ngeom):
                        if int(self.model.geom_bodyid[gid]) != bid:
                            continue
                        name = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM, gid) or ""
                        prefix = f"{body_name}::{FINGER_DISPLAY_TAG}"
                        if not name.startswith(prefix):
                            continue
                        fixed = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, f"{body_name}::v{name[len(prefix):]}")
                        if fixed >= 0:
                            pairs.append((gid, fixed, float(self.model.geom_pos[fixed][1])))
                    if not pairs:
                        continue
                    inner = [abs(y) - float(self.model.geom_size[f][1]) for _, f, y in pairs]
                    self._finger_display[(rid, link_id)] = {
                        "pairs": pairs, "bid": bid, "half_opening": min(inner),
                        "t": -math.inf, "from": 0.0, "to": 0.0}

        def _finger_display_now(self, state: dict) -> float:
            """Displayed inward travel per jaw (m) at the current world time."""
            frac = min(max((self.time - state["t"]) / FINGER_CLOSE_S, 0.0), 1.0)
            return state["from"] + (state["to"] - state["from"]) * frac

        def _finger_display_set(self, rs: _RobotState, gripper_link: str, closed: bool) -> None:
            """Aim the display jaws: open, or closed onto whatever lies between them (display only;
            reads the physics state, never writes it)."""
            state = self._finger_display.get((rs.entity_id, gripper_link))
            if state is None:
                return
            travel = 0.0
            if closed:
                half = state["half_opening"]
                travel = half - FINGER_MIN_GAP_M / 2
                rot = self.data.xmat[state["bid"]].reshape(3, 3)
                origin = self.data.xpos[state["bid"]]
                geomid = np.array([-1], dtype=np.int32)
                held = rs.grippers[gripper_link].attached
                carried = self._fastening.component(held) if held is not None else ()
                for side in (1.0, -1.0):
                    for x in (-0.005, 0.0, 0.005):
                        for z in (0.0, 0.003):
                            start = origin + rot @ np.array([x, side * half, z])
                            inward = -side * rot[:, 1]
                            # A held part that reaches past the jaw (wider than the opening): the jaw stays put.
                            far = mujoco.mj_ray(self.model, self.data, start - FINGER_PROBE_M * inward, inward,
                                                _COLLISION_GROUPS, 1, -1, geomid)
                            if 0.0 <= far < FINGER_PROBE_M and self._body_entity.get(int(self.model.geom_bodyid[geomid[0]])) in carried:
                                travel = 0.0
                                continue
                            hit = mujoco.mj_ray(self.model, self.data, start, inward, _COLLISION_GROUPS, 1, -1, geomid)
                            if 0.0 <= hit < travel:
                                travel = float(hit)
            state["from"], state["to"], state["t"] = self._finger_display_now(state), max(travel, 0.0), self.time

        def finger_display(self) -> list[tuple[int, int, float]]:
            """What :func:`shown_fingers` needs to draw the display jaws where they are now."""
            plan = []
            for state in self._finger_display.values():
                travel = self._finger_display_now(state)
                plan += [(d, f, -math.copysign(travel, y)) for d, f, y in state["pairs"]]
            return plan

    def _default_overview(self) -> dict:
        span = 6.0
        for ent in self.template.entities:
            if ent.category.value == "building":
                xs = [abs(j.origin.value["p"][0]) for j in ent.rigid.joints]
                ys = [abs(j.origin.value["p"][1]) for j in ent.rigid.joints]
                span = max(max(xs, default=3) * 2, max(ys, default=3) * 2)
        return {"name": "overview", "pos": [0.0, -span * 0.42, span * 1.05], "target": [0.0, 0.15, 0.0], "fovy": 60}

    def reset(self) -> None:
        with self.lock:
            self._load(copy.deepcopy(self._initial_scene))
            self.events = [{"t": 0.0, "type": "episode/reset"}]
            if self._episode_goal is not None:
                self._episode_goal.reset()
            if self._kitchen_goal is not None:
                self._kitchen_goal.reset()

    # ------------------------------------------------------------- live edits
    def placement_pose(self, spec: dict, current: dict | None = None) -> dict:
        """Root pose for a placement: ``at`` {x, y, yaw?, z?} on the floor, or ``on`` a support
        entity with ``offset`` [dx, dy] in the support frame. Templates put the root at the bottom
        centre, so the pose z is the floor (0) or the support top. Yaw defaults to the current yaw."""
        yaw = spec.get("yaw")
        if yaw is None:
            yaw = yaw_from_quat(current["q"]) if current is not None else 0.0
        if "on" in spec:
            support = self.template.find(spec["on"])
            if support is None:
                raise EditError(f"unknown support {spec['on']!r}")
            if support.role in ("robot", "actor"):
                raise EditError(f"{support.id} is not a support surface")
            obb = self.entity_obb(support.id)
            dx, dy = (spec.get("offset") or [0.0, 0.0])[:2]
            sp = self._entity_pose(support.id)
            local = pose_compose(sp, {"p": [float(dx), float(dy), 0.0], "q": [1, 0, 0, 0]})
            return {"p": [local["p"][0], local["p"][1], obb.center[2] + obb.size[2] / 2 + 0.002], "q": quat_from_yaw(float(yaw))}
        if "at" in spec:
            at = spec["at"]
            return {"p": [float(at["x"]), float(at["y"]), float(at.get("z", 0.0))], "q": quat_from_yaw(float(yaw))}
        raise EditError("a placement needs 'at' or 'on'")

    def _entity_pose(self, entity_id: str) -> dict:
        ent = self.template.entity(entity_id)
        if self._imported_model is not None or ent.rigid.root.value == "free":
            bid = self._root_body(entity_id)
            return {"p": self.data.xpos[bid].tolist(), "q": quat_normalize(self.data.xquat[bid].tolist())}
        if ent.rigid.root.value == "planar":
            x, y, yaw = (self._joint_q(j) for j in self.build.names[entity_id].root_joints)
            return {"p": [x, y, ent.pose.value["p"][2]], "q": quat_from_yaw(yaw)}
        return copy.deepcopy(ent.pose.value)

    def _editable(self, entity_id: str) -> object:
        if self._imported_model is not None:
            raise EditError("Installed RoboCasa365 scenes cannot be edited")
        ent = self.template.find(entity_id)
        if ent is None:
            raise EditError(f"unknown entity {entity_id!r}")
        if ent.role in ("robot", "environment"):
            raise EditError(f"{entity_id} is a {ent.role} and cannot be edited")
        for rs in self.robots.values():
            if any(rs.holding_any(eid) for eid in self._fastening.component(entity_id)):
                raise EditError(f"{entity_id} is held by {rs.entity_id}")
        return ent

    def _penetrations(self, entity_ids: set[str], tolerance: float = 0.01) -> list[str]:
        out = []
        for c in range(self.data.ncon):
            con = self.data.contact[c]
            e1 = self._body_entity.get(int(self.model.geom_bodyid[con.geom1]))
            e2 = self._body_entity.get(int(self.model.geom_bodyid[con.geom2]))
            if e1 == e2 or (e1 not in entity_ids and e2 not in entity_ids) or con.dist >= -tolerance:
                continue
            out.append(f"{e1} and {e2} would interpenetrate by {-con.dist:.3f} m")
        return out

    def _set_root_pose(self, ent, target: dict) -> None:
        if ent.rigid.root.value == "free":
            jid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, self.build.names[ent.id].root_joints[0])
            qadr, dadr = self.model.jnt_qposadr[jid], self.model.jnt_dofadr[jid]
            self.data.qpos[qadr : qadr + 3] = target["p"]
            self.data.qpos[qadr + 3 : qadr + 7] = target["q"]
            self.data.qvel[dadr : dadr + 6] = 0.0
        else:
            bid = self._root_body(ent.id)
            self.model.body_pos[bid] = target["p"]
            self.model.body_quat[bid] = target["q"]
        ent.pose = exact({"p": [float(v) for v in target["p"]], "q": quat_normalize(list(target["q"]))})

    def edit_move(self, entity_id: str, placement: dict) -> dict:
        """Move an object or a piece of furniture; objects resting on moved furniture move with it."""
        if _assembly_enabled():
            with self.lock:
                ent = self._editable(entity_id)
                before = self._entity_pose(entity_id)
                target = self.placement_pose(placement, before)
                if placement.get("on") == entity_id:
                    raise EditError("an entity cannot be placed on itself")
                delta = pose_compose(target, pose_inverse(before))
                carried = [r.a["entity"] for r in self._relations()
                           if r.type == "supported-by" and r.b["entity"] == entity_id and r.a["entity"] != entity_id]
                carried = [c for c in carried if self.template.entity(c).rigid.root.value == "free"
                           and all(not rs.holding_any(c) for rs in self.robots.values())]
                if self._fastening.welds:
                    carried = sorted({member for cid in [entity_id, *carried]
                                      for member in self._fastening.component(cid)} - {entity_id})
                    for cid in carried:
                        self._editable(cid)
                saved = {eid: self._entity_pose(eid) for eid in [entity_id, *carried]}
                self._set_root_pose(ent, target)
                for cid in carried:
                    self._set_root_pose(self.template.entity(cid), pose_compose(delta, saved[cid]))
                mujoco.mj_forward(self.model, self.data)
                problems = self._penetrations(set(saved) if self._fastening.welds else {entity_id})
                if problems:
                    for eid, pose in saved.items():
                        self._set_root_pose(self.template.entity(eid), pose)
                    mujoco.mj_forward(self.model, self.data)
                    raise EditError("; ".join(problems[:3]))
                # Explicit world edits supersede the fixture; failed edits leave it intact.
                for eid in saved:
                    self._support_fixture.detach(eid)
                self.events.append({"t": self.time, "type": "world/edit", "action": "move", "entity": entity_id,
                                    "carried": carried, "plausibility": "god-mode"})
                return {"ok": True, "action": "move", "entity": entity_id, "pose": target, "carried": carried}
        else:
            with self.lock:
                ent = self._editable(entity_id)
                before = self._entity_pose(entity_id)
                target = self.placement_pose(placement, before)
                if placement.get("on") == entity_id:
                    raise EditError("an entity cannot be placed on itself")
                delta = pose_compose(target, pose_inverse(before))
                carried = [r.a["entity"] for r in self._relations()
                           if r.type == "supported-by" and r.b["entity"] == entity_id and r.a["entity"] != entity_id]
                carried = [c for c in carried if self.template.entity(c).rigid.root.value == "free"
                           and all(not rs.holding_any(c) for rs in self.robots.values())]
                if self._fastening.welds:
                    carried = sorted({member for cid in [entity_id, *carried]
                                      for member in self._fastening.component(cid)} - {entity_id})
                    for cid in carried:
                        self._editable(cid)
                saved = {eid: self._entity_pose(eid) for eid in [entity_id, *carried]}
                self._set_root_pose(ent, target)
                for cid in carried:
                    self._set_root_pose(self.template.entity(cid), pose_compose(delta, saved[cid]))
                mujoco.mj_forward(self.model, self.data)
                problems = self._penetrations(set(saved) if self._fastening.welds else {entity_id})
                if problems:
                    for eid, pose in saved.items():
                        self._set_root_pose(self.template.entity(eid), pose)
                    mujoco.mj_forward(self.model, self.data)
                    raise EditError("; ".join(problems[:3]))
                self.events.append({"t": self.time, "type": "world/edit", "action": "move", "entity": entity_id,
                                    "carried": carried, "plausibility": "god-mode"})
                return {"ok": True, "action": "move", "entity": entity_id, "pose": target, "carried": carried}

    def edit_spawn(self, entity_id: str, template: dict, placement: dict, asset: dict | None = None) -> dict:
        """Add a new entity from an asset template; rebuilds the model and keeps the running state."""
        from steward.assets.library import instantiate

        with self.lock:
            if self.template.find(entity_id) is not None:
                raise EditError(f"entity id {entity_id!r} is already used")
            if not entity_id.startswith("w:"):
                raise EditError("world entity ids start with 'w:'")
            ent = instantiate(template, entity_id, self.placement_pose(placement), asset=asset)
            if ent.role in ("robot", "environment"):
                raise EditError("robots and buildings cannot be added while an episode runs")
            previous = SceneState.from_dict(self.world_state())
            scene = copy.deepcopy(previous)
            scene.entities.append(ent)
            self._rebuild(scene)
            problems = self._penetrations({entity_id})
            if problems:
                self._rebuild(previous)
                raise EditError("; ".join(problems[:3]))
            self.events.append({"t": self.time, "type": "world/edit", "action": "spawn", "entity": entity_id,
                                "asset": (asset or {}).get("id"), "plausibility": "god-mode"})
            return {"ok": True, "action": "spawn", "entity": entity_id, "pose": ent.pose.value}

    def edit_remove(self, entity_id: str) -> dict:
        """Remove an entity; objects resting on it fall. Rebuilds the model and keeps the running state."""
        with self.lock:
            self._editable(entity_id)
            scene = SceneState.from_dict(self.world_state())
            scene.entities = [e for e in scene.entities if e.id != entity_id]
            scene.relations = [r for r in scene.relations if entity_id not in (r.a.get("entity"), r.b.get("entity"))]
            self._rebuild(scene)
            self.events.append({"t": self.time, "type": "world/edit", "action": "remove", "entity": entity_id,
                                "plausibility": "god-mode"})
            return {"ok": True, "action": "remove", "entity": entity_id}

    def _rebuild(self, scene: SceneState) -> None:
        """Recompile the model for a changed entity set, carrying over joint states, actuator
        targets, time and robot grasps by name. Must run on the main thread (renderers)."""
        old_model, old_data = self.model, self.data
        joints, ctrl = {}, {}
        for j in range(old_model.njnt):
            name = mujoco.mj_id2name(old_model, mujoco.mjtObj.mjOBJ_JOINT, j)
            nq, nv = _JOINT_WIDTH[int(old_model.jnt_type[j])]
            qa, da = old_model.jnt_qposadr[j], old_model.jnt_dofadr[j]
            joints[name] = (old_data.qpos[qa : qa + nq].copy(), old_data.qvel[da : da + nv].copy())
        for a in range(old_model.nu):
            ctrl[mujoco.mj_id2name(old_model, mujoco.mjtObj.mjOBJ_ACTUATOR, a)] = float(old_data.ctrl[a])
        sim_time = float(old_data.time)
        robots = self.robots
        for renderer in self._renderers.values():
            close_renderer(renderer)
        self._renderers = {}
        self.template = scene
        self.build = build_mjcf(scene, timestep=self.timestep, extra_cameras=[self._overview or self._default_overview()],
                                appearance=self.appearance, fasteners=self.fasten.mode != "off")
        if _assembly_enabled():
            fixture_slots = reserve_support_fixtures(self.build, scene, self.support_fixture)
        self.model = self.build.compile()
        self.data = mujoco.MjData(self.model)
        self.build.apply_initial(self.model, self.data)
        for j in range(self.model.njnt):
            name = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_JOINT, j)
            if name in joints:
                qpos, qvel = joints[name]
                qa, da = self.model.jnt_qposadr[j], self.model.jnt_dofadr[j]
                self.data.qpos[qa : qa + len(qpos)] = qpos
                self.data.qvel[da : da + len(qvel)] = qvel
        for a in range(self.model.nu):
            name = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, a)
            if name in ctrl:
                self.data.ctrl[a] = ctrl[name]
        self.data.time = sim_time
        self._index_bodies()
        self.cleaning.rebind()
        if _assembly_enabled():
            self._index_finger_display()
        self._fastening = Fastening(self)
        if _assembly_enabled():
            self._support_fixture = SupportFixture(self, fixture_slots, self._support_fixture)
        self.robots = {e.id: robots.get(e.id, _robot_state(e)) for e in scene.entities if e.role == "robot"}
        for rs in self.robots.values():
            for g in rs.grippers.values():
                g.saved_contacts = {}
                g.handle = None
                if g.attached is not None and scene.find(g.attached) is None:
                    g.attached, g.rel = None, None
                if g.attached is not None:
                    self._suspend_contacts(rs, g)
        self._epoch += 1
        mujoco.mj_forward(self.model, self.data)
        self._odometry_tracks = {r: track for r, track in self._odometry_tracks.items() if r in self.robots}
        self._advance_odometry()

    # --------------------------------------------------------------- stepping
    @property
    def time(self) -> float:
        return float(self.data.time)

    def step(self, n: int = 1) -> None:
        if _assembly_enabled():
            with self.lock:
                for _ in range(n):
                    self._drive_handles()
                    self._physics_step()
                    self._follow_attached()
                    checked = bool(self._fastening.slots) and self.step_count % _FASTEN_EVERY == 0
                    if checked:
                        # mj_step leaves position caches at the previous integration point.
                        mujoco.mj_forward(self.model, self.data)
                        self._fastening.update()
                    if self._support_fixture.pending:
                        if not checked:
                            mujoco.mj_forward(self.model, self.data)
                        self._support_fixture.update()
                    self.step_count += 1
                    for listener in tuple(self._step_listeners):
                        listener()
        else:
            with self.lock:
                for _ in range(n):
                    self._drive_handles()
                    self._physics_step()
                    self._follow_attached()
                    if self._fastening.slots:
                        # mj_step leaves position caches at the previous integration point.
                        mujoco.mj_forward(self.model, self.data)
                        self._fastening.update()
                    if self.perception.odom_scale_error or self.perception.odom_yaw_drift_per_m:
                        self._advance_odometry()
                    self.step_count += 1
                    for listener in tuple(self._step_listeners):
                        listener()

    def _physics_step(self) -> None:
        if self._pandaomron_drive is None:
            mujoco.mj_step(self.model, self.data)
        else:
            self._pandaomron_drive.step()

    def step_pandaomron(self, action: Sequence[float] | np.ndarray) -> list[float]:
        """Apply one native 12-value S0 action and return the next 14-value observation.

        The action order is end-effector position delta, rotation delta, gripper, base motion,
        torso increment and control mode. Each call advances 50 ms of simulated time.
        """
        return self._step_pandaomron(action)

    def _step_pandaomron(self, action: Sequence[float] | np.ndarray, *, base_only: bool = False) -> list[float]:
        with self.lock:
            if self._imported_model is None:
                raise ValueError("PandaOmron S0 requires an installed RoboCasa365 scene")
            if self.paused or not self.freeze_idle:
                raise RuntimeError("PandaOmron S0 requires a resumed, freeze-idle world")
            drive = self._pandaomron_drive
            if drive is None:
                initial = self._imported_model.initial
                drive = PandaOmronDrive(
                    self.model, self.data, initial.get("arm_rest_qpos"), initial.get("arm_initial_goal"),
                )
            drive.queue(action, base_only=base_only)
            self._pandaomron_drive = drive
            self.step(round(PANDAOMRON_ACTION_DT / self.timestep))
            # Refresh the Cartesian observation at the final integration point.
            mujoco.mj_forward(self.model, self.data)
            if self._kitchen_goal is not None:
                self._kitchen_goal.sample()
            return policy_state(self.data)

    def _pandaomron_base_command(self, cmd: dict) -> dict:
        """Track a map-frame base setpoint for one S0 interval."""
        if not isinstance(cmd, dict) or set(cmd) - {"base", "episode", "stamp"} or "base" not in cmd:
            raise ValueError("Native Robot Port supports base targets; use WorldSim.step_pandaomron for full control")
        target = np.asarray(cmd["base"], dtype=float)
        if target.shape != (3,) or not np.isfinite(target).all():
            raise ValueError("base requires finite [x, y, yaw]")
        with self.lock:
            if cmd.get("episode", self.episode) != self.episode or cmd.get("stamp", self.time) != self.time:
                raise RuntimeError("Navigation observation is stale; predict again")
            state = policy_state(self.data)
            x, y, yaw = state[8], state[9], state[13]
            dx, dy = target[:2] - [x, y]
            distance = math.hypot(dx, dy)
            # Small velocity commands do not reliably overcome the simulated wheel friction.
            scale = np.clip(4.0 * distance, 0.32, 0.55) / distance if distance >= 0.023 else 0.0
            error = math.remainder(target[2] - yaw, math.tau)
            turn = math.copysign(float(np.clip(3.0 * abs(error), 0.18, 0.6)), error) if abs(error) >= 0.03 else 0.0
            c, s = math.cos(yaw), math.sin(yaw)
            action = np.zeros(12)
            action[7:10] = (scale * (c * dx + s * dy), scale * (-s * dx + c * dy), turn)
            action[11] = 1.0
            measured = self._step_pandaomron(action, base_only=True)
            # Each command drives one interval. The next physics step starts with a stopped setpoint.
            self._pandaomron_drive.base.fill(0.0)
            return {"ok": True, "t": self.time, "episode": self.episode,
                    "odometry": {"x": measured[8], "y": measured[9], "yaw": measured[13]}}

    def subscribe_steps(self, listener):
        """Subscribe a nonblocking recorder callback under the physics lock; return its disposer."""
        with self.lock:
            self._step_listeners.append(listener)
        def dispose():
            with self.lock:
                if listener in self._step_listeners:
                    self._step_listeners.remove(listener)
        return dispose

    def _advance_odometry(self) -> None:
        """Accumulate calibration error once per physical step; episode loads reset the tracks."""
        for robot in self.robots:
            roots = self.build.names[robot].root_joints
            pose = tuple(self._joint_q(j) for j in roots) if roots else (0.0, 0.0, 0.0)
            track = self._odometry_tracks.get(robot)
            if track is None:
                self._odometry_tracks[robot] = OdometryTrack(pose, pose)
            else:
                track.advance(pose, self.perception.odom_scale_error, self.perception.odom_yaw_drift_per_m)

    def odometry(self, robot_id: str) -> dict:
        """Read the same deterministic body sensor channel used by normal perception."""
        with self.lock:
            names = self.build.names[robot_id]
            roots = names.root_joints
            if self._imported_model is not None:
                measured = policy_state(self.data)
                x, y, yaw = measured[8], measured[9], measured[13]
            else:
                x, y, yaw = tuple(self._joint_q(j) for j in roots) if roots else (0.0, 0.0, 0.0)
            if self.perception.odom_scale_error or self.perception.odom_yaw_drift_per_m:
                x, y, yaw = self._odometry_tracks[robot_id].pose
            p, rng = self.perception, self._sensor_rng(robot_id, "body")
            return {"x": x + rng.normal(0, p.odom_pos_sigma), "y": y + rng.normal(0, p.odom_pos_sigma),
                    "yaw": yaw + rng.normal(0, p.odom_yaw_sigma),
                    "sigma": {"pos": p.odom_pos_sigma, "yaw": p.odom_yaw_sigma}}

    def step_seconds(self, seconds: float) -> None:
        self.step(max(1, int(round(seconds / self.timestep))))

    def start(self) -> None:
        if self._thread is not None:
            return
        self._running = True
        self._thread = threading.Thread(target=self._loop, name="wsim", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._running = False
        for segmenter in self._realsegs.values():
            segmenter.stop()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None
        with self.lock:
            for r in self._renderers.values():
                close_renderer(r)
            self._renderers.clear()

    def _loop(self) -> None:
        """Pace simulation time against wall time. The anchor is re-taken after a pause, a speed
        change or a reset, so none of them makes the simulation jump forward. The world never steps
        past the earliest wake-up time of a hold, nor at all while a woken hold runs (:meth:`wait_until`)."""
        wall0, sim0, speed0, epoch0 = time.perf_counter(), self.time, self.speed, self._epoch
        while self._running:
            with self._clock:
                now, epoch = self.time, self._epoch
                idle = self.freeze_idle and not self._pulled()
                if self.paused or idle or self.speed != speed0 or epoch != epoch0:
                    wall0, sim0, speed0, epoch0 = time.perf_counter(), now, self.speed, epoch
                n = min(self.max_batch, self._hold_limit() - self._step_now())
                if speed0 != math.inf:
                    n = min(n, self._step_index(sim0 + (time.perf_counter() - wall0) * speed0) - self._step_now())
                if self.paused or idle or n <= 0:
                    self._clock.wait(0.01 if self.paused else 0.001)
                    continue
                self.step(n)
                self._clock.notify_all()
            # Python locks are not fair: running flat out, this thread would take the lock straight
            # back and starve requests that need it (a robot registering its first hold, or the
            # main thread serving a queued render request on Windows).
            time.sleep(0.001)

    # ------------------------------------------------------------------ clock
    def wait_until(self, t: float | None = None, hold: str | None = None, timeout: float | None = None,
                   rank: int = 0, seconds: float = 0.0, pulls: bool = True) -> float:
        """Block until the world reaches ``t`` (``None``: ``seconds`` from now); return the simulated time
        then. A ``t`` already passed means now.

        With ``hold``, the caller is a robot control loop or a client input. The world does not step
        past ``t`` before the caller wakes, and not at all while a woken caller runs, until it waits
        again or calls :meth:`release`. Callers wake one at a time in the order of ``(step, rank, hold)``,
        where ``step`` is the first world step at or after ``t``, so what happens depends neither on
        ``speed`` nor on thread timing nor on how ``t`` was rounded. With ``freeze_idle``, the world
        steps only while a caller that ``pulls`` waits; one that does not (perception) only stops it. A hold whose owner is neither
        waiting nor woken for ``HOLD_LEASE_S`` wall seconds is ignored.

        A reset, a stop or a :meth:`release` of the hold ends the wait early. ``timeout`` wall seconds
        without waking raise :class:`TimeoutError`; a hold then stays registered, so ``timeout=0``
        registers it without waiting. Without the clock thread (:meth:`start`) the call steps the
        world itself."""
        end = None if timeout is None else time.monotonic() + timeout
        with self._clock:
            epoch = self._epoch
            step = max(self._step_now(), self._step_index(self.time + seconds if t is None else t))
            if self._thread is None and step > self._step_now():
                self.step(step - self._step_now())
            if hold is not None:
                with self._lease_lock:
                    self._holds[hold] = _Hold(step, rank, pulls)
                self._clock.notify_all()
            pulling = hold is None and pulls and step > self._step_now()
            self._pulling_waits += pulling
            try:
                self._wait_due(step, hold, epoch, end)
            finally:
                self._pulling_waits -= pulling
            if hold is not None and self._epoch == epoch and hold in self._holds:
                with self._lease_lock:
                    self._holds[hold] = _Hold(step, rank, pulls, woken=True)
            return self.time

    def _wait_due(self, step: int, hold: str | None, epoch: int, end: float | None) -> None:
        while (self._running and self._epoch == epoch and (hold is None or hold in self._holds)
               and not self._due(step, hold)):
            left = None if end is None else end - time.monotonic()
            if left is not None and left <= 0:
                raise TimeoutError(f"the world clock did not let {hold or 'the caller'} wake at step {step}")
            if hold is not None:
                self.renew(hold)
            self._clock.wait(0.05 if left is None else min(0.05, left))

    def renew(self, hold: str) -> None:
        """Refresh an existing lease even while a camera render owns the simulation lock."""
        with self._lease_lock:
            if hold in self._holds:
                self._holds[hold].seen = time.monotonic()

    def release(self, hold: str) -> None:
        """End ``hold``: the world no longer waits for its owner."""
        with self._clock:
            with self._lease_lock:
                self._holds.pop(hold, None)
            self._clock.notify_all()

    def _step_index(self, t: float) -> int:
        """Index of the first world step at or after time ``t``; a time within a millionth of a step
        of a step counts as on it."""
        return math.ceil(t / self.timestep - 1e-6)

    def _step_now(self) -> int:
        return round(self.time / self.timestep)

    def _live_holds(self) -> dict[str, _Hold]:
        with self._lease_lock:
            now = time.monotonic()
            return {name: h for name, h in self._holds.items() if now - h.seen < HOLD_LEASE_S}

    def _due(self, step: int, hold: str | None) -> bool:
        """True when the caller of :meth:`wait_until` may wake: ``step`` is reached and, for a hold, no
        other hold runs and none waits ahead of it."""
        if self._step_now() < step:
            return False
        if hold is None:
            return True
        live = self._live_holds()
        if any(h.woken for name, h in live.items() if name != hold):
            return False
        mine = self._holds[hold]
        ahead = [(h.step, h.rank, name) for name, h in live.items() if not h.woken]
        # A hold can be the only waiter and still be outside ``live`` for this check (its lease
        # was refreshed by the wait loop after). Nothing ahead of it means it may wake.
        if not ahead:
            return True
        return min(ahead) >= (mine.step, mine.rank, hold)

    def _pulled(self) -> bool:
        """True when a caller waits for world time to pass (see ``freeze_idle``)."""
        return self._pulling_waits > 0 or any(h.pulls and not h.woken for h in self._live_holds().values())

    def _hold_limit(self) -> int | float:
        """Step the world may advance to: the current one while a hold runs, else the earliest step a
        hold waits for (``math.inf`` when none does)."""
        live = self._live_holds().values()
        if any(h.woken for h in live):
            return self._step_now()
        return min((h.step for h in live), default=math.inf)

    # --------------------------------------------------------------- commands
    def command(self, robot_id: str, cmd: dict) -> dict:
        """Apply a robot actuator command: base [x, y, yaw], lift, reach, wrist_yaw, wrist_roll,
        gripper "open"/"close", or generic ``joints`` {joint id: target} for any actuated joint of
        any embodiment, and ``gripper`` {grasp-point link id: "open"/"close"} for multi-gripper robots."""
        if self._imported_model is not None:
            with self.lock:
                self._robot(robot_id)
                return self._pandaomron_base_command(cmd)
        with self.lock:
            rs = self._robot(robot_id)
            names = self.build.names[robot_id]
            if "base" in cmd:
                for key, value in zip(("root_x", "root_y", "root_yaw"), cmd["base"], strict=True):
                    self._set_ctrl(names.actuators[key], value)
            for joint in ("lift", "reach", "wrist_yaw", "wrist_roll"):
                if joint in cmd:
                    self._set_ctrl(names.actuators[joint], cmd[joint])
            for name, value in (cmd.get("joints") or {}).items():
                if name not in names.actuators:
                    raise KeyError(f"robot {robot_id!r} has no actuated joint {name!r}")
                self._set_ctrl(names.actuators[name], float(value))
            if "gripper" in cmd:
                grip = cmd["gripper"]
                wanted = grip if isinstance(grip, dict) else {self._sole_gripper(rs): grip}
                for link, mode in wanted.items():
                    self._grip(rs, link, mode)
            for link, spacing in cmd.get("aperture", {}).items():
                maximum = self.gripper_apertures(robot_id).get(link)
                if (maximum is None or type(spacing) not in (int, float)
                        or not 0 <= spacing <= maximum):
                    raise ValueError(f"Invalid aperture for {link}: {spacing}")
                self._grip(rs, link, "close" if spacing == 0 else "open")
                rs.grippers[link].aperture = spacing
                for joint, closed, opened in rs.grippers[link].finger_travel:
                    self._set_ctrl(names.actuators[joint], closed + (opened - closed) * spacing / maximum)
            return {"ok": True, "t": self.time}

    def gripper_apertures(self, robot_id: str) -> dict:
        """Full spacing in metres for parallel fingers with two independent position actuators."""
        with self.lock:
            names = self.build.names[robot_id]
            out = {}
            for link, hand in self._robot(robot_id).grippers.items():
                fingers = hand.finger_travel
                if len(fingers) == 2 and all(j in names.actuators and a != b for j, a, b in fingers):
                    out[link] = sum(abs(b - a) for _, a, b in fingers)
            return out

    def _grip(self, rs, link, mode):
        g = rs.grippers[link]
        closed = mode == "close"
        if mode not in ("open", "close"):
            raise ValueError(f"Unknown gripper mode {mode!r}")
        if closed == g.closed and g.aperture is None:
            return
        changed = closed != g.closed
        g.closed, g.aperture = closed, None
        self._set_fingers(rs, link, closed=closed)
        if changed:
            if closed:
                self._try_attach(rs, g, link)
            else:
                self._release(rs, g)
            if _assembly_enabled():
                self._finger_display_set(rs, link, closed=closed)

    @staticmethod
    def _sole_gripper(rs: _RobotState) -> str:
        if len(rs.grippers) != 1:
            raise KeyError(f"robot {rs.entity_id!r} has grippers {sorted(rs.grippers)}; address one by link id")
        return next(iter(rs.grippers))

    def _set_fingers(self, rs: _RobotState, gripper_link: str, closed: bool) -> None:
        """Drive a gripper's finger joints to their closed or open target (no-op without fingers)."""
        ent = self.template.entity(rs.entity_id)
        names = self.build.names[rs.entity_id]
        for joint_id, shut, open_ in _finger_joints(ent, gripper_link):
            actuator = names.actuators.get(joint_id)
            if actuator is not None:
                self._set_ctrl(actuator, shut if closed else open_)

    def _set_ctrl(self, actuator: str, value: float) -> None:
        aid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, actuator)
        lo, hi = self.model.actuator_ctrlrange[aid]
        if self.model.actuator_ctrllimited[aid]:
            value = min(max(value, lo), hi)
        self.data.ctrl[aid] = value

    def _robot(self, robot_id: str) -> _RobotState:
        if robot_id not in self.robots:
            raise KeyError(f"unknown robot {robot_id!r}")
        return self.robots[robot_id]

    def gripper_pose(self, robot_id: str, gripper_link: str | None = None) -> dict:
        rs = self._robot(robot_id)
        if gripper_link is None:
            gripper_link = self._sole_gripper(rs)
        bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY,
                                self.build.names[robot_id].bodies[gripper_link])
        return {"p": self.data.xpos[bid].tolist(), "q": self.data.xquat[bid].tolist()}

    def grasp_point(self, robot_id: str, gripper_link: str | None = None) -> dict:
        """Where a gripper actually pinches: its link pose offset by a declared ``tcp-offset``.

        A visual-only gripper (the mobile kitchen robot) declares none, so the pinch point is the
        link origin; a real parallel gripper's fingers sit ahead of the wrist link."""
        rs = self._robot(robot_id)
        if gripper_link is None:
            gripper_link = self._sole_gripper(rs)
        pose = self.gripper_pose(robot_id, gripper_link)
        ent = self.template.entity(robot_id)
        link = ent.rigid.link(gripper_link)
        for affordance in getattr(link, "affordances", []) or []:
            value = affordance.value
            if isinstance(value, dict) and "tcp-offset" in value:
                return pose_compose(pose, value["tcp-offset"])
        return pose

    def _try_attach(self, rs: _RobotState, g: _GripState, gripper_link: str) -> None:
        """Ideal grasp: attach the nearest free object within capture range of the pinch point (inside
        it, or that close to its box: a large object is taken by its edge) that has nothing resting on or
        in it (the top of a stack) or is the rim of a pourable container (carried with what lies in it), or else
        grasp the nearest drawer handle."""
        grip = np.asarray(self.grasp_point(rs.entity_id, gripper_link)["p"])
        relations = [r for r in self._relations() if r.type == "supported-by"
                     and r.a["entity"] not in self._fastening.component(r.b["entity"])]
        if os.environ.get("STEWARD_MUTUAL_SUPPORT_FIX") == "1":
            # Of two entities 'supporting' each other (posts in
            # holes), only the higher one rests on the other.
            pairs = {(r.a["entity"], r.b["entity"]) for r in relations}

            def _cz(eid: str) -> float:
                return float(self.entity_obb(eid).center[2])

            relations = [r for r in relations if (r.b["entity"], r.a["entity"]) not in pairs
                         or _cz(r.a["entity"]) >= _cz(r.b["entity"])]
        supporting = {r.b["entity"] for r in relations if self.template.entity(r.a["entity"]).rigid.root.value == "free"}
        container = {r.a["entity"]: r.b["entity"] for r in relations}
        candidates = []
        for ent in self.template.entities:
            if ent.role != "object" or ent.rigid.root.value != "free":
                continue
            if ent.id in supporting and not (_is_pourable(ent) and not self._covered(ent.id)):
                continue
            if any(other.holding_any(eid) for eid in self._fastening.component(ent.id) for other in self.robots.values()):
                continue
            obb = entity_obb(self.model, self.data, self.build.names[ent.id])
            holder = container.get(ent.id)
            if holder is not None and _is_pourable(self.template.entity(holder)) and self._covered(holder):
                box = self.entity_obb(holder)
                if obb.center[2] - obb.size[2] / 2 < box.center[2] + box.size[2] / 2 - 0.01:
                    continue  # inside a closed box: the fingers meet its lid
            d = float(np.linalg.norm(np.asarray(obb.center) - grip))
            pourable = _is_pourable(ent)
            # A hollow container's bounding-box centre is empty space. Its rim is graspable;
            # proximity to that centre must not outrank an object inside the container.
            centred = not pourable and d <= self.grasp.capture_radius
            if not centred and not _at_edge(obb, grip):
                continue
            candidates.append((ent.id, obb, d, centred, pourable))
        # Fingers closing on an object's middle take it before the rim of another they are near
        # (a piece in its box, not the box), but straddling the wall of a pourable container they
        # take the wall, not what lies inside it against the wall nor an object beside it they are
        # not over (a piece smaller than the capture radius by the wall); closing from above, the
        # gripper meets the topmost object under it first (a lid before the pieces in the box);
        # elsewhere the nearest one.
        walls = {ent_id for ent_id, _, _, _, wall in candidates if wall}
        piper = self.perception.mode == "ideal" and self.template.entity(rs.entity_id).category.value in (
            "cobot-magic", "agilex-usd")
        best, best_rank, best_d = None, None, None
        for ent_id, obb, d, centred, _ in candidates:
            over = _under(obb, grip)
            top = obb.center[2] + obb.size[2] / 2 if over else -math.inf
            # A piece can be within the capture radius while the fingers straddle the rim.
            # The Piper jaws must also overlap the piece and reach its top to lift it.
            if container.get(ent_id) in walls and (not centred or (piper and grip[2] > top + FINGER_THICKNESS_M)):
                continue
            rank = (centred and (over or not walls), top, -d)
            if best_rank is None or rank > best_rank:
                best, best_rank, best_d = ent_id, rank, d
        # Prefer a drawer handle when it is at least as near as the best free object: closing on a
        # pulled drawer after placing something inside otherwise attaches the contents and leaves
        # ``holdingHandle`` false while the tip report still looks on the handle.
        handle = self._nearest_handle(grip)
        if handle is not None and (best is None or handle["d"] <= best_d):
            handle["gripper"] = gripper_link
            g.handle = handle
            self.events.append({"t": self.time, "type": "grasp/handle", "robot": rs.entity_id,
                                "entity": handle["entity"], "link": handle["link"]})
            return
        if best is None:
            self.events.append({"t": self.time, "type": "grasp/miss", "robot": rs.entity_id})
            return
        body = self._root_body(best)
        obj_pose = {"p": self.data.xpos[body].tolist(), "q": self.data.xquat[body].tolist()}
        g.attached = best
        if _assembly_enabled():
            self._support_fixture.detach(best)
        g.rel = pose_compose(pose_inverse(self.gripper_pose(rs.entity_id, gripper_link)), obj_pose)
        self._suspend_contacts(rs, g)
        self.events.append({"t": self.time, "type": "grasp/attach", "robot": rs.entity_id, "entity": best,
                            "gripper": gripper_link, "baseYaw": yaw_from_quat(self._entity_pose(rs.entity_id)["q"])})

    def _suspend_contacts(self, rs: _RobotState, g: _GripState) -> None:
        """A carried object moves with the gripper and stops colliding, so it never snags on what it
        is lifted from; a pourable container keeps colliding, so what lies in it stays in it."""
        if g.attached is None or _is_pourable(self.template.entity(g.attached)):
            return
        carried = self._fastening.component(g.attached)
        for gid in range(self.model.ngeom):
            if self._body_entity.get(int(self.model.geom_bodyid[gid])) in carried and gid not in g.saved_contacts:
                g.saved_contacts[gid] = (int(self.model.geom_contype[gid]), int(self.model.geom_conaffinity[gid]))
                self.model.geom_contype[gid] = 0
                self.model.geom_conaffinity[gid] = 0

    def _covered(self, entity_id: str) -> bool:
        """Whether something rests on top of an entity (above its top face), not merely in it."""
        top = self.entity_obb(entity_id)
        z_top = top.center[2] + top.size[2] / 2
        for r in self._relations():
            if r.type == "supported-by" and r.b["entity"] == entity_id:
                other = self.entity_obb(r.a["entity"])
                if other.center[2] - other.size[2] / 2 >= z_top - 0.01:
                    return True
        return False

    def _nearest_handle(self, grip: np.ndarray) -> dict | None:
        """The drawer handle (front-most geom of a ``graspable-handle`` link) within capture range."""
        best, best_d = None, self.grasp.capture_radius
        for ent in self.template.entities:
            for link, joint in self._handle_links(ent):
                bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, self.build.names[ent.id].bodies[link.id])
                geoms = [g for g in range(self.model.ngeom) if self.model.geom_bodyid[g] == bid]
                rot = self.data.xmat[bid].reshape(3, 3)
                front = max(geoms, key=lambda g: float((rot.T @ (self.data.geom_xpos[g] - self.data.xpos[bid]))[0]))
                d = float(np.linalg.norm(self.data.geom_xpos[front] - grip))
                if d > best_d:
                    continue
                jid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, self.build.names[ent.id].joints[joint.id])
                lo, hi = self.model.jnt_range[jid]
                best_d = d
                best = {"entity": ent.id, "link": link.id, "dof": int(self.model.jnt_dofadr[jid]),
                        "qadr": int(self.model.jnt_qposadr[jid]), "axis": (rot @ np.asarray(joint.axis.value)).tolist(),
                        "q0": float(self.data.qpos[self.model.jnt_qposadr[jid]]), "grip0": grip.tolist(),
                        "lo": float(lo), "hi": float(hi), "d": d}
        return best

    @staticmethod
    def _handle_links(ent):
        if ent.role != "object":
            return []
        joints = {j.child: j for j in ent.rigid.joints if j.type.value == "prismatic"}
        return [(link, joints[link.id]) for link in ent.rigid.links
                if link.id in joints and any(a.value == "graspable-handle" for a in link.affordances)]

    def _drive_handles(self) -> None:
        """A grasped drawer follows the gripper along its slide axis (PD force on the slide joint)."""
        for rs in self.robots.values():
            for g in rs.grippers.values():
                h = g.handle
                if h is None:
                    continue
                grip = np.asarray(self.grasp_point(rs.entity_id, h["gripper"])["p"])
                target = min(max(h["q0"] + float((grip - np.asarray(h["grip0"])) @ np.asarray(h["axis"])), h["lo"]), h["hi"])
                q, qd = self.data.qpos[h["qadr"]], self.data.qvel[h["dof"]]
                self.data.qfrc_applied[h["dof"]] = self.grasp.handle_kp * (target - q) - self.grasp.handle_kd * qd

    def _release_handle(self, rs: _RobotState, g: _GripState) -> None:
        h = g.handle
        self.data.qfrc_applied[h["dof"]] = 0.0
        self.events.append({"t": self.time, "type": "grasp/handle-release", "robot": rs.entity_id,
                            "entity": h["entity"], "link": h["link"]})
        g.handle = None

    def _release(self, rs: _RobotState, g: _GripState) -> None:
        if g.handle is not None:
            self._release_handle(rs, g)
        if g.attached is None:
            return
        for gid, (ct, ca) in g.saved_contacts.items():
            self.model.geom_contype[gid] = ct
            self.model.geom_conaffinity[gid] = ca
        for eid in self._fastening.component(g.attached):
            jadr = self._free_joint_dof(eid)
            self.data.qvel[jadr : jadr + 6] = 0.0
        self.events.append({"t": self.time, "type": "grasp/release", "robot": rs.entity_id, "entity": g.attached})
        if _assembly_enabled():
            self._support_fixture.released(g.attached)
        g.attached, g.rel, g.saved_contacts = None, None, {}

    def _follow_attached(self) -> None:
        """Move each held object rigidly with its gripper. It also takes the gripper's velocity, so
        contacts carry what lies in a held container instead of letting it pass through."""
        for rs in self.robots.values():
            for gripper_link, g in rs.grippers.items():
                if g.attached is None:
                    continue
                grip = self.gripper_pose(rs.entity_id, gripper_link)
                target = pose_compose(grip, g.rel)
                gid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY,
                                        self.build.names[rs.entity_id].bodies[gripper_link])
                vel = np.zeros(6)
                mujoco.mj_objectVelocity(self.model, self.data, mujoco.mjtObj.mjOBJ_BODY, gid, vel, 0)
                omega, v_grip = vel[:3], vel[3:]
                for eid, member_pose in self._fastening.targets(g.attached, target).items():
                    jid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT,
                                            self.build.names[eid].root_joints[0])
                    qadr, dadr = self.model.jnt_qposadr[jid], self.model.jnt_dofadr[jid]
                    self.data.qpos[qadr : qadr + 7] = [*member_pose["p"], *member_pose["q"]]
                    arm = np.asarray(member_pose["p"]) - np.asarray(grip["p"])
                    self.data.qvel[dadr : dadr + 3] = v_grip + np.cross(omega, arm)
                    self.data.qvel[dadr + 3 : dadr + 6] = matrix_from_quat(member_pose["q"]).T @ omega

    def _root_body(self, entity_id: str) -> int:
        names = self.build.names[entity_id]
        return mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, names.root_body or next(iter(names.bodies.values())))

    def _free_joint_dof(self, entity_id: str) -> int:
        jid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, self.build.names[entity_id].root_joints[0])
        return int(self.model.jnt_dofadr[jid])

    # ------------------------------------------------------------ world state
    def world_state(self) -> dict:
        """The current World State as a SceneState dictionary (exact values, ``w:`` ids)."""
        with self.lock:
            scene = copy.deepcopy(self.template)
            for ent in scene.entities:
                names = self.build.names[ent.id]
                tree: RigidTree = ent.rigid
                root_type = tree.root.value
                if self._imported_model is not None or root_type == "free":
                    bid = self._root_body(ent.id)
                    ent.pose = exact({"p": self.data.xpos[bid].tolist(), "q": quat_normalize(self.data.xquat[bid].tolist())})
                elif root_type == "planar":
                    x, y, yaw = (self._joint_q(j) for j in names.root_joints)
                    z = ent.pose.value["p"][2]
                    ent.pose = exact({"p": [x, y, z], "q": quat_from_yaw(yaw)})
                for joint in tree.joints:
                    if joint.id in names.joints:
                        jid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, names.joints[joint.id])
                        joint.q = exact([float(self.data.qpos[self.model.jnt_qposadr[jid]])])
                        joint.qd = exact([float(self.data.qvel[self.model.jnt_dofadr[jid]])])
                if ent.id in self.robots:
                    rs = self.robots[ent.id]
                    if len(rs.grippers) == 1:
                        ent.state_vars["gripper"] = exact("closed" if next(iter(rs.grippers.values())).closed else "open")
                    # multi-gripper robots surface per-gripper state via /sensors instead
            scene.relations = self._relations()
            scene.version = self.step_count
            scene.stamp = self.time
            return scene.to_dict()

    def _joint_q(self, name: str) -> float:
        jid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, name)
        return float(self.data.qpos[self.model.jnt_qposadr[jid]])

    def _relations(self) -> list[Relation]:
        rels: list[Relation] = [Relation(type="attached", a={"entity": a}, b={"entity": b},
                                          mode="rigid", derived=False) for a, b in self._fastening.welds]
        for rs in self.robots.values():
            for gripper_link, g in rs.grippers.items():
                if g.attached is not None:
                    rels.append(Relation(type="attached", a={"entity": g.attached},
                                         b={"entity": rs.entity_id, "link": gripper_link}, mode="rigid", derived=False))
        seen = set()
        for c in range(self.data.ncon):
            con = self.data.contact[c]
            e1 = self._body_entity.get(int(self.model.geom_bodyid[con.geom1]))
            e2 = self._body_entity.get(int(self.model.geom_bodyid[con.geom2]))
            if e1 is None or e2 is None or e1 == e2:
                continue
            normal_z = float(con.frame[2])
            if abs(normal_z) < 0.7:
                continue
            upper, lower = (e2, e1) if normal_z > 0 else (e1, e2)
            if (upper, lower) in seen or self._entity_role(upper) != "object":
                continue
            seen.add((upper, lower))
            lower_body = int(self.model.geom_bodyid[con.geom1 if normal_z > 0 else con.geom2])
            b = {"entity": lower}
            link = self._body_link.get(lower_body)
            if link is not None and len(self.template.entity(lower).rigid.links) > 1 and lower != "w:room":
                if self.template.entity(lower).role != "environment":
                    b["link"] = link
            rels.append(Relation(type="supported-by", a={"entity": upper}, b=b, derived=True))
        return rels

    def _entity_role(self, entity_id: str) -> str:
        return self.template.entity(entity_id).role

    def entity_obb(self, entity_id: str, links: list[str] | None = None):
        with self.lock:
            return entity_obb(self.model, self.data, self.build.names[entity_id], links)

    # ---------------------------------------------------------------- sensors
    def robot_cameras(self, robot_id: str) -> list[dict]:
        """The camera sensors of a robot in model order; the first is its primary camera."""
        return [sensor for link in self.template.entity(robot_id).rigid.links for sensor in link.sensors
                if sensor.get("kind") in ("rgb", "depth", "rgbd")]

    def camera_pose(self, robot_id: str, sensor_id: str | None = None) -> tuple[dict, dict]:
        """World pose of a robot camera mount frame (looks along +x) and its sensor description;
        ``sensor_id`` None is the primary camera. Raises ``KeyError`` for an unknown camera."""
        ent = self.template.entity(robot_id)
        if sensor_id is None:
            cameras = self.robot_cameras(robot_id)
            if not cameras:
                raise KeyError(f"robot {robot_id} has no camera")
            sensor_id = cameras[0]["id"]
        for link in ent.rigid.links:
            for sensor in link.sensors:
                if sensor.get("kind") in ("rgb", "depth", "rgbd") and (sensor_id is None or sensor["id"] == sensor_id):
                    bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, self.build.names[robot_id].bodies[link.id])
                    body_pose = {"p": self.data.xpos[bid].tolist(), "q": self.data.xquat[bid].tolist()}
                    return pose_compose(body_pose, sensor["mount"]), sensor
        raise KeyError(f"robot {robot_id} has no sensor {sensor_id!r}")

    def primary_camera_sees(self, robot_id: str, entity_id: str) -> bool:
        """Whether a target is geometrically visible from the primary camera, without sampling noise."""
        camera, sensor = self.camera_pose(robot_id)
        half_h, half_v = self._camera_frustum(sensor)
        names = self.build.names[entity_id]
        bounds = entity_obb(self.model, self.data, names)
        return self._visible(bounds, pose_inverse(camera), np.asarray(camera["p"]), half_h, half_v,
                             self._root_body(robot_id), set(entity_body_ids(self.model, names)))

    def sensors(self, robot_id: str) -> dict:
        """One sensor frame for a robot: odometry, joint encoders, gripper, its cameras and, without
        raw imaging, the ideal detections of every camera (each carries the ``camera`` it came from
        and a pose relative to it; an object two cameras see is reported by the first).
        ``episode`` changes with every load and reset, which the robot experiences as a reboot."""
        if _assembly_enabled():
            with self.lock:
                rs = self._robot(robot_id)
                names = self.build.names[robot_id]
                roots = names.root_joints
                if self._imported_model is not None:
                    measured = policy_state(self.data)
                    x, y, yaw = measured[8], measured[9], measured[13]
                else:
                    x, y, yaw = ((self._joint_q(j) for j in roots) if roots else (0.0, 0.0, 0.0))
                p = self.perception
                rng = self._sensor_rng(robot_id, "body")
                odom = {
                    "x": x + rng.normal(0, p.odom_pos_sigma),
                    "y": y + rng.normal(0, p.odom_pos_sigma),
                    "yaw": yaw + rng.normal(0, p.odom_yaw_sigma),
                    "sigma": {"pos": p.odom_pos_sigma, "yaw": p.odom_yaw_sigma},
                }
                joints = {jid: self._joint_q(jname) for jid, jname in names.joints.items()}
                cameras = self.robot_cameras(robot_id)
                grips = {lid: {"state": "closed" if g.closed else "open",
                               "holding": g.attached is not None or g.handle is not None,
                               "holdingHandle": g.handle is not None}
                         for lid, g in rs.grippers.items()}
                frame = {
                    "stamp": self.time,
                    "episode": self.episode,
                    "odometry": odom,
                    "joints": joints,
                    "grippers": grips,
                    "cameras": [{"id": c["id"], "intrinsics": c["intrinsics"]} for c in cameras],
                }
                if len(grips) == 1:
                    frame["gripper"] = next(iter(grips.values()))
                if self.perception.mode == "rgbd":
                    frame["imaging"] = "rgbd"
                    frame["masks"] = self.perception.masks
                else:
                    seen: set = set()
                    frame["detections"] = [det for c in cameras if not c.get("onDemand")
                                           for det in self._detections(robot_id, *self.camera_pose(robot_id, c["id"]), seen,
                                                                       self._sensor_rng(robot_id, f"detect/{c['id']}"))]
                return frame
        else:
            with self.lock:
                rs = self._robot(robot_id)
                names = self.build.names[robot_id]
                p = self.perception
                odom = self.odometry(robot_id)
                joints = {jid: self._joint_q(jname) for jid, jname in names.joints.items()}
                cameras = self.robot_cameras(robot_id)
                grips = {lid: {"state": "closed" if g.closed else "open",
                               "holding": g.attached is not None or g.handle is not None,
                               "holdingHandle": g.handle is not None}
                         for lid, g in rs.grippers.items()}
                frame = {
                    "stamp": self.time,
                    "episode": self.episode,
                    "odometry": odom,
                    "joints": joints,
                    "grippers": grips,
                    "cameras": [{"id": c["id"], "intrinsics": c["intrinsics"]} for c in cameras],
                }
                if len(grips) == 1:
                    frame["gripper"] = next(iter(grips.values()))
                if self.perception.mode == "rgbd":
                    frame["imaging"] = "rgbd"
                    frame["masks"] = self.perception.masks
                else:
                    seen: set = set()
                    frame["detections"] = [det for c in cameras
                                           for det in self._detections(robot_id, *self.camera_pose(robot_id, c["id"]), seen,
                                                                       self._sensor_rng(robot_id, f"detect/{c['id']}"))]
                return frame

    def proprioception(self, robot_id: str) -> dict:
        """The robot's own joint encoders and gripper states, with no exteroceptive fields.

        This is what the Ego-State view's self part is built from, so it deliberately does not
        touch the perception noise stream: a console watching the robot must not change what the
        robot believes. ``gripper`` summarises both grippers of a dual-arm robot -- ``grippers``
        carries them per link for anything that needs to tell the arms apart."""
        with self.lock:
            rs = self._robot(robot_id)
            names = self.build.names[robot_id]
            joints = {jid: self._joint_q(jname) for jid, jname in names.joints.items()}
            grips = {lid: {"state": "closed" if g.closed else "open",
                           "holding": g.attached is not None or g.handle is not None,
                           "holdingHandle": g.handle is not None}
                     for lid, g in rs.grippers.items()}
            for lid, g in rs.grippers.items():
                if len(g.finger_travel) == 2 and all(j in names.actuators for j, _, _ in g.finger_travel):
                    grips[lid]["openingM"] = sum(abs(joints[j] - closed) for j, closed, _ in g.finger_travel)
            frame = {"stamp": self.time, "episode": self.episode, "joints": joints, "grippers": grips}
            if self._imported_model is not None:
                measured = policy_state(self.data)
                frame["odometry"] = {"x": measured[8], "y": measured[9], "yaw": measured[13]}
            if len(grips) == 1:
                frame["gripper"] = next(iter(grips.values()))
            else:
                frame["gripper"] = {"state": "closed" if any(g["state"] == "closed" for g in grips.values()) else "open",
                                    "holding": any(g["holding"] for g in grips.values()),
                                    "holdingHandle": any(g["holdingHandle"] for g in grips.values())}
            return frame

    def _sensor_rng(self, robot_id: str, channel: str) -> np.random.Generator:
        """Noise for one reading of ``channel`` (body, a camera's detections or image): a function of
        the seed, the world step, the robot and the channel only. Readings at the same step repeat
        exactly, and a reading taken at a wall-clock-dependent moment (an appearance image) leaves
        every other reading, and so a recorded run, unchanged."""
        return np.random.default_rng([self._seed, self._step_now(), zlib.crc32(f"{robot_id}/{channel}".encode())])

    def perception_parts(self, ent) -> list[tuple[str, list[str] | None, str]]:
        """What a detector reports for one entity: ``(part id, links, category)``. Building walls and
        drawers are reported as separate parts; everything else as the whole entity."""
        if ent.role == "environment":
            return [(f"{ent.id}/{link.id}", [link.id], "wall") for link in ent.rigid.links if link.id != "floor"]
        drawers = [link.id for link, _ in self._handle_links(ent)]
        if not drawers:
            return [(ent.id, None, ent.category.value)]
        rest = [link.id for link in ent.rigid.links if link.id not in drawers]
        return [(ent.id, rest, ent.category.value)] + [(f"{ent.id}/{d}", [d], "drawer") for d in drawers]

    def rgbd(self, robot_id: str, sensor_id: str | None = None, timeout: float = 10.0) -> bytes:
        """One RGB-D frame of a robot camera (``sensor_id`` None: the primary one). With
        ``STEWARD_SEGMENTER_URL`` set the masks come from the real segmenter worker instead of
        the synthetic channel (see :mod:`steward.world.realseg`); each frame is long-polled and
        served exactly once, and the segmenter observes the primary camera. See :meth:`_rgbd_render`
        for the frame format."""
        segmenter = self._realseg(robot_id)
        if segmenter is not None:
            blob = segmenter.get(timeout - 2.0)
            if blob is not None:
                return blob
        return self._rgbd_render(robot_id, sensor_id, timeout)

    def rgbd_snapshot(self, robot_id: str, sensor_id: str | None) -> bytes:
        """Render this camera once, including any configured remote segmentation."""
        import os

        blob = self._rgbd_render(robot_id, sensor_id)
        url = os.environ.get("STEWARD_SEGMENTER_URL")
        if url:
            from steward.world.realseg import RealSegmenter

            return RealSegmenter(self, robot_id, url).segment_frame(blob)
        return blob

    def _realseg(self, robot_id: str):
        """The robot's real-segmentation worker, or None unless STEWARD_SEGMENTER_URL is set."""
        import os

        url = os.environ.get("STEWARD_SEGMENTER_URL")
        if not url:
            return None
        if robot_id not in self._realsegs:
            from steward.world.realseg import RealSegmenter

            self._realsegs[robot_id] = RealSegmenter(self, robot_id, url)
            self._realsegs[robot_id].start()
        return self._realsegs[robot_id]

    def _rgbd_render(self, robot_id: str, sensor_id: str | None = None, timeout: float = 10.0) -> bytes:
        """One RGB-D frame of a robot camera (``sensor_id`` None: the primary one) as compressed
        ``npz`` bytes: ``camera`` (its sensor id), ``rgb`` (H, W, 3)
        uint8, ``depth`` (H, W) uint16 millimetres (0 = no reading), ``mask`` (H, W) uint8 anonymous
        instance ids (0 = background; ids are shuffled every frame and carry no World State
        identity; absent when ``PerceptionConfig.masks`` is off), ``fovy`` and ``header`` (JSON:
        stamp, odometry, joints, gripper(s)).

        Rendering runs on the main thread like :meth:`render`."""
        if sensor_id is not None and sensor_id not in {c["id"] for c in self.robot_cameras(robot_id)}:
            raise KeyError(f"robot {robot_id} has no camera {sensor_id!r}")
        if threading.current_thread() is threading.main_thread():
            return self._rgbd_now(robot_id, sensor_id)
        request = _RenderRequest(None, 0, 0, robot=robot_id, sensor=sensor_id)
        self._render_requests.put(request)
        if not request.done.wait(timeout):
            raise TimeoutError("rendering needs the main thread to call WorldSim.pump()")
        if request.error is not None:
            raise request.error
        return request.png

    def _rgbd_now(self, robot_id: str, sensor_id: str | None = None) -> bytes:
        if _assembly_enabled():
            with self.lock:
                header = self.sensors(robot_id)
                header.pop("imaging", None)
                header.pop("detections", None)
                _, sensor = self.camera_pose(robot_id, sensor_id)
                width, height = sensor["intrinsics"]["width"], sensor["intrinsics"]["height"]
                key = (width, height)
                if key not in self._renderers:
                    self._renderers[key] = world_renderer(self.model, height, width, scene=self.template)
                renderer = self._renderers[key]
                from steward.world.camera_optics import clip_planes
                with clip_planes(self.model, sensor):
                    renderer.update_scene(self.data, camera=self.robot_camera_name(robot_id, sensor["id"]))
                    self._shade(renderer)
                    rgb = renderer.render().copy()
                    if os.environ.get("STEWARD_SEG_NOMSAA_FIX") == "1":
                        renderer = self._segmentation_renderer(width, height)
                        renderer.update_scene(self.data, camera=self.robot_camera_name(robot_id, sensor["id"]))
                    renderer.enable_depth_rendering()
                    try:
                        depth = renderer.render().copy()
                    finally:
                        renderer.disable_depth_rendering()
                    renderer.enable_segmentation_rendering()
                    try:
                        seg = renderer.render().copy()
                    finally:
                        renderer.disable_segmentation_rendering()
                part_of, transparent = self._geom_parts(robot_id)
        else:
            with self.lock:
                header = self.sensors(robot_id)
                header.pop("imaging", None)
                header.pop("detections", None)
                _, sensor = self.camera_pose(robot_id, sensor_id)
                width, height = sensor["intrinsics"]["width"], sensor["intrinsics"]["height"]
                key = (width, height)
                if key not in self._renderers:
                    self._renderers[key] = world_renderer(self.model, height, width, scene=self.template)
                renderer = self._renderers[key]
                renderer.update_scene(self.data, camera=self.robot_camera_name(robot_id, sensor["id"]))
                self._shade(renderer)
                rgb = renderer.render().copy()
                if os.environ.get("STEWARD_SEG_NOMSAA_FIX") == "1":
                    # A multisampled framebuffer resolves the
                    # id colours of an edge pixel to their mean, which decodes to an unrelated geom: a
                    # few stray pixels of the screwdriver's id far out between two screws. In the
                    # 480x360 wide camera they stretched the driver's cloud along the view by 0.2 m.
                    # Depth and segmentation render without multisampling instead, so both are the
                    # pixel centre's.
                    renderer = self._segmentation_renderer(width, height)
                    renderer.update_scene(self.data, camera=self.robot_camera_name(robot_id, sensor["id"]))
                renderer.enable_depth_rendering()
                try:
                    depth = renderer.render().copy()
                finally:
                    renderer.disable_depth_rendering()
                renderer.enable_segmentation_rendering()
                try:
                    seg = renderer.render().copy()
                finally:
                    renderer.disable_segmentation_rendering()
                part_of, transparent = self._geom_parts(robot_id)
        geom = np.where(seg[..., 1] == int(mujoco.mjtObj.mjOBJ_GEOM), seg[..., 0], -1)
        clear = np.where(geom >= 0, transparent[np.clip(geom, 0, None)], False)
        rng = self._sensor_rng(robot_id, f"rgbd/{sensor['id']}")
        masks = {}
        if self.perception.masks:
            parts = np.where(geom >= 0, part_of[np.clip(geom, 0, None)], -1)
            masks = {"mask": self._anonymous_masks(parts, rng)}
        depth_mm = self._noisy_depth(depth, clear, rng)
        if _assembly_enabled():
            if "depthRangeM" in sensor:
                near, far = sensor["depthRangeM"]
                depth_mm[(depth < near) | (depth > far)] = 0
        return _npz({"camera": np.array(sensor["id"]), "rgb": rgb, "depth": depth_mm,
                     "fovy": np.float32(sensor["intrinsics"]["fovy"]), "header": np.array(json.dumps(header)), **masks})

    def _segmentation_renderer(self, width: int, height: int) -> mujoco.Renderer:
        """A renderer of this size whose framebuffer has no
        multisampling, for the depth and segmentation passes (``STEWARD_SEG_NOMSAA_FIX``); kept with
        the others so it is closed with them."""
        key = (width, height, "segmentation")
        if key not in self._renderers:
            samples = self.model.vis.quality.offsamples
            self.model.vis.quality.offsamples = 0
            try:
                self._renderers[key] = world_renderer(self.model, height, width, scene=getattr(self, "template", None))
            finally:
                self.model.vis.quality.offsamples = samples
        return self._renderers[key]

    def _geom_parts(self, robot_id: str) -> tuple[np.ndarray, np.ndarray]:
        """Per geom: the index of the perception part it belongs to (-1 for the floor and the
        observing robot itself), and whether it is transparent."""
        part_of = np.full(self.model.ngeom, -1, dtype=np.int32)
        index = 0
        for ent in self.template.entities:
            if ent.id == robot_id:
                continue
            names = self.build.names[ent.id]
            for _, links, _ in self.perception_parts(ent):
                for bid in entity_body_ids(self.model, names, links):
                    part_of[self.model.geom_bodyid == bid] = index
                index += 1
        transparent = self.model.geom_rgba[:, 3] < 0.5
        return part_of, transparent

    def _anonymous_masks(self, parts: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        """Instance masks as a class-agnostic segmenter would give them: shuffled ids, ragged
        boundaries, tiny fragments dropped."""
        p = self.perception
        mask = np.zeros(parts.shape, dtype=np.uint8)
        present = [int(v) for v in np.unique(parts) if v >= 0]
        ids = rng.permutation(np.arange(1, 256))[: len(present)]
        for part, new_id in zip(present, ids, strict=False):
            sel = parts == part
            if rng.random() < p.mask_erode_prob:
                inner = sel.copy()
                inner[1:, :] &= sel[:-1, :]
                inner[:-1, :] &= sel[1:, :]
                inner[:, 1:] &= sel[:, :-1]
                inner[:, :-1] &= sel[:, 1:]
                sel = inner
            if int(sel.sum()) >= p.min_mask_pixels:
                mask[sel] = new_id
        return mask

    def _noisy_depth(self, depth: np.ndarray, clear: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        """Depth in millimetres with range-dependent noise; transparent surfaces often give no reading."""
        p = self.perception
        valid = (depth > 0.05) & (depth < p.max_range)
        sigma = p.depth_sigma_base + p.depth_sigma_quadratic * np.clip(depth - 0.4, 0.0, None) ** 2
        sigma = np.where(clear, sigma * p.transparent_depth_noise, sigma)
        noisy = depth + rng.normal(0.0, 1.0, depth.shape) * sigma
        valid &= ~(clear & (rng.random(depth.shape) < p.transparent_depth_drop))
        return np.where(valid, np.round(noisy * 1000.0), 0).astype(np.uint16)

    def _detection_targets(self, robot_id: str):
        for ent in self.template.entities:
            if ent.id == robot_id:
                continue
            for _, links, category in self.perception_parts(ent):
                yield ent, links, category

    def _appearance(self, ent, links: list[str] | None) -> tuple[str, float]:
        """Colour name and opacity of a part, from its largest collision geom."""
        names = self.build.names[ent.id]
        body_ids = set(entity_body_ids(self.model, names, links))
        geoms = [g for g in range(self.model.ngeom) if self.model.geom_bodyid[g] in body_ids and self.model.geom_group[g] != 1]
        if not geoms:
            return "unknown", 1.0
        big = max(geoms, key=lambda g: float(self.model.geom_rbound[g]))
        rgba = names.collision_colours.get(self.model.geom(big).name, self.model.geom_rgba[big])
        return color_name(rgba), float(rgba[3])

    @staticmethod
    def _camera_frustum(sensor: dict) -> tuple[float, float]:
        fovy = math.radians(sensor["intrinsics"]["fovy"])
        aspect = sensor["intrinsics"]["width"] / sensor["intrinsics"]["height"]
        half_v = fovy / 2
        return math.atan(math.tan(half_v) * aspect), half_v

    def _detections(self, robot_id: str, cam_pose: dict, sensor: dict, seen: set, rng: np.random.Generator) -> list[dict]:
        """Detections of one camera, skipping the parts in ``seen`` and adding those it reports."""
        p = self.perception
        half_h, half_v = self._camera_frustum(sensor)
        cam_inv = pose_inverse(cam_pose)
        cam_p = np.asarray(cam_pose["p"])
        robot_base = self._root_body(robot_id)
        dets = []
        for ent, links, category in self._detection_targets(robot_id):
            part = (ent.id, tuple(links or ()))
            if part in seen:
                continue
            obb = entity_obb(self.model, self.data, self.build.names[ent.id], links)
            target_bodies = set(entity_body_ids(self.model, self.build.names[ent.id], links))
            if not self._visible(obb, cam_inv, cam_p, half_h, half_v, robot_base, target_bodies):
                continue
            rel = pose_compose(cam_inv, obb.pose())
            rng_m = float(np.linalg.norm(rel["p"]))
            sigma = (p.pos_sigma_base + p.pos_sigma_per_m * rng_m) * p.pos_sigma_rows / sensor["intrinsics"]["height"]
            noisy_p = [rel["p"][i] + rng.normal(0, sigma) for i in range(3)]
            noisy_q = quat_normalize(quat_mul(rel["q"], quat_from_yaw(rng.normal(0, p.yaw_sigma))))
            size = [max(0.005, s * (1 + rng.normal(0, p.size_sigma_rel))) for s in obb.size]
            color, alpha = self._appearance(ent, links)
            if alpha < 0.5 and rng.random() > p.transparent_detect_prob:
                continue
            label = p.misnames.get(category, category)
            if category not in p.misnames and category in p.confusion and rng.random() < p.confusion_prob:
                label = str(rng.choice(p.confusion[category]))
            seen.add(part)
            det = {"category": label, "confidence": round(float(0.9 - 0.05 * rng_m / p.max_range), 3),
                   "pose": {"p": noisy_p, "q": noisy_q}, "size": size, "range": rng_m,
                   "color": "clear" if alpha < 0.5 else color, "camera": sensor["id"]}
            holes = self._screw_holes(ent, links)
            if holes and self._hole_frame_fix:
                # The detection pose is the OBB centre (root axes); markers are authored about the body
                # origin, which for the catalogue parts is the bottom centre. Laid on a side, that
                # vertical offset turns into a sideways hole error (car body: 30 mm).
                root = self._entity_pose(ent.id)
                off = matrix_from_quat(root["q"]).T @ (np.asarray(obb.center) - np.asarray(root["p"]))
                holes = [{**h, "p": [round(float(v - o), 4) for v, o in zip(h["p"], off)]} for h in holes]
            if holes:
                det["screwHoles"] = holes
            dets.append(det)
        return dets

    @staticmethod
    def _screw_holes(ent, links: list[str] | None) -> list[dict]:
        """Screw-hole markers on the detected part, in that part's body frame (ideal perception)."""
        wanted = set(links) if links else None
        out = []
        if _assembly_enabled():
            for link in ent.rigid.links:
                if wanted is not None and link.id not in wanted:
                    continue
                for aff in link.affordances:
                    value = aff.value
                    if isinstance(value, dict) and "screw-hole" in value:
                        hole = value["screw-hole"]
                        out.append({"id": str(hole["id"]), "p": [round(float(v), 4) for v in hole["p"][:3]]})
        else:
            for link in ent.rigid.links:
                if wanted is not None and link.id not in wanted:
                    continue
                for aff in link.affordances:
                    value = aff.value
                    if isinstance(value, dict) and "screw-hole" in value:
                        hole = value["screw-hole"]
                        item = {"id": str(hole["id"]), "p": [round(float(v), 4) for v in hole["p"][:3]]}
                        if hole.get("n") is not None:
                            item["n"] = [round(float(v), 4) for v in hole["n"][:3]]
                        out.append(item)
        return out

    def _visible(self, obb, cam_inv: dict, cam_p: np.ndarray, half_h: float, half_v: float,
                 robot_base: int, target_bodies: set[int]) -> bool:
        """True when any OBB sample point lies in the camera frustum with an unobstructed ray.

        Rays test collision geometry only (groups 0 and 3), so visual-only parts such as the
        robot's own arm never occlude; the robot base body is excluded explicitly.
        """
        center = np.asarray(obb.center)
        rot = matrix_from_quat(obb.quat)
        half = np.asarray(obb.size) / 2 * 0.9
        samples = [center] + [center + rot @ (half * np.array([sx, sy, sz]))
                              for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)]
        for pt in samples:
            local = pose_compose(cam_inv, {"p": pt.tolist(), "q": [1, 0, 0, 0]})["p"]
            fwd = local[0]
            if fwd < 0.1 or fwd > self.perception.max_range:
                continue
            if abs(math.atan2(local[1], fwd)) > half_h or abs(math.atan2(local[2], fwd)) > half_v:
                continue
            vec = pt - cam_p
            dist = float(np.linalg.norm(vec))
            geomid = np.array([-1], dtype=np.int32)
            hit = mujoco.mj_ray(self.model, self.data, cam_p, vec / dist, _COLLISION_GROUPS, 1, robot_base, geomid)
            if hit < 0 or hit >= dist - 0.02:
                return True
            if int(self.model.geom_bodyid[geomid[0]]) in target_bodies:
                return True
        return False

    # --------------------------------------------------------------- rendering
    @property
    def free_camera_fovy(self) -> float:
        """Vertical field of view in degrees used by free-camera renders."""
        return float(self.model.vis.global_.fovy)

    def render(self, camera: str | dict, width: int = 640, height: int = 480, timeout: float = 10.0,
               fmt: str = "png") -> bytes:
        """Render an RGB image (``fmt`` ``png`` or ``jpeg``) from a named MuJoCo camera, or from a free
        camera given as ``{"lookat": [x, y, z], "distance": d, "azimuth": deg, "elevation": deg}``.

        OpenGL rendering must run on the main thread on macOS. Calls from other threads queue a
        request and wait for the main thread to serve it through :meth:`pump`; without a pumping
        main thread they raise ``TimeoutError`` instead of blocking the simulation.
        """
        if threading.current_thread() is threading.main_thread():
            return self._render_now(camera, width, height, fmt)
        request = _RenderRequest(camera, width, height, fmt)
        self._render_requests.put(request)
        if not request.done.wait(timeout):
            raise TimeoutError("rendering needs the main thread to call WorldSim.pump()")
        if request.error is not None:
            raise request.error
        return request.png

    def pump(self, timeout: float = 0.05) -> None:
        """Serve queued render requests on the calling (main) thread, waiting up to ``timeout``."""
        try:
            request = self._render_requests.get(timeout=timeout)
        except queue.Empty:
            return
        while True:
            try:
                if request.robot is not None:
                    request.png = self._rgbd_now(request.robot, request.sensor)
                else:
                    request.png = self._render_now(request.camera, request.width, request.height, request.fmt)
            except Exception as exc:  # noqa: BLE001 - re-raised on the requesting thread
                request.error = exc
            request.done.set()
            try:
                request = self._render_requests.get_nowait()
            except queue.Empty:
                return

    def _render_now(self, camera: str | dict, width: int, height: int, fmt: str = "png") -> bytes:
        with self.lock:
            key = (width, height)
            if key not in self._renderers:
                self._renderers[key] = world_renderer(self.model, height, width, scene=self.template)
            renderer = self._renderers[key]
            if isinstance(camera, dict):
                saved = {gid: int(self.model.geom_group[gid]) for gid in self.cutaway_walls(camera)}
                try:
                    for gid in saved:
                        self.model.geom_group[gid] = HIDDEN_GROUP
                    # Deferred mesh export also reads the model during render().
                    fingers = (shown_fingers(self.model, self.data, self.finger_display())
                               if _assembly_enabled() else contextlib.nullcontext())
                    with fingers:
                        renderer.update_scene(self.data, camera=free_camera(camera))
                        self._shade(renderer)
                        pixels = renderer.render()
                finally:
                    for gid, group in saved.items():
                        self.model.geom_group[gid] = group
            else:
                renderer.update_scene(self.data, camera=camera)
                self._shade(renderer)
                pixels = renderer.render()
        return encode_image(pixels, fmt)

    def _shade(self, renderer: mujoco.Renderer) -> None:
        """Cast the key light when this world was built in the textured appearance."""
        if self.build.shadows:
            renderer.scene.flags[int(mujoco.mjtRndFlag.mjRND_SHADOW)] = True

    def cutaway_walls(self, spec: dict) -> list[int]:
        """Geoms to hide in a free-camera view so the camera can see into the room."""
        bodies = self.cutaway_wall_bodies(spec)
        return [gid for gid, body in enumerate(self.model.geom_bodyid) if body in bodies]

    def cutaway_wall_bodies(self, spec: dict) -> set[int]:
        """Environment wall bodies on the camera's side, in simulation model order."""
        az, el = math.radians(float(spec["azimuth"])), math.radians(float(spec["elevation"]))
        if el < math.radians(-80):
            return set()
        toward_camera = np.array([-math.cos(az), -math.sin(az)])
        hidden = set()
        for ent in self.template.entities:
            if ent.role != "environment":
                continue
            names = self.build.names[ent.id]
            center = self.data.xpos[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, names.bodies[ent.rigid.links[0].id])][:2]
            for link in ent.rigid.links[1:]:
                bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, names.bodies[link.id])
                offset = self.data.xpos[bid][:2] - center
                norm = float(np.linalg.norm(offset))
                if norm > 1e-6 and float(offset @ toward_camera) / norm > 0.35:
                    hidden.add(bid)
        return hidden

    def robot_camera_name(self, robot_id: str, sensor_id: str | None = None) -> str:
        """MuJoCo camera name of a robot camera (``sensor_id`` None: the primary one)."""
        return self.build.names[robot_id].cameras[sensor_id or self.robot_cameras(robot_id)[0]["id"]]

    def status(self) -> dict:
        with self.lock:
            return {
                "t": self.time,
                "paused": self.paused,
                "speed": speed_json(self.speed),
                "freezeIdle": self.freeze_idle,
                "entities": [{"id": e.id, "category": e.category.value, "role": e.role} for e in self.template.entities],
                "robots": {rid: {"holding": next((g.attached for g in rs.grippers.values() if g.attached), None),
                                 "gripper": "closed" if any(g.closed for g in rs.grippers.values()) else "open",
                                 "grippers": {lid: {"holding": g.attached, "state": "closed" if g.closed else "open"}
                                              for lid, g in rs.grippers.items()}}
                           for rid, rs in self.robots.items()},
                "events": self.events[-20:],
            }
