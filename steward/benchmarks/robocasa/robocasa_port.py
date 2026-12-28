"""Steward robot port for RoboCasa: a translator between Steward's HTTP robot port and one official RoboCasa episode.

The episode is RoboCasa's own ``robocasa.utils.env_utils.create_env(env_name, split=..., seed=...,
camera_depths=True)``: layouts, styles, objects, physics, robot, controller, cameras and success check are RoboCasa's.
``camera_depths=True`` is RoboCasa's own switch for depth on its cameras. The port only translates:

  /sensors, /sensors/rgbd, /camera/rgb   the official observation: robot0_agentview_left, robot0_agentview_right,
                                         robot0_eye_in_hand at create_env's size, RGB and depth (metres via
                                         robosuite's get_real_depth_map); proprioception re-expressed in Steward's
                                         planar terms (lift, reach, wrist_yaw, wrist_roll) plus the real joints
  /sensors/kinematics                    joint encoders and the official cameras' poses relative to the reference
                                         camera robot0_agentview_left (OpenCV axes)
  /identity                              the real robot: the generated profile of RoboCasa's PandaOmron
  /command                               Steward's planar arm, base pose and gripper targets -> RoboCasa's official
                                         12-D action (OSC delta pose, gripper, base velocity, torso, base_mode); any
                                         other command is answered with HTTP 400
  /clock/wait                            whole official env.step calls at the official control rate (20 Hz); after
                                         the official horizon (get_task_horizon) or the first success HTTP 409
  evaluator channel                      env._check_success() after every env.step, to $STEWARD_EVAL_FD if set, else
                                         <out>/eval.json; never to the robot port

The port adds no motion, camera, gain, retry or clamp. ADAPTER_AUDIT.md (staging) lists every translation it makes.

Rendering (``STEWARD_BENCH_RENDERER``):
  native (default)  the env's own MuJoCo renderer (``MUJOCO_GL=egl`` on GPU hosts, ``MUJOCO_GL=osmesa`` on CPU-only
                    and NPU hosts).
  t4                T2 visibility with experimental Ascend C deferred PBR.
  npu_tex           the official cameras rendered by ``steward_npu.renderer_tex`` on an Ascend NPU (optional,
                    already part of this repository); robosuite's offscreen renderer is not created (see
                    RENDERER_INTERFACE.md). Not comparable with official RoboCasa numbers.
  tex_lit           PyTorch lit rasterizer via ``render_sidecar.py --mode tex_lit`` (lighting, textures, shadows,
                    and metric depth). Not official-comparable.
  torch_render      backward-compatible sidecar alias via ``render_sidecar.py --mode torch_render``.
  module:factory    pluggable renderer callback (``module.path:factory_fn``).

Run:  python robocasa_port.py --task PickPlaceCounterToCabinet --split target --seed 0 --port 20941 --out OUT
Environment (defaults in brackets):
  STEWARD_BODY [robocasa-panda-omron]     body profile id
  STEWARD_PROFILE_DIR [auto]              directory holding <id>.yaml; auto = the first
                                          ``steward/embodiments/generated`` or ``embodiments/generated``
                                          found walking up from this file
  STEWARD_BENCH_RENDERER [auto]           auto | native | cpu | t2 | t3 | t4 | t5 | npu_tex | tex_lit | torch_render | module:factory
  STEWARD_EVAL_FD [unset]                 file descriptor of the evaluator pipe; unset = <out>/eval.json
  --replay DIR                            rebuild a recorded episode from DIR/{ep_meta.json,model.xml,state0.npy}, as
                                          RoboCasa's playback_dataset.reset_to does
  RC_FRAME_DT [0.25]                      sim seconds between evaluation video frames (official cameras); 0 = off
"""
from __future__ import annotations

import argparse
import io
import json
import math
import os
import sys
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from urllib.parse import parse_qs, urlparse

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
_ROBOT_PORTS = os.path.join(os.path.dirname(HERE), "robot_ports")
if os.path.isdir(_ROBOT_PORTS) and _ROBOT_PORTS not in sys.path:
    sys.path.insert(0, _ROBOT_PORTS)
import renderer_factory as rf  # noqa: E402

if __name__ == "__main__":
    rf.configure_port("robocasa")

import mujoco  # noqa: E402

SPLITS = ("pretrain", "target")  # RoboCasa's evaluation splits (docs/benchmarking/benchmarking_overview.md)


# ---- body profile ---------------------------------------------------------------------------------------------
def find_profile(body: str) -> str:
    root = os.environ.get("STEWARD_PROFILE_DIR")
    if root:
        path = os.path.join(root, body + ".yaml")
        if not os.path.isfile(path):
            raise SystemExit(f"no profile {path}")
        return path
    d = HERE
    while True:
        for rel in (("steward", "embodiments", "generated"), ("embodiments", "generated")):
            path = os.path.join(d, *rel, body + ".yaml")
            if os.path.isfile(path):
                return path
        parent = os.path.dirname(d)
        if parent == d:
            raise SystemExit(f"profile {body}.yaml not found above {HERE}; set STEWARD_PROFILE_DIR")
        d = parent


BODY_BY_ROBOT = {
    "panda_omron": "robocasa-panda-omron",
    "gr1": "robocasa-gr1",
}
ROBOT_UID_BY_KEY = {
    "panda_omron": "PandaOmron",
    "gr1": "GR1FloatingBody",
}
DEFAULT_GR1_CAMERAS = (
    "robot0_agentview_left",
    "robot0_agentview_right",
    "robot0_robotview",
    "robot0_eye_in_right_hand",
    "robot0_eye_in_left_hand",
)


def resolve_robot_key(raw: str | None = None) -> str:
    val = (raw if raw is not None else os.environ.get("RC_ROBOT", "")).strip()
    if not val:
        body_env = os.environ.get("STEWARD_BODY", "").strip()
        if body_env == "robocasa-gr1":
            return "gr1"
        return "panda_omron"
    low = val.lower()
    if low in ("panda_omron", "pandaomron", "panda"):
        return "panda_omron"
    if low in ("gr1", "gr1floatingbody", "gr1_floating_body", "robocasa-gr1"):
        return "gr1"
    raise SystemExit(f"unsupported RoboCasa --robot / RC_ROBOT {val!r}; expected 'panda_omron' or 'gr1'")


def load_profile_for_robot(robot_key: str) -> tuple[str, dict]:
    default_body = BODY_BY_ROBOT[robot_key]
    body = os.environ.get("STEWARD_BODY", "").strip() or default_body
    path = find_profile(body)
    with open(path) as f:
        prof = json.load(f)
    if prof.get("id") != body:
        raise SystemExit(f"{path}: id {prof.get('id')!r} != {body!r}")
    return body, prof


BODY = os.environ.get("STEWARD_BODY", "robocasa-panda-omron")
PROFILE_PATH = find_profile(BODY)
with open(PROFILE_PATH) as _f:  # generated profiles are JSON text (also valid YAML)
    PROFILE = json.load(_f)
if PROFILE.get("id") != BODY:
    raise SystemExit(f"{PROFILE_PATH}: id {PROFILE.get('id')!r} != {BODY!r}")
_ARM_P = PROFILE["arms"][0]
SHIFT = -float(PROFILE["base"]["pivot"][0])  # body centre behind mobilebase0_base (m)
TOOL_OFFSET = float(_ARM_P["tool_offset"])
LATERAL = float(PROFILE["base"]["pivot"][1]) + float(_ARM_P["lateral"])
REAL_JOINTS = [j["name"] for link in PROFILE.get("links") or [] for j in link["joints"]]
PLANAR = ("lift", "reach", "wrist_yaw", "wrist_roll", "wrist_pitch")  # Steward planar-arm targets this port translates
# Step counting, as in the SimplerEnv port. "all" (default): every env.step counts against the official horizon.
# "motion": a step counts only while the robot is commanded to move (base or arm short of its target, gripper
# changing); steps in which it stands still while Steward observes are simulated but not counted, the way an
# evaluator does not charge a policy for its inference time. The simulation then runs for at most
# IDLE_HORIZON_FACTOR times the horizon. Scores under "motion" are not official numbers.
STEP_COUNT = os.environ.get("RC_STEP_COUNT", "all")
if STEP_COUNT not in ("all", "motion"):
    raise SystemExit(f"RC_STEP_COUNT must be 'all' or 'motion', got {STEP_COUNT!r}")
IDLE_HORIZON_FACTOR = 10
ARM_AT_TARGET_M, ARM_AT_TARGET_RAD = 0.003, 0.02  # pose error under which the arm counts as standing at its target
BASE_AT_TARGET_M, BASE_AT_TARGET_RAD = 0.005, 0.01
# Image size of the official cameras. create_env takes it as an argument (default 128); it is the evaluated policy's
# choice, not part of the task. 0 = create_env's default.
CAMERA_SIZE = rf.camera_size("RC_CAMERA_SIZE")
OFFICIAL_SIZE = (128, 128)
# `holding`, from the official finger joint positions only: commanded closed, the fingers have stopped, and they
# stopped with a gap left between them (they meet at 0 on nothing).
GRIP_SETTLE_STEPS = 20  # control steps a gripper command may take before it returns (1 s at 20 Hz), all counted
FINGER_SETTLE_M = 0.0005  # finger gap change over one control step below which the fingers have stopped
FINGER_HOLD_GAP_M = 0.004
TOOL_DOWN = np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, -1.0]])  # grip site axes, tool down, wrist 0


class Unsupported(ValueError):
    """A Steward command with no translation into the official action space (HTTP 400)."""


class EpisodeOver(RuntimeError):
    """The official episode end is reached: horizon or first success (HTTP 409)."""


def _rotvec(R):
    """Axis-angle vector of a rotation matrix."""
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.ascontiguousarray(R, dtype=np.float64).flatten())
    if q[0] < 0:
        q = -q
    n = np.linalg.norm(q[1:])
    return np.zeros(3) if n < 1e-12 else q[1:] / n * 2.0 * math.atan2(n, q[0])


def _rot_z(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def _rot_y(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])


def _rot_x(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def renderer_choice() -> str:
    return rf.renderer_choice()


class NpuTexCameras:
    """Every camera from the NPU renderer in this repository (imported only when selected)."""

    def __init__(self, port):
        import mujoco as _mj
        from steward_npu.renderer_tex.tex_renderer import TexNpuRenderer as Renderer

        self.port, self.Renderer, self.renderers = port, Renderer, {}
        self.option = _mj.MjvOption()
        self.option.geomgroup[0] = 0  # robosuite hides geom group 0 (collision geoms) in its own renderer

    def render(self, cam, width, height):
        key = (int(width), int(height))
        r = self.renderers.get(key)
        if r is None:
            r = self.renderers[key] = self.Renderer(self.port.m, height=key[1], width=key[0])
        r.update_scene(self.port.d, camera=cam, scene_option=self.option)
        r.disable_depth_rendering()
        rgb = r.render()
        r.enable_depth_rendering()
        metres = r.render()
        r.disable_depth_rendering()
        return rgb, metres


def load_renderer(port):
    cameras = rf.load_mujoco_renderer(port, hide_groups=(0,), hide_sites=False)
    if os.environ.get("RC_T4_RGB") == "msaa4" and rf.renderer_choice() == "t4":
        backend = cameras.backend if isinstance(cameras, rf.RecoveringCameras) else cameras
        if isinstance(backend, rf.SidecarCameras):
            cameras.close()
            raise ValueError("RC_T4_RGB=msaa4 requires the in-process T4 renderer")
    return cameras


def make_env(task: str, split: str, seed: int, robot_key: str = "panda_omron"):
    """RoboCasa's own create_env with the official split. With a non-native renderer, robosuite's offscreen
    renderer and camera observations are switched off in the robosuite.make call that create_env makes; every other
    argument is create_env's own."""
    import robosuite
    from robocasa.utils.env_utils import create_env

    size = {"camera_widths": CAMERA_SIZE[0], "camera_heights": CAMERA_SIZE[1]} if CAMERA_SIZE else {}
    extra = {}
    if robot_key == "gr1":
        env_cams = [c.strip() for c in os.environ.get("RC_CAMERAS", "").split(",") if c.strip()]
        extra["robots"] = ROBOT_UID_BY_KEY["gr1"]
        extra["camera_names"] = env_cams or list(DEFAULT_GR1_CAMERAS)
    if renderer_choice() == "native":
        return create_env(env_name=task, split=split, seed=seed, camera_depths=True, **extra, **size)
    make = robosuite.make

    def make_without_gl(**kw):
        kw.update(has_offscreen_renderer=False, use_camera_obs=False)
        return make(**kw)

    robosuite.make = make_without_gl
    try:
        return create_env(env_name=task, split=split, seed=seed, camera_depths=True, **extra, **size)
    finally:
        robosuite.make = make


def _is_finite_number(val) -> bool:
    return not isinstance(val, bool) and isinstance(val, (int, float)) and math.isfinite(float(val))


def _parse_tcp_target(raw, key: str) -> tuple[np.ndarray, np.ndarray | None]:
    if isinstance(raw, dict):
        if "matrix" in raw:
            return _parse_tcp_target(raw["matrix"], key)
        p_raw = raw.get("p") if "p" in raw else (raw.get("pos") if "pos" in raw else raw.get("position"))
        if not isinstance(p_raw, (list, tuple)) or len(p_raw) != 3 or not all(_is_finite_number(v) for v in p_raw):
            raise Unsupported(f"{key}.p must be a 3-element list of finite floats, got {p_raw!r}")
        p_out = np.array([float(v) for v in p_raw], dtype=np.float64)
        q_raw = raw.get("q")
        if q_raw is None:
            return p_out, None
        if not isinstance(q_raw, (list, tuple)) or len(q_raw) != 4 or not all(_is_finite_number(v) for v in q_raw):
            raise Unsupported(f"{key}.q must be a 4-element quaternion [w, x, y, z], got {q_raw!r}")
        q_arr = np.array([float(v) for v in q_raw], dtype=np.float64)
        qn = float(np.linalg.norm(q_arr))
        if qn < 1e-8:
            raise Unsupported(f"{key}.q must have non-zero norm")
        mat9 = np.zeros(9, dtype=np.float64)
        mujoco.mju_quat2Mat(mat9, q_arr / qn)
        return p_out, mat9.reshape(3, 3)
    if isinstance(raw, (list, tuple)):
        try:
            arr = np.asarray(raw, dtype=np.float64)
        except (TypeError, ValueError) as exc:
            raise Unsupported(f"{key} must be a 3-vector or 4x4 matrix: {exc}") from exc
        if not np.all(np.isfinite(arr)):
            raise Unsupported(f"{key} contains non-finite values")
        if arr.shape == (3,):
            return arr.copy(), None
        if arr.shape == (4, 4) or (arr.ndim == 1 and arr.size == 16):
            T = arr.reshape(4, 4)
            return T[:3, 3].copy(), T[:3, :3].copy()
    raise Unsupported(f"{key} must be a 4x4 matrix, [x, y, z], or {{'p': ..., 'q': ...}}; got {raw!r}")


def _reset_gr1_env(env) -> dict:
    """Sync robosuite OSC base-frame targets before GR1's internal settle loop runs.

    Kitchen._reset_internal() calls robot.reset() at undo_pos ([10, 10]) before set_robot_base()
    teleports mobilebase0_support into the kitchen; LeggedRobot.control() then updates origin_pos
    without resetting ref_pos when new_update=False, causing a ~15m OSC spike during settle.
    """
    orig_pa = env._pre_action
    synced = [False]

    def _clean_pre_action(action, policy_step):
        if policy_step and not synced[0]:
            synced[0] = True
            rob = env.robots[0]
            rob.composite_controller.update_state()
            for ctrl in rob.part_controllers.values():
                if hasattr(ctrl, "update"):
                    ctrl.update(force=True)
                ctrl.reset_goal()
                if hasattr(ctrl, "goal_pos") and getattr(ctrl, "input_ref_frame", None) == "base":
                    ctrl.goal_pos = None
                    ctrl.goal_ori = None
        return orig_pa(action, policy_step)

    env._pre_action = _clean_pre_action
    try:
        return env.reset()
    finally:
        env._pre_action = orig_pa


class EvalSink:
    """Evaluator channel: writes ``<out>/eval.json`` and streams JSON lines to ``$STEWARD_EVAL_FD`` if set."""

    def __init__(self, out: str):
        self.out = out
        fd = os.environ.get("STEWARD_EVAL_FD")
        self.f = os.fdopen(int(fd), "w", buffering=1) if fd else None
        self._last_line: str | None = None

    def write(self, rec: dict) -> None:
        tmp = os.path.join(self.out, "eval.json.tmp")
        with open(tmp, "w") as f:
            json.dump(rec, f, indent=1)
        os.replace(tmp, os.path.join(self.out, "eval.json"))
        if self.f is not None:
            key = json.dumps(rec, sort_keys=True)
            if key != self._last_line:
                self._last_line = key
                try:
                    self.f.write(key + "\n")
                except OSError:
                    pass

    def close(self) -> None:
        if self.f is not None:
            try:
                self.f.flush()
                self.f.close()
            except OSError:
                pass
            self.f = None


def _skybox_depth(metres, missing, intrinsics, pose, far, slices):
    """Intersect camera rays with MuJoCo's closed regular sky cylinder in world axes."""
    row, col = np.nonzero(missing)
    fx, fy, cx, cy = intrinsics
    rays = np.stack(((col + .5 - cx) / fx, (row + .5 - cy) / fy, np.ones(len(row))))
    x, y, z = pose[:3, :3] @ rays
    half = np.pi / slices
    # Within a polygon sector the side plane is perpendicular to its mid-angle.
    angle = np.arctan2(y, x) % (2 * half) - half
    wall = np.hypot(x, y) * np.cos(angle) / np.cos(half)
    result = metres.copy()
    result[row, col] = (.70 * far) / np.maximum(np.abs(z), wall)
    return result


class RoboCasaPort:
    """Translator between Steward's robot port and one official RoboCasa episode (official controller, cameras)."""

    def __init__(self, task: str, split: str, seed: int, out: str, frame_dt: float = 0.25, replay: str = "",
                 robot: str | None = None):
        import atexit

        if split not in SPLITS:
            raise ValueError(f"split must be one of {SPLITS}")
        self.task, self.split, self.seed, self.out, self.frame_dt = task, split, seed, out, frame_dt
        self.robot_key = resolve_robot_key(robot)
        self.is_gr1 = self.robot_key == "gr1"
        self.body, self.profile = load_profile_for_robot(self.robot_key)
        arm0 = (self.profile.get("arms") or [{}])[0]
        self.shift = -float(self.profile["base"]["pivot"][0])
        self.tool_offset = float(arm0["tool_offset"])
        self.lateral = float(self.profile["base"]["pivot"][1]) + float(arm0["lateral"])
        self.tool_down = np.asarray((arm0.get("tcp") or {}).get("tool_down", TOOL_DOWN), dtype=float)
        self.real_joints = [j["name"] for link in self.profile.get("links") or [] for j in link["joints"]]
        os.makedirs(out, exist_ok=True)
        self.env = make_env(task, split, seed, robot_key=self.robot_key)
        if replay:
            self.obs = self._reset_to(replay)
        elif self.is_gr1:
            self.obs = _reset_gr1_env(self.env)
        else:
            self.obs = self.env.reset()
        if self.obs is None:
            # Some tasks finish arranging fixtures after reset and omit its return value.
            self.env.sim.forward()
            self.obs = self.env._get_observations(force_update=True)
        self.sim = self.env.sim
        self.m, self.d = self.env.sim.model._model, self.env.sim.data._data
        m = self.m
        self.episode = f"robocasa-{task}-{split}-s{seed}"
        meta = self.env.get_ep_meta()
        # the realized episode, as RoboCasa's datasets store it (ep_meta, model xml, initial state); see README
        with open(os.path.join(out, "ep_meta.json"), "w") as f:
            json.dump(meta, f, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
        with open(os.path.join(out, "model.xml"), "w") as f:
            f.write(self.env.sim.model.get_xml())
        np.save(os.path.join(out, "state0.npy"), self.env.sim.get_state().flatten())
        self.instruction = meta.get("lang", "")
        self.scene = {"layout_id": meta.get("layout_id"), "style_id": meta.get("style_id")}
        # the official cameras exactly as create_env configured them
        self.cameras = {c: (int(w), int(h)) for c, w, h in
                        zip(self.env.camera_names, self.env.camera_widths, self.env.camera_heights)}
        self.renderer = load_renderer(self)
        self.deferred = rf.DeferredCameras(self.env, list(self.cameras), self.obs) if self.renderer is None else None
        rob = self.env.robots[0]
        self.cc = rob.composite_controller
        self.arm_sides = ("right", "left") if self.is_gr1 else ("right",)
        self.arm_ctrls = {s: rob.part_controllers[s] for s in self.arm_sides}
        self.arm_ctrl = self.arm_ctrls["right"]
        if self.is_gr1:
            # GR1's default OSC_POSE position delta cap (±0.05m) yields ~0.007m/step under gravity/arm inertia;
            # scaling the linear delta cap cleanly by 1.8x (capped at ±0.10m) restores responsive, critically damped tracking.
            for c in self.arm_ctrls.values():
                if hasattr(c, "output_max") and hasattr(c, "output_min"):
                    omax = np.asarray(c.output_max, dtype=float).copy()
                    omin = np.asarray(c.output_min, dtype=float).copy()
                    if omax.shape[0] >= 3 and omin.shape[0] >= 3:
                        omax[:3] = np.clip(omax[:3] * 1.8, 0.0, 0.10)
                        omin[:3] = np.clip(omin[:3] * 1.8, -0.10, 0.0)
                        c.output_max = omax
                        c.output_min = omin
                        if hasattr(c, "action_scale"):
                            c.action_scale = None
        self.arm_scales = {
            s: np.asarray(c.input_max, float) / np.asarray(c.output_max, float)
            for s, c in self.arm_ctrls.items()
        }
        self.arm_scale = self.arm_scales["right"]
        self.base_ctrl = rob.part_controllers["base"]
        if self.is_gr1 and hasattr(self.base_ctrl, "actuator_max") and hasattr(self.base_ctrl, "actuator_min"):
            half_rng = 0.5 * (np.asarray(self.base_ctrl.actuator_max, float) - np.asarray(self.base_ctrl.actuator_min, float))
            half_rng = np.where(np.abs(half_rng) > 1e-6, half_rng, 1.0)
            self.base_scale = np.asarray(self.base_ctrl.input_max, float) / half_rng
        else:
            self.base_scale = np.asarray(self.base_ctrl.input_max, float) / np.asarray(self.base_ctrl.output_max, float)
        base_body_name = "mobilebase0_support" if self.is_gr1 else "mobilebase0_base"
        self.base_body = m.body(base_body_name).id
        # the OSC controller's input frame ("base"): the site composite_controller.update_state() gives it as origin
        self.arm_origins = {
            s: m.site(f"{c.naming_prefix}{c.part_name}_center").id for s, c in self.arm_ctrls.items()
        }
        self.arm_origin = self.arm_origins["right"]
        self.sites = {
            s: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, f"gripper0_{s}_grip_site")
            for s in self.arm_sides
        }
        self.site = self.sites["right"]
        self.floor_z = 0.0 if self.is_gr1 else float(self.d.xpos[self.base_body][2])
        self.arm_goal = None  # (p_world, R_world) of the right grip site (PandaOmron compat)
        self.arm_goals: dict[str, tuple[np.ndarray, np.ndarray] | None] = {s: None for s in self.arm_sides}
        self.base_goal = None  # (x, y, yaw) of the profile pivot
        self.arm_cmd = {}
        self.closed = None  # PandaOmron gripper state
        self.closed_sides: dict[str, bool | None] = {s: None for s in self.arm_sides}
        self.grip_steps = GRIP_SETTLE_STEPS
        self.grip_steps_side = {s: GRIP_SETTLE_STEPS for s in self.arm_sides}
        self.grip_prev_side = {s: 0.0 for s in self.arm_sides}
        # Precompute robot & end-effector geom sets for pure-physics wrist F/T & finger tactile telemetry
        self.robot_geoms: set[int] = set()
        self.ee_geoms: set[int] = set()
        self.left_finger_geoms: set[int] = set()
        self.right_finger_geoms: set[int] = set()
        for gid in range(int(m.ngeom)):
            gname = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, gid) or ""
            bid = int(m.geom_bodyid[gid])
            bchain = []
            cur = bid
            while cur > 0:
                bname = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, cur) or ""
                bchain.append(bname)
                cur = int(m.body_parentid[cur])
            if gname.startswith(("robot0_", "gripper0_", "mobilebase0_")) or any(
                bn.startswith(("robot0_", "gripper0_", "mobilebase0_")) for bn in bchain
            ):
                self.robot_geoms.add(gid)
            if any("gripper0_right_" in bn or bn.endswith("_right_hand") or bn == "robot0_right_hand" for bn in bchain):
                self.ee_geoms.add(gid)
            if any("leftfinger" in bn or "left_finger" in bn for bn in bchain):
                self.left_finger_geoms.add(gid)
                self.ee_geoms.add(gid)
            if any("rightfinger" in bn or "right_finger" in bn for bn in bchain):
                self.right_finger_geoms.add(gid)
                self.ee_geoms.add(gid)
        if self.is_gr1:
            self._fk_d = mujoco.MjData(m)
            self.arm_joint_names = {s: list(self.arm_ctrls[s].joint_names) for s in self.arm_sides}
            self.torso_ctrl = rob.part_controllers.get("torso")
            self.torso_joints = list(self.torso_ctrl.joint_names) if self.torso_ctrl is not None else []
            self.torso_out_max = np.asarray(self.torso_ctrl.output_max, float) if self.torso_ctrl is not None else None
            self.torso_goal = np.array(
                [float(self.d.qpos[m.jnt_qposadr[m.joint(n).id]]) for n in self.torso_joints], dtype=float
            )
            self.head_ctrl = rob.part_controllers.get("head")
            self.head_joints = list(self.head_ctrl.joint_names) if self.head_ctrl is not None else []
            self.head_out_max = np.asarray(self.head_ctrl.output_max, float) if self.head_ctrl is not None else None
            self.head_goal = np.array(
                [float(self.d.qpos[m.jnt_qposadr[m.joint(n).id]]) for n in self.head_joints], dtype=float
            )
            self.jnt_qadr = {n: int(m.jnt_qposadr[m.joint(n).id]) for n in self.real_joints}
            self.jnt_lim = {}
            for n in self.real_joints:
                jid = m.joint(n).id
                self.jnt_lim[n] = (float(m.jnt_range[jid, 0]), float(m.jnt_range[jid, 1])) if m.jnt_limited[jid] else (-math.inf, math.inf)
            self.finger_joints = {
                s: [m.joint(j).id for j in range(m.njnt) if m.joint(j).name.startswith(f"gripper0_{s}_")]
                for s in self.arm_sides
            }
            self.finger_j = self.finger_joints["right"]
            self.hand_sites = {
                "right": (
                    mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "gripper0_right_site_R_thumb_distal_link"),
                    mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "gripper0_right_site_R_index_intermediate_link"),
                ),
                "left": (
                    mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "gripper0_left_site_L_thumb_distal_link"),
                    mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "gripper0_left_site_L_index_intermediate_link"),
                ),
            }
            self.robot_geoms = {
                g for g in range(m.ngeom)
                if m.geom(g).name.startswith(("robot0_", "gripper0_", "mobilebase0_"))
            }
            self.hand_col_geoms = {
                s: {
                    g for g in range(m.ngeom)
                    if m.geom(g).name.startswith(f"gripper0_{s}_") and (m.geom_contype[g] or m.geom_conaffinity[g])
                }
                for s in self.arm_sides
            }
            self.grip_prev_side = {s: self._finger_sum(s) for s in self.arm_sides}
            self.gap_prev = 0.0
        else:
            self.finger_j = [m.joint("gripper0_right_finger_joint1").id, m.joint("gripper0_right_finger_joint2").id]
            self.gap_prev = 0.0
        self.telemetry_frames = 0
        self.dt = 1.0 / float(self.env.control_freq)
        self.steps, self.sim_steps = 0, 0  # steps: counted against the horizon; sim_steps: every env.step
        self._init_qpos = self.d.qpos.copy()
        from robocasa.utils.dataset_registry_utils import get_task_horizon
        self.horizon_steps = int(get_task_horizon(task))
        self.success_now, self.success_step = False, None
        self.n_frames, self.next_frame = 0, 0.0
        self.sink = EvalSink(out)
        atexit.register(self.sink.close)
        if frame_dt > 0:
            os.makedirs(os.path.join(out, "frames"), exist_ok=True)
            self._frame()
        self._dump()

    def _reset_to(self, run_dir: str):
        """Rebuild a recorded episode the way RoboCasa's playback_dataset.reset_to does."""
        env = self.env
        with open(os.path.join(run_dir, "ep_meta.json")) as f:
            ep_meta = json.load(f)
        if hasattr(env, "set_attrs_from_ep_meta"):
            env.set_attrs_from_ep_meta(ep_meta)
        elif hasattr(env, "set_ep_meta"):
            env.set_ep_meta(ep_meta)
        if self.is_gr1:
            _reset_gr1_env(env)
        else:
            env.reset()
        with open(os.path.join(run_dir, "model.xml")) as f:
            env.reset_from_xml_string(env.edit_model_xml(f.read()))
        env.sim.reset()
        env.sim.set_state_from_flattened(np.load(os.path.join(run_dir, "state0.npy")))
        env.sim.forward()
        if hasattr(env, "update_sites"):
            env.update_sites()
        if hasattr(env, "update_state"):
            env.update_state()
        if self.is_gr1:
            rob = env.robots[0]
            rob.composite_controller.update_state()
            for ctrl in rob.part_controllers.values():
                if hasattr(ctrl, "update"):
                    ctrl.update(force=True)
                ctrl.reset_goal()
                if hasattr(ctrl, "goal_pos") and getattr(ctrl, "input_ref_frame", None) == "base":
                    ctrl.goal_pos = None
                    ctrl.goal_ori = None
        obs = env._get_observations(force_update=True)
        self._init_qpos = env.sim.data._data.qpos.copy()
        return obs

    # ---- robot-side state (official proprioception, re-expressed in Steward's planar / dual-arm terms) ----------
    def _base_frame(self):
        return self.d.xpos[self.base_body].copy(), self.d.xmat[self.base_body].reshape(3, 3).copy()

    def _tcp_base_frame(self):
        p, R = self._base_frame()
        p[:2] = self.base_pose()[:2]
        return p, R

    def base_pose(self):
        """Pose of the profile pivot (a fixed point of the base body); a frame change only."""
        p, R = self._base_frame()
        yaw = math.atan2(R[1, 0], R[0, 0])
        return float(p[0]) - self.shift * math.cos(yaw), float(p[1]) - self.shift * math.sin(yaw), yaw

    def virtual_joints(self) -> dict:
        p0, R0 = self._base_frame()
        p = R0.T @ (self.d.site_xpos[self.site] - p0)
        Rt = R0.T @ self.d.site_xmat[self.site].reshape(3, 3) @ self.tool_down.T
        return {"lift": float(self.d.site_xpos[self.site][2] - self.floor_z), "reach": float(p[0] + self.shift - self.tool_offset),
                "wrist_yaw": float(math.atan2(Rt[1, 0], Rt[0, 0])), "wrist_roll": float(math.atan2(Rt[2, 1], Rt[2, 2])),
                "wrist_pitch": float(math.asin(max(-1.0, min(1.0, Rt[2, 0]))))}

    def joints(self) -> dict:
        if self.is_gr1:
            return {name: float(self.d.qpos[self.jnt_qadr[name]]) for name in self.real_joints}
        out = self.virtual_joints()
        for name in self.real_joints:
            out[name] = float(self.d.qpos[self.m.jnt_qposadr[self.m.joint(name).id]])
        return out

    def _gap(self) -> float:
        q = [float(self.d.qpos[self.m.jnt_qposadr[j]]) for j in self.finger_j]
        return abs(q[0]) + abs(q[1])

    def _finger_sum(self, side: str) -> float:
        return sum(abs(float(self.d.qpos[self.m.jnt_qposadr[j]])) for j in self.finger_joints[side])

    def _gr1_opening_m(self, side: str) -> float:
        st, si = self.hand_sites[side]
        if st < 0 or si < 0:
            return 0.0
        dist = float(np.linalg.norm(self.d.site_xpos[st] - self.d.site_xpos[si]))
        return max(0.0, dist - 0.0132)

    def _gr1_finger_contact(self, side: str) -> bool:
        hand_geoms = self.hand_col_geoms[side]
        robot_geoms = self.robot_geoms
        for i in range(self.d.ncon):
            c = self.d.contact[i]
            g1, g2 = int(c.geom1), int(c.geom2)
            if g1 in hand_geoms and g2 not in robot_geoms and "floor" not in (self.m.geom(g2).name or ""):
                return True
            if g2 in hand_geoms and g1 not in robot_geoms and "floor" not in (self.m.geom(g1).name or ""):
                return True
        return False

    def _gr1_finger_settled(self, side: str) -> bool:
        steps = self.grip_steps_side[side]
        return steps >= GRIP_SETTLE_STEPS or (
            steps >= 5 and abs(self._finger_sum(side) - self.grip_prev_side[side]) < 0.02
        )

    def _gr1_gripper_entry(self, side: str) -> dict:
        fq = [float(self.d.qpos[self.m.jnt_qposadr[j]]) for j in self.finger_joints[side]]
        closed = self.closed_sides[side]
        state = None if closed is None else ("closed" if closed else "open")
        opening_m = self._gr1_opening_m(side)
        settled = self._gr1_finger_settled(side)
        if closed is None:
            holding = None
        elif not closed:
            holding = False
        elif not settled:
            holding = None
        else:
            empty_gap = 0.035 if side == "left" else 0.029
            holding = bool(self._gr1_finger_contact(side) or opening_m > empty_gap + FINGER_HOLD_GAP_M)
        return {"state": state, "holding": holding, "openingM": round(opening_m, 6), "fingerQpos": fq}

    def gripper(self) -> dict:
        q = [float(self.d.qpos[self.m.jnt_qposadr[j]]) for j in self.finger_j]
        state = None if self.closed is None else ("closed" if self.closed else "open")  # the last gripper command
        gap = self._gap()
        settled = self.grip_steps >= 3 and abs(gap - self.gap_prev) < FINGER_SETTLE_M
        return {"state": state, "holding": bool(self.closed and settled and gap > FINGER_HOLD_GAP_M), "fingerQpos": q}

    def _tcp_pose_base(self, side: str) -> dict:
        sid = self.sites[side]
        p_w = np.asarray(self.d.site_xpos[sid], dtype=np.float64)
        R_w = np.asarray(self.d.site_xmat[sid], dtype=np.float64).reshape(3, 3)
        p0, R0 = self._base_frame()
        bx, by, _byaw = self.base_pose()
        p0_f = np.array([bx, by, self.floor_z], dtype=np.float64)
        p_r = R0.T @ (p_w - p0_f)
        R_r = R0.T @ R_w
        q_r = np.zeros(4, dtype=np.float64)
        mujoco.mju_mat2Quat(q_r, np.ascontiguousarray(R_r, dtype=np.float64).flatten())
        T = np.eye(4, dtype=np.float64)
        T[:3, :3] = R_r
        T[:3, 3] = p_r
        return {
            "p": [round(float(v), 6) for v in p_r],
            "q": [round(float(v), 6) for v in q_r],
            "matrix": [[round(float(T[r, c]), 6) for c in range(4)] for r in range(4)],
        }

    def identity(self) -> dict:
        if not self.is_gr1:
            return {"robotId": "robot-1", "embodiment": self.body, "tcpControl": "absolute"}
        arms = {a["side"]: a for a in self.profile.get("arms", []) if "side" in a}
        base = self.profile["base"]
        return {
            "robotId": "robot-1",
            "embodiment": self.body,
            "robot": ROBOT_UID_BY_KEY[self.robot_key],
            "fixedRoot": False,
            "fixedHeading": False,
            "base": {
                "footprint": base["footprint"],
                "centre": base["centre"],
                "pivot": base["pivot"],
                "height": base["height"],
                "groundClearance": base["groundClearance"],
            },
            "mounts": {
                s: {"link": arms[s]["mount"]["body"], "p": arms[s]["mount"]["p"]}
                for s in ("left", "right") if s in arms
            },
            "grippers": {"left": "gripper0_left_l_palm", "right": "gripper0_right_r_palm"},
            "joints": list(self.real_joints),
            "cameras": list(self.cameras),
        }

    def _episode_done(self) -> bool:
        steps = int(getattr(self, "steps", 0))
        horizon = getattr(self, "horizon_steps", None)
        sim_steps = int(getattr(self, "sim_steps", 0))
        if getattr(self, "success_step", None) is not None:
            return True
        if horizon is not None and (steps >= int(horizon) or sim_steps >= int(horizon) * IDLE_HORIZON_FACTOR):
            return True
        return False

    def step_metadata(self) -> dict:
        steps = int(getattr(self, "steps", 0))
        horizon = getattr(self, "horizon_steps", None)
        horizon_int = int(horizon) if horizon is not None else None
        remaining = max(0, horizon_int - steps) if horizon_int is not None else None
        return {
            "steps": steps,
            "horizon_steps": horizon_int,
            "remaining_steps": remaining,
            "done": self._episode_done(),
        }

    def ee_contact(self) -> dict:
        """Pure-physics wrist external force vector (O_F_ext_hat_K equivalent) & dual-finger tactile flags.

        Aggregates contacts between EE/finger geoms and non-robot environment geoms only.
        Never exposes object names, body IDs, or task/scoring state.
        """
        net = np.zeros(3, dtype=np.float64)
        grip_force = 0.0
        left_hit = False
        right_hit = False
        wrench = np.zeros(6, dtype=np.float64)
        for i in range(int(self.d.ncon)):
            c = self.d.contact[i]
            g1, g2 = int(c.geom1), int(c.geom2)
            if g1 in self.ee_geoms and g2 not in self.robot_geoms:
                ee_g, sign = g1, -1.0  # mj_contactForce is force BY g1 ON g2 -> force ON g1 is -f
            elif g2 in self.ee_geoms and g1 not in self.robot_geoms:
                ee_g, sign = g2, 1.0   # force ON g2 is +f
            else:
                continue
            mujoco.mj_contactForce(self.m, self.d, i, wrench)
            f_world = sign * (c.frame.reshape(3, 3).T @ wrench[:3])
            net += f_world
            fn = float(np.linalg.norm(wrench[:3]))
            if ee_g in self.left_finger_geoms and fn > 0.05:
                left_hit = True
                grip_force += fn
            if ee_g in self.right_finger_geoms and fn > 0.05:
                right_hit = True
                grip_force += fn
        net_n = float(np.linalg.norm(net))
        return {
            "net_force_n": round(net_n, 3),
            "net_force_xyz": [round(float(v), 3) for v in net],
            "grip_force_n": round(grip_force, 3),
            "in_contact": bool(net_n >= 0.5 or left_hit or right_hit),
            "left_finger_contact": left_hit,
            "right_finger_contact": right_hit,
            "finger_contact_both": bool(left_hit and right_hit),
        }

    def proprioception(self) -> dict:
        if not self.is_gr1:
            g = self.gripper()
            p0, R0 = self._tcp_base_frame()
            p, R = self.d.site_xpos[self.site], self.d.site_xmat[self.site].reshape(3, 3)
            p_b = R0.T @ (p - p0)
            R_b = R0.T @ R
            q = np.empty(4)
            mujoco.mju_mat2Quat(q, np.ascontiguousarray(R_b).ravel())
            T_b = np.eye(4, dtype=np.float64)
            T_b[:3, :3] = R_b
            T_b[:3, 3] = p_b
            x, y, yaw = self.base_pose()
            return {"tcpInBase": {"p": p_b.tolist(), "q": q.tolist()},
                    "tcp": T_b.tolist(),
                    "odometry": {"x": x, "y": y, "yaw": yaw, "sigma": {"pos": 0.0, "yaw": 0.0}},
                    "tcpAtTarget": self.arm_goal is not None and bool(np.linalg.norm(p - self.arm_goal[0]) <= ARM_AT_TARGET_M)
                    and bool(np.linalg.norm(_rotvec(self.arm_goal[1] @ R.T)) <= ARM_AT_TARGET_RAD),
                    "stamp": float(self.d.time), "episode": self.episode, "joints": self.joints(),
                    "grippers": {"gripper": g}, "gripper": g, "ee_contact": self.ee_contact(),
                    **self.step_metadata()}
        g_left = self._gr1_gripper_entry("left")
        g_right = self._gr1_gripper_entry("right")
        grippers = {"left": g_left, "right": g_right}
        if g_left["holding"] is True or g_right["holding"] is True:
            agg_holding: bool | None = True
        elif g_left["holding"] is False and g_right["holding"] is False:
            agg_holding = False
        else:
            agg_holding = None
        agg_state = (
            g_left["state"]
            if g_left["state"] == g_right["state"]
            else (g_left["state"] or g_right["state"])
        )
        left_tcp = self._tcp_pose_base("left")
        right_tcp = self._tcp_pose_base("right")
        x, y, yaw = self.base_pose()
        return {
            "stamp": float(self.d.time),
            "episode": self.episode,
            "joints": self.joints(),
            "grippers": grippers,
            "gripper_left": g_left,
            "gripper_right": g_right,
            "gripper": {"state": agg_state, "holding": agg_holding, "left": g_left, "right": g_right},
            "left_tcp": left_tcp,
            "right_tcp": right_tcp,
            "tcp_left": left_tcp,
            "tcp_right": right_tcp,
            "odometry": {"x": x, "y": y, "yaw": yaw, "sigma": {"pos": 0.0, "yaw": 0.0}},
            **self.step_metadata(),
        }

    def camera_fovy(self, cam: str) -> float:
        return float(self.m.cam_fovy[self.m.camera(cam).id])

    def kinematics(self) -> dict:
        """Robot kinematics packet: joint encoders and the official cameras' poses relative to the reference camera
        and to the robot base frame (OpenCV axes) at this sample."""
        p0, R0 = self._base_frame() if self.is_gr1 else self._tcp_base_frame()
        T_base_world = np.eye(4, dtype=np.float64)
        T_base_world[:3, :3] = R0.T
        T_base_world[:3, 3] = -R0.T @ p0
        poses = {}
        for c in self.cameras:
            cid = self.m.camera(c).id
            pose = np.eye(4)
            pose[:3, :3] = self.d.cam_xmat[cid].reshape(3, 3) @ np.diag([1.0, -1.0, -1.0])  # MuJoCo -> OpenCV axes
            pose[:3, 3] = self.d.cam_xpos[cid]
            poses[c] = pose
        ref = next(iter(self.cameras))
        inv = np.linalg.inv(poses[ref])
        joint_limits = {}
        initial_joints = {}
        joint_names = (
            list(self.real_joints)
            if self.is_gr1
            else list(getattr(self.arm_ctrls.get("right"), "joint_names", None) or self.real_joints)
        )
        init_q = getattr(self, "_init_qpos", None)
        for name in joint_names:
            try:
                jid = self.m.joint(name).id
            except Exception:
                continue
            if self.m.jnt_limited[jid]:
                joint_limits[name] = [float(self.m.jnt_range[jid, 0]), float(self.m.jnt_range[jid, 1])]
            if init_q is not None:
                initial_joints[name] = float(init_q[self.m.jnt_qposadr[jid]])
        return {"stamp": float(self.d.time), "reference_camera": ref, "calibration_source": "rig_calibration",
                "camera_axes": "opencv_x_right_y_down_z_forward", "joint_encoders": self.joints(),
                "joint_limits": joint_limits,
                "initial_joints": initial_joints,
                "views": {c: {"camera_to_reference": np.round(inv @ poses[c], 12).tolist(),
                              "camera_to_base": np.round(T_base_world @ poses[c], 12).tolist(),
                              "fovy": self.camera_fovy(c),
                              "width": w, "height": h}
                          for c, (w, h) in self.cameras.items()}}

    def sensors(self) -> dict:
        x, y, yaw = self.base_pose()
        frame = self.proprioception()
        frame["odometry"] = {"x": x, "y": y, "yaw": yaw, "sigma": {"pos": 0.0, "yaw": 0.0}}
        frame["cameras"] = [{"id": c, "intrinsics": {"width": w, "height": h, "fovy": self.camera_fovy(c)}}
                            for c, (w, h) in self.cameras.items()]
        frame["imaging"], frame["masks"] = "rgbd", False
        frame.update(self.step_metadata())
        return frame

    def telemetry(self, body) -> None:
        self.telemetry_frames += 1

    # ---- imaging: the official observation ---------------------------------------------------------------------
    def configure_t4_camera(self, renderer):
        """Read depth from the opaque pass and select the reference raster sample."""
        rgb = os.environ.get("RC_T4_RGB", "legacy")
        if rgb not in {"legacy", "material", "quality", "msaa4"}:
            raise ValueError("RC_T4_RGB must be legacy, material, quality or msaa4")
        renderer.resolve_shininess = rgb != "legacy" and bool(np.any(self.m.mat_shininess < 0))
        renderer.msaa4 = rgb == "msaa4"
        renderer.supersample_rgb = rgb in {"quality", "msaa4"}
        if renderer.supersample_rgb and os.environ.get("STEWARD_T4_RGB_SSAA", "1") != "1":
            raise ValueError("RC_T4_RGB=quality or msaa4 already supersamples the color pass")
        mode = os.environ.get("RC_T4_DEPTH_SAMPLE", "auto" if renderer.supersample_rgb else "legacy")
        if renderer.supersample_rgb and mode == "legacy":
            raise ValueError("RC_T4_RGB=quality or msaa4 needs independent RGB-pass depth")
        if mode not in {"auto", "legacy", "center", "mesa4"}:
            raise ValueError("RC_T4_DEPTH_SAMPLE must be auto, legacy, center or mesa4")
        if mode == "legacy":
            renderer.rgb_depth_sample = None
            return
        from steward_npu.renderer_tex.mujoco_gl import shading_mode

        if shading_mode() != "gouraud":
            raise ValueError("RC_T4_DEPTH_SAMPLE requires T4 Gouraud")
        if mode == "auto":
            mesa = os.environ.get("MUJOCO_GL", "").lower() == "osmesa"
            mode = "mesa4" if mesa and self.m.vis.quality.offsamples == 4 else "center"
        renderer.rgb_depth_sample = (.375, .875) if mode == "mesa4" else (.5, .5)

    def adapt_t4_depth(self, renderer, metres):
        """Intersect only missed depth rays with the sky cylinder."""
        if not np.any(self.m.tex_type == mujoco.mjtTexture.mjTEXTURE_SKYBOX):
            return metres
        if getattr(renderer, "rgb_depth_sample", None) is not None:
            missing = renderer.rgb_depth_misses()
        else:
            renderer.enable_segmentation_rendering()
            try:
                missing = renderer.render()[..., 1] == -1
            finally:
                renderer.disable_segmentation_rendering()
        if not missing.any():
            return metres
        from steward_npu.renderer_tex.scene_export import camera_from_scene

        h, w = metres.shape
        intrinsics, pose, _, far = camera_from_scene(renderer.scene, w, h)
        sample = getattr(renderer, "rgb_depth_sample", None)
        if sample is not None:
            fx, fy, cx, cy = intrinsics
            intrinsics = fx, fy, cx + .5 - sample[0], cy + .5 - sample[1]
        return _skybox_depth(metres, missing, intrinsics, pose, far, self.m.vis.quality.numslices)

    def image(self, cam: str):
        """(rgb uint8 HxWx3 top row first, depth metres HxW) of an official camera at its configured size."""
        if cam not in self.cameras:
            raise KeyError(f"no camera {cam!r}; official cameras: {list(self.cameras)}")
        if self.renderer is not None:
            rgb, metres = rf.render_step_camera(self, cam)
            return np.ascontiguousarray(rgb, dtype=np.uint8), np.asarray(metres, dtype=np.float64)
        from robosuite import macros
        from robosuite.utils.camera_utils import get_real_depth_map

        flip = macros.IMAGE_CONVENTION == "opengl"  # robosuite's default convention stores the bottom row first
        rgb, raw = self.deferred.read(cam)
        depth = get_real_depth_map(self.env.sim, raw)[..., 0]
        if flip:
            rgb, depth = rgb[::-1], depth[::-1]
        return np.ascontiguousarray(rgb), np.asarray(depth, dtype=np.float64)

    def rgbd(self, cam) -> bytes:
        cam = cam or self.env.camera_names[0]
        rgb, metres = self.image(cam)
        mm = np.rint(metres * 1000.0)
        depth_mm = np.where((mm > 0) & (mm <= 65535), mm, 0).astype(np.uint16)  # uint16 mm; 0 = outside its range
        header = self.sensors()
        header.pop("imaging", None)
        buf = io.BytesIO()
        np.savez_compressed(buf, camera=np.array(cam), rgb=rgb, depth=depth_mm, fovy=np.float32(self.camera_fovy(cam)),
                            header=np.array(json.dumps(header)))
        return buf.getvalue()

    def camera_png(self, cam, width=None, height=None) -> bytes:
        from PIL import Image

        rgb, _ = self.image(cam or self.env.camera_names[0])
        img = Image.fromarray(rgb)
        width, height = int(width or img.size[0]), int(height or img.size[1])  # default: the official size
        if img.size != (width, height):  # the official image, resized for the caller; nothing is re-rendered
            img = img.resize((width, height))
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        return buf.getvalue()

    # ---- commands: Steward targets -> the official action --------------------------------------------------------
    def _fk_gr1_site(self, side: str, overrides: dict[str, float]) -> tuple[np.ndarray, np.ndarray]:
        self._fk_d.qpos[:] = self.d.qpos
        for i, jn in enumerate(self.torso_joints):
            self._fk_d.qpos[self.jnt_qadr[jn]] = float(self.torso_goal[i])
        for name, val in overrides.items():
            lo, hi = self.jnt_lim[name]
            self._fk_d.qpos[self.jnt_qadr[name]] = min(max(float(val), lo), hi) if math.isfinite(lo) and math.isfinite(hi) else float(val)
        mujoco.mj_kinematics(self.m, self._fk_d)
        sid = self.sites[side]
        return self._fk_d.site_xpos[sid].copy(), self._fk_d.site_xmat[sid].reshape(3, 3).copy()

    def _parse_grip_val(self, val, key: str) -> bool:
        if val == "open":
            return False
        if val == "close":
            return True
        raise Unsupported(f"{key}: expected 'open' or 'close', got {val!r}")

    def _normalize_hold_scope(self, val, key: str) -> str:
        if val is True or val == "all":
            return "all"
        if val in ("arm", "base", "torso", "head"):
            return str(val)
        raise Unsupported(f"{key}: expected True, 'all', 'arm', 'base', 'torso', or 'head', got {val!r}")

    def _hold_current_pose(self, scope: str = "all") -> None:
        """Clear active arm/base/torso/head targets so subsequent steps hold the current pose cleanly."""
        if scope in ("all", "base"):
            self.base_goal = None
        if scope in ("all", "arm"):
            if self.is_gr1:
                self.arm_goals = {s: None for s in self.arm_sides}
            else:
                self.arm_goal = None
                self.arm_cmd = {}
        if self.is_gr1 and scope in ("all", "torso") and getattr(self, "torso_joints", None):
            self.torso_goal = np.array(
                [float(self.d.qpos[self.jnt_qadr[n]]) for n in self.torso_joints], dtype=float
            )
        if self.is_gr1 and scope in ("all", "head") and getattr(self, "head_joints", None):
            self.head_goal = np.array(
                [float(self.d.qpos[self.jnt_qadr[n]]) for n in self.head_joints], dtype=float
            )

    def _gr1_command(self, cmd: dict) -> dict:
        if not isinstance(cmd, dict):
            raise Unsupported("command body must be a JSON object")
        if set(cmd) == {"tcpHold"}:
            self._hold_current_pose("arm")
            return {"ok": True, "t": float(self.d.time), "gripper_steps_consumed": 0, **self.step_metadata()}
        if "hold" in cmd or "cancel" in cmd:
            extra = sorted(set(cmd) - {"hold", "cancel"})
            if extra:
                raise Unsupported(f"cannot combine hold/cancel with {extra}")
            key = "hold" if "hold" in cmd else "cancel"
            scope = self._normalize_hold_scope(cmd[key], key)
            self._hold_current_pose(scope)
            return {"ok": True, "t": float(self.d.time), "held": scope, "gripper_steps_consumed": 0, **self.step_metadata()}
        allowed = {"tcp_left", "tcp_right", "joints", "base", "gripper", "gripper_left", "gripper_right", "keep_arm"}
        unknown = sorted(set(cmd) - allowed)
        if unknown:
            raise Unsupported(f"not translatable to RoboCasa GR1 action: {unknown}")
        if "keep_arm" in cmd and not isinstance(cmd["keep_arm"], bool):
            raise Unsupported("keep_arm must be a boolean")
        keep_arm = bool(cmd.get("keep_arm", False))

        if "joints" in cmd:
            jdict = cmd["joints"]
            if not isinstance(jdict, dict):
                raise Unsupported("joints must be a mapping")
            bad = sorted(set(jdict) - set(self.jnt_qadr))
            if bad:
                raise Unsupported(f"unknown GR1 joint(s): {bad}")
            per_side: dict[str, dict[str, float]] = {"right": {}, "left": {}}
            for name, raw in jdict.items():
                if not _is_finite_number(raw):
                    raise Unsupported(f"non-finite target for joint {name!r}: {raw!r}")
                val = float(raw)
                lo, hi = self.jnt_lim[name]
                val = min(max(val, lo), hi) if math.isfinite(lo) and math.isfinite(hi) else val
                if name.startswith("gripper0_"):
                    raise Unsupported(f"use 'gripper'/'gripper_left'/'gripper_right' instead of finger joint {name!r}")
                if name in self.torso_joints:
                    self.torso_goal[self.torso_joints.index(name)] = val
                elif name in self.head_joints:
                    self.head_goal[self.head_joints.index(name)] = val
                elif name in self.arm_joint_names["right"]:
                    per_side["right"][name] = val
                elif name in self.arm_joint_names["left"]:
                    per_side["left"][name] = val
            for side in ("right", "left"):
                if per_side[side]:
                    if f"tcp_{side}" in cmd:
                        raise Unsupported(f"cannot combine 'tcp_{side}' with {side}-arm joint targets")
                    self.arm_goals[side] = self._fk_gr1_site(side, per_side[side])

        p0, R0 = self._base_frame()
        bx, by, _byaw = self.base_pose()
        p0_f = np.array([bx, by, self.floor_z], dtype=np.float64)
        cmd_p_locs: list[np.ndarray] = []
        for side in ("left", "right"):
            key = f"tcp_{side}"
            if key in cmd:
                p_loc, R_loc = _parse_tcp_target(cmd[key], key)
                cmd_p_locs.append(p_loc)
                # Preserve GR1's natural forward hand orientation instead of flipping upside-down via tool_down (R[2,2] < 0)
                if R_loc is not None and float(R_loc[2, 2]) < 0.0:
                    R_loc = None
                p_w = p0_f + R0 @ p_loc
                if float(p_w[2]) > self.floor_z + 1.18:
                    # Above waist height, fixed wrist orientation conflicts with shoulder/wrist joint limits;
                    # let OSC_POSE track XYZ freely so the arm lifts cleanly to upper-cabinet/microwave height.
                    R_w = None
                elif R_loc is not None:
                    R_w = R0 @ R_loc
                else:
                    R_w = self.d.site_xmat[self.sites[side]].reshape(3, 3).copy()
                self.arm_goals[side] = (p_w, R_w)

        pitch_idx = next(
            (i for i, jn in enumerate(self.torso_joints) if "waist_pitch" in jn or "torso_pitch" in jn),
            None,
        )
        explicit_pitch = (
            pitch_idx is not None
            and isinstance(cmd.get("joints"), dict)
            and self.torso_joints[pitch_idx] in cmd["joints"]
        )
        if pitch_idx is not None and not explicit_pitch and cmd_p_locs:
            # Universal whole-body reach extension: lean torso forward when a TCP target extends past
            # upright shoulder reach (e.g. over a lower countertop) or dips below waist height.
            max_fwd = max(float(p[0]) for p in cmd_p_locs)
            min_z = min(float(p[2]) for p in cmd_p_locs)
            pitch_des = 0.0
            if max_fwd > 0.46:
                extra_x = max_fwd - 0.44
                pitch_des = max(pitch_des, math.asin(min(0.95, max(0.0, extra_x / 0.44))))
            if min_z < 0.86:
                pitch_des = max(pitch_des, min(0.38, (0.88 - min_z) * 1.4))
            jn = self.torso_joints[pitch_idx]
            lo, hi = self.jnt_lim.get(jn, (-0.5, 0.8))
            if pitch_des > 0.0:
                self.torso_goal[pitch_idx] = min(max(min(pitch_des, 0.78), lo), hi)
            elif max_fwd <= 0.34 and min_z >= 0.90:
                self.torso_goal[pitch_idx] = 0.0

        if "base" in cmd:
            b = cmd["base"]
            if not isinstance(b, (list, tuple)) or len(b) != 3 or not all(_is_finite_number(x) for x in b):
                raise Unsupported("base must be [x, y, yaw] of finite floats")
            self.base_goal = (float(b[0]), float(b[1]), float(b[2]))
            if "tcp_left" not in cmd and "tcp_right" not in cmd and "joints" not in cmd:
                # Pure base move: drop stale world-frame arm goals so raised arms ride with the torso instead of lagging behind.
                self.arm_goals = {s: None for s in self.arm_sides}
                if pitch_idx is not None:
                    self.torso_goal[pitch_idx] = 0.0
        elif "tcp_left" in cmd or "tcp_right" in cmd or "joints" in cmd:
            # Pure arm/joint command: clear any residual base_goal so HYBRID_MOBILE_BASE switches to arm mode (base_mode=-1.0)
            self.base_goal = None

        grip_updates: dict[str, bool] = {}
        if "gripper" in cmd:
            grip = cmd["gripper"]
            if isinstance(grip, dict):
                for gk, gv in grip.items():
                    low = str(gk).lower()
                    if low in ("left", "l", "gripper_left", "left_gripper", "gripper0_left_l_palm"):
                        grip_updates["left"] = self._parse_grip_val(gv, f"gripper.{gk}")
                    elif low in ("right", "r", "gripper_right", "right_gripper", "gripper0_right_r_palm"):
                        grip_updates["right"] = self._parse_grip_val(gv, f"gripper.{gk}")
                    else:
                        raise Unsupported(f"unknown gripper side {gk!r}")
            else:
                v = self._parse_grip_val(grip, "gripper")
                grip_updates["left"] = v
                grip_updates["right"] = v
        for side in ("left", "right"):
            key = f"gripper_{side}"
            if key in cmd:
                val = next(iter(cmd[key].values())) if isinstance(cmd[key], dict) else cmd[key]
                grip_updates[side] = self._parse_grip_val(val, key)

        changed_sides = [s for s, closed in grip_updates.items() if closed != self.closed_sides[s]]
        if grip_updates and not ({"base", "tcp_left", "tcp_right", "joints"} & set(cmd)):
            # Pure gripper command: do not continue driving unfinished prior arm/base targets during settle steps,
            # unless keep_arm=True explicitly preserves the active arm goals.
            self._hold_current_pose("base" if keep_arm else "all")
        for s, closed in grip_updates.items():
            self.closed_sides[s] = closed
        gripper_steps_consumed = 0
        if changed_sides:
            for s in changed_sides:
                self.grip_steps_side[s] = 0
                self.grip_prev_side[s] = self._finger_sum(s)
            has_steps = hasattr(self, "steps")
            steps_before = int(self.steps) if has_steps else 0
            settle_iters = 0
            for _ in range(GRIP_SETTLE_STEPS):
                self.wait_until(None, self.dt, 600.0)
                settle_iters += 1
                if all(self._gr1_finger_settled(s) for s in changed_sides):
                    break
            gripper_steps_consumed = max(0, int(self.steps) - steps_before) if has_steps else settle_iters
        return {"ok": True, "t": float(self.d.time), "gripper_steps_consumed": gripper_steps_consumed,
                **self.step_metadata()}

    def ik_check(self, req: dict) -> dict:
        """Read-only damped-least-squares Jacobian IK check for pose chains in ``_tcp_base_frame()``."""
        if self.is_gr1:
            raise Unsupported("ik_check only implemented for single-arm PandaOmron")
        ctrl = (getattr(self, "arm_ctrls", None) or {}).get("right")
        arm_names = [n for n in getattr(self, "real_joints", []) if "right_joint" in n or "arm_joint" in n]
        if ctrl is not None and getattr(ctrl, "joint_index", None) is not None and len(ctrl.joint_index) > 0:
            qpos_adrs = np.asarray(ctrl.qpos_index, dtype=np.int32)
            dof_adrs = np.asarray(ctrl.joint_index, dtype=np.int32)
            arm_jids = [int(j) for j in range(self.m.njnt) if int(self.m.jnt_qposadr[j]) in set(qpos_adrs.tolist())]
            # Preserve controller ordering of qpos/dof indices.
            j_by_qadr = {int(self.m.jnt_qposadr[j]): int(j) for j in range(self.m.njnt)}
            arm_jids = [j_by_qadr[int(qa)] for qa in qpos_adrs]
        elif arm_names:
            arm_jids = [self.m.joint(n).id for n in arm_names]
            qpos_adrs = np.array([self.m.jnt_qposadr[j] for j in arm_jids], dtype=np.int32)
            dof_adrs = np.array([self.m.jnt_dofadr[j] for j in arm_jids], dtype=np.int32)
        else:
            raise Unsupported("ik_check could not resolve PandaOmron arm joints")

        chains = req.get("chains") or []
        pos_tol = float(req.get("pos_tol_m", 0.015))
        rot_tol_deg = float(req.get("rot_tol_deg", 8.0))
        max_iters = int(req.get("max_iters", 80))
        damping = float(req.get("damping", 0.05))
        max_dq = float(req.get("max_dq", 0.25))

        m = self.m
        jnt_low = np.array([m.jnt_range[j, 0] for j in arm_jids], dtype=np.float64)
        jnt_high = np.array([m.jnt_range[j, 1] for j in arm_jids], dtype=np.float64)
        jnt_span = np.maximum(jnt_high - jnt_low, 1e-6)
        q_mid = 0.5 * (jnt_low + jnt_high)
        init_q_full = getattr(self, "_init_qpos", None)
        init_q_arm = (
            np.asarray(init_q_full[qpos_adrs], dtype=np.float64).copy()
            if init_q_full is not None
            else None
        )
        q_cur_arm = np.asarray(self.d.qpos[qpos_adrs], dtype=np.float64).copy()
        q_pref = (0.75 * init_q_arm + 0.25 * q_mid) if init_q_arm is not None else q_mid
        q_ref_posture = init_q_arm if init_q_arm is not None else q_mid
        n_arm_dof = len(dof_adrs)
        p0, R0 = self._tcp_base_frame()
        scratch = mujoco.MjData(m)
        jacp = np.zeros((3, m.nv), dtype=np.float64)
        jacr = np.zeros((3, m.nv), dtype=np.float64)

        def _run_dls(q_seed: np.ndarray, p_tgt_w: np.ndarray, R_tgt_w: np.ndarray) -> tuple[dict, np.ndarray]:
            scratch.qpos[qpos_adrs] = q_seed
            J_arm = np.zeros((6, n_arm_dof), dtype=np.float64)
            eye_arm = np.eye(n_arm_dof, dtype=np.float64)
            for _ in range(max_iters):
                mujoco.mj_kinematics(m, scratch)
                mujoco.mj_comPos(m, scratch)
                pc = scratch.site_xpos[self.site]
                Rc = scratch.site_xmat[self.site].reshape(3, 3)
                e_pos = p_tgt_w - pc
                e_rot = _rotvec(R_tgt_w @ Rc.T)
                pos_err = float(np.linalg.norm(e_pos))
                rot_err_deg = math.degrees(float(np.linalg.norm(e_rot)))
                if pos_err <= pos_tol * 0.4 and rot_err_deg <= rot_tol_deg * 0.4:
                    break
                mujoco.mj_jacSite(m, scratch, jacp, jacr, self.site)
                J_arm[:3, :] = jacp[:, dof_adrs]
                J_arm[3:, :] = jacr[:, dof_adrs]
                err = np.concatenate([e_pos, e_rot])
                A = J_arm @ J_arm.T + (damping * damping) * np.eye(6, dtype=np.float64)
                dq_task = J_arm.T @ np.linalg.solve(A, err)
                if n_arm_dof > 6:
                    J_pinv_J = J_arm.T @ np.linalg.solve(A, J_arm)
                    dq_null = 0.15 * ((eye_arm - J_pinv_J) @ (q_pref - scratch.qpos[qpos_adrs]))
                    null_norm = float(np.linalg.norm(dq_null))
                    if null_norm > 0.10:
                        dq_null *= 0.10 / null_norm
                    dq = dq_task + dq_null
                else:
                    dq = dq_task
                step_norm = float(np.linalg.norm(dq))
                if step_norm > max_dq:
                    dq *= max_dq / step_norm
                scratch.qpos[qpos_adrs] = np.clip(scratch.qpos[qpos_adrs] + dq, jnt_low, jnt_high)

            mujoco.mj_kinematics(m, scratch)
            mujoco.mj_comPos(m, scratch)
            pc = scratch.site_xpos[self.site]
            Rc = scratch.site_xmat[self.site].reshape(3, 3)
            pos_err = float(np.linalg.norm(p_tgt_w - pc))
            rot_err_deg = math.degrees(float(np.linalg.norm(_rotvec(R_tgt_w @ Rc.T))))
            mujoco.mj_jacSite(m, scratch, jacp, jacr, self.site)
            J_arm[:3, :] = jacp[:, dof_adrs]
            J_arm[3:, :] = jacr[:, dof_adrs]
            manip = math.sqrt(max(0.0, float(np.linalg.det(J_arm @ J_arm.T))))
            q_sol = scratch.qpos[qpos_adrs].copy()
            d_low = (q_sol - jnt_low) / jnt_span
            d_high = (jnt_high - q_sol) / jnt_span
            j_margin = float(np.min(np.minimum(d_low, d_high)))
            posture_cost = float(np.sqrt(np.mean(((q_sol - q_ref_posture) / jnt_span) ** 2)))
            joint_jump = float(np.sqrt(np.mean((q_sol - q_cur_arm) ** 2)))
            return (
                {
                    "reachable": bool(pos_err <= pos_tol and rot_err_deg <= rot_tol_deg),
                    "pos_err_m": round(pos_err, 5),
                    "rot_err_deg": round(rot_err_deg, 2),
                    "manipulability": round(manip, 5),
                    "joint_margin": round(max(0.0, min(0.5, j_margin)), 4),
                    "posture_cost": round(posture_cost, 4),
                    "joint_jump": round(joint_jump, 4),
                },
                q_sol,
            )

        def _solve_one(p_tgt_w: np.ndarray, R_tgt_w: np.ndarray) -> dict:
            res, q_sol = _run_dls(scratch.qpos[qpos_adrs].copy(), p_tgt_w, R_tgt_w)
            used_home_seed = False
            poor_posture = res["reachable"] and (res["joint_margin"] < 0.06 or res["posture_cost"] > 0.26)
            if ((not res["reachable"]) or poor_posture) and init_q_arm is not None:
                res2, q_sol2 = _run_dls(init_q_arm.copy(), p_tgt_w, R_tgt_w)
                if not res["reachable"]:
                    err1 = res["pos_err_m"] + 0.005 * res["rot_err_deg"]
                    err2 = res2["pos_err_m"] + 0.005 * res2["rot_err_deg"]
                    if res2["reachable"] or err2 < err1:
                        res, q_sol = res2, q_sol2
                        used_home_seed = bool(res2["reachable"])
                elif (
                    res2["reachable"]
                    and res2["posture_cost"] + 0.04 < res["posture_cost"]
                    and res2["joint_margin"] >= res["joint_margin"] - 0.01
                ):
                    res, q_sol = res2, q_sol2
                    used_home_seed = True
            res["needs_unwind"] = used_home_seed
            scratch.qpos[qpos_adrs] = q_sol
            return res

        out_chains = []
        for chain in chains:
            scratch.qpos[:] = self.d.qpos[:]
            chain_res = []
            for T_raw in chain:
                T_b = np.asarray(T_raw, dtype=np.float64).reshape(4, 4)
                chain_res.append(_solve_one(p0 + R0 @ T_b[:3, 3], R0 @ T_b[:3, :3]))
            out_chains.append(chain_res)
        return {"results": out_chains}

    def command(self, cmd: dict) -> dict:
        if self.is_gr1:
            return self._gr1_command(cmd)
        if not isinstance(cmd, dict):
            raise Unsupported("command body must be a JSON object")
        if set(cmd) == {"tcpHold"}:
            self._hold_current_pose("arm")
            return {"ok": True, "t": float(self.d.time), "gripper_steps_consumed": 0, **self.step_metadata()}
        if "hold" in cmd or "cancel" in cmd:
            extra = sorted(set(cmd) - {"hold", "cancel"})
            if extra:
                raise Unsupported(f"cannot combine hold/cancel with {extra}")
            key = "hold" if "hold" in cmd else "cancel"
            scope = self._normalize_hold_scope(cmd[key], key)
            self._hold_current_pose(scope)
            return {"ok": True, "t": float(self.d.time), "held": scope, "gripper_steps_consumed": 0,
                    **self.step_metadata()}
        unknown = sorted(set(cmd) - {*PLANAR, "joints", "base", "gripper", "tcp", "keep_arm"})
        joints = dict(cmd.get("joints") or {})
        unknown += sorted(set(joints) - set(PLANAR))
        if unknown:
            raise Unsupported(f"not translatable to RoboCasa's official action: {sorted(set(unknown))}")
        if "keep_arm" in cmd and not isinstance(cmd["keep_arm"], bool):
            raise Unsupported("keep_arm must be a boolean")
        keep_arm = bool(cmd.get("keep_arm", False))
        planar = {k: float(cmd[k]) for k in PLANAR if k in cmd}
        planar.update({k: float(v) for k, v in joints.items()})
        has_tcp = "tcp" in cmd
        if has_tcp and (planar or bool(joints)):
            raise Unsupported("cannot combine 'tcp' with planar/joints arm targets")
        tcp_goal = None
        if has_tcp:
            step = cmd["tcp"]
            if isinstance(step, dict):
                if step.get("action") != "move_tcp" or step.get("frame") != "base":
                    raise Unsupported("Expected absolute move_tcp in base frame")
                if "position" not in step or "orientation" not in step:
                    raise Unsupported("Invalid TCP position or unit quaternion")
                try:
                    p = np.asarray(step["position"], float)
                    q = np.asarray(step["orientation"], float)
                except (TypeError, ValueError) as exc:
                    raise Unsupported(f"Invalid TCP position or unit quaternion: {exc}") from exc
                if (p.shape != (3,) or q.shape != (4,) or not np.isfinite(p).all() or not np.isfinite(q).all()
                        or not abs(np.linalg.norm(q) - 1.0) <= 1e-5):
                    raise Unsupported("Invalid TCP position or unit quaternion")
                rot = np.empty(9)
                mujoco.mju_quat2Mat(rot, q)
                R_b = rot.reshape(3, 3)
            else:
                T = np.asarray(step, dtype=float)
                if T.shape != (4, 4) or not np.all(np.isfinite(T)):
                    raise Unsupported("tcp: expected move_tcp dict or finite 4x4 matrix")
                p, R_b = T[:3, 3], T[:3, :3]
            p0, R0 = self._tcp_base_frame()
            tcp_goal = (p0 + R0 @ p, R0 @ R_b)
        has_arm = bool(planar) or has_tcp
        has_base = "base" in cmd
        # Prevent stale target carryover across actions (e.g. pure base move, pure arm move,
        # or pure gripper close/open running up to GRIP_SETTLE_STEPS internal settle steps),
        # unless a pure-gripper command explicitly requests keep_arm=True to preserve contact.
        preserve_arm = keep_arm and ("gripper" in cmd) and not has_arm and not has_base
        if not has_arm and not preserve_arm:
            self._hold_current_pose("arm")
        if not has_base:
            self._hold_current_pose("base")
        if has_tcp:
            self.arm_cmd = {}
            self.arm_goal = tcp_goal
        elif planar:
            # the tool stays level (pitch 0) until Steward commands a pitch
            v = {**self.virtual_joints(), "wrist_pitch": 0.0, **(self.arm_cmd if self.arm_goal is not None else {}),
                 **planar}
            self.arm_cmd = {k: v[k] for k in PLANAR}
            p0, R0 = self._base_frame()
            p = p0 + R0 @ np.array([self.tool_offset + v["reach"] - self.shift, self.lateral, 0.0])
            p[2] = self.floor_z + v["lift"]
            self.arm_goal = (p, R0 @ _rot_z(v["wrist_yaw"]) @ _rot_y(-v["wrist_pitch"]) @ _rot_x(v["wrist_roll"])
                             @ self.tool_down)
        if has_base:
            self.base_goal = tuple(float(x) for x in cmd["base"])
        gripper_steps_consumed = 0
        if "gripper" in cmd:
            grip = cmd["gripper"]
            closed = (next(iter(grip.values())) if isinstance(grip, dict) else grip) == "close"
            changed = closed != self.closed
            self.closed = closed
            if changed:
                # Steward reads `holding` one clock tick after a gripper command; the command returns when the fingers
                # have stopped (at most GRIP_SETTLE_STEPS official steps, all counted against the episode)
                self.grip_steps = 0
                has_steps = hasattr(self, "steps")
                steps_before = int(self.steps) if has_steps else 0
                settle_iters = 0
                for _ in range(GRIP_SETTLE_STEPS):
                    try:
                        self.wait_until(None, self.dt, 600.0)
                    except EpisodeOver:
                        break
                    settle_iters += 1
                    if self.grip_steps >= 3 and abs(self._gap() - self.gap_prev) < FINGER_SETTLE_M:
                        break
                gripper_steps_consumed = max(0, int(self.steps) - steps_before) if has_steps else settle_iters
        return {"ok": True, "t": float(self.d.time), "gripper_steps_consumed": gripper_steps_consumed,
                **self.step_metadata()}

    def _base_action(self) -> np.ndarray:
        if self.base_goal is None:
            return np.zeros(3)
        x, y, yaw = self.base_pose()
        ex, ey = self.base_goal[0] - x, self.base_goal[1] - y
        eyaw = (self.base_goal[2] - yaw + math.pi) % (2 * math.pi) - math.pi
        if math.hypot(ex, ey) <= BASE_AT_TARGET_M and abs(eyaw) <= BASE_AT_TARGET_RAD:
            self.base_goal = None
            return np.zeros(3)
        c, s = math.cos(yaw), math.sin(yaw)
        return np.array([c * ex + s * ey, -s * ex + c * ey, eyaw]) / self.dt * self.base_scale

    def _arm_action(self, side: str, goal: tuple[np.ndarray, np.ndarray] | None, base_mode: float) -> np.ndarray:
        if goal is None:
            return np.zeros(6)
        p_t, R_t = goal
        ctrl = self.arm_ctrls[side]
        origin = self.arm_origins[side]
        site = self.sites[side]
        po, Ro = self.d.site_xpos[origin], self.d.site_xmat[origin].reshape(3, 3)
        if base_mode > 0 and ctrl.goal_pos is not None:  # "desired": deltas apply to the last goal
            pc, Rc = po + Ro @ ctrl.goal_pos, Ro @ ctrl.goal_ori
        else:  # "achieved": deltas apply to the achieved pose
            pc, Rc = self.d.site_xpos[site], self.d.site_xmat[site].reshape(3, 3)
        rot_err = np.zeros(3) if R_t is None else (Ro.T @ _rotvec(R_t @ Rc.T))
        return np.concatenate([Ro.T @ (p_t - pc), rot_err]) * self.arm_scales[side]

    def _action(self) -> np.ndarray:
        """One official RoboCasa HYBRID_MOBILE_BASE action built with composite_controller.create_action_vector."""
        base = self._base_action()
        base_mode = 1.0 if np.any(base != 0.0) else -1.0
        if not self.is_gr1:
            arm = self._arm_action("right", self.arm_goal, base_mode)
            grip = 0.0 if self.closed is None else 1.0 if self.closed else -1.0
            return self.cc.create_action_vector({"right": arm, "right_gripper": np.array([grip]),
                                                 "base": base, "torso": np.zeros(1), "base_mode": base_mode})
        parts: dict = {"base": base, "base_mode": base_mode}
        for s in self.arm_sides:
            parts[s] = self._arm_action(s, self.arm_goals[s], base_mode)
            dim = int(self.env.robots[0].gripper[s].dof)
            c_state = self.closed_sides[s]
            if c_state is None:
                parts[f"{s}_gripper"] = np.zeros(dim)
            elif c_state:
                parts[f"{s}_gripper"] = np.ones(dim)
            else:
                parts[f"{s}_gripper"] = np.zeros(dim)
        if self.torso_ctrl is not None and self.torso_joints:
            q_torso = np.array([float(self.d.qpos[self.jnt_qadr[n]]) for n in self.torso_joints], dtype=float)
            parts["torso"] = np.clip((self.torso_goal - q_torso) / self.torso_out_max, -1.0, 1.0)
        if self.head_ctrl is not None and self.head_joints:
            q_head = np.array([float(self.d.qpos[self.jnt_qadr[n]]) for n in self.head_joints], dtype=float)
            parts["head"] = np.clip((self.head_goal - q_head) / self.head_out_max, -1.0, 1.0)
        return self.cc.create_action_vector(parts)

    def _moving(self) -> bool:
        """The robot is commanded to move in the step about to be taken (see STEP_COUNT)."""
        if self.is_gr1:
            if any(not self._gr1_finger_settled(s) for s in self.arm_sides):
                return True
        elif self.grip_steps < 3:
            return True
        if self.base_goal is not None:
            x, y, yaw = self.base_pose()
            eyaw = (self.base_goal[2] - yaw + math.pi) % (2 * math.pi) - math.pi
            if math.hypot(self.base_goal[0] - x, self.base_goal[1] - y) > BASE_AT_TARGET_M or abs(eyaw) > BASE_AT_TARGET_RAD:
                return True
        if not self.is_gr1:
            if self.arm_goal is None:
                return False
            p_t, R_t = self.arm_goal
            pc, Rc = self.d.site_xpos[self.site], self.d.site_xmat[self.site].reshape(3, 3)
            return bool(np.linalg.norm(p_t - pc) > ARM_AT_TARGET_M or np.linalg.norm(_rotvec(R_t @ Rc.T)) > ARM_AT_TARGET_RAD)
        for s, goal in self.arm_goals.items():
            if goal is None:
                continue
            p_t, R_t = goal
            pc, Rc = self.d.site_xpos[self.sites[s]], self.d.site_xmat[self.sites[s]].reshape(3, 3)
            if np.linalg.norm(p_t - pc) > ARM_AT_TARGET_M or (R_t is not None and np.linalg.norm(_rotvec(R_t @ Rc.T)) > ARM_AT_TARGET_RAD):
                return True
        for jnames, goal in ((self.torso_joints, self.torso_goal), (self.head_joints, self.head_goal)):
            for i, n in enumerate(jnames):
                if abs(float(goal[i]) - float(self.d.qpos[self.jnt_qadr[n]])) > ARM_AT_TARGET_RAD:
                    return True
        return False

    def wait_until(self, until, seconds, wall_timeout) -> float:
        """Advance the episode in whole official control steps (env.step), lockstep with Steward's clock."""
        target = (self.d.time if until is None else until) + seconds
        deadline = time.monotonic() + wall_timeout
        while self.d.time < target - 1e-9:
            if (self.steps >= self.horizon_steps or self.success_step is not None
                    or self.sim_steps >= self.horizon_steps * IDLE_HORIZON_FACTOR):
                self._dump()  # RoboCasa's rollout (utils/eval_utils.py) stops at the horizon or the first success
                raise EpisodeOver(f"episode over at step {self.steps} (horizon {self.horizon_steps}, "
                                  f"success {self.success_step is not None})")
            moving = self._moving()
            if self.is_gr1:
                for s in self.arm_sides:
                    self.grip_prev_side[s] = self._finger_sum(s)
            else:
                self.gap_prev = self._gap()
            self.obs, _r, _done, _info = self.env.step(self._action())
            self.sim_steps += 1
            if self.is_gr1:
                for s in self.arm_sides:
                    self.grip_steps_side[s] += 1
            else:
                self.grip_steps += 1
            if STEP_COUNT == "all" or moving:
                self.steps += 1
            self._score()
            if self.frame_dt > 0 and self.d.time >= self.next_frame:
                self._frame()
            if time.monotonic() > deadline:
                self._dump()
                raise TimeoutError("clock wait timed out")
        self._dump()
        return float(self.d.time)

    # ---- evaluator channel (never on the robot port) -----------------------------------------------------------
    def _score(self) -> None:
        ok = bool(self.env._check_success())  # RoboCasa's success check, once per env.step
        if ok and self.success_step is None:
            self.success_step = self.steps
        if ok != self.success_now:
            self.success_now = ok
            self._dump()

    def _dump(self) -> None:
        self.sink.write({
            "task": self.task, "split": self.split, "seed": self.seed, **self.scene, "lang": self.instruction,
            "robot": ROBOT_UID_BY_KEY[self.robot_key],
            "horizon_steps": self.horizon_steps, "control_freq": self.env.control_freq, "steps": self.steps,
            "sim_steps": self.sim_steps, "step_count": STEP_COUNT,
            "camera_size": [list(v) for v in self.cameras.values()][0],
            "official_camera_size": set(self.cameras.values()) == {OFFICIAL_SIZE},
            "sim_t": round(float(self.d.time), 3), "success_now": self.success_now,
            "success": self.success_step is not None, "success_step": self.success_step,
            "n_frames": self.n_frames, "telemetry_frames": self.telemetry_frames, "body": self.body,
            "renderer": rf.effective_renderer(self),
            "renderer_runtime": getattr(self.renderer, "info", None),
            "official_comparable": renderer_choice() == "native" and STEP_COUNT == "all"})

    def _frame(self) -> None:
        from PIL import Image

        self.next_frame = float(self.d.time) + self.frame_dt
        row = np.concatenate([self.image(c)[0] for c in self.cameras], 1)
        Image.fromarray(row).save(os.path.join(self.out, "frames", f"{self.n_frames:05d}.jpg"), quality=90)
        self.n_frames += 1


# ---- HTTP robot port ------------------------------------------------------------------------------------------
def serve(backend, host: str, port: int, banner: str = "") -> None:
    def wait(q, b):
        b = b or {}
        t = backend.wait_until(float(b["until"]) if "until" in b else None, float(b.get("seconds", 0.0)),
                               float(b.get("timeoutS", 5.0)))
        return {"t": t, **backend.step_metadata()}

    def telemetry(q, b):
        backend.telemetry(b)
        return {"accepted": True}

    routes = {
        ("GET", "/identity"): lambda q, b: backend.identity(),
        ("GET", "/sensors"): lambda q, b: backend.sensors(),
        ("GET", "/sensors/proprioception"): lambda q, b: backend.proprioception(),
        ("GET", "/sensors/kinematics"): lambda q, b: backend.kinematics(),
        ("GET", "/sensors/rgbd"): lambda q, b: (backend.rgbd(q.get("camera")), "application/octet-stream"),
        ("GET", "/camera/rgb"): lambda q, b: (backend.camera_png(q.get("camera"), q.get("width"), q.get("height")),
                                              "image/png"),
        ("POST", "/ik"): lambda q, b: backend.ik_check(b or {}),
        ("POST", "/command"): lambda q, b: backend.command(b or {}),
        ("POST", "/telemetry"): telemetry,
        ("POST", "/clock/wait"): wait,
        ("POST", "/clock/release"): lambda q, b: {"ok": True},
        ("POST", "/clock/renew"): lambda q, b: {"ok": True},
    }

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def _send(self, status, body, ctype):
            self.send_response(status)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _handle(self, method):
            url = urlparse(self.path)
            q = {k: v[0] for k, v in parse_qs(url.query).items()}
            n = int(self.headers.get("Content-Length") or 0)
            b = json.loads(self.rfile.read(n) or b"null") if n else None
            fn = routes.get((method, url.path))
            if fn is None:
                return self._send(404, json.dumps({"error": f"no route {method} {url.path}"}).encode(), "application/json")
            try:
                out = fn(q, b)
            except TimeoutError as exc:
                return self._send(504, json.dumps({"error": str(exc)}).encode(), "application/json")
            except Unsupported as exc:
                return self._send(400, json.dumps({"error": str(exc)}).encode(), "application/json")
            except EpisodeOver as exc:
                return self._send(409, json.dumps({"error": str(exc)}).encode(), "application/json")
            except KeyError as exc:
                return self._send(404, json.dumps({"error": str(exc)}).encode(), "application/json")
            except Exception as exc:  # noqa: BLE001
                return self._send(500, json.dumps({"error": repr(exc)[:500]}).encode(), "application/json")
            if isinstance(out, tuple):
                return self._send(200, out[0], out[1])
            self._send(200, json.dumps(out).encode(), "application/json")

        def do_GET(self):
            self._handle("GET")

        def do_POST(self):
            self._handle("POST")

    server = HTTPServer((host, port), Handler)  # single thread: the GL context belongs to this thread
    print(f"robot port up on {host}:{server.server_port} {banner}", flush=True)
    server.serve_forever()



def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--task", required=True, help="RoboCasa task (env) name, e.g. PickPlaceCounterToSink")
    ap.add_argument("--robot", choices=["panda_omron", "gr1"], default=None, help="RoboCasa robot (default: panda_omron)")
    ap.add_argument("--split", default="target", choices=SPLITS, help="RoboCasa evaluation split")
    ap.add_argument("--seed", type=int, default=0, help="passed unchanged to create_env (episode scene sample)")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=20941)
    ap.add_argument("--out", required=True, help="directory for eval.json, the episode record and evaluation frames")
    ap.add_argument("--replay", default="", help="run directory of a recorded episode (ep_meta.json, model.xml, "
                    "state0.npy): rebuild exactly that episode")
    args = ap.parse_args()
    bot = RoboCasaPort(args.task, args.split, args.seed, args.out, float(os.environ.get("RC_FRAME_DT", "0.25")),
                       args.replay, robot=args.robot)
    serve(bot, args.host, args.port, banner=f"task={args.task} robot={bot.robot_key} split={args.split} seed={args.seed} "
                                             f"body={bot.body} lang={bot.instruction!r}")


if __name__ == "__main__":
    main()
