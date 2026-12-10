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
  STEWARD_BENCH_RENDERER [native]         native | npu_tex | tex_lit | torch_render | module:factory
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

import mujoco
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
_ROBOT_PORTS = os.path.join(os.path.dirname(HERE), "robot_ports")
if os.path.isdir(_ROBOT_PORTS) and _ROBOT_PORTS not in sys.path:
    sys.path.insert(0, _ROBOT_PORTS)
import renderer_factory as rf  # noqa: E402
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
# choice, not part of the task. Unset = create_env's default.
CAMERA_SIZE = int(os.environ.get("RC_CAMERA_SIZE", "0"))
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
    return rf.load_mujoco_renderer(port, hide_groups=(0,), hide_sites=False)


def make_env(task: str, split: str, seed: int):
    """RoboCasa's own create_env with the official split. With a non-native renderer, robosuite's offscreen
    renderer and camera observations are switched off in the robosuite.make call that create_env makes; every other
    argument is create_env's own."""
    import robosuite
    from robocasa.utils.env_utils import create_env

    size = {"camera_widths": CAMERA_SIZE, "camera_heights": CAMERA_SIZE} if CAMERA_SIZE else {}
    if renderer_choice() == "native":
        return create_env(env_name=task, split=split, seed=seed, camera_depths=True, **size)
    make = robosuite.make

    def make_without_gl(**kw):
        kw.update(has_offscreen_renderer=False, use_camera_obs=False)
        return make(**kw)

    robosuite.make = make_without_gl
    try:
        return create_env(env_name=task, split=split, seed=seed, camera_depths=True, **size)
    finally:
        robosuite.make = make


class EvalSink:
    """Evaluator channel: one JSON line per record to $STEWARD_EVAL_FD, else <out>/eval.json (replaced)."""

    def __init__(self, out: str):
        self.out = out
        fd = os.environ.get("STEWARD_EVAL_FD")
        self.f = os.fdopen(int(fd), "w", buffering=1) if fd else None

    def write(self, rec: dict) -> None:
        if self.f is not None:
            try:
                self.f.write(json.dumps(rec) + "\n")
            except OSError:
                pass
            return
        tmp = os.path.join(self.out, "eval.json.tmp")
        with open(tmp, "w") as f:
            json.dump(rec, f, indent=1)
        os.replace(tmp, os.path.join(self.out, "eval.json"))


class RoboCasaPort:
    """Translator between Steward's robot port and one official RoboCasa episode (official controller, cameras)."""

    def __init__(self, task: str, split: str, seed: int, out: str, frame_dt: float = 0.25, replay: str = ""):
        if split not in SPLITS:
            raise ValueError(f"split must be one of {SPLITS}")
        self.task, self.split, self.seed, self.out, self.frame_dt = task, split, seed, out, frame_dt
        os.makedirs(out, exist_ok=True)
        self.env = make_env(task, split, seed)  # RoboCasa's own builder, official split, official depth switch
        if replay:
            self.obs = self._reset_to(replay)
        else:
            self.obs = self.env.reset()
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
        robot = self.env.robots[0]
        self.cc = robot.composite_controller
        self.arm_ctrl = robot.part_controllers["right"]
        self.arm_scale = np.asarray(self.arm_ctrl.input_max, float) / np.asarray(self.arm_ctrl.output_max, float)
        self.base_ctrl = robot.part_controllers["base"]
        self.base_scale = np.asarray(self.base_ctrl.input_max, float) / np.asarray(self.base_ctrl.output_max, float)
        self.base_body = m.body("mobilebase0_base").id
        # the OSC controller's input frame ("base"): the site composite_controller.update_state() gives it as origin
        self.arm_origin = m.site(f"{self.arm_ctrl.naming_prefix}{self.arm_ctrl.part_name}_center").id
        self.site = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "gripper0_right_grip_site")
        self.finger_j = [m.joint("gripper0_right_finger_joint1").id, m.joint("gripper0_right_finger_joint2").id]
        self.floor_z = float(self.d.xpos[self.base_body][2])
        self.arm_goal = None  # (p_world, R_world) of the grip site, from the last planar command
        self.base_goal = None  # (x, y, yaw) of the profile pivot
        self.arm_cmd = {}
        self.closed = None  # no gripper command yet: the gripper action is 0 (robosuite: hold)
        self.telemetry_frames = 0
        self.dt = 1.0 / float(self.env.control_freq)
        self.steps, self.sim_steps = 0, 0  # steps: counted against the horizon; sim_steps: every env.step
        self.grip_steps, self.gap_prev = GRIP_SETTLE_STEPS, 0.0  # control steps since the last gripper change
        from robocasa.utils.dataset_registry_utils import get_task_horizon
        self.horizon_steps = int(get_task_horizon(task))
        self.success_now, self.success_step = False, None
        self.n_frames, self.next_frame = 0, 0.0
        self.sink = EvalSink(out)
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
        return env._get_observations(force_update=True)

    # ---- robot-side state (official proprioception, re-expressed in Steward's planar terms) --------------------
    def _base_frame(self):
        return self.d.xpos[self.base_body].copy(), self.d.xmat[self.base_body].reshape(3, 3).copy()

    def _tcp_base_frame(self):
        p, R = self._base_frame()
        p[:2] = self.base_pose()[:2]
        return p, R

    def base_pose(self):
        """Pose of the profile pivot (a fixed point of mobilebase0_base); a frame change only."""
        p, R = self._base_frame()
        yaw = math.atan2(R[1, 0], R[0, 0])
        return float(p[0]) - SHIFT * math.cos(yaw), float(p[1]) - SHIFT * math.sin(yaw), yaw

    def virtual_joints(self) -> dict:
        p0, R0 = self._base_frame()
        p = R0.T @ (self.d.site_xpos[self.site] - p0)
        Rt = R0.T @ self.d.site_xmat[self.site].reshape(3, 3) @ TOOL_DOWN.T
        return {"lift": float(self.d.site_xpos[self.site][2] - self.floor_z), "reach": float(p[0] + SHIFT - TOOL_OFFSET),
                "wrist_yaw": float(math.atan2(Rt[1, 0], Rt[0, 0])), "wrist_roll": float(math.atan2(Rt[2, 1], Rt[2, 2])),
                "wrist_pitch": float(math.asin(max(-1.0, min(1.0, Rt[2, 0]))))}

    def joints(self) -> dict:
        out = self.virtual_joints()
        for name in REAL_JOINTS:
            out[name] = float(self.d.qpos[self.m.jnt_qposadr[self.m.joint(name).id]])
        return out

    def _gap(self) -> float:
        q = [float(self.d.qpos[self.m.jnt_qposadr[j]]) for j in self.finger_j]
        return abs(q[0]) + abs(q[1])

    def gripper(self) -> dict:
        q = [float(self.d.qpos[self.m.jnt_qposadr[j]]) for j in self.finger_j]
        state = None if self.closed is None else ("closed" if self.closed else "open")  # the last gripper command
        gap = self._gap()
        settled = self.grip_steps >= 3 and abs(gap - self.gap_prev) < FINGER_SETTLE_M
        return {"state": state, "holding": bool(self.closed and settled and gap > FINGER_HOLD_GAP_M), "fingerQpos": q}

    def identity(self) -> dict:
        return {"robotId": "robot-1", "embodiment": PROFILE["id"], "tcpControl": "absolute"}

    def proprioception(self) -> dict:
        g = self.gripper()
        p0, R0 = self._tcp_base_frame()
        p, R = self.d.site_xpos[self.site], self.d.site_xmat[self.site].reshape(3, 3)
        q = np.empty(4)
        mujoco.mju_mat2Quat(q, np.ascontiguousarray(R0.T @ R).ravel())
        return {"tcpInBase": {"p": (R0.T @ (p - p0)).tolist(), "q": q.tolist()},
                "tcpAtTarget": self.arm_goal is not None and bool(np.linalg.norm(p - self.arm_goal[0]) <= ARM_AT_TARGET_M)
                and bool(np.linalg.norm(_rotvec(self.arm_goal[1] @ R.T)) <= ARM_AT_TARGET_RAD),
                "stamp": float(self.d.time), "episode": self.episode, "joints": self.joints(),
                "grippers": {"gripper": g}, "gripper": g}

    def camera_fovy(self, cam: str) -> float:
        return float(self.m.cam_fovy[self.m.camera(cam).id])

    def kinematics(self) -> dict:
        """Robot kinematics packet: joint encoders and the official cameras' poses relative to the reference camera,
        the first official camera (the first camera of the body profile), OpenCV axes, at this sample."""
        poses = {}
        for c in self.cameras:
            cid = self.m.camera(c).id
            pose = np.eye(4)
            pose[:3, :3] = self.d.cam_xmat[cid].reshape(3, 3) @ np.diag([1.0, -1.0, -1.0])  # MuJoCo -> OpenCV axes
            pose[:3, 3] = self.d.cam_xpos[cid]
            poses[c] = pose
        ref = next(iter(self.cameras))
        inv = np.linalg.inv(poses[ref])
        return {"stamp": float(self.d.time), "reference_camera": ref, "calibration_source": "rig_calibration",
                "camera_axes": "opencv_x_right_y_down_z_forward", "joint_encoders": self.joints(),
                "views": {c: {"camera_to_reference": np.round(inv @ poses[c], 12).tolist(), "width": w, "height": h}
                          for c, (w, h) in self.cameras.items()}}

    def sensors(self) -> dict:
        x, y, yaw = self.base_pose()
        frame = self.proprioception()
        frame["odometry"] = {"x": x, "y": y, "yaw": yaw, "sigma": {"pos": 0.0, "yaw": 0.0}}
        frame["cameras"] = [{"id": c, "intrinsics": {"width": w, "height": h, "fovy": self.camera_fovy(c)}}
                            for c, (w, h) in self.cameras.items()]
        frame["imaging"], frame["masks"] = "rgbd", False
        return frame

    def telemetry(self, body) -> None:
        self.telemetry_frames += 1

    # ---- imaging: the official observation ---------------------------------------------------------------------
    def image(self, cam: str):
        """(rgb uint8 HxWx3 top row first, depth metres HxW) of an official camera at its official size."""
        if cam not in self.cameras:
            raise KeyError(f"no camera {cam!r}; official cameras: {list(self.cameras)}")
        if self.renderer is not None:
            w, h = self.cameras[cam]
            rgb, metres = self.renderer.render(cam, w, h)
            return np.ascontiguousarray(rgb, dtype=np.uint8), np.asarray(metres, dtype=np.float64)
        from robosuite import macros
        from robosuite.utils.camera_utils import get_real_depth_map

        flip = macros.IMAGE_CONVENTION == "opengl"  # robosuite's default convention stores the bottom row first
        rgb = self.obs[f"{cam}_image"]
        depth = get_real_depth_map(self.env.sim, self.obs[f"{cam}_depth"])[..., 0]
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

    # ---- commands: Steward's planar targets -> the official action ---------------------------------------------
    def command(self, cmd: dict) -> dict:
        if set(cmd) == {"tcpHold"}:
            self.arm_goal = None
            return {"ok": True, "t": float(self.d.time)}
        if set(cmd) == {"tcp"}:
            step = cmd["tcp"]
            if step["action"] != "move_tcp" or step["frame"] != "base":
                raise Unsupported("Expected absolute move_tcp in base frame")
            p, q = np.asarray(step["position"], float), np.asarray(step["orientation"], float)
            if p.shape != (3,) or q.shape != (4,) or not np.isfinite(p).all() or not abs(np.linalg.norm(q)-1) <= 1e-5:
                raise Unsupported("Invalid TCP position or unit quaternion")
            rot = np.empty(9)
            mujoco.mju_quat2Mat(rot, q)
            p0, R0 = self._tcp_base_frame()
            self.arm_cmd = {}
            self.arm_goal = (p0 + R0 @ p, R0 @ rot.reshape(3, 3))
            return {"ok": True, "t": float(self.d.time)}
        unknown = sorted(set(cmd) - {*PLANAR, "joints", "base", "gripper"})
        joints = dict(cmd.get("joints") or {})
        unknown += sorted(set(joints) - set(PLANAR))
        if unknown:
            raise Unsupported(f"not translatable to RoboCasa's official action: {sorted(set(unknown))}")
        planar = {k: float(cmd[k]) for k in PLANAR if k in cmd}
        planar.update({k: float(v) for k, v in joints.items()})
        if planar:
            # the tool stays level (pitch 0) until Steward commands a pitch
            v = {**self.virtual_joints(), "wrist_pitch": 0.0, **(self.arm_cmd if self.arm_goal is not None else {}),
                 **planar}
            self.arm_cmd = {k: v[k] for k in PLANAR}
            p0, R0 = self._base_frame()
            p = p0 + R0 @ np.array([TOOL_OFFSET + v["reach"] - SHIFT, LATERAL, 0.0])
            p[2] = self.floor_z + v["lift"]
            self.arm_goal = (p, R0 @ _rot_z(v["wrist_yaw"]) @ _rot_y(-v["wrist_pitch"]) @ _rot_x(v["wrist_roll"])
                             @ TOOL_DOWN)
        if "base" in cmd:
            self.base_goal = tuple(float(x) for x in cmd["base"])
        if "gripper" in cmd:
            grip = cmd["gripper"]
            closed = (next(iter(grip.values())) if isinstance(grip, dict) else grip) == "close"
            changed = closed != self.closed
            self.closed = closed
            if changed:
                # Steward reads `holding` one clock tick after a gripper command; the command returns when the fingers
                # have stopped (at most GRIP_SETTLE_STEPS official steps, all counted against the episode)
                self.grip_steps = 0
                for _ in range(GRIP_SETTLE_STEPS):
                    self.wait_until(None, self.dt, 600.0)
                    if self.grip_steps >= 3 and abs(self._gap() - self.gap_prev) < FINGER_SETTLE_M:
                        break
        return {"ok": True, "t": float(self.d.time)}

    def _action(self) -> np.ndarray:
        """One official 12-D HYBRID_MOBILE_BASE action, built with the composite controller's create_action_vector.
        Arm (OSC, input frame "base"): the delta from the controller's reference pose to the commanded grip-site pose,
        scaled by the controller's own input/output ranges (the controller clips to its input range). Base (joint
        velocity): the pivot's pose error divided by one control period, scaled the same way. base_mode: +1 while a
        base error is being sent (robosuite then updates the arm goal w.r.t. the desired goal), else -1. Gripper: +1
        closed, -1 open, 0 before the first gripper command. Torso: 0 (Steward has no torso command)."""
        base = np.zeros(3)
        if self.base_goal is not None:
            x, y, yaw = self.base_pose()
            ex, ey = self.base_goal[0] - x, self.base_goal[1] - y
            eyaw = (self.base_goal[2] - yaw + math.pi) % (2 * math.pi) - math.pi
            c, s = math.cos(yaw), math.sin(yaw)
            base = np.array([c * ex + s * ey, -s * ex + c * ey, eyaw]) / self.dt * self.base_scale
        base_mode = 1.0 if np.any(base != 0.0) else -1.0
        arm = np.zeros(6)
        if self.arm_goal is not None:
            p_t, R_t = self.arm_goal
            po, Ro = self.d.site_xpos[self.arm_origin], self.d.site_xmat[self.arm_origin].reshape(3, 3)
            if base_mode > 0 and self.arm_ctrl.goal_pos is not None:  # "desired": deltas apply to the last goal
                pc, Rc = po + Ro @ self.arm_ctrl.goal_pos, Ro @ self.arm_ctrl.goal_ori
            else:  # "achieved": deltas apply to the achieved pose
                pc, Rc = self.d.site_xpos[self.site], self.d.site_xmat[self.site].reshape(3, 3)
            arm = np.concatenate([Ro.T @ (p_t - pc), Ro.T @ _rotvec(R_t @ Rc.T)]) * self.arm_scale
        grip = 0.0 if self.closed is None else 1.0 if self.closed else -1.0
        return self.cc.create_action_vector({"right": arm, "right_gripper": np.array([grip]),
                                             "base": base, "torso": np.zeros(1), "base_mode": base_mode})

    def _moving(self) -> bool:
        """The robot is commanded to move in the step about to be taken (see STEP_COUNT)."""
        if self.grip_steps < 3:
            return True
        if self.base_goal is not None:
            x, y, yaw = self.base_pose()
            eyaw = (self.base_goal[2] - yaw + math.pi) % (2 * math.pi) - math.pi
            if math.hypot(self.base_goal[0] - x, self.base_goal[1] - y) > BASE_AT_TARGET_M or abs(eyaw) > BASE_AT_TARGET_RAD:
                return True
        if self.arm_goal is None:
            return False
        p_t, R_t = self.arm_goal
        pc, Rc = self.d.site_xpos[self.site], self.d.site_xmat[self.site].reshape(3, 3)
        return bool(np.linalg.norm(p_t - pc) > ARM_AT_TARGET_M or np.linalg.norm(_rotvec(R_t @ Rc.T)) > ARM_AT_TARGET_RAD)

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
            self.gap_prev = self._gap()
            self.obs, _r, _done, _info = self.env.step(self._action())
            self.sim_steps += 1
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
            "horizon_steps": self.horizon_steps, "control_freq": self.env.control_freq, "steps": self.steps,
            "sim_steps": self.sim_steps, "step_count": STEP_COUNT,
            "camera_size": [list(v) for v in self.cameras.values()][0],
            "sim_t": round(float(self.d.time), 3), "success_now": self.success_now,
            "success": self.success_step is not None, "success_step": self.success_step,
            "n_frames": self.n_frames, "telemetry_frames": self.telemetry_frames, "body": PROFILE["id"],
            "renderer": renderer_choice(),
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
        return {"t": backend.wait_until(float(b["until"]) if "until" in b else None, float(b.get("seconds", 0.0)),
                                        float(b.get("timeoutS", 5.0)))}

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
    print(f"robot port up on {host}:{port} {banner}", flush=True)
    server.serve_forever()



def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--task", required=True, help="RoboCasa task (env) name, e.g. PickPlaceCounterToSink")
    ap.add_argument("--split", default="target", choices=SPLITS, help="RoboCasa evaluation split")
    ap.add_argument("--seed", type=int, default=0, help="passed unchanged to create_env (episode scene sample)")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=20941)
    ap.add_argument("--out", required=True, help="directory for eval.json, the episode record and evaluation frames")
    ap.add_argument("--replay", default="", help="run directory of a recorded episode (ep_meta.json, model.xml, "
                    "state0.npy): rebuild exactly that episode")
    args = ap.parse_args()
    bot = RoboCasaPort(args.task, args.split, args.seed, args.out, float(os.environ.get("RC_FRAME_DT", "0.25")),
                       args.replay)
    serve(bot, args.host, args.port, banner=f"task={args.task} split={args.split} seed={args.seed} "
                                             f"body={PROFILE['id']} lang={bot.instruction!r}")


if __name__ == "__main__":
    main()
