"""Steward robot port for SimplerEnv: a translator between Steward's HTTP robot port and one official SimplerEnv
Google Robot visual-matching episode.

The episode is built and reset exactly as SimplerEnv's official evaluator does it
(``simpler_env/evaluation/maniskill2_evaluator.py``: ``build_maniskill2_env(env_name, **additional_env_build_kwargs,
obs_mode="rgbd", robot, sim_freq, control_mode, control_freq, max_episode_steps, scene_name,
camera_cfgs={"add_segmentation": True}, rgb_overlay_path)`` then ``env.reset(options={"robot_init_options": ...,
"obj_init_options": ...})``), with the episode grid of the official scripts:

  coke_h / coke_v / coke_s   scripts/rt1_pick_coke_can_visual_matching.sh  (4 urdf versions x 5 x 5 object positions)
  move_near                  scripts/rt1_move_near_visual_matching.sh       (4 urdf versions x 60 episodes)

The port only translates:

  /sensors, /sensors/rgbd, /camera/rgb   the official observation: ``overhead_camera`` RGB (with SimplerEnv's
                                         real-image overlay) and depth; proprioception (official qpos and tcp_pose)
                                         re-expressed in Steward's planar terms plus the real joints
  /sensors/kinematics                    joint encoders; overhead_camera is the reference camera (single camera)
  /identity                              the real robot: the generated profile of SimplerEnv's Google Robot
  /command                               Steward's planar arm and gripper targets -> the official action
                                         (arm_pd_ee_delta_pose_align ... + gripper_pd_joint_target_delta_pos ...);
                                         a base command that only turns the heading turns the vertical plane the
                                         planar targets are expressed in (the real root stays fixed); a base
                                         translation and anything else are answered with HTTP 400
  /clock/wait                            whole official env.step calls at 3 Hz; after max_episode_steps HTTP 409
  evaluator channel                      info["success"] of every env.step, to $STEWARD_EVAL_FD if set, else
                                         <out>/eval.json (success only in the final record: at max_episode_steps or
                                         on SIGTERM)

The port adds no motion, camera, gain, retry or clamp. ADAPTER_AUDIT.md (staging) lists every translation it makes.

Rendering (``STEWARD_BENCH_RENDERER``):
  native        SAPIEN 2's own renderer: the NVIDIA Vulkan driver on GPU hosts, Mesa lavapipe (CPU Vulkan) on
                CPU-only and NPU hosts (select the driver with ``VK_ICD_FILENAMES``)
  npu_tex       the official camera's textures (Color, Position, Segmentation) drawn on an Ascend NPU by
                ``npu_renderer`` (this directory), over the renderer vendored in ``steward/npu``
                (optional package, NPU hosts) at the camera's own pose, intrinsics and size; SimplerEnv's own
                observation code, overlay included, runs on them unchanged (see RENDERER_INTERFACE.md). Not
                comparable with official native numbers.

Run:  python simplerenv_port.py --key coke_h --idx 12 --port 20961 --out OUT
Environment (defaults in brackets):
  STEWARD_BODY [simplerenv-google-robot]   body profile id
  STEWARD_PROFILE_DIR [auto]               directory holding <id>.yaml; auto = the first ``steward/embodiments/generated``
                                           or ``embodiments/generated`` found walking up from this file
  STEWARD_EVAL_FD [unset]                  evaluator pipe; unset = <out>/eval.json
  SIMPLER_OVERLAY_DIR [<ManiSkill2_real2sim ASSET_DIR>/real_inpainting]   official real-image overlays
  SX_FRAME_DT [0.25]                       sim seconds between evaluation video frames; 0 = no frames
  STEWARD_BENCH_RENDERER [native]          native | npu_tex | tex_lit | torch_render | module:factory
"""
from __future__ import annotations

import argparse
import io
import json
import math
import os
import signal
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from urllib.parse import parse_qs, urlparse

import numpy as np
import sapien.core as sapien
from transforms3d.euler import euler2quat
from transforms3d.quaternions import mat2quat, quat2mat

HERE = os.path.dirname(os.path.abspath(__file__))

# ---- official episode grid (SimplerEnv scripts/*.sh and simpler_env/evaluation) --------------------------------
GOOGLE = dict(robot="google_robot_static", control_freq=3, sim_freq=513, max_episode_steps=80,
              # simpler_env/utils/env/env_builder.py get_robot_control_mode("google_robot_static", ...)
              control_mode="arm_pd_ee_delta_pose_align_interpolate_by_planner_gripper_pd_joint_target_delta_pos_interpolate_by_planner")
URDF_VERSIONS = [None, "recolor_tabletop_visual_matching_1", "recolor_tabletop_visual_matching_2",
                 "recolor_cabinet_visual_matching_1"]  # urdf_version_arr, in script order
COKE_OPTIONS = {"coke_h": "lr_switch", "coke_v": "laid_vertically", "coke_s": "upright"}
KEYS = ("coke_h", "coke_v", "coke_s", "move_near")


def episodes(key: str) -> list[dict]:
    """Episodes of one official script, in the order the script and evaluator loop over them."""
    out = []
    if key in COKE_OPTIONS:  # rt1_pick_coke_can_visual_matching.sh
        for u in URDF_VERSIONS:
            for ox in np.linspace(-0.35, -0.12, 5):  # --obj-init-x -0.35 -0.12 5
                for oy in np.linspace(-0.02, 0.42, 5):  # --obj-init-y -0.02 0.42 5
                    out.append({**GOOGLE, "env_name": "GraspSingleOpenedCokeCanInScene-v0",
                                "scene_name": "google_pick_coke_can_1_v4", "overlay": "google_coke_can_real_eval_1.png",
                                "robot_xy": (0.35, 0.20), "robot_rpy": (0.0, 0.0, 0.0),
                                "obj": {"init_xy": [float(ox), float(oy)]},
                                "kw": {COKE_OPTIONS[key]: True, "urdf_version": u}})
    elif key == "move_near":  # rt1_move_near_visual_matching.sh
        for u in URDF_VERSIONS:
            for e in range(0, 60):  # --obj-variation-mode episode --obj-episode-range 0 60
                out.append({**GOOGLE, "env_name": "MoveNearGoogleBakedTexInScene-v0",
                            "scene_name": "google_pick_coke_can_1_v4", "overlay": "google_move_near_real_eval_1.png",
                            "robot_xy": (0.35, 0.21), "robot_rpy": (0.0, 0.0, -0.09),
                            "obj": {"episode_id": e}, "kw": {"urdf_version": u}})
    else:
        raise KeyError(f"key must be one of {KEYS}")
    return out


def overlay_dir() -> str:
    if os.environ.get("SIMPLER_OVERLAY_DIR"):
        return os.environ["SIMPLER_OVERLAY_DIR"]
    from mani_skill2_real2sim import ASSET_DIR
    return os.path.join(str(ASSET_DIR), "real_inpainting")


def build_env(ep: dict):
    """maniskill2_evaluator.run_maniskill2_eval_single_episode: env build and reset, unchanged."""
    import mani_skill2_real2sim.envs  # noqa: F401  (registers the envs)
    from simpler_env.utils.env.env_builder import build_maniskill2_env

    env = build_maniskill2_env(
        ep["env_name"], **ep["kw"], obs_mode="rgbd", robot=ep["robot"], sim_freq=ep["sim_freq"],
        control_mode=ep["control_mode"], control_freq=ep["control_freq"],
        max_episode_steps=ep["max_episode_steps"] * (IDLE_HORIZON_FACTOR if STEP_COUNT == "motion" else 1),
        scene_name=ep["scene_name"], camera_cfgs={"add_segmentation": True},
        rgb_overlay_path=os.path.join(overlay_dir(), ep["overlay"]))
    # argparse.py: robot_init_quats = (Pose(q=euler2quat(r, p, y)) * Pose(q=robot_init_rot_quat_center)).q, center 0 0 0 1
    q = (sapien.Pose(q=euler2quat(*ep["robot_rpy"])) * sapien.Pose(q=[0, 0, 0, 1])).q
    opts = {"robot_init_options": {"init_xy": np.array(ep["robot_xy"]), "init_rot_quat": q},
            "obj_init_options": ({"init_xy": np.array(ep["obj"]["init_xy"])} if "init_xy" in ep["obj"]
                                 else {"episode_id": ep["obj"]["episode_id"]})}
    obs, _info = env.reset(options=opts)
    return env, obs


# ---- renderer --------------------------------------------------------------------------------------------------
def _parse_renderer_spec(raw: str | None = None) -> tuple[str, str]:
    """Return ``(canonical_mode, raw_spec)``. Lazily uses ``robot_ports.renderer_factory`` if present."""
    spec = (raw if raw is not None else os.environ.get("STEWARD_BENCH_RENDERER", "native")).strip() or "native"
    try:
        import sys

        rp_dir = os.path.join(os.path.dirname(HERE), "robot_ports")
        if rp_dir not in sys.path:
            sys.path.append(rp_dir)
        from renderer_factory import parse_renderer  # type: ignore[import-not-found]
        parsed = parse_renderer(spec)
        if isinstance(parsed, tuple) and len(parsed) == 2:
            kind, canon = parsed
            return ("tex_lit" if kind == "torch_render" else kind), canon
    except Exception:
        pass
    low = spec.lower()
    if low == "native":
        return "native", "native"
    if low in ("npu_tex", "t2", "npu"):
        return "npu_tex", spec
    if low in ("tex_lit", "t3", "lit", "torch_render"):
        return "tex_lit", spec
    if ":" in spec:
        return "plugin", spec
    raise SystemExit(f"STEWARD_BENCH_RENDERER={spec!r}: expected native, npu_tex, tex_lit, torch_render, or module:factory")


def _load_plugin(spec: str, env):
    import importlib
    import inspect

    mod_name, fn_name = spec.split(":", 1)
    fn = getattr(importlib.import_module(mod_name), fn_name)
    sig = inspect.signature(fn)
    params = [p for p in sig.parameters.values()
              if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)]
    if len(params) >= 2:
        return fn(env, list(env.unwrapped._cameras))
    return fn(env)


def renderer_name() -> str:
    mode, spec = _parse_renderer_spec()
    return spec if mode == "plugin" else mode


class NpuRenderCamera:
    """Stands in for one official ManiSkill2 camera (same uid, SAPIEN camera, pose, intrinsics and size); only the
    textures come from the selected renderer. ``get_params`` is the official camera's."""

    def __init__(self, official, renderer):
        self._official, self._renderer = official, renderer
        self.uid, self.camera, self.texture_names = official.uid, official.camera, official.texture_names

    def take_picture(self):
        pass  # drawn on get_images, from the poses of that moment

    def get_images(self, take_picture=False):
        out = self._renderer.render(self.uid) if hasattr(self._renderer, "render") else self._renderer(self.uid)
        if len(out) == 3:
            rgb, depth, actor = out
        else:
            rgb, depth = out
            actor = np.zeros(depth.shape, dtype=np.int32)
        depth = np.asarray(depth, dtype=np.float32)
        h, w = depth.shape
        hit = depth > 0
        images = {}
        if "Color" in self.texture_names:
            color = np.ones((h, w, 4), np.float32)
            color[..., :3] = np.asarray(rgb, dtype=np.float32) / 255.0
            images["Color"] = color
        if "Position" in self.texture_names:
            # SAPIEN's Position texture: camera-space point (OpenGL axes); depth = -z; w = 1 where nothing is hit
            fx, fy, cx, cy = (lambda K: (K[0, 0], K[1, 1], K[0, 2], K[1, 2]))(np.asarray(self.camera.get_intrinsic_matrix()))
            u, v = np.meshgrid(np.arange(w, dtype=np.float32) + 0.5, np.arange(h, dtype=np.float32) + 0.5)
            pos = np.zeros((h, w, 4), np.float32)
            pos[..., 0] = (u - cx) / fx * depth
            pos[..., 1] = -(v - cy) / fy * depth
            pos[..., 2] = -depth
            pos[..., 3] = np.where(hit, 0.0, 1.0)
            images["Position"] = pos
        if "Segmentation" in self.texture_names:
            seg = np.zeros((h, w, 4), np.uint32)
            seg[..., 0] = seg[..., 1] = np.asarray(actor, dtype=np.uint32)  # actor-level ids in both channels
            images["Segmentation"] = seg
        return images

    def get_params(self):
        return self._official.get_params()

    def __getattr__(self, name):
        return getattr(self._official, name)


def _refresh_obs(env):
    import gymnasium as gym

    U = env.unwrapped
    chain, e = [], env
    while isinstance(e, gym.Wrapper):
        chain.append(e)
        e = e.env
    obs = U.get_obs()
    for w in reversed(chain):
        if isinstance(w, gym.ObservationWrapper):
            obs = w.observation(obs)
    return obs


def use_npu_renderer(env, *, mode: str = "npu_tex"):
    """Swap every official camera for its NPU stand-in (``npu_tex`` T2 or ``tex_lit`` T3) and refresh obs."""
    from npu_renderer import Renderer

    U = env.unwrapped
    renderer = Renderer(U, mode=mode, benchmark="simplerenv")
    U._cameras = {uid: NpuRenderCamera(cam, renderer) for uid, cam in U._cameras.items()}
    return renderer, _refresh_obs(env)


def use_plugin_renderer(env, spec: str):
    """Swap every official camera for a ``module:factory`` plugin renderer and refresh obs."""
    U = env.unwrapped
    renderer = _load_plugin(spec, env)
    U._cameras = {uid: NpuRenderCamera(cam, renderer) for uid, cam in U._cameras.items()}
    return renderer, _refresh_obs(env)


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


BODY_ID = os.environ.get("STEWARD_BODY", "simplerenv-google-robot")
PROFILE_PATH = find_profile(BODY_ID)
with open(PROFILE_PATH) as _f:  # generated profiles are JSON text (also valid YAML)
    BODY = json.load(_f)
if BODY.get("id") != BODY_ID:
    raise SystemExit(f"{PROFILE_PATH}: id {BODY.get('id')!r} != {BODY_ID!r}")
if not BODY["base"].get("fixedRoot"):
    raise SystemExit("this port supports the fixed-root Google Robot profile only")
_ARM_P = BODY["arms"][0]
TOOL_OFFSET = float(_ARM_P["tool_offset"])
LATERAL = float(_ARM_P["lateral"])
PIVOT = (float(BODY["base"]["pivot"][0]), float(BODY["base"]["pivot"][1]))
OFFICIAL_CAMERA = "overhead_camera"  # the Google Robot visual-matching observation camera (obs_mode rgbd)
PLANAR = ("lift", "reach", "wrist_yaw", "wrist_roll", "wrist_pitch")  # Steward planar-arm targets this port translates
# Steward turns a fixed root "in place": a base command that only changes the heading. The real root does not
# move; the heading is the direction of the vertical plane the planar-arm targets are expressed in, about the
# profile pivot, and it turns at this rate. A base command that translates is refused.
HEADING_SPEED = 0.8  # rad/s
BASE_TRANSLATION_TOL = 0.02  # m
FINGERS = ("joint_finger_right", "joint_finger_left")
FINGER_EMPTY = 1.07  # rad: where the Google Robot's fingers stop when they close on nothing (measured in this env)
FINGER_MARGIN = 0.08  # rad short of FINGER_EMPTY that counts as stopped on an object
# Step counting. "all" (default): every env.step counts against the official max_episode_steps, as in the official
# evaluator. "motion": a step counts only while the robot is commanded to move (arm short of its target, heading
# turning, gripper changing); steps in which it stands still while Steward observes are simulated but not counted,
# the way the official evaluator does not charge a policy for its inference time. The simulation itself then runs
# for at most IDLE_HORIZON_FACTOR times the official step count. Scores under "motion" are not official numbers.
STEP_COUNT = os.environ.get("SX_STEP_COUNT", "all")
if STEP_COUNT not in ("all", "motion"):
    raise SystemExit(f"SX_STEP_COUNT must be 'all' or 'motion', got {STEP_COUNT!r}")
IDLE_HORIZON_FACTOR = 10
ARM_AT_TARGET_M, ARM_AT_TARGET_RAD = 0.003, 0.02  # pose error under which the arm counts as standing at its target
GRIP_SETTLE_STEPS = 6  # official control steps a gripper command may take before it returns (2 s at 3 Hz)
FINGER_SETTLE = 0.01  # rad: mean finger change over one control step below which the fingers have stopped
TOOL_DOWN = np.array([[-1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, -1.0]])  # TCP approach axis -> world down
EVAL_W, EVAL_H = 320, 256  # overhead camera frame in the evaluation video (official 640x512, halved)


class Unsupported(ValueError):
    """A Steward command with no translation into the official action space (HTTP 400)."""


class EpisodeOver(RuntimeError):
    """The official max_episode_steps are done (HTTP 409)."""


def _rotvec(R):
    """Axis-angle vector of a rotation matrix."""
    from scipy.spatial.transform import Rotation

    return Rotation.from_matrix(np.asarray(R, dtype=float)).as_rotvec()


def _rz(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def _ry(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def _rx(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def _wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


class EvalSink:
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


class SimplerPort:
    """Translator between Steward's robot port and one official SimplerEnv episode (official controller, camera)."""

    def __init__(self, key: str, idx: int, out: str, frame_dt: float = 0.25):
        self.key, self.idx, self.out, self.frame_dt = key, idx, out, frame_dt
        os.makedirs(out, exist_ok=True)
        if frame_dt > 0:
            os.makedirs(os.path.join(out, "frames"), exist_ok=True)
        self.sink = EvalSink(out)
        self.ep = episodes(key)[idx]
        self.env, self.obs = build_env(self.ep)
        self.renderer_mode, self.renderer_spec = _parse_renderer_spec()
        self.renderer = self.renderer_spec if self.renderer_mode == "plugin" else self.renderer_mode
        self.npu_render = None
        if self.renderer_mode in ("npu_tex", "tex_lit"):
            self.npu_render, self.obs = use_npu_renderer(self.env, mode=self.renderer_mode)
        elif self.renderer_mode == "plugin":
            self.npu_render, self.obs = use_plugin_renderer(self.env, self.renderer_spec)
        U = self.U = self.env.unwrapped
        self.S = U._scene
        self.instruction = U.get_language_instruction()
        self.max_steps = int(self.ep["max_episode_steps"])
        self.over = False
        self.dt = 1.0 / float(self.ep["control_freq"])
        self.cam = OFFICIAL_CAMERA
        self.cam_obj = U._cameras[self.cam].camera
        self.robot = U.agent.robot
        self.joint_names = [j.name for j in self.robot.get_active_joints()]
        self.finger_idx = [self.joint_names.index(n) for n in FINGERS]
        root = self.robot.get_pose()  # fixed root (google_robot_static)
        self.root_p, self.root_R = np.asarray(root.p, float), quat2mat(root.q)
        yaw0 = math.atan2(self.root_R[1, 0], self.root_R[0, 0])
        self.R0 = _rz(yaw0)  # Steward's planar frame: the root's heading, about the profile pivot, on the floor
        self.p0 = self.root_p + self.root_R @ np.array([PIVOT[0], PIVOT[1], 0.0])
        self.p0[2] = 0.0
        self.arm_goal, self.arm_cmd = None, {}
        self.grip_steps, self.finger_prev = 2, 0.0  # control steps since the last gripper change; last mean finger q
        self.heading, self.heading_target = 0.0, 0.0  # of the planar-arm plane, relative to the root's own heading
        self.closed, self.grip_pending = False, 0.0
        self.t, self.steps, self.sim_steps = 0.0, 0, 0  # steps: counted against max_steps; sim_steps: every env.step
        self.success_now = False
        self.n_frames, self.next_frame, self.telemetry_frames = 0, 0.0, 0
        if self.frame_dt > 0:
            self._frame()
        self._dump()

    # ---- robot-side state (official proprioception, re-expressed in Steward's planar terms) --------------------
    def _tcp(self):
        tp = np.asarray(self.obs["extra"]["tcp_pose"], float)  # official obs: world p (3) + q wxyz (4)
        return tp[:3], quat2mat(tp[3:])

    def _plane(self) -> np.ndarray:
        """Rotation of the planar-arm plane: the root's heading turned by the commanded heading."""
        return self.R0 @ _rz(self.heading)

    def _arm_goal(self):
        if isinstance(self.arm_goal, tuple):
            return self.arm_goal
        v = self.arm_cmd
        Rp = self._plane()
        p = self.p0 + Rp @ np.array([TOOL_OFFSET + v["reach"], LATERAL, 0.0])
        p[2] = v["lift"]
        return p, Rp @ _rz(v["wrist_yaw"]) @ _ry(-v["wrist_pitch"]) @ _rx(v["wrist_roll"]) @ TOOL_DOWN

    def virtual_joints(self) -> dict:
        p_w, R_w = self._tcp()
        Rp = self._plane()
        p = Rp.T @ (p_w - self.p0)
        Rt = Rp.T @ R_w @ TOOL_DOWN.T
        return {"lift": float(p_w[2]), "reach": float(p[0] - TOOL_OFFSET),
                "wrist_yaw": float(math.atan2(Rt[1, 0], Rt[0, 0])), "wrist_roll": float(math.atan2(Rt[2, 1], Rt[2, 2])),
                "wrist_pitch": float(math.asin(max(-1.0, min(1.0, Rt[2, 0]))))}

    def joints(self) -> dict:
        out = self.virtual_joints()
        out.update({n: float(q) for n, q in zip(self.joint_names, np.asarray(self.obs["agent"]["qpos"], float))})
        return out

    def gripper(self) -> dict:
        """Steward's port protocol reads ``holding`` to tell a grasp from a miss. It is taken from the official
        proprioception only: the gripper is commanded closed, the finger joints have stopped (two control steps after
        the command, mean change under FINGER_SETTLE) and they stopped short of where they meet on nothing."""
        q = np.asarray(self.obs["agent"]["qpos"], float)[self.finger_idx]
        settled = self.grip_steps >= 2 and abs(float(q.mean()) - self.finger_prev) < FINGER_SETTLE
        holding = bool(self.closed and settled and float(q.mean()) < FINGER_EMPTY - FINGER_MARGIN)
        return {"state": "closed" if self.closed else "open", "holding": holding, "fingerQpos": [float(x) for x in q]}

    def identity(self) -> dict:
        return {"robotId": "robot-1", "embodiment": BODY["id"], "tcpControl": "delta"}

    def proprioception(self) -> dict:
        g = self.gripper()
        p, R = self._tcp()
        goal = self._arm_goal() if self.arm_goal is not None else None
        return {"tcpInBase": {"p": (self.root_R.T @ (p - self.root_p)).tolist(),
                              "q": mat2quat(self.root_R.T @ R).tolist()},
                "tcpAtTarget": goal is not None and bool(np.linalg.norm(goal[0] - p) <= ARM_AT_TARGET_M
                    and np.linalg.norm(_rotvec(goal[1] @ R.T)) <= ARM_AT_TARGET_RAD),
                "stamp": float(self.t), "episode": f"simplerenv-{self.key}-{self.idx}", "joints": self.joints(),
                "grippers": {"gripper": g}, "gripper": g}

    def intrinsics(self) -> dict:
        return {"width": int(self.cam_obj.width), "height": int(self.cam_obj.height),
                "fovy": math.degrees(float(self.cam_obj.fovy))}

    def kinematics(self) -> dict:
        """Robot kinematics packet: joint encoders and the official camera, which is its own reference camera."""
        i = self.intrinsics()
        return {"stamp": float(self.t), "reference_camera": self.cam, "calibration_source": "rig_calibration",
                "camera_axes": "opencv_x_right_y_down_z_forward", "joint_encoders": self.joints(),
                "views": {self.cam: {"camera_to_reference": np.eye(4).tolist(), "width": i["width"],
                                     "height": i["height"]}}}

    def sensors(self) -> dict:
        frame = self.proprioception()
        # fixed root: no translation; the yaw is the planar-arm plane's heading in the root's own frame
        frame["odometry"] = {"x": 0.0, "y": 0.0, "yaw": float(self.heading), "sigma": {"pos": 0.0, "yaw": 0.0}}
        frame["cameras"] = [{"id": self.cam, "intrinsics": self.intrinsics()}]
        frame["imaging"], frame["masks"] = "rgbd", False
        return frame

    def telemetry(self, body) -> None:
        self.telemetry_frames += 1

    # ---- imaging: the official observation ---------------------------------------------------------------------
    def image(self, cam):
        cam = cam or self.cam
        if cam != self.cam:
            raise KeyError(f"no camera {cam!r}; official camera: {self.cam}")
        im = self.obs["image"][cam]  # obs_mode rgbd, with SimplerEnv's real-image overlay
        return np.ascontiguousarray(im["rgb"], dtype=np.uint8), np.asarray(im["depth"], dtype=np.float32)[..., 0]

    def rgbd(self, cam) -> bytes:
        rgb, metres = self.image(cam)
        mm = np.rint(metres * 1000.0)
        depth_mm = np.where((mm > 0) & (mm <= 65535), mm, 0).astype(np.uint16)  # uint16 mm; 0 = outside its range
        header = self.sensors()
        header.pop("imaging", None)
        buf = io.BytesIO()
        np.savez_compressed(buf, camera=np.array(self.cam), rgb=rgb, depth=depth_mm,
                            fovy=np.float32(self.intrinsics()["fovy"]), header=np.array(json.dumps(header)))
        return buf.getvalue()

    def camera_png(self, cam, width=None, height=None) -> bytes:
        from PIL import Image

        rgb, _ = self.image(cam)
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
            return {"ok": True, "t": float(self.t)}
        if set(cmd) == {"tcp"}:
            from scipy.spatial.transform import Rotation
            step = cmd["tcp"]
            if step["action"] != "move_tcp_delta" or step["frame"] != "base":
                raise Unsupported("Expected move_tcp_delta in the fixed root frame")
            dp, dr = np.asarray(step["translation"], float), np.asarray(step["rotation"], float)
            if dp.shape != (3,) or dr.shape != (3,) or not (np.isfinite(dp).all() and np.isfinite(dr).all()):
                raise Unsupported("Invalid TCP delta")
            p, R = self._tcp()
            self.arm_cmd = {}
            self.arm_goal = (p + self.root_R @ dp, Rotation.from_rotvec(self.root_R @ dr).as_matrix() @ R)
            return {"ok": True, "t": float(self.t)}
        joints = dict(cmd.get("joints") or {})
        unknown = sorted(set(cmd) - {*PLANAR, "joints", "gripper", "base"}) + sorted(set(joints) - set(PLANAR))
        if unknown:
            raise Unsupported(f"not translatable to SimplerEnv's official action (fixed-root Google Robot, "
                              f"7-D end-effector delta + gripper): {unknown}")
        if "base" in cmd:
            bx, by, byaw = (float(v) for v in cmd["base"])
            if math.hypot(bx, by) > BASE_TRANSLATION_TOL:
                raise Unsupported(f"the root is fixed: a base translation of ({bx:.3f}, {by:.3f}) m is not translatable "
                                  f"to SimplerEnv's official action; only the heading turns")
            self.heading_target = (byaw + math.pi) % (2 * math.pi) - math.pi
            if not self.arm_cmd:  # the arm keeps its planar pose while the plane turns
                self.arm_cmd = {k: self.virtual_joints()[k] for k in PLANAR}
                self.arm_goal = True
        planar = {k: float(cmd[k]) for k in PLANAR if k in cmd}
        planar.update({k: float(v) for k, v in joints.items()})
        if planar:
            v = {**self.virtual_joints(), **self.arm_cmd, **planar}
            self.arm_cmd = {k: v[k] for k in PLANAR}
            self.arm_goal = True
        if "gripper" in cmd:
            g = cmd["gripper"]
            closed = (next(iter(g.values())) if isinstance(g, dict) else g) == "close"
            changed = closed != self.closed
            if changed:
                self.grip_pending = 1.0 if closed else -1.0
                self.grip_steps = 0
            self.closed = closed
            if changed:
                # Steward reads `holding` one clock tick after a gripper command; the official gripper takes several
                # 3 Hz control steps to close. The command therefore returns when the fingers have stopped (at most
                # GRIP_SETTLE_STEPS official steps, all counted against the episode).
                for _ in range(GRIP_SETTLE_STEPS):
                    self.wait_until(None, self.dt, 600.0)
                    q = float(np.asarray(self.obs["agent"]["qpos"], float)[self.finger_idx].mean())
                    if self.grip_steps >= 2 and abs(q - self.finger_prev) < FINGER_SETTLE:
                        break
        return {"ok": True, "t": float(self.t)}

    def _action(self) -> np.ndarray:
        """One official action of arm_pd_ee_delta_pose_align (frame ee_align, normalize_action False: metres and
        axis-angle in the root frame) + gripper_pd_joint_target_delta_pos (normalized). Arm: the delta from the TCP to
        the commanded pose. Gripper: +1 / -1 on the first step after an open/close change, else 0 (the controller
        keeps its last target)."""
        a = np.zeros(7)
        e = (self.heading_target - self.heading + math.pi) % (2 * math.pi) - math.pi
        self.heading += max(-HEADING_SPEED * self.dt, min(HEADING_SPEED * self.dt, e))
        if self.arm_goal is not None:
            p_t, R_t = self._arm_goal()
            p_c, R_c = self._tcp()
            a[:3] = self.root_R.T @ (p_t - p_c)
            a[3:6] = self.root_R.T @ _rotvec(R_t @ R_c.T)
        a[6], self.grip_pending = self.grip_pending, 0.0
        return a

    def _moving(self) -> bool:
        """The robot is commanded to move in the step about to be taken (see STEP_COUNT)."""
        if self.grip_pending or self.grip_steps < 2 or abs(self.heading_target - self.heading) > 1e-3:
            return True
        if self.arm_goal is None:
            return False
        p_t, R_t = self._arm_goal()
        p_c, R_c = self._tcp()
        return bool(np.linalg.norm(p_t - p_c) > ARM_AT_TARGET_M or np.linalg.norm(_rotvec(R_t @ R_c.T)) > ARM_AT_TARGET_RAD)

    def wait_until(self, until, seconds, wall_timeout) -> float:
        """Advance the episode in whole official control steps (env.step at 3 Hz), lockstep with Steward's clock."""
        target = (self.t if until is None else until) + seconds
        deadline = time.monotonic() + wall_timeout
        while self.t < target - 1e-9:
            if self.over:
                self._dump()
                raise EpisodeOver(f"episode over: the official {self.max_steps} control steps are done")
            self.finger_prev = float(np.asarray(self.obs["agent"]["qpos"], float)[self.finger_idx].mean())
            moving = self._moving()
            self.obs, _r, _term, trunc, info = self.env.step(self._action())
            self.sim_steps += 1
            if STEP_COUNT == "all" or moving:
                self.steps += 1
            self.grip_steps += 1
            # the official evaluator stops at truncation (max_episode_steps); success terminations do not stop it
            self.over = bool(np.asarray(trunc).reshape(-1)[0]) or self.steps >= self.max_steps
            self.t = self.sim_steps * self.dt
            self._score(info)
            if self.over:
                self._dump()  # the official endpoint: the score is final
            if self.frame_dt > 0 and self.t >= self.next_frame:
                self._frame()
            if time.monotonic() > deadline:
                self._dump()
                raise TimeoutError("clock wait timed out")
        self._dump()
        return float(self.t)

    # ---- evaluator channel (never on the robot port) ------------------------------------------------------------
    def _score(self, info):
        self.success_now = bool(np.asarray(info.get("success", False)).reshape(-1)[0])

    def _dump(self, final=False):
        final = final or self.over
        rec = {"key": self.key, "idx": self.idx, "env_name": self.ep["env_name"], "kw": self.ep["kw"],
               "lang": self.instruction, "max_steps": self.max_steps, "control_hz": self.ep["control_freq"],
               "steps": self.steps, "sim_steps": self.sim_steps, "step_count": STEP_COUNT,
               "sim_t": round(self.t, 3), "n_frames": self.n_frames,
               "telemetry_frames": self.telemetry_frames, "body": BODY["id"], "renderer": self.renderer,
               "official_comparable": self.renderer == "native" and STEP_COUNT == "all", "wall": time.time()}
        # official score: info["success"] of the final step (the evaluator overwrites it every step until truncation)
        success = {"success": self.success_now}
        if self.sink.f is not None:
            self.sink.write({**rec, **success, "final": final})
            return
        # on disk only the final record carries success (the agent may be able to read the run directory)
        self.sink.write({**rec, **(success if final else {}), "final": final})

    def _frame(self):
        from PIL import Image

        self.next_frame = self.t + self.frame_dt
        Image.fromarray(self.image(None)[0]).resize((EVAL_W, EVAL_H)).save(
            os.path.join(self.out, "frames", f"{self.n_frames:05d}.jpg"), quality=85)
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

    server = HTTPServer((host, port), Handler)  # single thread: the renderer belongs to this thread
    print(f"robot port up on {host}:{port} {banner}", flush=True)
    server.serve_forever()



def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--key", required=True, choices=KEYS)
    ap.add_argument("--idx", type=int, default=0, help="episode index in the official script's order")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=20961)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    bot = SimplerPort(a.key, a.idx, a.out, float(os.environ.get("SX_FRAME_DT", "0.25")))

    def _final(signum, frame):
        bot._dump(final=True)
        if getattr(bot, "npu_render", None) is not None and hasattr(bot.npu_render, "close"):
            try:
                bot.npu_render.close()
            except Exception:
                pass
        os._exit(0)

    signal.signal(signal.SIGTERM, _final)
    serve(bot, a.host, a.port, banner=f"key={a.key} idx={a.idx} body={BODY['id']} lang={bot.instruction!r}")


if __name__ == "__main__":
    main()
