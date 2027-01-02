"""ManiSkill2 robot port: one ManiSkill2 (0.5) task episode behind Steward's HTTP robot port.

The episode is ManiSkill2's own environment (``gym.make(env_id, obs_mode="rgbd", control_mode="pd_ee_delta_pose")``),
``reset(seed=SEED)``, then at most ``max_episode_steps`` (200 for the tabletop tasks) official ``env.step`` calls at the
env's control frequency (20 Hz). Success: ``info["success"]`` of every step (ManiSkill2's ``evaluate()``), on the
evaluator channel only (``<out>/eval.json`` and ``$STEWARD_EVAL_FD``).

Supports fixed-base ``panda`` (``maniskill2-panda``, 7-D action, default ``base_camera``; 100% backward-compatible
standalone or under ``planar_bridge.py``), mobile-base ``fetch`` (``maniskill2-fetch``, 12-D action: 6-D EE delta +
gripper + body + base, default ``fetch_head,fetch_hand``), and ManiSkill2's official ``mobile_panda`` single-arm agent
(``maniskill2-mobile-panda``, 11-D action: 4-D base+torso vel + 6-D EE delta + gripper, default
``overhead_camera_0,overhead_camera_1,overhead_camera_2``) via ``--robot`` or ``MS_ROBOT_UID`` (default ``auto`` from
``env.agent``). Stock ManiSkill2 0.5 tabletop environments bundle Panda/Xmate3, and MS1 mobile environments
(``OpenCabinetDoor-v1``, ``OpenCabinetDrawer-v1``) bundle ``MobilePandaSingleArm``; requesting an unsupported robot
on a task reports a clean diagnostic (or falls back when ``MS_ROBOT_FALLBACK=1``).

Robot routes: as ``libero_port.serve``.
  panda         ``/command`` {"tcp": 4x4 TCP pose (``panda_hand_tcp``) in ``panda_link0``} and/or {"gripper": open|close}.
  fetch         ``/command`` accepts planar (``lift``, ``reach``, ``wrist_yaw``, ``wrist_roll``, ``wrist_pitch``),
                ``joints``, ``base`` (``[x, y, yaw]``), ``tcp`` (in ``base_link``), and ``gripper`` directly; reports live
                ``odometry`` from ``base_link.pose``, virtual + real ``joints``, and ``gripper.holding`` via settled
                finger encoders.
  mobile_panda  same mobile protocol as ``fetch``: ``odometry`` from ``mobile_base.pose``, ``linear_actuator_height``
                torso + holonomic ``[vx, vy, vyaw]`` base velocity, ``right_arm`` TCP pose (``right_panda_hand_tcp`` in
                ``mobile_base``), ``right_gripper`` holding detection, and ``overhead_camera_{0,1,2}`` (400x160).

Cameras (``MS_CAMERAS``, default ``base_camera`` for panda / ``fetch_head,fetch_hand`` for fetch /
``overhead_camera_0,overhead_camera_1,overhead_camera_2`` for mobile_panda): the env's own sensor cameras at ``MS_IMG``
(default ``640x480`` for tabletop/fetch, 0 for mobile_panda to preserve 400x160; 0 keeps the task size), RGB plus depth
(``obs["image"][cam]``), poses from ``obs["camera_param"]`` (``extrinsic_cv``).

Rendering (``STEWARD_BENCH_RENDERER``, default ``native``):
  native          ManiSkill2's own SAPIEN 2 renderer (Vulkan GPU or Mesa lavapipe on CPU/NPU hosts)
  npu_tex         Ascend NPU T2 textured clay via ``simplerenv/npu_renderer`` (``benchmark="maniskill2"``)
  tex_lit         Ascend NPU T3 lit PBR deferred shader (aliases: ``t3``, ``torch_render``)
  module:factory  custom renderer plugin ``factory(env, cameras)`` returning ``.render(cam) -> (rgb, depth[, seg])``

Usage: python maniskill2_port.py --env StackCube-v0 [--robot auto|panda|fetch|mobile_panda] --seed 0 --port 21301 --out RUN
"""
from __future__ import annotations

import argparse
import atexit
import importlib
import inspect
import json
import math
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import libero_port as lb  # noqa: E402
import renderer_factory as rf  # noqa: E402

DEFAULT_BODIES = {
    "panda": "maniskill2-panda",
    "fetch": "maniskill2-fetch",
    "mobile_panda": "maniskill2-mobile-panda",
}
DEFAULT_CAMERAS = {
    "panda": ("base_camera",),
    "fetch": ("fetch_head", "fetch_hand"),
    "mobile_panda": ("overhead_camera_0", "overhead_camera_1", "overhead_camera_2"),
}
OFFICIAL_SIZES = {"panda": (128, 128), "fetch": (128, 128), "mobile_panda": (400, 160)}  # the envs' CameraConfig
BODY = os.environ.get("STEWARD_BODY", "maniskill2-panda")
CAMERAS = tuple(c for c in os.environ.get("MS_CAMERAS", "base_camera").split(",") if c)
PLANAR = ("lift", "reach", "wrist_yaw", "wrist_roll", "wrist_pitch")
FETCH_TOOL_OFFSET = 0.0326
FETCH_LATERAL = 0.0
FETCH_TOOL_DOWN = np.array([[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]], dtype=float)
MOBILE_PANDA_TOOL_OFFSET = 0.0808
MOBILE_PANDA_LATERAL = -0.3012
MOBILE_PANDA_TOOL_DOWN = np.array([[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]], dtype=float)
GRIP_SETTLE_STEPS = 20
FINGER_SETTLE_M = 0.0005
FINGER_HOLD_GAP_M = 0.004
ARM_AT_TARGET_M, ARM_AT_TARGET_RAD = 0.004, 0.025
BASE_AT_TARGET_M, BASE_AT_TARGET_RAD = 0.015, 0.018
STALL_WINDOW = 12
# ManiSkill2 names no task text; the port states each task's goal (its success check) as the instruction
TASK_TEXT = {
    "StackCube-v0": "pick up the red cube and place it on the green cube",
    "LiftCube-v0": "lift the red cube at least 0.2 m",  # LiftCube-v0: the cube 0.2 m up (goal_height) or more
    "PickCube-v0": "pick up the red cube and move it to the green target",
    "OpenCabinetDrawer-v1": "open the cabinet drawer",
    "OpenCabinetDoor-v1": "open the cabinet door",
}


def _rodrigues(axis: np.ndarray, angle: float) -> np.ndarray:
    K = np.array([[0.0, -axis[2], axis[1]], [axis[2], 0.0, -axis[0]], [-axis[1], axis[0], 0.0]])
    return np.eye(3) + math.sin(angle) * K + (1.0 - math.cos(angle)) * (K @ K)


def _wrap_pi(a: float) -> float:
    return (float(a) + math.pi) % (2.0 * math.pi) - math.pi


def _euler_xyz(R: np.ndarray) -> np.ndarray:
    """Intrinsic XYZ Euler angles (Rx(a) @ Ry(b) @ Rz(c))."""
    ry = math.asin(max(-1.0, min(1.0, float(R[0, 2]))))
    rx = math.atan2(float(-R[1, 2]), float(R[2, 2]))
    rz = math.atan2(float(-R[0, 1]), float(R[0, 0]))
    return np.array([rx, ry, rz], dtype=float)


def _scalar(v):
    a = np.asarray(v)
    if a.size != 1:
        return None
    x = a.reshape(-1)[0]
    return bool(x) if isinstance(x, (bool, np.bool_)) else float(x)


class EvalSink:
    """Evaluator channel: writes ``<out>/eval.json`` and streams updates to ``$STEWARD_EVAL_FD`` when unbridged."""

    def __init__(self, out: str, *, bridged: bool = False):
        self.out = out
        fd = None if bridged else os.environ.get("STEWARD_EVAL_FD")
        self.f = os.fdopen(int(fd), "w", buffering=1) if fd else None
        self._last: str | None = None

    def write(self, rec: dict) -> None:
        tmp = os.path.join(self.out, "eval.json.tmp")
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(rec, f, indent=1)
        os.replace(tmp, os.path.join(self.out, "eval.json"))
        if self.f is not None:
            line = {
                "env": rec.get("env"),
                "task": rec.get("task", rec.get("env")),
                "seed": rec.get("seed"),
                "lang": rec.get("lang"),
                "steps": rec.get("steps"),
                "horizon_steps": rec.get("horizon_steps"),
                "success_now": rec.get("success_now"),
                "success_step": rec.get("success_step"),
                "success": bool(rec.get("success")),
                "success_ever": bool(rec.get("success")),
            }
            key = json.dumps(line, sort_keys=True)
            if key != self._last:
                self._last = key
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


def _parse_renderer_spec(raw: str | None = None) -> tuple[str, str]:
    """Return ``(canonical_mode, raw_spec)``. Lazily uses ``renderer_factory`` if present."""
    spec = (raw if raw is not None else os.environ.get("STEWARD_BENCH_RENDERER", "native")).strip() or "native"
    if spec.lower() == "t4":
        raise SystemExit("ManiSkill2 does not support T4. Select native, npu_tex, tex_lit or a plugin.")
    try:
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
    raise SystemExit(
        f"STEWARD_BENCH_RENDERER={spec!r}: expected native, npu_tex, tex_lit, torch_render, or module:factory"
    )


def _load_plugin(spec: str, env, cameras: dict):
    mod_name, fn_name = spec.split(":", 1)
    fn = getattr(importlib.import_module(mod_name), fn_name)
    sig = inspect.signature(fn)
    params = [p for p in sig.parameters.values()
              if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)]
    return fn(env, cameras) if len(params) >= 2 else fn(env)


class _Ms2StandInCamera:
    """Replaces a SAPIEN 2 camera handle so ``env.step()`` skips slow software rasterization."""

    def __init__(self, official, ext_renderer, *, serve: bool):
        self._official = official
        self._ext = ext_renderer
        self._serve = serve
        self.uid = official.uid
        self.camera = official.camera
        self.texture_names = official.texture_names

    def take_picture(self):
        pass

    def get_images(self, take_picture=False):
        h, w = int(self.camera.height), int(self.camera.width)
        if not self._serve:
            images = {}
            if "Color" in self.texture_names:
                images["Color"] = np.zeros((h, w, 4), np.float32)
            if "Position" in self.texture_names:
                images["Position"] = np.zeros((h, w, 4), np.float32)
            if "Segmentation" in self.texture_names:
                images["Segmentation"] = np.zeros((h, w, 4), np.uint32)
            return images
        out = self._ext.render(self.uid) if hasattr(self._ext, "render") else self._ext(self.uid)
        rgb = np.asarray(out[0], dtype=np.uint8)
        depth = np.asarray(out[1], dtype=np.float32)
        actor = np.asarray(out[2], dtype=np.uint32) if len(out) >= 3 else np.zeros((h, w), np.uint32)
        hit = depth > 0
        images = {}
        if "Color" in self.texture_names:
            color = np.ones((h, w, 4), np.float32)
            color[..., :3] = rgb.astype(np.float32) / 255.0
            images["Color"] = color
        if "Position" in self.texture_names:
            K = np.asarray(self.camera.get_intrinsic_matrix(), np.float32)
            fx, fy, cx, cy = float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2])
            u, v = np.meshgrid(np.arange(w, dtype=np.float32) + 0.5, np.arange(h, dtype=np.float32) + 0.5)
            pos = np.zeros((h, w, 4), np.float32)
            pos[..., 0] = (u - cx) / fx * depth
            pos[..., 1] = -(v - cy) / fy * depth
            pos[..., 2] = -depth
            pos[..., 3] = np.where(hit, 0.0, 1.0)
            images["Position"] = pos
        if "Segmentation" in self.texture_names:
            seg = np.zeros((h, w, 4), np.uint32)
            seg[..., 0] = seg[..., 1] = actor
            images["Segmentation"] = seg
        return images

    def get_params(self):
        return self._official.get_params()

    def __getattr__(self, name):
        return getattr(self._official, name)


def _normalize_robot_uid(raw: str | None) -> str:
    s = (raw or "").strip().lower() or "auto"
    if s in ("mobile_panda_single_arm", "mobile-panda", "maniskill2-mobile-panda"):
        return "mobile_panda"
    return s


def _is_mobile_panda_env(env_id: str) -> bool:
    from mani_skill2.utils.registration import REGISTERED_ENVS

    spec = REGISTERED_ENVS.get(env_id)
    if spec is None:
        return False
    cls = spec.cls
    agent_cls = getattr(cls, "__annotations__", {}).get("agent")
    if agent_cls is not None and "mobilepandasingle" in str(agent_cls).lower():
        return True
    name = getattr(cls, "__name__", "")
    return any(tok in name for tok in ("OpenCabinet", "MobilePandaSingle"))


def _image_size(env_id: str, req_robot: str) -> tuple[int, int] | None:
    """``MS_IMG``, or None for the env's own size. Unset, the mobile Panda keeps its 400x160 images: at 640x480 its
    three overhead cameras would each see 75 instead of 111 degrees across and leave gaps around the robot."""
    mobile = req_robot == "mobile_panda" or (req_robot == "auto" and _is_mobile_panda_env(env_id))
    return rf.camera_size("MS_IMG", "0" if mobile else "640x480")


def _make_ms2_env(gym, env_id: str, req_robot: str, cfgs: dict):
    """Build a ManiSkill2 env cleanly, picking its robot and control_mode or falling back when requested."""
    from mani_skill2.utils.registration import REGISTERED_ENVS

    mobile_panda_mode = "base_pd_joint_vel_arm_pd_ee_delta_pose"
    use_mp_ctrl = req_robot == "mobile_panda" or (req_robot == "auto" and _is_mobile_panda_env(env_id))
    control_mode = mobile_panda_mode if use_mp_ctrl else "pd_ee_delta_pose"
    base_kw = {"obs_mode": "rgbd", "control_mode": control_mode, **cfgs}
    spec = REGISTERED_ENVS.get(env_id)
    supported = tuple(getattr(spec.cls, "SUPPORTED_ROBOTS", ()) or ()) if spec is not None else ()
    fallback = os.environ.get("MS_ROBOT_FALLBACK", "").strip().lower() in ("1", "true", "yes")

    def _build_default():
        try:
            return gym.make(env_id, **base_kw)
        except KeyError as exc:
            if req_robot == "auto" and "pd_ee_delta_pose" in str(exc) and base_kw["control_mode"] != mobile_panda_mode:
                return gym.make(env_id, **{**base_kw, "control_mode": mobile_panda_mode})
            raise

    if req_robot == "auto":
        return _build_default()
    norm_sup = {_normalize_robot_uid(s): s for s in supported}
    if supported and req_robot not in norm_sup:
        msg = f"ManiSkill2 env {env_id!r} does not support robot={req_robot!r} (supported: {list(supported)})"
        if not fallback:
            raise SystemExit(msg)
        print(f"warning: {msg}; falling back to default robot {supported[0]!r}", file=sys.stderr, flush=True)
        return gym.make(env_id, **{"obs_mode": "rgbd", "control_mode": "pd_ee_delta_pose", **cfgs})
    robot_arg = norm_sup.get(req_robot, req_robot)
    for rkw in ("robot", "robot_uids"):
        try:
            return gym.make(env_id, **{**base_kw, rkw: robot_arg})
        except TypeError as exc:
            if rkw not in str(exc):
                raise SystemExit(f"failed to build ManiSkill2 env {env_id!r} with {rkw}={req_robot!r}: {exc}") from exc
        except (KeyError, ValueError, FileNotFoundError) as exc:
            msg = f"ManiSkill2 env {env_id!r} failed for robot={req_robot!r}: {exc}"
            if not fallback:
                raise SystemExit(msg) from exc
            print(f"warning: {msg}; falling back to default robot", file=sys.stderr, flush=True)
            return gym.make(env_id, **{"obs_mode": "rgbd", "control_mode": "pd_ee_delta_pose", **cfgs})
    if req_robot in ("panda", "mobile_panda"):
        env = _build_default()
        u = env.unwrapped
        actual = _infer_robot_uid(u.agent, [j.name for j in u.agent.robot.get_active_joints()])
        if actual == req_robot or fallback:
            if actual != req_robot:
                print(
                    f"warning: ManiSkill2 env {env_id!r} uses {actual!r} instead of {req_robot!r}; falling back",
                    file=sys.stderr,
                    flush=True,
                )
            return env
        env.close()
        raise SystemExit(f"ManiSkill2 env {env_id!r} uses robot={actual!r}, not {req_robot!r}")
    msg = f"ManiSkill2 env {env_id!r} does not accept robot selection for {req_robot!r}"
    if not fallback:
        raise SystemExit(msg)
    print(f"warning: {msg}; falling back to default robot", file=sys.stderr, flush=True)
    return _build_default()


def _infer_robot_uid(agent, joint_names: list[str]) -> str:
    uid = _normalize_robot_uid(getattr(agent, "uid", "") or "")
    if uid in DEFAULT_BODIES:
        return uid
    jset = set(joint_names)
    if "linear_actuator_height" in jset and "right_panda_joint1" in jset and "left_panda_joint1" not in jset:
        return "mobile_panda"
    if "torso_lift_joint" in jset and ("shoulder_pan_joint" in jset or "l_gripper_finger_joint" in jset):
        return "fetch"
    if "panda_joint1" in jset:
        return "panda"
    cls_name = type(agent).__name__.lower()
    if "mobilepandasingle" in cls_name:
        return "mobile_panda"
    if "fetch" in cls_name:
        return "fetch"
    if "panda" in cls_name:
        return "panda"
    return uid if uid != "auto" else "panda"


class ManiSkill2Port(lb.LiberoPort):
    def __init__(self, env_id: str, seed: int, out: str, frame_dt: float, robot: str | None = None):  # noqa: D107
        try:
            import gym
        except ImportError:
            import gymnasium as gym
        import mani_skill2.envs  # noqa: F401  (registers the envs)

        self.out, self.frame_dt = out, frame_dt
        os.makedirs(out, exist_ok=True)
        self.env_id, self.seed = env_id, seed
        self.instruction = os.environ.get("MS_LANG") or TASK_TEXT.get(env_id, "")
        raw_robot = robot if robot is not None else (os.environ.get("MS_ROBOT_UID") or os.environ.get("MS2_ROBOT_UID") or "")
        req_robot = _normalize_robot_uid(raw_robot)
        if req_robot not in ("auto", "panda", "fetch", "mobile_panda"):
            raise SystemExit(
                f"unsupported --robot / MS_ROBOT_UID {req_robot!r}; expected 'panda', 'fetch', 'mobile_panda', or 'auto'"
            )
        img_size = _image_size(env_id, req_robot)
        cfgs = {"camera_cfgs": {"width": img_size[0], "height": img_size[1]}} if img_size else {}
        self.env = _make_ms2_env(gym, env_id, req_robot, cfgs)
        res = self.env.reset(seed=seed)
        self.obs = res[0] if isinstance(res, tuple) else res
        self.u = self.env.unwrapped
        self.robot = self.u.agent.robot
        self.tcp = getattr(self.u, "tcp", None) or getattr(self.u.agent, "tcp", None)
        self.links_map = {l.name: l for l in self.robot.get_links()}
        self.all_joint_names = [j.name for j in self.robot.get_active_joints()]
        self.robot_uid = _infer_robot_uid(self.u.agent, self.all_joint_names)
        if self.robot_uid not in DEFAULT_BODIES:
            raise SystemExit(f"unsupported ManiSkill2 agent.uid {self.robot_uid!r}; expected one of {tuple(DEFAULT_BODIES)}")
        self.is_fetch = self.robot_uid == "fetch"
        self.is_mobile_panda = self.robot_uid == "mobile_panda"
        self.is_mobile = self.is_fetch or self.is_mobile_panda
        env_body = os.environ.get("STEWARD_BODY", "").strip()
        if env_body and env_body in set(DEFAULT_BODIES.values()) and env_body != DEFAULT_BODIES[self.robot_uid]:
            self.body = DEFAULT_BODIES[self.robot_uid]
        else:
            self.body = env_body or DEFAULT_BODIES[self.robot_uid]
        env_cams = tuple(c.strip() for c in os.environ.get("MS_CAMERAS", "").split(",") if c.strip())
        req_cams = env_cams or DEFAULT_CAMERAS[self.robot_uid]

        self.max_steps = int(self.env.spec.max_episode_steps)
        self.episode = f"maniskill2-{env_id}-s{seed}"
        imgs = self.obs["image"]
        missing = [c for c in req_cams if c not in imgs]
        if missing:
            raise SystemExit(f"requested cameras {missing} absent from {env_id}; available: {list(imgs)}")
        self.cameras = {c: (int(imgs[c]["rgb"].shape[1]), int(imgs[c]["rgb"].shape[0])) for c in req_cams}
        root_name = "mobile_base" if self.is_mobile_panda else ("base_link" if self.is_fetch else "panda_link0")
        self.root_link = self.links_map[root_name]
        if self.tcp is None:
            tcp_name = "right_panda_hand_tcp" if self.is_mobile_panda else ("gripper_link" if self.is_fetch else "panda_hand_tcp")
            self.tcp = self.links_map[tcp_name]
        self.qidx = {n: i for i, n in enumerate(self.all_joint_names)}
        self.qlim = {
            j.name: tuple(float(x) for x in np.asarray(j.get_limits()).reshape(-1)[:2])
            for j in self.robot.get_active_joints()
        }
        self.cc = self.u.agent.controller
        self.action_mapping = dict(getattr(self.cc, "action_mapping", None) or getattr(self.cc, "_action_mapping", None) or {})
        self.action_dim = int(self.env.action_space.shape[-1])
        self.arm_action_key = "right_arm" if "right_arm" in self.cc.controllers else "arm"
        self.grip_action_key = "right_gripper" if "right_gripper" in self.cc.controllers else "gripper"
        arm_ctrl = self.cc.controllers[self.arm_action_key]
        cfg = arm_ctrl.config
        arm_root_name = str(getattr(cfg, "root_link_name", "") or self.root_link.name)
        self.arm_root_link = self.links_map[arm_root_name]
        self.arm_names = [j.name for j in arm_ctrl.joints] if self.is_mobile else [f"panda_joint{i}" for i in range(1, 8)]
        grip_ctrl = self.cc.controllers[self.grip_action_key]
        self.finger_names = (
            [j.name for j in grip_ctrl.joints] if self.is_mobile else ["panda_finger_joint1", "panda_finger_joint2"]
        )
        self.pos_bound = float(np.asarray(cfg.pos_upper, float).reshape(-1)[0])
        if hasattr(cfg, "rot_bound"):
            self.rot_bound = float(np.asarray(cfg.rot_bound, float).reshape(-1)[0])
            self.rot_scale = self.rot_bound
            self._use_euler_rot = False
        else:
            self.rot_bound = float(np.asarray(cfg.rot_upper, float).reshape(-1)[0])
            self.rot_scale = float(np.asarray(cfg.rot_lower, float).reshape(-1)[0])
            self._use_euler_rot = True
        self.ctrl_frame = str(cfg.frame)

        if self.is_mobile_panda:
            self.tool_offset = MOBILE_PANDA_TOOL_OFFSET
            self.lateral = MOBILE_PANDA_LATERAL
            self.tool_down = MOBILE_PANDA_TOOL_DOWN
        else:
            self.tool_offset = FETCH_TOOL_OFFSET
            self.lateral = FETCH_LATERAL
            self.tool_down = FETCH_TOOL_DOWN
        self.body_names: list[str] = []
        self.body_bound = 0.1
        self.base_joint_names: list[str] = []
        self.planar_base_joint_names: tuple[str, ...] = ()
        self.base_dim = 2
        self.base_v_max, self.base_w_max = 1.0, 3.14
        self.torso_name: str | None = None
        self.torso_in_base = False
        self.torso_v_max = 0.5
        self.torso_ideal_offset = 0.15
        self.torso_goal = 0.0
        self.torso_explicit = False
        self.head_goal = [0.0, 0.0]
        self.shoulder_zero_z = 0.786
        self._pm = None
        if self.is_mobile:
            if "body" in self.cc.controllers:
                body_ctrl = self.cc.controllers["body"]
                self.body_names = [j.name for j in body_ctrl.joints]
                self.body_bound = float(np.asarray(body_ctrl.config.upper, float).reshape(-1)[0])
            base_ctrl = self.cc.controllers["base"]
            self.base_joint_names = [j.name for j in base_ctrl.joints]
            b_up = np.asarray(base_ctrl.config.upper, float).reshape(-1)
            self.base_dim = int(base_ctrl.action_space.shape[0]) if hasattr(base_ctrl, "action_space") else len(self.base_joint_names)
            if self.base_dim >= 3 and len(b_up) >= 3:
                self.base_v_max, self.base_w_max = float(b_up[0]), float(b_up[2])
            else:
                self.base_v_max = float(b_up[0])
                self.base_w_max = float(b_up[1]) if len(b_up) >= 2 else 3.14
            if self.is_mobile_panda:
                self.torso_name = "linear_actuator_height"
                self.torso_in_base = self.torso_name in self.base_joint_names and self.base_dim >= 4
                if self.torso_in_base and len(b_up) >= 4:
                    self.torso_v_max = float(b_up[3])
                self.torso_ideal_offset = 0.0
                sh_link = "right_panda_link1"
            else:
                self.torso_name = "torso_lift_joint"
                self.torso_in_base = False
                self.torso_ideal_offset = 0.15
                sh_link = "shoulder_lift_link"
            self.planar_base_joint_names = tuple(n for n in self.base_joint_names if n != self.torso_name)
            self.torso_goal = self._q(self.torso_name)
            p_r, R_r = self._root()
            p_sh, _ = self._mat(self.links_map[sh_link].pose)
            self.shoulder_zero_z = float((R_r.T @ (p_sh - p_r))[2]) - self.torso_goal

        self.arm_goal = None
        self.base_goal = None
        self._base_arrived_xy = False
        self._base_turning = False
        self._arm_stall_hist: list[tuple[float, float]] = []
        self._base_stall_hist: list[tuple[float, float]] = []
        self._torso_stall_hist: list[float] = []
        self._arm_stalled = False
        self._base_stalled = False
        self._torso_stalled = False
        self.closed = None
        self.grip_steps = GRIP_SETTLE_STEPS
        self.gap_prev = self._gap()
        self.telemetry_frames = 0
        self.steps = 0
        self.t = 0.0
        self._toff = 0.0
        self.success_now, self.success_step = False, None
        self.last_info = {}
        self.n_frames, self.next_frame = 0, 0.0
        self.renderer = None
        self.renderer_mode, self.renderer_spec = _parse_renderer_spec()
        self.renderer_label = (
            "native_sapien_lavapipe" if self.renderer_mode == "native"
            else (self.renderer_spec if self.renderer_mode == "plugin" else self.renderer_mode)
        )
        self._ext_renderer = None
        if self.renderer_mode in ("npu_tex", "tex_lit"):
            sx_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "simplerenv")
            if sx_dir not in sys.path:
                sys.path.insert(0, sx_dir)
            from npu_renderer import Renderer as Sapien2Renderer

            cam_handles = {c: self.u._cameras[c] for c in self.cameras}
            self._ext_renderer = Sapien2Renderer(
                self.u, mode=self.renderer_mode, benchmark="maniskill2", cameras=cam_handles,
            )
            self.u._cameras = {
                uid: _Ms2StandInCamera(cam, self._ext_renderer, serve=(uid in cam_handles))
                for uid, cam in self.u._cameras.items()
            }
            atexit.register(self._close_renderer)
        elif self.renderer_mode == "plugin":
            self._ext_renderer = _load_plugin(self.renderer_spec, self.env, dict(self.cameras))
            self.u._cameras = {
                uid: _Ms2StandInCamera(cam, self._ext_renderer, serve=(uid in self.cameras))
                for uid, cam in self.u._cameras.items()
            }
            atexit.register(self._close_renderer)
        self.sink = EvalSink(out, bridged=getattr(self.__class__, "_orig_wait_until", None) is not None)
        atexit.register(self.sink.close)
        self._check_profile_cameras()
        if frame_dt > 0:
            os.makedirs(os.path.join(out, "frames"), exist_ok=True)
            self._frame()
        self._dump()

    def _close_renderer(self) -> None:
        if self._ext_renderer is not None and hasattr(self._ext_renderer, "close"):
            try:
                self._ext_renderer.close()
            except Exception:
                pass
            self._ext_renderer = None

    def _check_profile_cameras(self) -> None:
        """Refuse an episode whose camera mount disagrees with ``$STEWARD_PROFILE_PATH`` by more than 1 mm."""
        path = os.environ.get("STEWARD_PROFILE_PATH")
        if not path:
            return
        with open(path) as f:
            prof = json.load(f)
        if prof.get("id") != self.body:
            return
        if self.is_mobile:
            arm0 = (prof.get("arms") or [{}])[0]
            if "tool_offset" in arm0:
                self.tool_offset = float(arm0["tool_offset"])
            if "lateral" in arm0:
                self.lateral = float(arm0["lateral"])
            td = (arm0.get("tcp") or {}).get("tool_down")
            if td is not None:
                self.tool_down = np.asarray(td, dtype=float)
        for cam in prof.get("cameras", []):
            cid = cam.get("id")
            host = cam.get("body")
            if cid not in self.cameras or host not in self.links_map:
                continue
            p0, R0 = self._mat(self.links_map[host].pose)
            T = self._cam_pose(cid)
            live = R0.T @ (T[:3, 3] - p0)
            gap = float(np.linalg.norm(live - np.asarray(cam["mount"]["p"], float)))
            if gap > 0.001:
                raise SystemExit(
                    f"camera {cid} in {self.env_id} is {gap * 1000:.1f} mm from profile {self.body}'s mount"
                )

    # ---- state ---------------------------------------------------------------------------------------------------
    @staticmethod
    def _mat(pose):
        T = pose.to_transformation_matrix()
        return np.asarray(T[:3, 3], float), np.asarray(T[:3, :3], float)

    def _root(self):
        return self._mat(self.root_link.pose)

    def _q(self, name):
        return float(np.asarray(self.robot.get_qpos()).reshape(-1)[self.qidx[name]])

    def _gap(self) -> float:
        return sum(abs(self._q(n)) for n in self.finger_names)

    def _sim_time(self) -> float:
        return self.t + self._toff if self.is_mobile else self.t

    def _odometry(self) -> dict:
        if not self.is_mobile:
            return {"x": 0.0, "y": 0.0, "yaw": 0.0, "sigma": {"pos": 0.0, "yaw": 0.0}}
        p, R = self._root()
        return {"x": float(p[0]), "y": float(p[1]), "yaw": float(math.atan2(R[1, 0], R[0, 0])),
                "sigma": {"pos": 0.0, "yaw": 0.0}}

    def virtual_joints(self) -> dict:
        T = self.tcp_root()
        Rt = T[:3, :3] @ self.tool_down.T
        return {
            "lift": float(T[2, 3]),
            "reach": float(T[0, 3] - self.tool_offset),
            "wrist_yaw": float(math.atan2(Rt[1, 0], Rt[0, 0])),
            "wrist_roll": float(math.atan2(Rt[2, 1], Rt[2, 2])),
            "wrist_pitch": float(math.asin(max(-1.0, min(1.0, float(Rt[2, 0]))))),
        }

    def joints(self) -> dict:
        if not self.is_mobile:
            return {n: self._q(n) for n in self.arm_names + self.finger_names}
        out = self.virtual_joints()
        for n in self.all_joint_names:
            out[n] = self._q(n)
        return out

    def gripper(self) -> dict:
        q = [self._q(n) for n in self.finger_names]
        state = None if self.closed is None else ("closed" if self.closed else "open")
        if not self.is_mobile:
            return {"state": state, "holding": None, "fingerQpos": q}
        gap = abs(q[0]) + abs(q[1])
        settled = self.grip_steps >= 3 and abs(gap - self.gap_prev) < FINGER_SETTLE_M
        return {"state": state, "holding": bool(self.closed and settled and gap > FINGER_HOLD_GAP_M), "fingerQpos": q}

    def tcp_world(self):
        return self._mat(self.tcp.pose)

    def identity(self) -> dict:
        return {"robotId": "robot-1", "embodiment": self.body}

    def proprioception(self) -> dict:
        g = self.gripper()
        return {"stamp": self._sim_time(), "episode": self.episode, "joints": self.joints(), "grippers": {"gripper": g},
                "gripper": g, "odometry": self._odometry()}

    def _cam_pose(self, cam):
        E = np.asarray(self.obs["camera_param"][cam]["extrinsic_cv"], float)  # world -> camera (OpenCV axes)
        if E.shape == (3, 4):
            E = np.vstack([E, [0, 0, 0, 1]])
        return np.linalg.inv(E)

    def camera_fovy(self, cam: str) -> float:
        K = np.asarray(self.obs["camera_param"][cam]["intrinsic_cv"], float)
        h = self.cameras[cam][1]
        return float(np.degrees(2.0 * np.arctan(0.5 * h / K[1, 1])))

    def kinematics(self) -> dict:
        poses = {c: self._cam_pose(c) for c in self.cameras}
        ref = next(iter(self.cameras))
        inv = np.linalg.inv(poses[ref])
        return {"stamp": self._sim_time(), "reference_camera": ref, "calibration_source": "rig_calibration",
                "camera_axes": "opencv_x_right_y_down_z_forward", "joint_encoders": self.joints(),
                "views": {c: {"camera_to_reference": np.round(inv @ poses[c], 12).tolist(), "width": w, "height": h}
                          for c, (w, h) in self.cameras.items()}}

    def image(self, cam: str):
        if cam not in self.cameras:
            raise KeyError(f"no camera {cam!r}; port cameras: {list(self.cameras)}")
        if self._ext_renderer is not None:
            out = self._ext_renderer.render(cam) if hasattr(self._ext_renderer, "render") else self._ext_renderer(cam)
            rgb = np.ascontiguousarray(out[0][..., :3], dtype=np.uint8)
            depth = np.asarray(out[1], dtype=np.float64)
            if depth.ndim == 3:
                depth = depth[..., 0]
            return rgb, depth
        img = self.obs["image"][cam]
        rgb = np.asarray(img["rgb"])
        depth = np.asarray(img["depth"], dtype=np.float64)
        if depth.ndim == 3:
            depth = depth[..., 0]
        return np.ascontiguousarray(rgb[..., :3], dtype=np.uint8), depth

    def rgbd(self, cam) -> bytes:
        return super().rgbd(cam or next(iter(self.cameras)))

    def camera_png(self, cam, width=None, height=None) -> bytes:
        return super().camera_png(cam or next(iter(self.cameras)), width, height)

    # ---- commands ------------------------------------------------------------------------------------------------
    def _fk_tcp_root(self, q_overrides: dict[str, float]) -> np.ndarray:
        """Forward kinematics of ``gripper_link`` in ``base_link`` frame for explicit arm-joint commands."""
        if self._pm is None:
            art = getattr(self.robot, "_objs", [self.robot])[0]
            self._pm = art.create_pinocchio_model()
            lnames = [l.name for l in self.robot.get_links()]
            self._pm_base_idx = lnames.index(self.root_link.name)
            self._pm_tcp_idx = lnames.index(self.tcp.name)
        qv = np.asarray(self.robot.get_qpos(), float).reshape(-1).copy()
        for name, val in q_overrides.items():
            idx = self.qidx[name]
            lo, hi = self.qlim[name]
            if math.isfinite(lo) and math.isfinite(hi):
                val = min(max(float(val), lo), hi)
            qv[idx] = float(val)
        self._pm.compute_forward_kinematics(qv)
        Tb = np.asarray(self._pm.get_link_pose(self._pm_base_idx).to_transformation_matrix(), float)
        Tt = np.asarray(self._pm.get_link_pose(self._pm_tcp_idx).to_transformation_matrix(), float)
        return np.linalg.inv(Tb) @ Tt

    def _apply_mobile_joints(self, joints: dict) -> dict[str, float]:
        unknown = sorted(set(joints) - set(PLANAR) - set(self.qidx))
        if unknown:
            raise lb.Unsupported(f"unknown joint(s) for {self.body}: {unknown}")
        planar: dict[str, float] = {}
        arm_overrides: dict[str, float] = {}
        for name, raw in joints.items():
            try:
                val = float(raw)
            except (TypeError, ValueError) as exc:
                raise lb.Unsupported(f"non-numeric target for joint {name!r}: {raw!r}") from exc
            if not math.isfinite(val):
                raise lb.Unsupported(f"non-finite target for joint {name!r}: {val!r}")
            if name in PLANAR:
                planar[name] = val
            elif name in self.planar_base_joint_names:
                raise lb.Unsupported(f"use {{'base': [x, y, yaw]}} instead of base joint {name!r}")
            elif name in self.finger_names:
                raise lb.Unsupported(f"use {{'gripper': 'open'|'close'}} instead of finger joint {name!r}")
            elif name == self.torso_name:
                lo, hi = self.qlim[name]
                self.torso_goal = min(max(val, lo), hi) if math.isfinite(lo) and math.isfinite(hi) else val
                self.torso_explicit = True
                self._torso_stall_hist.clear()
                self._torso_stalled = False
            elif name in ("head_pan_joint", "head_tilt_joint"):
                lo, hi = self.qlim[name]
                clamped = min(max(val, lo), hi) if math.isfinite(lo) and math.isfinite(hi) else val
                self.head_goal[0 if name == "head_pan_joint" else 1] = clamped
            else:
                arm_overrides[name] = val
        if arm_overrides:
            if self.torso_name is not None:
                arm_overrides.setdefault(self.torso_name, self.torso_goal)
                self.torso_explicit = True
            T = self._fk_tcp_root(arm_overrides)
            self.arm_goal = (T[:3, 3].copy(), T[:3, :3].copy())
            self._arm_stall_hist.clear()
            self._arm_stalled = False
        return planar

    def command(self, cmd: dict) -> dict:
        if not self.is_mobile:
            unknown = sorted(set(cmd) - {"tcp", "gripper"})
            if unknown:
                raise lb.Unsupported(f"not translatable to ManiSkill2's pd_ee_delta_pose action: {unknown}")
            if "tcp" in cmd:
                T = np.asarray(cmd["tcp"], dtype=float).reshape(4, 4)
                if not np.all(np.isfinite(T)):
                    raise lb.Unsupported("tcp: non-finite pose")
                p0, R0 = self._root()
                self.arm_goal = (p0 + R0 @ T[:3, 3], R0 @ T[:3, :3])
            if "gripper" in cmd:
                grip = cmd["gripper"]
                self.closed = (next(iter(grip.values())) if isinstance(grip, dict) else grip) == "close"
            return {"ok": True, "t": self._sim_time()}

        allowed = {*PLANAR, "joints", "base", "tcp", "gripper"}
        unknown = sorted(set(cmd) - allowed)
        if unknown:
            raise lb.Unsupported(f"not translatable to ManiSkill2 {self.robot_uid} action: {unknown}")
        planar: dict[str, float] = {}
        for k in PLANAR:
            if k in cmd:
                val = float(cmd[k])
                if not math.isfinite(val):
                    raise lb.Unsupported(f"non-finite {k}: {cmd[k]!r}")
                planar[k] = val
        if "joints" in cmd:
            if not isinstance(cmd["joints"], dict):
                raise lb.Unsupported("joints must be a mapping")
            planar.update(self._apply_mobile_joints(cmd["joints"]))
        if planar:
            if "tcp" in cmd:
                raise lb.Unsupported("cannot combine 'tcp' with planar joint targets")
            v = {**self.virtual_joints(), **planar}
            p = np.array([self.tool_offset + float(v["reach"]), self.lateral, float(v["lift"])], dtype=float)
            R = (
                _rodrigues(np.array([0.0, 0.0, 1.0]), float(v["wrist_yaw"]))
                @ _rodrigues(np.array([0.0, 1.0, 0.0]), -float(v["wrist_pitch"]))
                @ _rodrigues(np.array([1.0, 0.0, 0.0]), float(v["wrist_roll"]))
                @ self.tool_down
            )
            self.arm_goal = (p, R)
            self.torso_explicit = False
            self._arm_stall_hist.clear()
            self._arm_stalled = False
        if "tcp" in cmd:
            try:
                T = np.asarray(cmd["tcp"], dtype=float).reshape(4, 4)
            except (TypeError, ValueError) as exc:
                raise lb.Unsupported("tcp must be a 4x4 matrix") from exc
            if not np.all(np.isfinite(T)):
                raise lb.Unsupported("tcp: non-finite pose")
            self.arm_goal = (T[:3, 3].copy(), T[:3, :3].copy())
            self.torso_explicit = False
            self._arm_stall_hist.clear()
            self._arm_stalled = False
        if "base" in cmd:
            b = cmd["base"]
            if not isinstance(b, (list, tuple)) or len(b) != 3:
                raise lb.Unsupported("base must be [x, y, yaw]")
            vals = [float(x) for x in b]
            if not all(math.isfinite(x) for x in vals):
                raise lb.Unsupported("base: non-finite target")
            self.base_goal = (vals[0], vals[1], _wrap_pi(vals[2]))
            self._base_arrived_xy = False
            self._base_turning = False
            self._base_stall_hist.clear()
            self._base_stalled = False
        if "gripper" in cmd:
            grip = cmd["gripper"]
            val = next(iter(grip.values())) if isinstance(grip, dict) else grip
            if val not in ("open", "close"):
                raise lb.Unsupported(f"unsupported gripper command: {val!r}")
            closed = val == "close"
            changed = closed != self.closed
            self.closed = closed
            if changed:
                dt = 1.0 / float(self.u.control_freq)
                self.grip_steps = 0
                self.gap_prev = self._gap()
                for _ in range(GRIP_SETTLE_STEPS):
                    self.wait_until(None, dt, 600.0)
                    if self.grip_steps >= 3 and abs(self._gap() - self.gap_prev) < FINGER_SETTLE_M:
                        break
        return {"ok": True, "t": self._sim_time()}

    def _arm_action(self) -> np.ndarray:
        arm = np.zeros(6, dtype=float)
        if self.arm_goal is None:
            return arm
        pg_root, Rg_root = self.arm_goal
        p_root, R_root = self._root()
        pg_w = p_root + R_root @ pg_root
        Rg_w = R_root @ Rg_root
        p_ar, R_ar = self._mat(self.arm_root_link.pose)
        pg = R_ar.T @ (pg_w - p_ar)
        Rg = R_ar.T @ Rg_w
        p_tcp, R_tcp = self.tcp_world()
        pc = R_ar.T @ (p_tcp - p_ar)
        Rc = R_ar.T @ R_tcp
        if self.ctrl_frame == "ee" or "body_translation" in self.ctrl_frame:
            dp = (Rc.T @ (pg - pc)) / self.pos_bound
        else:
            dp = (pg - pc) / self.pos_bound
        dp_max = float(np.max(np.abs(dp)))
        if dp_max > 1.0:
            dp = dp / dp_max
        if self.ctrl_frame == "ee" or "body_aligned_body_rotation" in self.ctrl_frame:
            R_err = Rc.T @ Rg
        else:
            R_err = Rg @ Rc.T
        rv = lb._rotvec(R_err)
        ang = float(np.linalg.norm(rv))
        if ang < 1e-9:
            dr = np.zeros(3, dtype=float)
        elif self._use_euler_rot:
            step_ang = min(ang, self.rot_bound)
            dr = _euler_xyz(_rodrigues(rv / ang, step_ang)) / self.rot_scale
        else:
            dr = rv / self.rot_bound
            dr_norm = float(np.linalg.norm(dr))
            if dr_norm > 1.0:
                dr = dr / dr_norm
        return np.concatenate([dp, dr])

    def _update_torso_goal(self) -> None:
        if self.arm_goal is not None and not self.torso_explicit and self.torso_name is not None:
            t_lo, t_hi = self.qlim[self.torso_name]
            if self.is_mobile_panda:
                Rt = self.arm_goal[1] @ self.tool_down.T
                sin_p = max(0.0, float(Rt[2, 0]))
                off = 0.05 - 0.35 * sin_p
            else:
                off = self.torso_ideal_offset
            ideal = float(self.arm_goal[0][2]) - self.shoulder_zero_z + off
            self.torso_goal = min(max(ideal, t_lo), t_hi) if math.isfinite(t_lo) and math.isfinite(t_hi) else ideal

    def _torso_vel_action(self) -> float:
        if self.torso_name is None:
            return 0.0
        self._update_torso_goal()
        err = self.torso_goal - self._q(self.torso_name)
        if abs(err) <= 0.002:
            return 0.0
        v_cmd = max(-self.torso_v_max, min(self.torso_v_max, 4.0 * err))
        return v_cmd / self.torso_v_max

    def _body_action(self) -> np.ndarray:
        if not self.body_names:
            return np.zeros(0, dtype=float)
        self._update_torso_goal()
        targets = {
            "head_pan_joint": self.head_goal[0],
            "head_tilt_joint": self.head_goal[1],
            self.torso_name: self.torso_goal,
        }
        return np.array([(targets[jn] - self._q(jn)) / self.body_bound for jn in self.body_names], dtype=float)

    def _base_action(self) -> np.ndarray:
        out = np.zeros(self.base_dim, dtype=float)
        if self.torso_in_base and self.base_dim >= 4:
            out[3] = self._torso_vel_action()
        if self.base_goal is None:
            return out
        gx, gy, gyaw = self.base_goal
        odom = self._odometry()
        x, y, yaw = odom["x"], odom["y"], odom["yaw"]
        dx, dy = gx - x, gy - y
        dist = math.hypot(dx, dy)
        eyaw = _wrap_pi(gyaw - yaw)
        if self.base_dim >= 3:
            c, s = math.cos(yaw), math.sin(yaw)
            vx_e = c * dx + s * dy
            vy_e = -s * dx + c * dy
            vx_cmd = max(-self.base_v_max, min(self.base_v_max, 3.0 * vx_e)) if dist > BASE_AT_TARGET_M else 0.0
            vy_cmd = max(-self.base_v_max, min(self.base_v_max, 3.0 * vy_e)) if dist > BASE_AT_TARGET_M else 0.0
            w_cmd = max(-self.base_w_max, min(self.base_w_max, 4.5 * eyaw)) if abs(eyaw) > BASE_AT_TARGET_RAD else 0.0
            out[:3] = [vx_cmd / self.base_v_max, vy_cmd / self.base_v_max, w_cmd / self.base_w_max]
            return out
        if self._base_arrived_xy and dist > 0.04:
            self._base_arrived_xy = False
        if not self._base_arrived_xy:
            if dist <= BASE_AT_TARGET_M:
                self._base_arrived_xy = True
            else:
                hdg = math.atan2(dy, dx)
                eh = _wrap_pi(hdg - yaw)
                rev_eh = _wrap_pi(hdg + math.pi - yaw)
                if dist <= 0.35 and abs(eyaw) <= 0.35 and abs(rev_eh) <= 0.45:
                    vf = -min(self.base_v_max, 3.0 * dist) * max(0.0, math.cos(rev_eh))
                    om = max(-self.base_w_max, min(self.base_w_max, 4.5 * rev_eh))
                    out[:2] = [vf / self.base_v_max, om / self.base_w_max]
                    return out
                if abs(eh) > 0.35:
                    self._base_turning = True
                elif abs(eh) < 0.18:
                    self._base_turning = False
                if self._base_turning:
                    om = max(-self.base_w_max, min(self.base_w_max, 4.5 * eh))
                    out[:2] = [0.0, om / self.base_w_max]
                    return out
                vf = min(self.base_v_max, 3.0 * dist) * max(0.0, math.cos(eh))
                om = max(-self.base_w_max, min(self.base_w_max, 4.5 * eh))
                out[:2] = [vf / self.base_v_max, om / self.base_w_max]
                return out
        if abs(eyaw) > BASE_AT_TARGET_RAD:
            om = max(-self.base_w_max, min(self.base_w_max, 4.5 * eyaw))
            out[:2] = [0.0, om / self.base_w_max]
            return out
        return out

    def _action(self) -> np.ndarray:
        if not self.is_mobile:
            arm = np.zeros(6)
            if self.arm_goal is not None:
                pc, Rc = self.tcp_world()
                dp = Rc.T @ (self.arm_goal[0] - pc) / self.pos_bound
                dr = lb._rotvec(Rc.T @ self.arm_goal[1]) / self.rot_bound
                arm = np.concatenate([dp, dr])
            grip = 1.0 if self.closed is None else -1.0 if self.closed else 1.0
            return np.clip(np.concatenate([arm, [grip]]), -1.0, 1.0)
        arm = self._arm_action()
        grip = 1.0 if self.closed is None else (-1.0 if self.closed else 1.0)
        act = np.zeros(self.action_dim, dtype=float)
        parts = {
            self.arm_action_key: arm,
            self.grip_action_key: np.array([grip]),
            "body": self._body_action(),
            "base": self._base_action(),
        }
        for key, (lo, hi) in self.action_mapping.items():
            if key in parts:
                act[lo:hi] = parts[key]
        return np.clip(act, -1.0, 1.0).astype(np.float32)

    def _arm_error(self) -> tuple[float, float]:
        if self.arm_goal is None:
            return 0.0, 0.0
        T = self.tcp_root()
        pg, Rg = self.arm_goal
        dp = float(np.linalg.norm(pg - T[:3, 3]))
        dang = float(np.linalg.norm(lb._rotvec(Rg @ T[:3, :3].T)))
        return dp, dang

    def _moving(self) -> bool:
        if not self.is_mobile:
            return True
        if self.grip_steps < 3:
            return True
        if self.base_goal is not None and not self._base_stalled:
            odom = self._odometry()
            dist = math.hypot(self.base_goal[0] - odom["x"], self.base_goal[1] - odom["y"])
            eyaw = abs(_wrap_pi(self.base_goal[2] - odom["yaw"]))
            if dist > BASE_AT_TARGET_M or eyaw > BASE_AT_TARGET_RAD:
                return True
        if self.arm_goal is not None and not self._arm_stalled:
            dp, dang = self._arm_error()
            if dp > ARM_AT_TARGET_M or dang > ARM_AT_TARGET_RAD:
                return True
        if self.torso_explicit and self.torso_name is not None and not self._torso_stalled:
            if abs(self.torso_goal - self._q(self.torso_name)) > 0.003:
                return True
        return False

    def _step_once(self, dt: float) -> None:
        self.gap_prev = self._gap()
        torso_q0 = self._q(self.torso_name) if (self.is_mobile and self.torso_name is not None) else 0.0
        out = self.env.step(self._action())
        self.obs, info = out[0], out[-1]
        self.steps += 1
        self.grip_steps += 1
        self.t = self.steps * dt
        self.last_info = {k: sv for k, v in info.items() if (sv := _scalar(v)) is not None}
        if bool(self.last_info.get("success", False)) and self.success_step is None:
            self.success_step, self.success_now = self.steps, True
            self._dump()
        if self.is_mobile:
            if self.base_goal is not None and not self._base_stalled:
                odom = self._odometry()
                dist = math.hypot(self.base_goal[0] - odom["x"], self.base_goal[1] - odom["y"])
                self._base_stall_hist.append((dist, odom["yaw"]))
                del self._base_stall_hist[:-STALL_WINDOW]
                if len(self._base_stall_hist) >= STALL_WINDOW:
                    dists = [d for d, _ in self._base_stall_hist]
                    yaws = [y for _, y in self._base_stall_hist]
                    net_yaw = abs(_wrap_pi(yaws[-1] - yaws[0]))
                    if dists[0] - dists[-1] < 0.004 and net_yaw < 0.02:
                        self._base_stalled = True
            if self.arm_goal is not None and not self._arm_stalled:
                if (
                    self.torso_name is not None
                    and not self.torso_explicit
                    and abs(self._q(self.torso_name) - torso_q0) > 0.002
                ):
                    self._arm_stall_hist.clear()
                else:
                    self._arm_stall_hist.append(self._arm_error())
                    del self._arm_stall_hist[:-STALL_WINDOW]
                    if len(self._arm_stall_hist) >= STALL_WINDOW:
                        dp0, da0 = self._arm_stall_hist[0]
                        dp1, da1 = self._arm_stall_hist[-1]
                        if dp0 - dp1 < 0.002 and da0 - da1 < 0.015:
                            self._arm_stalled = True
            if self.torso_explicit and self.torso_name is not None and not self._torso_stalled:
                self._torso_stall_hist.append(abs(self.torso_goal - self._q(self.torso_name)))
                del self._torso_stall_hist[:-STALL_WINDOW]
                if len(self._torso_stall_hist) >= STALL_WINDOW and self._torso_stall_hist[0] - self._torso_stall_hist[-1] < 0.002:
                    self._torso_stalled = True
        if self.frame_dt > 0 and self.t >= self.next_frame:
            self._frame()

    def wait_until(self, until, seconds, wall_timeout) -> float:
        now = self._sim_time()
        target = (now if until is None else float(until)) + float(seconds)
        deadline = time.monotonic() + float(wall_timeout)
        dt = 1.0 / float(self.u.control_freq)
        while now < target - 1e-9:
            if self.is_mobile and not self._moving():
                self._toff += target - now
                self._dump()
                return target
            if self.steps >= self.max_steps or self.success_step is not None:
                self._dump()
                raise lb.EpisodeOver(f"episode over at step {self.steps} (horizon {self.max_steps}, "
                                     f"success {self.success_step is not None})")
            self._step_once(dt)
            if time.monotonic() > deadline:
                self._dump()
                raise TimeoutError("clock wait timed out")
            now = self._sim_time()
        self._dump()
        return now

    def _frame(self) -> None:
        from PIL import Image

        self.next_frame = self.t + self.frame_dt
        row = np.concatenate([self.image(c)[0] for c in self.cameras], 1)
        Image.fromarray(row).save(os.path.join(self.out, "frames", f"{self.n_frames:05d}.jpg"), quality=90)
        self.n_frames += 1

    def _dump(self) -> None:
        rec = {"env": self.env_id, "task": self.env_id, "seed": self.seed, "robot": self.robot_uid,
               "lang": self.instruction, "horizon_steps": self.max_steps, "steps": self.steps,
               "sim_t": round(self.t, 3), "port_t": round(self._sim_time(), 3),
               "success_now": self.success_now, "success": self.success_step is not None,
               "success_step": self.success_step, "info": self.last_info, "n_frames": self.n_frames,
               "telemetry_frames": self.telemetry_frames, "body": self.body,
               "renderer": self.renderer_label, "official_comparable": self.renderer_mode == "native",
               "cameras": list(self.cameras), "camera_size": list(next(iter(self.cameras.values()))),
               "official_camera_size": set(self.cameras.values()) == {OFFICIAL_SIZES[self.robot_uid]}}
        if os.getenv("STEWARD_RENDER_PIPELINE") == "t6":
            rec["renderer_runtime"] = self._ext_renderer.capture_report()
        self.sink.write(rec)

    def tcp_root(self):
        p0, R0 = self._root()
        p, R = self.tcp_world()
        T = np.eye(4)
        T[:3, :3] = R0.T @ R
        T[:3, 3] = R0.T @ (p - p0)
        return T


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--env", required=True)
    ap.add_argument("--robot", choices=["auto", "panda", "fetch", "mobile_panda"], default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=21301)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    bot = ManiSkill2Port(a.env, a.seed, a.out, float(os.environ.get("MS_FRAME_DT", "0.25")), robot=a.robot)
    p0, R0 = bot._root()
    cams = {}
    for c in bot.cameras:
        T = bot._cam_pose(c)
        cams[c] = {"p": (R0.T @ (T[:3, 3] - p0)).tolist(), "R_cv": (R0.T @ T[:3, :3]).tolist(),
                   "fovy": bot.camera_fovy(c), "width": bot.cameras[c][0], "height": bot.cameras[c][1]}
    with open(os.path.join(a.out, "tcp_check0.json"), "w") as f:
        json.dump({"tcp_root": bot.tcp_root().tolist(), "joints": bot.joints(), "lang": bot.instruction,
                   "cameras_in_root": cams}, f)
    lb.serve(bot, a.host, a.port, banner=f"env={a.env} robot={bot.robot_uid} seed={a.seed} lang={bot.instruction!r}")


if __name__ == "__main__":
    from renderer_factory import configure_port

    configure_port("maniskill2")
    main()
