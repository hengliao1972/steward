"""ManiSkill3 robot port: one ManiSkill3 (SAPIEN 3) task episode behind Steward's HTTP robot port.

The episode is ManiSkill3's own environment
(``gym.make(env_id, obs_mode="rgbd", control_mode="pd_ee_delta_pose", num_envs=1)``), ``reset(seed=SEED)``, then at
most ``max_episode_steps`` official ``env.step`` calls at the env's control frequency (20 Hz). Success:
``info["success"]`` of every step (ManiSkill3's ``evaluate()``), on the evaluator channel only (``<out>/eval.json``
and ``$STEWARD_EVAL_FD``).

Supports both fixed-base ``panda`` (``maniskill3-panda``, 7-D action, default ``base_camera``; 100% backward-compatible
standalone or under ``planar_bridge.py``) and mobile-base ``fetch`` (``maniskill3-fetch``, 12-D action: 6-D EE delta in
``torso_lift_link`` frame + gripper + 3-D body ``[head_pan, head_tilt, torso_lift]`` + 2-D ``PDBaseForwardVelController``,
default ``fetch_head,fetch_hand``). Use ``--robot`` or ``MS3_ROBOT_UID`` (default ``auto`` from ``env.agent.uid``).

The fixed-base ``panda_wristcam`` uses the Panda controller and adds ``hand_camera``.
Set ``MS3_NPU_SENSORS=1`` with explicit T4 to replace RGB-D sensor capture after scene setup.
All environment cameras share a render request per observation. Port reads reuse those tensors.

Robot routes: as ``libero_port.serve``.
  panda   ``/command`` {"tcp": 4x4 TCP pose in ``panda_link0``} and/or {"gripper": open|close}.
  fetch   ``/command`` accepts planar (``lift``, ``reach``, ``wrist_yaw``, ``wrist_roll``, ``wrist_pitch``),
          ``joints``, ``base`` (``[x, y, yaw]``), ``tcp`` (in ``base_link``), and ``gripper`` directly; reports live
          ``odometry`` from ``base_link.pose``, virtual + real ``joints``, and ``gripper.holding`` via settled
          finger encoders (no ``planar_bridge.py`` needed).

Cameras (``MS3_CAMERAS``, default ``base_camera`` for panda / ``fetch_head,fetch_hand`` for fetch): the env's own
sensor cameras at ``MS3_IMG`` (default ``640x480``, as Steward's Cobot cameras; ``128`` is ManiSkill3's official
size; ``0`` keeps the task default; ``MS3_FETCH_IMG`` applies to fetch when ``MS3_IMG`` is unset), RGB plus
depth (``obs["sensor_data"][cam]``, int16 mm converted to metres), poses and intrinsics from
``obs["sensor_param"][cam]`` (``extrinsic_cv``, ``intrinsic_cv``).

Rendering (``STEWARD_BENCH_RENDERER``, default ``native``):
  native          ManiSkill3's own SAPIEN 3 renderer (Vulkan GPU or Mesa lavapipe on CPU/NPU hosts)
  npu_tex         Ascend NPU T2 textured clay via ``sapien3_renderer.py``
  tex_lit         Ascend NPU deferred PBR with automatic backend selection (aliases: ``t3``, ``torch_render``)
  t4              Require fused Ascend C PBR on every external camera capture.
  module:factory  custom renderer plugin ``factory(env, cameras)`` returning ``.render(cam) -> (rgb, depth)``

Usage: python maniskill3_port.py --env PickCube-v1 [--robot fetch|panda] --seed 0 --port 21831 --out RUN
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

DEFAULT_BODIES = {"panda": "maniskill3-panda", "panda_wristcam": "maniskill3-panda", "fetch": "maniskill3-fetch", "unitree_g1": "maniskill3-g1"}
DEFAULT_CAMERAS = {"panda": ("base_camera",), "panda_wristcam": ("base_camera", "hand_camera"), "fetch": ("fetch_head", "fetch_hand"),
                   "unitree_g1": ("base_camera", "head_camera")}
G1_ROBOT_ALIASES = {
    "unitree_g1": "unitree_g1_simplified_upper_body_with_head_camera",
    "g1": "unitree_g1_simplified_upper_body_with_head_camera",
    "maniskill3-g1": "unitree_g1_simplified_upper_body_with_head_camera",
    "unitree_g1_simplified_upper_body_with_head_camera": "unitree_g1_simplified_upper_body_with_head_camera",
    "unitree_g1_simplified_upper_body": "unitree_g1_simplified_upper_body",
    "unitree_g1_simplified_legs": "unitree_g1_simplified_legs",
}
G1_ARM_JOINTS = ("shoulder_pitch_joint", "shoulder_roll_joint", "shoulder_yaw_joint", "elbow_pitch_joint", "elbow_roll_joint")
G1_FINGER_EMPTY_TI_M = 0.0289  # measured thumb-to-index link distance when Unitree G1 fingers close empty
G1_PALM_POCKET_X = 0.005  # X offset in base frame from *_tcp_link to 3-finger cage center
G1_PALM_POCKET_Y = 0.018  # inward Y offset from *_tcp_link to 3-finger pinch pocket (+Y right, -Y left)
G1_PALM_POCKET_Z = 0.010  # vertical offset in base frame so fingers clear table and wrap object equator
G1_AT_TARGET_RAD = 0.020
G1_STALL_WINDOW = 5
G1_APPROACH_LEAD_HI = 1.5
G1_APPROACH_LEAD_LO = 0.5
G1_APPROACH_LEAD_MAX_DQ = 0.45
BODY = os.environ.get("STEWARD_BODY", "maniskill3-panda")
CAMERAS = tuple(c for c in os.environ.get("MS3_CAMERAS", "base_camera").split(",") if c)
IMG = rf.camera_size("MS3_IMG")
FETCH_IMG = IMG if os.environ.get("MS3_IMG", "").strip() else rf.camera_size("MS3_FETCH_IMG")
OFFICIAL_SIZE = (128, 128)  # the envs' _default_sensor_configs
PLANAR = ("lift", "reach", "wrist_yaw", "wrist_roll", "wrist_pitch")
FETCH_TOOL_OFFSET = 0.0326
FETCH_LATERAL = 0.0
FETCH_TOOL_DOWN = np.array([[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]], dtype=float)
GRIP_SETTLE_STEPS = 20
FINGER_SETTLE_M = 0.0005
FINGER_HOLD_GAP_M = 0.004
ARM_AT_TARGET_M, ARM_AT_TARGET_RAD = 0.004, 0.025
BASE_AT_TARGET_M, BASE_AT_TARGET_RAD = 0.015, 0.018
STALL_WINDOW = 12
# ManiSkill3 names no task text; the port states each task's goal (its success check) as the instruction
TASK_TEXT = {
    "PickCube-v1": "pick up the red cube and move it to the green sphere",
    "PushCube-v1": "push the cube onto the red-and-white target",
    "StackCube-v1": "pick up the red cube and stack it on the green cube",
    "LiftPegUpright-v1": "lift the peg and stand it upright on the table",
    "PokeCube-v1": "poke the red cube with the peg onto the red-and-white target",
    "PullCube-v1": "pull the cube onto the red-and-white target",
    "PegInsertionSide-v1": "pick up the peg and insert it into the hole in the box",
    "PlaceSphere-v1": "pick up the sphere and place it in the bin",
    "UnitreeG1PlaceAppleInBowl-v1": "pick up the apple and place it into the bowl",
    "UnitreeG1TransportBox-v1": "pick up the box and transport it to the target region",
    "UnitreeG1Stand-v1": "stand upright",
}


def _parse_renderer_spec(raw: str | None = None) -> tuple[str, str]:
    """Return ``(canonical_mode, raw_spec)``. Lazily uses ``renderer_factory`` if present."""
    spec = (raw if raw is not None else os.environ.get("STEWARD_BENCH_RENDERER", "native")).strip() or "native"
    if spec.lower() == "t4":
        return "t4", "t4"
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
        f"STEWARD_BENCH_RENDERER={spec!r}: expected native, npu_tex, tex_lit, t4, torch_render, or module:factory"
    )


def _load_plugin(spec: str, env, cameras: dict):
    mod_name, fn_name = spec.split(":", 1)
    fn = getattr(importlib.import_module(mod_name), fn_name)
    sig = inspect.signature(fn)
    params = [p for p in sig.parameters.values()
              if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)]
    return fn(env, cameras) if len(params) >= 2 else fn(env)


def _ms3_hidden_diagnostics(u) -> tuple[set[int], list[dict]]:
    """Return hidden entity per_scene_ids and visibility diagnostics (names/ids/visibility only, no world coords)."""
    hidden: set[int] = set()
    diag: list[dict] = []
    for ob in getattr(u, "_hidden_objects", []) or []:
        ob_name = str(getattr(ob, "name", "") or "")
        for o in getattr(ob, "_objs", []):
            try:
                ent = o.entity if hasattr(o, "entity") else o
                sid = int(ent.per_scene_id)
                hidden.add(sid)
                vis = None
                try:
                    import sapien
                    rb = ent.find_component_by_type(sapien.render.RenderBodyComponent)
                    if rb is not None:
                        vis = float(getattr(rb, "visibility", 1.0))
                except Exception:
                    pass
                diag.append({
                    "name": str(getattr(ent, "name", "") or ob_name),
                    "per_scene_id": sid,
                    "visibility": vis,
                })
            except Exception:
                pass
    return hidden, diag


def _ms3_hidden_ids(u) -> set[int]:
    return _ms3_hidden_diagnostics(u)[0]


def _np(x) -> np.ndarray:
    if hasattr(x, "detach"):
        return x.detach().cpu().numpy()
    return np.asarray(x)


def _scalar(v):
    a = _np(v)
    if a.size != 1:
        return None
    x = a.reshape(-1)[0]
    return bool(x) if isinstance(x, (bool, np.bool_)) else float(x)


def _rodrigues(axis: np.ndarray, angle: float) -> np.ndarray:
    K = np.array([[0.0, -axis[2], axis[1]], [axis[2], 0.0, -axis[0]], [-axis[1], axis[0], 0.0]])
    return np.eye(3) + math.sin(angle) * K + (1.0 - math.cos(angle)) * (K @ K)


def _wrap_pi(a: float) -> float:
    return (float(a) + math.pi) % (2.0 * math.pi) - math.pi


def _euler_xyz(R: np.ndarray) -> np.ndarray:
    """Intrinsic XYZ Euler angles (Rx(a) @ Ry(b) @ Rz(c)) matching ManiSkill3 PDEEPoseController."""
    ry = math.asin(max(-1.0, min(1.0, float(R[0, 2]))))
    rx = math.atan2(float(-R[1, 2]), float(R[2, 2]))
    rz = math.atan2(float(-R[0, 1]), float(R[0, 0]))
    return np.array([rx, ry, rz], dtype=float)


def _is_finite_number(val) -> bool:
    return not isinstance(val, bool) and isinstance(val, (int, float)) and math.isfinite(float(val))


def _mat_to_quat(R: np.ndarray) -> np.ndarray:
    """Convert a 3x3 rotation matrix to unit quaternion [w, x, y, z]."""
    tr = float(R[0, 0] + R[1, 1] + R[2, 2])
    if tr > 0.0:
        s = 2.0 * math.sqrt(tr + 1.0)
        q = np.array([0.25 * s, (R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s])
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = 2.0 * math.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2])
        q = np.array([(R[2, 1] - R[1, 2]) / s, 0.25 * s, (R[0, 1] + R[1, 0]) / s, (R[0, 2] + R[2, 0]) / s])
    elif R[1, 1] > R[2, 2]:
        s = 2.0 * math.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2])
        q = np.array([(R[0, 2] - R[2, 0]) / s, (R[0, 1] + R[1, 0]) / s, 0.25 * s, (R[1, 2] + R[2, 1]) / s])
    else:
        s = 2.0 * math.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1])
        q = np.array([(R[1, 0] - R[0, 1]) / s, (R[0, 2] + R[2, 0]) / s, (R[1, 2] + R[2, 1]) / s, 0.25 * s])
    if q[0] < 0.0:
        q = -q
    return q


def _quat_to_mat(q: np.ndarray) -> np.ndarray:
    """Convert quaternion [w, x, y, z] to a 3x3 rotation matrix."""
    w, x, y, z = [float(v) for v in (q / np.linalg.norm(q))]
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def _parse_tcp_target(raw, key: str) -> tuple[np.ndarray, np.ndarray | None]:
    if isinstance(raw, dict):
        if "matrix" in raw:
            return _parse_tcp_target(raw["matrix"], key)
        p_raw = raw.get("p") if "p" in raw else (raw.get("pos") if "pos" in raw else raw.get("position"))
        if not isinstance(p_raw, (list, tuple)) or len(p_raw) != 3 or not all(_is_finite_number(v) for v in p_raw):
            raise lb.Unsupported(f"{key}.p must be a 3-element list of finite floats, got {p_raw!r}")
        p_out = np.array([float(v) for v in p_raw], dtype=np.float64)
        q_raw = raw.get("q")
        if q_raw is None:
            return p_out, None
        if not isinstance(q_raw, (list, tuple)) or len(q_raw) != 4 or not all(_is_finite_number(v) for v in q_raw):
            raise lb.Unsupported(f"{key}.q must be a 4-element quaternion [w, x, y, z], got {q_raw!r}")
        q_arr = np.array([float(v) for v in q_raw], dtype=np.float64)
        if float(np.linalg.norm(q_arr)) < 1e-8:
            raise lb.Unsupported(f"{key}.q must have non-zero norm")
        return p_out, _quat_to_mat(q_arr)
    if isinstance(raw, (list, tuple)):
        try:
            arr = np.asarray(raw, dtype=np.float64)
        except (TypeError, ValueError) as exc:
            raise lb.Unsupported(f"{key} must be a 3-vector or 4x4 matrix: {exc}") from exc
        if not np.all(np.isfinite(arr)):
            raise lb.Unsupported(f"{key} contains non-finite values")
        if arr.shape == (3,):
            return arr.copy(), None
        if arr.shape == (4, 4) or (arr.ndim == 1 and arr.size == 16):
            T = arr.reshape(4, 4)
            return T[:3, 3].copy(), T[:3, :3].copy()
    raise lb.Unsupported(f"{key} must be a 4x4 matrix, [x, y, z], or {{'p': ..., 'q': ...}}; got {raw!r}")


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


class ManiSkill3Port(lb.LiberoPort):
    _sensor_capture = None

    def __init__(
        self,
        env_id: str,
        seed: int,
        out: str,
        frame_dt: float,
        robot: str | None = None,
        max_episode_steps: int | None = None,
        show_hidden_visuals: bool | None = None,
    ):  # noqa: D107
        import gymnasium as gym
        import sapien
        import mani_skill.envs  # noqa: F401  (registers the envs)
        from mani_skill.envs.utils.system import backend
        from mani_skill.utils.registration import REGISTERED_ENVS

        self.out, self.frame_dt = out, frame_dt
        os.makedirs(out, exist_ok=True)
        self.env_id, self.seed = env_id, seed
        self.instruction = os.environ.get("MS3_LANG") or TASK_TEXT.get(env_id, "")
        orig_parse = backend.parse_backend_device_id
        backend.parse_backend_device_id = (
            lambda val: (val, None) if isinstance(val, str) and val.startswith("pci:") else orig_parse(val)
        )
        req_robot = (robot if robot is not None else os.environ.get("MS3_ROBOT_UID", "")).strip().lower()
        if not req_robot and os.environ.get("STEWARD_BODY", "").strip() == "maniskill3-g1":
            req_robot = "unitree_g1"
        allowed_robots = {"", "auto", "panda", "panda_wristcam", "fetch", *G1_ROBOT_ALIASES}
        if req_robot not in allowed_robots:
            raise SystemExit(
                f"unsupported --robot / MS3_ROBOT_UID {req_robot!r}; "
                f"expected 'panda', 'panda_wristcam', 'fetch', 'unitree_g1', or 'auto'"
            )
        spec_entry = REGISTERED_ENVS.get(env_id)
        env_cls = getattr(spec_entry, "cls", None) or getattr(spec_entry, "env_cls", None) if spec_entry is not None else None
        init_params = inspect.signature(env_cls.__init__).parameters if env_cls is not None else {}
        accepts_robot_uids = "robot_uids" in init_params
        default_env_g1 = env_id.startswith("UnitreeG1") or (
            accepts_robot_uids and str(init_params["robot_uids"].default).startswith("unitree_g1")
        )
        req_g1 = req_robot in G1_ROBOT_ALIASES or (req_robot in ("", "auto") and default_env_g1)
        sim_backend = os.environ.get("MS3_SIM_BACKEND", "cpu")
        render_backend = os.environ.get("MS3_RENDER_BACKEND") or str(sapien.render.RenderSystem().device)
        kw = {
            "obs_mode": "rgbd",
            "control_mode": "pd_joint_pos" if req_g1 else "pd_ee_delta_pose",
            "num_envs": 1,
            "sim_backend": sim_backend,
            "render_backend": render_backend,
        }
        if req_robot in ("panda", "panda_wristcam", "fetch"):
            kw["robot_uids"] = req_robot
        elif req_robot in G1_ROBOT_ALIASES and accepts_robot_uids:
            kw["robot_uids"] = G1_ROBOT_ALIASES[req_robot]
        img_size = FETCH_IMG if req_robot == "fetch" else IMG
        if img_size:
            kw["sensor_configs"] = {"width": img_size[0], "height": img_size[1]}
        req_max_steps = max_episode_steps
        if req_max_steps is None:
            env_ms = os.environ.get("MS3_MAX_EPISODE_STEPS", "").strip()
            if env_ms:
                req_max_steps = int(env_ms)
        if req_max_steps is not None:
            if int(req_max_steps) <= 0:
                raise SystemExit(f"max_episode_steps must be positive, got {req_max_steps!r}")
            kw["max_episode_steps"] = int(req_max_steps)
        self.renderer_mode, self.renderer_spec = _parse_renderer_spec()
        self._sensor_capture = None
        replace_sensors = self.renderer_mode == "t4" and os.getenv("MS3_NPU_SENSORS") == "1"
        if show_hidden_visuals is None:
            raw_shv = os.environ.get("MS3_SHOW_HIDDEN_VISUALS", "").strip().lower()
            show_hidden_visuals = (not replace_sensors) if not raw_shv else (raw_shv in ("1", "true", "yes"))
        self.show_hidden_visuals = bool(show_hidden_visuals)
        self.env = gym.make(env_id, **kw)
        self.obs, _ = self.env.reset(seed=seed)
        self.u = self.env.unwrapped
        if self.show_hidden_visuals:
            self._ensure_hidden_visuals_shown()
        self.robot_uid = str(getattr(self.u.agent, "uid", "panda")).lower()
        self.is_fetch = self.robot_uid == "fetch"
        self.is_g1 = self.robot_uid.startswith("unitree_g1")
        if not self.is_g1 and self.robot_uid not in ("panda", "panda_wristcam", "fetch"):
            raise SystemExit(
                f"unsupported ManiSkill3 agent.uid {self.robot_uid!r}; "
                f"expected 'panda', 'panda_wristcam', 'fetch', or a 'unitree_g1*' agent"
            )
        if req_robot in G1_ROBOT_ALIASES and not accepts_robot_uids:
            expected = G1_ROBOT_ALIASES[req_robot]
            if req_robot not in ("unitree_g1", "g1", "maniskill3-g1") and self.robot_uid != expected:
                raise SystemExit(
                    f"task {env_id} hardcodes robot_uids={self.robot_uid!r} and does not accept {req_robot!r}"
                )
        body_key = "unitree_g1" if self.is_g1 else self.robot_uid
        self.body = os.environ.get("STEWARD_BODY", "").strip() or DEFAULT_BODIES[body_key]
        env_cams = tuple(c.strip() for c in os.environ.get("MS3_CAMERAS", "").split(",") if c.strip())
        sensor_data = self.obs["sensor_data"]
        if env_cams:
            req_cams = env_cams
        elif self.is_g1:
            req_cams = tuple(c for c in DEFAULT_CAMERAS["unitree_g1"] if c in sensor_data) or tuple(sensor_data)[:1]
        else:
            req_cams = DEFAULT_CAMERAS[self.robot_uid]

        default_spec_steps = gym.spec(env_id).max_episode_steps
        if default_spec_steps is None and env_id in REGISTERED_ENVS:
            default_spec_steps = REGISTERED_ENVS[env_id].max_episode_steps
        wrapper_steps = getattr(self.env, "_max_episode_steps", None)
        spec_steps = wrapper_steps
        if spec_steps is None and self.env.spec is not None:
            spec_steps = self.env.spec.max_episode_steps
        if spec_steps is None:
            spec_steps = default_spec_steps
        self.max_steps = int(spec_steps)
        self.default_max_steps = int(default_spec_steps) if default_spec_steps is not None else self.max_steps
        self.episode = f"maniskill3-{env_id}-s{seed}"
        missing = [c for c in req_cams if c not in sensor_data]
        if missing:
            raise SystemExit(f"requested cameras {missing} absent from {env_id}; available: {list(sensor_data)}")
        self.cameras = {}
        for c in req_cams:
            rgb = _np(sensor_data[c]["rgb"])
            if rgb.ndim == 4:
                rgb = rgb[0]
            self.cameras[c] = (int(rgb.shape[1]), int(rgb.shape[0]))
        self.robot = self.u.agent.robot
        self.links_map = {l.name: l for l in self.robot.get_links()}
        self.all_joint_names = [j.name for j in self.robot.get_active_joints()]
        self.qidx = {n: i for i, n in enumerate(self.all_joint_names)}
        self.qlim = {
            j.name: tuple(float(x) for x in _np(j.get_limits()).reshape(-1)[:2])
            for j in self.robot.get_active_joints()
        }
        self.cc = self.u.agent.controller
        self.action_mapping = dict(getattr(self.cc, "action_mapping", None) or getattr(self.cc, "_action_mapping"))
        self.action_dim = int(self.env.action_space.shape[-1])
        self._pm = None
        if self.is_g1:
            self.root_link = self.links_map["pelvis"]
            self.g1_fixed_root = not any("hip_" in n or "knee_" in n or "ankle_" in n for n in self.all_joint_names)
            self.arm_sides = ("left", "right") if "left_shoulder_pitch_joint" in self.qidx else ("right",)
            self.g1_arm_names = {
                s: [f"{s}_{suf}" for suf in G1_ARM_JOINTS] for s in self.arm_sides
            }
            self.tcp_links = {}
            for s in self.arm_sides:
                if f"{s}_tcp_link" in self.links_map:
                    self.tcp_links[s] = self.links_map[f"{s}_tcp_link"]
                elif hasattr(self.u.agent, f"{s}_palm_link"):
                    self.tcp_links[s] = getattr(self.u.agent, f"{s}_palm_link")
                else:
                    self.tcp_links[s] = getattr(self.u.agent, "tcp", self.root_link)
            self.tcp = self.tcp_links["right"]
            self.arm_root_link = self.root_link
            self.arm_names = [n for s in self.arm_sides for n in self.g1_arm_names[s]]
            self.g1_finger_names = {
                s: [str(n) for n in getattr(self.u.agent, f"{s}_finger_joints", []) if str(n) in self.qidx]
                for s in self.arm_sides
            }
            self.finger_names = [n for s in self.arm_sides for n in self.g1_finger_names[s]]
            body_ctrl = self.cc.controllers.get("body") or next(iter(self.cc.controllers.values()))
            self.g1_ctrl_joints = [j.name for j in body_ctrl.joints]
            self.g1_ctrl_norm = bool(getattr(body_ctrl.config, "normalize_action", False))
            self.q_cmd = {n: self._q(n) for n in self.all_joint_names}
            self.g1_closed = {s: None for s in self.arm_sides}
            self.g1_grip_steps = {s: GRIP_SETTLE_STEPS for s in self.arm_sides}
            self.g1_grip_prev = {s: self._g1_finger_sum(s) for s in self.arm_sides}
            self._g1_releasing = {s: False for s in self.arm_sides}
            self._g1_carry_pocket_x: dict[str, float] = {}
            self.g1_finger_set = {n for n in self.all_joint_names if any(
                n.startswith(f"{s}_{suf}") for s in ("left", "right")
                for suf in ("zero", "one", "two", "three", "four", "five", "six")
            )}
            self._g1_stall_hist: list[float] = []
            self._g1_stalled = False
            self.pos_bound, self.rot_bound, self.rot_scale, self.ctrl_frame = 0.05, 0.25, -0.25, "root"
        else:
            self.tcp = self.u.agent.tcp
            self.root_link = self.links_map["base_link" if self.is_fetch else "panda_link0"]
            arm_ctrl = self.cc.controllers["arm"]
            cfg = arm_ctrl.config
            arm_root_name = str(getattr(cfg, "root_link_name", "") or self.root_link.name)
            self.arm_root_link = self.links_map[arm_root_name]
            self.arm_names = [j.name for j in arm_ctrl.joints] if self.is_fetch else [f"panda_joint{i}" for i in range(1, 8)]
            grip_ctrl = self.cc.controllers["gripper"]
            self.finger_names = (
                [j.name for j in grip_ctrl.joints] if self.is_fetch else ["panda_finger_joint1", "panda_finger_joint2"]
            )
            self.pos_bound = float(np.asarray(cfg.pos_upper, float).reshape(-1)[0])
            self.rot_bound = float(np.asarray(cfg.rot_upper, float).reshape(-1)[0])
            # ManiSkill3 PDEEPoseController._clip_and_scale_action multiplies rot_action by cfg.rot_lower (negative).
            self.rot_scale = float(np.asarray(cfg.rot_lower, float).reshape(-1)[0])
            self.ctrl_frame = str(cfg.frame)

        self.tool_offset = FETCH_TOOL_OFFSET
        self.lateral = FETCH_LATERAL
        self.tool_down = FETCH_TOOL_DOWN
        self.body_names: list[str] = []
        self.body_bound = 0.1
        self.base_joint_names: list[str] = []
        self.base_v_max, self.base_w_max = 1.0, 3.14
        self.torso_name: str | None = None
        self.torso_goal = 0.0
        self.torso_explicit = False
        self.head_goal = [0.0, 0.0]
        self.shoulder_zero_z = 0.786
        if self.is_fetch:
            body_ctrl = self.cc.controllers["body"]
            self.body_names = [j.name for j in body_ctrl.joints]
            self.body_bound = float(np.asarray(body_ctrl.config.upper, float).reshape(-1)[0])
            base_ctrl = self.cc.controllers["base"]
            self.base_joint_names = [j.name for j in base_ctrl.joints]
            b_up = np.asarray(base_ctrl.config.upper, float).reshape(-1)
            self.base_v_max, self.base_w_max = float(b_up[0]), float(b_up[1])
            self.torso_name = "torso_lift_joint"
            self.torso_goal = self._q(self.torso_name)
            p_r, R_r = self._root()
            p_sh, _ = self._mat(self.links_map["shoulder_lift_link"].pose)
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
        self.gap_prev = self._gap() if not self.is_g1 else 0.0
        self.telemetry_frames = 0
        self.steps = 0
        self.t = 0.0
        self._toff = 0.0
        self.success_now, self.success_step = False, None
        self.terminated, self.truncated = False, False
        self.last_info = {}
        self.n_frames, self.next_frame = 0, 0.0
        self.renderer = None
        self.renderer_label = (
            "native_sapien3" if self.renderer_mode == "native"
            else (self.renderer_spec if self.renderer_mode == "plugin" else self.renderer_mode)
        )
        self._hidden_ids, self.hidden_objects_diag = _ms3_hidden_diagnostics(self.u)
        self._ext_renderer = None
        self._s3_renderer = None
        if self.renderer_mode in ("npu_tex", "tex_lit", "t4"):
            from sapien3_renderer import Sapien3Renderer

            first_cam = next(iter(self.cameras))
            fw, fh = self.cameras[first_cam]
            K0 = _np(self.obs["sensor_param"][first_cam]["intrinsic_cv"]).astype(np.float64)
            if K0.ndim == 3:
                K0 = K0[0]
            near = float(getattr(self.u._sensors[first_cam].camera, "near", 0.01))
            self._s3_renderer = Sapien3Renderer(
                self.u.scene.sub_scenes[0],
                {"name": first_cam, "W": fw, "H": fh, "K_mat": K0, "Twc": self._cam_pose(first_cam), "near": near},
                mode=self.renderer_mode,
                opacity_depth=False,
                hidden_ids=(set() if self.show_hidden_visuals else self._hidden_ids),
                task="live",
                name=f"live_s{seed}",
            )
            if replace_sensors:
                try:
                    self._install_sensor_capture()
                except BaseException:
                    self._close_renderer()
                    raise
            atexit.register(self._close_renderer)
        elif self.renderer_mode == "plugin":
            self._ext_renderer = _load_plugin(self.renderer_spec, self.env, dict(self.cameras))
            atexit.register(self._close_renderer)
        self.sink = EvalSink(out, bridged=getattr(self.__class__, "_orig_wait_until", None) is not None)
        atexit.register(self.sink.close)
        self._check_profile_cameras()
        if frame_dt > 0:
            os.makedirs(os.path.join(out, "frames"), exist_ok=True)
            self._frame()
        self._dump()

    def _ensure_hidden_visuals_shown(self) -> None:
        """Unhide visual-only goal markers (e.g., PickCube goal_site) when show_hidden_visuals is enabled."""
        if not getattr(self, "show_hidden_visuals", False):
            return
        try:
            import sapien
        except Exception:
            sapien = None
        for ob in getattr(self.u, "_hidden_objects", []) or []:
            try:
                if hasattr(ob, "show_visual"):
                    ob.show_visual()
            except Exception:
                pass
            if sapien is not None:
                for o in getattr(ob, "_objs", []) or []:
                    try:
                        ent = o.entity if hasattr(o, "entity") else o
                        rb = ent.find_component_by_type(sapien.render.RenderBodyComponent)
                        if rb is not None and float(getattr(rb, "visibility", 1.0)) <= 0.0:
                            rb.visibility = 1.0
                    except Exception:
                        pass

    def _install_sensor_capture(self) -> None:
        """Validate the reset schema and replace only this environment's RGB-D callback."""
        import torch

        data = self.obs["sensor_data"]
        if not data or set(data) != set(self.u._sensors) or self.u.gpu_sim_enabled:
            raise RuntimeError("MS3_NPU_SENSORS requires one CPU environment with RGB-D cameras")
        self._sensor_sizes = {}
        for name, images in data.items():
            if set(images) != {"rgb", "depth"}:
                raise RuntimeError(f"Unsupported ManiSkill3 sensor channels for {name}: {list(images)}")
            rgb, depth = images["rgb"], images["depth"]
            if (rgb.ndim != 4 or rgb.shape[0] != 1 or rgb.shape[-1] != 3 or rgb.dtype != torch.uint8
                    or depth.shape != (*rgb.shape[:-1], 1) or depth.dtype != torch.int16
                    or rgb.device.type != "cpu" or depth.device.type != "cpu"):
                raise RuntimeError(f"Expected batched CPU uint8 RGB and int16 millimetres for {name}")
            self._sensor_sizes[name] = (rgb.shape[2], rgb.shape[1])
        self._sensor_scene = self.u.scene
        self._sensor_capture = self.u._get_obs_sensor_data
        self.u._get_obs_sensor_data = self._capture_rgbd
        self.obs["sensor_data"] = self._capture_rgbd()
        self._s3_renderer.runtime["sensor_cameras"] = list(self._sensor_sizes)

    def _capture_rgbd(self, apply_texture_transforms: bool = True) -> dict:
        """Render all live views once, including sensors outside the port's public camera subset."""
        import torch

        if not apply_texture_transforms:
            raise RuntimeError("MS3_NPU_SENSORS only supports transformed RGB-D observations")
        if self.u.scene is not self._sensor_scene or self.u._sensors.keys() != self._sensor_sizes.keys():
            raise RuntimeError("ManiSkill3 scene reconfigured, create a new port for this episode")
        if not self.show_hidden_visuals:
            for obj in self.u._hidden_objects:
                obj.hide_visual()
        self.u.scene.update_render(update_sensors=True, update_human_render_cameras=False)
        params = self.u.get_sensor_params()
        views = {name: self._view(name, size, params[name]) for name, size in self._sensor_sizes.items()}
        frames = self._s3_renderer.render_views(views)
        result = {}
        for name, (w, h) in self._sensor_sizes.items():
            rgb, z = frames[name]
            if (rgb.shape != (h, w, 3) or rgb.dtype != np.uint8 or z.shape != (h, w)
                    or not np.isfinite(z).all()):
                raise RuntimeError(f"Invalid T4 RGB-D frame for {name}")
            # The minimal shader stores negative camera Z in R16_SINT. Negating
            # saturated INT16_MIN in int16 retains ManiSkill's out-of-range sentinel.
            mm = -np.clip(z * -1000, np.iinfo(np.int16).min, 0).astype(np.int16)
            result[name] = {"rgb": torch.from_numpy(rgb[None]), "depth": torch.from_numpy(mm[None, ..., None])}
        return result

    def _close_renderer(self) -> None:
        if self._sensor_capture is not None:
            self.u._get_obs_sensor_data = self._sensor_capture
            self._sensor_capture = None
            self._sensor_scene = None
        for obj in (self._s3_renderer, self._ext_renderer):
            if obj is not None and hasattr(obj, "close"):
                try:
                    obj.close()
                except Exception:
                    pass
        self._s3_renderer = None
        self._ext_renderer = None

    def _check_profile_cameras(self) -> None:
        """Refuse an episode whose camera mount disagrees with ``$STEWARD_PROFILE_PATH`` by more than 1 mm."""
        path = os.environ.get("STEWARD_PROFILE_PATH")
        if not path:
            return
        with open(path) as f:
            prof = json.load(f)
        if prof.get("id") != self.body:
            raise SystemExit(f"{path}: id {prof.get('id')!r} != {self.body!r}")
        if self.is_fetch:
            arm0 = (prof.get("arms") or [{}])[0]
            if "tool_offset" in arm0:
                self.tool_offset = float(arm0["tool_offset"])
            if "lateral" in arm0:
                self.lateral = float(arm0["lateral"])
            td = ((arm0.get("tcp") or {}).get("tool_down"))
            if td is not None:
                self.tool_down = np.asarray(td, dtype=float)
        for cam in prof.get("cameras", []):
            cid = cam.get("id")
            host = cam.get("body")
            if cid not in self.cameras:
                continue
            if not self.is_fetch and not self.is_g1 and host != "panda_link0":
                continue
            if self.is_g1 and cid == "base_camera" and self.env_id != "UnitreeG1PlaceAppleInBowl-v1":
                continue
            if host not in self.links_map:
                continue
            p0, R0 = self._mat(self.links_map[host].pose)
            T = self._cam_pose(cid)
            live = R0.T @ (T[:3, 3] - p0)
            gap = float(np.linalg.norm(live - np.asarray(cam["mount"]["p"], float)))
            if gap > 0.001:
                raise SystemExit(
                    f"camera {cid} in {self.env_id} is {gap * 1000:.1f} mm from profile {self.body}'s mount; "
                    f"this task needs its own camera profile"
                )

    # ---- state ---------------------------------------------------------------------------------------------------
    @staticmethod
    def _mat(pose):
        T = _np(pose.to_transformation_matrix())
        if T.ndim == 3:
            T = T[0]
        return np.asarray(T[:3, 3], float), np.asarray(T[:3, :3], float)

    def _root(self):
        return self._mat(self.root_link.pose)

    def _q(self, name):
        return float(_np(self.robot.get_qpos()).reshape(-1)[self.qidx[name]])

    def _gap(self) -> float:
        return sum(abs(self._q(n)) for n in self.finger_names)

    def _sim_time(self) -> float:
        return self.t + self._toff if (self.is_fetch or self.is_g1) else self.t

    def _odometry(self) -> dict:
        if not self.is_fetch and (not self.is_g1 or self.g1_fixed_root):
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
        if self.is_g1:
            return {n: self._q(n) for n in self.all_joint_names}
        if not self.is_fetch:
            return {n: self._q(n) for n in self.arm_names + self.finger_names}
        out = self.virtual_joints()
        for n in self.all_joint_names:
            out[n] = self._q(n)
        return out

    def _g1_finger_sum(self, side: str) -> float:
        return sum(abs(self._q(n)) for n in self.g1_finger_names[side])

    def _g1_opening_m(self, side: str) -> float:
        t_name, i_name, m_name = f"{side}_two_link", f"{side}_four_link", f"{side}_six_link"
        if t_name not in self.links_map or i_name not in self.links_map:
            return 0.0
        pt, _ = self._mat(self.links_map[t_name].pose)
        pi, _ = self._mat(self.links_map[i_name].pose)
        gap = float(np.linalg.norm(pt - pi)) - G1_FINGER_EMPTY_TI_M
        if m_name in self.links_map:
            pm, _ = self._mat(self.links_map[m_name].pose)
            gap = max(gap, float(np.linalg.norm(pt - pm)) - 0.0325)
        return max(0.0, gap)

    def _g1_finger_settled(self, side: str) -> bool:
        steps = self.g1_grip_steps[side]
        min_steps = 8 if self.g1_closed[side] else 4
        return steps >= GRIP_SETTLE_STEPS or (
            steps >= min_steps and abs(self._g1_finger_sum(side) - self.g1_grip_prev[side]) < 0.02
        )

    def _g1_gripper_entry(self, side: str) -> dict:
        fq = [self._q(n) for n in self.g1_finger_names[side]]
        closed = self.g1_closed[side]
        state = None if closed is None else ("closed" if closed else "open")
        opening_m = self._g1_opening_m(side)
        settled = self._g1_finger_settled(side)
        if closed is None:
            holding: bool | None = None
        elif not closed:
            holding = False
        elif not settled:
            holding = None
        else:
            # SAPIEN PD controllers settle empty fingers around openingM < 0.013m; grasped objects keep >= 0.040m
            holding = bool(opening_m > 0.022)
        return {"state": state, "holding": holding, "openingM": round(opening_m, 6), "fingerQpos": fq}

    def _g1_pocket_vec(self, side: str, p_root_y: float) -> np.ndarray:
        """3-finger palm pocket offset in base frame, compensating radial shoulder-yaw reach across midline."""
        pocket_y = G1_PALM_POCKET_Y if side == "right" else -G1_PALM_POCKET_Y
        if self.g1_closed.get(side) and side in self._g1_carry_pocket_x:
            pocket_x = self._g1_carry_pocket_x[side]
        else:
            # When reaching inward across the torso midline, shoulder+torso yaw rotates the palm inward,
            # shifting the 3-finger cage deeper along -X by up to ~15 mm relative to straight-ahead reach.
            y_inward = (float(p_root_y) + 0.18) if side == "right" else (0.18 - float(p_root_y))
            cross_t = max(0.0, min(1.0, (y_inward - 0.172) / 0.012))
            pocket_x = G1_PALM_POCKET_X - 0.015 * cross_t
        return np.array([pocket_x, pocket_y, G1_PALM_POCKET_Z], dtype=np.float64)

    def _g1_tcp_pose_root(self, side: str) -> dict:
        p0, R0 = self._root()
        p, R = self._mat(self.tcp_links[side].pose)
        p_r = R0.T @ (p - p0)
        p_r[2] += float(p0[2])
        p_r += self._g1_pocket_vec(side, float(p_r[1]))
        R_r = R0.T @ R
        q_r = _mat_to_quat(R_r)
        T = np.eye(4, dtype=np.float64)
        T[:3, :3] = R_r
        T[:3, 3] = p_r
        return {
            "p": [round(float(v), 6) for v in p_r],
            "q": [round(float(v), 6) for v in q_r],
            "matrix": [[round(float(T[r, c]), 6) for c in range(4)] for r in range(4)],
        }

    def gripper(self) -> dict:
        if self.is_g1:
            return self._g1_gripper_entry("right")
        q = [self._q(n) for n in self.finger_names]
        state = None if self.closed is None else ("closed" if self.closed else "open")
        if not self.is_fetch:
            return {"state": state, "holding": None, "fingerQpos": q}
        gap = abs(q[0]) + abs(q[1])
        settled = self.grip_steps >= 3 and abs(gap - self.gap_prev) < FINGER_SETTLE_M
        return {"state": state, "holding": bool(self.closed and settled and gap > FINGER_HOLD_GAP_M), "fingerQpos": q}

    def tcp_world(self):
        return self._mat(self.tcp.pose)

    def identity(self) -> dict:
        if not self.is_g1:
            return {"robotId": "robot-1", "embodiment": self.body, "horizonSteps": self.max_steps}
        p0, R0 = self._root()
        mounts = {}
        for s in self.arm_sides:
            lname = f"{s}_shoulder_pitch_link"
            if lname in self.links_map:
                pm, _ = self._mat(self.links_map[lname].pose)
                p_base = R0.T @ (pm - p0)
                p_floor = [round(float(p_base[0]), 4), round(float(p_base[1]), 4), round(float(p_base[2] + p0[2]), 4)]
                mounts[s] = {"link": lname, "p": p_floor}
        return {
            "robotId": "robot-1",
            "embodiment": self.body,
            "robot": self.robot_uid,
            "fixedRoot": self.g1_fixed_root,
            "fixedHeading": False,
            "base": {
                "footprint": [0.2025, 0.3318],
                "centre": [0.0371, 0.0],
                "pivot": [0.0, 0.0],
                "height": 0.7609,
                "groundClearance": 0.0014,
            },
            "mounts": mounts,
            "grippers": {s: self.tcp_links[s].name for s in self.arm_sides},
            "joints": list(self.g1_ctrl_joints),
            "cameras": list(self.cameras),
            "horizonSteps": self.max_steps,
        }

    def proprioception(self) -> dict:
        if not self.is_g1:
            g = self.gripper()
            out = {"stamp": self._sim_time(), "episode": self.episode, "steps": self.steps,
                   "horizonSteps": self.max_steps, "joints": self.joints(),
                   "grippers": {"gripper": g}, "gripper": g, "odometry": self._odometry()}
            if self.is_fetch:
                p0, _ = self._root()
                p_tcp, _ = self.tcp_world()
                out["tcp"] = [round(float(p_tcp[0]), 5), round(float(p_tcp[1]), 5), round(float(p_tcp[2] - p0[2]), 5)]
            return out
        grippers = {s: self._g1_gripper_entry(s) for s in self.arm_sides}
        g_left = grippers.get("left", grippers["right"])
        g_right = grippers["right"]
        holds = [g["holding"] for g in grippers.values()]
        if any(h is True for h in holds):
            agg_holding: bool | None = True
        elif all(h is False for h in holds):
            agg_holding = False
        else:
            agg_holding = None
        states = [g["state"] for g in grippers.values()]
        agg_state = states[0] if all(s == states[0] for s in states) else next((s for s in states if s is not None), None)
        out = {
            "stamp": self._sim_time(),
            "episode": self.episode,
            "steps": self.steps,
            "horizonSteps": self.max_steps,
            "joints": self.joints(),
            "grippers": grippers,
            "gripper": {"state": agg_state, "holding": agg_holding, **grippers},
            "odometry": self._odometry(),
        }
        if "left" in self.arm_sides:
            left_tcp = self._g1_tcp_pose_root("left")
            out["gripper_left"] = g_left
            out["left_tcp"] = left_tcp
            out["tcp_left"] = left_tcp
        right_tcp = self._g1_tcp_pose_root("right")
        out["gripper_right"] = g_right
        out["right_tcp"] = right_tcp
        out["tcp_right"] = right_tcp
        return out

    def _cam_pose(self, cam):
        return self._camera_pose_cv(self.obs["sensor_param"][cam])

    @staticmethod
    def _camera_pose_cv(params):
        E = _np(params["extrinsic_cv"]).astype(float)  # world -> camera (OpenCV axes)
        if E.ndim == 3:
            E = E[0]
        if E.shape == (3, 4):
            E = np.vstack([E, [0, 0, 0, 1]])
        return np.linalg.inv(E)

    def _view(self, name, size, params):
        w, h = size
        sensor = self.u._sensors[name]
        config = getattr(sensor, "config", None)
        far = getattr(sensor.camera, "far", getattr(config, "far", None))
        K = _np(params["intrinsic_cv"]).astype(np.float64)
        if K.ndim == 3:
            K = K[0]
        return {
            "K": (float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2])),
            "Twc": self._camera_pose_cv(params),
            "H": h, "W": w,
            "near": float(getattr(sensor.camera, "near", 0.01)),
            "far": float(far) if far is not None and os.getenv("STEWARD_RENDER_PIPELINE") == "t6" else None,
            "black_clear": getattr(config, "shader_pack", None) == "minimal",
        }

    def camera_fovy(self, cam: str) -> float:
        K = _np(self.obs["sensor_param"][cam]["intrinsic_cv"]).astype(float)
        if K.ndim == 3:
            K = K[0]
        h = self.cameras[cam][1]
        return float(np.degrees(2.0 * np.arctan(0.5 * h / K[1, 1])))

    def kinematics(self) -> dict:
        poses = {c: self._cam_pose(c) for c in self.cameras}
        ref = "head_camera" if "head_camera" in self.cameras else next(iter(self.cameras))
        inv = np.linalg.inv(poses[ref])
        return {"stamp": self._sim_time(), "reference_camera": ref, "calibration_source": "rig_calibration",
                "camera_axes": "opencv_x_right_y_down_z_forward", "joint_encoders": self.joints(),
                "views": {c: {"camera_to_reference": np.round(inv @ poses[c], 12).tolist(), "width": w, "height": h}
                          for c, (w, h) in self.cameras.items()}}

    def image(self, cam: str):
        if cam not in self.cameras:
            raise KeyError(f"no camera {cam!r}; port cameras: {list(self.cameras)}")
        if self.renderer_mode == "t4" and self._s3_renderer is None:
            raise RuntimeError("ManiSkill3 T4 renderer is unavailable")
        if self._s3_renderer is not None and self._sensor_capture is None:
            views = {cam: self._view(cam, self.cameras[cam], self.obs["sensor_param"][cam])}
            rgb, depth = self._s3_renderer.render_views(views)[cam]
            return np.ascontiguousarray(rgb[..., :3], dtype=np.uint8), np.asarray(depth, dtype=np.float64)
        if self._ext_renderer is not None:
            out = self._ext_renderer.render(cam) if hasattr(self._ext_renderer, "render") else self._ext_renderer(cam)
            rgb = np.ascontiguousarray(out[0][..., :3], dtype=np.uint8)
            depth = np.asarray(out[1], dtype=np.float64)
            if depth.ndim == 3:
                depth = depth[..., 0]
            return rgb, depth
        img = self.obs["sensor_data"][cam]
        rgb = _np(img["rgb"])
        if rgb.ndim == 4:
            rgb = rgb[0]
        depth = _np(img["depth"])
        if depth.ndim == 4:
            depth = depth[0]
        if depth.ndim == 3:
            depth = depth[..., 0]
        # ManiSkill3's default/minimal shaders return depth as int16 in millimeters.
        depth_m = depth.astype(np.float64) / 1000.0 if np.issubdtype(depth.dtype, np.integer) else depth.astype(np.float64)
        return np.ascontiguousarray(rgb[..., :3], dtype=np.uint8), depth_m

    def rgbd(self, cam) -> bytes:
        return super().rgbd(cam or next(iter(self.cameras)))

    def camera_png(self, cam, width=None, height=None) -> bytes:
        return super().camera_png(cam or next(iter(self.cameras)), width, height)

    # ---- commands ------------------------------------------------------------------------------------------------
    def _ensure_pm(self):
        if self._pm is None:
            self._pm = self.robot._objs[0].create_pinocchio_model()
            lnames = [l.name for l in self.robot.get_links()]
            self._pm_lidx = {n: i for i, n in enumerate(lnames)}
            self._pm_base_idx = self._pm_lidx[self.root_link.name]
            self._pm_tcp_idx = self._pm_lidx[self.tcp.name]

    def _fk_tcp_root(self, q_overrides: dict[str, float]) -> np.ndarray:
        """Forward kinematics of ``gripper_link`` in ``base_link`` frame for explicit arm-joint commands."""
        self._ensure_pm()
        qv = _np(self.robot.get_qpos()).reshape(-1).astype(float).copy()
        for name, val in q_overrides.items():
            idx = self.qidx[name]
            lo, hi = self.qlim[name]
            if math.isfinite(lo) and math.isfinite(hi):
                val = min(max(float(val), lo), hi)
            qv[idx] = float(val)
        self._pm.compute_forward_kinematics(qv)
        Tb = _np(self._pm.get_link_pose(self._pm_base_idx).to_transformation_matrix())
        Tt = _np(self._pm.get_link_pose(self._pm_tcp_idx).to_transformation_matrix())
        return np.linalg.inv(Tb) @ Tt

    def _solve_g1_arm_ik(
        self, side: str, p_root: np.ndarray, R_root: np.ndarray | None, q_base: dict[str, float], *, iters: int = 120
    ) -> dict[str, float]:
        """Solve position-priority SAPIEN Pinocchio DLS IK (with waist torso yaw & null-space orientation)."""
        self._ensure_pm()
        base_idx = self._pm_lidx[self.root_link.name]
        tcp_idx = self._pm_lidx[self.tcp_links[side].name]
        other_side = "left" if side == "right" else "right"
        use_torso = "torso_joint" in self.qidx and not bool(self.g1_closed.get(other_side))
        arm_names = (["torso_joint"] if use_torso else []) + list(self.g1_arm_names[side])
        jidxs = [self.qidx[n] for n in arm_names]
        n_j = len(jidxs)
        rng = np.array([self.qlim[n] for n in arm_names], dtype=np.float64)
        for i_j, jn in enumerate(arm_names):
            if jn == "torso_joint":
                # Never rotate the active shoulder backward away from the front workspace (which also swings the idle arm in)
                t_lo, t_hi = (-0.15, 0.45) if side == "right" else (-0.45, 0.15)
                rng[i_j, 0] = max(rng[i_j, 0], t_lo)
                rng[i_j, 1] = min(rng[i_j, 1], t_hi)
            elif jn == "right_shoulder_roll_joint":
                # Keep right upper arm in natural non-colliding abduction range
                rng[i_j, 0] = max(rng[i_j, 0], -0.60)
                rng[i_j, 1] = min(rng[i_j, 1], 0.06)
            elif jn == "left_shoulder_roll_joint":
                # Keep left upper arm in natural non-colliding abduction range
                rng[i_j, 0] = max(rng[i_j, 0], -0.06)
                rng[i_j, 1] = min(rng[i_j, 1], 0.60)
            elif R_root is None and jn.endswith("_elbow_roll_joint"):
                # Keep 5-DoF hand upright so grasped objects are not dumped by wrist roll flips
                rng[i_j, 0] = max(rng[i_j, 0], -0.35)
                rng[i_j, 1] = min(rng[i_j, 1], 0.35)

        pocket_vec = self._g1_pocket_vec(side, float(p_root[1]))
        qv0 = np.array([q_base[n] for n in self.all_joint_names], dtype=np.float64)
        q_cur = np.clip(qv0[jidxs], rng[:, 0], rng[:, 1])
        s_in = 0.25 if side == "left" else -0.25
        t_lo, t_hi = (-0.15, 0.45) if side == "right" else (-0.45, 0.15)
        t_hint = max(t_lo, min(t_hi, math.atan2(float(p_root[1]), max(0.15, float(p_root[0]))) + (-0.30 if side == "left" else 0.30)))
        arm_seeds = [
            np.array([-0.4, s_in, 0.0, 1.0, 0.0], dtype=np.float64),
            np.array([0.0, s_in, 0.0, 1.2, 0.0], dtype=np.float64),
            np.array([-0.8, 0.0, 0.0, 0.8, 0.0], dtype=np.float64),
            np.array([-0.55, s_in * 0.5, 0.0, 0.65, 0.0], dtype=np.float64),
        ]
        if use_torso:
            seeds = [q_cur] + [np.concatenate([[t_hint], s]) for s in arm_seeds] + [np.concatenate([[0.0], arm_seeds[0]])]
        else:
            seeds = [q_cur] + arm_seeds
        eye3 = 1e-4 * np.eye(3, dtype=np.float64)
        eye3_polish = 1e-5 * np.eye(3, dtype=np.float64)
        eye3_rot = 1e-2 * np.eye(3, dtype=np.float64)
        eye_j = np.eye(n_j, dtype=np.float64)
        best_dp = math.inf
        best_key: tuple[int, float] = (2, math.inf)
        best_q = q_cur.copy()

        for s_idx, q0 in enumerate(seeds):
            qv = qv0.copy()
            q = np.clip(q0, rng[:, 0], rng[:, 1])
            dp = math.inf
            for _ in range(iters):
                qv[jidxs] = q
                self._pm.compute_forward_kinematics(qv)
                self._pm.compute_full_jacobian(qv)
                Tb = _np(self._pm.get_link_pose(base_idx).to_transformation_matrix())
                Tt = _np(self._pm.get_link_pose(tcp_idx).to_transformation_matrix())
                pt_w = Tb[:3, 3] + Tb[:3, :3] @ (p_root - pocket_vec)
                ep = pt_w - Tt[:3, 3]
                dp = float(np.linalg.norm(ep))
                J_loc = _np(self._pm.get_link_jacobian(tcp_idx, local=True))[:, jidxs]
                Jp = Tt[:3, :3] @ J_loc[:3, :]
                Jp_pinv = Jp.T @ np.linalg.solve(Jp @ Jp.T + eye3, np.eye(3, dtype=np.float64))
                dq_pos = Jp_pinv @ ep
                if R_root is not None:
                    Rt_w = Tb[:3, :3] @ R_root
                    er = lb._rotvec(Rt_w @ Tt[:3, :3].T)
                    dr = float(np.linalg.norm(er))
                    if dp < 0.001 and dr < 0.02:
                        break
                    # Strictly project orientation step into the null space of 3D position Jacobian Jp
                    N = eye_j - Jp_pinv @ Jp
                    Jr = Tt[:3, :3] @ J_loc[3:, :]
                    Jr_null = Jr @ N
                    dq_rot = Jr_null.T @ np.linalg.solve(Jr_null @ Jr_null.T + eye3_rot, er)
                    dq = dq_pos + 0.25 * (N @ dq_rot)
                else:
                    if dp < 0.001:
                        break
                    dq = dq_pos
                mx = float(np.abs(dq).max())
                if mx > 0.35:
                    dq *= 0.35 / mx
                q_next = np.clip(q + dq, rng[:, 0], rng[:, 1])
                if float(np.abs(q_next - q).max()) < 1e-6:
                    break
                q = q_next

            # Pure position-only polish pass if null-space orientation left > 2 mm XYZ residual
            if dp > 0.002:
                for _ in range(40):
                    qv[jidxs] = q
                    self._pm.compute_forward_kinematics(qv)
                    self._pm.compute_full_jacobian(qv)
                    Tb = _np(self._pm.get_link_pose(base_idx).to_transformation_matrix())
                    Tt = _np(self._pm.get_link_pose(tcp_idx).to_transformation_matrix())
                    ep = (Tb[:3, 3] + Tb[:3, :3] @ (p_root - pocket_vec)) - Tt[:3, 3]
                    dp = float(np.linalg.norm(ep))
                    if dp < 0.001:
                        break
                    J_loc = _np(self._pm.get_link_jacobian(tcp_idx, local=True))[:, jidxs]
                    Jp = Tt[:3, :3] @ J_loc[:3, :]
                    dq = Jp.T @ np.linalg.solve(Jp @ Jp.T + eye3_polish, ep)
                    mx = float(np.abs(dq).max())
                    if mx > 0.35:
                        dq *= 0.35 / mx
                    q_next = np.clip(q + dq, rng[:, 0], rng[:, 1])
                    if float(np.abs(q_next - q).max()) < 1e-6:
                        break
                    q = q_next

            qv[jidxs] = q
            self._pm.compute_forward_kinematics(qv)
            Tb = _np(self._pm.get_link_pose(base_idx).to_transformation_matrix())
            Tt = _np(self._pm.get_link_pose(tcp_idx).to_transformation_matrix())
            dp = float(np.linalg.norm(Tb[:3, 3] + Tb[:3, :3] @ (p_root - pocket_vec) - Tt[:3, 3]))
            dr = float(np.linalg.norm(lb._rotvec((Tb[:3, :3] @ R_root) @ Tt[:3, :3].T))) if R_root is not None else 0.0
            # Strictly prioritize < 4 mm XYZ convergence over orientation / joint displacement
            pos_tier = 0 if dp <= 0.004 else 1
            carrying = bool(self.g1_closed.get(side))
            torso_pen = (0.004 * abs(float(q[0]) - t_hint)) if (use_torso and not carrying) else 0.0
            eroll_idx = next((i_j for i_j, jn in enumerate(arm_names) if jn.endswith("_elbow_roll_joint")), None)
            eroll_pen = (0.004 * abs(float(q[eroll_idx]))) if (R_root is None and eroll_idx is not None) else 0.0
            q_jump_w = 0.012 if carrying else 0.001
            score = dp + (0.003 * dr if pos_tier == 0 else 0.0) + q_jump_w * float(np.linalg.norm(q - q_cur)) + torso_pen + eroll_pen
            key = (pos_tier, score)
            if key < best_key:
                best_key, best_dp, best_q = key, dp, q.copy()
            if s_idx == 0 and (not use_torso or carrying) and dp < 0.002 and (R_root is None or dr < 0.05):
                break

        if best_dp > 0.035:
            raise lb.Unsupported(f"{side} TCP target {p_root.tolist()} unreachable (residual {best_dp:.3f} m)")
        return {n: float(val) for n, val in zip(arm_names, best_q)}

    def _parse_g1_grip_val(self, val, key: str) -> bool:
        if val == "open":
            return False
        if val == "close":
            return True
        raise lb.Unsupported(f"{key}: expected 'open' or 'close', got {val!r}")

    def _g1_command(self, cmd: dict) -> dict:
        if not isinstance(cmd, dict):
            raise lb.Unsupported("command body must be a JSON object")
        allowed = {"tcp_left", "tcp_right", "joints", "gripper", "gripper_left", "gripper_right"}
        unknown = sorted(set(cmd) - allowed)
        if unknown:
            if "base" in unknown and self.g1_fixed_root:
                raise lb.Unsupported("base motion unsupported on fixed-root Unitree G1 upper-body (fixedRoot=True)")
            raise lb.Unsupported(f"not translatable to ManiSkill3 Unitree G1 pd_joint_pos action: {unknown}")

        new_q = dict(self.q_cmd)
        if "joints" in cmd:
            jdict = cmd["joints"]
            if not isinstance(jdict, dict):
                raise lb.Unsupported("joints must be a mapping")
            bad = sorted(set(jdict) - set(self.qidx))
            if bad:
                raise lb.Unsupported(f"unknown joint(s) for {self.body}: {bad}")
            for name, raw in jdict.items():
                if name in self.g1_finger_set:
                    raise lb.Unsupported(f"use 'gripper'/'gripper_left'/'gripper_right' instead of finger joint {name!r}")
                if not _is_finite_number(raw):
                    raise lb.Unsupported(f"non-finite target for joint {name!r}: {raw!r}")
                val = float(raw)
                lo, hi = self.qlim[name]
                new_q[name] = min(max(val, lo), hi) if math.isfinite(lo) and math.isfinite(hi) else val

        for side in self.arm_sides:
            key = f"tcp_{side}"
            if key in cmd:
                if "joints" in cmd and any(n in cmd["joints"] for n in self.g1_arm_names[side]):
                    raise lb.Unsupported(f"cannot combine '{key}' with {side}-arm joint targets")
                p_root, R_root = _parse_tcp_target(cmd[key], key)
                # 5-DoF G1 upper-body arms have no spherical wrist; replace inverted tool_down flips with upright identity
                if R_root is not None and float(R_root[2, 2]) < 0.0:
                    R_root = np.eye(3, dtype=np.float64)
                p_ik = p_root.copy()
                p_ik[2] -= float(self._root()[0][2])
                solved = self._solve_g1_arm_ik(side, p_ik, R_root, new_q)
                new_q.update(solved)
                # While carrying with one arm, fold the idle arm outward so torso rotation never collides it with the held object
                other = "left" if side == "right" else "right"
                if (
                    bool(self.g1_closed.get(side))
                    and other in self.arm_sides
                    and f"tcp_{other}" not in cmd
                    and not bool(self.g1_closed.get(other))
                ):
                    idle_tuck = {
                        f"{other}_shoulder_pitch_joint": -0.15,
                        f"{other}_shoulder_roll_joint": 0.45 if other == "left" else -0.45,
                        f"{other}_elbow_pitch_joint": 1.15,
                    }
                    for jn, val in idle_tuck.items():
                        if jn in new_q and jn in self.qlim:
                            lo_i, hi_i = self.qlim[jn]
                            new_q[jn] = min(max(val, lo_i), hi_i)

        grip_updates: dict[str, bool] = {}
        if "gripper" in cmd:
            grip = cmd["gripper"]
            if isinstance(grip, dict):
                for gk, gv in grip.items():
                    low = str(gk).lower()
                    if low in ("left", "l", "gripper_left", "left_gripper", "left_palm_link", "left_tcp_link"):
                        side = "left"
                    elif low in ("right", "r", "gripper_right", "right_gripper", "right_palm_link", "right_tcp_link"):
                        side = "right"
                    else:
                        raise lb.Unsupported(f"unknown gripper side {gk!r}")
                    if side not in self.arm_sides:
                        raise lb.Unsupported(f"robot {self.robot_uid} has no {side} gripper")
                    grip_updates[side] = self._parse_g1_grip_val(gv, f"gripper.{gk}")
            else:
                closed = self._parse_g1_grip_val(grip, "gripper")
                for side in self.arm_sides:
                    grip_updates[side] = closed
        for side in ("left", "right"):
            key = f"gripper_{side}"
            if key in cmd:
                if side not in self.arm_sides:
                    raise lb.Unsupported(f"robot {self.robot_uid} has no {side} gripper")
                val = next(iter(cmd[key].values())) if isinstance(cmd[key], dict) else cmd[key]
                grip_updates[side] = self._parse_g1_grip_val(val, key)

        changed_sides = []
        was_closed_map: dict[str, bool] = {}
        for side, closed in grip_updates.items():
            was_closed = bool(self.g1_closed[side])
            was_closed_map[side] = was_closed
            open_targets = {
                jn: (self.qlim[jn][0] if abs(self.qlim[jn][1]) >= abs(self.qlim[jn][0]) else self.qlim[jn][1])
                for jn in self.g1_finger_names[side]
            }
            # When releasing a held object, open wide and tilt forearm inward so the object pours vertically downward
            release_targets = open_targets
            already_open = (not closed) and (not was_closed) and all(
                abs(self._q(jn) - open_targets[jn]) < 0.05 for jn in self.g1_finger_names[side]
            )
            if closed != self.g1_closed[side] and not already_open:
                changed_sides.append(side)
            if closed and not was_closed:
                p0_c, R0_c = self._root()
                p_c, _ = self._mat(self.tcp_links[side].pose)
                p_rc = R0_c.T @ (p_c - p0_c)
                y_in = (float(p_rc[1]) + 0.18) if side == "right" else (0.18 - float(p_rc[1]))
                ct = max(0.0, min(1.0, (y_in - 0.172) / 0.012))
                self._g1_carry_pocket_x[side] = G1_PALM_POCKET_X - 0.015 * ct
            elif not closed:
                self._g1_carry_pocket_x.pop(side, None)
            self.g1_closed[side] = closed
            self._g1_releasing[side] = bool(was_closed and not closed)
            zero_j = f"{side}_zero_joint"
            if zero_j in new_q:
                new_q[zero_j] = 0.0
            if was_closed and not closed:
                eroll_j = f"{side}_elbow_roll_joint"
                if eroll_j in new_q:
                    lo_e, hi_e = self.qlim[eroll_j]
                    target_e = -1.6 if side == "right" else 1.6
                    new_q[eroll_j] = min(max(target_e, lo_e), hi_e)
                # Slightly fold elbow back while opening so fingers slide out from underneath the object
                epitch_j = f"{side}_elbow_pitch_joint"
                if epitch_j in new_q:
                    lo_p, hi_p = self.qlim[epitch_j]
                    new_q[epitch_j] = min(max(self._q(epitch_j) + 0.50, lo_p), hi_p)
            for jn in self.g1_finger_names[side]:
                if not closed:
                    new_q[jn] = release_targets[jn]
                else:
                    lo, hi = self.qlim[jn]
                    new_q[jn] = hi if abs(hi) >= abs(lo) else lo

        self.q_cmd = new_q
        self._g1_stall_hist.clear()
        self._g1_stalled = False

        if changed_sides:
            dt = 1.0 / float(self.u.control_freq)
            for s in changed_sides:
                self.g1_grip_steps[s] = 0
                self.g1_grip_prev[s] = self._g1_finger_sum(s)
            all_releasing = all((not grip_updates[s]) and was_closed_map.get(s, False) for s in changed_sides)
            if self.max_steps <= 120:
                max_settle = 9 if all_releasing else min(10, max(5, self.max_steps // 10))
            else:
                max_settle = GRIP_SETTLE_STEPS
            for _ in range(max_settle):
                self.wait_until(None, dt, 600.0)
                eroll_done = all(
                    (not was_closed_map.get(s, False))
                    or grip_updates[s]
                    or f"{s}_elbow_roll_joint" not in self.qidx
                    or abs(self._q(f"{s}_elbow_roll_joint") - self.q_cmd[f"{s}_elbow_roll_joint"]) < 0.15
                    for s in changed_sides
                )
                if eroll_done and all(self._g1_finger_settled(s) for s in changed_sides):
                    break
        return {"ok": True, "t": self._sim_time(), "steps": self.steps}

    def _apply_fetch_joints(self, joints: dict) -> dict[str, float]:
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
            elif name in self.base_joint_names:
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
            T = self._fk_tcp_root(arm_overrides)
            self.arm_goal = (T[:3, 3].copy(), T[:3, :3].copy())
            self._arm_stall_hist.clear()
            self._arm_stalled = False
        return planar

    def command(self, cmd: dict) -> dict:
        if self.is_g1:
            return self._g1_command(cmd)
        if not self.is_fetch:
            unknown = sorted(set(cmd) - {"tcp", "gripper"})
            if unknown:
                raise lb.Unsupported(f"not translatable to ManiSkill3's pd_ee_delta_pose action: {unknown}")
            if "tcp" in cmd:
                T = np.asarray(cmd["tcp"], dtype=float).reshape(4, 4)
                if not np.all(np.isfinite(T)):
                    raise lb.Unsupported("tcp: non-finite pose")
                self.arm_goal = (T[:3, 3].copy(), T[:3, :3].copy())
            if "gripper" in cmd:
                grip = cmd["gripper"]
                val = next(iter(grip.values())) if isinstance(grip, dict) else grip
                if val not in ("open", "close"):
                    raise lb.Unsupported(f"unsupported gripper command: {val!r}")
                self.closed = val == "close"
            return {"ok": True, "t": self._sim_time()}

        allowed = {*PLANAR, "joints", "base", "tcp", "gripper"}
        unknown = sorted(set(cmd) - allowed)
        if unknown:
            raise lb.Unsupported(f"not translatable to ManiSkill3 Fetch action: {unknown}")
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
            j_planar = self._apply_fetch_joints(cmd["joints"])
            planar.update(j_planar)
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
            new_goal = (vals[0], vals[1], _wrap_pi(vals[2]))
            prev_goal = self.base_goal
            keep_stalled = False
            if self._base_stalled and prev_goal is not None:
                odom = self._odometry()
                ox, oy = odom["x"], odom["y"]
                pdx, pdy = prev_goal[0] - ox, prev_goal[1] - oy
                ndx, ndy = new_goal[0] - ox, new_goal[1] - oy
                pdist, ndist = math.hypot(pdx, pdy), math.hypot(ndx, ndy)
                if pdist > 0.04 and ndist > 0.04:
                    cos_dir = (pdx * ndx + pdy * ndy) / (pdist * ndist)
                    if cos_dir > 0.85:
                        keep_stalled = True
            self.base_goal = new_goal
            self._base_arrived_xy = False
            self._base_turning = False
            if not keep_stalled:
                self._base_stall_hist.clear()
                self._base_stalled = False
        if "gripper" in cmd:
            grip = cmd["gripper"]
            val = next(iter(grip.values())) if isinstance(grip, dict) else grip
            if val not in ("open", "close"):
                raise lb.Unsupported(f"unsupported gripper command: {val!r}")
            closed = val == "close"
            already_open = (not closed) and self._gap() > 0.06
            changed = (closed != self.closed) and not already_open
            self.closed = closed
            if changed:
                dt = 1.0 / float(self.u.control_freq)
                self.grip_steps = 0
                self.gap_prev = self._gap()
                max_settle = min(GRIP_SETTLE_STEPS, max(4, self.max_steps // 10)) if self.max_steps <= 120 else GRIP_SETTLE_STEPS
                for _ in range(max_settle):
                    self.wait_until(None, dt, 600.0)
                    if self.grip_steps >= 3 and abs(self._gap() - self.gap_prev) < FINGER_SETTLE_M:
                        break
        return {"ok": True, "t": self._sim_time(), "steps": self.steps}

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
        if "body_translation" in self.ctrl_frame:
            dp = (Rc.T @ (pg - pc)) / self.pos_bound
        else:
            dp = (pg - pc) / self.pos_bound
        R_err = (Rc.T @ Rg) if "body_aligned_body_rotation" in self.ctrl_frame else (Rg @ Rc.T)
        rv = lb._rotvec(R_err)
        ang = float(np.linalg.norm(rv))
        if ang < 1e-9:
            dr = np.zeros(3, dtype=float)
        else:
            step_ang = min(ang, self.rot_bound)
            dr = _euler_xyz(_rodrigues(rv / ang, step_ang)) / self.rot_scale
        return np.concatenate([dp, dr])

    def _body_action(self) -> np.ndarray:
        if self.arm_goal is not None and not self.torso_explicit and self.torso_name is not None:
            t_lo, t_hi = self.qlim[self.torso_name]
            gx_arm = float(self.arm_goal[0][0])
            gz_arm = float(self.arm_goal[0][2])
            if gz_arm > 1.10:
                z_off = 0.0
            elif gx_arm > 0.85:
                z_off = 0.02
            else:
                z_off = 0.15
            ideal = gz_arm - self.shoulder_zero_z + z_off
            self.torso_goal = min(max(ideal, t_lo), t_hi) if math.isfinite(t_lo) and math.isfinite(t_hi) else ideal
        targets = {
            "head_pan_joint": self.head_goal[0],
            "head_tilt_joint": self.head_goal[1],
            self.torso_name: self.torso_goal,
        }
        return np.array([(targets[jn] - self._q(jn)) / self.body_bound for jn in self.body_names], dtype=float)

    def _base_action(self) -> np.ndarray:
        if self.base_goal is None:
            return np.zeros(2, dtype=float)
        gx, gy, gyaw = self.base_goal
        odom = self._odometry()
        x, y, yaw = odom["x"], odom["y"], odom["yaw"]
        dx, dy = gx - x, gy - y
        dist = math.hypot(dx, dy)
        eyaw = _wrap_pi(gyaw - yaw)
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
                    vf = -min(self.base_v_max, 4.5 * dist) * max(0.0, math.cos(rev_eh))
                    om = max(-self.base_w_max, min(self.base_w_max, 4.5 * rev_eh))
                    return np.array([vf / self.base_v_max, om / self.base_w_max], dtype=float)
                if abs(eh) > 0.55:
                    self._base_turning = True
                elif abs(eh) < 0.25:
                    self._base_turning = False
                if self._base_turning:
                    om = max(-self.base_w_max, min(self.base_w_max, 4.5 * eh))
                    return np.array([0.0, om / self.base_w_max], dtype=float)
                vf = min(self.base_v_max, 4.5 * dist) * max(0.0, math.cos(eh))
                om = max(-self.base_w_max, min(self.base_w_max, 4.5 * eh))
                return np.array([vf / self.base_v_max, om / self.base_w_max], dtype=float)
        if abs(eyaw) > BASE_AT_TARGET_RAD:
            om = max(-self.base_w_max, min(self.base_w_max, 4.5 * eyaw))
            return np.array([0.0, om / self.base_w_max], dtype=float)
        return np.zeros(2, dtype=float)

    def _action(self) -> np.ndarray:
        if self.is_g1:
            vals = np.empty(len(self.g1_ctrl_joints), dtype=float)
            carrying = any(self.g1_closed.get(s) for s in self.arm_sides)
            for i, n in enumerate(self.g1_ctrl_joints):
                q_des = self.q_cmd[n]
                if n not in self.g1_finger_set:
                    q_cur = self._q(n)
                    err = q_des - q_cur
                    aerr = abs(err)
                    if aerr > 0.01:
                        if carrying and n == "torso_joint":
                            lead_k = 0.18 if aerr > 0.03 else 0.08
                            max_dq = 0.13
                        elif carrying:
                            lead_k = 0.30 if aerr > 0.03 else 0.10
                            max_dq = 0.16
                        else:
                            lead_k = G1_APPROACH_LEAD_HI if aerr > 0.03 else G1_APPROACH_LEAD_LO
                            max_dq = G1_APPROACH_LEAD_MAX_DQ
                        dq = max(-max_dq, min(max_dq, (1.0 + lead_k) * err))
                        q_des = q_cur + dq
                        lo, hi = self.qlim[n]
                        if math.isfinite(lo) and math.isfinite(hi):
                            q_des = min(max(q_des, lo), hi)
                else:
                    # Rate-limit finger opening ONLY when releasing a held object so it drops vertically
                    side = "left" if n.startswith("left_") else "right"
                    if self.g1_closed.get(side) is False and self._g1_releasing.get(side):
                        q_cur = self._q(n)
                        err = q_des - q_cur
                        max_fdq = 0.14 if self.g1_grip_steps.get(side, 99) < 8 else 0.28
                        if abs(err) > max_fdq:
                            q_des = q_cur + (max_fdq if err > 0 else -max_fdq)
                vals[i] = q_des
            if self.g1_ctrl_norm:
                lo = np.array([self.qlim[n][0] for n in self.g1_ctrl_joints], dtype=float)
                hi = np.array([self.qlim[n][1] for n in self.g1_ctrl_joints], dtype=float)
                span = np.where(hi > lo, hi - lo, 1.0)
                vals = np.clip(2.0 * (vals - lo) / span - 1.0, -1.0, 1.0)
            return vals.astype(np.float32)
        arm = self._arm_action()
        grip = 1.0 if self.closed is None else (-1.0 if self.closed else 1.0)
        if not self.is_fetch:
            return np.clip(np.concatenate([arm, [grip]]), -1.0, 1.0).astype(np.float32)
        act = np.zeros(self.action_dim, dtype=float)
        parts = {"arm": arm, "gripper": np.array([grip]), "body": self._body_action(), "base": self._base_action()}
        for key, (lo, hi) in self.action_mapping.items():
            act[lo:hi] = parts[key]
        return np.clip(act, -1.0, 1.0).astype(np.float32)

    def _g1_max_err(self) -> float:
        return max(
            (abs(self.q_cmd[n] - self._q(n)) for n in self.g1_ctrl_joints if n not in self.g1_finger_set),
            default=0.0,
        )

    def _arm_error(self) -> tuple[float, float]:
        if self.arm_goal is None:
            return 0.0, 0.0
        T = self.tcp_root()
        pg, Rg = self.arm_goal
        dp = float(np.linalg.norm(pg - T[:3, 3]))
        dang = float(np.linalg.norm(lb._rotvec(Rg @ T[:3, :3].T)))
        return dp, dang

    def _moving(self) -> bool:
        if self.is_g1:
            if any(not self._g1_finger_settled(s) for s in self.arm_sides):
                return True
            if self._g1_stalled:
                return False
            return self._g1_max_err() > G1_AT_TARGET_RAD
        if not self.is_fetch:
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
        if self.is_g1:
            for s in self.arm_sides:
                self.g1_grip_prev[s] = self._g1_finger_sum(s)
        else:
            self.gap_prev = self._gap()
        self.obs, _rew, term, trunc, info = self.env.step(self._action())
        if self.show_hidden_visuals:
            self._ensure_hidden_visuals_shown()
        term_s = _scalar(term)
        trunc_s = _scalar(trunc)
        self.terminated = bool(term_s) if term_s is not None else bool(term)
        self.truncated = bool(trunc_s) if trunc_s is not None else bool(trunc)
        self.steps += 1
        if self.is_g1:
            for s in self.arm_sides:
                self.g1_grip_steps[s] += 1
        else:
            self.grip_steps += 1
        self.t = self.steps * dt
        parsed = {}
        for k, v in info.items():
            sv = _scalar(v)
            if sv is not None:
                parsed[k] = sv
        self.last_info = parsed
        ok = bool(parsed.get("success", False))
        self.success_now = ok
        if ok and self.success_step is None:
            self.success_step = self.steps
            self._dump()
        if self.is_g1 and not self._g1_stalled:
            self._g1_stall_hist.append(self._g1_max_err())
            del self._g1_stall_hist[:-G1_STALL_WINDOW]
            if len(self._g1_stall_hist) >= G1_STALL_WINDOW and self._g1_stall_hist[0] - self._g1_stall_hist[-1] < 0.004:
                self._g1_stalled = True
        if self.is_fetch:
            if self.base_goal is not None and not self._base_stalled:
                odom = self._odometry()
                dist = math.hypot(self.base_goal[0] - odom["x"], self.base_goal[1] - odom["y"])
                self._base_stall_hist.append((dist, odom["yaw"]))
                base_win = min(STALL_WINDOW, 8) if (dist > BASE_AT_TARGET_M and not self._base_turning) else STALL_WINDOW
                del self._base_stall_hist[:-STALL_WINDOW]
                if len(self._base_stall_hist) >= base_win:
                    window = self._base_stall_hist[-base_win:]
                    dists = [d for d, _ in window]
                    yaws = [y for _, y in window]
                    net_yaw = abs(_wrap_pi(yaws[-1] - yaws[0]))
                    if dists[0] - dists[-1] < 0.004 and (not self._base_turning or net_yaw < 0.02):
                        self._base_stalled = True
            if self.arm_goal is not None and not self._arm_stalled:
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
            if self.steps >= self.max_steps or self.success_step is not None or self.terminated or self.truncated:
                self._dump()
                raise lb.EpisodeOver(
                    f"episode over at step {self.steps} (horizon {self.max_steps}, "
                    f"success {self.success_step is not None}, terminated {self.terminated}, truncated {self.truncated})"
                )
            if (self.is_fetch or self.is_g1) and not self._moving():
                self._toff += target - now
                self._dump()
                return target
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
        official = bool(
            self.renderer_mode == "native"
            and self.max_steps == getattr(self, "default_max_steps", self.max_steps)
            and not getattr(self, "show_hidden_visuals", False)
        )
        rec = {"env": self.env_id, "task": self.env_id, "seed": self.seed, "robot": self.robot_uid,
               "lang": self.instruction, "horizon_steps": self.max_steps,
               "default_horizon_steps": getattr(self, "default_max_steps", self.max_steps),
               "steps": self.steps, "terminated": getattr(self, "terminated", False),
               "truncated": getattr(self, "truncated", False),
               "sim_t": round(self.t, 3), "port_t": round(self._sim_time(), 3),
               "success_now": self.success_now, "success": self.success_step is not None,
               "success_step": self.success_step, "info": self.last_info, "n_frames": self.n_frames,
               "telemetry_frames": self.telemetry_frames, "body": self.body, "renderer": self.renderer_label,
               "show_hidden_visuals": getattr(self, "show_hidden_visuals", False),
               "hidden_objects_diag": getattr(self, "hidden_objects_diag", []),
               "official_comparable": official, "cameras": list(self.cameras),
               "camera_size": list(next(iter(self.cameras.values()))),
               "official_camera_size": set(self.cameras.values()) == {OFFICIAL_SIZE}}
        if self._s3_renderer is not None:
            rec["renderer_runtime"] = dict(self._s3_renderer.runtime)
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
    ap.add_argument(
        "--robot",
        choices=[
            "auto", "panda", "panda_wristcam", "fetch", "unitree_g1", "g1",
            "unitree_g1_simplified_upper_body_with_head_camera",
            "unitree_g1_simplified_upper_body",
            "unitree_g1_simplified_legs",
        ],
        default=None,
    )
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-episode-steps", type=int, default=None)
    ap.add_argument("--show-hidden-visuals", action="store_true", default=None)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=21831)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    bot = ManiSkill3Port(
        a.env,
        a.seed,
        a.out,
        float(os.environ.get("MS3_FRAME_DT", "0.25")),
        robot=a.robot,
        max_episode_steps=a.max_episode_steps,
        show_hidden_visuals=a.show_hidden_visuals,
    )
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

    configure_port("maniskill3")
    main()
