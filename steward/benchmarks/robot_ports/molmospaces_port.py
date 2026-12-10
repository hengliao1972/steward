"""MolmoSpaces robot port: one official MolmoSpaces JSON benchmark episode behind Steward's HTTP robot port.

The episode is built through the upstream ``molmo_spaces`` JSON-benchmark evaluation path
(``JsonBenchmarkEvalConfig`` + ``FrankaRobotConfig`` with action noise disabled ->
``JsonEvalRunner.patch_config`` / ``adjust_robot`` / ``prepare_episode_config`` ->
``JsonEvalTaskSampler(cfg, spec).sample_task(house_index)`` -> ``task.reset()`` with MuJoCo sleep enabled
at ``sleep_tolerance = 1e-3``, matching ``JsonEvalRunner.run_single_rollout``). Each active tick executes one
official ``task._apply_action({"arm": q_target_7, "gripper": [ctrl_0_to_255]})`` step, up to ``--max-steps``
(default 500, the official ``JsonBenchmarkEvalConfig.task_horizon``). Success is the benchmark's own
``task.judge_success()`` checked after every step, written on the evaluator channel only (``<out>/eval.json``
and ``$STEWARD_EVAL_FD``).

Robot routes (same HTTP server as ``libero_port.serve``):
  /identity /sensors /sensors/proprioception /sensors/kinematics /sensors/rgbd /camera/rgb
  /command  {"joints": {joint_name: target_rad, ...}} and/or
            {"tcp": 4x4 grasp-site pose in the arm base frame (fr3_link0)} and/or
            {"gripper": "open"|"close"|float} and/or
            {"action": [7 arm targets] or [7 arm targets + 1 gripper ctrl in 0..255]}
            -> translated to the official Franka ``joint_position`` action dict
            ``{"arm": 7 floats, "gripper": [0 (open) .. 255 (closed)]}``; untranslatable keys
            (e.g. ``base``, ``lift``, ``reach``) or unknown joints get HTTP 400.
  /clock/wait  steps the benchmark only while the arm or gripper is moving toward a commanded target; while
            idle, the simulation is frozen and only the port clock advances (0 benchmark steps burned).
            HTTP 409 after ``max_steps`` or the first success.

Cameras: the episode's official benchmark cameras at their official framebuffer resolution (624x352 for
bench-v1; ``MS_CAMERAS`` optionally selects a subset of those official cameras), RGB plus metric depth from
the benchmark renderer (``env.render_rgb_frame`` / ``env.render_depth_frame``; ``MUJOCO_GL=egl`` on GPU hosts,
``MUJOCO_GL=osmesa`` on CPU hosts).

Usage:
  MLSPACES_ASSETS_DIR=/path/to/assets NLTK_DATA=/path/to/nltk_data \\
    python molmospaces_port.py --bench-dir /path/to/json_benchmark --episode 0 --port 21890 --out RUN
"""
from __future__ import annotations

import argparse
import importlib.util
import io
import json
import math
import os
import sys
import time
import types
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import libero_port as lb  # noqa: E402
import renderer_factory as rf  # noqa: E402

BODY = os.environ.get("STEWARD_BODY", "molmospaces-franka")
DEFAULT_POLICY_DT_MS = float(os.environ.get("MS_POLICY_DT_MS", "66.0"))
DEFAULT_MAX_STEPS = 500
GRIPPER_OPEN_CTRL = 0.0
GRIPPER_CLOSE_CTRL = 255.0
MAX_INTER_FINGER_M = 0.087

# Idle-freeze clock thresholds: stop stepping once joints/TCP/gripper settle or stall.
ARM_AT_GOAL_RAD = 0.01
TCP_POS_AT_GOAL_M = 0.005
TCP_ROT_AT_GOAL_RAD = 0.03
GRIP_SETTLE_STEPS = 25
GRIP_STILL_M = 2e-4
GRIP_STILL_TICKS = 4
STALL_STEPS = 20
STALL_TOL = 5e-4


def _open_eval_pipe():
    fd = os.environ.get("STEWARD_EVAL_FD")
    return os.fdopen(int(fd), "w", buffering=1) if fd else None


def _patch_optional_warp() -> None:
    """Provide a CPU fallback for ``SimpleWarpKinematics`` when optional CUDA ``mujoco_warp``/``warp`` is absent."""
    if importlib.util.find_spec("mujoco_warp") is not None and importlib.util.find_spec("warp") is not None:
        return
    if "molmo_spaces.kinematics.parallel.warp_kinematics" in sys.modules:
        return
    from molmo_spaces.kinematics.mujoco_kinematics import MlSpacesKinematics
    from molmo_spaces.kinematics.parallel.dummy_parallel_kinematics import DummyParallelKinematics

    class _CpuFallbackParallelKinematics(DummyParallelKinematics):
        def __init__(self, robot_config):
            super().__init__(robot_config, MlSpacesKinematics(robot_config))

    stub = types.ModuleType("molmo_spaces.kinematics.parallel.warp_kinematics")
    stub.SimpleWarpKinematics = _CpuFallbackParallelKinematics
    sys.modules["molmo_spaces.kinematics.parallel.warp_kinematics"] = stub


def _patch_offline_nltk() -> None:
    """Avoid network calls in ``nltk.download`` when the requested corpus already exists in ``NLTK_DATA``."""
    import nltk

    if getattr(nltk.download, "_molmospaces_port", False):
        return
    orig = nltk.download

    def download(info_or_id=None, *args, **kwargs):
        if isinstance(info_or_id, str):
            for kind in ("corpora", "tokenizers", "taggers", "chunkers", "models"):
                try:
                    nltk.data.find(f"{kind}/{info_or_id}")
                    return True
                except LookupError:
                    pass
        return orig(info_or_id, *args, **kwargs)

    download._molmospaces_port = True
    nltk.download = download


def _patch_thor_joint_grasps() -> None:
    """Runtime fallback for articulated scene objects whose grasp files reside under the ``droid`` library."""
    from molmo_spaces.utils import grasps as grasps_mod

    if getattr(grasps_mod.get_joint_grasp_path, "_molmospaces_port", False):
        return
    orig = grasps_mod.get_joint_grasp_path

    def get_joint_grasp_path(uid, joint_name, grasp_libraries=None):
        res = orig(uid, joint_name, grasp_libraries)
        if res is None and grasp_libraries is None:
            res = orig(uid, joint_name, ["droid"])
        return res

    get_joint_grasp_path._molmospaces_port = True
    grasps_mod.get_joint_grasp_path = get_joint_grasp_path


def _patch_offline_resources() -> None:
    """Skip remote archive extraction when assets are already unpacked locally without a separate cache manifest."""
    from molmo_spaces.molmo_spaces_constants import get_resource_manager

    rm = get_resource_manager()
    if getattr(rm.install_packages, "_molmospaces_port", False):
        return
    orig_install = rm.install_packages

    def install_packages(data_type, source_to_packages, **kwargs):
        for src in source_to_packages:
            manifest = rm.cache_path(data_type, src) / "mjthor_resource_file_to_size_mb.json"
            if not manifest.exists():
                return
        return orig_install(data_type, source_to_packages, **kwargs)

    install_packages._molmospaces_port = True
    rm.install_packages = install_packages


def _require_local_assets(allow_download: bool) -> None:
    if allow_download:
        return
    assets_dir = os.environ.get("MLSPACES_ASSETS_DIR", "").strip()
    if not assets_dir or not os.path.isdir(assets_dir):
        raise SystemExit(
            "MLSPACES_ASSETS_DIR must point to an existing local MolmoSpaces assets directory "
            "(or pass --allow-download to allow upstream asset fetching)"
        )


def _make_eval_config(bench_dir: Path, policy_dt_ms: float):
    from molmo_spaces.configs.policy_configs import DummyPolicyConfig
    from molmo_spaces.configs.robot_configs import FrankaRobotConfig
    from molmo_spaces.evaluation.configs.evaluation_configs import JsonBenchmarkEvalConfig
    from molmo_spaces.evaluation.json_eval_runner import JsonEvalRunner

    dt_ms = float(policy_dt_ms)

    class _PortEvalConfig(JsonBenchmarkEvalConfig):
        robot_config: FrankaRobotConfig = FrankaRobotConfig()
        policy_config: DummyPolicyConfig = DummyPolicyConfig()
        policy_dt_ms: float = dt_ms
        task_horizon: int = 10**9  # enforced by the port's own --max-steps horizon

        @property
        def tag(self) -> str:
            return "steward_robot_port"

        def model_post_init(self, __context) -> None:
            super().model_post_init(__context)
            self.robot_config.action_noise_config.enabled = False

    cfg = _PortEvalConfig()
    JsonEvalRunner.patch_config(cfg)
    JsonEvalRunner.adjust_robot(cfg)
    cfg.benchmark_path = bench_dir
    return cfg


class MolmoSpacesPort(lb.LiberoPort):
    """Official MolmoSpaces JSON benchmark episode behind Steward's HTTP robot port."""

    def __init__(
        self,
        bench_dir: str,
        episode: int,
        out: str,
        max_steps: int,
        frame_dt: float,
        policy_dt_ms: float = DEFAULT_POLICY_DT_MS,
        allow_download: bool = False,
    ):  # noqa: D107
        _require_local_assets(allow_download)
        import mujoco

        _patch_optional_warp()
        _patch_offline_nltk()
        _patch_thor_joint_grasps()
        _patch_offline_resources()

        from molmo_spaces.evaluation.benchmark_schema import load_all_episodes
        from molmo_spaces.evaluation.json_eval_runner import JsonEvalRunner
        from molmo_spaces.tasks.json_eval_task_sampler import JsonEvalTaskSampler

        self.out = out
        self.frame_dt = float(frame_dt)
        self.max_steps = int(max_steps)
        self.policy_dt_ms = float(policy_dt_ms)
        os.makedirs(out, exist_ok=True)

        self.bench_dir = Path(bench_dir)
        if not self.bench_dir.is_dir():
            raise FileNotFoundError(f"MolmoSpaces benchmark directory not found: {self.bench_dir}")
        eps = load_all_episodes(self.bench_dir)
        self.episode_idx = int(episode)
        if self.episode_idx < 0 or self.episode_idx >= len(eps):
            raise IndexError(f"episode index {self.episode_idx} out of range [0, {len(eps)})")
        self.spec = eps[self.episode_idx]
        self.n_bench_episodes = len(eps)

        cfg = _make_eval_config(self.bench_dir, self.policy_dt_ms)
        cfg.task_sampler_config.house_inds = [self.spec.house_index]
        cfg.task_sampler_config.samples_per_house = 1
        self.cfg = JsonEvalRunner.prepare_episode_config(cfg, self.spec, self.episode_idx)
        self.sampler = JsonEvalTaskSampler(self.cfg, self.spec)
        self.task = self.sampler.sample_task(house_index=self.spec.house_index)
        if self.task is None:
            raise RuntimeError("official JsonEvalTaskSampler.sample_task returned None")

        self.obs0, _ = self.task.reset()
        self.env = self.task.env
        try:
            self.env.current_model.opt.enableflags |= int(mujoco.mjtEnableBit.mjENBL_SLEEP)
            self.env.current_model.opt.sleep_tolerance = 1e-3
            self.sleep_on = True
        except AttributeError:
            self.sleep_on = False

        self.m, self.d = self.env.mj_model, self.env.mj_datas[0]
        self.robot = self.env.current_robot
        rv = self.robot.robot_view
        self.arm = rv.get_move_group("arm")
        self.grip = rv.get_move_group("gripper")

        ns = self.cfg.robot_config.robot_namespace
        self.ns = ns
        self.root = self.m.body(f"{ns}fr3_link0").id
        self.site = self.m.site(f"{ns}gripper/grasp_site").id

        self.arm_jids = list(self.arm._joint_ids) if hasattr(self.arm, "_joint_ids") else list(self.arm.joint_ids)
        self.grip_jids = list(self.grip._joint_ids) if hasattr(self.grip, "_joint_ids") else list(self.grip.joint_ids)
        self.arm_names = [self.m.joint(j).name for j in self.arm_jids]
        self.finger_names = [self.m.joint(j).name for j in self.grip_jids]
        self.arm_dofs = [int(self.m.jnt_dofadr[j]) for j in self.arm_jids]
        self.arm_qadr = [int(self.m.jnt_qposadr[j]) for j in self.arm_jids]
        self.grip_qadr = [int(self.m.jnt_qposadr[j]) for j in self.grip_jids]

        lim = np.asarray(self.arm.ctrl_limits, dtype=np.float64)
        self.qlo, self.qhi = lim[:, 0].copy(), lim[:, 1].copy()

        # Map accepted joint names (full MuJoCo names + short aliases) to 7-DoF arm indices.
        self.joint_to_idx: dict[str, int] = {}
        for i, full_name in enumerate(self.arm_names):
            self.joint_to_idx[full_name] = i
            short = full_name[len(ns):] if full_name.startswith(ns) else full_name
            self.joint_to_idx[short] = i
            self.joint_to_idx[f"joint{i + 1}"] = i

        try:
            self.instruction = str(self.spec.language.task_description)
        except Exception:  # noqa: BLE001
            self.instruction = str(self.task.get_task_description())

        self.task_key = self.bench_dir.parent.name or self.bench_dir.name
        self.episode = f"molmospaces-{self.task_key}-ep{self.episode_idx}-h{self.spec.house_index}"

        # Official camera resolution from the benchmark renderer (never overridden).
        self.img_w = int(self.env._renderer.width)
        self.img_h = int(self.env._renderer.height)
        official_cams = list(self.env.camera_manager.registry.keys())
        req_cams_env = os.environ.get("MS_CAMERAS", "").strip()
        if req_cams_env:
            chosen = [c.strip() for c in req_cams_env.split(",") if c.strip()]
            bad = [c for c in chosen if c not in official_cams]
            if bad:
                raise KeyError(f"requested MS_CAMERAS {bad} not in official cameras {official_cams}")
        else:
            # Place exocentric cameras first so the reference camera in /sensors/kinematics is fixed.
            exo = [c for c in official_cams if "wrist" not in c.lower()]
            wrist = [c for c in official_cams if "wrist" in c.lower()]
            chosen = exo + wrist
        self.cameras = {c: (self.img_w, self.img_h) for c in chosen}

        self.q_cmd = self._arm_q().copy()
        self.tcp_goal: tuple[np.ndarray, np.ndarray] | None = None
        self.g_cmd = GRIPPER_OPEN_CTRL
        self.gripper_state_cmd: str | None = None

        self._toff = 0.0
        self._active = False
        self._grip_steps = GRIP_SETTLE_STEPS
        self._grip_still = 0
        self._prev_opening = self._opening()
        self._stall_hist: list[float] = []

        self.telemetry_frames = 0
        self.steps = 0
        self.dt = self.policy_dt_ms / 1000.0
        self.success_now, self.success_step = False, None
        self.n_frames, self.next_frame = 0, 0.0
        self._eval_pipe = None if getattr(self.__class__, "_orig_wait_until", None) is not None else _open_eval_pipe()
        self._eval_last: str | None = None

        self.native = rf.is_native()
        self.renderer = rf.load_mujoco_renderer(self, hide_groups=(), hide_sites=True)

        np.save(os.path.join(out, "state0.npy"), np.asarray(self.d.qpos, dtype=np.float64).copy())
        if self.frame_dt > 0:
            os.makedirs(os.path.join(out, "frames"), exist_ok=True)
            self._frame()
        self._dump()

    # ---- dynamic camera pose hook for render sidecars ---------------------------------------------------------
    def camera_pose(self, cam: str) -> dict:
        self.env.camera_manager.registry.update_all_cameras(self.env)
        c = self.env.camera_manager.registry[cam]
        # Camera.get_pose() is cam-to-world in OpenCV axes (x right, y down, z forward).
        # Convert to MuJoCo camera axes (x right, y up, z -forward).
        T_cv = np.asarray(c.get_pose(), dtype=np.float64)
        mat_mj = T_cv[:3, :3] @ np.diag([1.0, -1.0, -1.0])
        return {
            "pos": T_cv[:3, 3].tolist(),
            "mat": mat_mj.tolist(),
            "fovy": float(c.fov),
        }

    # ---- robot-side state -------------------------------------------------------------------------------------
    def _sim_time(self) -> float:
        return float(self.d.time) + self._toff

    def _root(self):
        return self.d.xpos[self.root].copy(), self.d.xmat[self.root].reshape(3, 3).copy()

    def _arm_q(self) -> np.ndarray:
        return np.asarray(self.d.qpos[self.arm_qadr], dtype=np.float64).copy()

    def _q(self, name: str) -> float:
        return float(self.d.qpos[self.m.jnt_qposadr[self.m.joint(name).id]])

    def _opening(self) -> float:
        try:
            w = float(self.grip.inter_finger_dist)
        except Exception:  # noqa: BLE001
            w = 0.0
        return float(np.clip(w / MAX_INTER_FINGER_M, 0.0, 1.0))

    def _inter_finger_dist(self) -> float:
        try:
            return float(self.grip.inter_finger_dist)
        except Exception:  # noqa: BLE001
            return 0.0

    def joints(self) -> dict:
        out = {n: float(self.d.qpos[adr]) for n, adr in zip(self.arm_names, self.arm_qadr)}
        for n, adr in zip(self.finger_names, self.grip_qadr):
            out[n] = float(self.d.qpos[adr])
        return out

    def gripper(self) -> dict:
        dist_m = self._inter_finger_dist()
        settled = self._grip_steps >= 2 and self._grip_still >= 1
        holding = bool(self.gripper_state_cmd == "closed" and settled and dist_m > 0.004)
        return {
            "state": self.gripper_state_cmd,
            "holding": holding,
            "opening": round(self._opening(), 6),
            "interFingerDistM": round(dist_m, 6),
            "fingerQpos": [float(self.d.qpos[adr]) for adr in self.grip_qadr],
        }

    def identity(self) -> dict:
        return {"robotId": "robot-1", "embodiment": BODY}

    def proprioception(self) -> dict:
        g = self.gripper()
        return {
            "stamp": self._sim_time(),
            "episode": self.episode,
            "joints": self.joints(),
            "grippers": {"gripper": g},
            "gripper": g,
            "odometry": {"x": 0.0, "y": 0.0, "yaw": 0.0, "sigma": {"pos": 0.0, "yaw": 0.0}},
        }

    def camera_fovy(self, cam: str) -> float:
        return float(self.env.camera_manager.registry[cam].fov)

    def kinematics(self) -> dict:
        self.env.camera_manager.registry.update_all_cameras(self.env)
        poses = {}
        for c in self.cameras:
            # Camera.get_pose() returns cam-to-world in OpenCV axes (x right, y down, z forward).
            poses[c] = np.asarray(self.env.camera_manager.registry[c].get_pose(), dtype=np.float64)
        ref = next(iter(self.cameras))
        inv = np.linalg.inv(poses[ref])
        return {
            "stamp": self._sim_time(),
            "reference_camera": ref,
            "calibration_source": "rig_calibration",
            "camera_axes": "opencv_x_right_y_down_z_forward",
            "joint_encoders": self.joints(),
            "views": {
                c: {"camera_to_reference": np.round(inv @ poses[c], 12).tolist(), "width": w, "height": h}
                for c, (w, h) in self.cameras.items()
            },
        }

    def sensors(self) -> dict:
        frame = self.proprioception()
        frame["cameras"] = [
            {"id": c, "intrinsics": {"width": w, "height": h, "fovy": self.camera_fovy(c)}}
            for c, (w, h) in self.cameras.items()
        ]
        frame["imaging"], frame["masks"] = "rgbd", False
        return frame

    # ---- imaging ----------------------------------------------------------------------------------------------
    def image(self, cam: str):
        if cam not in self.cameras:
            raise KeyError(f"no camera {cam!r}; official cameras: {list(self.cameras)}")
        w, h = self.cameras[cam]
        if not self.native:
            rgb, metres = self.renderer.render(cam, w, h)
            return np.ascontiguousarray(rgb, dtype=np.uint8), np.asarray(metres, dtype=np.float64)
        self.env.camera_manager.registry.update_all_cameras(self.env)
        rgb = np.ascontiguousarray(self.env.render_rgb_frame(cam), dtype=np.uint8)
        depth = np.ascontiguousarray(self.env.render_depth_frame(cam), dtype=np.float64)
        return rgb, depth

    def rgbd(self, cam) -> bytes:
        cam = cam or next(iter(self.cameras))
        rgb, metres = self.image(cam)
        mm = np.rint(metres * 1000.0)
        depth_mm = np.where((mm > 0) & (mm <= 65535), mm, 0).astype(np.uint16)
        header = self.sensors()
        header.pop("imaging", None)
        buf = io.BytesIO()
        np.savez_compressed(
            buf,
            camera=np.array(cam),
            rgb=rgb,
            depth=depth_mm,
            fovy=np.float32(self.camera_fovy(cam)),
            header=np.array(json.dumps(header)),
        )
        return buf.getvalue()

    def camera_png(self, cam, width=None, height=None) -> bytes:
        from PIL import Image

        rgb, _ = self.image(cam or next(iter(self.cameras)))
        img = Image.fromarray(rgb)
        width, height = int(width or img.size[0]), int(height or img.size[1])
        if img.size != (width, height):
            img = img.resize((width, height))
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        return buf.getvalue()

    # ---- commands ---------------------------------------------------------------------------------------------
    def _parse_gripper(self, val) -> tuple[float, str]:
        if isinstance(val, dict):
            if len(val) != 1:
                raise lb.Unsupported("gripper dict must contain a single entry for this single-arm robot")
            val = next(iter(val.values()))
        if val == "open":
            return GRIPPER_OPEN_CTRL, "open"
        if val == "close":
            return GRIPPER_CLOSE_CTRL, "closed"
        if isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val)):
            fval = float(val)
            if 0.0 <= fval <= 1.0:
                ctrl = float(np.clip(255.0 * (1.0 - fval), GRIPPER_OPEN_CTRL, GRIPPER_CLOSE_CTRL))
                return ctrl, ("open" if fval >= 0.5 else "closed")
            raise lb.Unsupported(f"numeric gripper openness must be in [0, 1], got {fval!r}")
        raise lb.Unsupported(f"invalid gripper value {val!r}; expected 'open', 'close', or openness in [0, 1]")

    def command(self, cmd: dict) -> dict:
        if not isinstance(cmd, dict):
            raise lb.Unsupported("command body must be a JSON object")
        unknown = sorted(set(cmd) - {"joints", "tcp", "gripper", "action"})
        if unknown:
            raise lb.Unsupported(f"not translatable to MolmoSpaces official Franka action: {unknown}")
        if "tcp" in cmd and ("joints" in cmd or "action" in cmd):
            raise lb.Unsupported("cannot combine 'tcp' with 'joints' or 'action' in one command")

        new_q = self.q_cmd.copy()
        new_tcp = self.tcp_goal
        new_g = self.g_cmd
        new_g_state = self.gripper_state_cmd
        arm_changed = False
        grip_changed = False

        if "action" in cmd:
            raw = cmd["action"]
            if not isinstance(raw, (list, tuple)) or len(raw) not in (7, 8):
                raise lb.Unsupported("action must be a 7-element (arm) or 8-element (arm + gripper ctrl) list")
            arr = np.asarray(raw, dtype=np.float64)
            if not np.all(np.isfinite(arr)):
                raise lb.Unsupported("action contains non-finite values")
            new_q = arr[:7].copy()
            new_tcp = None
            arm_changed = float(np.max(np.abs(new_q - self.q_cmd))) > 1e-5
            if len(arr) == 8:
                g_val = float(arr[7])
                if not (0.0 <= g_val <= 255.0):
                    raise lb.Unsupported(f"action[7] gripper control must be in [0, 255], got {g_val!r}")
                grip_changed = abs(g_val - self.g_cmd) > 1e-3
                new_g = g_val
                new_g_state = "open" if g_val < 127.5 else "closed"

        if "joints" in cmd:
            joints = cmd["joints"]
            if not isinstance(joints, dict) or not joints:
                raise lb.Unsupported("joints must be a non-empty object mapping joint name to target rad")
            bad = sorted(k for k in joints if k not in self.joint_to_idx)
            if bad:
                raise lb.Unsupported(f"unknown MolmoSpaces Franka joint(s): {bad}")
            for name, val in joints.items():
                if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(float(val)):
                    raise lb.Unsupported(f"joint {name!r}: non-finite or non-numeric target {val!r}")
                new_q[self.joint_to_idx[name]] = float(val)
            new_tcp = None
            arm_changed = arm_changed or float(np.max(np.abs(new_q - self.q_cmd))) > 1e-5

        if "tcp" in cmd:
            try:
                T = np.asarray(cmd["tcp"], dtype=np.float64).reshape(4, 4)
            except Exception as exc:
                raise lb.Unsupported(f"tcp must be a 4x4 homogeneous transform: {exc}") from exc
            if not np.all(np.isfinite(T)):
                raise lb.Unsupported("tcp: non-finite pose")
            p0, R0 = self._root()
            new_tcp = (p0 + R0 @ T[:3, 3], R0 @ T[:3, :3])
            arm_changed = True

        if "gripper" in cmd:
            g_ctrl, g_label = self._parse_gripper(cmd["gripper"])
            grip_changed = grip_changed or abs(g_ctrl - self.g_cmd) > 1e-3
            new_g = g_ctrl
            new_g_state = g_label

        self.q_cmd = new_q
        self.tcp_goal = new_tcp
        self.g_cmd = new_g
        self.gripper_state_cmd = new_g_state

        if arm_changed or grip_changed:
            self._active = True
            self._stall_hist = []
            if grip_changed:
                self._grip_steps = 0
                self._grip_still = 0
                self._prev_opening = self._opening()

        return {"ok": True, "t": self._sim_time()}

    # ---- official action stepping + idle-freeze clock ---------------------------------------------------------
    def _tcp_world(self):
        return self.d.site_xpos[self.site].copy(), self.d.site_xmat[self.site].reshape(3, 3).copy()

    def tcp_root(self) -> np.ndarray:
        p0, R0 = self._root()
        p, R = self._tcp_world()
        T = np.eye(4, dtype=np.float64)
        T[:3, :3] = R0.T @ R
        T[:3, 3] = R0.T @ (p - p0)
        return T

    def _ik_step(self, pt: np.ndarray, Rt: np.ndarray, max_dp: float = 0.02, max_dr: float = 0.12) -> None:
        import mujoco

        pc, Rc = self._tcp_world()
        ep = pt - pc
        er = lb._rotvec(Rt @ Rc.T)
        np_norm = float(np.linalg.norm(ep))
        if np_norm > max_dp:
            ep = ep * (max_dp / np_norm)
        nr_norm = float(np.linalg.norm(er))
        if nr_norm > max_dr:
            er = er * (max_dr / nr_norm)
        jp = np.zeros((3, self.m.nv))
        jr = np.zeros((3, self.m.nv))
        mujoco.mj_jacSite(self.m, self.d, jp, jr, self.site)
        J = np.vstack([jp[:, self.arm_dofs], jr[:, self.arm_dofs]])
        lam = 0.05
        dq = J.T @ np.linalg.solve(J @ J.T + (lam**2) * np.eye(6), np.concatenate([ep, er]))
        dq = np.clip(dq, -0.08, 0.08)
        self.q_cmd = np.clip(self._arm_q() + dq, self.qlo, self.qhi)

    def _arm_error(self) -> tuple[float, bool]:
        if self.tcp_goal is not None:
            pt, Rt = self.tcp_goal
            pc, Rc = self._tcp_world()
            dp = float(np.linalg.norm(pt - pc))
            dr = float(np.linalg.norm(lb._rotvec(Rt @ Rc.T)))
            return dp + 0.02 * dr, (dp < TCP_POS_AT_GOAL_M and dr < TCP_ROT_AT_GOAL_RAD)
        err = float(np.max(np.abs(self._arm_q() - self.q_cmd)))
        return err, err < ARM_AT_GOAL_RAD

    def _moving(self) -> bool:
        if not self._active:
            return False
        _, arm_done = self._arm_error()
        grip_done = self._grip_steps >= GRIP_SETTLE_STEPS or (
            self._grip_steps >= 4 and self._grip_still >= GRIP_STILL_TICKS
        )
        if arm_done and grip_done:
            self._active = False
            return False
        if len(self._stall_hist) >= STALL_STEPS:
            if self._stall_hist[-STALL_STEPS] - self._stall_hist[-1] < STALL_TOL and grip_done:
                self._active = False
                return False
        return True

    def _step_once(self) -> None:
        if self.tcp_goal is not None:
            self._ik_step(*self.tcp_goal)
        action = {"arm": self.q_cmd.copy(), "gripper": np.array([self.g_cmd], dtype=np.float64)}
        self.task._apply_action(action)
        self.steps += 1
        self._grip_steps += 1

        opening = self._opening()
        if abs(opening - self._prev_opening) < GRIP_STILL_M:
            self._grip_still += 1
        else:
            self._grip_still = 0
        self._prev_opening = opening

        err, _ = self._arm_error()
        self._stall_hist.append(err)
        del self._stall_hist[:-STALL_STEPS]

        ok = bool(self.task.judge_success())
        if ok and self.success_step is None:
            self.success_step = self.steps
        if ok != self.success_now:
            self.success_now = ok
            self._dump()

    def wait_until(self, until, seconds, wall_timeout) -> float:
        bridged = getattr(self.__class__, "_orig_wait_until", None) is not None
        now = float(self.d.time) if bridged else self._sim_time()
        target = (now if until is None else float(until)) + float(seconds)
        deadline = time.monotonic() + float(wall_timeout)

        while now < target - 1e-9:
            if not bridged and not self._moving():
                self._toff += target - now
                self._dump()
                return target
            if self.steps >= self.max_steps or self.success_step is not None:
                self._dump()
                raise lb.EpisodeOver(
                    f"episode over at step {self.steps} (horizon {self.max_steps}, "
                    f"success {self.success_step is not None})"
                )
            self._step_once()
            if self.frame_dt > 0 and self.d.time >= self.next_frame:
                self._frame()
            if time.monotonic() > deadline:
                self._dump()
                raise TimeoutError("clock wait timed out")
            now = float(self.d.time) if bridged else self._sim_time()

        self._dump()
        return now

    # ---- evaluator channel ------------------------------------------------------------------------------------
    def _frame(self) -> None:
        from PIL import Image

        self.next_frame = float(self.d.time) + self.frame_dt
        row = np.concatenate([self.image(c)[0] for c in self.cameras], 1)
        Image.fromarray(row).save(os.path.join(self.out, "frames", f"{self.n_frames:05d}.jpg"), quality=90)
        self.n_frames += 1

    def _dump(self) -> None:
        rec = {
            "benchmark": "molmospaces",
            "task": self.task_key,
            "episode_idx": self.episode_idx,
            "house_index": int(self.spec.house_index),
            "lang": self.instruction,
            "horizon_steps": self.max_steps,
            "policy_dt_ms": self.policy_dt_ms,
            "steps": self.steps,
            "sim_t": round(float(self.d.time), 3),
            "port_t": round(self._sim_time(), 3),
            "success_now": self.success_now,
            "success": self.success_step is not None,
            "success_step": self.success_step,
            "n_frames": self.n_frames,
            "telemetry_frames": self.telemetry_frames,
            "body": BODY,
            "renderer": lb.renderer_choice(),
            "official_comparable": lb.renderer_choice() == "native",
            "cameras": list(self.cameras),
            "image": [self.img_w, self.img_h],
        }
        tmp = os.path.join(self.out, "eval.json.tmp")
        with open(tmp, "w") as f:
            json.dump(rec, f, indent=1)
        os.replace(tmp, os.path.join(self.out, "eval.json"))

        if self._eval_pipe is not None:
            line = {
                "lang": rec["lang"],
                "steps": rec["steps"],
                "horizon_steps": rec["horizon_steps"],
                "success_now": rec["success_now"],
                "success_step": rec["success_step"],
                "success_ever": bool(rec["success"]),
                "task": rec["task"],
                "episode_idx": rec["episode_idx"],
            }
            key = json.dumps(line, sort_keys=True)
            if key != self._eval_last:
                self._eval_last = key
                self._eval_pipe.write(key + "\n")

    def close(self) -> None:
        try:
            self.task.close()
        except Exception:  # noqa: BLE001
            pass
        try:
            self.sampler.close()
        except Exception:  # noqa: BLE001
            pass


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--bench-dir", required=True, help="path to MolmoSpaces JSON benchmark directory")
    ap.add_argument("--episode", type=int, default=0, help="episode index in the benchmark directory")
    ap.add_argument("--max-steps", type=int, default=DEFAULT_MAX_STEPS, help="official episode horizon in steps")
    ap.add_argument("--policy-dt-ms", type=float, default=DEFAULT_POLICY_DT_MS, help="official policy step dt in ms")
    ap.add_argument("--allow-download", action="store_true", help="allow upstream asset download when assets dir unset")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=21890)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    bot = MolmoSpacesPort(
        a.bench_dir,
        a.episode,
        a.out,
        a.max_steps,
        float(os.environ.get("MS_FRAME_DT", "0.5")),
        policy_dt_ms=a.policy_dt_ms,
        allow_download=a.allow_download,
    )
    try:
        lb.serve(
            bot,
            a.host,
            a.port,
            banner=f"task={bot.task_key} episode={bot.episode_idx} house={bot.spec.house_index} lang={bot.instruction!r}",
        )
    finally:
        bot.close()


if __name__ == "__main__":
    main()
