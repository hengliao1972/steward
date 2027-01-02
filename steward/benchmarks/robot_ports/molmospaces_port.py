"""MolmoSpaces robot port: one official MolmoSpaces JSON benchmark episode behind Steward's HTTP robot port.

Supports both fixed-base ``franka_droid`` (``molmospaces-franka``) and mobile-base ``rby1m`` / ``rby1``
(``molmospaces-rby1m``) benchmarks through the upstream ``molmo_spaces`` JSON-benchmark evaluation path
(``JsonBenchmarkEvalConfig`` + auto-selected ``RobotConfig`` with action noise disabled and head disabled ->
``JsonEvalRunner.patch_config`` / ``adjust_robot`` / ``prepare_episode_config`` ->
``JsonEvalTaskSampler(cfg, spec).sample_task(house_index)`` -> ``task.reset()`` with MuJoCo sleep enabled
at ``sleep_tolerance = 1e-3``, matching ``JsonEvalRunner.run_single_rollout``). Each active tick executes one
official ``task._apply_action(...)`` step, up to ``--max-steps`` (default 500). Success is the benchmark's own
``task.judge_success()`` checked after every step, written on the evaluator channel only (``<out>/eval.json``
and ``$STEWARD_EVAL_FD``).

Robot routes (same HTTP server as ``libero_port.serve``):
  /identity /sensors /sensors/proprioception /sensors/kinematics /sensors/rgbd /camera/rgb
  /command
    - For ``franka_droid``: ``joints``, ``tcp`` (in ``fr3_link0``), ``gripper``, ``action``.
    - For ``rby1m`` / ``rby1``: ``lift``, ``reach``, ``wrist_yaw``, ``wrist_roll``, ``wrist_pitch``,
      ``joints`` (planar or real joints), ``base`` (``[x, y, yaw]``), ``tcp`` (in ``robot_0/base``),
      and ``gripper`` (working right gripper, with synchronous settle loop).
    Untranslatable keys or unknown joints get HTTP 400.
  /clock/wait
    Steps the benchmark only while base, arm, or gripper is moving toward a commanded target; while idle,
    simulation is frozen and only the port clock advances (0 benchmark steps burned). HTTP 409 after
    ``max_steps`` or the first success.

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
import stat
import sys
import time
import types
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import libero_port as lb  # noqa: E402
import renderer_factory as rf  # noqa: E402

DEFAULT_BODY_FRANKA = "molmospaces-franka"
DEFAULT_BODY_RBY1 = "molmospaces-rby1m"
BODY = os.environ.get("STEWARD_BODY", DEFAULT_BODY_FRANKA)
DEFAULT_POLICY_DT_MS = float(os.environ.get("MS_POLICY_DT_MS", "66.0"))
DEFAULT_MAX_STEPS = 500

# Franka gripper constants
GRIPPER_OPEN_CTRL = 0.0
GRIPPER_CLOSE_CTRL = 255.0
MAX_INTER_FINGER_M = 0.087

# RBY1/RBY1M kinematics and right-gripper actuator (<motor ctrlrange="-100 100"/>) constants
PLANAR = ("lift", "reach", "wrist_yaw", "wrist_roll", "wrist_pitch")
RBY1_TOOL_DOWN = np.array([[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]], dtype=np.float64)
RBY1_PIVOT = (0.0, 0.0)
RBY1_TOOL_OFFSET = 0.0
RBY1_LATERAL = -0.22
RBY1_TORSO_H_MAX = 1.20
RBY1_TORSO_PITCH_SUM_MAX = 0.70
RBY1_HOME_ARM = np.array([0.5, 0.0, 0.0, -2.3, 0.0, -0.5, 0.0], dtype=np.float64)
RBY1_GRIPPER_OPEN_CTRL = -100.0
RBY1_GRIPPER_CLOSE_CTRL = 100.0
RBY1_MAX_INTER_FINGER_M = 0.10

# Idle-freeze clock thresholds: stop stepping once base/joints/TCP/gripper settle or stall.
ARM_AT_GOAL_RAD = 0.01
TCP_POS_AT_GOAL_M = 0.005
TCP_ROT_AT_GOAL_RAD = 0.03
BASE_AT_GOAL_M = 0.008
BASE_AT_GOAL_RAD = 0.015
GRIP_SETTLE_STEPS = 25
GRIP_STILL_M = 2e-4
GRIP_STILL_TICKS = 4
STALL_STEPS = 20
STALL_TOL = 5e-4


def _rot_x(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]], dtype=np.float64)


def _rot_y(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=np.float64)


def _rot_z(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)


def _wrap_pi(a: float) -> float:
    return (float(a) + math.pi) % (2.0 * math.pi) - math.pi


def _is_finite_number(val: Any) -> bool:
    return not isinstance(val, bool) and isinstance(val, (int, float)) and math.isfinite(float(val))


class EvalSink:
    """Evaluator channel: writes ``<out>/eval.json`` and streams deduplicated lines to ``$STEWARD_EVAL_FD``."""

    def __init__(self, out: str, *, use_pipe: bool = True):
        self.out = out
        fd = os.environ.get("STEWARD_EVAL_FD") if use_pipe else None
        self.f = os.fdopen(int(fd), "w", buffering=1) if fd else None
        self._last_line: str | None = None

    def write(self, rec: dict, pipe_rec: dict | None = None) -> None:
        tmp = os.path.join(self.out, "eval.json.tmp")
        with open(tmp, "w") as f:
            json.dump(rec, f, indent=1)
        os.replace(tmp, os.path.join(self.out, "eval.json"))

        if self.f is not None:
            payload = rec if pipe_rec is None else pipe_rec
            key = json.dumps(payload, sort_keys=True)
            if key != self._last_line:
                self._last_line = key
                try:
                    self.f.write(key + "\n")
                except OSError:
                    pass

    def close(self) -> None:
        if self.f is not None:
            try:
                self.f.close()
            except OSError:
                pass
            self.f = None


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
    """Allow offline ``nltk.data.find`` on group-writable shared ``NLTK_DATA`` and skip network fetches."""
    import nltk

    try:
        from nltk import pathsec
    except ImportError:
        pathsec = None

    if pathsec is not None and not getattr(pathsec, "_molmospaces_port", False):
        if hasattr(pathsec, "_writable_by_others"):
            pathsec._writable_by_others = lambda *_a, **_kw: None

        # NLTK 3.10+ enforces is_private_dir / _private_stat inside data.find(); allow group-writable
        # entries owned by current euid or root while retaining world-writable and ownership checks.
        if callable(getattr(pathsec, "_private_stat", None)):
            def _private_stat_allow_group(st):
                if st.st_uid not in (os.geteuid(), 0):
                    return False
                return not (st.st_mode & stat.S_IWOTH)

            pathsec._private_stat = _private_stat_allow_group

        if callable(getattr(pathsec, "_why_not_private", None)):
            def _why_not_private_allow_group(path, st, what):
                me = os.geteuid()
                if st.st_uid not in (me, 0):
                    return f"{what} {path!r} is owned by uid {st.st_uid}, not {me} or 0"
                if st.st_mode & stat.S_IWOTH:
                    return f"{what} {path!r} is world-writable"
                return None

            pathsec._why_not_private = _why_not_private_allow_group

        pathsec._molmospaces_port = True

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
        if not source_to_packages or not Path(rm.cache_dir).is_dir():
            return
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


def _select_robot_config(robot_name: str | None):
    from molmo_spaces.configs.robot_configs import FrankaRobotConfig, RBY1Config, RBY1MConfig

    key = (robot_name or "franka_droid").strip().lower()
    if key == "franka_droid":
        robot_cfg = FrankaRobotConfig()
    elif key == "rby1":
        robot_cfg = RBY1Config()
    elif key == "rby1m":
        robot_cfg = RBY1MConfig()
    else:
        raise ValueError(f"Unsupported MolmoSpaces robot_name {robot_name!r}; expected 'franka_droid', 'rby1', or 'rby1m'")

    robot_cfg.action_noise_config.enabled = False
    if key in ("rby1", "rby1m"):
        robot_cfg.command_mode["head"] = None
    return robot_cfg


def _make_eval_config(bench_dir: Path, policy_dt_ms: float, robot_name: str | None):
    from molmo_spaces.configs.policy_configs import DummyPolicyConfig
    from molmo_spaces.configs.robot_configs import BaseRobotConfig
    from molmo_spaces.evaluation.configs.evaluation_configs import JsonBenchmarkEvalConfig
    from molmo_spaces.evaluation.json_eval_runner import JsonEvalRunner

    dt_ms = float(policy_dt_ms)
    selected_robot_cfg = _select_robot_config(robot_name)

    class _PortEvalConfig(JsonBenchmarkEvalConfig):
        robot_config: BaseRobotConfig = selected_robot_cfg
        policy_config: DummyPolicyConfig = DummyPolicyConfig()
        policy_dt_ms: float = dt_ms
        task_horizon: int = 10**9  # enforced by the port's own --max-steps horizon

        @property
        def tag(self) -> str:
            return "steward_robot_port"

        def model_post_init(self, __context) -> None:
            super().model_post_init(__context)
            self.robot_config.action_noise_config.enabled = False
            if getattr(self.robot_config, "name", "") in ("rby1", "rby1m"):
                self.robot_config.command_mode["head"] = None

    cfg = _PortEvalConfig(robot_config=selected_robot_cfg)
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

        self.robot_name = (getattr(getattr(self.spec, "robot", None), "robot_name", None) or "franka_droid").strip()
        self.is_rby1 = self.robot_name in ("rby1", "rby1m")
        self.body = os.environ.get("STEWARD_BODY", "").strip() or (
            DEFAULT_BODY_RBY1 if self.is_rby1 else DEFAULT_BODY_FRANKA
        )

        cfg = _make_eval_config(self.bench_dir, self.policy_dt_ms, self.robot_name)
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
        self.ns = self.cfg.robot_config.robot_namespace

        # Compatibility fix for upstream molmo_spaces 0.2.9 bug in rby1_view.py:99,249:
        # `self._root_body_id = model.body(...)` omits `.id`, returning a
        # `_MjModelBodyViews` object instead of `int` (exposed via read-only
        # `@property root_body_id`), causing `pick_task.py` `only_robot_collision`
        # (`int == _MjModelBodyViews`) to always evaluate False.
        _rv = getattr(self.robot, "robot_view", None)
        _mgs = list(getattr(_rv, "_move_groups", {}).values()) if _rv is not None else []
        if getattr(_rv, "base", None) is not None and _rv.base not in _mgs:
            _mgs.append(_rv.base)
        for _mg in _mgs:
            _rbid = getattr(_mg, "_root_body_id", None)
            if _rbid is not None and not isinstance(_rbid, int) and hasattr(_rbid, "id"):
                _mg._root_body_id = int(_rbid.id)

        if self.is_rby1:
            self._init_rby1(mujoco)
        else:
            self._init_franka()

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
        self.cameras = {c: (self.img_w, self.img_h) for c in self._select_cameras(official_cams)}
        self.video_cameras = {c: (self.img_w, self.img_h) for c in self._select_video_cameras(official_cams)}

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
        use_pipe = getattr(self.__class__, "_orig_wait_until", None) is None
        self.eval_sink = EvalSink(out, use_pipe=use_pipe)

        self.native = rf.is_native()
        quality = rf.camera_policy_enabled() and rf.renderer_choice() == "t4" and os.environ.get("MS_T4_RGB", "legacy") != "legacy"
        if quality:
            if os.environ.get("MS_T4_RGB") not in {"msaa4", "adaptive"}:
                raise ValueError("MS_T4_RGB must be legacy, msaa4 or adaptive")
            if os.environ.get("STEWARD_RENDER_SIDECAR") != "0":
                raise ValueError("Multisample MolmoSpaces RGB requires STEWARD_RENDER_SIDECAR=0")
        self.renderer = rf.load_mujoco_renderer(
            self, hide_groups=(), hide_sites=True, native_render=self._native_camera,
        )
        if quality and not isinstance(self.renderer, (rf.InProcessMjCameras, rf.RecoveringCameras)):
            self.renderer.close()
            raise RuntimeError("Multisample MolmoSpaces RGB requires the in-process T4 adapter")

        np.save(os.path.join(out, "state0.npy"), np.asarray(self.d.qpos, dtype=np.float64).copy())
        if self.frame_dt > 0:
            os.makedirs(os.path.join(out, "frames"), exist_ok=True)
            self._frame()
        self._dump()

    @staticmethod
    def _group_jids(mg) -> list[int]:
        return list(mg._joint_ids) if hasattr(mg, "_joint_ids") else list(mg.joint_ids)

    def _init_franka(self) -> None:
        rv = self.robot.robot_view
        ns = self.ns
        self.arm = rv.get_move_group("arm")
        self.grip = rv.get_move_group("gripper")
        self.root = self.m.body(f"{ns}fr3_link0").id
        self.site = self.m.site(f"{ns}gripper/grasp_site").id

        self.arm_jids = self._group_jids(self.arm)
        self.grip_jids = self._group_jids(self.grip)
        self.arm_names = [self.m.joint(j).name for j in self.arm_jids]
        self.finger_names = [self.m.joint(j).name for j in self.grip_jids]
        self.arm_dofs = [int(self.m.jnt_dofadr[j]) for j in self.arm_jids]
        self.arm_qadr = [int(self.m.jnt_qposadr[j]) for j in self.arm_jids]
        self.grip_qadr = [int(self.m.jnt_qposadr[j]) for j in self.grip_jids]
        self.max_inter_finger_m = MAX_INTER_FINGER_M

        lim = np.asarray(self.arm.ctrl_limits, dtype=np.float64)
        self.qlo, self.qhi = lim[:, 0].copy(), lim[:, 1].copy()

        self.joint_to_idx: dict[str, int] = {}
        for i, full_name in enumerate(self.arm_names):
            self.joint_to_idx[full_name] = i
            short = full_name[len(ns):] if full_name.startswith(ns) else full_name
            self.joint_to_idx[short] = i
            self.joint_to_idx[f"joint{i + 1}"] = i

        self.q_cmd = self._arm_q().copy()
        self.tcp_goal: tuple[np.ndarray, np.ndarray] | None = None
        self.g_cmd = GRIPPER_OPEN_CTRL
        self.gripper_state_cmd: str | None = None

    def _init_rby1(self, mujoco) -> None:
        rv = self.robot.robot_view
        ns = self.ns
        self.base_mg = rv.get_move_group("base")
        self.torso_mg = rv.get_move_group("torso")
        self.arm = rv.get_move_group("right_arm")
        self.left_arm = rv.get_move_group("left_arm")
        self.grip = rv.get_move_group("right_gripper")
        self.left_grip = rv.get_move_group("left_gripper")
        self.head_mg = rv.get_move_group("head")

        self.root = self.m.body(f"{ns}base").id
        self.site = self.m.site(f"{ns}ee_site_r").id

        self.arm_jids = self._group_jids(self.arm)
        self.torso_jids = self._group_jids(self.torso_mg)
        self.left_arm_jids = self._group_jids(self.left_arm)
        self.grip_jids = self._group_jids(self.grip)
        self.left_grip_jids = self._group_jids(self.left_grip)
        self.head_jids = self._group_jids(self.head_mg)

        self.arm_names = [self.m.joint(j).name for j in self.arm_jids]
        self.torso_names = [self.m.joint(j).name for j in self.torso_jids]
        self.finger_names = [self.m.joint(j).name for j in self.grip_jids]

        self.arm_dofs = [int(self.m.jnt_dofadr[j]) for j in self.arm_jids]
        self.arm_qadr = [int(self.m.jnt_qposadr[j]) for j in self.arm_jids]
        self.torso_dofs = [int(self.m.jnt_dofadr[j]) for j in self.torso_jids]
        self.torso_qadr = [int(self.m.jnt_qposadr[j]) for j in self.torso_jids]
        self.torso_pitch_qadr = self.torso_qadr[1:4]
        self.torso_pitch_dofs = self.torso_dofs[1:4]
        self.left_arm_qadr = [int(self.m.jnt_qposadr[j]) for j in self.left_arm_jids]
        self.grip_qadr = [int(self.m.jnt_qposadr[j]) for j in self.grip_jids]
        self.max_inter_finger_m = RBY1_MAX_INTER_FINGER_M

        all_real_jids = (
            self.torso_jids + self.arm_jids + self.grip_jids
            + self.left_arm_jids + self.left_grip_jids + self.head_jids
        )
        self.real_joint_qadr = [(self.m.joint(j).name, int(self.m.jnt_qposadr[j])) for j in all_real_jids]

        arm_lim = np.asarray(self.arm.ctrl_limits, dtype=np.float64)
        self.qlo, self.qhi = arm_lim[:, 0].copy(), arm_lim[:, 1].copy()
        torso_lim = np.asarray(self.torso_mg.ctrl_limits, dtype=np.float64)
        self.torso_lo, self.torso_hi = torso_lim[:, 0].copy(), torso_lim[:, 1].copy()
        self.torso_pitch_lo = self.torso_lo[1:4].copy()
        self.torso_pitch_hi = self.torso_hi[1:4].copy()
        self.h_max = float(
            min(RBY1_TORSO_H_MAX, self.torso_hi[1], -self.torso_lo[2] / 2.0, self.torso_hi[3])
        )

        # Map controllable right-arm & torso joints (full + short aliases) for /command {"joints": ...}
        self.rby1_joint_to_target: dict[str, tuple[str, int]] = {"torso_height": ("torso_height", 0)}
        for i, full_name in enumerate(self.arm_names):
            self.rby1_joint_to_target[full_name] = ("arm", i)
            short = full_name[len(ns):] if full_name.startswith(ns) else full_name
            self.rby1_joint_to_target[short] = ("arm", i)
            self.rby1_joint_to_target[f"joint{i + 1}"] = ("arm", i)
        for i, full_name in enumerate(self.torso_names):
            self.rby1_joint_to_target[full_name] = ("torso", i)
            short = full_name[len(ns):] if full_name.startswith(ns) else full_name
            self.rby1_joint_to_target[short] = ("torso", i)

        self._ik_d = mujoco.MjData(self.m)
        robot_bodies: set[int] = set()
        queue = [self.root]
        while queue:
            bid = queue.pop()
            robot_bodies.add(bid)
            for c_bid in range(int(self.m.nbody)):
                if int(self.m.body_parentid[c_bid]) == bid and c_bid not in robot_bodies:
                    queue.append(c_bid)
        finger_bodies = {int(self.m.jnt_bodyid[j]) for j in self.grip_jids + self.left_grip_jids}
        self._rby1_geom_ids = {
            g for g in range(int(self.m.ngeom))
            if int(self.m.geom_bodyid[g]) in robot_bodies and int(self.m.geom_bodyid[g]) not in finger_bodies
        }
        self._ik_d.qpos[:] = self.d.qpos
        self._ik_d.qpos[self.torso_qadr] = 0.0
        self._ik_d.qpos[self.arm_qadr] = RBY1_HOME_ARM
        mujoco.mj_forward(self.m, self._ik_d)
        self._rby1_allowed_contacts = {
            tuple(sorted((int(c.geom1), int(c.geom2))))
            for c in self._ik_d.contact[: self._ik_d.ncon]
            if int(c.geom1) in self._rby1_geom_ids and int(c.geom2) in self._rby1_geom_ids
        }
        self.base_cmd = self._base_xytheta().copy()
        self.base_goal: np.ndarray | None = None
        self.q_cmd = self._arm_q().copy()
        self.torso_cmd = self._torso_q().copy()
        self.left_arm_q0 = np.asarray(self.d.qpos[self.left_arm_qadr], dtype=np.float64).copy()
        self.arm_joint_goal: np.ndarray | None = None
        self.torso_goal: np.ndarray | None = None
        self.tcp_local_goal: tuple[np.ndarray, np.ndarray] | None = None
        self.arm_planar_cmd: dict[str, float] | None = None
        self.ik_sol_goal: tuple[np.ndarray, np.ndarray, bool] | None = None
        self.g_cmd = 0.0
        self.left_g_cmd = 0.0
        self.gripper_state_cmd: str | None = None

    @staticmethod
    def _parse_camera_env(env_name: str, official_cams: list[str]) -> list[str] | None:
        """Parse and validate a comma-separated camera override from an environment variable."""
        raw = os.environ.get(env_name, "").strip()
        if not raw:
            return None
        chosen = [c.strip() for c in raw.split(",") if c.strip()]
        if not chosen:
            raise ValueError(f"{env_name} must name at least one camera from {official_cams}")
        bad = [c for c in chosen if c not in official_cams]
        if bad:
            raise KeyError(f"requested {env_name} {bad} not in official cameras {official_cams}")
        return chosen

    def _select_cameras(self, official_cams: list[str]) -> list[str]:
        requested = self._parse_camera_env("MS_CAMERAS", official_cams)
        if requested is not None:
            return requested
        if self.is_rby1:
            chosen = [c for c in ("head_camera", "wrist_camera_r") if c in official_cams]
            if not chosen:
                raise KeyError(f"neither head_camera nor wrist_camera_r found in official cameras {official_cams}")
            return chosen
        # Franka: place exocentric cameras first so the reference camera in /sensors/kinematics is fixed.
        exo = [c for c in official_cams if "wrist" not in c.lower()]
        wrist = [c for c in official_cams if "wrist" in c.lower()]
        return exo + wrist

    def _select_video_cameras(self, official_cams: list[str]) -> list[str]:
        """Select human-facing demo recording cameras, defaulting RBY1/RBY1M to normal-FOV follower + wrist."""
        requested = self._parse_camera_env("MS_VIDEO_CAMERAS", official_cams)
        if requested is not None:
            return requested
        if self.is_rby1 and "camera_follower" in official_cams:
            return [c for c in ("camera_follower", "wrist_camera_r") if c in official_cams]
        return list(self.cameras)

    # ---- dynamic camera pose hook for render sidecars ---------------------------------------------------------
    def _robot_body_set(self) -> set[int]:
        cached = getattr(self, "_cached_robot_bodies", None)
        if cached is not None:
            return cached
        bodies: set[int] = set()
        for bid in range(int(self.m.nbody)):
            cur = bid
            while cur > 0:
                if cur == self.root:
                    bodies.add(bid)
                    break
                cur = int(self.m.body_parentid[cur])
        self._cached_robot_bodies = bodies
        return bodies

    def _unoccluded_follower_pos(self, pos: np.ndarray) -> np.ndarray:
        """Pull ``camera_follower`` inside room walls when the behind-robot offset clips into geometry."""
        import mujoco

        p_anchor = np.asarray(self.d.xpos[self.root], dtype=np.float64) + np.array([0.0, 0.0, 1.50])
        vec = pos - p_anchor
        dist = float(np.linalg.norm(vec))
        if dist <= 1e-6:
            return pos
        dir_v = vec / dist
        robot_bodies = self._robot_body_set()
        geomgroup = np.array([1, 1, 1, 0, 0, 0], dtype=np.uint8)
        origin = p_anchor.copy()
        rem = dist
        for _ in range(16):
            geomid = np.array([-1], dtype=np.int32)
            t = float(mujoco.mj_ray(self.m, self.d, origin, dir_v, geomgroup, 1, -1, geomid))
            gid = int(geomid[0])
            if t < 0.0 or t >= rem or gid < 0:
                return pos
            if int(self.m.geom_bodyid[gid]) in robot_bodies:
                step = max(t, 0.0) + 1e-3
                origin = origin + dir_v * step
                rem -= step
                if rem <= 0.0:
                    return pos
                continue
            hit_dist = (dist - rem) + t
            return p_anchor + dir_v * max(0.45, hit_dist - 0.22)
        return pos

    def configure_t4_camera(self, renderer):
        """Select room RGB sampling independently of center-ray depth."""
        mode = os.environ.get("MS_T4_RGB", "legacy")
        if mode not in {"legacy", "msaa4", "adaptive"}:
            raise ValueError("MS_T4_RGB must be legacy, msaa4 or adaptive")
        if mode != "legacy":
            renderer.supersample_rgb = True
            renderer.msaa4 = mode == "msaa4"
            renderer.adaptive_room = mode == "adaptive"

    def camera_pose(self, cam: str) -> dict:
        self.env.camera_manager.registry.update_all_cameras(self.env)
        c = self.env.camera_manager.registry[cam]
        # Camera.get_pose() is cam-to-world in OpenCV axes (x right, y down, z forward).
        # Convert to MuJoCo camera axes (x right, y up, z -forward).
        T_cv = np.asarray(c.get_pose(), dtype=np.float64)
        pos = np.asarray(T_cv[:3, 3], dtype=np.float64).copy()
        if cam == "camera_follower" and self.is_rby1:
            pos = self._unoccluded_follower_pos(pos)
        mat_mj = T_cv[:3, :3] @ np.diag([1.0, -1.0, -1.0])
        return {
            "pos": pos.tolist(),
            "mat": mat_mj.tolist(),
            "fovy": float(c.fov),
            # The port overrides both eye poses *after* updating the default free camera's light.
            "free_camera_headlight": True,
            "room_shadows": rf.camera_policy_enabled(),
        }

    # ---- robot-side state -------------------------------------------------------------------------------------
    def _sim_time(self) -> float:
        return float(self.d.time) + self._toff

    def _root(self):
        return self.d.xpos[self.root].copy(), self.d.xmat[self.root].reshape(3, 3).copy()

    def _arm_q(self) -> np.ndarray:
        return np.asarray(self.d.qpos[self.arm_qadr], dtype=np.float64).copy()

    def _torso_q(self) -> np.ndarray:
        return np.asarray(self.d.qpos[self.torso_qadr], dtype=np.float64).copy()

    def _base_xytheta(self) -> np.ndarray:
        q = np.asarray(self.base_mg.joint_pos, dtype=np.float64)
        return np.array([float(q[0]), float(q[1]), _wrap_pi(float(q[2]))], dtype=np.float64)

    def _odometry(self) -> dict:
        if not self.is_rby1:
            return {"x": 0.0, "y": 0.0, "yaw": 0.0, "sigma": {"pos": 0.0, "yaw": 0.0}}
        bx, by, byaw = self._base_xytheta()
        return {"x": float(bx), "y": float(by), "yaw": float(byaw), "sigma": {"pos": 0.0, "yaw": 0.0}}

    def _q(self, name: str) -> float:
        return float(self.d.qpos[self.m.jnt_qposadr[self.m.joint(name).id]])

    def _inter_finger_dist(self) -> float:
        try:
            return float(self.grip.inter_finger_dist)
        except Exception:  # noqa: BLE001
            return 0.0

    def _opening(self) -> float:
        return float(np.clip(self._inter_finger_dist() / self.max_inter_finger_m, 0.0, 1.0))

    def virtual_joints(self) -> dict[str, float]:
        p0, R0 = self._root()
        p_site, R_site = self._tcp_world()
        p = R0.T @ (p_site - p0)
        Rt = R0.T @ R_site @ RBY1_TOOL_DOWN.T
        return {
            "lift": float(p[2]),
            "reach": float(p[0]) - RBY1_TOOL_OFFSET - RBY1_PIVOT[0],
            "wrist_yaw": float(math.atan2(Rt[1, 0], Rt[0, 0])),
            "wrist_roll": float(math.atan2(Rt[2, 1], Rt[2, 2])),
            "wrist_pitch": float(math.asin(max(-1.0, min(1.0, Rt[2, 0])))),
        }

    def joints(self) -> dict:
        if not self.is_rby1:
            out = {n: float(self.d.qpos[adr]) for n, adr in zip(self.arm_names, self.arm_qadr)}
            for n, adr in zip(self.finger_names, self.grip_qadr):
                out[n] = float(self.d.qpos[adr])
            return out
        out = self.virtual_joints()
        for name, adr in self.real_joint_qadr:
            out[name] = float(self.d.qpos[adr])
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
        if self.is_rby1:
            return {"robotId": "robot-1", "embodiment": self.body, "mobile": True}
        return {"robotId": "robot-1", "embodiment": self.body}

    def proprioception(self) -> dict:
        g = self.gripper()
        return {
            "stamp": self._sim_time(),
            "episode": self.episode,
            "joints": self.joints(),
            "grippers": {"gripper": g},
            "gripper": g,
            "odometry": self._odometry(),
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
    def _render_camera(self, cam: str, width: int, height: int, *, need_depth: bool = True):
        """Render RGB (and optionally metric depth) for any camera in ``env.camera_manager.registry``."""
        if not self.native:
            rgb, metres = self.renderer.render(cam, width, height)
            return np.ascontiguousarray(rgb, dtype=np.uint8), np.asarray(metres, dtype=np.float64)
        return self._native_camera(cam, width, height, need_depth=need_depth)

    def _native_camera(self, cam: str, width: int, height: int, *, need_depth: bool = True):
        """MolmoSpaces sets resolution and free-camera poses in the registry."""
        self.env.camera_manager.registry.update_all_cameras(self.env)
        rgb = np.ascontiguousarray(self.env.render_rgb_frame(cam), dtype=np.uint8)
        depth = (
            np.ascontiguousarray(self.env.render_depth_frame(cam), dtype=np.float64)
            if need_depth
            else None
        )
        return rgb, depth

    def image(self, cam: str):
        if cam not in self.cameras:
            raise KeyError(f"no camera {cam!r}; official cameras: {list(self.cameras)}")
        w, h = self.cameras[cam]
        return self._render_camera(cam, w, h, need_depth=True)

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

        cam = cam or next(iter(self.cameras))
        if cam not in self.cameras:
            raise KeyError(f"no camera {cam!r}; official cameras: {list(self.cameras)}")
        w, h = self.cameras[cam]
        rgb, _ = self._render_camera(cam, w, h, need_depth=False)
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
                raise lb.Unsupported("gripper dict must contain a single entry for this robot")
            val = next(iter(val.values()))
        open_ctrl = RBY1_GRIPPER_OPEN_CTRL if self.is_rby1 else GRIPPER_OPEN_CTRL
        close_ctrl = RBY1_GRIPPER_CLOSE_CTRL if self.is_rby1 else GRIPPER_CLOSE_CTRL
        if val == "open":
            return open_ctrl, "open"
        if val == "close":
            return close_ctrl, "closed"
        if _is_finite_number(val):
            fval = float(val)
            if 0.0 <= fval <= 1.0:
                ctrl = open_ctrl * fval + close_ctrl * (1.0 - fval)
                return float(ctrl), ("open" if fval >= 0.5 else "closed")
            raise lb.Unsupported(f"numeric gripper openness must be in [0, 1], got {fval!r}")
        raise lb.Unsupported(f"invalid gripper value {val!r}; expected 'open', 'close', or openness in [0, 1]")

    def command(self, cmd: dict) -> dict:
        if not isinstance(cmd, dict):
            raise lb.Unsupported("command body must be a JSON object")
        if self.is_rby1:
            return self._command_rby1(cmd)
        return self._command_franka(cmd)

    def _command_franka(self, cmd: dict) -> dict:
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
                if not _is_finite_number(val):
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

    def _command_rby1(self, cmd: dict) -> dict:
        allowed = {*PLANAR, "joints", "base", "tcp", "gripper"}
        unknown = sorted(set(cmd) - allowed)
        if unknown:
            raise lb.Unsupported(f"not translatable to MolmoSpaces RBY1 action: {unknown}")

        planar = {}
        for k in PLANAR:
            if k in cmd:
                if not _is_finite_number(cmd[k]):
                    raise lb.Unsupported(f"{k}: non-finite or non-numeric target {cmd[k]!r}")
                planar[k] = float(cmd[k])

        real_joints: dict[str, float] = {}
        if "joints" in cmd:
            joints = cmd["joints"]
            if not isinstance(joints, dict) or not joints:
                raise lb.Unsupported("joints must be a non-empty object mapping joint name to target")
            for k, val in joints.items():
                if not _is_finite_number(val):
                    raise lb.Unsupported(f"joint {k!r}: non-finite or non-numeric target {val!r}")
                if k in PLANAR:
                    planar[k] = float(val)
                elif k in self.rby1_joint_to_target:
                    real_joints[k] = float(val)
                else:
                    raise lb.Unsupported(f"unknown or non-actuated RBY1 joint(s): [{k!r}]")

        if "tcp" in cmd and (planar or real_joints):
            raise lb.Unsupported("cannot combine 'tcp' with 'joints' or planar targets in one command")
        if planar and real_joints:
            raise lb.Unsupported("cannot combine planar targets with real joint targets in one command")

        base_changed = False
        arm_changed = False
        grip_changed = False

        if "base" in cmd:
            raw_b = cmd["base"]
            try:
                arr_b = np.asarray(raw_b, dtype=np.float64).reshape(3)
            except Exception as exc:
                raise lb.Unsupported(f"base must be [x, y, yaw]: {exc}") from exc
            if not np.all(np.isfinite(arr_b)):
                raise lb.Unsupported("base contains non-finite values")
            new_base = np.array([float(arr_b[0]), float(arr_b[1]), _wrap_pi(float(arr_b[2]))], dtype=np.float64)
            cur_b = self._base_xytheta()
            if math.hypot(new_base[0] - cur_b[0], new_base[1] - cur_b[1]) > 1e-4 or abs(_wrap_pi(new_base[2] - cur_b[2])) > 1e-4:
                base_changed = True
            self.base_goal = new_base
            self.base_cmd = new_base.copy()

        if planar:
            base_vj = (
                self.arm_planar_cmd
                if (self._active and self.tcp_local_goal is not None and self.arm_planar_cmd is not None)
                else self.virtual_joints()
            )
            v = {**base_vj, **planar}
            self.arm_planar_cmd = {k: float(v[k]) for k in PLANAR}
            p_loc = np.array(
                [RBY1_PIVOT[0] + RBY1_TOOL_OFFSET + v["reach"], RBY1_PIVOT[1] + RBY1_LATERAL, v["lift"]],
                dtype=np.float64,
            )
            R_loc = _rot_z(v["wrist_yaw"]) @ _rot_y(-v["wrist_pitch"]) @ _rot_x(v["wrist_roll"]) @ RBY1_TOOL_DOWN
            self.tcp_local_goal = (p_loc, R_loc)
            self.arm_joint_goal = None
            self.torso_goal = None
            self.ik_sol_goal = self._solve_rby1_ik(p_loc, R_loc)
            arm_changed = True

        elif "tcp" in cmd:
            try:
                T = np.asarray(cmd["tcp"], dtype=np.float64).reshape(4, 4)
            except Exception as exc:
                raise lb.Unsupported(f"tcp must be a 4x4 homogeneous transform: {exc}") from exc
            if not np.all(np.isfinite(T)):
                raise lb.Unsupported("tcp: non-finite pose")
            p_loc = T[:3, 3].copy()
            R_loc = T[:3, :3].copy()
            self.arm_planar_cmd = None
            self.tcp_local_goal = (p_loc, R_loc)
            self.arm_joint_goal = None
            self.torso_goal = None
            self.ik_sol_goal = self._solve_rby1_ik(p_loc, R_loc)
            arm_changed = True

        elif real_joints:
            new_q = self.q_cmd.copy()
            new_torso = self.torso_cmd.copy()
            for name, val in real_joints.items():
                kind, idx = self.rby1_joint_to_target[name]
                if kind == "arm":
                    new_q[idx] = val
                elif kind == "torso":
                    new_torso[idx] = val
                elif kind == "torso_height":
                    h = float(np.clip(val, 0.0, self.h_max))
                    new_torso[1:4] = [h, -2.0 * h, h]
            new_q = np.clip(new_q, self.qlo, self.qhi)
            new_torso = np.clip(new_torso, self.torso_lo, self.torso_hi)
            arm_changed = (
                float(np.max(np.abs(new_q - self._arm_q()))) > 1e-4
                or float(np.max(np.abs(new_torso - self._torso_q()))) > 1e-4
            )
            self.q_cmd = new_q
            self.torso_cmd = new_torso
            self.arm_joint_goal = new_q.copy()
            self.torso_goal = new_torso.copy()
            self.tcp_local_goal = None
            self.arm_planar_cmd = None
            self.ik_sol_goal = None

        if "gripper" in cmd:
            g_ctrl, g_label = self._parse_gripper(cmd["gripper"])
            grip_changed = g_label != self.gripper_state_cmd or abs(g_ctrl - self.g_cmd) > 1e-3
            self.g_cmd = g_ctrl
            self.gripper_state_cmd = g_label

        if base_changed or arm_changed or grip_changed:
            self._active = True
            self._stall_hist = []

        if grip_changed:
            self._grip_steps = 0
            self._grip_still = 0
            self._prev_opening = self._opening()
            for _ in range(GRIP_SETTLE_STEPS):
                self.wait_until(None, self.dt, 600.0)
                if self._grip_steps >= 4 and self._grip_still >= GRIP_STILL_TICKS:
                    break

        self._dump()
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

    def _solve_rby1_ik(
        self, p_local: np.ndarray, R_local: np.ndarray, iters: int = 120
    ) -> tuple[np.ndarray, np.ndarray, bool]:
        """Solve 3-DoF sagittal torso pitch (``torso_1, torso_2, torso_3``) + 7-DoF right-arm IK in ``robot_0/base``."""
        import mujoco

        ik_d = self._ik_d
        m = self.m
        p0, R0 = self._root()
        pt = p0 + R0 @ p_local
        Rt = R0 @ R_local

        t_cur = np.clip(
            np.asarray(self.d.qpos[self.torso_pitch_qadr], dtype=np.float64),
            self.torso_pitch_lo,
            self.torso_pitch_hi,
        )
        q_cur = self._arm_q()
        lean_arm = np.array([0.3, 0.0, 0.0, -1.0, 0.0, -0.5, 0.0], dtype=np.float64)
        seeds = [
            (t_cur, q_cur),
            (np.zeros(3, dtype=np.float64), RBY1_HOME_ARM),
            (np.array([0.85, -0.85, 0.0], dtype=np.float64), RBY1_HOME_ARM),
            (np.array([1.05, -0.75, -0.25], dtype=np.float64), lean_arm),
            (np.array([0.65, -1.30, 0.65], dtype=np.float64), RBY1_HOME_ARM),
            (np.array([1.05, -2.10, 1.05], dtype=np.float64), RBY1_HOME_ARM),
        ]

        jacp, jacr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
        eye6 = 1e-4 * np.eye(6)
        eye10 = np.eye(10)
        best_score = math.inf
        best_sol = (t_cur.copy(), q_cur.copy(), False)

        for t0, q0 in seeds:
            ik_d.qpos[:] = self.d.qpos
            t = np.clip(np.asarray(t0, dtype=np.float64), self.torso_pitch_lo, self.torso_pitch_hi)
            q = np.clip(np.asarray(q0, dtype=np.float64), self.qlo, self.qhi)
            for _ in range(iters):
                ik_d.qpos[self.torso_qadr] = [0.0, t[0], t[1], t[2], 0.0, 0.0]
                ik_d.qpos[self.arm_qadr] = q
                mujoco.mj_kinematics(m, ik_d)
                mujoco.mj_comPos(m, ik_d)
                pc = ik_d.site_xpos[self.site]
                Rc = ik_d.site_xmat[self.site].reshape(3, 3)
                ep = pt - pc
                er = lb._rotvec(Rt @ Rc.T)
                dp, dr = float(np.linalg.norm(ep)), float(np.linalg.norm(er))
                if dp < 0.001 and dr < 0.01:
                    break
                mujoco.mj_jacSite(m, ik_d, jacp, jacr, self.site)
                Jt = np.vstack([jacp[:, self.torso_pitch_dofs], jacr[:, self.torso_pitch_dofs]])
                Jr = np.vstack([jacp[:, self.arm_dofs], jacr[:, self.arm_dofs]])
                J = np.column_stack([Jt, Jr])
                J_pinv = np.linalg.solve(J @ J.T + eye6, J).T
                dq = J_pinv @ np.concatenate([ep, er])
                ps = float(t[0] + t[1] + t[2])
                null_pref = np.zeros(10, dtype=np.float64)
                null_pref[0] = -0.10 * t[0] - 0.30 * ps
                null_pref[1] = -0.30 * ps
                null_pref[2] = -0.45 * ps
                dq = dq + (eye10 - J_pinv @ J) @ null_pref
                scale = min(1.0, 0.3 / max(float(np.max(np.abs(dq))), 1e-9))
                dq *= scale
                t = np.clip(t + dq[:3], self.torso_pitch_lo, self.torso_pitch_hi)
                ps2 = float(t[0] + t[1] + t[2])
                if ps2 > RBY1_TORSO_PITCH_SUM_MAX:
                    t[2] = float(np.clip(t[2] - (ps2 - RBY1_TORSO_PITCH_SUM_MAX), self.torso_pitch_lo[2], self.torso_pitch_hi[2]))
                q = np.clip(q + dq[3:], self.qlo, self.qhi)

            ik_d.qpos[self.torso_qadr] = [0.0, t[0], t[1], t[2], 0.0, 0.0]
            ik_d.qpos[self.arm_qadr] = q
            mujoco.mj_forward(m, ik_d)
            dp = float(np.linalg.norm(pt - ik_d.site_xpos[self.site]))
            dr = float(np.linalg.norm(lb._rotvec(Rt @ ik_d.site_xmat[self.site].reshape(3, 3).T)))
            self_col = any(
                int(c.geom1) in self._rby1_geom_ids
                and int(c.geom2) in self._rby1_geom_ids
                and c.dist < 0.0
                and tuple(sorted((int(c.geom1), int(c.geom2)))) not in self._rby1_allowed_contacts
                for c in ik_d.contact[: ik_d.ncon]
            )
            ps_fin = abs(float(t[0] + t[1] + t[2]))
            score = dp + 0.05 * dr + 0.002 * ps_fin + (0.5 if self_col else 0.0)
            if score < best_score:
                best_score = score
                best_sol = (t.copy(), q.copy(), bool(dp < 0.01 and dr < 0.05 and not self_col))
            if dp < 0.002 and dr < 0.02 and not self_col and ps_fin <= RBY1_TORSO_PITCH_SUM_MAX:
                return best_sol

        return best_sol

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

    def _ik_step_rby1(self, max_dp: float = 0.025, max_dr: float = 0.15) -> None:
        import mujoco

        p0, R0 = self._root()
        p_loc, R_loc = self.tcp_local_goal
        pt = p0 + R0 @ p_loc
        Rt = R0 @ R_loc

        pc, Rc = self._tcp_world()
        ep = pt - pc
        er = lb._rotvec(Rt @ Rc.T)
        dp_raw = float(np.linalg.norm(ep))
        dr_raw = float(np.linalg.norm(er))

        t_now = np.clip(
            np.asarray(self.d.qpos[self.torso_pitch_qadr], dtype=np.float64),
            self.torso_pitch_lo,
            self.torso_pitch_hi,
        )
        q_now = self._arm_q()

        if self.ik_sol_goal is not None:
            t_sol, q_sol, ik_ok = self.ik_sol_goal
            # For large slews (e.g. reset -> working pose), drive directly toward the collision-free IK
            # branch first so greedy Cartesian steps don't wind wrist joints into joint limits.
            if (
                ik_ok
                and (dp_raw > 0.08 or dr_raw > 0.25)
                and (float(np.max(np.abs(t_sol - t_now))) > 0.05 or float(np.max(np.abs(q_sol - q_now))) > 0.05)
            ):
                dx = np.clip(np.concatenate([t_sol - t_now, q_sol - q_now]), -0.15, 0.15)
                t_cmd = np.clip(t_now + dx[:3], self.torso_pitch_lo, self.torso_pitch_hi)
                self.torso_cmd = np.array([0.0, t_cmd[0], t_cmd[1], t_cmd[2], 0.0, 0.0], dtype=np.float64)
                self.q_cmd = np.clip(q_now + dx[3:], self.qlo, self.qhi)
                return

        if dp_raw > max_dp:
            ep = ep * (max_dp / dp_raw)
        if dr_raw > max_dr:
            er = er * (max_dr / dr_raw)

        jp = np.zeros((3, self.m.nv))
        jr = np.zeros((3, self.m.nv))
        mujoco.mj_jacSite(self.m, self.d, jp, jr, self.site)
        Jt = np.vstack([jp[:, self.torso_pitch_dofs], jr[:, self.torso_pitch_dofs]])
        Jr = np.vstack([jp[:, self.arm_dofs], jr[:, self.arm_dofs]])
        J = np.column_stack([Jt, Jr])  # (6, 10)
        lam = 0.04
        J_pinv = J.T @ np.linalg.inv(J @ J.T + (lam**2) * np.eye(6))
        dx = J_pinv @ np.concatenate([ep, er])

        if self.ik_sol_goal is not None:
            t_sol, q_sol, _ = self.ik_sol_goal
            err_posture = np.concatenate([0.35 * (t_sol - t_now), 0.25 * (q_sol - q_now)])
            dx = dx + (np.eye(10) - J_pinv @ J) @ err_posture

        dx = np.clip(dx, -0.12, 0.12)
        t_cmd = np.clip(t_now + dx[:3], self.torso_pitch_lo, self.torso_pitch_hi)
        ps_cmd = float(t_cmd[0] + t_cmd[1] + t_cmd[2])
        if ps_cmd > RBY1_TORSO_PITCH_SUM_MAX:
            t_cmd[2] = float(np.clip(t_cmd[2] - (ps_cmd - RBY1_TORSO_PITCH_SUM_MAX), self.torso_pitch_lo[2], self.torso_pitch_hi[2]))
        self.torso_cmd = np.array([0.0, t_cmd[0], t_cmd[1], t_cmd[2], 0.0, 0.0], dtype=np.float64)
        self.q_cmd = np.clip(q_now + dx[3:], self.qlo, self.qhi)

    def _arm_error(self) -> tuple[float, bool]:
        if not self.is_rby1:
            if self.tcp_goal is not None:
                pt, Rt = self.tcp_goal
                pc, Rc = self._tcp_world()
                dp = float(np.linalg.norm(pt - pc))
                dr = float(np.linalg.norm(lb._rotvec(Rt @ Rc.T)))
                return dp + 0.02 * dr, (dp < TCP_POS_AT_GOAL_M and dr < TCP_ROT_AT_GOAL_RAD)
            err = float(np.max(np.abs(self._arm_q() - self.q_cmd)))
            return err, err < ARM_AT_GOAL_RAD

        if self.tcp_local_goal is not None:
            p0, R0 = self._root()
            p_loc, R_loc = self.tcp_local_goal
            pt, Rt = p0 + R0 @ p_loc, R0 @ R_loc
            pc, Rc = self._tcp_world()
            dp = float(np.linalg.norm(pt - pc))
            dr = float(np.linalg.norm(lb._rotvec(Rt @ Rc.T)))
            return dp + 0.02 * dr, (dp < TCP_POS_AT_GOAL_M and dr < TCP_ROT_AT_GOAL_RAD)

        if self.arm_joint_goal is not None or self.torso_goal is not None:
            arm_err = float(np.max(np.abs(self._arm_q() - self.q_cmd)))
            torso_err = float(np.max(np.abs(self._torso_q() - self.torso_cmd)))
            err = max(arm_err, torso_err)
            return err, err < ARM_AT_GOAL_RAD

        return 0.0, True

    def _base_error(self) -> tuple[float, bool]:
        if not self.is_rby1 or self.base_goal is None:
            return 0.0, True
        bx, by, byaw = self._base_xytheta()
        dp = math.hypot(float(self.base_goal[0]) - bx, float(self.base_goal[1]) - by)
        dyaw = abs(_wrap_pi(float(self.base_goal[2]) - byaw))
        return dp + 0.2 * dyaw, (dp < BASE_AT_GOAL_M and dyaw < BASE_AT_GOAL_RAD)

    def _freeze_goals_on_stall(self, *, base_done: bool, arm_done: bool) -> None:
        """Snapshot any unfinished goal to achieved state after stalling so future commands start cleanly."""
        if not arm_done:
            self.q_cmd = self._arm_q()
            if not self.is_rby1:
                self.tcp_goal = None
            else:
                self.torso_cmd = self._torso_q()
                self.tcp_local_goal = None
                self.arm_joint_goal = None
                self.torso_goal = None
                self.arm_planar_cmd = None
                self.ik_sol_goal = None
        if self.is_rby1 and not base_done and self.base_goal is not None:
            self.base_goal = self._base_xytheta().copy()
            self.base_cmd = self.base_goal.copy()

    def _moving(self) -> bool:
        if not self._active:
            return False
        _, base_done = self._base_error()
        _, arm_done = self._arm_error()
        grip_done = self._grip_steps >= GRIP_SETTLE_STEPS or (
            self._grip_steps >= 4 and self._grip_still >= GRIP_STILL_TICKS
        )
        if base_done and arm_done and grip_done:
            self._active = False
            return False
        if len(self._stall_hist) >= STALL_STEPS:
            if self._stall_hist[-STALL_STEPS] - self._stall_hist[-1] < STALL_TOL and grip_done:
                self._freeze_goals_on_stall(base_done=base_done, arm_done=arm_done)
                self._active = False
                return False
        return True

    def _step_once(self) -> None:
        if not self.is_rby1:
            if self.tcp_goal is not None:
                self._ik_step(*self.tcp_goal)
            action = {"arm": self.q_cmd.copy(), "gripper": np.array([self.g_cmd], dtype=np.float64)}
        else:
            if self.tcp_local_goal is not None:
                self._ik_step_rby1()
            base_target = self.base_goal if self.base_goal is not None else self.base_cmd
            action = {
                "base": base_target.copy(),
                "torso": self.torso_cmd.copy(),
                "right_arm": self.q_cmd.copy(),
                "left_arm": self.left_arm_q0.copy(),
                "right_gripper": np.array([self.g_cmd], dtype=np.float64),
                "left_gripper": np.array([self.left_g_cmd], dtype=np.float64),
            }

        self.task._apply_action(action)
        self.steps += 1
        self._grip_steps += 1

        opening = self._opening()
        if abs(opening - self._prev_opening) < GRIP_STILL_M:
            self._grip_still += 1
        else:
            self._grip_still = 0
        self._prev_opening = opening

        arm_err, _ = self._arm_error()
        base_err, _ = self._base_error()
        self._stall_hist.append(arm_err + base_err)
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
        row = np.concatenate(
            [self._render_camera(c, w, h, need_depth=False)[0] for c, (w, h) in self.video_cameras.items()],
            1,
        )
        Image.fromarray(row).save(os.path.join(self.out, "frames", f"{self.n_frames:05d}.jpg"), quality=90)
        self.n_frames += 1

    def _dump(self) -> None:
        rec = {
            "benchmark": "molmospaces",
            "task": self.task_key,
            "episode_idx": self.episode_idx,
            "house_index": int(self.spec.house_index),
            "robot": self.robot_name,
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
            "body": self.body,
            "renderer": rf.effective_renderer(self),
            "renderer_runtime": getattr(self.renderer, "info", None),
            "official_comparable": lb.renderer_choice() == "native",
            "cameras": list(self.cameras),
            "video_cameras": list(self.video_cameras),
            "image": [self.img_w, self.img_h],
        }
        pipe_rec = {
            "lang": rec["lang"],
            "steps": rec["steps"],
            "horizon_steps": rec["horizon_steps"],
            "success_now": rec["success_now"],
            "success_step": rec["success_step"],
            "success_ever": bool(rec["success"]),
            "task": rec["task"],
            "episode_idx": rec["episode_idx"],
        }
        self.eval_sink.write(rec, pipe_rec=pipe_rec)

    def close(self) -> None:
        if hasattr(self, "eval_sink") and self.eval_sink is not None:
            self.eval_sink.close()
        if hasattr(self, "renderer") and hasattr(self.renderer, "close"):
            try:
                self.renderer.close()
            except Exception:  # noqa: BLE001
                pass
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
            banner=(
                f"robot={bot.robot_name} body={bot.body} task={bot.task_key} "
                f"episode={bot.episode_idx} house={bot.spec.house_index} lang={bot.instruction!r}"
            ),
        )
    finally:
        bot.close()


if __name__ == "__main__":
    from renderer_factory import configure_port

    configure_port("molmospaces")
    main()
