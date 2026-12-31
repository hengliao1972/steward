"""RoboTwin 2.0 6-DoF bimanual EE HTTP port for Steward Route-A (ALOHA AgileX).

Runs inside the ARM64 SAPIEN 3 + Lavapipe runtime (``cosmos`` env) using ``planner_backend="cpu_ik"``
and ``render_backend="cpu"`` (or Steward's Ascend C T4 ``Sapien3Renderer`` when ``--renderer t4``).
Preserves the existing 14-DoF joint-space ``robotwin_port.py`` untouched.
"""
from __future__ import annotations

import argparse
import importlib
import io
import json
import math
import os
import signal
import sys
import time
import traceback
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import parse_qs, urlparse

import numpy as np
from scipy.spatial.transform import Rotation

_HERE = Path(__file__).resolve().parent
_SRC_DIR = _HERE.parents[1] / "src"
for _p in (str(_HERE), str(_SRC_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from steward.ego.continuous_ik import ContinuousCartesianIKWrapper  # noqa: E402
from steward.ego.graspnet_planner import R_ST_FROM_CV  # noqa: E402
from steward.ego.specs import get_embodiment  # noqa: E402

BODY_ID = "robotwin_aloha_agilex"
DEFAULT_ROBOTWIN_ROOT = Path("/mnt/sfs_turbo/guzhai/code/RoboTwin")
DEFAULT_CAMERAS: Tuple[str, ...] = ("head_camera", "left_camera", "right_camera")
DEFAULT_SETTLE_STEPS = 120
DEFAULT_MAX_STEPS = 400

_GL_TO_CV = np.diag([1.0, -1.0, -1.0])
_Z_FLIP_180_4X4 = np.diag([-1.0, -1.0, 1.0, 1.0])

# Maps canonical Steward grip-site frame (+Z approach out of fingertips, +X finger-opening, +Y = Z x X)
# into RoboTwin ALOHA AgileX endpose frame (+X approach out of fingertips, +Y finger-opening, +Z orthogonal).
R_END_TO_GRIP = np.array(
    [
        [0.0, 0.0, 1.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
    ],
    dtype=np.float64,
)


class Unsupported(ValueError):
    """Raised when a command cannot be translated to RoboTwin's EE interface."""


class EpisodeOver(RuntimeError):
    """Raised when ``/clock/wait`` is called after episode completion or horizon."""


def _quat_wxyz_to_mat(q_wxyz: np.ndarray) -> np.ndarray:
    w, x, y, z = (float(v) for v in np.asarray(q_wxyz, dtype=np.float64).reshape(4))
    return Rotation.from_quat([x, y, z, w]).as_matrix()


def _mat_to_quat_wxyz(R: np.ndarray) -> np.ndarray:
    x, y, z, w = Rotation.from_matrix(np.asarray(R, dtype=np.float64).reshape(3, 3)).as_quat()
    return np.array([w, x, y, z], dtype=np.float64)


def _pose7_to_mat(pose7: np.ndarray) -> np.ndarray:
    arr = np.asarray(pose7, dtype=np.float64).reshape(7)
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = _quat_wxyz_to_mat(arr[3:7])
    T[:3, 3] = arr[:3]
    return T


def _mat_to_pose7(T: np.ndarray) -> np.ndarray:
    Tm = np.asarray(T, dtype=np.float64).reshape(4, 4)
    out = np.zeros(7, dtype=np.float64)
    out[:3] = Tm[:3, 3]
    out[3:7] = _mat_to_quat_wxyz(Tm[:3, :3])
    return out


def extract_sapien_depth_m(position_picture: np.ndarray) -> np.ndarray:
    """Extract metric depth (meters) from SAPIEN Position G-buffer without alpha/255 distortion."""
    pos = np.asarray(position_picture, dtype=np.float64)
    z_m = -pos[..., 2]
    valid = (pos[..., 3] < 1.0) & np.isfinite(z_m) & (z_m > 0.0)
    return np.where(valid, z_m, 0.0)


def sapien_model_matrix_to_cv(model_matrix: np.ndarray) -> np.ndarray:
    """Convert SAPIEN OpenGL camera model_matrix (x right, y up, z backward) to OpenCV."""
    M = np.asarray(model_matrix, dtype=np.float64).reshape(4, 4).copy()
    M[:3, :3] = M[:3, :3] @ _GL_TO_CV
    return M


def opencv_T_to_steward_pose(T_base_cam_cv: np.ndarray) -> Dict[str, List[float]]:
    """Convert OpenCV camera-to-base 4x4 into Steward ``pose: {p, q}`` (+X fwd, +Y left, +Z up, wxyz)."""
    T = np.asarray(T_base_cam_cv, dtype=np.float64).reshape(4, 4)
    R_base_st = T[:3, :3] @ R_ST_FROM_CV.T
    q_wxyz = _mat_to_quat_wxyz(R_base_st)
    return {
        "p": [float(v) for v in T[:3, 3]],
        "q": [float(v) for v in q_wxyz],
    }


def _gripper_cmd_to_val(val: Any, fallback: float) -> float:
    if val is None:
        return float(fallback)
    if isinstance(val, str):
        s = val.strip().lower()
        if s == "open":
            return 1.0
        if s == "close":
            return 0.0
        raise Unsupported(f"Unknown gripper string {val!r}; expected 'open', 'close', or float in [0, 1]")
    v = float(val)
    if not math.isfinite(v):
        raise Unsupported("gripper value must be finite")
    return float(max(0.0, min(1.0, v)))


def _t4_vendor_available() -> bool:
    try:
        from steward_npu.renderer_tex import paths as _t4_paths

        return (_t4_paths.vendor_dir() / "op_api" / "lib" / "libcust_opapi.so").is_file()
    except Exception:
        return False


def _stub_sapien_rt(sapien: Any) -> None:
    sapien.render.set_camera_shader_dir("default")
    if hasattr(sapien.render, "set_viewer_shader_dir"):
        sapien.render.set_viewer_shader_dir("default")
    for fn_name in (
        "set_camera_shader_dir",
        "set_viewer_shader_dir",
        "set_ray_tracing_samples_per_pixel",
        "set_ray_tracing_path_depth",
        "set_ray_tracing_denoiser",
    ):
        if hasattr(sapien.render, fn_name):
            setattr(sapien.render, fn_name, lambda *_a, **_k: None)


def _compute_joint_metrics(q_last: np.ndarray, lower: np.ndarray, upper: np.ndarray) -> Tuple[float, float]:
    """Return ``(joint_margin, posture_cost)`` for an IK solution inside ``[lower, upper]``."""
    span = np.maximum(upper - lower, 1e-6)
    half = 0.5 * span
    mid = 0.5 * (lower + upper)
    dist_lo = np.maximum(0.0, q_last - lower)
    dist_hi = np.maximum(0.0, upper - q_last)
    margin = float(np.min(np.minimum(dist_lo, dist_hi) / span))
    posture_cost = float(np.mean(((q_last - mid) / half) ** 2))
    return margin, posture_cost


def _patch_transforms3d_numpy2() -> None:
    """Work around NumPy 2.x ``copy=False`` ValueError in ``transforms3d.euler.mat2euler``."""
    try:
        import transforms3d.euler as t3d_euler
    except ImportError:
        return
    orig = getattr(t3d_euler, "mat2euler", None)
    if orig is None or getattr(orig, "_steward_np2_patched", False):
        return

    def _mat2euler_np2(mat: Any, axes: str = "sxyz") -> Tuple[float, float, float]:
        return orig(np.asarray(mat, dtype=np.float64), axes)

    _mat2euler_np2._steward_np2_patched = True  # type: ignore[attr-defined]
    t3d_euler.mat2euler = _mat2euler_np2


class RoboTwinEEPort:
    """Native SAPIEN 3 HTTP robot server exposing bimanual 6-DoF EE control for RoboTwin 2.0."""

    def __init__(
        self,
        task: str = "stack_blocks_two",
        seed: int = 0,
        out: str = "",
        max_steps: int = DEFAULT_MAX_STEPS,
        cameras: Optional[List[str]] = None,
        robotwin_root: Optional[str | Path] = None,
        task_config: str = "demo_clean",
        settle_steps: int = DEFAULT_SETTLE_STEPS,
        frame_dt: float = 0.0,
        renderer: str = "auto",
    ):
        import sapien
        import yaml

        self._sapien = sapien
        self.task = str(task)
        self.requested_seed = int(seed)
        self.reset_retries = 0
        self.seed = int(seed)
        self.actual_seed = int(seed)
        self.out = str(Path(out or ".").resolve())
        self.max_steps = int(max_steps) if int(max_steps) > 0 else DEFAULT_MAX_STEPS
        self.settle_steps = max(10, int(settle_steps))
        self.body_id = os.environ.get("STEWARD_BODY_ID") or BODY_ID
        self.episode = f"robotwin-{self.task}-{task_config}-s{self.seed}"
        os.makedirs(self.out, exist_ok=True)

        req_renderer = str(renderer or os.environ.get("STEWARD_BENCH_RENDERER") or "auto").strip().lower()
        t4_ok = _t4_vendor_available()
        if req_renderer == "t4":
            self._use_t4 = True
        elif req_renderer in ("cpu", "native"):
            self._use_t4 = False
        else:
            self._use_t4 = bool(os.environ.get("NPU_DEVICE") and t4_ok)
        self._renderer_name = "sapien_t4" if self._use_t4 else "sapien_cpu"
        self._t4_renderer: Any = None

        if self._use_t4:
            _stub_sapien_rt(sapien)

        root = Path(robotwin_root or os.environ.get("RT_ROBOTWIN_ROOT") or DEFAULT_ROBOTWIN_ROOT).resolve()
        if not root.is_dir():
            raise FileNotFoundError(f"RoboTwin root not found: {root}")
        _patch_transforms3d_numpy2()
        self.robotwin_root = root
        os.chdir(str(root))
        if str(root) not in sys.path:
            sys.path.insert(0, str(root))

        cfg_path = root / "task_config" / f"{task_config}.yml"
        if not cfg_path.is_file():
            raise FileNotFoundError(f"RoboTwin task_config not found: {cfg_path}")
        cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
        robot_file = root / "assets" / "embodiments" / "aloha-agilex"
        robot_cfg = yaml.safe_load((robot_file / "config.yml").read_text(encoding="utf-8"))

        req_cams = list(cameras) if cameras else list(DEFAULT_CAMERAS)
        want_wrist = any(c in ("left_camera", "right_camera") for c in req_cams)
        cfg["camera"]["collect_wrist_camera"] = want_wrist
        cfg["camera"]["collect_head_camera"] = "head_camera" in req_cams
        want_static = [c for c in req_cams if c not in ("left_camera", "right_camera")]
        if want_static:
            robot_cfg["static_camera_list"] = [
                c for c in (robot_cfg.get("static_camera_list") or []) if c.get("name") in want_static
            ]

        cfg.update(
            task_name=self.task,
            task_config=task_config,
            seed=self.seed,
            left_robot_file=str(robot_file),
            right_robot_file=str(robot_file),
            left_embodiment_config=robot_cfg,
            right_embodiment_config=robot_cfg,
            dual_arm_embodied=True,
            render_freq=0,
            save_data=False,
            save_freq=None,
            eval_video_log=False,
            eval_mode=True,
            planner_backend="cpu_ik",
            render_backend="cpu",
        )

        mod = importlib.import_module(f"envs.{self.task}")
        task_cls = getattr(mod, self.task)
        cur_seed = int(self.seed)
        last_unstable: Optional[BaseException] = None
        for _attempt in range(10):
            cfg["seed"] = cur_seed
            self.seed = cur_seed
            self.episode = f"robotwin-{self.task}-{task_config}-s{self.seed}"
            self.env = task_cls()
            try:
                self.env.setup_demo(**cfg)
                last_unstable = None
                break
            except Exception as exc:
                if "UnStableError" in type(exc).__name__ or "unstable" in str(exc).lower():
                    last_unstable = exc
                    try:
                        if hasattr(self.env, "close_env"):
                            self.env.close_env()
                    except Exception:
                        pass
                    cur_seed += 1
                    self.reset_retries += 1
                    continue
                raise
        self.actual_seed = int(self.seed)
        if last_unstable is not None:
            raise last_unstable
        # Some RoboTwin tasks (e.g. open_laptop) assign attributes like ``arm_tag`` inside
        # ``play_once()`` rather than ``setup_demo()``; mimic official robotwin_port pre-init
        # only when probing ``check_success()`` raises ``AttributeError``.
        try:
            self.env.check_success()
        except AttributeError:
            try:
                self.env.play_once()
            except Exception:
                pass
            try:
                if hasattr(self.env, "close_env"):
                    self.env.close_env()
            except Exception:
                pass
            self.env.setup_demo(**cfg)
        self.env.step_lim = max(int(getattr(self.env, "step_lim", 0) or 0), int(self.max_steps) + 20)
        self._apply_physical_joint_limits()

        orig = self.env.robot.left_entity_origion_pose
        self._p0_world = np.asarray(orig.p, dtype=np.float64).reshape(3)
        self._R0_world = _quat_wxyz_to_mat(orig.q)
        self._T_world_base = np.eye(4, dtype=np.float64)
        self._T_world_base[:3, :3] = self._R0_world
        self._T_world_base[:3, 3] = self._p0_world
        self._T_base_world = np.linalg.inv(self._T_world_base)

        self._cam_objs: Dict[str, Any] = {}
        for cam_obj, cam_name in zip(
            self.env.cameras.static_camera_list, self.env.cameras.static_camera_name
        ):
            if cam_name in req_cams:
                self._cam_objs[str(cam_name)] = cam_obj
        if want_wrist:
            if "left_camera" in req_cams:
                self._cam_objs["left_camera"] = self.env.cameras.left_camera
                self._cam_objs["left_camera"].near = 0.01
            if "right_camera" in req_cams:
                self._cam_objs["right_camera"] = self.env.cameras.right_camera
                self._cam_objs["right_camera"].near = 0.01
        self.cameras: Dict[str, Tuple[int, int]] = {
            name: (int(c.width), int(c.height)) for name, c in self._cam_objs.items()
        }

        self.instruction = self._resolve_instruction()
        self.dt = 0.05
        env_fdt = float(os.environ.get("LB_FRAME_DT", "0.0") or 0.0)
        self.frame_dt = float(frame_dt) if float(frame_dt) > 0.0 else env_fdt
        raw_vc = str(os.environ.get("LB_VIDEO_CAMERAS", "") or "").strip()
        self._video_cameras_req: List[str] = (
            [c.strip() for c in raw_vc.split(",") if c.strip()] if raw_vc else []
        )
        self.n_frames = 0
        self.steps = 0
        self.sim_t = 0.0
        self.telemetry_frames = 0
        self.success_now = False
        self.success_step: Optional[int] = None
        self._img_cache: Dict[str, Tuple[int, np.ndarray, np.ndarray]] = {}
        self._render_synced_step: int = -1

        self._pending_arms: Dict[str, Dict[str, Any]] = {"left": {}, "right": {}}
        self._last_gripper_cmd: Dict[str, Optional[float]] = {"left": None, "right": None}
        self._last_plan_status: Dict[str, Dict[str, Any]] = {
            "left": {"status": "Idle", "sym_flipped": False, "reason": ""},
            "right": {"status": "Idle", "sym_flipped": False, "reason": ""},
        }
        self._dirty_cmd = False
        if self._use_t4:
            from sapien3_renderer import Sapien3Renderer

            self._ensure_render_sync()
            first_cid = next(iter(self._cam_objs))
            first_cam = self._build_t4_views()[first_cid]
            self._t4_renderer = Sapien3Renderer(
                self.env.scene,
                first_cam,
                mode="t4",
                task=self.task,
                name=f"s{self.seed}",
                workdir=os.path.join(self.out, "t4_work"),
                shadows=False,
            )
        self._dump()
        if self.frame_dt > 0.0:
            self._record_frame()

    def _apply_physical_joint_limits(self) -> None:
        """Clamp URDF bounds from embodiment spec and wrap planners with ContinuousCartesianIKWrapper."""
        emb = get_embodiment(self.body_id)
        j_lo = emb.source_metadata.get("joint_lower_rad") or None
        j_hi = emb.source_metadata.get("joint_upper_rad") or None
        for side in ("left", "right"):
            pl = getattr(self.env.robot, f"{side}_planner", None)
            if pl is None or not hasattr(pl, "lower") or not hasattr(pl, "upper"):
                continue
            if isinstance(pl, ContinuousCartesianIKWrapper):
                continue
            lo = np.asarray(pl.lower, dtype=np.float64)
            hi = np.asarray(pl.upper, dtype=np.float64)
            use_lo = j_lo if (j_lo is not None and len(j_lo) == lo.shape[0]) else None
            use_hi = j_hi if (j_hi is not None and len(j_hi) == hi.shape[0]) else None
            if use_lo is not None:
                pl.lower = np.maximum(lo, np.asarray(use_lo, dtype=np.float64))
            if use_hi is not None:
                pl.upper = np.minimum(hi, np.asarray(use_hi, dtype=np.float64))
            if hasattr(pl, "indices") and hasattr(pl, "revolute") and hasattr(pl, "fk"):
                wrapped = ContinuousCartesianIKWrapper(
                    pl,
                    joint_lower=use_lo,
                    joint_upper=use_hi,
                    pos_tol_m=0.008,
                    rot_tol_rad=0.14,
                )
                setattr(self.env.robot, f"{side}_planner", wrapped)

    def _joint_limits_dict(self) -> Dict[str, List[float]]:
        out: Dict[str, List[float]] = {}
        for side in ("left", "right"):
            pl = getattr(self.env.robot, f"{side}_planner", None)
            entity = self.env.robot.left_entity if side == "left" else self.env.robot.right_entity
            if pl is None or not hasattr(pl, "indices"):
                continue
            active = list(entity.get_active_joints())
            for k, idx in enumerate(np.asarray(pl.indices, dtype=int).tolist()):
                if 0 <= idx < len(active):
                    out[f"{side}_{active[idx].name}"] = [float(pl.lower[k]), float(pl.upper[k])]
        return out

    def _select_best_sym_tcp_base(
        self,
        arm: str,
        T_base_tcp: np.ndarray,
        *,
        allow_sym_flip: bool = True,
        allow_single_shot: bool = False,
    ) -> Tuple[np.ndarray, bool, bool, str]:
        """Pick primary or C2 (+Z 180 deg) parallel-jaw pose; reports ``(T, ok, sym_flipped, reason)``."""
        T_prim = np.asarray(T_base_tcp, dtype=np.float64).reshape(4, 4)
        planner = self.env.robot.left_planner if arm == "left" else self.env.robot.right_planner
        entity = self.env.robot.left_entity if arm == "left" else self.env.robot.right_entity
        q_cur = np.asarray(entity.get_qpos(), dtype=np.float64)

        if (not allow_single_shot) and hasattr(planner, "clear_pending_preflight"):
            planner.clear_pending_preflight()

        def _plan(T_tcp: np.ndarray) -> dict:
            T_ee = self._ee_link_pose_world_from_tcp_base(arm, T_tcp)
            pose = self._sapien.Pose(T_ee)
            try:
                return planner.plan_path(
                    q_cur,
                    pose,
                    arms_tag=arm,
                    allow_single_shot_fallback=allow_single_shot,
                    consume_pending_preflight=False,
                    record_pending_preflight=bool(allow_single_shot),
                )
            except TypeError:
                try:
                    return planner.plan_path(
                        q_cur,
                        pose,
                        arms_tag=arm,
                        allow_single_shot_fallback=allow_single_shot,
                    )
                except TypeError:
                    return planner.plan_path(q_cur, pose, arms_tag=arm)

        plan_prim = _plan(T_prim)
        if str(plan_prim.get("status", "")) == "Success":
            return T_prim, True, False, ""
        if allow_sym_flip:
            T_sym = T_prim @ _Z_FLIP_180_4X4
            plan_sym = _plan(T_sym)
            if str(plan_sym.get("status", "")) == "Success":
                return T_sym, True, True, ""
        return T_prim, False, False, str(plan_prim.get("reason") or "ik_failed")

    def _build_t4_views(self) -> Dict[str, Dict[str, Any]]:
        views: Dict[str, Dict[str, Any]] = {}
        for cid, c in self._cam_objs.items():
            K = np.asarray(c.get_intrinsic_matrix(), dtype=np.float64)
            Twc = sapien_model_matrix_to_cv(c.get_model_matrix())
            views[cid] = {
                "name": cid,
                "K": (float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2])),
                "K_mat": K,
                "Twc": Twc,
                "H": int(c.height),
                "W": int(c.width),
                "near": float(getattr(c, "near", 0.01)),
            }
        return views

    def _resolve_model_human_name(self, model_name: str, model_id: Any = None) -> str:
        import re

        name = str(model_name or "").strip()
        if not name:
            return ""
        if model_id is not None:
            desc_path = (
                self.robotwin_root
                / "description"
                / "objects_description"
                / name
                / f"base{model_id}.json"
            )
            if desc_path.is_file():
                try:
                    d = json.loads(desc_path.read_text(encoding="utf-8"))
                    seen = d.get("seen") or []
                    if isinstance(seen, list) and seen:
                        txt = str(seen[0]).strip()
                        if txt:
                            return txt
                except Exception:
                    pass
        cleaned = re.sub(r"^\d+_", "", name).replace("-", " ").replace("_", " ").strip()
        return cleaned or name

    def _resolve_instruction(self) -> str:
        if hasattr(self.env, "get_instruction"):
            try:
                inst = self.env.get_instruction()
                if inst:
                    return str(inst).strip()
            except Exception:
                pass
        inst_path = self.robotwin_root / "description" / "task_instruction" / f"{self.task}.json"
        if inst_path.is_file():
            try:
                data = json.loads(inst_path.read_text(encoding="utf-8"))
                desc = str(data.get("full_description") or "").strip()
                if desc:
                    cleaned = " ".join(desc.replace("<", "").replace(">", "").split())
                    cleaned = cleaned.replace("{a}", "one arm").replace("{b}", "the other arm")
                    if "object A" in cleaned and hasattr(self.env, "selected_modelname_A"):
                        name_a = self._resolve_model_human_name(
                            getattr(self.env, "selected_modelname_A", ""),
                            getattr(self.env, "selected_model_id_A", None),
                        )
                        if name_a:
                            cleaned = cleaned.replace("object A", f"the {name_a}")
                    if "object B" in cleaned and hasattr(self.env, "selected_modelname_B"):
                        name_b = self._resolve_model_human_name(
                            getattr(self.env, "selected_modelname_B", ""),
                            getattr(self.env, "selected_model_id_B", None),
                        )
                        if name_b:
                            cleaned = cleaned.replace("object B", f"the {name_b}")
                    if "specific color" in cleaned and hasattr(self.env, "color_name"):
                        color = str(getattr(self.env, "color_name", "")).strip().lower()
                        if color:
                            cleaned = cleaned.replace("specific color", color)
                    if cleaned:
                        return cleaned
            except Exception:
                pass
        return self.task.replace("_", " ")

    def _record_frame(self) -> None:
        if self.frame_dt <= 0.0 or not self._cam_objs:
            return
        from PIL import Image

        cams = [c for c in self._video_cameras_req if c in self._cam_objs] or list(self._cam_objs)
        imgs: List[np.ndarray] = []
        target_h: Optional[int] = None
        for c in cams:
            rgb, _ = self.image(c)
            if target_h is None:
                target_h = int(rgb.shape[0])
            elif int(rgb.shape[0]) != target_h:
                new_w = max(1, int(round(rgb.shape[1] * (target_h / float(rgb.shape[0])))))
                rgb = np.asarray(Image.fromarray(rgb).resize((new_w, target_h), Image.BILINEAR), dtype=np.uint8)
            imgs.append(rgb)
        if not imgs:
            return
        frames_dir = os.path.join(self.out, "frames")
        os.makedirs(frames_dir, exist_ok=True)
        row = np.concatenate(imgs, axis=1)
        Image.fromarray(row).save(os.path.join(frames_dir, f"{self.n_frames:05d}.jpg"), quality=90)
        with open(os.path.join(frames_dir, "meta.jsonl"), "a", encoding="utf-8") as mf:
            mf.write(
                json.dumps(
                    {"frame": int(self.n_frames), "step": int(self.steps), "sim_t": round(float(self.sim_t), 3)}
                )
                + "\n"
            )
        self.n_frames += 1

    def close(self) -> None:
        if getattr(self, "_t4_renderer", None) is not None:
            try:
                self._t4_renderer.close(force_kill=True)
            except Exception:
                pass
            self._t4_renderer = None
        self._cam_objs.clear()
        self._img_cache.clear()

    def _ensure_render_sync(self) -> None:
        if self._render_synced_step != self.steps:
            if hasattr(self.env, "cameras") and hasattr(self.env.cameras, "update_wrist_camera"):
                lc = self.env.robot.left_camera
                rc = self.env.robot.right_camera
                l_pose = lc.get_entity_pose() if hasattr(lc, "get_entity_pose") else lc.get_pose()
                r_pose = rc.get_entity_pose() if hasattr(rc, "get_entity_pose") else rc.get_pose()
                self.env.cameras.update_wrist_camera(l_pose, r_pose)
            self.env.scene.update_render()
            self._render_synced_step = self.steps

    def _arm_tcp_world_mat(self, arm: str) -> np.ndarray:
        pose7 = self.env.robot.get_left_tcp_pose() if arm == "left" else self.env.robot.get_right_tcp_pose()
        return _pose7_to_mat(pose7)

    def _arm_tcp_base_mat(self, arm: str) -> np.ndarray:
        T_base_end = self._T_base_world @ self._arm_tcp_world_mat(arm)
        T_base_grip = T_base_end.copy()
        T_base_grip[:3, :3] = T_base_end[:3, :3] @ R_END_TO_GRIP
        return T_base_grip

    def _arm_ee_pose7_world_from_tcp_base(self, arm: str, T_base_tcp: np.ndarray) -> np.ndarray:
        """Convert desired robot0_base canonical grip-site TCP pose to RoboTwin take_action world EE pose7."""
        T_base_end = np.asarray(T_base_tcp, dtype=np.float64).reshape(4, 4).copy()
        T_base_end[:3, :3] = T_base_end[:3, :3] @ R_END_TO_GRIP.T
        T_world_tcp = self._T_world_base @ T_base_end
        T_world_ee = T_world_tcp.copy()
        T_world_ee[:3, 3] = T_world_tcp[:3, 3] - T_world_tcp[:3, :3] @ np.array([0.12, 0.0, 0.0], dtype=np.float64)
        return _mat_to_pose7(T_world_ee)

    def _ee_link_pose_world_from_tcp_base(self, arm: str, T_base_tcp: np.ndarray) -> np.ndarray:
        """Invert _trans_endpose(is_endpose=True) from canonical grip-site pose to SAPIEN ee.global_pose 4x4."""
        T_base_end = np.asarray(T_base_tcp, dtype=np.float64).reshape(4, 4).copy()
        T_base_end[:3, :3] = T_base_end[:3, :3] @ R_END_TO_GRIP.T
        T_world_tcp = self._T_world_base @ T_base_end
        bias = float(self.env.robot.left_gripper_bias if arm == "left" else self.env.robot.right_gripper_bias)
        G = np.asarray(
            self.env.robot.left_global_trans_matrix if arm == "left" else self.env.robot.right_global_trans_matrix,
            dtype=np.float64,
        )
        D = np.asarray(
            self.env.robot.left_delta_matrix if arm == "left" else self.env.robot.right_delta_matrix,
            dtype=np.float64,
        )
        R_end = T_world_tcp[:3, :3]
        p_ee = T_world_tcp[:3, 3] - R_end @ np.array([bias, 0.0, 0.0], dtype=np.float64)
        R_ee = R_end @ D.T @ G.T
        T_ee = np.eye(4, dtype=np.float64)
        T_ee[:3, :3] = R_ee
        T_ee[:3, 3] = p_ee
        return T_ee

    def _gripper_val(self, arm: str) -> float:
        return float(
            self.env.robot.get_left_gripper_val() if arm == "left" else self.env.robot.get_right_gripper_val()
        )

    def joints(self) -> Dict[str, float]:
        out: Dict[str, float] = {}
        for side, entity in (("left", self.env.robot.left_entity), ("right", self.env.robot.right_entity)):
            q = np.asarray(entity.get_qpos(), dtype=np.float64)
            for j, val in zip(entity.get_active_joints(), q.tolist()):
                out[f"{side}_{j.name}"] = float(val)
        return out

    def _measured_gripper_width(self, arm: str) -> Tuple[float, List[float]]:
        """Measure physical parallel-jaw opening (meters) from prismatic finger joint qpos."""
        gv = self._gripper_val(arm)
        try:
            robot = self.env.robot
            entity = robot.left_entity if arm == "left" else robot.right_entity
            active_joints = list(entity.get_active_joints())
            q = np.asarray(entity.get_qpos(), dtype=np.float64).reshape(-1)
            q_by_name = {j.name: float(q[idx]) for idx, j in enumerate(active_joints) if idx < len(q)}

            target_names: List[str] = []
            raw_grp = getattr(robot, "left_gripper" if arm == "left" else "right_gripper", None)
            if raw_grp:
                for item in raw_grp:
                    j_obj = item[0] if isinstance(item, (list, tuple)) else item
                    nm = getattr(j_obj, "name", None)
                    if nm and nm in q_by_name and nm not in target_names:
                        target_names.append(str(nm))
            if len(target_names) < 2:
                for j in active_joints:
                    nm = str(getattr(j, "name", ""))
                    jtype = str(getattr(j, "type", "")).lower()
                    if (nm.endswith("joint7") or nm.endswith("joint8")) and "fixed" not in jtype:
                        if nm not in target_names:
                            target_names.append(nm)
            if len(target_names) >= 2:
                q0 = max(0.0, float(q_by_name[target_names[0]]))
                q1 = max(0.0, float(q_by_name[target_names[1]]))
                width_m = float(max(0.0, min(0.095, q0 + q1)))
                return width_m, [round(q0, 5), round(-q1, 5)]
        except Exception:
            pass
        width_m = float(max(0.0, min(0.090, gv * 0.090)))
        return width_m, [round(0.5 * width_m, 5), round(-0.5 * width_m, 5)]

    def _arm_state_dict(self, arm: str) -> dict:
        gv = self._gripper_val(arm)
        width_m, finger_qpos = self._measured_gripper_width(arm)
        return {
            "tcp_root": self._arm_tcp_base_mat(arm).tolist(),
            "ee_pose_world": np.asarray(
                self.env.robot.get_left_ee_pose() if arm == "left" else self.env.robot.get_right_ee_pose(),
                dtype=np.float64,
            ).tolist(),
            "gripper_val": round(gv, 4),
            "gripper_closed_cmd": bool(gv <= 0.5),
            "gripper_width_m": round(width_m, 4),
            "finger_qpos": finger_qpos,
        }

    def identity(self) -> dict:
        return {
            "robotId": "robot-1",
            "embodiment": self.body_id,
            "body": self.body_id,
            "benchmark": "robotwin",
            "suite": "robotwin",
            "task": self.task,
            "seed": self.seed,
            "requested_seed": self.requested_seed,
            "actual_seed": self.actual_seed,
            "reset_retries": self.reset_retries,
            "episode": self.episode,
            "lang": self.instruction,
            "cameras": list(self.cameras),
            "arms": ["left", "right"],
            "base": {
                "footprint": [0.70, 0.70],
                "centre": [0.0, 0.0],
                "pivot": [0.0, 0.0],
                "height": 0.75,
                "groundClearance": 0.0,
                "fixedRoot": True,
                "fixedHeading": True,
            },
            "controller_mode": "trajectory",
            "renderer": self._renderer_name,
        }

    def proprioception(self) -> dict:
        left_s = self._arm_state_dict("left")
        right_s = self._arm_state_dict("right")
        return {
            "stamp": float(self.sim_t),
            "episode": self.episode,
            "controller_mode": "trajectory",
            "joints": self.joints(),
            "arms": {"left": left_s, "right": right_s},
            "gripper": {
                "state": "open" if left_s["gripper_val"] > 0.5 else "closed",
                "val": left_s["gripper_val"],
                "fingerQpos": left_s["finger_qpos"],
            },
            "grippers": {
                "left": {
                    "state": "open" if left_s["gripper_val"] > 0.5 else "closed",
                    "val": left_s["gripper_val"],
                    "fingerQpos": left_s["finger_qpos"],
                },
                "right": {
                    "state": "open" if right_s["gripper_val"] > 0.5 else "closed",
                    "val": right_s["gripper_val"],
                    "fingerQpos": right_s["finger_qpos"],
                },
            },
            "tcp": np.round(np.asarray(left_s["tcp_root"]), 6).tolist(),
            "last_plan_status": {s: dict(v) for s, v in self._last_plan_status.items()},
        }

    def _cam_meta(self, name: str) -> dict:
        self._ensure_render_sync()
        c = self._cam_objs[name]
        T_world_cam_cv = sapien_model_matrix_to_cv(c.get_model_matrix())
        T_base_cam = self._T_base_world @ T_world_cam_cv
        K = np.asarray(c.get_intrinsic_matrix(), dtype=np.float64)
        w, h = int(c.width), int(c.height)
        fovy_deg = float(math.degrees(float(c.fovy)))
        return {
            "T_base_cam": T_base_cam.tolist(),
            "T_world_cam_cv": T_world_cam_cv.tolist(),
            "pose": opencv_T_to_steward_pose(T_base_cam),
            "width": w,
            "height": h,
            "fovy": fovy_deg,
            "fx": float(K[0, 0]),
            "fy": float(K[1, 1]),
            "cx": float(K[0, 2]),
            "cy": float(K[1, 2]),
            "near_m": float(getattr(c, "near", 0.10)),
        }

    def kinematics(self) -> dict:
        metas = {name: self._cam_meta(name) for name in self.cameras}
        ref = next(iter(self.cameras))
        T_ref_inv = np.linalg.inv(np.asarray(metas[ref]["T_base_cam"], dtype=np.float64))
        return {
            "stamp": float(self.sim_t),
            "reference_camera": ref,
            "calibration_source": "sapien_camera_intrinsics",
            "camera_axes": "opencv_x_right_y_down_z_forward",
            "joint_encoders": self.joints(),
            "initial_joints": self.joints(),
            "joint_limits": self._joint_limits_dict(),
            "views": {
                name: {
                    "camera_to_reference": np.round(
                        T_ref_inv @ np.asarray(m["T_base_cam"], dtype=np.float64), 12
                    ).tolist(),
                    "camera_to_base": np.round(np.asarray(m["T_base_cam"], dtype=np.float64), 12).tolist(),
                    "pose": m["pose"],
                    "fovy": m["fovy"],
                    "width": m["width"],
                    "height": m["height"],
                    "fx": m["fx"],
                    "fy": m["fy"],
                    "cx": m["cx"],
                    "cy": m["cy"],
                }
                for name, m in metas.items()
            },
        }

    def sensors(self) -> dict:
        frame = self.proprioception()
        metas = {name: self._cam_meta(name) for name in self.cameras}
        frame["cameras"] = [
            {"id": c, "intrinsics": {"width": m["width"], "height": m["height"], "fovy": m["fovy"]}}
            for c, m in metas.items()
        ]
        frame["imaging"] = "rgbd"
        frame["masks"] = False
        return frame

    def telemetry(self, _body: Any) -> None:
        self.telemetry_frames += 1

    def image(self, cam: str) -> Tuple[np.ndarray, np.ndarray]:
        if cam not in self._cam_objs:
            raise KeyError(f"no camera {cam!r}; active cameras: {list(self._cam_objs)}")
        cached = self._img_cache.get(cam)
        if cached is not None and cached[0] == self.steps:
            return cached[1].copy(), cached[2].copy()

        self._ensure_render_sync()
        if self._t4_renderer is not None:
            views = self._build_t4_views()
            res = self._t4_renderer.render_views(views)
            for cid, pair in res.items():
                rgb_c = np.ascontiguousarray(pair[0], dtype=np.uint8)
                d_c = np.asarray(pair[1], dtype=np.float64)
                d_c = np.where(np.isfinite(d_c) & (d_c > 0.0), d_c, 0.0)
                self._img_cache[cid] = (self.steps, rgb_c, d_c)
            rgb_out, d_out = self._img_cache[cam][1], self._img_cache[cam][2]
            return rgb_out.copy(), d_out.copy()

        cam_obj = self._cam_objs[cam]
        cam_obj.take_picture()
        rgba = np.asarray(cam_obj.get_picture("Color"), dtype=np.float32)
        rgb = np.ascontiguousarray(np.clip(rgba[..., :3] * 255.0, 0.0, 255.0).astype(np.uint8))
        depth_m = extract_sapien_depth_m(cam_obj.get_picture("Position"))
        self._img_cache[cam] = (self.steps, rgb, depth_m)
        return rgb.copy(), depth_m.copy()

    def rgbd(self, cam: Optional[str]) -> bytes:
        cam = cam or next(iter(self.cameras))
        rgb, metres = self.image(cam)
        mm = np.rint(metres * 1000.0)
        depth_mm = np.where((mm > 0) & (mm <= 65535), mm, 0).astype(np.uint16)
        meta = self._cam_meta(cam)
        header = self.sensors()
        header.pop("imaging", None)
        buf = io.BytesIO()
        np.savez_compressed(
            buf,
            camera=np.array(cam),
            rgb=rgb,
            depth=depth_mm,
            fovy=np.float32(meta["fovy"]),
            header=np.array(json.dumps(header)),
        )
        return buf.getvalue()

    def camera_png(self, cam: Optional[str], width: Any = None, height: Any = None) -> bytes:
        from PIL import Image

        rgb, _ = self.image(cam or next(iter(self.cameras)))
        img = Image.fromarray(rgb)
        w = int(width or img.size[0])
        h = int(height or img.size[1])
        if img.size != (w, h):
            img = img.resize((w, h))
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        return buf.getvalue()

    def command(self, cmd: dict) -> dict:
        allowed = {"tcp", "gripper", "arm", "arms", "allow_sym_flip"}
        unknown = sorted(set(cmd) - allowed)
        if unknown:
            raise Unsupported(f"unsupported RoboTwin EE command keys: {unknown}")

        if "arms" in cmd and isinstance(cmd["arms"], dict):
            for side in ("left", "right"):
                sub = cmd["arms"].get(side)
                if isinstance(sub, dict):
                    if "tcp" in sub:
                        T = np.asarray(sub["tcp"], dtype=np.float64).reshape(4, 4)
                        if not np.all(np.isfinite(T)):
                            raise Unsupported(f"arms.{side}.tcp: non-finite pose")
                        self._pending_arms[side]["tcp"] = T
                    if "allow_sym_flip" in sub and sub["allow_sym_flip"] is not None:
                        self._pending_arms[side]["allow_sym_flip"] = bool(sub["allow_sym_flip"])
                    if "gripper" in sub:
                        gv = _gripper_cmd_to_val(sub["gripper"], self._gripper_val(side))
                        self._pending_arms[side]["gripper"] = gv
                    self._dirty_cmd = True
        else:
            side = str(cmd.get("arm", "left")).strip().lower()
            if side not in ("left", "right"):
                raise Unsupported(f"arm must be 'left' or 'right', got {side!r}")
            if "tcp" in cmd:
                T = np.asarray(cmd["tcp"], dtype=np.float64).reshape(4, 4)
                if not np.all(np.isfinite(T)):
                    raise Unsupported("tcp: non-finite pose")
                self._pending_arms[side]["tcp"] = T
                self._dirty_cmd = True
            if "allow_sym_flip" in cmd and cmd["allow_sym_flip"] is not None:
                self._pending_arms[side]["allow_sym_flip"] = bool(cmd["allow_sym_flip"])
            if "gripper" in cmd:
                g_in = cmd["gripper"]
                if isinstance(g_in, dict):
                    for s in ("left", "right"):
                        if s in g_in:
                            self._pending_arms[s]["gripper"] = _gripper_cmd_to_val(g_in[s], self._gripper_val(s))
                else:
                    gv = _gripper_cmd_to_val(g_in, self._gripper_val(side))
                    self._pending_arms[side]["gripper"] = gv
                self._dirty_cmd = True
        return {"ok": True, "t": float(self.sim_t)}

    def wait_until(self, _until: Any, seconds: float, _wall_timeout: float) -> float:
        if self.steps >= self.max_steps or self.success_step is not None:
            self._dump()
            raise EpisodeOver(
                f"episode over at step {self.steps} (horizon {self.max_steps}, "
                f"success {self.success_step is not None})"
            )

        if self._dirty_cmd:
            cmd_sides = [s for s in ("left", "right") if "tcp" in self._pending_arms[s]]
            for s in ("left", "right"):
                if s not in cmd_sides:
                    self._last_plan_status[s] = {"status": "Idle", "sym_flipped": False, "reason": ""}

            chosen_tcp: Dict[str, np.ndarray] = {}
            any_fail = False
            for side in cmd_sides:
                pend_g = self._pending_arms[side].get("gripper")
                is_open = (float(pend_g) > 0.5) if pend_g is not None else (self._gripper_val(side) > 0.5)
                explicit_flip = self._pending_arms[side].get("allow_sym_flip")
                allow_flip = bool(explicit_flip) if explicit_flip is not None else bool(is_open and len(cmd_sides) == 1)
                allow_ss = bool(is_open and len(cmd_sides) == 1)
                T_ch, ok, sym_fl, rsn = self._select_best_sym_tcp_base(
                    side,
                    self._pending_arms[side]["tcp"],
                    allow_sym_flip=allow_flip,
                    allow_single_shot=allow_ss,
                )
                chosen_tcp[side] = T_ch
                self._last_plan_status[side] = {
                    "status": "Success" if ok else "Fail",
                    "sym_flipped": bool(sym_fl),
                    "reason": str(rsn),
                }
                if not ok:
                    any_fail = True

            # Atomic fail-safe: abort entire take_action if any commanded arm fails IK.
            if any_fail:
                for s in ("left", "right"):
                    pl_s = getattr(self.env.robot, f"{s}_planner", None)
                    if pl_s is not None and hasattr(pl_s, "clear_pending_preflight"):
                        pl_s.clear_pending_preflight()
                self._pending_arms["left"].clear()
                self._pending_arms["right"].clear()
                self._dirty_cmd = False
                self._dump()
                return float(self.sim_t)

            left_ee = (
                self._arm_ee_pose7_world_from_tcp_base("left", chosen_tcp["left"])
                if "left" in chosen_tcp
                else np.asarray(self.env.robot.get_left_ee_pose(), dtype=np.float64)
            )
            right_ee = (
                self._arm_ee_pose7_world_from_tcp_base("right", chosen_tcp["right"])
                if "right" in chosen_tcp
                else np.asarray(self.env.robot.get_right_ee_pose(), dtype=np.float64)
            )
            left_g = self._pending_arms["left"].get("gripper")
            if left_g is None:
                left_g = self._last_gripper_cmd["left"]
            if left_g is None:
                left_g = self._gripper_val("left")
            right_g = self._pending_arms["right"].get("gripper")
            if right_g is None:
                right_g = self._last_gripper_cmd["right"]
            if right_g is None:
                right_g = self._gripper_val("right")
            action = np.concatenate([left_ee, [float(left_g)], right_ee, [float(right_g)]])
            cmd_grip_sides = [
                (s, float(self._pending_arms[s]["gripper"]))
                for s in ("left", "right")
                if "gripper" in self._pending_arms[s]
            ]
            self.env.take_action(action, action_type="ee")
            for s, g_tgt in cmd_grip_sides:
                self._last_gripper_cmd[s] = g_tgt
            self._pending_arms["left"].clear()
            self._pending_arms["right"].clear()
            n_settle = max(self.settle_steps, 40) if cmd_grip_sides else self.settle_steps
            for _ in range(n_settle):
                for s, g_tgt in cmd_grip_sides:
                    self.env.robot.set_gripper(g_tgt, s)
                self.env.scene.step()
            self._dirty_cmd = False
            self.steps += 1
            self.sim_t += float(max(seconds, self.dt))
            self._img_cache.clear()
            self._render_synced_step = -1
            if self.frame_dt > 0.0:
                self._record_frame()
            self._score()
        else:
            n_sub = max(1, int(round(float(seconds) / max(self.dt, 1e-3))))
            for _ in range(n_sub * 10):
                for s in ("left", "right"):
                    g_last = self._last_gripper_cmd.get(s)
                    if g_last is not None:
                        self.env.robot.set_gripper(float(g_last), s)
                self.env.scene.step()
            self.sim_t += float(seconds)
            self._img_cache.clear()
            self._render_synced_step = -1
            self._score()

        self._dump()
        return float(self.sim_t)

    def _score(self) -> None:
        ok = False
        try:
            ok = bool(self.env.check_success())
        except Exception:
            ok = False
        if ok and self.success_step is None:
            self.success_step = self.steps
        if ok != self.success_now:
            self.success_now = ok

    def _dump(self) -> None:
        done = bool(self.steps >= self.max_steps or self.success_step is not None)
        rec = {
            "benchmark": "robotwin",
            "suite": "robotwin",
            "task": self.task,
            "seed": self.seed,
            "requested_seed": self.requested_seed,
            "actual_seed": self.actual_seed,
            "reset_retries": self.reset_retries,
            "lang": self.instruction,
            "horizon_steps": self.max_steps,
            "steps": self.steps,
            "sim_t": round(float(self.sim_t), 3),
            "success_now": self.success_now,
            "success": self.success_step is not None,
            "success_step": self.success_step,
            "done": done,
            "telemetry_frames": self.telemetry_frames,
            "body": self.body_id,
            "renderer": self._renderer_name,
            "cameras": list(self.cameras),
        }
        tmp = os.path.join(self.out, "eval.json.tmp")
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(rec, f, indent=1)
        os.replace(tmp, os.path.join(self.out, "eval.json"))

    def check_ik(self, req: dict) -> dict:
        """Check chains of 4x4 TCP poses in ``robot0_base``; returns Steward's list-of-lists-of-dicts format."""
        chains = req.get("chains", [])
        arm = str(req.get("arm", "left")).strip().lower()
        if arm not in ("left", "right"):
            raise Unsupported(f"arm must be 'left' or 'right', got {arm!r}")
        planner = self.env.robot.left_planner if arm == "left" else self.env.robot.right_planner
        entity = self.env.robot.left_entity if arm == "left" else self.env.robot.right_entity
        q_cur = np.asarray(entity.get_qpos(), dtype=np.float64)
        pos_tol = float(req.get("pos_tol", 0.015))
        rot_tol_deg = float(req.get("rot_tol_deg", 8.0))
        skip_sym = bool(req.get("skip_sym_fallback", False)) or (len(chains) > 12)
        stop_first = bool(req.get("stop_on_first_reachable", False))
        raw_stop_after = int(req.get("stop_after_reachable", 0) or 0)
        stop_after = raw_stop_after if raw_stop_after > 0 else (12 if (len(chains) > 16 and not stop_first) else 0)
        raw_allow_ss = req.get("allow_single_shot", None)
        strict_path = bool(req.get("strict_path", False)) or (raw_allow_ss is False)
        eff_pos_tol = float(getattr(planner, "pos_tol_m", pos_tol)) if strict_path else pos_tol
        eff_rot_tol_deg = (
            math.degrees(float(getattr(planner, "rot_tol_rad", math.radians(rot_tol_deg))))
            if strict_path
            else rot_tol_deg
        )
        use_fast_ik = hasattr(planner, "check_pose_ik") and (not strict_path)

        def _unreach_entry() -> Dict[str, Any]:
            return {
                "reachable": False,
                "pos_err_m": 9.999,
                "rot_err_deg": 180.0,
                "manipulability": 0.0,
                "joint_margin": 0.0,
                "posture_cost": 1.0,
                "needs_unwind": False,
            }

        def _eval_one(
            q_seed: np.ndarray,
            T_ee_w: np.ndarray,
            *,
            allow_single_shot: bool = False,
        ) -> Tuple[bool, Optional[np.ndarray]]:
            if use_fast_ik:
                r = planner.check_pose_ik(
                    q_seed,
                    T_ee_w,
                    pos_tol_m=pos_tol,
                    rot_tol_rad=math.radians(rot_tol_deg),
                    allow_single_shot_fallback=allow_single_shot,
                )
                if str(r.get("status", "")) == "Success" and r.get("q_end") is not None:
                    return True, np.asarray(r["q_end"], dtype=np.float64)
                return False, None
            p_kw: Dict[str, Any] = {"arms_tag": arm}
            if strict_path:
                p_kw["allow_single_shot_fallback"] = bool(allow_single_shot)
                p_kw["consume_pending_preflight"] = False
                p_kw["record_pending_preflight"] = False
            try:
                p = planner.plan_path(q_seed, self._sapien.Pose(T_ee_w), **p_kw)
            except TypeError:
                p_kw.pop("consume_pending_preflight", None)
                p_kw.pop("record_pending_preflight", None)
                try:
                    p = planner.plan_path(q_seed, self._sapien.Pose(T_ee_w), **p_kw)
                except TypeError:
                    p = planner.plan_path(q_seed, self._sapien.Pose(T_ee_w), arms_tag=arm)
            if str(p.get("status", "")) == "Success" and p.get("position") is not None and len(p["position"]) > 0:
                return True, np.asarray(p["position"][-1], dtype=np.float64)
            return False, None

        results: List[List[Dict[str, Any]]] = []
        found_reachable = False
        reachable_chains = 0
        for chain in chains:
            if (stop_first and found_reachable) or (stop_after > 0 and reachable_chains >= stop_after):
                results.append([_unreach_entry() for _ in chain])
                continue
            q_seed = q_cur.copy()
            chain_res: List[Dict[str, Any]] = []
            chain_ok = True
            for i_pose, T_raw in enumerate(chain):
                T_b = np.asarray(T_raw, dtype=np.float64).reshape(4, 4)
                T_ee_w = self._ee_link_pose_world_from_tcp_base(arm, T_b)
                allow_ss = (i_pose == 0) if raw_allow_ss is None else bool(raw_allow_ss)
                ok_plan, q_last = _eval_one(q_seed, T_ee_w, allow_single_shot=allow_ss)
                if (not ok_plan) and (not skip_sym):
                    T_sym = T_b @ _Z_FLIP_180_4X4
                    T_ee_sym = self._ee_link_pose_world_from_tcp_base(arm, T_sym)
                    ok_sym, q_sym = _eval_one(q_seed, T_ee_sym, allow_single_shot=allow_ss)
                    if ok_sym:
                        T_ee_w = T_ee_sym
                        ok_plan = True
                        q_last = q_sym
                if ok_plan and q_last is not None:
                    q_sol = q_seed.copy()
                    q_sol[planner.indices] = q_last
                    T_fk = planner.fk(q_sol)
                    pos_err = float(np.linalg.norm(T_fk[:3, 3] - T_ee_w[:3, 3]))
                    rot_err_deg = math.degrees(
                        float(Rotation.from_matrix(T_ee_w[:3, :3].T @ T_fk[:3, :3]).magnitude())
                    )
                    j_margin, p_cost = _compute_joint_metrics(q_last, planner.lower, planner.upper)
                    reachable = bool(pos_err <= eff_pos_tol and rot_err_deg <= eff_rot_tol_deg)
                    chain_res.append(
                        {
                            "reachable": reachable,
                            "pos_err_m": pos_err if math.isfinite(pos_err) else 9.999,
                            "rot_err_deg": rot_err_deg if math.isfinite(rot_err_deg) else 180.0,
                            "manipulability": 0.05 if reachable else 0.0,
                            "joint_margin": round(float(j_margin), 4),
                            "posture_cost": round(float(p_cost), 4),
                            "needs_unwind": False,
                        }
                    )
                    if reachable:
                        q_seed = q_sol
                        continue
                else:
                    chain_res.append(_unreach_entry())
                # Short-circuit: remaining poses in this chain are unreachable.
                chain_ok = False
                for _ in range(i_pose + 1, len(chain)):
                    chain_res.append(_unreach_entry())
                break
            if chain_ok and chain_res:
                found_reachable = True
                reachable_chains += 1
            results.append(chain_res)
        return {"results": results, "arm": arm}


def serve_ee(backend: RoboTwinEEPort, host: str = "127.0.0.1", port: int = 21021, banner: str = "") -> None:
    def wait(_q: dict, b: Optional[dict]) -> dict:
        b = b or {}
        until = float(b["until"]) if "until" in b else None
        return {"t": backend.wait_until(until, float(b.get("seconds", 0.0)), float(b.get("timeoutS", 5.0)))}

    routes = {
        ("GET", "/identity"): lambda _q, _b: backend.identity(),
        ("GET", "/sensors"): lambda _q, _b: backend.sensors(),
        ("GET", "/observe"): lambda _q, _b: backend.sensors(),
        ("GET", "/sensors/proprioception"): lambda _q, _b: backend.proprioception(),
        ("GET", "/sensors/rgbd"): lambda q, _b: (backend.rgbd(q.get("camera")), "application/octet-stream"),
        ("GET", "/camera/rgb"): lambda q, _b: (
            backend.camera_png(q.get("camera"), q.get("width"), q.get("height")),
            "image/png",
        ),
        ("GET", "/sensors/kinematics"): lambda _q, _b: backend.kinematics(),
        ("POST", "/ik"): lambda _q, b: backend.check_ik(b or {}),
        ("POST", "/command"): lambda _q, b: backend.command(b or {}),
        ("POST", "/telemetry"): lambda _q, b: (backend.telemetry(b), {"accepted": True})[1],
        ("POST", "/clock/wait"): wait,
        ("POST", "/clock/release"): lambda _q, _b: {"ok": True},
        ("POST", "/clock/renew"): lambda _q, _b: {"ok": True},
    }

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_args: Any) -> None:
            pass

        def _send(self, status: int, body: bytes, ctype: str) -> None:
            self.send_response(status)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _handle(self, method: str) -> None:
            url = urlparse(self.path)
            q = {k: v[0] for k, v in parse_qs(url.query).items()}
            n = int(self.headers.get("Content-Length") or 0)
            b = json.loads(self.rfile.read(n) or b"null") if n else None
            fn = routes.get((method, url.path))
            if fn is None:
                return self._send(
                    404, json.dumps({"error": f"no route {method} {url.path}"}).encode(), "application/json"
                )
            try:
                out = fn(q, b)
            except Unsupported as exc:
                return self._send(400, json.dumps({"error": str(exc)}).encode(), "application/json")
            except EpisodeOver as exc:
                return self._send(409, json.dumps({"error": str(exc)}).encode(), "application/json")
            except TimeoutError as exc:
                return self._send(504, json.dumps({"error": str(exc)}).encode(), "application/json")
            except KeyError as exc:
                return self._send(404, json.dumps({"error": str(exc)}).encode(), "application/json")
            except Exception as exc:  # noqa: BLE001
                traceback.print_exc(file=sys.stderr)
                return self._send(500, json.dumps({"error": repr(exc)[:500]}).encode(), "application/json")
            if isinstance(out, tuple):
                return self._send(200, out[0], out[1])
            self._send(200, json.dumps(out).encode(), "application/json")

        def do_GET(self) -> None:
            self._handle("GET")

        def do_POST(self) -> None:
            self._handle("POST")

    server = HTTPServer((host, port), Handler)
    print(f"robotwin_ee_port up on {host}:{port} {banner}", flush=True)
    server.serve_forever()


def main() -> None:
    ap = argparse.ArgumentParser(description="Steward RoboTwin 2.0 6-DoF bimanual EE HTTP server")
    ap.add_argument("--task", default="stack_blocks_two")
    ap.add_argument("--variant", "--seed", dest="seed", type=int, default=0)
    ap.add_argument("--max-steps", type=int, default=DEFAULT_MAX_STEPS)
    ap.add_argument("--cameras", default="head_camera,left_camera,right_camera")
    ap.add_argument("--task-config", default="demo_clean")
    ap.add_argument("--frame-dt", type=float, default=0.0)
    ap.add_argument("--renderer", choices=["auto", "t4", "cpu", "native"], default="auto")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=21021)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    cams = [c.strip() for c in str(a.cameras).split(",") if c.strip()]
    bot = RoboTwinEEPort(
        task=a.task,
        seed=a.seed,
        out=a.out,
        max_steps=a.max_steps,
        cameras=cams,
        task_config=a.task_config,
        frame_dt=a.frame_dt,
        renderer=a.renderer,
    )

    def _on_term(_signum: Any, _frame: Any) -> None:
        bot.close()
        sys.exit(0)

    signal.signal(signal.SIGTERM, _on_term)
    signal.signal(signal.SIGINT, _on_term)
    try:
        serve_ee(
            bot,
            a.host,
            a.port,
            banner=f"bench=robotwin task={a.task} seed={a.seed} renderer={bot._renderer_name} cams={list(bot.cameras)}",
        )
    finally:
        bot.close()


if __name__ == "__main__":
    main()
