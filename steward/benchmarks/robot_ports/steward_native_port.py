"""Steward native MuJoCo WorldSim robot port for Route-A (``eval_route_a.py``).

Supports both Steward native embodiments over one HTTP robot-port interface:
  - ``steward-bot``: planar base + lift + reach + wrist_yaw/roll + fingerless ideal-attach gripper
  - ``cobot-magic``: planar base + torso lift + dual 6-DoF Piper arms + visual-only ideal-attach grippers

Valid renderers: ``t4``, ``npu_tex``, ``mujoco`` (``npu_dynamic`` was removed upstream and is rejected).
Always writes ``<out>/eval.json`` atomically so strict readers / ``--resume`` never observe partial JSON.
"""
from __future__ import annotations

import argparse
import io
import json
import math
import os
import sys
import threading
import zipfile
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import parse_qs, urlparse

import numpy as np

_PORT_DIR = Path(__file__).resolve().parent
_STEWARD_DIR = _PORT_DIR.parents[1]
_STEWARD_SRC = _STEWARD_DIR / "src"
_STEWARD_NPU_SRC = _STEWARD_DIR / "npu" / "src"
for _p in (_STEWARD_SRC, _STEWARD_NPU_SRC):
    _ps = str(_p)
    if _p.is_dir() and _ps not in sys.path:
        sys.path.insert(0, _ps)

VALID_RENDERERS = ("t4", "npu_tex", "mujoco")
_STEWARD_BOT_REACH_OFFSET_X = 0.26  # base -> carriage (0.22) + arm -> wrist mount (0.04)
_R_ST_FROM_CV = np.array(
    [[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]],
    dtype=np.float64,
)
_ARM_TO_LINK = {"left": "L_link6", "right": "R_link6", "l": "L_link6", "r": "R_link6"}
_ARM_TO_PIPER = {"left": "L", "right": "R", "l": "L", "r": "R"}


def _atomic_write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".{path.name}.{os.getpid()}.{threading.get_ident()}.tmp"
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)


def _quat_to_mat(q: Any) -> np.ndarray:
    """Convert wxyz quaternion to 3x3 rotation matrix."""
    arr = np.asarray(q, dtype=np.float64).reshape(4)
    n = float(np.linalg.norm(arr))
    if n < 1e-12:
        return np.eye(3, dtype=np.float64)
    w, x, y, z = arr / n
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - w * z), 2.0 * (x * z + w * y)],
            [2.0 * (x * y + w * z), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - w * x)],
            [2.0 * (x * z - w * y), 2.0 * (y * z + w * x), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def _pose_to_mat(pose: dict) -> np.ndarray:
    T = np.eye(4, dtype=np.float64)
    if isinstance(pose, dict):
        if pose.get("q") is not None:
            T[:3, :3] = _quat_to_mat(pose["q"])
        if pose.get("p") is not None:
            T[:3, 3] = np.asarray(pose["p"], dtype=np.float64).reshape(3)
    return T


def _yaw_from_quat(q: Any) -> float:
    arr = np.asarray(q, dtype=np.float64).reshape(4)
    n = float(np.linalg.norm(arr))
    if n < 1e-12:
        return 0.0
    w, x, y, z = arr / n
    return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def _mat_to_wxyz(R: np.ndarray) -> List[float]:
    m = np.asarray(R, dtype=np.float64).reshape(3, 3)
    tr = float(m[0, 0] + m[1, 1] + m[2, 2])
    if tr > 0.0:
        s = math.sqrt(tr + 1.0) * 2.0
        return [0.25 * s, (m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s]
    if m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = math.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2.0
        return [(m[2, 1] - m[1, 2]) / s, 0.25 * s, (m[0, 1] + m[1, 0]) / s, (m[0, 2] + m[2, 0]) / s]
    if m[1, 1] > m[2, 2]:
        s = math.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 2.0
        return [(m[0, 2] - m[2, 0]) / s, (m[0, 1] + m[1, 0]) / s, 0.25 * s, (m[1, 2] + m[2, 1]) / s]
    s = math.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]) * 2.0
    return [(m[1, 0] - m[0, 1]) / s, (m[0, 2] + m[2, 0]) / s, (m[1, 2] + m[2, 1]) / s, 0.25 * s]


def validate_renderer(renderer: str) -> str:
    r = str(renderer or "t4").strip().lower()
    if r not in VALID_RENDERERS:
        raise ValueError(
            f"Unsupported Steward native renderer {renderer!r}; valid options: {list(VALID_RENDERERS)}"
        )
    return r


class EpisodeDoneError(RuntimeError):
    """Raised when /clock/wait is called after success, failure, or horizon exhaustion."""


class StewardNativePort:
    """HTTP-ready adapter exposing Steward's native ``WorldSim`` behind Route-A's robot-port contract."""

    def __init__(
        self,
        *,
        scenario_name: str,
        seed: int = 0,
        max_steps: int = 600,
        renderer: str = "t4",
        out_dir: str | Path,
        data_root: str | Path | None = None,
        sim: Any = None,
        scenario_dict: Optional[dict] = None,
        robot_id: Optional[str] = None,
        embodiment_id: Optional[str] = None,
        frame_dt: float = 0.0,
        img_size: Optional[int] = None,
        control_dt_s: float = 0.05,
        piper_ik: Any = None,
    ) -> None:
        self.renderer = validate_renderer(renderer)
        self.scenario_name = str(scenario_name)
        self.seed = int(seed)
        self.max_steps = int(max_steps)
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.frame_dt = float(frame_dt)
        if img_size is None:
            _env_img = os.environ.get("STEWARD_IMG", "").strip()
            img_size = int(_env_img) if _env_img.isdecimal() and int(_env_img) > 0 else None
        self.img_size = int(img_size) if img_size is not None else None
        self.control_dt_s = float(control_dt_s)
        self.lock = threading.RLock()

        if sim is None or scenario_dict is None:
            os.environ["STEWARD_RENDER_BACKEND"] = self.renderer
            if self.renderer in ("t4", "npu_tex"):
                for _gl_k in ("MUJOCO_GL", "PYOPENGL_PLATFORM"):
                    if not os.environ.get(_gl_k) or os.environ.get(_gl_k) == "osmesa":
                        os.environ.pop(_gl_k, None)
            if self.renderer in ("t4", "npu_tex") and not os.environ.get("NPU_DEVICE"):
                vis = os.environ.get("ASCEND_RT_VISIBLE_DEVICES", "").split(",")[0].strip()
                if vis.isdecimal():
                    os.environ["NPU_DEVICE"] = vis
            from steward.authoring.service import AuthoringService
            from steward.embodiments import scenario_embodiments
            from steward.world.sim import PerceptionConfig, WorldSim

            root = Path(
                data_root
                or os.environ.get("STEWARD_DATA_ROOT")
                or (_STEWARD_DIR / "var" / "steward")
            )
            auth = AuthoringService(root)
            auth.ensure_scenario(self.scenario_name)
            scenario_dict = auth.load_scenario(self.scenario_name)
            embs = scenario_embodiments(scenario_dict)
            robot_id = robot_id or scenario_dict["robots"][0]
            embodiment_id = embodiment_id or embs[robot_id]["id"]
            sim = WorldSim(
                scenario_dict["sceneState"],
                speed=1.0,
                seed=self.seed,
                perception=PerceptionConfig(mode="rgbd", masks=False),
                goal=scenario_dict.get("goal"),
            )
        else:
            robot_id = robot_id or (scenario_dict.get("robots") or ["w:robot-1"])[0]
            embodiment_id = embodiment_id or str(scenario_dict.get("embodiment") or "steward-bot")

        self.sim = sim
        self.scenario = dict(scenario_dict)
        self.robot_id = str(robot_id)
        self.embodiment_id = str(embodiment_id)
        self.is_cobot = self.embodiment_id in ("cobot-magic", "agilex-usd")
        self.episode = f"steward-{self.scenario_name}-s{self.seed}"
        self.instruction = str(self.scenario.get("task") or "").strip()
        self._piper_ik = piper_ik

        self.steps = 0
        self.success = False
        self.success_step: Optional[int] = None
        self.failed = False
        self.last_goal: Optional[dict] = self._safe_goal_progress()
        self._update_goal_flags(self.last_goal)
        self._dump_eval()

    # ------------------------------------------------------------------ helpers
    def _safe_goal_progress(self) -> Optional[dict]:
        fn = getattr(self.sim, "goal_progress", None)
        if not callable(fn):
            return None
        try:
            gp = fn()
            return gp if isinstance(gp, dict) else None
        except Exception:
            return None

    def _update_goal_flags(self, gp: Optional[dict]) -> None:
        if not isinstance(gp, dict):
            return
        self.last_goal = gp
        if gp.get("complete") is True and not self.success:
            self.success = True
            self.success_step = int(self.steps)
        if gp.get("failed") is True:
            self.failed = True

    def _dump_eval(self) -> dict:
        row = {
            "benchmark": "steward",
            "scenario": self.scenario_name,
            "task": self.scenario_name,
            "seed": int(self.seed),
            "requested_seed": int(self.seed),
            "actual_seed": int(self.seed),
            "embodiment": self.embodiment_id,
            "lang": self.instruction,
            "steps": int(self.steps),
            "horizon_steps": int(self.max_steps),
            "success": bool(self.success),
            "success_step": int(self.success_step) if self.success_step is not None else None,
            "failed": bool(self.failed),
            "goal": self.last_goal,
            "renderer": self.renderer,
            "official_comparable": False,
        }
        _atomic_write_json(self.out_dir / "eval.json", row)
        return row

    def _base_pose_world(self) -> np.ndarray:
        fn = getattr(self.sim, "_entity_pose", None)
        if callable(fn):
            return _pose_to_mat(fn(self.robot_id))
        return np.eye(4, dtype=np.float64)

    def _world_to_base_mat(self, T_world: np.ndarray) -> np.ndarray:
        return np.linalg.inv(self._base_pose_world()) @ np.asarray(T_world, dtype=np.float64).reshape(4, 4)

    def _base_odometry(self, prop: dict) -> dict:
        if isinstance(prop.get("odometry"), dict):
            od = prop["odometry"]
            return {
                "x": float(od.get("x", 0.0)),
                "y": float(od.get("y", 0.0)),
                "yaw": float(od.get("yaw", 0.0)),
            }
        T_wb = self._base_pose_world()
        yaw = math.atan2(float(T_wb[1, 0]), float(T_wb[0, 0]))
        return {"x": float(T_wb[0, 3]), "y": float(T_wb[1, 3]), "yaw": float(yaw)}

    def _ensure_piper_ik(self) -> Any:
        if self._piper_ik is None and self.is_cobot:
            from steward.ego.piper_ik import PiperIK

            self._piper_ik = PiperIK(self.sim.template.entity(self.robot_id).to_dict())
        return self._piper_ik

    def _grasp_tcp_in_base(self, gripper_link: Optional[str] = None) -> np.ndarray:
        gp_fn = getattr(self.sim, "grasp_point", None)
        if callable(gp_fn):
            T_wg = _pose_to_mat(gp_fn(self.robot_id, gripper_link))
            return self._world_to_base_mat(T_wg)
        return np.eye(4, dtype=np.float64)

    # ------------------------------------------------------------------ routes
    def identity(self) -> dict:
        return {
            "robotId": self.robot_id,
            "embodiment": self.embodiment_id,
            "benchmark": "steward",
            "episode": self.episode,
            "scenario": self.scenario_name,
        }

    def proprioception(self) -> dict:
        with self.lock:
            raw = dict(self.sim.proprioception(self.robot_id))
            raw.setdefault("episode", self.episode)
            raw["odometry"] = self._base_odometry(raw)
            grips = raw.get("grippers") if isinstance(raw.get("grippers"), dict) else {}
            if self.is_cobot:
                arms_out: Dict[str, dict] = {}
                for side, link in (("left", "L_link6"), ("right", "R_link6")):
                    gd = grips.get(link) or {}
                    T_b = self._grasp_tcp_in_base(link)
                    st_s = gd.get("state")
                    arms_out[side] = {
                        "tcp_root": T_b.tolist(),
                        "gripper_closed_cmd": (st_s == "closed") if st_s in ("open", "closed") else None,
                        "holding": gd.get("holding") if isinstance(gd.get("holding"), bool) else None,
                        "holdingHandle": bool(gd.get("holdingHandle") is True),
                        "gripper_width_m": gd.get("openingM", 0.0),
                    }
                raw["arms"] = arms_out
                raw["tcp"] = arms_out["left"]["tcp_root"]
            else:
                raw["tcp"] = self._grasp_tcp_in_base(None).tolist()
            return raw

    @staticmethod
    def _effective_cam_hw(w: int, h: int, max_side: int) -> Tuple[int, int]:
        wi, hi = max(1, int(w)), max(1, int(h))
        ms = int(max_side)
        if ms > 0 and max(wi, hi) > ms:
            scale = float(ms) / float(max(wi, hi))
            return max(1, int(round(wi * scale))), max(1, int(round(hi * scale)))
        return wi, hi

    def kinematics(self) -> dict:
        with self.lock:
            cams = list(self.sim.robot_cameras(self.robot_id))
            T_wb_inv = np.linalg.inv(self._base_pose_world())
            views: Dict[str, dict] = {}
            cam_mats: Dict[str, np.ndarray] = {}
            max_side = int(self.img_size or 640)
            for c in cams:
                cid = str(c["id"])
                pose_w, _ = self.sim.camera_pose(self.robot_id, cid)
                T_wc_st = _pose_to_mat(pose_w)
                T_bc_cv = T_wb_inv @ T_wc_st
                T_bc_cv[:3, :3] = T_bc_cv[:3, :3] @ _R_ST_FROM_CV
                cam_mats[cid] = T_bc_cv
                intr = c.get("intrinsics") or {}
                eff_w, eff_h = self._effective_cam_hw(int(intr.get("width", 480)), int(intr.get("height", 360)), max_side)
                views[cid] = {
                    "camera_to_base": np.round(T_bc_cv, 12).tolist(),
                    "fovy": float(intr.get("fovy", 60.0)),
                    "width": eff_w,
                    "height": eff_h,
                }
            ref_cam = "wide_camera" if "wide_camera" in cam_mats else (cams[0]["id"] if cams else "head_camera")
            T_ref_inv = np.linalg.inv(cam_mats[ref_cam]) if ref_cam in cam_mats else np.eye(4, dtype=np.float64)
            for cid, v in views.items():
                v["camera_to_reference"] = np.round(T_ref_inv @ cam_mats[cid], 12).tolist()
            return {
                "stamp": float(getattr(self.sim, "time", 0.0)),
                "reference_camera": ref_cam,
                "camera_axes": "opencv_x_right_y_down_z_forward",
                "views": views,
            }

    def rgbd(self, camera: Optional[str] = None) -> bytes:
        with self.lock:
            blob = self.sim.rgbd(self.robot_id, camera)
            try:
                prop = self.proprioception()
                with zipfile.ZipFile(io.BytesIO(blob), "r") as zin:
                    entries = {name: zin.read(name) for name in zin.namelist()}
                hdr: dict = {}
                if "header.npy" in entries:
                    raw_hdr = np.load(io.BytesIO(entries["header.npy"]), allow_pickle=False)
                    hdr = json.loads(str(raw_hdr)) if raw_hdr.size > 0 else {}
                hdr["odometry"] = prop.get("odometry")
                hdr["tcp"] = prop.get("tcp")
                if self.is_cobot and "arms" in prop:
                    hdr["arms"] = prop["arms"]
                max_side = int(self.img_size or 640)
                if "rgb.npy" in entries:
                    rgb_arr = np.load(io.BytesIO(entries["rgb.npy"]), allow_pickle=False)
                    rh, rw = int(rgb_arr.shape[0]), int(rgb_arr.shape[1])
                    eff_w, eff_h = self._effective_cam_hw(rw, rh, max_side)
                    if (eff_w, eff_h) != (rw, rh):
                        from PIL import Image
                        rgb_rs = np.asarray(
                            Image.fromarray(np.asarray(rgb_arr, dtype=np.uint8)).resize(
                                (eff_w, eff_h), Image.Resampling.BILINEAR
                            ),
                            dtype=np.uint8,
                        )
                        buf_rgb = io.BytesIO()
                        np.save(buf_rgb, rgb_rs, allow_pickle=False)
                        entries["rgb.npy"] = buf_rgb.getvalue()
                        if "depth.npy" in entries:
                            dep_arr = np.load(io.BytesIO(entries["depth.npy"]), allow_pickle=False)
                            dep_rs = np.asarray(
                                Image.fromarray(np.asarray(dep_arr, dtype=np.uint16)).resize(
                                    (eff_w, eff_h), Image.Resampling.NEAREST
                                ),
                                dtype=np.uint16,
                            )
                            buf_dep = io.BytesIO()
                            np.save(buf_dep, dep_rs, allow_pickle=False)
                            entries["depth.npy"] = buf_dep.getvalue()
                        if "mask.npy" in entries:
                            msk_arr = np.load(io.BytesIO(entries["mask.npy"]), allow_pickle=False)
                            msk_rs = np.asarray(
                                Image.fromarray(np.asarray(msk_arr, dtype=np.uint8)).resize(
                                    (eff_w, eff_h), Image.Resampling.NEAREST
                                ),
                                dtype=np.uint8,
                            )
                            buf_msk = io.BytesIO()
                            np.save(buf_msk, msk_rs, allow_pickle=False)
                            entries["mask.npy"] = buf_msk.getvalue()
                buf_hdr = io.BytesIO()
                np.save(buf_hdr, np.array(json.dumps(hdr)), allow_pickle=False)
                entries["header.npy"] = buf_hdr.getvalue()
                out_buf = io.BytesIO()
                with zipfile.ZipFile(out_buf, "w", compression=zipfile.ZIP_STORED) as zout:
                    for name, raw in entries.items():
                        zout.writestr(name, raw)
                return out_buf.getvalue()
            except Exception:
                return blob

    def _apply_steward_bot_tcp(self, T_tcp: np.ndarray) -> dict:
        T = np.asarray(T_tcp, dtype=np.float64).reshape(4, 4)
        p = T[:3, 3]
        reach = float(np.clip(p[0] - _STEWARD_BOT_REACH_OFFSET_X, 0.05, 0.70))
        lift = float(np.clip(p[2], 0.0, 1.30))
        out = {"lift": lift, "reach": reach}
        R = T[:3, :3]
        if float(np.linalg.norm(R - np.eye(3))) > 1e-3:
            yaw = math.atan2(float(R[1, 0]), float(R[0, 0]))
            roll = math.atan2(float(R[2, 1]), float(R[2, 2]))
            if abs(yaw) > 1e-3:
                out["wrist_yaw"] = float(np.clip(yaw, -math.pi, math.pi))
            if abs(roll) > 1e-3:
                out["wrist_roll"] = float(np.clip(roll, -3.2, 3.2))
        return out

    def _apply_cobot_tcp(self, side: str, T_tcp: np.ndarray) -> dict:
        ik = self._ensure_piper_ik()
        piper_arm = _ARM_TO_PIPER.get(str(side).strip().lower(), "L")
        T = np.asarray(T_tcp, dtype=np.float64).reshape(4, 4)
        pos = [float(v) for v in T[:3, 3]]
        quat = _mat_to_wxyz(T[:3, :3])
        jnames = list(ik.joint_names(piper_arm))
        raw_j: dict = {}
        try:
            raw_j = dict((self.sim.proprioception(self.robot_id) or {}).get("joints") or {})
        except Exception:
            raw_j = {}
        cur_q = [float(raw_j.get(jn, 0.0)) for jn in jnames]
        cur_lift = float(raw_j.get("lift", 0.30))
        if hasattr(ik, "set_base"):
            try:
                ik.set_base(0.0, 0.0, 0.0)
            except Exception:
                pass
        if hasattr(ik, "solve_body"):
            try:
                lift_sol, q_sol = ik.solve_body(
                    piper_arm,
                    pos,
                    quat,
                    q_init=cur_q,
                    lift_init=cur_lift,
                    lift_prefer=cur_lift,
                )
                out = {"lift": float(lift_sol)}
                out.update({name: float(val) for name, val in zip(jnames, q_sol)})
                return out
            except Exception:
                pass
        sol = ik.solve(piper_arm, pos, quat)
        return {name: float(val) for name, val in zip(jnames, sol)}

    def command(self, body: dict) -> dict:
        with self.lock:
            cmd_in = dict(body or {})
            out_cmd: Dict[str, Any] = {}
            if "base" in cmd_in:
                out_cmd["base"] = [float(v) for v in cmd_in["base"]]
            if "joints" in cmd_in and isinstance(cmd_in["joints"], dict):
                out_cmd.setdefault("joints", {}).update({str(k): float(v) for k, v in cmd_in["joints"].items()})
            if self.is_cobot:
                if isinstance(cmd_in.get("arms"), dict):
                    g_map: Dict[str, str] = {}
                    j_map: Dict[str, float] = out_cmd.setdefault("joints", {})
                    for side, scmd in cmd_in["arms"].items():
                        if not isinstance(scmd, dict):
                            continue
                        link = _ARM_TO_LINK.get(str(side).strip().lower(), str(side))
                        if "gripper" in scmd:
                            g_map[link] = str(scmd["gripper"])
                        if "tcp" in scmd:
                            j_map.update(self._apply_cobot_tcp(side, np.asarray(scmd["tcp"], dtype=np.float64)))
                    if g_map:
                        out_cmd["gripper"] = g_map
                if "tcp" in cmd_in:
                    side = str(cmd_in.get("arm") or "left")
                    out_cmd.setdefault("joints", {}).update(
                        self._apply_cobot_tcp(side, np.asarray(cmd_in["tcp"], dtype=np.float64))
                    )
                if "gripper" in cmd_in:
                    g = cmd_in["gripper"]
                    if isinstance(g, dict):
                        out_cmd["gripper"] = {_ARM_TO_LINK.get(str(k).lower(), str(k)): str(v) for k, v in g.items()}
                    else:
                        side = str(cmd_in.get("arm") or "left")
                        link = _ARM_TO_LINK.get(side.lower(), side)
                        out_cmd["gripper"] = {link: str(g)}
            else:
                if "tcp" in cmd_in:
                    out_cmd.update(self._apply_steward_bot_tcp(np.asarray(cmd_in["tcp"], dtype=np.float64)))
                for jk in ("lift", "reach", "wrist_yaw", "wrist_roll"):
                    if jk in cmd_in:
                        out_cmd[jk] = float(cmd_in[jk])
                if "gripper" in cmd_in:
                    out_cmd["gripper"] = str(cmd_in["gripper"])
            if not out_cmd:
                return {"ok": True, "t": float(getattr(self.sim, "time", 0.0))}
            return self.sim.command(self.robot_id, out_cmd)

    def ik_check(self, body: dict) -> dict:
        chains = (body or {}).get("chains") or []
        arm = str((body or {}).get("arm") or "left")
        results: List[List[dict]] = []
        for ch in chains:
            ch_res: List[dict] = []
            for pose_raw in ch:
                T = np.asarray(pose_raw, dtype=np.float64).reshape(4, 4)
                p = T[:3, 3]
                if self.is_cobot:
                    try:
                        ik = self._ensure_piper_ik()
                        ok = bool(ik.reachable(_ARM_TO_PIPER.get(arm.lower(), "L"), p.tolist(), _mat_to_wxyz(T[:3, :3])))
                    except Exception:
                        ok = False
                else:
                    ok = bool(
                        0.31 <= float(p[0]) <= 0.96
                        and abs(float(p[1])) <= 0.12
                        and 0.0 <= float(p[2]) <= 1.30
                    )
                ch_res.append({"reachable": ok})
            results.append(ch_res)
        return {"results": results}

    def clock_wait(self, body: dict) -> dict:
        with self.lock:
            if self.success or self.failed or self.steps >= self.max_steps:
                raise EpisodeDoneError(
                    f"episode finished (steps={self.steps}/{self.max_steps}, success={self.success}, failed={self.failed})"
                )
            req_s = float((body or {}).get("seconds", self.control_dt_s))
            n_steps = max(1, int(round(req_s / max(1e-6, self.control_dt_s))))
            rem = max(0, self.max_steps - self.steps)
            for _ in range(min(n_steps, rem)):
                if hasattr(self.sim, "step_seconds"):
                    self.sim.step_seconds(self.control_dt_s)
                else:
                    self.sim.step(1)
                self.steps += 1
                self._update_goal_flags(self._safe_goal_progress())
                if self.success or self.failed:
                    break
            self._dump_eval()
            return {"t": float(getattr(self.sim, "time", self.steps * self.control_dt_s)), "steps": int(self.steps)}

    def close(self) -> None:
        fn = getattr(self.sim, "stop", None)
        if callable(fn):
            fn()


def make_http_server(port_obj: StewardNativePort, host: str = "127.0.0.1", port: int = 0) -> HTTPServer:
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args: Any) -> None:
            return

        def _send(self, code: int, payload: Any, ctype: str = "application/json") -> None:
            raw = payload if isinstance(payload, bytes) else json.dumps(payload).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            path = parsed.path
            qs = parse_qs(parsed.query)
            try:
                if path == "/identity":
                    return self._send(200, port_obj.identity())
                if path == "/sensors":
                    p_info = dict(port_obj.proprioception())
                    k_info = port_obj.kinematics()
                    views = k_info.get("views") or {}
                    p_info["cameras"] = [
                        {
                            "id": cid,
                            "intrinsics": {
                                "width": int(v.get("width", 480)),
                                "height": int(v.get("height", 360)),
                                "fovy": float(v.get("fovy", 60.0)),
                            },
                        }
                        for cid, v in views.items()
                    ]
                    p_info["imaging"] = "rgbd"
                    return self._send(200, p_info)
                if path == "/sensors/proprioception":
                    return self._send(200, port_obj.proprioception())
                if path == "/sensors/kinematics":
                    return self._send(200, port_obj.kinematics())
                if path == "/sensors/rgbd":
                    cam = (qs.get("camera") or [None])[0]
                    return self._send(200, port_obj.rgbd(cam), ctype="application/octet-stream")
                if path == "/health":
                    return self._send(200, {"ok": True, "episode": port_obj.episode})
                return self._send(404, {"error": f"unknown route {path}"})
            except Exception as exc:
                return self._send(500, {"error": f"{type(exc).__name__}: {exc}"})

        def do_POST(self) -> None:
            parsed = urlparse(self.path)
            path = parsed.path
            n = int(self.headers.get("Content-Length") or 0)
            body = json.loads(self.rfile.read(n) or b"{}") if n > 0 else {}
            try:
                if path == "/command":
                    return self._send(200, port_obj.command(body))
                if path == "/ik":
                    return self._send(200, port_obj.ik_check(body))
                if path == "/clock/wait":
                    return self._send(200, port_obj.clock_wait(body))
                return self._send(404, {"error": f"unknown route {path}"})
            except EpisodeDoneError as exc:
                return self._send(409, {"error": str(exc)})
            except Exception as exc:
                return self._send(500, {"error": f"{type(exc).__name__}: {exc}"})

    return HTTPServer((host, int(port)), Handler)


def main() -> None:
    ap = argparse.ArgumentParser(description="Steward native WorldSim HTTP robot port")
    ap.add_argument("--scenario", "--task", dest="scenario", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-steps", type=int, default=600)
    ap.add_argument("--renderer", default="t4", choices=VALID_RENDERERS)
    ap.add_argument("--root", default=None)
    ap.add_argument("--port", type=int, default=21100)
    ap.add_argument("--out", required=True)
    ap.add_argument("--frame-dt", type=float, default=0.0)
    ap.add_argument("--img-size", type=int, default=None)
    args = ap.parse_args()

    port_obj = StewardNativePort(
        scenario_name=args.scenario,
        seed=args.seed,
        max_steps=args.max_steps,
        renderer=args.renderer,
        out_dir=args.out,
        data_root=args.root,
        frame_dt=args.frame_dt,
        img_size=args.img_size,
    )
    srv = make_http_server(port_obj, port=args.port)
    print(f"steward_native_port up on 127.0.0.1:{args.port} scenario={args.scenario} body={port_obj.embodiment_id}", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()
        port_obj.close()


if __name__ == "__main__":
    main()
