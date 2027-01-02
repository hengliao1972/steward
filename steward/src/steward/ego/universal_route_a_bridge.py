"""Route-A bridge layer for :class:`steward.ego.universal_runtime.NativeEgoRuntime` / :class:`steward.ego.universal.UniversalEgoRuntime`.

Reuses Steward's existing ``GraspNetRuntime`` skills, ``graspnet_planner``
helpers, ``nav_2d`` occupancy/room memory, and :mod:`steward.ego.vlm_fusion`
without duplicating thousands of lines inside ``universal_runtime.py``.
"""

from __future__ import annotations

import logging
import math
import time
from typing import Any, Optional, Sequence, Tuple

import numpy as np

from steward.ego.graspnet_planner import (
    flange_to_pinch_pose,
    pinch_to_flange_pose,
    rot_diff_deg,
    slerp_rot,
)
from steward.ego.graspnet_runtime import (
    Direct6DoFPort,
    GraspNetRuntime,
    TrackedObj,
    _compute_obj_pca_axes,
    _decode_rgbd_npz,
    _find_free_place_xy,
)
from steward.ego.nav_2d import OccupancyMap2D, RoomMemory3D
from steward.ego.vlm_fusion import (
    VlmFusionClient,
    needs_tier2_grounding,
    render_grasp_candidates_vis,
    vlm_ground_missing_objects,
    vlm_select_grasp_pose,
    vlm_verify_holding,
    vlm_verify_pour,
)

logger = logging.getLogger(__name__)


class _NoOpGraspNetClient:
    """Geometric-only fallback client when no CGN sidecar URL is configured."""

    def propose(self, scene_pts_cv: np.ndarray, obj_pts_cv: np.ndarray | None, T_base_cam_cv: np.ndarray):
        return []


class HoldStateTracker:
    """Unified 3-state hold verification tracker per arm (``holding | unverified | released``)."""

    _UNVERIFIED_SRCS = frozenset({"gap_missing", "state_unknown", "release_unverified"})

    def __init__(self) -> None:
        self.status_by_arm: dict[str | None, str] = {}
        self.close_gap_by_arm: dict[str | None, float | None] = {}
        self.lift_gap_by_arm: dict[str | None, float | None] = {}
        self.held_id_by_arm: dict[str | None, str | None] = {}
        self.last_source_by_arm: dict[str | None, str] = {}

    @staticmethod
    def _extract_finger_gap(grip: dict, *, max_width_m: float, mode: str) -> float:
        raw_q = grip.get("fingerQpos")
        if raw_q is None:
            raw_q = grip.get("finger_qpos")
        if not isinstance(raw_q, (list, tuple)) or len(raw_q) == 0:
            if "gap_m" in grip and grip["gap_m"] is not None:
                try:
                    return float(grip["gap_m"])
                except (TypeError, ValueError):
                    return float("nan")
            return float("nan")
        try:
            vals = [float(v) for v in raw_q]
        except (TypeError, ValueError):
            return float("nan")
        if not all(math.isfinite(v) for v in vals):
            return float("nan")
        if mode == "angular_custom":
            return float("nan")
        if mode == "closing_sum":
            # MetaWorld Sawyer r_close in [0, 0.04], l_close in [-0.03, 0] -> closed when span grows.
            closed_span = sum(abs(v) for v in vals[:2])
            return max(0.0, float(max_width_m) - closed_span)
        if mode == "opening_single":
            return max(0.0, abs(vals[0]) * 2.0)
        return max(0.0, sum(abs(v) for v in vals[:2]))

    @staticmethod
    def _release_widened(ref_gap: float, cur_gap: float, max_width_m: float) -> bool:
        if not (math.isfinite(ref_gap) and math.isfinite(cur_gap)):
            return True
        return cur_gap >= max(ref_gap + 0.008, 0.65 * float(max_width_m))

    def record_close_gap(self, arm: str | None, grip: dict, embodiment: Any) -> float | None:
        max_w = float(getattr(embodiment, "max_width_m", 0.08))
        mode = str(getattr(embodiment, "finger_qpos_mode", "opening_sum"))
        gap = self._extract_finger_gap(grip, max_width_m=max_w, mode=mode)
        val = gap if math.isfinite(gap) else None
        self.close_gap_by_arm[arm] = val
        return val

    def mark_held(self, arm: str | None, tid: str | None, *, source: str = "verified") -> None:
        self.held_id_by_arm[arm] = tid
        self.status_by_arm[arm] = "holding" if tid is not None else "released"
        self.last_source_by_arm[arm] = source

    def verify(
        self,
        arm: str | None,
        grip: dict | None,
        embodiment: Any,
        *,
        target_label: str = "",
        vlm_client: VlmFusionClient | None = None,
        wrist_rgb: np.ndarray | None = None,
        pri_rgb: np.ndarray | None = None,
        wrist_held_points: bool | None = None,
        port_holding_fallback: bool | None = None,
        close_gap_m: float | None = None,
        after_open: bool = False,
    ) -> tuple[bool, str, str]:
        """Return ``(is_holding, status_3state, source)``."""
        g = grip if isinstance(grip, dict) else {}
        st = g.get("state")
        if st is not None:
            st = str(st).strip().lower()
        hold_mode = str(getattr(embodiment, "hold_feedback_mode", "finger_gap")).strip().lower()
        max_w = float(getattr(embodiment, "max_width_m", 0.08))
        gap_mode = str(getattr(embodiment, "finger_qpos_mode", "opening_sum"))
        width_reliable = bool(getattr(embodiment, "width_grasp_check_reliable", True))
        min_hold_gap = float(getattr(embodiment, "min_hold_gap_m", 0.004))
        hold_wide_gap = float(getattr(embodiment, "hold_wide_gap_m", max(0.012, min_hold_gap * 2.0)))
        hold_flush_gap = float(getattr(embodiment, "hold_flush_gap_m", min(0.0025, min_hold_gap * 0.6)))

        def _finish(holding: bool, src: str) -> tuple[bool, str, str]:
            if holding:
                status = "holding"
            elif src in self._UNVERIFIED_SRCS:
                status = "unverified"
            else:
                status = "released"
                if after_open:
                    self.held_id_by_arm[arm] = None
            self.status_by_arm[arm] = status
            self.last_source_by_arm[arm] = src
            return holding, status, src

        if hold_mode == "port_boolean":
            h_b = g.get("holding")
            if h_b is None:
                h_b = port_holding_fallback
            if st not in ("open", "closed") or h_b is None:
                return _finish(False, "state_unknown")
            if st == "open":
                return _finish(False, "release_unverified" if (h_b is True) else "open")
            if h_b is True:
                return _finish(True, "port_holding_handle" if g.get("holdingHandle") else "port_holding")
            return _finish(False, "port_not_holding")

        # Direct boolean from port when reported authoritatively.
        raw_hold_b = g.get("holding")
        gap = self._extract_finger_gap(g, max_width_m=max_w, mode=gap_mode)
        gap_finite = math.isfinite(gap)
        if gap_finite:
            self.lift_gap_by_arm[arm] = gap

        if st == "open":
            if raw_hold_b is True:
                return _finish(False, "release_unverified")
            if after_open and self.status_by_arm.get(arm) == "unverified":
                ref_gap = close_gap_m if close_gap_m is not None else self.close_gap_by_arm.get(arm)
                if ref_gap is not None and gap_finite and not self._release_widened(float(ref_gap), gap, max_w):
                    return _finish(False, "release_unverified")
            return _finish(False, "open")

        if st is None and raw_hold_b is None and not gap_finite:
            return _finish(False, "state_unknown")

        if raw_hold_b is True:
            return _finish(True, "port_holding")

        # Slip check: if jaw collapsed sharply from close_gap -> lift_gap, object slipped out.
        ref_close = close_gap_m if close_gap_m is not None else self.close_gap_by_arm.get(arm)
        if width_reliable and gap_finite and ref_close is not None and math.isfinite(float(ref_close)):
            if float(ref_close) >= hold_wide_gap and gap <= hold_flush_gap:
                return _finish(False, "slip_collapsed")

        if width_reliable and gap_finite:
            if gap >= hold_wide_gap:
                return _finish(True, "gap_wide")
            if gap <= hold_flush_gap:
                return _finish(False, "gap_flush_conflict" if wrist_held_points else "gap_flush")

        # EIH VLM fallback (critical for MetaWorld Sawyer and thin-wall cups/rims).
        if vlm_client is not None and vlm_client.enabled and wrist_rgb is not None:
            verdict = vlm_verify_holding(vlm_client, wrist_rgb, pri_rgb, target_label or "object")
            if isinstance(verdict, bool):
                return _finish(verdict, "eih_vlm")

        # Wrist-depth fallback for thin-walled objects (e.g. empty cup rim < min_hold_gap_m).
        if wrist_held_points is True and (
            not width_reliable or (gap_finite and gap > hold_flush_gap)
        ):
            return _finish(True, "gap_wrist_depth")

        if width_reliable and gap_finite:
            if gap > min_hold_gap:
                return _finish(True, "gap_above_min")
            return _finish(False, "gap_below_min")

        if raw_hold_b is False:
            return _finish(False, "port_not_holding")
        if port_holding_fallback is True:
            return _finish(True, "arm_holding_check")
        if port_holding_fallback is False and not width_reliable:
            return _finish(False, "gap_missing" if not gap_finite else "arm_not_holding")
        return _finish(False, "gap_missing" if not gap_finite else "state_unknown")


class UniversalLinkAs6DoFPort:
    """Adapter exposing a ``NativeEgoRuntime`` / ``UniversalEgoRuntime`` instance as a ``Direct6DoFPort``.

    Every motion tick routes through ``rt._step_clock`` and ``rt._send_cmd`` so
    per-skill budgets, aborts, episode-end checks, and step counters remain unified.
    """

    def __init__(self, rt: Any):
        self._rt = rt
        self.base_url: str = str(getattr(getattr(rt, "link", None), "url", "") or "").rstrip("/")
        self.timeout_s: float = 180.0
        self.active_arm: str | None = getattr(rt, "active_arm", None) if getattr(rt, "is_dual_arm", False) else None
        self.step_dt_s: float = 0.05
        self.orientation_controllable: bool = True
        self.finger_qpos_mode: str = "opening_sum"
        self.max_width_m: float = 0.08
        self.min_hold_gap_m: float = 0.004
        self.hold_feedback_mode: str = "finger_gap"
        self._trajectory_mode: bool = False
        self.last_move_info: dict[str, Any] | None = None

    def _get(self, path: str, *, timeout: float | None = None) -> bytes:
        import urllib.request

        if not self.base_url:
            raise RuntimeError("DirectRobotLink url unavailable on UniversalLinkAs6DoFPort")
        with urllib.request.urlopen(f"{self.base_url}{path}", timeout=timeout or self.timeout_s) as r:
            return r.read()

    def _post(self, path: str, payload: dict, *, timeout: float | None = None) -> dict:
        import json
        import urllib.request

        if not self.base_url:
            raise RuntimeError("DirectRobotLink url unavailable on UniversalLinkAs6DoFPort")
        data = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            f"{self.base_url}{path}",
            data=data,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=timeout or self.timeout_s) as r:
            return json.loads(r.read().decode("utf-8"))

    def _spec(self):
        return self._rt._resolve_graspnet_embodiment()

    def identity(self) -> dict:
        if isinstance(getattr(self._rt, "_identity", None), dict):
            return dict(self._rt._identity)
        if callable(getattr(self._rt.link, "identity", None)):
            return dict(self._rt.link.identity())
        return {"embodiment": str(getattr(self._rt, "body", ""))}

    def proprioception(self) -> dict:
        return dict(self._rt._read_proprio())

    def _camera_to_base(self, camera: str, joints: dict | None) -> np.ndarray:
        from steward.math3d import matrix_from_quat

        pose = self._rt._camera_pose(camera, joints=joints, odometry={"x": 0., "y": 0., "yaw": 0.})
        # Steward sensors use forward/left/up. Depth rays use OpenCV right/down/forward.
        R = matrix_from_quat(pose["q"])
        T = np.eye(4)
        T[:3, :3] = np.column_stack((-R[:, 1], -R[:, 2], R[:, 0]))
        T[:3, 3] = pose["p"]
        return T

    def kinematics(self) -> dict:
        kin = None
        if callable(getattr(self._rt.link, "kinematics", None)):
            try:
                kin = self._rt.link.kinematics()
            except Exception:
                pass
        if isinstance(kin, dict) and isinstance(kin.get("views"), dict):
            views = dict(kin["views"])
            ref = kin.get("reference_camera")
            base_ref = None
            for cid, view in views.items():
                if "camera_to_base" in view or not ref or "camera_to_reference" not in view:
                    continue
                if base_ref is None:
                    base_ref = self._camera_to_base(ref, kin.get("joint_encoders"))
                T = base_ref @ np.asarray(view["camera_to_reference"], dtype=float)
                views[cid] = {**view, "camera_to_base": T.tolist()}
            return {**kin, "views": views}

        # Links without a rig packet can still supply individual RGB-D samples.
        views = {}
        for cid, rgbd in (getattr(self._rt, "_last_rgbd", None) or {}).items():
            hdr = rgbd.get("header") or {}
            T = self._camera_to_base(cid, hdr.get("joints"))
            views[cid] = {"camera_to_base": T.tolist(), "fovy": float(rgbd.get("fovy") or 45.)}
        return {"views": views}

    def rgbd(self, camera: str = "agentview") -> dict:
        rt = self._rt
        if callable(getattr(rt.link, "rgbd", None)):
            raw = rt.link.rgbd(camera)
            decoded: dict | None = None
            if isinstance(raw, (bytes, bytearray)):
                try:
                    decoded = _decode_rgbd_npz(bytes(raw))
                except Exception:
                    from steward.ego.rgbd_stream import decode_rgbd

                    hdr, rgb, depth = decode_rgbd(bytes(raw))
                    decoded = {
                        "rgb": np.asarray(rgb, dtype=np.uint8),
                        "depth": np.asarray(depth, dtype=np.float64),
                        "fovy": float((hdr or {}).get("fovy") or 45.0),
                        "header": dict(hdr or {}),
                    }
            elif isinstance(raw, dict):
                decoded = {
                    "rgb": np.asarray(raw["rgb"], dtype=np.uint8),
                    "depth": np.asarray(raw["depth"], dtype=np.float64),
                    "fovy": float(raw.get("fovy") or 45.0),
                    "header": dict(raw.get("header") or {}),
                }
            if decoded is not None:
                cache = getattr(rt, "_last_rgbd", None)
                if isinstance(cache, dict):
                    cache[camera] = decoded
                return decoded
        if camera in (getattr(rt, "_last_rgbd", None) or {}):
            cached = rt._last_rgbd[camera]
            rgb = cached.get("rgb")
            depth = cached.get("depth")
            if rgb is not None and depth is not None:
                return {
                    "rgb": np.asarray(rgb, dtype=np.uint8),
                    "depth": np.asarray(depth, dtype=np.float64),
                    "fovy": float(cached.get("fovy") or 45.0),
                    "header": dict(cached.get("header") or {}),
                }
        raise KeyError(f"camera {camera!r} unavailable on NativeEgoRuntime link")

    def command(self, cmd: dict) -> dict | None:
        if not isinstance(cmd, dict):
            return None
        rt = self._rt
        if getattr(rt, "_dual_arm_cmd_mode", "") == "joints_map":
            out_j: dict[str, Any] = {}
            if "arms" in cmd and isinstance(cmd["arms"], dict):
                j_merged: dict[str, float] = {}
                g_merged: dict[str, str] = {}
                for side, sub in cmd["arms"].items():
                    if not isinstance(sub, dict):
                        continue
                    if "tcp" in sub and sub["tcp"] is not None:
                        q_d, _, _, _ = rt._solve_dual_arm_6dof_ik(side, np.asarray(sub["tcp"], dtype=np.float64))
                        j_merged.update(q_d)
                    if "gripper" in sub and sub["gripper"] is not None:
                        g_merged[side] = str(sub["gripper"])
                if j_merged:
                    out_j["joints"] = j_merged
                if g_merged:
                    out_j["gripper"] = g_merged
            else:
                eff_arm = self.active_arm if getattr(rt, "is_dual_arm", False) else None
                if "tcp" in cmd and cmd["tcp"] is not None and eff_arm is not None:
                    q_d, _, _, _ = rt._solve_dual_arm_6dof_ik(eff_arm, np.asarray(cmd["tcp"], dtype=np.float64))
                    if q_d:
                        out_j["joints"] = q_d
                if "gripper" in cmd and cmd["gripper"] is not None:
                    g_val = cmd["gripper"]
                    out_j["gripper"] = g_val if isinstance(g_val, dict) else ({eff_arm: str(g_val)} if eff_arm else str(g_val))
                if "base" in cmd and cmd["base"] is not None:
                    out_j["base"] = [float(v) for v in cmd["base"]]
                if "joints" in cmd and isinstance(cmd["joints"], dict):
                    out_j["joints"] = cmd["joints"]
            if not out_j:
                return None
            res_j = rt._send_cmd(out_j)
            return res_j if isinstance(res_j, dict) else None
        # Raw passthrough matching Direct6DoFPort.command (no double frame conversion).
        payload = dict(cmd)
        if self.active_arm and "arm" not in payload and "arms" not in payload:
            payload["arm"] = self.active_arm
        res = rt._send_cmd(payload)
        return res if isinstance(res, dict) else None

    def step(self, seconds: float | None = None) -> float:
        dt = float(self.step_dt_s if seconds is None else seconds)
        self._rt._step_clock(max(0.01, dt))
        return float(self._rt.stamp)

    def ik_check(self, chains: list, **kwargs) -> dict | None:
        rt = self._rt
        if getattr(rt, "_dual_arm_cmd_mode", "") == "joints_map":
            arm = kwargs.get("arm", self.active_arm if getattr(rt, "is_dual_arm", False) else None)
            ik_fn = rt._make_graspnet_ik_check_fn(self._spec(), arm=arm)
            if ik_fn is None:
                return None
            try:
                return ik_fn(chains, **{k: v for k, v in kwargs.items() if k != "arm"})
            except TypeError:
                return ik_fn(chains)
        if not callable(getattr(rt.link, "ik_check", None)):
            return None
        payload_kw = dict(kwargs)
        if self.active_arm and "arm" not in payload_kw:
            payload_kw["arm"] = self.active_arm
        try:
            return rt.link.ik_check(chains, **payload_kw)
        except Exception:
            return None

    def tcp_pose(self, prop: dict | None = None, *, arm: str | None = None) -> np.ndarray:
        """Match ``Direct6DoFPort.tcp_pose`` without applying double flange<->pinch conversion."""
        p = prop if prop is not None else self.proprioception()
        eff_arm = arm if arm is not None else self.active_arm
        if eff_arm and isinstance(p, dict) and isinstance(p.get("arms"), dict):
            arm_d = p["arms"].get(eff_arm)
            if isinstance(arm_d, dict) and arm_d.get("tcp_root") is not None:
                arr_a = np.asarray(arm_d["tcp_root"], dtype=np.float64)
                if arr_a.shape == (4, 4) and np.all(np.isfinite(arr_a)):
                    return arr_a.copy()
        if isinstance(p, dict):
            raw = p.get("tcp")
            if raw is not None:
                arr = np.asarray(raw, dtype=np.float64)
                if arr.shape == (4, 4) and np.all(np.isfinite(arr)):
                    return arr.copy()
            tib = p.get("tcpInBase")
            if isinstance(tib, dict) and tib.get("p") is not None and tib.get("q") is not None:
                from steward.math3d import matrix_from_quat

                pos = np.asarray(tib["p"], dtype=np.float64).reshape(3)
                quat = np.asarray(tib["q"], dtype=np.float64).reshape(4)
                if np.all(np.isfinite(pos)) and np.all(np.isfinite(quat)):
                    T = np.eye(4, dtype=np.float64)
                    T[:3, :3] = matrix_from_quat(quat)
                    T[:3, 3] = pos
                    return T
        if callable(getattr(self._rt.link, "tcp_pose", None)):
            arr_t = self._rt.link.tcp_pose()
            if arr_t is not None:
                arr_f = np.asarray(arr_t, dtype=np.float64)
                if arr_f.shape == (4, 4) and np.all(np.isfinite(arr_f)):
                    return arr_f.copy()
        return self._rt._current_tcp_pose(p, arm=eff_arm)

    def odometry(self, prop: dict | None = None) -> tuple[float, float, float] | None:
        od = (prop or {}).get("odometry") if isinstance(prop, dict) else None
        if not isinstance(od, dict):
            od = getattr(self._rt, "odometry", None)
        if not isinstance(od, dict) or not all(k in od for k in ("x", "y", "yaw")):
            return None
        return (float(od["x"]), float(od["y"]), float(od["yaw"]))

    def move_base(
        self,
        x: float,
        y: float,
        yaw: float,
        *,
        tol_pos: float = 0.02,
        tol_yaw: float = 0.04,
        max_steps: int = 120,
        dt_s: float = 0.05,
    ) -> bool:
        try:
            return bool(
                Direct6DoFPort.move_base(
                    self, x, y, yaw, tol_pos=tol_pos, tol_yaw=tol_yaw, max_steps=max_steps, dt_s=dt_s  # type: ignore[arg-type]
                )
            )
        except Exception:
            return bool(self._rt._drive_base(float(x), float(y), float(yaw), max_steps=int(max_steps)))

    @staticmethod
    def finger_gap(
        prop: dict, *, mode: str = "opening_sum", max_width_m: float = 0.08, arm: str | None = None
    ) -> float:
        return Direct6DoFPort.finger_gap(prop, mode=mode, max_width_m=max_width_m, arm=arm)

    @staticmethod
    def gripper_state(prop: dict, *, arm: str | None = None) -> str | None:
        return Direct6DoFPort.gripper_state(prop, arm=arm)

    @staticmethod
    def port_holding_bool(prop: dict, *, arm: str | None = None) -> tuple[bool | None, bool]:
        return Direct6DoFPort.port_holding_bool(prop, arm=arm)

    def set_gripper(
        self, action: str, max_settle_steps: int = 12, min_hold_gap_m: float | None = None
    ) -> dict:
        return Direct6DoFPort.set_gripper(
            self, action, max_settle_steps=max_settle_steps, min_hold_gap_m=min_hold_gap_m  # type: ignore[arg-type]
        )

    def move_tcp_6dof(
        self,
        T_goal: np.ndarray,
        *,
        tol_pos: float = 0.012,
        tol_rot_rad: float = 0.10,
        step_m: float = 0.085,
        max_steps_per_wp: int = 18,
        contact_stop_z: float | None = None,
        orientation_controllable: bool | None = None,
    ) -> tuple[bool, bool]:
        return Direct6DoFPort.move_tcp_6dof(
            self,  # type: ignore[arg-type]
            T_goal,
            tol_pos=tol_pos,
            tol_rot_rad=tol_rot_rad,
            step_m=step_m,
            max_steps_per_wp=max_steps_per_wp,
            contact_stop_z=contact_stop_z,
            orientation_controllable=orientation_controllable,
        )

    def move_path_6dof(
        self,
        poses: Sequence[np.ndarray],
        *,
        pass_tol: float = 0.045,
        tol_pos: float = 0.018,
        tol_rot_rad: float = 0.18,
        max_steps: int = 36,
        step_m: float = 0.07,
        orientation_controllable: bool | None = None,
    ) -> bool:
        return Direct6DoFPort.move_path_6dof(
            self,  # type: ignore[arg-type]
            poses,
            pass_tol=pass_tol,
            tol_pos=tol_pos,
            tol_rot_rad=tol_rot_rad,
            max_steps=max_steps,
            step_m=step_m,
            orientation_controllable=orientation_controllable,
        )

    def move_tcp_collision_free(
        self,
        T_goal: np.ndarray,
        obs_pts: np.ndarray | None,
        *,
        horiz_radius_m: float = 0.06,
        z_below_m: float = 0.04,
        z_above_m: float = 0.14,
        z_ceiling_m: float = 0.55,
        prefer_high_transit: bool = False,
        step_m: float = 0.07,
        tol_pos: float = 0.018,
        orientation_controllable: bool | None = None,
    ) -> bool:
        return Direct6DoFPort.move_tcp_collision_free(
            self,  # type: ignore[arg-type]
            T_goal,
            obs_pts,
            horiz_radius_m=horiz_radius_m,
            z_below_m=z_below_m,
            z_above_m=z_above_m,
            z_ceiling_m=z_ceiling_m,
            prefer_high_transit=prefer_high_transit,
            step_m=step_m,
            tol_pos=tol_pos,
            orientation_controllable=orientation_controllable,
        )


class UniversalRouteABridge:
    """Lazy Route-A capability bridge owned by ``NativeEgoRuntime`` / ``UniversalEgoRuntime``."""

    def __init__(self, rt: Any):
        self._rt = rt
        self.vlm_client = VlmFusionClient()
        self.hold_tracker = HoldStateTracker()
        self.occ_map = OccupancyMap2D()
        self.room_mem = RoomMemory3D()
        self._gn_rt: GraspNetRuntime | None = None
        self._gn_port: UniversalLinkAs6DoFPort | None = None
        self._eid_to_int: dict[str, int] = {}
        self._int_to_eid: dict[int, str] = {}
        self._next_int_id: int = 1
        self._has_occ_points: bool = False
        self._gn_owns_perception: bool = False

    def _map_id(self, eid: str) -> int:
        if eid not in self._eid_to_int:
            i = self._next_int_id
            self._next_int_id += 1
            self._eid_to_int[eid] = i
            self._int_to_eid[i] = eid
        return self._eid_to_int[eid]

    def _get_graspnet_rt(self) -> GraspNetRuntime:
        rt = self._rt
        spec = rt._resolve_graspnet_embodiment()
        if self._gn_port is None:
            self._gn_port = UniversalLinkAs6DoFPort(rt)
        if self._gn_rt is None:
            try:
                gn_client = rt._get_graspnet_client() if rt._resolve_graspnet_url() else _NoOpGraspNetClient()
            except Exception:
                gn_client = _NoOpGraspNetClient()
            common_kw = dict(
                enable_dual_view=True,
                som_min_px=384,
                sam_min_px=512,
                vlm_hold_fn=lambda w_rgb, p_rgb, lbl: vlm_verify_holding(self.vlm_client, w_rgb, p_rgb, lbl),
                vlm_pour_fn=lambda bw, aw, bp, ap, hl, dl: vlm_verify_pour(self.vlm_client, bw, aw, bp, ap, hl, dl),
                vlm_grasp_fn=lambda crgb, task, lbl, arm, k: vlm_select_grasp_pose(
                    self.vlm_client, crgb, task, lbl, arm, k
                ),
                task_instruction=str(getattr(rt, "_task_instruction", "") or ""),
            )
            try:
                ident = self._gn_port.identity()
                bench_hint = str(ident.get("benchmark") or ident.get("suite") or "") or None
                self._gn_rt = GraspNetRuntime.from_port_identity(
                    self._gn_port,  # type: ignore[arg-type]
                    rt._sam_client(),
                    gn_client,  # type: ignore[arg-type]
                    benchmark=bench_hint,
                    **common_kw,
                )
            except Exception as exc:
                logger.debug("GraspNetRuntime.from_port_identity failed (%s); using direct init", exc)
                wri_cam = next((c for c in rt._cameras if rt._is_wrist_camera(c)), None)
                self._gn_rt = GraspNetRuntime(
                    self._gn_port,  # type: ignore[arg-type]
                    rt._sam_client(),
                    gn_client,  # type: ignore[arg-type]
                    primary_camera=rt._primary_camera,
                    wrist_camera=wri_cam or "",
                    embodiment=spec,
                    enable_dual_view=bool(wri_cam),
                    som_min_px=384,
                    sam_min_px=512,
                    vlm_hold_fn=common_kw["vlm_hold_fn"],
                    vlm_pour_fn=common_kw["vlm_pour_fn"],
                    vlm_grasp_fn=common_kw["vlm_grasp_fn"],
                    task_instruction=common_kw["task_instruction"],
                )
            sim_sp = getattr(self._gn_rt, "sim_spec", None)
            if sim_sp is not None and getattr(sim_sp, "control_dt_s", None):
                self._gn_port.step_dt_s = float(sim_sp.control_dt_s)
        else:
            self._gn_rt.task_instruction = str(getattr(rt, "_task_instruction", "") or "")
            if not self._gn_owns_perception:
                self._gn_rt.embodiment = spec
            if rt._resolve_graspnet_url() and isinstance(self._gn_rt.graspnet, _NoOpGraspNetClient):
                try:
                    self._gn_rt.graspnet = rt._get_graspnet_client()
                except Exception:
                    pass
        if getattr(rt, "is_dual_arm", False):
            cur_arm = getattr(self._gn_rt, "active_arm", None) or getattr(rt, "active_arm", "left")
            self._gn_rt.active_arm = cur_arm
            self._gn_port.active_arm = cur_arm
        else:
            self._gn_rt.active_arm = None
            self._gn_port.active_arm = None
        return self._gn_rt

    def _infer_affordances(self, gobj: TrackedObj) -> list[str]:
        parts = [str(gobj.label or "").lower()] + [str(k).lower() for k in (gobj.labels or {}).keys()]
        blob = " ".join(parts)
        if any(tok in blob for tok in ("tabletop", "worktop", "table", "counter", "floor", "wall", "desk")):
            return ["support"]
        if any(
            tok in blob
            for tok in (
                "box", "basket", "bin", "drawer", "tray", "bowl", "plate", "coaster",
                "pot", "pan", "sink", "shelf", "rack", "cabinet", "oven", "microwave",
                "toaster", "machine", "mug", "cup",
            )
        ):
            return ["graspable", "support", "container", "pressable"]
        return ["graspable", "pressable"]

    def _sync_gn_objects_to_rt(self, gn_rt: GraspNetRuntime) -> list[dict[str, Any]]:
        """Authoritatively replace ``rt.objects`` from ``gn_rt.objects`` (zero stale ghosts)."""
        from steward.ego.universal_runtime import _TrackedObject

        rt = self._rt
        new_objs: dict[str, Any] = {}
        new_e2i: dict[str, int] = {}
        new_i2e: dict[int, str] = {}
        stamp = float(getattr(rt, "stamp", 0.0))
        with rt._lock:
            for iid, gobj in gn_rt.objects.items():
                eid = f"e:{iid}"
                new_e2i[eid] = int(iid)
                new_i2e[int(iid)] = eid
                c_w = np.asarray(rt._graspnet_base_pos_to_world(gobj.center), dtype=np.float64)
                dz = float(c_w[2] - float(gobj.center[2]))
                pts_b = gobj.pts_base if (gobj.pts_base is not None and len(gobj.pts_base) > 0) else None
                pts_w = (
                    np.asarray(rt._graspnet_base_pts_to_world(pts_b), dtype=np.float64)
                    if (pts_b is not None and hasattr(rt, "_graspnet_base_pts_to_world"))
                    else (pts_b + np.array([0.0, 0.0, dz]) if pts_b is not None else None)
                )
                sz = np.asarray(gobj.size, dtype=np.float64).copy()
                cat = str(gobj.label or "object").strip().lower().replace(" ", "_") or "object"
                lbls = {str(k): float(v) for k, v in (gobj.labels or {cat: float(gobj.score)}).items()}
                prompts_l = list(lbls.keys()) if lbls else [str(gobj.label or "object")]
                top_z_w = float(gobj.top_z) + dz
                bot_z_w = float(gobj.bottom_z) + dz
                new_objs[eid] = _TrackedObject(
                    id=eid,
                    category=cat,
                    categories=lbls,
                    prompts=prompts_l,
                    prompt_scores=lbls,
                    center=c_w,
                    size=sz,
                    yaw=math.radians(float(gobj.axis_yaw_deg)) if gobj.axis_yaw_deg is not None else 0.0,
                    top_z=top_z_w,
                    bottom_z=bot_z_w,
                    interior_z=(bot_z_w + 0.015) if bool(getattr(gobj, "is_hollow", False)) else None,
                    rim_z=top_z_w if bool(getattr(gobj, "is_hollow", False)) else None,
                    color="",
                    affordances=self._infer_affordances(gobj),
                    confidence=float(gobj.score),
                    uncertainty_m=0.01,
                    last_seen=stamp,
                    points=pts_w,
                    camera=gn_rt.primary_camera,
                    label=str(gobj.label or "object"),
                    cam_bboxes={gn_rt.primary_camera: [float(v) for v in gobj.box_xyxy]},
                )
            rt.objects = new_objs
            self._eid_to_int = new_e2i
            self._int_to_eid = new_i2e
            if int(max(new_i2e.keys(), default=0)) + 1 > self._next_int_id:
                self._next_int_id = max(new_i2e.keys()) + 1
            if getattr(gn_rt, "last_som_rgb", None) is not None:
                rt._last_som_rgb = gn_rt.last_som_rgb
            if getattr(gn_rt, "last_rgb", None) is not None and isinstance(getattr(rt, "_last_rgbd", None), dict):
                rt._last_rgbd[gn_rt.primary_camera] = {
                    "rgb": gn_rt.last_rgb,
                    "depth": getattr(gn_rt, "_last_primary_depth", None),
                    "fovy": float(getattr(gn_rt, "last_fovy", 45.0) or 45.0),
                    "header": {},
                }
            summaries = [rt._obj_to_summary(o, stamp) for o in rt.objects.values()]
        return summaries

    def _sync_gn_held_to_rt(self, gn_rt: GraspNetRuntime) -> None:
        rt = self._rt
        with rt._lock:
            if getattr(rt, "is_dual_arm", False):
                arm_held_map = getattr(gn_rt, "_arm_held", None) or {}
                cur_arm = getattr(gn_rt, "active_arm", None)
                for side in ("left", "right"):
                    if side == cur_arm:
                        hid_i = gn_rt.held_id
                    else:
                        hid_i = (arm_held_map.get(side) or {}).get("held_id")
                    he = self._int_to_eid.get(hid_i) if hid_i is not None else None
                    rt._set_arm_held(side, he, None)
                    self.hold_tracker.mark_held(side, he, source="graspnet_rt" if he else "released")
            else:
                hid_i = gn_rt.held_id
                he = self._int_to_eid.get(hid_i) if hid_i is not None else None
                rt._set_arm_held(None, he, None)
                self.hold_tracker.mark_held(None, he, source="graspnet_rt" if he else "released")
                if gn_rt.held_obj_offset_tcp is not None and he is not None:
                    rt._held_obj_offset_tcp = np.asarray(gn_rt.held_obj_offset_tcp, dtype=np.float64).copy()
                elif he is None:
                    rt._held_obj_offset_tcp = None

    def sync_objects_to_graspnet_rt(self, gn_rt: GraspNetRuntime) -> None:
        rt = self._rt
        if self._gn_owns_perception:
            # Preserve gn_rt's authoritative objects, scene clouds, held_pts_tcp, _placed_spots, and _arm_held.
            gn_rt.task_instruction = str(getattr(rt, "_task_instruction", "") or "")
            return
        cloud = rt._live_scene_cloud()
        if cloud is not None:
            pts_cv, pts_base, T_bc = cloud
            gn_rt.scene_pts_cv = pts_cv
            gn_rt.scene_pts_base = pts_base
            gn_rt.pri_scene_pts_base = pts_base
            gn_rt.pri_scene_pts_cv = pts_cv
            gn_rt.T_base_cam_cv = T_bc
        pri_rgbd = (getattr(rt, "_last_rgbd", None) or {}).get(rt._primary_camera)
        if pri_rgbd is not None:
            gn_rt.last_rgb = pri_rgbd.get("rgb")
            gn_rt._last_primary_depth = pri_rgbd.get("depth")
            gn_rt.last_fovy = float(pri_rgbd.get("fovy") or 45.0)
            gn_rt._last_primary_fovy = gn_rt.last_fovy

        new_map: dict[int, TrackedObj] = {}
        h, w = (gn_rt.last_rgb.shape[:2] if gn_rt.last_rgb is not None else (240, 320))
        empty_mask = np.zeros((h, w), dtype=bool)
        with rt._lock:
            objs_snap = list(rt.objects.items())
            held_eid = rt._arm_held(gn_rt.active_arm) if rt.is_dual_arm and gn_rt.active_arm else rt.held_id
        for eid, obj in objs_snap:
            iid = self._map_id(eid)
            c_base = np.asarray(rt._graspnet_world_pos_to_base(obj.center), dtype=np.float64)
            pts_w = obj.points if (obj.points is not None and len(obj.points) > 0) else None
            pts_b = (
                np.asarray(rt._graspnet_world_pts_to_base(pts_w), dtype=np.float64)
                if pts_w is not None
                else np.zeros((0, 3), dtype=np.float64)
            )
            sz = np.asarray(obj.size, dtype=np.float64)
            dz = float(c_base[2] - float(obj.center[2]))
            m_xy, y_deg, elong, s_norm = (
                _compute_obj_pca_axes(pts_b) if pts_b.shape[0] >= 6 else (None, None, 1.0, None)
            )
            new_map[iid] = TrackedObj(
                id=iid,
                label=str(obj.category or "object"),
                score=float(getattr(obj, "confidence", 0.7) or 0.7),
                center=c_base,
                size=sz,
                top_z=float(obj.top_z) + dz,
                bottom_z=float(obj.bottom_z) + dz,
                pts_base=pts_b,
                mask=empty_mask,
                box_xyxy=(0, 0, w - 1, h - 1),
                labels={str(p): 1.0 for p in (obj.prompts or (obj.category,))},
                major_axis_xy=m_xy,
                axis_yaw_deg=y_deg,
                elongation=float(elong),
                surface_normal=s_norm,
            )
        gn_rt.objects = new_map
        if held_eid and held_eid in self._eid_to_int:
            gn_rt.held_id = self._eid_to_int[held_eid]
            gn_rt.held_label = str(rt.objects[held_eid].category) if held_eid in rt.objects else None
            gn_rt.held_status = self.hold_tracker.status_by_arm.get(getattr(gn_rt, "active_arm", None), "holding")
            off = rt._held_obj_offset_tcp_by_arm.get(gn_rt.active_arm) if gn_rt.active_arm else rt._held_obj_offset_tcp
            if off is not None:
                gn_rt.held_obj_offset_tcp = np.asarray(off, dtype=np.float64).copy()
            if held_eid in rt.objects:
                gn_rt.held_size = np.asarray(rt.objects[held_eid].size, dtype=np.float64).copy()
        else:
            gn_rt.held_id = None
            gn_rt.held_status = "released"

    def sync_back_from_graspnet_rt(self, gn_rt: GraspNetRuntime) -> None:
        if self._gn_owns_perception:
            self._sync_gn_objects_to_rt(gn_rt)
            self._sync_gn_held_to_rt(gn_rt)
            return
        rt = self._rt
        with rt._lock:
            for iid, gobj in gn_rt.objects.items():
                eid = self._int_to_eid.get(iid)
                if eid is None or eid not in rt.objects:
                    continue
                obj = rt.objects[eid]
                c_w = np.asarray(rt._graspnet_base_pos_to_world(gobj.center), dtype=np.float64)
                dp = c_w - obj.center
                if float(np.linalg.norm(dp)) > 1e-4:
                    obj.center = c_w
                    obj.top_z += float(dp[2])
                    obj.bottom_z += float(dp[2])
                    if obj.points is not None and len(obj.points) > 0:
                        obj.points = obj.points + dp
            if gn_rt.held_id is not None and gn_rt.held_id in self._int_to_eid:
                he = self._int_to_eid[gn_rt.held_id]
                rt._set_arm_held(getattr(gn_rt, "active_arm", None), he, None)
                self.hold_tracker.mark_held(getattr(gn_rt, "active_arm", None), he, source="graspnet_rt")
                if gn_rt.held_obj_offset_tcp is not None:
                    arm = getattr(gn_rt, "active_arm", None)
                    rt._held_obj_offset_tcp_by_arm[arm] = np.asarray(gn_rt.held_obj_offset_tcp, dtype=np.float64).copy()
                    if arm is None:
                        rt._held_obj_offset_tcp = np.asarray(gn_rt.held_obj_offset_tcp, dtype=np.float64).copy()
            elif gn_rt.held_status == "released":
                arm = getattr(gn_rt, "active_arm", None)
                if arm is None and rt.held_id is not None:
                    rt._set_arm_held(None, None, None)
                    self.hold_tracker.mark_held(None, None, source="released")

    def gn_holding_any(self) -> bool:
        gn_rt = self._gn_rt
        if gn_rt is None or not self._gn_owns_perception:
            return False
        if gn_rt.held_id is not None:
            return True
        for sh in (getattr(gn_rt, "_arm_held", None) or {}).values():
            if isinstance(sh, dict) and sh.get("held_id") is not None:
                return True
        return False

    def observe_6dof(
        self,
        prompts: Sequence[str],
        *,
        instruction: str = "",
        active_recenter: bool = False,
    ) -> dict | None:
        """Delegate open-vocab observation directly to ``GraspNetRuntime.observe`` + Tier-2 VLM."""
        rt = self._rt
        gn_rt = self._get_graspnet_rt()
        if gn_rt.sam_client is None:
            return None
        if instruction:
            gn_rt.task_instruction = str(instruction)
        clean_prompts = [str(p).strip() for p in (prompts or ()) if str(p).strip()]
        if not clean_prompts:
            if getattr(gn_rt, "last_prompts", None):
                clean_prompts = list(gn_rt.last_prompts)
            else:
                try:
                    clean_prompts = list(rt._collect_prompts(None)[0][:20])
                except Exception:
                    clean_prompts = []
        if not clean_prompts:
            return None
        gn_rt.observe(clean_prompts, active_recenter=bool(active_recenter))
        # Automatic Tier-2 VLM 0..1000 grounding + SAM3 refinement (matches eval_route_a.py).
        if self.vlm_client.enabled and gn_rt.last_rgb is not None:
            try:
                img_dim = int(max(gn_rt.last_rgb.shape[:2]))
                if needs_tier2_grounding(clean_prompts, list(gn_rt.objects.values()), img_dim, task_text=instruction):
                    grounded = vlm_ground_missing_objects(
                        self.vlm_client,
                        instruction or ", ".join(clean_prompts),
                        gn_rt.last_rgb,
                        [o.to_summary() for o in gn_rt.objects.values()],
                    )
                    if grounded and callable(getattr(gn_rt, "ground_vlm_targets", None)):
                        gn_rt.ground_vlm_targets(grounded, camera=gn_rt.primary_camera)
            except Exception as exc:
                logger.warning("bridge observe_6dof tier2 grounding failed: %s", exc)
        self._gn_owns_perception = True
        summaries = self._sync_gn_objects_to_rt(gn_rt)
        self._sync_gn_held_to_rt(gn_rt)
        return {
            "t": round(float(getattr(rt, "stamp", 0.0)), 3),
            "visible": list(rt.objects.keys()),
            "objects": summaries,
            "perceptionStatus": "ok",
        }

    def execute_pick_6dof(
        self, job: Any, plan: dict, tid: str, *, arm: str | None = None
    ) -> bool:
        """Delegate 6-DoF pick directly to ``GraspNetRuntime.pick`` when it owns perception."""
        if not self._gn_owns_perception:
            return False
        try:
            gn_rt = self._get_graspnet_rt()
            iid = self._eid_to_int.get(tid)
            if iid is None or iid not in gn_rt.objects:
                job.state = "failed"
                job.message = f"unknown target {tid}"
                job.postcondition = {
                    "held": None,
                    "holding": False,
                    "holding_status": "released",
                    "grasp_mode": "graspnet_6dof",
                }
                return True
            if self._gn_rt is not None and arm is not None and getattr(self._rt, "is_dual_arm", False):
                gn_rt.active_arm = arm
                if self._gn_port is not None:
                    self._gn_port.active_arm = arm
            res = gn_rt.pick(iid, arm=arm)
            self.sync_back_from_graspnet_rt(gn_rt)
            if not isinstance(res, dict):
                return False
            ok = bool(res.get("ok"))
            stats = res.get("stats") if isinstance(res.get("stats"), dict) else {}
            eff_arm = res.get("arm") or arm
            held_eid = self._int_to_eid.get(gn_rt.held_id) if (ok and gn_rt.held_id is not None) else (tid if ok else None)
            job.state = "succeeded" if ok else "failed"
            job.message = str(res.get("message") or ("picked" if ok else "pick failed"))
            job.postcondition = {
                "held": held_eid if ok else None,
                "holding": bool(res.get("holding", ok)),
                "holding_status": str(res.get("held_status") or ("holding" if ok else "released")),
                "hold_source": str(res.get("hold_src") or ("verified" if ok else "none")),
                "grasp_mode": "graspnet_6dof",
                "grasp_source": res.get("source") or stats.get("source"),
                "grasp_stats": stats,
                **({"vlm_grasp_choice": stats["vlm_grasp_choice"]} if stats.get("vlm_grasp_choice") is not None else {}),
                **({"arm": eff_arm} if eff_arm is not None else {}),
            }
            return True
        except Exception as exc:
            if type(exc).__name__ in ("_EpisodeEnded", "_SkillAborted"):
                raise
            logger.warning("bridge pick_6dof failed: %s", exc)
            job.state = "failed"
            job.message = f"pick_6dof error: {exc}"
            return True

    def execute_place_6dof(
        self, job: Any, plan: dict, *, arm: str | None = None
    ) -> bool:
        """Delegate 6-DoF place directly to ``GraspNetRuntime.place`` / ``place_at``."""
        if not self._gn_owns_perception:
            return False
        try:
            gn_rt = self._get_graspnet_rt()
            sup_id = plan.get("support") or plan.get("relationAnchor")
            raw_mode = plan.get("placeMode") or plan.get("relation") or ("into" if plan.get("into") else "on")
            mode = str(raw_mode or "on").strip().lower()
            if isinstance(sup_id, str) and self._eid_to_int.get(sup_id) in gn_rt.objects:
                res = gn_rt.place(self._eid_to_int[sup_id], mode=mode, arm=arm)
            elif plan.get("objectSpot") or plan.get("spot"):
                sp = plan.get("objectSpot") or plan.get("spot")
                sp_b = np.asarray(self._rt._graspnet_world_pos_to_base(np.asarray(sp[:3], dtype=float)), dtype=np.float64)
                res = gn_rt.place_at(float(sp_b[0]), float(sp_b[1]), arm=arm)
            else:
                return False
            self.sync_back_from_graspnet_rt(gn_rt)
            if not isinstance(res, dict):
                return False
            ok = bool(res.get("ok"))
            job.state = "succeeded" if ok else "failed"
            job.message = str(res.get("message") or ("placed" if ok else "place failed"))
            job.postcondition = {
                "released": plan.get("object") if ok else None,
                "on": sup_id,
                "into": bool(mode == "into"),
                "place_mode": "graspnet_6dof",
                "holding_after": not ok if res.get("held_status") == "holding" else bool(res.get("holding") is True),
                "holding_status_after": str(res.get("held_status") or ("released" if ok else "unverified")),
                "hold_source_after": str(res.get("hold_src") or res.get("release_status") or ""),
                "off_target_m": res.get("off_target_m"),
            }
            return True
        except Exception as exc:
            if type(exc).__name__ in ("_EpisodeEnded", "_SkillAborted"):
                raise
            logger.warning("bridge place_6dof failed: %s", exc)
            job.state = "failed"
            job.message = f"place_6dof error: {exc}"
            return True

    # ------------------------------------------------------------------ VLM + perception fusion
    def select_grasp_with_vlm(
        self,
        plans: list[Any],
        obj: Any,
        obj_pts_base: np.ndarray | None,
        arm: str | None,
        task_instruction: str = "",
    ) -> tuple[list[Any], int | None]:
        """Reorder top grasp plans using VLM numbered U-fork selection when enabled."""
        if len(plans) < 2 or not self.vlm_client.enabled:
            return plans, None
        rt = self._rt
        pri_rgbd = (getattr(rt, "_last_rgbd", None) or {}).get(rt._primary_camera)
        if pri_rgbd is None or pri_rgbd.get("rgb") is None:
            return plans, None
        cam_info = rt._port_camera_to_base_cv(rt._primary_camera)
        if cam_info is not None:
            T_bc, fovy = cam_info
        else:
            cloud = rt._live_scene_cloud(rt._primary_camera, include_wrist=False)
            if cloud is None:
                return plans, None
            _, _, T_bc = cloud
            fovy = float(pri_rgbd.get("fovy") or 45.0)
        spec = rt._resolve_graspnet_embodiment()
        vis = render_grasp_candidates_vis(
            pri_rgbd["rgb"],
            T_bc,
            fovy,
            plans[:6],
            spec,
            obj_pts_base,
            str(getattr(obj, "category", "object")),
            arm=arm or "active",
        )
        if vis is None:
            return plans, None
        choice = vlm_select_grasp_pose(
            self.vlm_client,
            vis,
            task_instruction or str(getattr(rt, "_task_instruction", "") or ""),
            str(getattr(obj, "category", "object")),
            arm or "active",
            min(6, len(plans)),
        )
        if choice is None or choice == 1:
            return plans, choice
        idx = int(choice) - 1
        reordered = [plans[idx]] + [p for i, p in enumerate(plans) if i != idx]
        return reordered, choice

    def _select_wrist_camera(self, arm: str | None) -> str | None:
        rt = self._rt
        cams = list(getattr(rt, "_cameras", None) or ())
        if not cams:
            cams = list((getattr(rt, "_last_rgbd", None) or {}).keys())
        if arm in ("left", "right"):
            preferred = f"{arm}_camera"
            if preferred in cams:
                return preferred
            for cid in cams:
                low = cid.lower()
                if arm in low and hasattr(rt, "_is_wrist_camera") and rt._is_wrist_camera(cid):
                    return cid
        for cid in cams:
            if hasattr(rt, "_is_wrist_camera") and rt._is_wrist_camera(cid):
                return cid
        return None

    def _compute_wrist_held_points(
        self,
        wrist_depth: np.ndarray | None,
        wrist_fovy: float,
        wrist_cid: str,
        arm: str | None,
        spec: Any,
    ) -> bool | None:
        if wrist_depth is None:
            return None
        rt = self._rt
        try:
            from steward.ego.graspnet_planner import unproject_depth_to_clouds

            cam_info = rt._port_camera_to_base_cv(wrist_cid) if hasattr(rt, "_port_camera_to_base_cv") else None
            if cam_info is not None:
                T_bc, fovy_eff = cam_info
                R_cv = T_bc[:3, :3]
                R_st = np.column_stack([R_cv[:, 2], -R_cv[:, 0], -R_cv[:, 1]])
                from steward.math3d import quat_from_matrix

                cam_pose = {"p": T_bc[:3, 3].tolist(), "q": list(quat_from_matrix(R_st))}
            else:
                odom_zero = {"x": 0.0, "y": 0.0, "yaw": 0.0}
                cam_pose = rt._camera_pose(wrist_cid, odometry=odom_zero)
                fovy_eff = float(wrist_fovy or 45.0)
            w_arr = np.asarray(wrist_depth, dtype=np.float64)
            w_stride = 2 if max(w_arr.shape[:2]) >= 256 else 1
            _, w_pts, _ = unproject_depth_to_clouds(
                w_arr, fovy_eff, cam_pose, min_depth=0.05, max_depth=0.35, stride=w_stride
            )
            if w_pts.shape[0] == 0:
                return False
            T_tcp = rt._current_tcp_pose(arm=arm)
            R_tool = T_tcp[:3, :3]
            pts_tcp = (w_pts - T_tcp[:3, 3]) @ R_tool
            max_w = float(getattr(spec, "max_width_m", 0.08))
            hw = max(0.045, 0.55 * max_w)
            z_hi = max(0.085, max_w + 0.005)
            in_hold = (
                (np.abs(pts_tcp[:, 0]) <= hw)
                & (np.abs(pts_tcp[:, 1]) <= hw)
                & (pts_tcp[:, 2] >= 0.005)
                & (pts_tcp[:, 2] <= z_hi)
            )
            return bool(int(np.count_nonzero(in_hold)) >= 8)
        except Exception:
            return None

    def verify_holding_3state(
        self,
        arm: str | None,
        grip_hdr: dict | None,
        target_label: str,
        *,
        close_gap_m: float | None = None,
        after_open: bool = False,
    ) -> tuple[bool, str, str]:
        rt = self._rt
        spec = rt._resolve_graspnet_embodiment()
        wrist_rgb = None
        wrist_depth = None
        wrist_fovy = 45.0
        pri_rgb = None
        wrist_held_pts: bool | None = None
        rgbd_map = getattr(rt, "_last_rgbd", None) or {}
        pri_cam = getattr(rt, "_primary_camera", "")
        wrist_cid = self._select_wrist_camera(arm)

        # Capture fresh post-lift RGB-D when VLM or wrist-depth disambiguation may be needed.
        g_dict = grip_hdr if isinstance(grip_hdr, dict) else {}
        g_st = str(g_dict.get("state") or "").strip().lower()
        max_w = float(getattr(spec, "max_width_m", 0.08))
        gap_mode = str(getattr(spec, "finger_qpos_mode", "opening_sum"))
        min_hold_gap = float(getattr(spec, "min_hold_gap_m", 0.004))
        hold_wide_gap = float(getattr(spec, "hold_wide_gap_m", max(0.012, min_hold_gap * 2.0)))
        width_reliable = bool(getattr(spec, "width_grasp_check_reliable", True))
        gap_val = self.hold_tracker._extract_finger_gap(g_dict, max_width_m=max_w, mode=gap_mode)
        need_fresh = (
            not after_open
            and g_st != "open"
            and g_dict.get("holding") is not True
            and (not width_reliable or not math.isfinite(gap_val) or gap_val < hold_wide_gap)
        )

        if need_fresh and wrist_cid and callable(getattr(rt.link, "rgbd", None)):
            try:
                from steward.ego.rgbd_stream import decode_rgbd

                raw_w = rt.link.rgbd(wrist_cid)
                if isinstance(raw_w, (bytes, bytearray)):
                    dec_w = decode_rgbd(raw_w)
                    wrist_rgb = np.asarray(dec_w["rgb"], dtype=np.uint8)
                    wrist_depth = dec_w.get("depth")
                    wrist_fovy = float(dec_w.get("fovy") or 45.0)
                    rgbd_map[wrist_cid] = dec_w
            except Exception:
                pass
        if need_fresh and self.vlm_client.enabled and pri_cam and callable(getattr(rt.link, "rgbd", None)):
            try:
                from steward.ego.rgbd_stream import decode_rgbd

                raw_p = rt.link.rgbd(pri_cam)
                if isinstance(raw_p, (bytes, bytearray)):
                    dec_p = decode_rgbd(raw_p)
                    pri_rgb = np.asarray(dec_p["rgb"], dtype=np.uint8)
                    rgbd_map[pri_cam] = dec_p
            except Exception:
                pass

        if pri_rgb is None and pri_cam and pri_cam in rgbd_map:
            pri_rgb = rgbd_map[pri_cam].get("rgb")
        if wrist_rgb is None and wrist_cid and wrist_cid in rgbd_map:
            wrist_rgb = rgbd_map[wrist_cid].get("rgb")
            wrist_depth = rgbd_map[wrist_cid].get("depth")
            wrist_fovy = float(rgbd_map[wrist_cid].get("fovy") or 45.0)
        if need_fresh and wrist_cid and wrist_depth is not None:
            wrist_held_pts = self._compute_wrist_held_points(wrist_depth, wrist_fovy, wrist_cid, arm, spec)

        fallback_bool = None
        if isinstance(grip_hdr, dict):
            try:
                fallback_bool = bool(rt._arm_holding_check(grip_hdr, arm) or grip_hdr.get("holding") is True)
            except Exception:
                fallback_bool = None
        return self.hold_tracker.verify(
            arm,
            grip_hdr,
            spec,
            target_label=target_label,
            vlm_client=self.vlm_client,
            wrist_rgb=wrist_rgb,
            pri_rgb=pri_rgb,
            wrist_held_points=wrist_held_pts,
            port_holding_fallback=fallback_bool,
            close_gap_m=close_gap_m,
            after_open=after_open,
        )

    def run_tier2_vlm_sam3_grounding(
        self,
        cam_frames: dict[str, tuple[np.ndarray, dict, float]],
        requested_prompts: Sequence[str],
        *,
        deadline: float | None = None,
    ) -> list[dict[str, Any]]:
        """Run Tier-2 VLM box/point grounding + SAM3 mask refinement for missed objects.

        Returns list of ``{"label", "mask", "camera", "box_1000", "point_1000", "score"}``.
        """
        if not self.vlm_client.enabled or not cam_frames:
            return []
        if deadline is not None and (deadline - time.monotonic()) < 3.0:
            return []
        rt = self._rt
        with rt._lock:
            existing = list(rt.objects.values())
        pri_cam = rt._primary_camera if rt._primary_camera in cam_frames else next(iter(cam_frames))
        rgb, _hdr, _fovy = cam_frames[pri_cam]
        img_sz = max(rgb.shape[:2]) if rgb is not None else 256
        task_text = str(getattr(rt, "_task_instruction", "") or "")
        if not needs_tier2_grounding(requested_prompts, existing, img_sz, task_text=task_text):
            return []

        existing_summaries = [
            {
                "id": o.id,
                "label": o.category,
                "category": o.category,
                "prompts": list(o.prompts),
                "img_xy": None,
            }
            for o in existing
        ]
        query = task_text or ", ".join(str(p) for p in requested_prompts if str(p).strip())
        if not query:
            return []
        timeout_s = max(3.0, min(12.0, (deadline - time.monotonic()) if deadline is not None else 12.0))
        vlm_items = vlm_ground_missing_objects(
            self.vlm_client,
            query,
            rgb,
            existing_summaries,
            view_label=pri_cam,
            timeout_s=timeout_s,
        )
        if not vlm_items:
            return []

        sam = rt._sam_client()
        if sam is None:
            return []
        import io
        from PIL import Image

        buf = io.BytesIO()
        Image.fromarray(np.asarray(rgb, dtype=np.uint8)).save(buf, format="PNG")
        png_bytes = buf.getvalue()
        h, w = rgb.shape[:2]

        results: list[dict[str, Any]] = []
        for it in vlm_items:
            if deadline is not None and (deadline - time.monotonic()) < 1.5:
                break
            lbl = str(it.get("label") or "object").strip()
            box_1000 = it.get("box_1000")
            pt_1000 = it.get("point_1000")
            best_mask: np.ndarray | None = None
            best_score = 0.0

            if box_1000 is not None and hasattr(sam, "segment_box"):
                bx = [
                    max(0.0, min(float(w - 1), float(box_1000[0]) * w / 1000.0)),
                    max(0.0, min(float(h - 1), float(box_1000[1]) * h / 1000.0)),
                    max(1.0, min(float(w), float(box_1000[2]) * w / 1000.0)),
                    max(1.0, min(float(h), float(box_1000[3]) * h / 1000.0)),
                ]
                try:
                    dets = sam.segment_box(png_bytes, bx, label=lbl, threshold=0.22) or []
                    for det in dets:
                        sc, m = self._unpack_sam_det(det, h, w)
                        if m is not None and sc >= best_score:
                            best_score = sc
                            best_mask = m
                except Exception as exc:
                    logger.debug("tier2 segment_box(%r) failed: %s", lbl, exc)

            if best_mask is None and pt_1000 is not None and hasattr(sam, "segment_point"):
                u = max(0.0, min(float(w - 1), float(pt_1000[0]) * w / 1000.0))
                v = max(0.0, min(float(h - 1), float(pt_1000[1]) * h / 1000.0))
                try:
                    dets = sam.segment_point(png_bytes, u, v, label=lbl, threshold=0.22) or []
                    for det in dets:
                        sc, m = self._unpack_sam_det(det, h, w)
                        if m is not None and sc >= best_score:
                            best_score = sc
                            best_mask = m
                except Exception as exc:
                    logger.debug("tier2 segment_point(%r) failed: %s", lbl, exc)

            # Fallback rectangle mask from VLM box_1000 if SAM returned nothing.
            if best_mask is None and box_1000 is not None:
                x0 = int(round(max(0.0, min(float(w - 1), float(box_1000[0]) * w / 1000.0))))
                y0 = int(round(max(0.0, min(float(h - 1), float(box_1000[1]) * h / 1000.0))))
                x1 = int(round(max(x0 + 1.0, min(float(w), float(box_1000[2]) * w / 1000.0))))
                y1 = int(round(max(y0 + 1.0, min(float(h), float(box_1000[3]) * h / 1000.0))))
                if (x1 - x0) >= 3 and (y1 - y0) >= 3:
                    m = np.zeros((h, w), dtype=bool)
                    m[y0:y1, x0:x1] = True
                    best_mask = m
                    best_score = 0.25

            if best_mask is not None and int(np.count_nonzero(best_mask)) >= 4:
                results.append({
                    "label": lbl,
                    "mask": best_mask,
                    "camera": pri_cam,
                    "box_1000": box_1000,
                    "point_1000": pt_1000,
                    "score": float(best_score),
                })
        return results

    @staticmethod
    def _unpack_sam_det(det: Any, h: int, w: int) -> tuple[float, np.ndarray | None]:
        if isinstance(det, dict):
            sc = float(det.get("score") or 0.0)
            m = det.get("mask")
        elif isinstance(det, (list, tuple)) and len(det) >= 2:
            sc = float(det[0]) if isinstance(det[0], (int, float)) else 0.5
            m = det[1] if isinstance(det[0], (int, float)) else det[0]
        else:
            return 0.0, None
        if m is None:
            return 0.0, None
        arr = np.asarray(m, dtype=bool)
        if arr.shape != (h, w):
            return 0.0, None
        return sc, arr

    def find_free_place_spot(
        self,
        dest_obj: Any,
        scene_pts_base: np.ndarray | None,
        tcp_pos_base: np.ndarray,
        held_xy_m: float,
        mode: str,
        *,
        occupied_xys: Sequence[np.ndarray] | None = None,
        prefer_side_y: float = 0.0,
    ) -> tuple[float, float, bool]:
        rt = self._rt
        pts_w = dest_obj.points if (dest_obj.points is not None and len(dest_obj.points) > 0) else None
        pts_b = (
            np.asarray(rt._graspnet_world_pts_to_base(pts_w), dtype=np.float64)
            if pts_w is not None
            else np.zeros((0, 3), dtype=np.float64)
        )
        c_b = np.asarray(rt._graspnet_world_pos_to_base(dest_obj.center), dtype=np.float64)
        dz = float(c_b[2] - float(dest_obj.center[2]))
        h, w = 240, 320
        dummy = TrackedObj(
            id=0,
            label=str(dest_obj.category),
            score=1.0,
            center=c_b,
            size=np.asarray(dest_obj.size, dtype=np.float64),
            top_z=float(dest_obj.top_z) + dz,
            bottom_z=float(dest_obj.bottom_z) + dz,
            pts_base=pts_b,
            mask=np.zeros((h, w), dtype=bool),
            box_xyxy=(0, 0, w - 1, h - 1),
        )
        sp = scene_pts_base if scene_pts_base is not None else np.zeros((0, 3), dtype=np.float64)
        return _find_free_place_xy(
            dummy,
            sp,
            tcp_pos_base,
            float(held_xy_m),
            mode,
            occupied_xys=list(occupied_xys) if occupied_xys else None,
            prefer_side_y=float(prefer_side_y),
        )

    def propose_pca_fallback(
        self,
        obj: Any,
        obj_pts_base: np.ndarray | None,
        bg_for_col: np.ndarray | None,
    ) -> list[Any]:
        """Delegate 3D PCA side/oblique fallback grasp generation to ``GraspNetRuntime``."""
        try:
            rt = self._rt
            gn_rt = self._get_graspnet_rt()
            c_b = np.asarray(rt._graspnet_world_pos_to_base(obj.center), dtype=np.float64)
            dz = float(c_b[2] - float(obj.center[2]))
            pts_b = (
                np.asarray(obj_pts_base, dtype=np.float64)
                if (obj_pts_base is not None and len(obj_pts_base) > 0)
                else np.zeros((0, 3), dtype=np.float64)
            )
            m_xy, y_deg, elong, s_norm = (
                _compute_obj_pca_axes(pts_b) if pts_b.shape[0] >= 6 else (None, None, 1.0, None)
            )
            h, w = 240, 320
            g_obj = TrackedObj(
                id=0,
                label=str(getattr(obj, "category", "object")),
                score=float(getattr(obj, "confidence", 0.7) or 0.7),
                center=c_b,
                size=np.asarray(obj.size, dtype=np.float64),
                top_z=float(obj.top_z) + dz,
                bottom_z=float(obj.bottom_z) + dz,
                pts_base=pts_b,
                mask=np.zeros((h, w), dtype=bool),
                box_xyxy=(0, 0, w - 1, h - 1),
                major_axis_xy=m_xy,
                axis_yaw_deg=y_deg,
                elongation=float(elong),
                surface_normal=s_norm,
            )
            pca_cands, _, _ = gn_rt._propose_pca_fallback_grasps(g_obj, pts_b, bg_for_col)
            return list(pca_cands or ())
        except Exception as exc:
            logger.debug("bridge propose_pca_fallback failed: %s", exc)
            return []

    # ------------------------------------------------------------------ 6-DoF skill delegations
    def execute_bimanual_pick_6dof(
        self, job: Any, plan: dict, tid: str, obj: Any, before_pos: np.ndarray
    ) -> bool:
        try:
            gn_rt = self._get_graspnet_rt()
            self.sync_objects_to_graspnet_rt(gn_rt)
            iid = self._map_id(tid)
            if iid not in gn_rt.objects:
                return False
            res = gn_rt.bimanual_pick(iid, iid)
            self.sync_back_from_graspnet_rt(gn_rt)
            if not isinstance(res, dict):
                return False
            ok = bool(res.get("ok"))
            job.state = "succeeded" if ok else "failed"
            job.message = str(res.get("message") or res.get("reason") or ("bimanual_pick ok" if ok else "bimanual_pick failed"))
            job.postcondition = {
                "held": tid if ok else None,
                "holding": ok,
                "bimanual": True,
                "grasp_mode": "graspnet_bimanual_6dof",
                "details": {k: v for k, v in res.items() if k not in ("ok", "message")},
            }
            return True
        except Exception as exc:
            if type(exc).__name__ in ("_EpisodeEnded", "_SkillAborted"):
                raise
            logger.warning("bridge bimanual_pick failed, falling back: %s", exc)
            return False

    def execute_open_close_6dof(self, job: Any, skill: str, plan: dict) -> bool:
        target = plan.get("target") or plan.get("entity")
        if not isinstance(target, str):
            return False
        try:
            gn_rt = self._get_graspnet_rt()
            self.sync_objects_to_graspnet_rt(gn_rt)
            iid = self._map_id(target)
            if iid not in gn_rt.objects:
                return False
            pull_d = float(plan.get("distance_m")) if plan.get("distance_m") is not None else None
            if skill == "close":
                push_d = abs(pull_d) if pull_d is not None else 0.34
                res = gn_rt.close_articulated(iid, push_dist_m=push_d)
            else:
                res = gn_rt.open_articulated(iid, pull_dist_m=pull_d, arm=plan.get("arm"))
            self.sync_back_from_graspnet_rt(gn_rt)
            if not isinstance(res, dict):
                return False
            if res.get("fallback") or res.get("reason") in ("no_handle_plan", "no_grasps"):
                return False
            msg_str = str(res.get("message") or res.get("reason") or "")
            if not res.get("ok") and "could not reach handle" in msg_str.lower():
                return False
            ok = bool(res.get("ok"))
            job.state = "succeeded" if ok else "failed"
            job.message = str(res.get("message") or res.get("reason") or f"{skill} 6dof")
            job.postcondition = {"mode": "graspnet_6dof", "skill": skill, "ok": ok, "target": target}
            return True
        except Exception as exc:
            if type(exc).__name__ in ("_EpisodeEnded", "_SkillAborted"):
                raise
            logger.warning("bridge open_close(%s) failed, falling back: %s", skill, exc)
            return False

    def execute_press_toggle_6dof(self, job: Any, skill: str, plan: dict) -> bool:
        target = plan.get("target") or plan.get("entity")
        if not isinstance(target, str):
            return False
        try:
            gn_rt = self._get_graspnet_rt()
            self.sync_objects_to_graspnet_rt(gn_rt)
            iid = self._map_id(target)
            if iid not in gn_rt.objects:
                return False
            if skill in ("turn_on", "turn_off"):
                desired = "on" if skill == "turn_on" else "off"
                res = gn_rt.toggle_control(iid, state=desired, arm=plan.get("arm"))
            else:
                res = gn_rt.press(iid, direction=str(plan.get("direction") or "auto"), arm=plan.get("arm"))
            self.sync_back_from_graspnet_rt(gn_rt)
            if not isinstance(res, dict):
                return False
            if res.get("fallback"):
                return False
            ok = bool(res.get("ok"))
            job.state = "succeeded" if ok else "failed"
            job.message = str(res.get("message") or res.get("reason") or f"{skill} 6dof")
            job.postcondition = {"mode": "graspnet_6dof", "skill": skill, "ok": ok, "target": target}
            return True
        except Exception as exc:
            if type(exc).__name__ in ("_EpisodeEnded", "_SkillAborted"):
                raise
            logger.warning("bridge press_toggle(%s) failed, falling back: %s", skill, exc)
            return False

    def execute_pour_6dof(self, job: Any, plan: dict) -> bool:
        dest = plan.get("on") or plan.get("dest") or plan.get("target")
        if not isinstance(dest, str):
            return False
        try:
            gn_rt = self._get_graspnet_rt()
            self.sync_objects_to_graspnet_rt(gn_rt)
            iid = self._map_id(dest)
            if iid not in gn_rt.objects:
                return False
            res = gn_rt.pour(iid)
            self.sync_back_from_graspnet_rt(gn_rt)
            if not isinstance(res, dict):
                return False
            ok = bool(res.get("ok"))
            job.state = "succeeded" if ok else "failed"
            job.message = str(res.get("message") or res.get("reason") or ("pour complete" if ok else "pour failed"))
            job.postcondition = {"mode": "graspnet_6dof", "skill": "pour", "ok": ok, "dest": dest, "vlm_pour": res.get("vlm_pour")}
            return True
        except Exception as exc:
            if type(exc).__name__ in ("_EpisodeEnded", "_SkillAborted"):
                raise
            logger.warning("bridge pour failed, falling back: %s", exc)
            return False

    def _contact_runtime(self, plan: dict) -> GraspNetRuntime:
        rt = self._rt
        arm = plan.get("arm")
        held = rt._arm_held(arm) if arm else rt.held_id
        expected = plan.get("target") if plan.get("skill") == "shake" else None
        if held != expected:
            raise ValueError("working hand changed after prediction")
        gn_rt = self._get_graspnet_rt()
        if arm and arm != gn_rt.active_arm and not gn_rt.use_arm(arm)["ok"]:
            raise ValueError(f"cannot select {arm} arm")
        self.sync_objects_to_graspnet_rt(gn_rt)
        if self._gn_owns_perception:
            held_id = gn_rt.held_id
            if ((held_id is None) != (expected is None)
                    or (held_id is not None and self._int_to_eid.get(held_id) != expected)):
                raise ValueError("working hand disagrees with the current grasp state")
        return gn_rt

    def execute_push_6dof(self, job: Any, plan: dict) -> bool:
        target = plan.get("target") or plan.get("entity")
        dest = plan.get("dest") or plan.get("to") or plan.get("on")
        if not isinstance(target, str):
            return False
        try:
            gn_rt = self._contact_runtime(plan)
            tid = self._map_id(target)
            if tid not in gn_rt.objects:
                return False
            if isinstance(dest, str):
                did = self._map_id(dest)
                if did not in gn_rt.objects:
                    return False
                res = gn_rt.push_to(tid, did)
            else:
                direction = plan.get("direction_xy") or plan.get("direction") or [1.0, 0.0]
                dist = float(plan.get("distance_m") or 0.20)
                res = gn_rt.push_object(gn_rt.objects[tid], direction, distance_m=dist)
            self.sync_back_from_graspnet_rt(gn_rt)
            if not isinstance(res, dict):
                return False
            ok = bool(res.get("ok"))
            job.state = "succeeded" if ok else "failed"
            job.message = str(res.get("message") or res.get("reason") or ("push ok" if ok else "push failed"))
            job.postcondition = {"mode": "graspnet_6dof", "skill": "push_to" if dest else "push", "ok": ok, "target": target}
            if "pushed_m" in res:
                job.postcondition["tcpTravelM"] = res["pushed_m"]
                job.message = (f"Push on {target}: TCP travel {res['pushed_m']} m. "
                               "Measure the object's displacement with fresh RGB-D.")
                if not ok:
                    job.message += " " + str(res.get("reason") or res.get("message") or "Push failed.")
            return True
        except Exception as exc:
            if type(exc).__name__ in ("_EpisodeEnded", "_SkillAborted", "_SkillBudgetExceeded"):
                raise
            logger.warning("bridge push failed: %s", exc)
            return False

    def execute_shake_6dof(self, job: Any, plan: dict) -> bool:
        try:
            gn_rt = self._contact_runtime(plan)
            axis = str(plan.get("axis") or "horizontal")
            amp = float(plan.get("amplitude_m") or 0.08)
            cycles = int(plan.get("cycles") or 2)
            res = gn_rt.shake(axis=axis, amplitude_m=amp, cycles=cycles, arm=plan.get("arm"))
            self.sync_back_from_graspnet_rt(gn_rt)
            if not isinstance(res, dict):
                return False
            ok = bool(res.get("ok"))
            job.state = "succeeded" if ok else "failed"
            job.message = str(res.get("message") or res.get("reason") or ("shake ok" if ok else "shake failed"))
            job.postcondition = {"mode": "graspnet_6dof", "skill": "shake", "ok": ok}
            return True
        except Exception as exc:
            if type(exc).__name__ in ("_EpisodeEnded", "_SkillAborted", "_SkillBudgetExceeded"):
                raise
            logger.warning("bridge shake failed: %s", exc)
            return False

    # ------------------------------------------------------------------ nav_2d & RoomMemory3D
    def update_nav_memory(self, scene_pts_base: np.ndarray | None, objects_snapshot: Sequence[Any] | dict) -> None:
        rt = self._rt
        if getattr(rt, "fixed_base", True):
            return
        od = getattr(rt, "odometry", {}) or {}
        odom = (float(od.get("x", 0.0)), float(od.get("y", 0.0)), float(od.get("yaw", 0.0)))
        if scene_pts_base is not None and len(scene_pts_base) > 0:
            try:
                self.occ_map.update_from_cloud(scene_pts_base, odom)
                self._has_occ_points = True
            except Exception as exc:
                logger.debug("occ_map update failed: %s", exc)
        objs_iter = objects_snapshot.values() if isinstance(objects_snapshot, dict) else objects_snapshot
        if objs_iter:
            try:
                step_i = int(getattr(rt, "_episode_step_count", 0))
                self.room_mem.update(objs_iter, odom, step_i)
            except Exception as exc:
                logger.debug("room_mem update failed: %s", exc)

    def plan_mobile_nav_path(self, goal_xy: tuple[float, float]) -> list[tuple[float, float]] | None:
        rt = self._rt
        if getattr(rt, "fixed_base", True) or not self._has_occ_points:
            return None
        od = getattr(rt, "odometry", {}) or {}
        start = (float(od.get("x", 0.0)), float(od.get("y", 0.0)))
        try:
            path = self.occ_map.plan_path(start, (float(goal_xy[0]), float(goal_xy[1])))
            if path and len(path) >= 2:
                return [(float(p[0]), float(p[1])) for p in path]
        except Exception as exc:
            logger.debug("occ_map plan_path failed: %s", exc)
        return None
