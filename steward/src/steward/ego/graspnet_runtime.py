"""Clean, standalone pure-6-DoF GraspNet runtime for fixed-base robot ports (Route A).

Bypasses ``planar_bridge.py``, static camera YAMLs, closed-vocabulary ``segmentation.toml``,
and ``universal_runtime.py``'s category/lever/stall heuristics. Talks directly to ``libero_port.py``
using live ``camera_to_base`` extrinsics, task-driven open-vocab SAM 3.1 + SoM visual selection,
Contact-GraspNet 6-DoF grasp synthesis, 4-box Panda OBB collision checking, MuJoCo ``/ik``
chain verification, and 3D point-cloud collision-aware Cartesian/SLERP control.
"""
from __future__ import annotations

import io
import json
import math
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image, ImageDraw
from scipy.spatial import cKDTree

from steward.ego.graspnet_planner import (
    DEFAULT_EMBODIMENT,
    EmbodimentSpec,
    GraspCandidate,
    GraspNetClient,
    GraspPlan,
    estimate_local_support_z,
    extract_background_cloud,
    grasp_rot_diff_deg,
    is_truly_hollow,
    level_approach_rotation,
    pinch_pose_to_tcp,
    plan_6dof_grasps,
    plan_collision_free_waypoints,
    propose_geometric_grasps,
    rank_bimanual_grasp_pairs,
    rot_diff_deg,
    slerp_rot,
    tcp_pose_to_pinch,
)

FINGER_SETTLE_M = 0.0005
FINGER_HOLD_GAP_M = 0.008

_SOM_PALETTE = (
    (255, 70, 70),
    (50, 210, 90),
    (60, 160, 255),
    (255, 200, 40),
    (210, 90, 255),
    (40, 230, 220),
    (255, 130, 40),
    (160, 230, 60),
)

_FALLBACK_OPEN_PROMPTS = (
    "bowl", "plate", "can", "box", "bottle", "carton", "basket",
    "cup", "mug", "book", "pot", "drawer", "microwave", "handle", "knob",
)


def _safe_round(val: Any, ndigits: int = 4) -> Optional[float]:
    try:
        fv = float(val)
    except Exception:
        return None
    return round(fv, ndigits) if math.isfinite(fv) else None


class ActionProgressTracker:
    """Task-agnostic action repetition and bimanual donor/receiver transfer tracker."""

    _MANIP_SKILLS = frozenset({"pick", "reach", "press", "bimanual_pick", "move_held", "place", "place_at"})
    _MOTION_SKILLS = frozenset({
        "dual_arm_move", "move_held", "move_base", "approach",
        "retract_home", "open", "close", "push_to", "turn_on", "turn_off",
    })

    def __init__(self, arm_names: Sequence[str] = ()) -> None:
        self.arm_names: Tuple[str, ...] = tuple(str(a).strip().lower() for a in arm_names if str(a).strip())
        self.last_sig: Optional[tuple] = None
        self.consecutive_same_op: int = 0
        self.same_op_loop_count: int = 0
        self.receiver_arm_executions: int = 0
        self.receiver_arm_attempts: int = 0
        self.donor_regrab_count: int = 0
        self.donor_regrab_attempts: int = 0
        self.transfer: Optional[Dict[str, Any]] = None
        self.no_progress_warning: Optional[str] = None

    @staticmethod
    def _arm_holding_from_state(state: Optional[dict], arm: str) -> bool:
        if not isinstance(state, dict):
            return False
        arms = state.get("arms")
        if isinstance(arms, dict) and isinstance(arms.get(arm), dict):
            return bool(arms[arm].get("holding", False))
        return bool(state.get("holding", False))

    @staticmethod
    def _arm_held_label_from_state(state: Optional[dict], arm: str) -> str:
        if not isinstance(state, dict):
            return ""
        arms = state.get("arms")
        if isinstance(arms, dict) and isinstance(arms.get(arm), dict):
            return str(arms[arm].get("held_label") or "").strip().lower()
        return str(state.get("held_label") or "").strip().lower()

    @staticmethod
    def _arm_held_id_from_state(state: Optional[dict], arm: str) -> Optional[int]:
        if not isinstance(state, dict):
            return None
        arms = state.get("arms")
        raw = (
            arms[arm].get("held_id")
            if isinstance(arms, dict) and isinstance(arms.get(arm), dict)
            else state.get("held_id")
        )
        try:
            return int(raw) if raw is not None else None
        except Exception:
            return None

    _WEAK_ATTR_TOKENS = frozenset({
        "red", "green", "blue", "yellow", "orange", "purple", "pink", "white", "black",
        "gray", "grey", "brown", "dark", "light", "bright", "clear", "silver", "gold",
        "small", "big", "large", "medium", "tall", "short", "thin", "thick", "round",
        "square", "plastic", "metal", "wooden", "wood", "glass", "ceramic", "paper",
        "left", "right", "top", "bottom", "front", "back", "center", "middle",
        "the", "a", "an", "on", "in", "of", "object", "item", "thing",
    })

    @classmethod
    def _core_tokens(cls, label: Optional[str]) -> set[str]:
        s = str(label or "").strip().lower()
        if not s:
            return set()
        return {
            tok.rstrip("s") if len(tok) > 3 else tok
            for tok in s.replace("_", " ").replace("-", " ").split()
            if len(tok) >= 2 and tok not in cls._WEAK_ATTR_TOKENS
        }

    @classmethod
    def _labels_compatible(cls, a: Optional[str], b: Optional[str]) -> Optional[bool]:
        """Return True if core nouns match, False if disjoint, None if either side is unknown."""
        ta = cls._core_tokens(a)
        tb = cls._core_tokens(b)
        if not ta or not tb:
            return None
        if ta & tb:
            return True
        for x in ta:
            if len(x) < 3:
                continue
            for y in tb:
                if len(y) < 3:
                    continue
                if x in y or y in x:
                    return True
        return False

    @staticmethod
    def _max_tcp_disp_m(
        before_state: Optional[dict],
        after_state: Optional[dict],
        res: Optional[dict],
    ) -> float:
        disp = 0.0
        if isinstance(res, dict):
            for k in ("actual_disp_m", "total_lift_dz_m"):
                v = res.get(k)
                if v is not None:
                    try:
                        fv = abs(float(v))
                        if math.isfinite(fv):
                            disp = max(disp, fv)
                    except Exception:
                        pass
        if isinstance(before_state, dict) and isinstance(after_state, dict):
            ba = before_state.get("arms")
            aa = after_state.get("arms")
            if isinstance(ba, dict) and isinstance(aa, dict):
                for side, bd in ba.items():
                    ad = aa.get(side)
                    if not (isinstance(bd, dict) and isinstance(ad, dict)):
                        continue
                    p0, p1 = bd.get("tcp_pos"), ad.get("tcp_pos")
                    if isinstance(p0, (list, tuple)) and isinstance(p1, (list, tuple)) and len(p0) >= 3 and len(p1) >= 3:
                        try:
                            d = math.sqrt(sum((float(p1[i]) - float(p0[i])) ** 2 for i in range(3)))
                            if math.isfinite(d):
                                disp = max(disp, d)
                        except Exception:
                            pass
        return disp

    @staticmethod
    def _quantize_xy(xy: Optional[Sequence[float]], cell_m: float = 0.06) -> Optional[Tuple[int, int]]:
        if xy is None or len(xy) < 2:
            return None
        try:
            x, y = float(xy[0]), float(xy[1])
        except Exception:
            return None
        if not (math.isfinite(x) and math.isfinite(y)):
            return None
        return (int(round(x / cell_m)), int(round(y / cell_m)))

    def _other_arm(self, arm: str) -> Optional[str]:
        if len(self.arm_names) < 2:
            return None
        for side in self.arm_names:
            if side != arm:
                return side
        return None

    def record(
        self,
        skill: str,
        params: Optional[dict],
        res: Optional[dict],
        *,
        active_arm: Optional[str] = None,
        before_state: Optional[dict] = None,
        after_state: Optional[dict] = None,
        target_label: Optional[str] = None,
        target_xy: Optional[Sequence[float]] = None,
        held_id_before: Optional[int] = None,
    ) -> None:
        sk = str(skill or "").strip().lower()
        p = dict(params or {})
        r = dict(res or {})
        eff_arm = str(r.get("arm") or p.get("arm") or active_arm or (self.arm_names[0] if self.arm_names else "main")).strip().lower()
        ok = bool(r.get("ok", False))
        norm_label = str(target_label or "").strip().lower()
        xy_val: Optional[Tuple[float, float]] = None
        raw_xy = target_xy if target_xy is not None else r.get("target_xy")
        if raw_xy is None and p.get("x_m") is not None and p.get("y_m") is not None:
            raw_xy = (p["x_m"], p["y_m"])
        if raw_xy is not None and len(raw_xy) >= 2:
            try:
                tx, ty = float(raw_xy[0]), float(raw_xy[1])
                if math.isfinite(tx) and math.isfinite(ty):
                    xy_val = (tx, ty)
            except Exception:
                xy_val = None
        qxy = self._quantize_xy(xy_val)
        hold_before = self._arm_holding_from_state(before_state, eff_arm)
        hold_after = self._arm_holding_from_state(after_state, eff_arm)
        max_tcp_disp = self._max_tcp_disp_m(before_state, after_state, r)
        try:
            rot_deg = abs(float(r.get("rot_deg", 0.0) or 0.0))
        except Exception:
            rot_deg = 0.0
        base_disp = 0.0
        base_dyaw = 0.0
        for bk in ("moved_m", "proj_m"):
            if r.get(bk) is not None:
                try:
                    fv = abs(float(r[bk]))
                    if math.isfinite(fv):
                        base_disp = max(base_disp, fv)
                except Exception:
                    pass
        if r.get("dyaw_deg") is not None:
            try:
                fy = abs(float(r["dyaw_deg"]))
                if math.isfinite(fy):
                    base_dyaw = max(base_dyaw, fy)
            except Exception:
                pass
        if isinstance(before_state, dict) and isinstance(after_state, dict):
            bo0 = before_state.get("base_offset_from_start")
            bo1 = after_state.get("base_offset_from_start")
            if isinstance(bo0, dict) and isinstance(bo1, dict):
                try:
                    df = float(bo1.get("fwd_m", 0.0)) - float(bo0.get("fwd_m", 0.0))
                    dl = float(bo1.get("left_m", 0.0)) - float(bo0.get("left_m", 0.0))
                    base_disp = max(base_disp, math.hypot(df, dl))
                    if bo0.get("dyaw_deg") is not None and bo1.get("dyaw_deg") is not None:
                        dya = abs((float(bo1["dyaw_deg"]) - float(bo0["dyaw_deg"]) + 180.0) % 360.0 - 180.0)
                        base_dyaw = max(base_dyaw, dya)
                except Exception:
                    pass
        made_real_progress = bool(
            ok
            and (
                (hold_before != hold_after)
                or max_tcp_disp >= 0.015
                or rot_deg >= 8.0
                or base_disp >= 0.03
                or base_dyaw >= 5.0
            )
        )

        # Clear stale warnings on real holding progress or real motion/rotation/base progress.
        if ok and (hold_before != hold_after):
            self.last_sig = None
            self.consecutive_same_op = 1
            self.no_progress_warning = None
        elif made_real_progress and sk in self._MOTION_SKILLS:
            self.last_sig = None
            self.consecutive_same_op = 1
            self.no_progress_warning = None
        else:
            sig = (sk, eff_arm, norm_label, qxy, ok, hold_before, hold_after)
            no_net_progress = not made_real_progress
            if sig == self.last_sig:
                self.consecutive_same_op += 1
                if self.consecutive_same_op >= 2 and no_net_progress:
                    self.same_op_loop_count += 1
                    loc_s = f" at ({xy_val[0]:.2f}, {xy_val[1]:.2f})" if xy_val is not None else ""
                    lbl_s = f" '{norm_label}'" if norm_label else ""
                    advice = (
                        "switch arm or try a different strategy."
                        if len(self.arm_names) >= 2
                        else "try a different target, viewpoint, or strategy."
                    )
                    self.no_progress_warning = (
                        f"{eff_arm} arm repeated {sk}{lbl_s}{loc_s} {self.consecutive_same_op}x "
                        f"with no net progress; {advice}"
                    )
            else:
                self.last_sig = sig
                self.consecutive_same_op = 1

        # Bimanual donor/receiver staging & loop tracking.
        other = self._other_arm(eff_arm)
        if other is None:
            return

        if self.transfer is not None and not self.transfer.get("completed", False):
            donor = str(self.transfer["donor_arm"])
            recv = str(self.transfer["expected_receiver_arm"])
            tx, ty = float(self.transfer["pos_xy"][0]), float(self.transfer["pos_xy"][1])
            tr_label = str(self.transfer.get("label") or "")
            tr_hid = self.transfer.get("held_id")
            try:
                pick_tid = int(p["target_id"]) if p.get("target_id") is not None else None
            except Exception:
                pick_tid = None
            pick_lbl_after = self._arm_held_label_from_state(after_state, eff_arm)
            cand_lbl = norm_label or pick_lbl_after
            same_id = (tr_hid is not None and pick_tid is not None and pick_tid == tr_hid)
            near_spot = (xy_val is not None and math.hypot(xy_val[0] - tx, xy_val[1] - ty) <= 0.16)
            label_ok = self._labels_compatible(tr_label, cand_lbl)

            if eff_arm == recv and sk in ("pick", "bimanual_pick"):
                if same_id or (near_spot and label_ok is True):
                    self.receiver_arm_attempts += 1
                    if ok and (not hold_before) and hold_after:
                        self.receiver_arm_executions += 1
                        self.transfer["completed"] = True
                        self.transfer["status"] = "completed"
                        self.no_progress_warning = None
                    return
                # Unrelated or unknown-category object does not complete handover.
                return

            if eff_arm == donor and sk == "pick" and xy_val is not None:
                dist = math.hypot(xy_val[0] - tx, xy_val[1] - ty)
                if dist <= 0.12 and (same_id or label_ok is True):
                    self.transfer["donor_regrab_attempts"] = int(self.transfer.get("donor_regrab_attempts", 0)) + 1
                    self.donor_regrab_attempts += 1
                    if ok and (not hold_before) and hold_after:
                        self.transfer["donor_regrab_count"] = int(self.transfer.get("donor_regrab_count", 0)) + 1
                        self.transfer["status"] = "repeated_donor_loop"
                        self.donor_regrab_count += 1
                        self.same_op_loop_count += 1
                        lbl_s = cand_lbl or tr_label or "object"
                        self.no_progress_warning = (
                            f"{donor} arm re-picked '{lbl_s}' from the exact spot ({tx:.2f}, {ty:.2f}) it just placed "
                            f"without {recv} arm acting; switch to {recv} arm instead of looping."
                        )
                    return

        # Only open tabletop staging (place_at) creates a handover candidate; ordinary place onto a receptacle does not.
        is_stage_place = (
            ok
            and hold_before
            and (not hold_after)
            and sk == "place_at"
            and xy_val is not None
        )
        if is_stage_place and not self._arm_holding_from_state(after_state, other):
            stage_label = self._arm_held_label_from_state(before_state, eff_arm) or norm_label
            stage_hid = held_id_before if held_id_before is not None else self._arm_held_id_from_state(before_state, eff_arm)
            same_tr_item = False
            if self.transfer is not None and not self.transfer.get("completed", False):
                tr_hid = self.transfer.get("held_id")
                if stage_hid is not None and tr_hid is not None and stage_hid == tr_hid:
                    same_tr_item = True
                else:
                    # Allow cross-ID re-detection after re-observe when core object category matches.
                    same_tr_item = (self._labels_compatible(str(self.transfer.get("label") or ""), stage_label) is True)
            if (
                self.transfer is not None
                and not self.transfer.get("completed", False)
                and self.transfer.get("donor_arm") == eff_arm
                and same_tr_item
                and math.hypot(
                    xy_val[0] - float(self.transfer["pos_xy"][0]),
                    xy_val[1] - float(self.transfer["pos_xy"][1]),
                )
                <= 0.12
            ):
                self.transfer["donor_cycles"] = int(self.transfer.get("donor_cycles", 1)) + 1
                self.transfer["status"] = "repeated_donor_loop"
                self.same_op_loop_count += 1
                self.no_progress_warning = (
                    f"{eff_arm} arm placed '{stage_label or 'object'}' at ({xy_val[0]:.2f}, {xy_val[1]:.2f}) "
                    f"{self.transfer['donor_cycles']}x without {other} arm acting; switch to {other} arm or change strategy."
                )
            else:
                self.transfer = {
                    "donor_arm": eff_arm,
                    "expected_receiver_arm": other,
                    "label": stage_label or "object",
                    "held_id": stage_hid,
                    "pos_xy": [round(xy_val[0], 3), round(xy_val[1], 3)],
                    "completed": False,
                    "status": "staged_candidate",
                    "donor_cycles": 1,
                    "donor_regrab_count": 0,
                    "donor_regrab_attempts": 0,
                }
                self.no_progress_warning = None

    def summary(self) -> Optional[dict]:
        if self.transfer is None and self.consecutive_same_op < 2 and not self.no_progress_warning:
            return None
        out: Dict[str, Any] = {
            "same_op_repeat_count": int(self.consecutive_same_op),
        }
        if self.transfer is not None:
            out["transfer"] = dict(self.transfer)
        if self.no_progress_warning:
            out["no_progress_warning"] = self.no_progress_warning
        return out

    def metrics(self) -> dict:
        return {
            "same_op_loop_count": int(self.same_op_loop_count),
            "receiver_arm_executions": int(self.receiver_arm_executions),
            "receiver_arm_attempts": int(self.receiver_arm_attempts),
            "donor_regrab_count": int(self.donor_regrab_count),
            "donor_regrab_attempts": int(self.donor_regrab_attempts),
            "transfer_completed": (bool(self.transfer.get("completed", False)) if self.transfer is not None else None),
        }


# ---------------------------------------------------------------------------
# Geometry & SoM helpers
# ---------------------------------------------------------------------------
def _voxel_downsample(pts: np.ndarray, voxel_m: float = 0.003) -> np.ndarray:
    arr = np.asarray(pts, dtype=np.float64).reshape(-1, 3)
    if voxel_m <= 0.0 or arr.shape[0] <= 1:
        return arr
    keys = np.floor(arr / float(voxel_m)).astype(np.int64)
    _, idx = np.unique(keys, axis=0, return_index=True)
    idx.sort()
    return arr[idx]


def _mask_iou(a: np.ndarray, b: np.ndarray) -> float:
    inter = int(np.count_nonzero(a & b))
    if inter == 0:
        return 0.0
    union = int(np.count_nonzero(a | b))
    return float(inter) / float(max(union, 1))


def _unproject_opencv_cloud(
    depth_m: np.ndarray,
    fovy_deg: float,
    T_base_cam_cv: np.ndarray,
    *,
    mask: Optional[np.ndarray] = None,
    min_depth: float = 0.05,
    max_depth: float = 4.0,
    stride: int = 1,
) -> Tuple[np.ndarray, np.ndarray]:
    """Backproject depth (metres) into ``(pts_cv, pts_base)`` using exact OpenCV camera axes."""
    d = np.asarray(depth_m, dtype=np.float64)
    h, w = d.shape[:2]
    if h == 0 or w == 0 or fovy_deg <= 1e-3:
        return np.zeros((0, 3)), np.zeros((0, 3))
    f = (float(h) / 2.0) / math.tan(math.radians(float(fovy_deg)) / 2.0)
    cx, cy = (float(w) - 1.0) / 2.0, (float(h) - 1.0) / 2.0
    if mask is not None:
        ys, xs = np.nonzero(mask)
        if ys.size == 0:
            return np.zeros((0, 3)), np.zeros((0, 3))
        dv = d[ys, xs]
        valid = np.isfinite(dv) & (dv > float(min_depth)) & (dv < float(max_depth))
        if not np.any(valid):
            return np.zeros((0, 3)), np.zeros((0, 3))
        u = xs[valid].astype(np.float64)
        v = ys[valid].astype(np.float64)
        z = dv[valid]
    else:
        step = max(1, int(stride))
        ys = np.arange(0, h, step, dtype=np.int32)
        xs = np.arange(0, w, step, dtype=np.int32)
        ug, vg = np.meshgrid(xs, ys)
        dv = d[vg, ug]
        valid = np.isfinite(dv) & (dv > float(min_depth)) & (dv < float(max_depth))
        if not np.any(valid):
            return np.zeros((0, 3)), np.zeros((0, 3))
        u = ug[valid].astype(np.float64)
        v = vg[valid].astype(np.float64)
        z = dv[valid]

    x = (u - cx) * z / f
    y = (v - cy) * z / f
    pts_cv = np.stack([x, y, z], axis=1)
    T = np.asarray(T_base_cam_cv, dtype=np.float64).reshape(4, 4)
    pts_base = pts_cv @ T[:3, :3].T + T[:3, 3]
    return pts_cv, pts_base


def _world_to_opencv(pts_base: np.ndarray, T_base_cam_cv: np.ndarray) -> np.ndarray:
    pts = np.asarray(pts_base, dtype=np.float64).reshape(-1, 3)
    if pts.shape[0] == 0:
        return np.zeros((0, 3))
    T = np.asarray(T_base_cam_cv, dtype=np.float64).reshape(4, 4)
    return (pts - T[:3, 3]) @ T[:3, :3]


def _project_base_to_opencv(
    pts_base: np.ndarray,
    T_base_cam_cv: np.ndarray,
    fovy_deg: float,
    width: int,
    height: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Project 3D base-frame points into OpenCV pixel coordinates ``(uv, z)``."""
    pts_cv = _world_to_opencv(pts_base, T_base_cam_cv)
    if pts_cv.shape[0] == 0 or width <= 0 or height <= 0 or fovy_deg <= 1e-3:
        return np.zeros((0, 2), dtype=np.float64), np.zeros((0,), dtype=np.float64)
    f = (float(height) / 2.0) / math.tan(math.radians(float(fovy_deg)) / 2.0)
    cx, cy = (float(width) - 1.0) / 2.0, (float(height) - 1.0) / 2.0
    z = pts_cv[:, 2]
    safe_z = np.where(z > 1e-4, z, 1.0)
    u = cx + pts_cv[:, 0] * f / safe_z
    v = cy + pts_cv[:, 1] * f / safe_z
    return np.stack([u, v], axis=1), z


def _tool_rotation_from_tcp(
    R_tcp: np.ndarray,
    R_hand_to_tool: Optional[Sequence[Sequence[float]]] = None,
) -> np.ndarray:
    """Return tool-frame rotation (local +Z along finger approach) from a raw TCP/hand rotation."""
    R = np.asarray(R_tcp, dtype=np.float64).reshape(3, 3)
    if R_hand_to_tool is None:
        return R
    return R @ np.asarray(R_hand_to_tool, dtype=np.float64).reshape(3, 3)


def _filter_gripper_points(
    pts_base: np.ndarray,
    T_tcp: np.ndarray,
    *,
    holding: bool = False,
    R_hand_to_tool: Optional[Sequence[Sequence[float]]] = None,
    embodiment: Optional[EmbodimentSpec] = None,
) -> np.ndarray:
    """Drop points inside the gripper/wrist box (plus held-object volume when holding)."""
    pts = np.asarray(pts_base, dtype=np.float64).reshape(-1, 3)
    if pts.shape[0] == 0:
        return pts
    emb = embodiment or DEFAULT_EMBODIMENT
    r_ht = R_hand_to_tool if R_hand_to_tool is not None else emb.R_hand_to_tool
    T = np.asarray(T_tcp, dtype=np.float64).reshape(4, 4)
    R_tool = _tool_rotation_from_tcp(T[:3, :3], r_ht)
    p_loc = (pts - T[:3, 3]) @ R_tool
    max_w = float(emb.max_width_m)
    ft = float(emb.finger_thick_m)
    z_min_box = -0.18
    for _name, mins, _maxs in emb.static_boxes or ():
        z_min_box = min(z_min_box, float(mins[2]))
    z_min_box = max(-0.28, z_min_box)
    if holding:
        hx = max(0.095, 0.5 * max_w + ft + 0.025)
        hy = max(0.095, 0.5 * max_w + ft + 0.025)
        z_max = max(0.095, max_w + 0.015)
        in_box = (
            (np.abs(p_loc[:, 0]) < hx)
            & (np.abs(p_loc[:, 1]) < hy)
            & (p_loc[:, 2] > z_min_box)
            & (p_loc[:, 2] < z_max)
        )
    else:
        hx = max(0.070, 0.5 * max_w + ft + 0.004)
        hy = max(0.060, 0.5 * max_w + 0.020)
        z_max = max(0.025, float(emb.finger_z_max_m) + 0.013)
        in_box = (
            (np.abs(p_loc[:, 0]) < hx)
            & (np.abs(p_loc[:, 1]) < hy)
            & (p_loc[:, 2] > z_min_box)
            & (p_loc[:, 2] < z_max)
        )
    return pts[~in_box]


def _filter_robot_arm_points(
    pts_base: np.ndarray,
    T_tcp: np.ndarray,
    embodiment: EmbodimentSpec = DEFAULT_EMBODIMENT,
    *,
    holding: bool = False,
    shoulder_y_m: float = 0.0,
    extra_arms: Optional[Sequence[Tuple[np.ndarray, float, bool]]] = None,
) -> np.ndarray:
    """Strip robot pedestal, capture-time TCP sphere(s), and shoulder-to-wrist forearm capsule(s)."""
    pts = np.asarray(pts_base, dtype=np.float64).reshape(-1, 3)
    if pts.shape[0] == 0:
        return pts
    r_base = np.linalg.norm(pts[:, :2], axis=1)
    keep = ~(
        (r_base < float(embodiment.base_exclusion_radius_m))
        & (pts[:, 2] > float(embodiment.base_exclusion_z_min_m))
    )
    cap_r = float(embodiment.forearm_capsule_radius_m)
    sh_z = float(embodiment.shoulder_z_m)
    z_bounds = getattr(embodiment, "ws_z_range", None) or getattr(embodiment, "workspace_z_bounds", (-0.15, 0.62))
    z_floor_safe = float(z_bounds[0]) + 0.08

    arm_entries: List[Tuple[np.ndarray, float, bool, bool]] = [
        (np.asarray(T_tcp, dtype=np.float64).reshape(4, 4), float(shoulder_y_m), bool(holding), False)
    ]
    if extra_arms:
        for t_ex, sy_ex, h_ex in extra_arms:
            if t_ex is None:
                continue
            try:
                T_ex_arr = np.asarray(t_ex, dtype=np.float64).reshape(4, 4)
            except Exception:
                continue
            if not np.all(np.isfinite(T_ex_arr[:3, 3])):
                continue
            arm_entries.append((T_ex_arr, float(sy_ex), bool(h_ex), True))

    for T_arm, sh_y, arm_hold, is_extra in arm_entries:
        tcp_pos = T_arm[:3, 3]
        tcp_r = (
            max(float(embodiment.tcp_exclusion_radius_m), 0.16)
            if arm_hold
            else float(embodiment.tcp_exclusion_radius_m)
        )
        if is_extra:
            # Never erase tabletop objects beneath a low target pose.
            if float(tcp_pos[2]) <= z_floor_safe:
                continue
            keep &= np.linalg.norm(pts - tcp_pos, axis=1) > tcp_r
        else:
            keep &= np.linalg.norm(pts - tcp_pos, axis=1) > tcp_r

        p0 = np.array([0.0, sh_y, sh_z], dtype=np.float64)
        p1 = tcp_pos + np.array([0.0, 0.0, 0.12], dtype=np.float64)
        seg = p1 - p0
        seg_len2 = float(np.dot(seg, seg))
        if seg_len2 > 1e-6:
            t = np.clip(((pts - p0) @ seg) / seg_len2, 0.0, 1.0)
            closest = p0 + t[:, None] * seg[None, :]
            dist_cap = np.linalg.norm(pts - closest, axis=1)
            if is_extra:
                z_cap_lo = max(z_floor_safe, min(float(tcp_pos[2]) - 0.05, sh_z - 0.15))
            else:
                z_cap_lo = max(float(tcp_pos[2]) + 0.03, 0.14)
            overhead_arm = (pts[:, 2] > z_cap_lo) & (dist_cap < cap_r)
            keep &= ~overhead_arm
    return pts[keep]


def _filter_robot_body_for_object(
    pts_base: np.ndarray,
    T_tcp: np.ndarray,
    embodiment: EmbodimentSpec = DEFAULT_EMBODIMENT,
    *,
    holding: bool = False,
    shoulder_y_m: float = 0.0,
    extra_arms: Optional[Sequence[Tuple[np.ndarray, float, bool]]] = None,
) -> np.ndarray:
    """Strip gripper, wrist/Link6-7 cylinder, pedestal, and forearm capsule(s) without erasing fingertip targets."""
    pts = np.asarray(pts_base, dtype=np.float64).reshape(-1, 3)
    if pts.shape[0] == 0:
        return pts
    r_base = np.linalg.norm(pts[:, :2], axis=1)
    not_base = ~(
        (r_base < float(embodiment.base_exclusion_radius_m))
        & (pts[:, 2] > float(embodiment.base_exclusion_z_min_m))
    )
    pts = pts[not_base]
    if pts.shape[0] == 0:
        return pts

    cap_r = max(0.11, float(embodiment.forearm_capsule_radius_m))
    arms: List[Tuple[np.ndarray, float, bool]] = [(T_tcp, float(shoulder_y_m), bool(holding))]
    if extra_arms:
        for T_ex, sh_y_ex, hold_ex in extra_arms:
            if T_ex is not None:
                arms.append((T_ex, float(sh_y_ex), bool(hold_ex)))

    for T_a, sh_y, a_holding in arms:
        pts = _filter_gripper_points(
            pts,
            T_a,
            holding=a_holding,
            R_hand_to_tool=embodiment.R_hand_to_tool,
            embodiment=embodiment,
        )
        if pts.shape[0] == 0:
            return pts
        T = np.asarray(T_a, dtype=np.float64).reshape(4, 4)
        tcp_pos = T[:3, 3]
        R_tool = _tool_rotation_from_tcp(T[:3, :3], embodiment.R_hand_to_tool)
        p_loc = (pts - tcp_pos) @ R_tool
        keep = ~(
            (p_loc[:, 2] <= -0.02)
            & (p_loc[:, 2] >= -0.35)
            & (np.hypot(p_loc[:, 0], p_loc[:, 1]) < 0.11)
        )
        p0 = np.array([0.0, float(sh_y), float(embodiment.shoulder_z_m)], dtype=np.float64)
        p1 = tcp_pos - 0.10 * R_tool[:, 2]
        seg = p1 - p0
        seg_len2 = float(np.dot(seg, seg))
        if seg_len2 > 1e-6:
            t = np.clip(((pts - p0) @ seg) / seg_len2, 0.0, 1.0)
            closest = p0 + t[:, None] * seg[None, :]
            dist_cap = np.linalg.norm(pts - closest, axis=1)
            keep &= dist_cap >= cap_r
        pts = pts[keep]
        if pts.shape[0] == 0:
            return pts
    return pts


def _aabb_iou_3d(
    bmin1: np.ndarray,
    bmax1: np.ndarray,
    bmin2: np.ndarray,
    bmax2: np.ndarray,
) -> float:
    lo = np.maximum(bmin1, bmin2)
    hi = np.minimum(bmax1, bmax2)
    inter = np.maximum(0.0, hi - lo)
    vol_inter = float(inter[0] * inter[1] * inter[2])
    if vol_inter <= 0.0:
        return 0.0
    d1 = np.maximum(0.0, bmax1 - bmin1)
    d2 = np.maximum(0.0, bmax2 - bmin2)
    vol_u = float(d1[0] * d1[1] * d1[2]) + float(d2[0] * d2[1] * d2[2]) - vol_inter
    return vol_inter / max(vol_u, 1e-12)


def _merge_two_view_clouds(
    pts_pri: np.ndarray,
    pts_wri: np.ndarray,
    *,
    pri_clipped: bool = False,
    wri_clipped: bool = False,
    voxel_m: float = 0.003,
) -> np.ndarray:
    """Merge primary and wrist point clouds without letting border-clipped slivers chop full views."""
    p1 = np.asarray(pts_pri, dtype=np.float64).reshape(-1, 3)
    p2 = np.asarray(pts_wri, dtype=np.float64).reshape(-1, 3)
    if p2.shape[0] < 12:
        return _voxel_downsample(p1, voxel_m)
    if p1.shape[0] < 12:
        return _voxel_downsample(p2, voxel_m)
    bmin1, bmax1 = np.percentile(p1, 3, axis=0), np.percentile(p1, 97, axis=0)
    bmin2, bmax2 = np.percentile(p2, 3, axis=0), np.percentile(p2, 97, axis=0)
    span1_xy = float(max(bmax1[0] - bmin1[0], bmax1[1] - bmin1[1]))
    span2_xy = float(max(bmax2[0] - bmin2[0], bmax2[1] - bmin2[1]))

    if wri_clipped and not pri_clipped:
        gate = (
            (p2[:, 0] >= bmin1[0] - 0.02) & (p2[:, 0] <= bmax1[0] + 0.02)
            & (p2[:, 1] >= bmin1[1] - 0.02) & (p2[:, 1] <= bmax1[1] + 0.02)
            & (p2[:, 2] >= bmin1[2] - 0.03) & (p2[:, 2] <= bmax1[2] + 0.03)
        )
        p2_add = p2[gate]
        if p2_add.shape[0] == 0:
            return _voxel_downsample(p1, voxel_m)
        return _voxel_downsample(np.concatenate([p1, p2_add], axis=0), voxel_m=voxel_m)

    p1_keep, p2_keep = p1, p2
    if (not wri_clipped) and span1_xy > 0.14 and span2_xy < 0.85 * span1_xy:
        gate = (
            (p1[:, 0] >= bmin2[0] - 0.035) & (p1[:, 0] <= bmax2[0] + 0.035)
            & (p1[:, 1] >= bmin2[1] - 0.035) & (p1[:, 1] <= bmax2[1] + 0.035)
            & (p1[:, 2] >= bmin2[2] - 0.045) & (p1[:, 2] <= bmax2[2] + 0.045)
        )
        if np.any(gate):
            p1_keep = p1[gate]
    elif (not pri_clipped) and span2_xy > 0.14 and span1_xy < 0.85 * span2_xy:
        gate = (
            (p2[:, 0] >= bmin1[0] - 0.035) & (p2[:, 0] <= bmax1[0] + 0.035)
            & (p2[:, 1] >= bmin1[1] - 0.035) & (p2[:, 1] <= bmax1[1] + 0.035)
            & (p2[:, 2] >= bmin1[2] - 0.045) & (p2[:, 2] <= bmax1[2] + 0.045)
        )
        if np.any(gate):
            p2_keep = p2[gate]
    fused = np.concatenate([p1_keep, p2_keep], axis=0)
    return _voxel_downsample(fused, voxel_m=voxel_m)


def _robust_bbox(pts: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    bmin = np.percentile(pts, 3, axis=0)
    bmax = np.percentile(pts, 97, axis=0)
    return 0.5 * (bmin + bmax), bmax - bmin, bmin


def _trim_depth_outliers(pts: np.ndarray) -> np.ndarray:
    """Keep points within 3%–97% percentile box + small padding to drop mask-edge bleed."""
    if pts.shape[0] < 16:
        return pts
    lo = np.percentile(pts, 4, axis=0) - 0.015
    hi = np.percentile(pts, 96, axis=0) + 0.015
    keep = np.all((pts >= lo) & (pts <= hi), axis=1)
    return pts[keep] if int(np.count_nonzero(keep)) >= 10 else pts


def _make_tool_frame(approach_axis: np.ndarray, ref_up: Optional[np.ndarray] = None) -> np.ndarray:
    """Build right-handed gripper rotation matrix with local ``+Z == approach_axis``."""
    z = np.asarray(approach_axis, dtype=np.float64).reshape(3)
    z = z / max(float(np.linalg.norm(z)), 1e-12)
    up = np.array([0.0, 0.0, 1.0], dtype=np.float64) if ref_up is None else np.asarray(ref_up, dtype=np.float64)
    if abs(float(np.dot(z, up))) > 0.92:
        up = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    y = np.cross(z, up)
    y = y / max(float(np.linalg.norm(y)), 1e-12)
    x = np.cross(y, z)
    x = x / max(float(np.linalg.norm(x)), 1e-12)
    return np.column_stack([x, y, z])


def _estimate_handle_bar_axis(obj_pts_base: Optional[np.ndarray], n_out: np.ndarray) -> Optional[np.ndarray]:
    """Estimate principal handle-bar axis in the tangent plane perpendicular to horizontal ``n_out``."""
    if obj_pts_base is None:
        return None
    pts = np.asarray(obj_pts_base, dtype=np.float64).reshape(-1, 3)
    if pts.shape[0] < 8:
        return None
    n_xy = np.array([float(n_out[0]), float(n_out[1]), 0.0], dtype=np.float64)
    n_norm = float(np.linalg.norm(n_xy))
    if n_norm < 1e-6:
        return None
    z = -(n_xy / n_norm)
    up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    t_h = np.cross(z, up)
    th_n = float(np.linalg.norm(t_h))
    if th_n < 1e-6:
        return None
    t_h = t_h / th_n
    t_v = np.cross(t_h, z)
    t_v = t_v / max(float(np.linalg.norm(t_v)), 1e-12)
    centered = pts - np.mean(pts, axis=0, keepdims=True)
    uv = np.column_stack([centered @ t_h, centered @ t_v])
    cov = (uv.T @ uv) / max(1, uv.shape[0])
    evals, evecs = np.linalg.eigh(cov)
    if float(evals[1]) / max(float(evals[0]), 1e-8) < 2.2:
        return None
    v_bar = float(evecs[0, 1]) * t_h + float(evecs[1, 1]) * t_v
    vn = float(np.linalg.norm(v_bar))
    if vn < 1e-6:
        return None
    return v_bar / vn


def _make_handle_tool_frames(
    approach_axis: np.ndarray,
    bar_axis: Optional[np.ndarray],
    R_hand_to_tool: Optional[Sequence[Sequence[float]]] = None,
) -> List[np.ndarray]:
    """Return 180-deg-symmetric TCP rotation candidates whose jaw axis (+X) straddles across ``bar_axis``."""
    z = np.asarray(approach_axis, dtype=np.float64).reshape(3)
    z = z / max(float(np.linalg.norm(z)), 1e-12)
    R_ht = (
        np.eye(3, dtype=np.float64)
        if R_hand_to_tool is None
        else np.asarray(R_hand_to_tool, dtype=np.float64).reshape(3, 3)
    )
    tool_frames: List[np.ndarray] = []
    if bar_axis is not None:
        b = np.asarray(bar_axis, dtype=np.float64).reshape(3)
        bar_proj = b - float(np.dot(b, z)) * z
        bn = float(np.linalg.norm(bar_proj))
        if bn >= 1e-4:
            y_ax = bar_proj / bn
            x_ax = np.cross(y_ax, z)
            xn = float(np.linalg.norm(x_ax))
            if xn >= 1e-6:
                x_ax = x_ax / xn
                R_tool = np.column_stack([x_ax, y_ax, z])
                if float(np.linalg.det(R_tool)) < 0.0:
                    x_ax = -x_ax
                    R_tool = np.column_stack([x_ax, y_ax, z])
                R_tool_flip = np.column_stack([-x_ax, -y_ax, z])
                tool_frames = [R_tool, R_tool_flip]
    if not tool_frames:
        R0 = _make_tool_frame(z)
        tool_frames = [R0, R0 @ np.diag([-1.0, -1.0, 1.0])]
    return [R_t @ R_ht.T for R_t in tool_frames]


def _rodrigues_rot(axis: np.ndarray, angle_rad: float) -> np.ndarray:
    """Return 3x3 Rodrigues rotation matrix rotating by ``angle_rad`` around unit ``axis``."""
    u = np.asarray(axis, dtype=np.float64).reshape(3)
    n = float(np.linalg.norm(u))
    if n < 1e-12 or abs(angle_rad) < 1e-12:
        return np.eye(3, dtype=np.float64)
    u = u / n
    K = np.array([[0.0, -u[2], u[1]], [u[2], 0.0, -u[0]], [-u[1], u[0], 0.0]], dtype=np.float64)
    return np.eye(3, dtype=np.float64) + math.sin(angle_rad) * K + (1.0 - math.cos(angle_rad)) * (K @ K)


def _rot_align_vectors(u_from: np.ndarray, u_to: np.ndarray, max_rad: float = 0.32) -> np.ndarray:
    """Return minimal 3D Rodrigues rotation matrix mapping ``u_from`` toward ``u_to`` (clamped to ``max_rad``)."""
    a = np.asarray(u_from, dtype=np.float64).reshape(3)
    b = np.asarray(u_to, dtype=np.float64).reshape(3)
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na < 1e-8 or nb < 1e-8:
        return np.eye(3, dtype=np.float64)
    a = a / na
    b = b / nb
    cross = np.cross(a, b)
    cn = float(np.linalg.norm(cross))
    dot = float(np.clip(np.dot(a, b), -1.0, 1.0))
    if cn < 1e-6:
        return np.eye(3, dtype=np.float64)
    ang = min(float(max_rad), math.atan2(cn, dot))
    if ang <= 1e-6:
        return np.eye(3, dtype=np.float64)
    axis = cross / cn
    kx, ky, kz = axis.tolist()
    K = np.array([[0.0, -kz, ky], [kz, 0.0, -kx], [-ky, kx, 0.0]], dtype=np.float64)
    return np.eye(3, dtype=np.float64) + math.sin(ang) * K + (1.0 - math.cos(ang)) * (K @ K)


def _estimate_outward_normal_xy(
    obj_pts_base: np.ndarray,
    obj_center: np.ndarray,
    cam_pos: np.ndarray,
    scene_pts_base: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Estimate unit horizontal outward normal: cabinet mass ref first, then PCA minor axis for handles."""
    to_cam = np.array([cam_pos[0] - obj_center[0], cam_pos[1] - obj_center[1]], dtype=np.float64)
    if float(np.linalg.norm(to_cam)) < 1e-4:
        to_cam = np.array([-1.0, 0.0], dtype=np.float64)
    to_cam /= float(np.linalg.norm(to_cam))

    # Compute direction away from strictly elevated neighboring cabinet mass first so
    # side-facing drawer handles never flip inward toward the camera.
    ref_dir: Optional[np.ndarray] = None
    if scene_pts_base is not None and scene_pts_base.shape[0] >= 30:
        sc = np.asarray(scene_pts_base, dtype=np.float64).reshape(-1, 3)
        table_z = float(np.percentile(sc[:, 2], 15))
        if obj_pts_base is not None and obj_pts_base.shape[0] >= 6:
            z_lo = max(table_z + 0.05, float(np.percentile(obj_pts_base[:, 2], 5)) + 0.03)
            z_hi = float(np.percentile(obj_pts_base[:, 2], 95)) + 0.18
        else:
            z_lo = max(table_z + 0.05, float(obj_center[2]) - 0.02)
            z_hi = float(obj_center[2]) + 0.18
        d_xy = np.linalg.norm(sc[:, :2] - obj_center[:2], axis=1)
        band = (sc[:, 2] >= z_lo) & (sc[:, 2] <= z_hi) & (d_xy >= 0.06) & (d_xy <= 0.36)
        nbr = sc[band]
        if nbr.shape[0] >= 10 and obj_pts_base is not None and obj_pts_base.shape[0] >= 6:
            tree = cKDTree(np.asarray(obj_pts_base, dtype=np.float64).reshape(-1, 3))
            dists, _ = tree.query(nbr, k=1)
            nbr = nbr[dists > 0.025]
        if nbr.shape[0] >= 25:
            away_mass = np.asarray(obj_center[:2], dtype=np.float64) - np.mean(nbr[:, :2], axis=0)
            m_norm = float(np.linalg.norm(away_mass))
            if m_norm >= 0.04:
                ref_dir = away_mass / m_norm

    # Elongated handle/front edge: PCA minor axis oriented away from cabinet mass (fallback to_cam).
    if obj_pts_base is not None and obj_pts_base.shape[0] >= 12:
        xy = obj_pts_base[:, :2] - np.mean(obj_pts_base[:, :2], axis=0, keepdims=True)
        cov = xy.T @ xy / max(1, xy.shape[0])
        vals, vecs = np.linalg.eigh(cov)
        if vals[1] > 2.2 * max(vals[0], 1e-8):
            n_cand = vecs[:, 0].copy()
            orient_ref = ref_dir if ref_dir is not None else to_cam
            if float(np.dot(n_cand, orient_ref)) < 0.0:
                n_cand = -n_cand
            return np.array([n_cand[0], n_cand[1], 0.0], dtype=np.float64)

    if ref_dir is not None:
        return np.array([ref_dir[0], ref_dir[1], 0.0], dtype=np.float64)
    return np.array([to_cam[0], to_cam[1], 0.0], dtype=np.float64)


def _camera_horizontal_axes(T_base_cam_cv: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Return unit 2D ``(right_xy, away_xy)`` axes in ``robot0_base`` aligned with the camera image."""
    T = np.asarray(T_base_cam_cv, dtype=np.float64).reshape(4, 4)
    right_xy = T[:2, 0].copy()
    r_norm = float(np.linalg.norm(right_xy))
    if r_norm < 1e-4:
        right_xy = np.array([0.0, 1.0], dtype=np.float64)
    else:
        right_xy /= r_norm

    away_xy = T[:2, 2].copy()
    away_xy = away_xy - float(np.dot(away_xy, right_xy)) * right_xy
    a_norm = float(np.linalg.norm(away_xy))
    if a_norm < 1e-4:
        away_xy = np.array([-right_xy[1], right_xy[0]], dtype=np.float64)
    else:
        away_xy /= a_norm
    return right_xy, away_xy


def _find_free_place_xy(
    dest: "TrackedObj",
    scene_pts_base: np.ndarray,
    tcp_pos: np.ndarray,
    held_xy: float,
    mode: str,
    occupied_xys: Optional[Sequence[np.ndarray]] = None,
    prefer_side_y: float = 0.0,
) -> Tuple[float, float, bool]:
    """Pick an unoccupied XY spot inside a wide destination footprint when center is occupied."""
    cx0, cy0 = float(dest.center[0]), float(dest.center[1])
    if (
        float(max(dest.size[0], dest.size[1])) < 0.12
        or dest.pts_base is None
        or dest.pts_base.shape[0] < 6
    ):
        return cx0, cy0, False

    bmin_xy = np.percentile(dest.pts_base[:, :2], 5, axis=0)
    bmax_xy = np.percentile(dest.pts_base[:, :2], 95, axis=0)
    occ_list: List[np.ndarray] = []
    if occupied_xys:
        for raw_xy in occupied_xys:
            op = np.asarray(raw_xy, dtype=np.float64).reshape(-1)[:2]
            if op.shape[0] == 2 and np.all(np.isfinite(op)):
                if np.all((op >= bmin_xy - 0.02) & (op <= bmax_xy + 0.02)):
                    occ_list.append(op)

    has_scene = scene_pts_base is not None and scene_pts_base.shape[0] >= 30
    if (not has_scene) and (not occ_list):
        return cx0, cy0, False

    if mode == "on":
        surf_z = float(np.percentile(dest.pts_base[:, 2], 70))
    else:
        surf_z = float(dest.bottom_z) + 0.02

    dest_h = float(dest.size[2])
    is_tall_into = mode == "into" and dest_h >= 0.10
    elev = np.zeros((0, 3), dtype=np.float64)
    if has_scene:
        pts = np.asarray(scene_pts_base, dtype=np.float64).reshape(-1, 3)
        if is_tall_into:
            # Tall open-top container (e.g. basket with overhead crossbar handle):
            # inspect strictly inside the mouth above floor so handle bars shift the drop spot.
            in_xy = np.all((pts[:, :2] >= bmin_xy + 0.02) & (pts[:, :2] <= bmax_xy - 0.02), axis=1)
            in_z = (pts[:, 2] >= float(dest.bottom_z) + 0.05) & (pts[:, 2] <= float(dest.top_z) + 0.03)
        else:
            in_xy = np.all((pts[:, :2] >= bmin_xy - 0.02) & (pts[:, :2] <= bmax_xy + 0.02), axis=1)
            in_z = (pts[:, 2] > surf_z + 0.030) & (pts[:, 2] < surf_z + 0.25)
        far_tcp = np.linalg.norm(pts - np.asarray(tcp_pos, dtype=np.float64).reshape(3), axis=1) > max(
            0.09, 0.5 * float(held_xy) + 0.04
        )
        elev = pts[in_xy & in_z & far_tcp]
    if elev.shape[0] == 0 and (not occ_list):
        return cx0, cy0, False

    r_chk = max(0.038, 0.45 * float(held_xy))
    center_xy = np.array([cx0, cy0], dtype=np.float64)
    center_cnt = (
        int(np.count_nonzero(np.linalg.norm(elev[:, :2] - center_xy, axis=1) <= r_chk))
        if elev.shape[0] > 0
        else 0
    )
    center_occ_thresh = max(0.05, 0.75 * float(held_xy))
    center_occ_hit = any(float(np.linalg.norm(op - center_xy)) < center_occ_thresh for op in occ_list)
    cnt_thresh = 8 if is_tall_into else 12
    if center_cnt <= cnt_thresh and (not center_occ_hit):
        return cx0, cy0, False

    span = np.maximum(bmax_xy - bmin_xy, 1e-4)
    inset = np.minimum(0.038, 0.22 * span) if is_tall_into else np.minimum(0.04, 0.20 * span)
    lo = bmin_xy + inset
    hi = bmax_xy - inset
    nx, ny = (5, 3) if float(span[0]) >= float(span[1]) else (3, 5)
    xs = np.linspace(float(lo[0]), float(hi[0]), nx)
    ys = np.linspace(float(lo[1]), float(hi[1]), ny)
    min_sep = max(0.065, 0.85 * float(held_xy))
    best_key: Optional[Tuple[int, int, float]] = None
    best_xy = (cx0, cy0)
    for gx in xs:
        for gy in ys:
            cand = np.array([gx, gy], dtype=np.float64)
            cnt = (
                int(np.count_nonzero(np.linalg.norm(elev[:, :2] - cand, axis=1) <= r_chk))
                if elev.shape[0] > 0
                else 0
            )
            min_d_occ = min((float(np.linalg.norm(cand - op)) for op in occ_list), default=1.0)
            occ_penalty = 0 if ((not occ_list) or min_d_occ >= min_sep) else 1
            dist = float(np.linalg.norm(cand - center_xy))
            tie = -min(min_d_occ, 0.14) - 0.02 * float(prefer_side_y) * (float(gy) - cy0) + 0.25 * dist
            key = (cnt, occ_penalty, tie)
            if best_key is None or key < best_key:
                best_key = key
                best_xy = (float(gx), float(gy))
    shifted = bool(np.linalg.norm(np.array(best_xy) - center_xy) > 0.01)
    return best_xy[0], best_xy[1], shifted


def _decode_rgbd_npz(blob: bytes) -> dict:
    with np.load(io.BytesIO(blob), allow_pickle=False) as z:
        rgb = np.asarray(z["rgb"], dtype=np.uint8)
        depth_mm = np.asarray(z["depth"], dtype=np.float64)
        fovy = float(z["fovy"])
        hdr = json.loads(str(z["header"])) if "header" in z else {}
    return {"rgb": rgb, "depth": depth_mm / 1000.0, "fovy": fovy, "header": hdr}


def _png_bytes(rgb: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(np.asarray(rgb, dtype=np.uint8)).save(buf, format="PNG")
    return buf.getvalue()


def _compute_obj_pca_axes(
    pts_base: Optional[np.ndarray],
) -> Tuple[Optional[np.ndarray], Optional[float], float, Optional[np.ndarray]]:
    """Compute 2D horizontal major axis, yaw (deg in (-90,90]), elongation, and 3D surface normal."""
    major_xy: Optional[np.ndarray] = None
    yaw_deg: Optional[float] = None
    elong = 1.0
    surf_norm: Optional[np.ndarray] = None
    if pts_base is None:
        return major_xy, yaw_deg, elong, surf_norm
    pts = np.asarray(pts_base, dtype=np.float64).reshape(-1, 3)
    if pts.shape[0] >= 10:
        xy = pts[:, :2] - np.mean(pts[:, :2], axis=0, keepdims=True)
        cov2 = (xy.T @ xy) / float(pts.shape[0])
        evals2, evecs2 = np.linalg.eigh(cov2)
        ratio2 = float(evals2[1]) / max(float(evals2[0]), 1e-8)
        elong = math.sqrt(max(ratio2, 1.0))
        if ratio2 >= 1.35:
            u = evecs2[:, 1].copy()
            un = float(np.linalg.norm(u))
            if un > 1e-6:
                u /= un
                if u[0] < 0.0 or (abs(u[0]) < 1e-9 and u[1] < 0.0):
                    u = -u
                major_xy = u
                yaw_deg = round(math.degrees(math.atan2(float(u[1]), float(u[0]))), 1)
    if pts.shape[0] >= 12:
        c3 = pts - np.mean(pts, axis=0, keepdims=True)
        cov3 = (c3.T @ c3) / float(pts.shape[0])
        evals3, evecs3 = np.linalg.eigh(cov3)
        if float(evals3[0]) / max(float(evals3[1]), 1e-8) <= 0.25:
            n = evecs3[:, 0].copy()
            nn = float(np.linalg.norm(n))
            if nn > 1e-6:
                n /= nn
                if n[2] < 0.0:
                    n = -n
                surf_norm = n
    return major_xy, yaw_deg, float(elong), surf_norm


@dataclass
class TrackedObj:
    """Single open-vocab object tracked in ``robot0_base`` frame."""

    id: int
    label: str
    score: float
    center: np.ndarray  # (3,)
    size: np.ndarray  # (3,)
    top_z: float
    bottom_z: float
    pts_base: np.ndarray  # (N, 3)
    mask: np.ndarray  # (H, W) bool
    box_xyxy: Tuple[int, int, int, int]
    labels: Dict[str, float] = field(default_factory=dict)
    img_xy: Tuple[float, float] = (0.5, 0.5)
    views: Tuple[str, ...] = ("agentview",)
    primary_projected: bool = False
    has_primary_box: bool = True
    wrist_mask: Optional[np.ndarray] = None
    wrist_box_xyxy: Optional[Tuple[int, int, int, int]] = None
    wrist_img_xy: Optional[Tuple[float, float]] = None
    extra_boxes_xyxy: Dict[str, Tuple[int, int, int, int]] = field(default_factory=dict)
    primary_clipped: bool = False
    wrist_clipped: bool = False
    is_hollow: bool = False
    sticky_grounded: bool = False
    missed_obs: int = 0
    major_axis_xy: Optional[np.ndarray] = None
    axis_yaw_deg: Optional[float] = None
    elongation: float = 1.0
    surface_normal: Optional[np.ndarray] = None

    def to_summary(self) -> dict:
        out = {
            "id": self.id,
            "label": self.label,
            "score": round(float(self.score), 3),
            "pos": [round(float(v), 3) for v in self.center],
            "size": [round(float(v), 3) for v in self.size],
            "top_z": round(float(self.top_z), 3),
            "bottom_z": round(float(self.bottom_z), 3),
            "n_pts": int(self.pts_base.shape[0]),
            "img_xy": [round(float(self.img_xy[0]), 2), round(float(self.img_xy[1]), 2)],
            "views": list(self.views),
        }
        if self.axis_yaw_deg is not None:
            out["axis_yaw_deg"] = float(self.axis_yaw_deg)
            out["elongation"] = round(float(self.elongation), 2)
        return out


def _is_floor_slice(o_pts: np.ndarray, scene_pts_base: Optional[np.ndarray]) -> bool:
    """Reject wide, ultra-thin bare floor/tabletop slices accidentally segmented by box/point prompts."""
    pts = np.asarray(o_pts, dtype=np.float64).reshape(-1, 3)
    if pts.shape[0] < 10:
        return False
    bmin = np.percentile(pts, 3, axis=0)
    bmax = np.percentile(pts, 97, axis=0)
    size = bmax - bmin
    if float(size[2]) >= 0.012 or float(max(size[0], size[1])) <= 0.20:
        return False
    if scene_pts_base is not None and scene_pts_base.shape[0] >= 50:
        floor_z = float(np.percentile(scene_pts_base[:, 2], 25))
        return bool(float(bmax[2]) <= floor_z + 0.015)
    return True


def _resize_mask_to(mask: np.ndarray, shape_hw: Tuple[int, int]) -> Optional[np.ndarray]:
    m_arr = np.asarray(mask, dtype=bool)
    if m_arr.ndim != 2 or m_arr.size == 0:
        return None
    if m_arr.shape == shape_hw:
        return m_arr
    m_img = Image.fromarray(m_arr.astype(np.uint8) * 255).resize((shape_hw[1], shape_hw[0]), Image.NEAREST)
    return np.asarray(m_img, dtype=np.uint8) > 127


def render_coord_grid(
    rgb: np.ndarray,
    objs: Sequence[TrackedObj] = (),
    *,
    min_side: int = 384,
) -> np.ndarray:
    """Render normalized ``0..1000`` coordinate grid overlay for VLM coarse box/point grounding."""
    img = Image.fromarray(np.asarray(rgb, dtype=np.uint8).copy())
    h0, w0 = img.height, img.width
    scale = 1.0
    if int(min_side) > 0 and max(h0, w0) > 0 and max(h0, w0) < int(min_side):
        scale = float(min_side) / float(max(h0, w0))
        img = img.resize(
            (max(1, int(round(w0 * scale))), max(1, int(round(h0 * scale)))),
            Image.BILINEAR,
        )
    draw = ImageDraw.Draw(img)
    w, h = img.width, img.height
    for tick in range(0, 1000, 100):
        x = int(round(w * tick / 1000.0))
        y = int(round(h * tick / 1000.0))
        if tick > 0:
            draw.line([(x, 0), (x, h - 1)], fill=(210, 210, 210), width=1)
            draw.line([(0, y), (w - 1, y)], fill=(210, 210, 210), width=1)
        draw.rectangle([x + 1, 1, x + 24, 12], fill=(20, 20, 20))
        draw.text((x + 2, 1), str(tick), fill=(255, 235, 90))
        if tick > 0:
            draw.rectangle([1, y + 1, 24, y + 12], fill=(20, 20, 20))
            draw.text((2, y + 1), str(tick), fill=(255, 235, 90))
    for o in objs:
        if not o.has_primary_box:
            continue
        x0, y0, x1, y1 = o.box_xyxy
        if scale != 1.0:
            x0, y0, x1, y1 = (
                int(round(x0 * scale)),
                int(round(y0 * scale)),
                int(round(x1 * scale)),
                int(round(y1 * scale)),
            )
        col = _SOM_PALETTE[o.id % len(_SOM_PALETTE)]
        draw.rectangle([x0, y0, x1, y1], outline=col, width=2)
        tag = f"[{o.id}]"
        ty0 = max(0, y0 - 12)
        draw.rectangle([x0, ty0, min(w - 1, x0 + max(20, len(tag) * 7 + 4)), max(ty0 + 12, y0)], fill=col)
        draw.text((x0 + 2, ty0 + 1), tag, fill=(10, 10, 10))
    return np.asarray(img, dtype=np.uint8)


def render_som_image(
    rgb: np.ndarray,
    objs: Sequence[TrackedObj],
    *,
    use_wrist: bool = False,
    cam_name: Optional[str] = None,
    min_side: int = 0,
) -> np.ndarray:
    """Render clean Set-of-Mark overlay with true-color pixels, colored boxes, and ``[id]`` tags."""
    img = Image.fromarray(np.asarray(rgb, dtype=np.uint8).copy())
    h0, w0 = img.height, img.width
    scale = 1.0
    if int(min_side) > 0 and max(h0, w0) > 0 and max(h0, w0) < int(min_side):
        scale = float(min_side) / float(max(h0, w0))
        img = img.resize(
            (max(1, int(round(w0 * scale))), max(1, int(round(h0 * scale)))),
            Image.BILINEAR,
        )
    draw = ImageDraw.Draw(img)
    h, w = img.height, img.width
    placed_rects: List[Tuple[int, int, int, int]] = []

    def _overlaps(r: Tuple[int, int, int, int]) -> bool:
        rx0, ry0, rx1, ry1 = r
        for px0, py0, px1, py1 in placed_rects:
            if rx0 < px1 and rx1 > px0 and ry0 < py1 and ry1 > py0:
                return True
        return False

    for o in objs:
        if cam_name is not None:
            ebox = o.extra_boxes_xyxy.get(cam_name)
            if ebox is None:
                continue
            x0, y0, x1, y1 = ebox
            tag = f"[{o.id}]"
        elif use_wrist:
            if o.wrist_box_xyxy is None:
                continue
            x0, y0, x1, y1 = o.wrist_box_xyxy
            tag = f"[{o.id}]"
        else:
            if not o.has_primary_box:
                continue
            x0, y0, x1, y1 = o.box_xyxy
            tag = f"[{o.id}]*" if o.primary_projected else f"[{o.id}]"
        if scale != 1.0:
            x0 = int(round(x0 * scale))
            y0 = int(round(y0 * scale))
            x1 = int(round(x1 * scale))
            y1 = int(round(y1 * scale))
        col = _SOM_PALETTE[o.id % len(_SOM_PALETTE)]
        draw.rectangle([x0, y0, x1, y1], outline=col, width=2)
        tw = max(20, 7 * len(tag) + 6)
        th = 14
        candidates = [
            (x0, y0 - th),
            (x0, y1 + 2),
            (x1 - tw, y0 - th),
            (x1 - tw, y1 + 2),
        ]
        best_rect = None
        for cx, cy in candidates:
            rx0 = max(2, min(cx, w - tw - 1))
            ry0 = max(2, min(cy, h - th - 1))
            cand = (rx0, ry0, rx0 + tw, ry0 + th)
            if best_rect is None:
                best_rect = cand
            if not _overlaps(cand):
                best_rect = cand
                break
        rx0, ry0, rx1, ry1 = best_rect
        placed_rects.append(best_rect)
        draw.rectangle([rx0, ry0, rx1, ry1], fill=col)
        draw.text((rx0 + 3, ry0 + 1), tag, fill=(15, 15, 15))
    return np.asarray(img, dtype=np.uint8)


def render_crop_grid(
    rgb: np.ndarray,
    objs: Sequence[TrackedObj],
    *,
    wrist_rgb: Optional[np.ndarray] = None,
    extra_rgbs: Optional[Dict[str, np.ndarray]] = None,
    cell_px: int = 160,
    max_cols: int = 4,
) -> Optional[np.ndarray]:
    """Tile zoomed crops of every tracked object with ``[id] label`` headers for VLM verification."""
    if not objs:
        return None
    arr = np.asarray(rgb, dtype=np.uint8)
    h, w = arr.shape[:2]
    src = Image.fromarray(arr)
    w_src = Image.fromarray(np.asarray(wrist_rgb, dtype=np.uint8)) if wrist_rgb is not None else None
    e_srcs = (
        {k: Image.fromarray(np.asarray(v, dtype=np.uint8)) for k, v in extra_rgbs.items() if v is not None}
        if extra_rgbs
        else {}
    )
    n = len(objs)
    cols = max(1, min(int(max_cols), n))
    rows = int(math.ceil(n / cols))
    header_h = 20
    tile_h = int(cell_px) + header_h
    tile_w = int(cell_px)
    grid = Image.new("RGB", (cols * tile_w, rows * tile_h), (24, 24, 24))
    draw = ImageDraw.Draw(grid)
    for idx, o in enumerate(objs):
        r, c = divmod(idx, cols)
        use_w = False
        if w_src is not None and o.wrist_box_xyxy is not None:
            px0, py0, px1, py1 = o.box_xyxy
            wx0, wy0, wx1, wy1 = o.wrist_box_xyxy
            pb = max(px1 - px0, py1 - py0)
            wb = max(wx1 - wx0, wy1 - wy0)
            pb_small = max(8, int(round(0.06 * max(h, w))))
            wb_good = max(12, int(round(0.09 * max(w_src.height, w_src.width))))
            if (not o.has_primary_box) or o.primary_projected or (pb < pb_small and wb >= wb_good):
                use_w = True
        extra_pick: Optional[Tuple[Image.Image, Tuple[int, int, int, int]]] = None
        if (not use_w) and ((not o.has_primary_box) or o.primary_projected) and e_srcs and o.extra_boxes_xyxy:
            for ecam, ebox in o.extra_boxes_xyxy.items():
                if ecam in e_srcs:
                    extra_pick = (e_srcs[ecam], ebox)
                    break
        if use_w and w_src is not None and o.wrist_box_xyxy is not None:
            img_use = w_src
            ih, iw = img_use.height, img_use.width
            x0, y0, x1, y1 = o.wrist_box_xyxy
        elif extra_pick is not None:
            img_use, (x0, y0, x1, y1) = extra_pick
            ih, iw = img_use.height, img_use.width
        else:
            img_use = src
            ih, iw = h, w
            x0, y0, x1, y1 = o.box_xyxy
        bw, bh = max(1, x1 - x0), max(1, y1 - y0)
        pad_x = max(3, int(round(0.18 * bw)))
        pad_y = max(3, int(round(0.18 * bh)))
        cx0 = max(0, x0 - pad_x)
        cy0 = max(0, y0 - pad_y)
        cx1 = min(iw, x1 + pad_x)
        cy1 = min(ih, y1 + pad_y)
        crop = img_use.crop((cx0, cy0, cx1, cy1)).resize((tile_w, int(cell_px)), Image.LANCZOS)
        gx, gy = c * tile_w, r * tile_h
        col = _SOM_PALETTE[o.id % len(_SOM_PALETTE)]
        draw.rectangle([gx, gy, gx + tile_w - 1, gy + header_h - 1], fill=col)
        tag = f"[{o.id}] {o.label}"
        draw.text((gx + 4, gy + 4), tag[:24], fill=(15, 15, 15))
        grid.paste(crop, (gx, gy + header_h))
        draw.rectangle([gx, gy, gx + tile_w - 1, gy + tile_h - 1], outline=col, width=1)
    return np.asarray(grid, dtype=np.uint8)


# ---------------------------------------------------------------------------
# Direct 6-DoF HTTP client (bypasses planar_bridge.py completely)
# ---------------------------------------------------------------------------
class Direct6DoFPort:
    """Minimal HTTP client directly driving ``libero_port.py`` in 6-DoF TCP space."""

    active_arm: Optional[str] = None
    _trajectory_mode: bool = False

    def __init__(self, base_url: str, timeout_s: float = 180.0):
        self.base_url = base_url.rstrip("/")
        self.timeout_s = float(timeout_s)
        self.orientation_controllable: bool = True
        self.finger_qpos_mode: str = "opening_sum"
        self.max_width_m: float = 0.080
        self.min_hold_gap_m: float = FINGER_HOLD_GAP_M
        self.hold_feedback_mode: str = "finger_gap"
        self.step_dt_s: float = 0.05
        self.active_arm: Optional[str] = None
        self._trajectory_mode: bool = False
        self.last_move_info: dict = {}

    def _get(self, path: str, *, timeout: Optional[float] = None) -> bytes:
        with urllib.request.urlopen(f"{self.base_url}{path}", timeout=timeout or self.timeout_s) as r:
            return r.read()

    def _post(self, path: str, payload: dict, *, timeout: Optional[float] = None) -> dict:
        body = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            f"{self.base_url}{path}",
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=timeout or self.timeout_s) as r:
            return json.loads(r.read().decode("utf-8"))

    def identity(self) -> dict:
        return json.loads(self._get("/identity", timeout=20.0).decode("utf-8"))

    def proprioception(self) -> dict:
        return json.loads(self._get("/sensors/proprioception", timeout=60.0).decode("utf-8"))

    def kinematics(self) -> dict:
        return json.loads(self._get("/sensors/kinematics", timeout=60.0).decode("utf-8"))

    def rgbd(self, camera: str = "agentview") -> dict:
        return _decode_rgbd_npz(self._get(f"/sensors/rgbd?camera={camera}", timeout=self.timeout_s))

    def command(self, cmd: dict) -> dict:
        payload = dict(cmd)
        if self.active_arm and "arm" not in payload and "arms" not in payload:
            payload["arm"] = self.active_arm
        return self._post("/command", payload, timeout=max(180.0, self.timeout_s))

    def step(self, seconds: Optional[float] = None) -> float:
        dt = self.step_dt_s if seconds is None else float(seconds)
        res = self._post("/clock/wait", {"seconds": float(dt), "timeoutS": 235.0}, timeout=240.0)
        return float(res["t"])

    def ik_check(self, chains: list, **kwargs) -> Optional[dict]:
        payload = {"chains": chains, **kwargs}
        if self.active_arm and "arm" not in payload:
            payload["arm"] = self.active_arm
        try:
            return self._post("/ik", payload, timeout=90.0)
        except Exception:
            return None

    def tcp_pose(self, prop: Optional[dict] = None) -> np.ndarray:
        p = prop if prop is not None else self.proprioception()
        if self.active_arm and isinstance(p.get("arms"), dict):
            arm_d = p["arms"].get(self.active_arm)
            if isinstance(arm_d, dict) and arm_d.get("tcp_root") is not None:
                arr_a = np.asarray(arm_d["tcp_root"], dtype=np.float64)
                if arr_a.shape == (4, 4) and np.all(np.isfinite(arr_a)):
                    return arr_a
        raw = p.get("tcp")
        if raw is not None:
            arr = np.asarray(raw, dtype=np.float64)
            if arr.shape == (4, 4) and np.all(np.isfinite(arr)):
                return arr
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
        return np.asarray(json.loads(self._get("/tcp").decode("utf-8"))["tcp"], dtype=np.float64).reshape(4, 4)

    def odometry(self, prop: Optional[dict] = None) -> Optional[Tuple[float, float, float]]:
        """Read ``(x, y, yaw)`` mobile-base odometry if exposed by the port."""
        p = prop if prop is not None else self.proprioception()
        odom = p.get("odometry")
        if not isinstance(odom, dict):
            try:
                odom = json.loads(self._get("/sensors", timeout=10.0).decode("utf-8")).get("odometry")
            except Exception:
                return None
        if not isinstance(odom, dict) or not all(k in odom for k in ("x", "y", "yaw")):
            return None
        return float(odom["x"]), float(odom["y"]), float(odom["yaw"])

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
        """Command an omnidirectional mobile base to ``(x, y, yaw)`` until settled or stalled."""
        tgt_x, tgt_y, tgt_yaw = float(x), float(y), float(yaw)
        self.command({"base": [tgt_x, tgt_y, tgt_yaw]})
        prev = self.odometry()
        stall = 0
        settled = 0
        for _ in range(int(max_steps)):
            self.step(float(dt_s))
            cur = self.odometry()
            if cur is None:
                continue
            ep = math.hypot(tgt_x - cur[0], tgt_y - cur[1])
            ey = abs((tgt_yaw - cur[2] + math.pi) % (2.0 * math.pi) - math.pi)
            if ep <= float(tol_pos) and ey <= float(tol_yaw):
                settled += 1
                if settled >= 2:
                    return True
            else:
                settled = 0
            if prev is not None:
                dp = math.hypot(cur[0] - prev[0], cur[1] - prev[1])
                dy = abs((cur[2] - prev[2] + math.pi) % (2.0 * math.pi) - math.pi)
                if dp < 0.001 and dy < 0.003:
                    stall += 1
                    if stall >= 6:
                        return False
                else:
                    stall = 0
            prev = cur
        return False

    @staticmethod
    def finger_gap(
        prop: dict,
        *,
        mode: str = "opening_sum",
        max_width_m: float = 0.080,
        arm: Optional[str] = None,
    ) -> float:
        fq: Sequence[Any] = ()
        has_bimanual_map = isinstance(prop.get("arms"), dict) or isinstance(prop.get("grippers"), dict)
        if arm is not None and has_bimanual_map:
            # Strict per-arm lookup on bimanual ports: never fall back to legacy global gripper (left arm).
            if isinstance(prop.get("arms"), dict) and isinstance(prop["arms"].get(arm), dict):
                arm_d = prop["arms"][arm]
                if arm_d.get("finger_qpos"):
                    fq = arm_d["finger_qpos"]
                elif arm_d.get("gripper_width_m") is not None:
                    try:
                        w_val = float(arm_d["gripper_width_m"])
                        return w_val if math.isfinite(w_val) else float("nan")
                    except (TypeError, ValueError):
                        return float("nan")
            if (not fq) and isinstance(prop.get("grippers"), dict) and isinstance(prop["grippers"].get(arm), dict):
                fq = prop["grippers"][arm].get("fingerQpos") or ()
            if not fq:
                return float("nan")
        else:
            g_dict = prop.get("gripper")
            if isinstance(g_dict, dict):
                fq = g_dict.get("fingerQpos") or ()
                if not fq and g_dict.get("gripper_width_m") is not None:
                    try:
                        w_val = float(g_dict["gripper_width_m"])
                        return w_val if math.isfinite(w_val) else float("nan")
                    except (TypeError, ValueError):
                        return float("nan")
            if not fq:
                return float("nan")
        raw = sum(abs(float(q)) for q in fq)
        if not math.isfinite(raw):
            return float("nan")
        if str(mode).strip().lower() == "closing_sum":
            return max(0.0, float(max_width_m) - raw)
        return float(raw)

    @staticmethod
    def gripper_state(prop: dict, *, arm: Optional[str] = None) -> Optional[str]:
        has_bimanual_map = isinstance(prop.get("arms"), dict) or isinstance(prop.get("grippers"), dict)
        if arm is not None and has_bimanual_map:
            if isinstance(prop.get("grippers"), dict) and isinstance(prop["grippers"].get(arm), dict):
                st_a = prop["grippers"][arm].get("state")
                if st_a is not None:
                    return str(st_a)
            if isinstance(prop.get("arms"), dict) and isinstance(prop["arms"].get(arm), dict):
                closed_cmd = prop["arms"][arm].get("gripper_closed_cmd")
                if closed_cmd is not None:
                    return "closed" if bool(closed_cmd) else "open"
                gval = prop["arms"][arm].get("gripper_val")
                if gval is not None:
                    try:
                        gv = float(gval)
                        if math.isfinite(gv):
                            return "closed" if gv <= 0.5 else "open"
                    except (TypeError, ValueError):
                        pass
            return None
        st = (prop.get("gripper") or {}).get("state")
        return str(st) if st is not None else None

    @staticmethod
    def port_holding_bool(prop: dict, *, arm: Optional[str] = None) -> Tuple[Optional[bool], bool]:
        """Extract strict ``(holding_bool_or_None, holding_handle)`` from port proprioception."""
        if not isinstance(prop, dict):
            return None, False
        arm_map = prop.get("arms") if isinstance(prop.get("arms"), dict) else None
        grips_map = prop.get("grippers") if isinstance(prop.get("grippers"), dict) else None
        candidates: List[dict] = []
        if arm is not None and (arm_map is not None or grips_map is not None):
            akey = str(arm).strip()
            alow = akey.lower()
            aliases = [akey, alow]
            if alow == "left":
                aliases.extend(["L_link6", "L"])
            elif alow == "right":
                aliases.extend(["R_link6", "R"])
            if arm_map is not None:
                for k in aliases:
                    if isinstance(arm_map.get(k), dict):
                        candidates.append(arm_map[k])
                        break
            if grips_map is not None:
                for k in aliases:
                    if isinstance(grips_map.get(k), dict):
                        candidates.append(grips_map[k])
                        break
        else:
            if isinstance(prop.get("gripper"), dict):
                candidates.append(prop["gripper"])
            if grips_map is not None and len(grips_map) == 1:
                only = next(iter(grips_map.values()))
                if isinstance(only, dict):
                    candidates.append(only)
        h_bool: Optional[bool] = None
        h_handle = False
        for d in candidates:
            if h_bool is None and isinstance(d.get("holding"), bool):
                h_bool = bool(d["holding"])
            if d.get("holdingHandle") is True or d.get("holding_handle") is True:
                h_handle = True
        return h_bool, h_handle

    def set_gripper(
        self,
        action: str,
        max_settle_steps: int = 12,
        min_hold_gap_m: Optional[float] = None,
    ) -> dict:
        eff_min_hold = float(self.min_hold_gap_m if min_hold_gap_m is None else min_hold_gap_m)
        self.command({"gripper": action})
        if str(getattr(self, "hold_feedback_mode", "finger_gap")).strip().lower() == "port_boolean":
            self.step()
            prop = self.proprioception()
            gap = self.finger_gap(
                prop,
                mode=self.finger_qpos_mode,
                max_width_m=self.max_width_m,
                arm=self.active_arm,
            )
            obs_state = self.gripper_state(prop, arm=self.active_arm)
            h_bool, h_handle = self.port_holding_bool(prop, arm=self.active_arm)
            return {
                "requested_state": action,
                "observed_state": obs_state,
                "state": obs_state if obs_state is not None else action,
                "gap_m": _safe_round(gap, 5),
                "holding": bool(h_bool is True),
                "holding_handle": bool(h_handle),
            }
        if self._trajectory_mode:
            self.step()
            prop = self.proprioception()
            gap = self.finger_gap(
                prop,
                mode=self.finger_qpos_mode,
                max_width_m=self.max_width_m,
                arm=self.active_arm,
            )
            obs_state = self.gripper_state(prop, arm=self.active_arm)
            holding = bool(
                (obs_state == "closed" if obs_state is not None else action == "close")
                and math.isfinite(gap)
                and gap > eff_min_hold
            )
            return {
                "requested_state": action,
                "observed_state": obs_state,
                "state": obs_state if obs_state is not None else action,
                "gap_m": _safe_round(gap, 5),
                "holding": holding,
            }
        prev_gap: Optional[float] = None
        settled_cnt = 0
        gap = 0.0
        prop: dict = {}
        min_steps = 4 if action == "close" else 2
        for step_i in range(max_settle_steps):
            self.step()
            prop = self.proprioception()
            gap = self.finger_gap(
                prop,
                mode=self.finger_qpos_mode,
                max_width_m=self.max_width_m,
                arm=self.active_arm,
            )
            if prev_gap is not None and abs(gap - prev_gap) < FINGER_SETTLE_M:
                settled_cnt += 1
                if step_i >= min_steps and settled_cnt >= 2:
                    break
            else:
                settled_cnt = 0
            prev_gap = gap
        obs_state = self.gripper_state(prop, arm=self.active_arm)
        holding = bool(
            (obs_state == "closed" if obs_state is not None else action == "close")
            and math.isfinite(gap)
            and gap > eff_min_hold
        )
        return {
            "requested_state": action,
            "observed_state": obs_state,
            "state": obs_state if obs_state is not None else action,
            "gap_m": _safe_round(gap, 5),
            "holding": holding,
        }

    def move_tcp_6dof(
        self,
        T_goal: np.ndarray,
        *,
        tol_pos: float = 0.012,
        tol_rot_rad: float = 0.10,
        step_m: float = 0.085,
        max_steps_per_wp: int = 18,
        contact_stop_z: Optional[float] = None,
        orientation_controllable: Optional[bool] = None,
    ) -> Tuple[bool, bool]:
        """Continuous fly-through Cartesian + SLERP motion via ``{"tcp": 4x4}``; returns ``(reached, contact_stopped)``."""
        eff_ori = self.orientation_controllable if orientation_controllable is None else bool(orientation_controllable)
        T_tgt = np.asarray(T_goal, dtype=np.float64).reshape(4, 4)
        if self._trajectory_mode:
            self.command({"tcp": np.round(T_tgt, 5).tolist()})
            self.step()
            prop = self.proprioception()
            side = str(self.active_arm or "left")
            lps = (prop.get("last_plan_status") or {}).get(side) if isinstance(prop.get("last_plan_status"), dict) else {}
            lps = lps if isinstance(lps, dict) else {}
            arms_d = prop.get("arms") if isinstance(prop.get("arms"), dict) else {}
            if side in arms_d and isinstance(arms_d[side], dict) and arms_d[side].get("tcp_root") is not None:
                T_now = np.asarray(arms_d[side]["tcp_root"], dtype=np.float64).reshape(4, 4)
            else:
                T_now = self.tcp_pose()
            dp_final = float(np.linalg.norm(T_now[:3, 3] - T_tgt[:3, 3]))
            sym_flipped = bool(lps.get("sym_flipped", False))
            if eff_ori:
                da_deg = (
                    grasp_rot_diff_deg(T_now[:3, :3], T_tgt[:3, :3], symmetric_z=True)
                    if sym_flipped
                    else rot_diff_deg(T_now[:3, :3], T_tgt[:3, :3])
                )
                da_final = math.radians(da_deg)
            else:
                da_final = 0.0
            plan_status = str(lps.get("status", ""))
            self.last_move_info = {
                "status": plan_status,
                "sym_flipped": sym_flipped,
                "reason": str(lps.get("reason", "")),
                "dp_m": round(dp_final, 5),
                "da_deg": round(math.degrees(da_final), 2),
            }
            if plan_status == "Fail":
                return False, False
            return bool(dp_final <= max(tol_pos, 0.015) and da_final <= max(tol_rot_rad, 0.15)), False
        T_cur = self.tcp_pose()
        p0, R0 = T_cur[:3, 3].copy(), T_cur[:3, :3].copy()
        p1, R1 = T_tgt[:3, 3].copy(), T_tgt[:3, :3].copy()
        dist = float(np.linalg.norm(p1 - p0))
        if eff_ori:
            ang_rad = math.radians(rot_diff_deg(R0, R1))
            n_wp = max(1, int(math.ceil(max(dist / max(step_m, 0.01), ang_rad / 0.40))))
        else:
            n_wp = max(1, int(math.ceil(dist / max(step_m, 0.01))))
        descending = contact_stop_z is not None and p1[2] < p0[2] - 0.005

        waypoints: List[np.ndarray] = []
        for k in range(1, n_wp + 1):
            frac = k / n_wp
            T_wp = np.eye(4, dtype=np.float64)
            T_wp[:3, :3] = slerp_rot(R0, R1, frac) if eff_ori else R0
            T_wp[:3, 3] = p0 + frac * (p1 - p0)
            waypoints.append(T_wp)

        wp_idx = 0
        adv_every = 1 if step_m >= 0.07 else 2
        max_total_steps = max(max_steps_per_wp, min(80, n_wp * 7 + 20))
        self.command({"tcp": np.round(waypoints[0], 5).tolist()})

        prev_T = T_cur
        stall = 0
        reached = False
        contact_stopped = False
        for tick in range(max_total_steps):
            self.step()
            T_now = self.tcp_pose()
            dp_final = float(np.linalg.norm(T_now[:3, 3] - p1))
            da_final = math.radians(rot_diff_deg(T_now[:3, :3], R1)) if eff_ori else 0.0
            if dp_final <= tol_pos and da_final <= tol_rot_rad:
                reached = True
                break

            if wp_idx < n_wp - 1:
                dp_wp = float(np.linalg.norm(T_now[:3, 3] - waypoints[wp_idx][:3, 3]))
                da_wp = (
                    math.radians(rot_diff_deg(T_now[:3, :3], waypoints[wp_idx][:3, :3]))
                    if eff_ori
                    else 0.0
                )
                if (dp_wp <= max(tol_pos * 2.5, 0.025) and da_wp <= max(tol_rot_rad * 2.0, 0.22)) or ((tick + 1) % adv_every == 0):
                    wp_idx += 1
                    self.command({"tcp": np.round(waypoints[wp_idx], 5).tolist()})
                    stall = 0
                    prev_T = T_now
                    continue

            if wp_idx == n_wp - 1:
                d_pos = float(np.linalg.norm(T_now[:3, 3] - prev_T[:3, 3]))
                d_deg = rot_diff_deg(T_now[:3, :3], prev_T[:3, :3]) if eff_ori else 0.0
                if d_pos < 0.0008 and d_deg < 0.4:
                    stall += 1
                    if descending and tick >= 2 and stall >= 3 and T_now[2, 3] <= float(contact_stop_z) + 0.055:
                        contact_stopped = True
                        break
                    if stall >= 5:
                        break
                else:
                    stall = 0
            prev_T = T_now
        else:
            T_now = self.tcp_pose()
            reached = float(np.linalg.norm(T_now[:3, 3] - p1)) <= tol_pos * 1.5
        return reached, contact_stopped

    def move_path_6dof(
        self,
        poses: Sequence[np.ndarray],
        *,
        pass_tol: float = 0.045,
        tol_pos: float = 0.018,
        tol_rot_rad: float = 0.16,
        max_steps: int = 65,
        step_m: float = 0.11,
        orientation_controllable: Optional[bool] = None,
    ) -> bool:
        """Fly continuously through multiple 6-DoF waypoints without stopping at intermediate corners."""
        if not poses:
            return True
        eff_ori = self.orientation_controllable if orientation_controllable is None else bool(orientation_controllable)
        wp_list = [np.asarray(p, dtype=np.float64).reshape(4, 4) for p in poses]
        if len(wp_list) == 1:
            r_ok, _ = self.move_tcp_6dof(
                wp_list[0],
                tol_pos=tol_pos,
                tol_rot_rad=tol_rot_rad,
                step_m=step_m,
                max_steps_per_wp=max_steps,
                orientation_controllable=eff_ori,
            )
            return r_ok

        if self._trajectory_mode:
            ok_last = True
            for i_wp, wp in enumerate(wp_list):
                is_last = i_wp == len(wp_list) - 1
                ok_last, _ = self.move_tcp_6dof(
                    wp,
                    tol_pos=tol_pos if is_last else pass_tol,
                    tol_rot_rad=tol_rot_rad if is_last else max(tol_rot_rad, 0.25),
                    step_m=step_m,
                    max_steps_per_wp=max_steps,
                    orientation_controllable=eff_ori,
                )
                if (not ok_last) and str((getattr(self, "last_move_info", None) or {}).get("status", "")) == "Fail":
                    return False
            return ok_last

        st = self.tcp_pose()
        prev_T = st.copy()
        # Subdivide large position/orientation jumps with linear + SLERP interpolation
        # to keep OSC_POSE from twisting violently while leaving short fly-through hops untouched.
        expanded: List[np.ndarray] = []
        if float(step_m) < 0.08:
            pos_lim = max(0.03, float(step_m))
            pos_step = max(0.03, float(step_m))
            rot_lim_deg = 12.0
            eff_pass_tol = min(float(pass_tol), max(0.025, 0.75 * float(step_m)))
        else:
            pos_lim = max(float(step_m), 0.18)
            pos_step = max(float(step_m), 0.12)
            rot_lim_deg = 25.0
            eff_pass_tol = float(pass_tol)
        cur_p = prev_T
        for wp in wp_list:
            dp = float(np.linalg.norm(wp[:3, 3] - cur_p[:3, 3]))
            dr = rot_diff_deg(cur_p[:3, :3], wp[:3, :3]) if eff_ori else 0.0
            if dp > pos_lim or dr > rot_lim_deg:
                n_sub = max(2, int(math.ceil(max(dp / pos_step, dr / rot_lim_deg))))
                for k in range(1, n_sub + 1):
                    frac = k / float(n_sub)
                    T_sub = np.eye(4, dtype=np.float64)
                    T_sub[:3, :3] = slerp_rot(cur_p[:3, :3], wp[:3, :3], frac) if eff_ori else cur_p[:3, :3]
                    T_sub[:3, 3] = cur_p[:3, 3] + frac * (wp[:3, 3] - cur_p[:3, 3])
                    expanded.append(T_sub)
            else:
                expanded.append(wp)
            cur_p = wp
        wp_list = expanded

        T_final = wp_list[-1]
        p_final, R_final = T_final[:3, 3], T_final[:3, :3]
        idx = 0
        stall = 0
        self.command({"tcp": np.round(wp_list[0], 5).tolist()})
        for _tick in range(max(max_steps, len(wp_list) * 10 + 15)):
            self.step()
            T_now = self.tcp_pose()
            if idx == len(wp_list) - 1:
                dp_f = float(np.linalg.norm(T_now[:3, 3] - p_final))
                da_f = math.radians(rot_diff_deg(T_now[:3, :3], R_final)) if eff_ori else 0.0
                if dp_f <= tol_pos and da_f <= tol_rot_rad:
                    return True
            else:
                dp_wp = float(np.linalg.norm(T_now[:3, 3] - wp_list[idx][:3, 3]))
                if dp_wp <= eff_pass_tol:
                    idx += 1
                    self.command({"tcp": np.round(wp_list[idx], 5).tolist()})
                    stall = 0
                    prev_T = T_now
                    continue

            d_pos = float(np.linalg.norm(T_now[:3, 3] - prev_T[:3, 3]))
            d_deg = rot_diff_deg(T_now[:3, :3], prev_T[:3, :3]) if eff_ori else 0.0
            if d_pos < 0.0008 and d_deg < 0.4:
                stall += 1
                if idx < len(wp_list) - 1 and stall >= 6:
                    idx += 1
                    self.command({"tcp": np.round(wp_list[idx], 5).tolist()})
                    stall = 0
                elif idx == len(wp_list) - 1 and stall >= 5:
                    break
            else:
                stall = 0
            prev_T = T_now
        T_now = self.tcp_pose()
        return float(np.linalg.norm(T_now[:3, 3] - p_final)) <= tol_pos * 1.5

    def move_tcp_collision_free(
        self,
        T_goal: np.ndarray,
        obs_pts: Optional[np.ndarray],
        *,
        horiz_radius_m: float = 0.06,
        z_below_m: float = 0.04,
        z_above_m: float = 0.14,
        z_ceiling_m: float = 0.45,
        prefer_high_transit: bool = False,
        step_m: float = 0.11,
        tol_pos: float = 0.018,
        orientation_controllable: Optional[bool] = None,
    ) -> bool:
        eff_ori = self.orientation_controllable if orientation_controllable is None else bool(orientation_controllable)
        T_cur = self.tcp_pose()
        T_tgt = np.asarray(T_goal, dtype=np.float64).reshape(4, 4)
        wps = plan_collision_free_waypoints(
            T_cur[:3, 3],
            T_tgt[:3, 3],
            obs_pts,
            horiz_radius_m=horiz_radius_m,
            z_below_m=z_below_m,
            z_above_m=z_above_m,
            z_ceiling_m=z_ceiling_m,
            prefer_high_transit=prefer_high_transit,
        )
        if not wps:
            return True
        n = len(wps)
        poses: List[np.ndarray] = []
        for idx, wp_p in enumerate(wps):
            frac = (idx + 1) / n
            T_wp = np.eye(4, dtype=np.float64)
            T_wp[:3, :3] = slerp_rot(T_cur[:3, :3], T_tgt[:3, :3], frac) if eff_ori else T_cur[:3, :3]
            T_wp[:3, 3] = wp_p
            poses.append(T_wp)
        return self.move_path_6dof(
            poses,
            pass_tol=0.045,
            tol_pos=tol_pos,
            tol_rot_rad=0.16,
            max_steps=max(40, n * 20 + 15),
            step_m=step_m,
            orientation_controllable=eff_ori,
        )


# ---------------------------------------------------------------------------
# Route-A Pure 6-DoF GraspNet Runtime
# ---------------------------------------------------------------------------
class GraspNetRuntime:
    """Self-contained open-vocab + SoM + Contact-GraspNet + 6-DoF control runtime."""

    def __init__(
        self,
        port: Direct6DoFPort,
        sam_client: Any,
        graspnet_client: GraspNetClient,
        *,
        primary_camera: str = "agentview",
        wrist_camera: str = "robot0_eye_in_hand",
        sam_threshold: float = 0.35,
        ws_x_range: Tuple[float, float] = (0.06, 0.95),
        ws_y_range: Optional[Tuple[float, float]] = None,
        ws_max_radius_m: float = 0.98,
        ws_z_range: Tuple[float, float] = (-0.15, 0.62),
        enable_dual_view: bool = True,
        embodiment: Optional[EmbodimentSpec] = None,
        sim_spec: Optional[Any] = None,
        som_min_px: int = 0,
        sam_min_px: int = 0,
        max_wrist_inspects: int = 2,
        vlm_hold_fn: Optional[Callable[[np.ndarray, Optional[np.ndarray], str], Optional[bool]]] = None,
        vlm_pour_fn: Optional[
            Callable[
                [Optional[np.ndarray], Optional[np.ndarray], Optional[np.ndarray], Optional[np.ndarray], str, str],
                Optional[dict],
            ]
        ] = None,
        vlm_grasp_fn: Optional[Callable[[np.ndarray, str, str, str, int], Optional[int]]] = None,
        task_instruction: str = "",
        grasp_vis_dir: Optional[str | Path] = None,
    ):
        self.port = port
        self.sam_client = sam_client
        self.graspnet = graspnet_client
        self.primary_camera = primary_camera
        self.wrist_camera = wrist_camera
        self.sam_threshold = float(sam_threshold)
        self.som_min_px = int(som_min_px)
        self.sam_min_px = int(sam_min_px)
        self.max_wrist_inspects = int(max_wrist_inspects)
        self.vlm_hold_fn = vlm_hold_fn
        self.vlm_pour_fn = vlm_pour_fn
        self.vlm_grasp_fn = vlm_grasp_fn
        self.task_instruction: str = str(task_instruction or "")
        self.grasp_vis_dir: Optional[Path] = Path(grasp_vis_dir) if grasp_vis_dir else None
        self.last_fovy: float = 45.0
        self._grasp_vis_seq: int = 0
        self.embodiment = embodiment or DEFAULT_EMBODIMENT
        self.sim_spec = sim_spec
        if hasattr(self.port, "orientation_controllable"):
            self.port.orientation_controllable = bool(self.embodiment.orientation_controllable)
        if hasattr(self.port, "finger_qpos_mode"):
            self.port.finger_qpos_mode = str(self.embodiment.finger_qpos_mode)
        if hasattr(self.port, "max_width_m"):
            self.port.max_width_m = float(self.embodiment.max_width_m)
        if hasattr(self.port, "min_hold_gap_m"):
            self.port.min_hold_gap_m = float(self.embodiment.min_hold_gap_m)
        if hasattr(self.port, "hold_feedback_mode"):
            self.port.hold_feedback_mode = str(getattr(self.embodiment, "hold_feedback_mode", "finger_gap"))
        if hasattr(self.port, "step_dt_s"):
            self.port.step_dt_s = float(
                getattr(sim_spec, "wait_dt_s", self.embodiment.control_dt_s)
                if sim_spec is not None
                else self.embodiment.control_dt_s
            )
        if embodiment is not None:
            self.ws_x_range = (float(embodiment.ws_x_range[0]), float(embodiment.ws_x_range[1]))
            self.ws_y_range = (
                (float(ws_y_range[0]), float(ws_y_range[1]))
                if ws_y_range is not None
                else (float(embodiment.ws_y_range[0]), float(embodiment.ws_y_range[1]))
            )
            self.ws_max_radius_m = float(embodiment.ws_max_radius_m)
            self.ws_z_range = (float(embodiment.ws_z_range[0]), float(embodiment.ws_z_range[1]))
        else:
            self.ws_x_range = (float(ws_x_range[0]), float(ws_x_range[1]))
            self.ws_y_range = (
                (float(ws_y_range[0]), float(ws_y_range[1]))
                if ws_y_range is not None
                else (float(self.embodiment.ws_y_range[0]), float(self.embodiment.ws_y_range[1]))
            )
            self.ws_max_radius_m = float(ws_max_radius_m)
            self.ws_z_range = (float(ws_z_range[0]), float(ws_z_range[1]))
        self.enable_dual_view = bool(enable_dual_view)
        self.extra_cameras: Tuple[str, ...] = tuple(getattr(self.embodiment, "extra_cameras", ()) or ())

        self.objects: Dict[int, TrackedObj] = {}
        self._next_obj_id: int = 0
        self._home_tcp: Optional[np.ndarray] = None
        self._arm_names: Tuple[str, ...] = (
            tuple(self.embodiment.arms)
            if (getattr(self.embodiment, "bimanual", False) and getattr(self.embodiment, "arms", ()))
            else (("left", "right") if getattr(self.embodiment, "bimanual", False) else ())
        )
        self.active_arm: Optional[str] = self._arm_names[0] if self._arm_names else None
        self._arm_home_tcp: Dict[str, np.ndarray] = {}
        self._arm_held: Dict[str, Dict[str, Any]] = {}
        self._arm_wrist_cam: Dict[str, str] = {"left": "left_camera", "right": "right_camera"}
        if self.active_arm and hasattr(self.port, "active_arm"):
            self.port.active_arm = self.active_arm
        self.last_rgb: Optional[np.ndarray] = None
        self.last_som_rgb: Optional[np.ndarray] = None
        self.last_wrist_rgb: Optional[np.ndarray] = None
        self.last_wrist_som_rgb: Optional[np.ndarray] = None
        self.last_extra_som_rgbs: Dict[str, np.ndarray] = {}
        self._last_extra_caps: Dict[str, dict] = {}
        self.last_crop_grid_rgb: Optional[np.ndarray] = None
        self.scene_pts_cv: np.ndarray = np.zeros((0, 3))
        self.scene_pts_base: np.ndarray = np.zeros((0, 3))
        self.pri_scene_pts_base: np.ndarray = np.zeros((0, 3))
        self.pri_scene_pts_cv: np.ndarray = np.zeros((0, 3))
        self.T_base_cam_cv: np.ndarray = np.eye(4)
        self.T_base_wrist_cv: Optional[np.ndarray] = None
        self.last_kinematics: Optional[dict] = None
        self.last_prompts: List[str] = []

        self.held_id: Optional[int] = None
        self.held_label: Optional[str] = None
        self.held_status: str = "released"
        self.held_size: Optional[np.ndarray] = None
        self.held_obj_offset_tcp: Optional[np.ndarray] = None
        self.held_pts_tcp: Optional[np.ndarray] = None
        self.held_principal_axis_tcp: Optional[np.ndarray] = None
        self.held_major_axis_xy_tcp: Optional[np.ndarray] = None
        self.held_normal_tcp: Optional[np.ndarray] = None
        self.held_elongation: float = 1.0
        self.held_reoriented: bool = False
        self.held_axis_reliable: bool = False
        self.held_grasp_gap_m: Optional[float] = None
        self.held_close_gap_m: Optional[float] = None
        self.held_lift_gap_m: Optional[float] = None
        self._placed_spots: Dict[int, List[np.ndarray]] = {}
        self._scene_arm_tcps: Dict[str, np.ndarray] = {}
        self._last_gripper_closed: bool = False
        self._wrist_inspect_pts: List[np.ndarray] = []
        self._last_primary_depth: Optional[np.ndarray] = None
        self._last_primary_fovy: float = 45.0
        self._last_wrist_cap: Optional[dict] = None
        self._invalidated_sticky_ids: set[int] = set()
        self._initial_odom: Optional[Tuple[float, float, float]] = None
        self._joint_limits: Dict[str, Tuple[float, float]] = {}
        self._initial_joints: Dict[str, float] = {}
        self._miss_spots: Dict[Tuple[str, int, int, int], int] = {}
        self.hold_conflict_count: int = 0
        self.last_observe_diag: Dict[str, Any] = {}
        self.progress_tracker = ActionProgressTracker(arm_names=self._arm_names)
        if self.embodiment.mobile_base:
            from steward.ego.nav_2d import OccupancyMap2D, RoomMemory3D
            self._occ_map_2d: Optional[OccupancyMap2D] = OccupancyMap2D()
            self._room_memory: Optional[RoomMemory3D] = RoomMemory3D()
        else:
            self._occ_map_2d = None
            self._room_memory = None
        self._room_mem_step: int = 0

    def _ensure_initial_odom(self) -> None:
        if not self.embodiment.mobile_base or self._initial_odom is not None:
            return
        try:
            odom = self.port.odometry()
        except Exception:
            odom = None
        if odom is not None:
            self._initial_odom = (float(odom[0]), float(odom[1]), float(odom[2]))

    def base_offset_from_start(self) -> Optional[dict]:
        """Return mobile-base displacement relative to episode start in the initial base frame."""
        if not self.embodiment.mobile_base or self._initial_odom is None:
            return None
        try:
            odom = self.port.odometry()
        except Exception:
            return None
        if odom is None:
            return None
        x0, y0, yaw0 = self._initial_odom
        x, y, yaw = float(odom[0]), float(odom[1]), float(odom[2])
        c0, s0 = math.cos(yaw0), math.sin(yaw0)
        dx, dy = x - x0, y - y0
        fwd_m = c0 * dx + s0 * dy
        left_m = -s0 * dx + c0 * dy
        dyaw_deg = math.degrees((yaw - yaw0 + math.pi) % (2.0 * math.pi) - math.pi)
        return {
            "fwd_m": round(fwd_m, 3),
            "left_m": round(left_m, 3),
            "dyaw_deg": round(dyaw_deg, 1),
        }

    def _collect_arm_filter_context(
        self,
        header: Optional[dict] = None,
        tcp_T: Optional[np.ndarray] = None,
    ) -> Dict[str, Any]:
        """Collect consistent per-arm TCPs, holding flags, and held IDs across all arms."""
        if self._arm_names:
            self._save_arm_held()
        prop: dict = {}
        if isinstance(header, dict) and isinstance(header.get("arms"), dict):
            prop = header
        elif self._arm_names:
            try:
                pr = self.port.proprioception()
                if isinstance(pr, dict):
                    prop = pr
            except Exception:
                prop = header if isinstance(header, dict) else {}
        elif isinstance(header, dict):
            prop = header
        else:
            try:
                pr = self.port.proprioception()
                if isinstance(pr, dict):
                    prop = pr
            except Exception:
                prop = {}

        if tcp_T is None:
            try:
                tcp_cur = np.asarray(self.port.tcp_pose(prop or None), dtype=np.float64).reshape(4, 4)
            except Exception:
                tcp_cur = np.eye(4, dtype=np.float64)
        else:
            tcp_cur = np.asarray(tcp_T, dtype=np.float64).reshape(4, 4)

        active_key = self.active_arm or "main"
        arm_tcps: Dict[str, np.ndarray] = {}
        if self._scene_arm_tcps:
            for side, T_s in self._scene_arm_tcps.items():
                if T_s is not None:
                    arm_tcps[str(side)] = np.asarray(T_s, dtype=np.float64).reshape(4, 4)
        if isinstance(prop.get("arms"), dict):
            for side, ad in prop["arms"].items():
                if isinstance(ad, dict) and ad.get("tcp_root") is not None:
                    arm_tcps[str(side)] = np.asarray(ad["tcp_root"], dtype=np.float64).reshape(4, 4)
        arm_tcps[active_key] = tcp_cur.copy()

        if self._arm_names:
            arm_holding_map: Dict[str, bool] = {
                side: self._arm_is_holding(prop, arm=side)
                for side in self._arm_names
            }
            all_held_ids: set[int] = {
                int(sh["held_id"])
                for sh in self._arm_held.values()
                if isinstance(sh, dict) and sh.get("held_id") is not None
            }
            if self.held_id is not None:
                all_held_ids.add(int(self.held_id))
        else:
            cur_hold = self._arm_is_holding(prop, arm=self.active_arm)
            arm_holding_map = {active_key: cur_hold}
            all_held_ids = {int(self.held_id)} if self.held_id is not None else set()

        holding_arm_tcps: Dict[str, np.ndarray] = {
            side: arm_tcps[side]
            for side, is_h in arm_holding_map.items()
            if is_h and side in arm_tcps
        }
        extra_body_arms: List[Tuple[np.ndarray, float, bool]] = [
            (T_s, self._arm_shoulder_y(side), bool(arm_holding_map.get(side, False)))
            for side, T_s in arm_tcps.items()
            if side != active_key and T_s is not None
        ]
        return {
            "active_key": active_key,
            "tcp_cur": tcp_cur,
            "currently_holding": bool(arm_holding_map.get(active_key, False)),
            "arm_tcps": arm_tcps,
            "arm_holding_map": arm_holding_map,
            "holding_arm_tcps": holding_arm_tcps,
            "all_held_ids": all_held_ids,
            "extra_body_arms": extra_body_arms,
        }

    @staticmethod
    def _filter_held_arm_candidates(
        objs: Sequence[TrackedObj],
        arm_ctx: Dict[str, Any],
        *,
        allow_held_arm_targets: bool = False,
        radius_m: float = 0.11,
    ) -> Tuple[List[TrackedObj], List[Dict[str, Any]]]:
        """Reject detections within ``radius_m`` of any holding arm's TCP unless explicitly allowed."""
        holding_arm_tcps: Dict[str, np.ndarray] = arm_ctx.get("holding_arm_tcps") or {}
        if allow_held_arm_targets or not holding_arm_tcps or not objs:
            return list(objs), []
        arm_tcps: Dict[str, np.ndarray] = arm_ctx.get("arm_tcps") or {}
        kept: List[TrackedObj] = []
        rejected: List[Dict[str, Any]] = []
        for obj in objs:
            sup_side: Optional[str] = None
            for h_side, T_h in holding_arm_tcps.items():
                if float(np.linalg.norm(obj.center - T_h[:3, 3])) < float(radius_m):
                    sup_side = str(h_side)
                    break
            if sup_side is not None:
                rejected.append(
                    {
                        "label": str(obj.label),
                        "views": list(obj.views),
                        "center": [round(float(v), 3) for v in obj.center],
                        "reason": f"near_holding_arm:{sup_side}",
                        "dist_to_arms_m": {
                            str(side): round(float(np.linalg.norm(obj.center - T_s[:3, 3])), 4)
                            for side, T_s in arm_tcps.items()
                            if T_s is not None
                        },
                    }
                )
            else:
                kept.append(obj)
        return kept, rejected

    def _reproject_obj_boxes(
        self,
        obj: TrackedObj,
        *,
        pri_cap: Optional[dict] = None,
        wri_cap: Optional[dict] = None,
        update_primary: bool = True,
    ) -> None:
        """Reproject an existing object's 3D points into current primary/wrist cameras."""
        pts = obj.pts_base
        if update_primary and pri_cap is not None and pts is not None and pts.shape[0] > 0:
            ph, pw = pri_cap["rgb"].shape[:2]
            uv, pz = _project_base_to_opencv(pts, pri_cap["T_base_cam_cv"], float(pri_cap["fovy"]), pw, ph)
            valid = (
                np.isfinite(pz)
                & (pz > 0.05)
                & (uv[:, 0] >= 0.0)
                & (uv[:, 0] < float(pw))
                & (uv[:, 1] >= 0.0)
                & (uv[:, 1] < float(ph))
            )
            if int(np.count_nonzero(valid)) >= 4:
                u_in, v_in = uv[valid, 0], uv[valid, 1]
                x0 = int(max(0, math.floor(float(np.percentile(u_in, 3)))))
                y0 = int(max(0, math.floor(float(np.percentile(v_in, 3)))))
                x1 = int(min(pw - 1, math.ceil(float(np.percentile(u_in, 97)))))
                y1 = int(min(ph - 1, math.ceil(float(np.percentile(v_in, 97)))))
                obj.box_xyxy = (x0, y0, max(x0 + 1, x1), max(y0 + 1, y1))
                obj.has_primary_box = True
                obj.primary_projected = True
                obj.img_xy = (
                    float(0.5 * (obj.box_xyxy[0] + obj.box_xyxy[2]) / max(pw, 1)),
                    float(0.5 * (obj.box_xyxy[1] + obj.box_xyxy[3]) / max(ph, 1)),
                )
        if wri_cap is not None:
            wh, ww = wri_cap["rgb"].shape[:2]
            if pts is not None and pts.shape[0] > 0:
                uv_w, wz = _project_base_to_opencv(pts, wri_cap["T_base_cam_cv"], float(wri_cap["fovy"]), ww, wh)
                valid_w = (
                    np.isfinite(wz)
                    & (wz > 0.05)
                    & (uv_w[:, 0] >= 0.0)
                    & (uv_w[:, 0] < float(ww))
                    & (uv_w[:, 1] >= 0.0)
                    & (uv_w[:, 1] < float(wh))
                )
                if int(np.count_nonzero(valid_w)) >= 6:
                    u_w, v_w = uv_w[valid_w, 0], uv_w[valid_w, 1]
                    x0 = int(max(0, math.floor(float(np.percentile(u_w, 3)))))
                    y0 = int(max(0, math.floor(float(np.percentile(v_w, 3)))))
                    x1 = int(min(ww - 1, math.ceil(float(np.percentile(u_w, 97)))))
                    y1 = int(min(wh - 1, math.ceil(float(np.percentile(v_w, 97)))))
                    obj.wrist_box_xyxy = (x0, y0, max(x0 + 1, x1), max(y0 + 1, y1))
                    obj.wrist_img_xy = (
                        float(0.5 * (obj.wrist_box_xyxy[0] + obj.wrist_box_xyxy[2]) / max(ww, 1)),
                        float(0.5 * (obj.wrist_box_xyxy[1] + obj.wrist_box_xyxy[3]) / max(wh, 1)),
                    )
                    obj.wrist_mask = None
                else:
                    obj.wrist_box_xyxy = None
                    obj.wrist_img_xy = None
                    obj.wrist_mask = None
            else:
                obj.wrist_box_xyxy = None
                obj.wrist_img_xy = None
                obj.wrist_mask = None

    def _save_grasp_pose_vis(
        self,
        T_grasp_exec: np.ndarray,
        T_grasp_plan: np.ndarray,
        T_pre: np.ndarray,
        width_m: float,
        obj: TrackedObj,
        *,
        attempt_idx: int,
        source: str,
        score: float,
        eih_mm: float,
        holding: bool,
        hold_src: str,
        aborted: bool = False,
        arm: Optional[str] = None,
    ) -> Optional[str]:
        """Project final executed 6-DoF grasp fork (+ optional pre-EIH pose) onto primary RGB."""
        if self.grasp_vis_dir is None or self.last_rgb is None or self.T_base_cam_cv is None:
            return None
        try:
            rgb = np.asarray(self.last_rgb, dtype=np.uint8)
            h, w = rgb.shape[:2]
            if h < 8 or w < 8:
                return None
            scale = max(1.0, 512.0 / float(max(h, w)))
            uw = max(1, int(round(w * scale)))
            uh = max(1, int(round(h * scale)))
            im = Image.fromarray(rgb)
            if scale > 1.0:
                im = im.resize((uw, uh), Image.BILINEAR)
            draw = ImageDraw.Draw(im)

            T_bc = np.asarray(self.T_base_cam_cv, dtype=np.float64).reshape(4, 4)
            fovy = max(5.0, float(self.last_fovy or 45.0))
            f_px = (float(h) / 2.0) / math.tan(math.radians(fovy) / 2.0)
            cx = (float(w) - 1.0) / 2.0
            cy = (float(h) - 1.0) / 2.0

            def _proj(p_base: np.ndarray) -> Optional[Tuple[float, float]]:
                p_cv = (np.asarray(p_base, dtype=np.float64).reshape(3) - T_bc[:3, 3]) @ T_bc[:3, :3]
                if not np.all(np.isfinite(p_cv)) or float(p_cv[2]) <= 0.02:
                    return None
                u = (float(p_cv[0]) / float(p_cv[2])) * f_px + cx
                v = (float(p_cv[1]) / float(p_cv[2])) * f_px + cy
                return (u * scale, v * scale)

            def _line3d(p0: np.ndarray, p1: np.ndarray, color: Tuple[int, int, int], width: int) -> None:
                a = _proj(p0)
                b = _proj(p1)
                if a is not None and b is not None:
                    draw.line([a, b], fill=color, width=width)

            def _draw_fork(T_tcp: np.ndarray, color: Tuple[int, int, int], lw: int) -> Tuple[np.ndarray, np.ndarray]:
                Tp = tcp_pose_to_pinch(np.asarray(T_tcp, dtype=np.float64).reshape(4, 4), self.embodiment)
                pp = Tp[:3, 3]
                R = Tp[:3, :3]
                x_ax, z_ax = R[:, 0], R[:, 2]
                half_w = float(np.clip(0.5 * float(width_m), 0.010, 0.5 * float(self.embodiment.max_width_m)))
                tip_l = pp + half_w * x_ax
                tip_r = pp - half_w * x_ax
                base_l = tip_l - 0.055 * z_ax
                base_r = tip_r - 0.055 * z_ax
                palm_mid = pp - 0.055 * z_ax
                stem_back = pp - 0.110 * z_ax
                _line3d(tip_l, base_l, color, lw)
                _line3d(base_l, base_r, color, lw)
                _line3d(base_r, tip_r, color, lw)
                _line3d(palm_mid, stem_back, color, lw)
                return pp, R

            # 1) Target object box
            if obj.box_xyxy is not None and len(obj.box_xyxy) == 4:
                x0, y0, x1, y1 = (float(v) * scale for v in obj.box_xyxy)
                draw.rectangle([x0, y0, x1, y1], outline=(255, 0, 220), width=2)
                draw.text((x0 + 2, max(24, y0 - 14)), f"[{obj.id}] {obj.label}", fill=(255, 0, 220))

            # 2) Pre-EIH planned fork (cyan) when wrist refinement shifted the pose
            if float(eih_mm) >= 2.0:
                _draw_fork(T_grasp_plan, (0, 220, 255), 2)

            # 3) Approach line from T_pre to T_grasp_exec
            p_pre_pinch = tcp_pose_to_pinch(np.asarray(T_pre, dtype=np.float64).reshape(4, 4), self.embodiment)[:3, 3]
            fork_col = (0, 255, 80) if holding else (255, 80, 40)
            p_pinch, R_p = _draw_fork(T_grasp_exec, fork_col, 4)
            _line3d(p_pre_pinch, p_pinch, (240, 240, 240), 1)

            # 4) Local RGB axes at pinch center (+X red, +Y yellow, +Z blue)
            _line3d(p_pinch, p_pinch + 0.035 * R_p[:, 0], (255, 40, 40), 2)
            _line3d(p_pinch, p_pinch + 0.035 * R_p[:, 1], (255, 220, 0), 2)
            _line3d(p_pinch, p_pinch + 0.035 * R_p[:, 2], (40, 140, 255), 2)
            uv_c = _proj(p_pinch)
            if uv_c is not None:
                r = 4
                draw.ellipse([uv_c[0] - r, uv_c[1] - r, uv_c[0] + r, uv_c[1] + r], fill=fork_col, outline=(0, 0, 0))

            # 5) Caption bar
            self._grasp_vis_seq += 1
            seq = self._grasp_vis_seq
            arm_s = str(arm or self.active_arm or "arm")
            tag = "ABORT" if aborted else ("OK" if holding else "MISS")
            safe_src = "".join(ch if ch.isalnum() or ch == "_" else "_" for ch in str(source or "grasp"))
            caption = (
                f"pick#{seq} att{attempt_idx} {arm_s} [{obj.id}]{obj.label} | "
                f"{source} sc={score:.2f} w={width_m*100:.1f}cm eih={eih_mm:.1f}mm | {tag}({hold_src})"
            )
            draw.rectangle([0, 0, uw, 20], fill=(16, 16, 20))
            draw.text((6, 4), caption, fill=(255, 255, 255))

            self.grasp_vis_dir.mkdir(parents=True, exist_ok=True)
            out_path = self.grasp_vis_dir / f"pick_{seq:02d}_att{attempt_idx}_{arm_s}_{safe_src}_{tag}.png"
            im.save(out_path)
            return str(out_path)
        except Exception:
            return None

    def _render_grasp_candidates_vis(
        self,
        plans: Sequence[GraspPlan],
        obj: TrackedObj,
        arm: str,
    ) -> Optional[np.ndarray]:
        """Render numbered [1..K] 3D gripper U-forks on a zoomed RGB crop for VLM grasp selection."""
        if not plans or self.last_rgb is None or self.T_base_cam_cv is None:
            return None
        try:
            rgb = np.asarray(self.last_rgb, dtype=np.uint8)
            h, w = rgb.shape[:2]
            if h < 8 or w < 8:
                return None
            scale = max(1.0, 640.0 / float(max(h, w)))
            uw = max(1, int(round(w * scale)))
            uh = max(1, int(round(h * scale)))
            im = Image.fromarray(rgb)
            if scale > 1.0:
                im = im.resize((uw, uh), Image.BILINEAR)
            draw = ImageDraw.Draw(im)

            T_bc = np.asarray(self.T_base_cam_cv, dtype=np.float64).reshape(4, 4)
            fovy = max(5.0, float(self.last_fovy or 45.0))
            f_px = (float(h) / 2.0) / math.tan(math.radians(fovy) / 2.0)
            cx = (float(w) - 1.0) / 2.0
            cy = (float(h) - 1.0) / 2.0

            def _proj(p_base: np.ndarray) -> Optional[Tuple[float, float]]:
                p_cv = (np.asarray(p_base, dtype=np.float64).reshape(3) - T_bc[:3, 3]) @ T_bc[:3, :3]
                if not np.all(np.isfinite(p_cv)) or float(p_cv[2]) <= 0.02:
                    return None
                return (
                    ((float(p_cv[0]) / float(p_cv[2])) * f_px + cx) * scale,
                    ((float(p_cv[1]) / float(p_cv[2])) * f_px + cy) * scale,
                )

            palette = [
                (40, 255, 90),
                (0, 220, 255),
                (255, 220, 40),
                (255, 100, 220),
                (120, 170, 255),
                (255, 140, 40),
            ]
            uv_pts: List[Tuple[float, float]] = []
            if obj.pts_base is not None and len(obj.pts_base) > 0:
                step = max(1, len(obj.pts_base) // 120)
                for p in obj.pts_base[::step]:
                    u = _proj(p)
                    if u is not None:
                        uv_pts.append(u)
            else:
                u0 = _proj(obj.center)
                if u0 is not None:
                    uv_pts.append(u0)

            show_plans = list(plans[:6])
            tags: List[str] = []
            for k, gp in enumerate(show_plans, start=1):
                col = palette[(k - 1) % len(palette)]
                Tp = tcp_pose_to_pinch(np.asarray(gp.T_grasp, dtype=np.float64).reshape(4, 4), self.embodiment)
                pp = Tp[:3, 3]
                R = Tp[:3, :3]
                x_ax, z_ax = R[:, 0], R[:, 2]
                half_w = float(np.clip(0.5 * float(gp.width_m), 0.008, 0.5 * float(self.embodiment.max_width_m)))
                tip_l = pp + half_w * x_ax
                tip_r = pp - half_w * x_ax
                base_l = tip_l - 0.038 * z_ax
                base_r = tip_r - 0.038 * z_ax
                mid_b = 0.5 * (base_l + base_r)
                wrist = mid_b - 0.044 * z_ax
                for p0, p1 in ((tip_l, base_l), (tip_r, base_r), (base_l, base_r), (mid_b, wrist)):
                    a, b = _proj(p0), _proj(p1)
                    if a is not None and b is not None:
                        draw.line([a, b], fill=col, width=3)
                        uv_pts.extend((a, b))
                pc = _proj(pp)
                if pc is not None:
                    draw.ellipse([pc[0] - 4, pc[1] - 4, pc[0] + 4, pc[1] + 4], fill=col, outline=(10, 10, 10))
                pw = _proj(wrist)
                if pw is not None:
                    bx, by = int(pw[0]) - 10, int(pw[1]) - 9
                    bx = max(2, min(uw - 26, bx))
                    by = max(2, min(uh - 18, by))
                    draw.rectangle([bx, by, bx + 22, by + 15], fill=(15, 15, 15), outline=col)
                    draw.text((bx + 3, by + 2), f"[{k}]", fill=col)
                src = str((gp.meta or {}).get("source", "cgn"))
                tags.append(f"[{k}]:{src[:3]}:{gp.score:.2f}")

            if uv_pts:
                us = [u[0] for u in uv_pts]
                vs = [u[1] for u in uv_pts]
                cx_u = 0.5 * (min(us) + max(us))
                cy_u = 0.5 * (min(vs) + max(vs))
                span_u = max(us) - min(us)
                span_v = max(vs) - min(vs)
                half_w = max(140.0, 0.85 * max(span_u, span_v * (uw / max(1.0, uh))))
                half_w = min(half_w, 0.5 * float(uw))
                half_h = min(0.5 * float(uh), half_w * (uh / max(1.0, uw)))
                x0 = int(max(0, min(uw - 2 * half_w, cx_u - half_w)))
                y0 = int(max(0, min(uh - 2 * half_h, cy_u - half_h)))
                x1 = int(min(uw, x0 + 2 * half_w))
                y1 = int(min(uh, y0 + 2 * half_h))
                if (x1 - x0) >= 64 and (y1 - y0) >= 48:
                    im = im.crop((x0, y0, x1, y1)).resize((uw, uh), Image.BILINEAR)

            bar_h = 24
            out_im = Image.new("RGB", (uw, uh + bar_h), (18, 18, 22))
            out_im.paste(im, (0, bar_h))
            od = ImageDraw.Draw(out_im)
            od.text((6, 5), f"{arm} [{obj.id}]{obj.label} | " + " ".join(tags), fill=(245, 245, 245))
            if self.grasp_vis_dir is not None:
                self.grasp_vis_dir.mkdir(parents=True, exist_ok=True)
                out_path = self.grasp_vis_dir / f"pick_{self._grasp_vis_seq + 1:02d}_candidates_{arm}.png"
                out_im.save(out_path)
            return np.asarray(out_im, dtype=np.uint8)
        except Exception:
            return None

    def capture_raw(self, camera: Optional[str] = None, *, kin: Optional[dict] = None) -> dict:
        cam = camera or self.primary_camera
        kin_data = kin if kin is not None else self.port.kinematics()
        self.last_kinematics = kin_data
        if not self._joint_limits and isinstance(kin_data.get("joint_limits"), dict) and kin_data["joint_limits"]:
            for jn, lim in kin_data["joint_limits"].items():
                if isinstance(lim, (list, tuple)) and len(lim) == 2:
                    self._joint_limits[str(jn)] = (float(lim[0]), float(lim[1]))
        if not self._initial_joints and isinstance(kin_data.get("initial_joints"), dict) and kin_data["initial_joints"]:
            for jn, qv in kin_data["initial_joints"].items():
                self._initial_joints[str(jn)] = float(qv)
        rgbd = self.port.rgbd(cam)
        view = (kin_data.get("views") or {}).get(cam) or {}
        T_bc = np.asarray(view["camera_to_base"], dtype=np.float64).reshape(4, 4)
        fovy = float(view.get("fovy") or rgbd["fovy"])
        if cam == self.primary_camera:
            self.last_rgb = rgbd["rgb"]
            self.T_base_cam_cv = T_bc
            self.last_fovy = float(fovy)
        elif cam == self.wrist_camera:
            self.last_wrist_rgb = rgbd["rgb"]
            self.T_base_wrist_cv = T_bc
        return {"rgb": rgbd["rgb"], "depth": rgbd["depth"], "fovy": fovy, "T_base_cam_cv": T_bc, "header": rgbd["header"]}

    @classmethod
    def from_port_identity(
        cls,
        port: Direct6DoFPort,
        sam_client: Any,
        graspnet_client: GraspNetClient,
        *,
        benchmark: Optional[str] = None,
        **kwargs: Any,
    ) -> "GraspNetRuntime":
        """Instantiate ``GraspNetRuntime`` with specs resolved from ``port.identity()``."""
        from steward.ego.specs import resolve_from_identity

        ident = port.identity()
        bundle = resolve_from_identity(ident, benchmark_hint=benchmark)
        dt_s = bundle.simulator.control_dt_s if bundle.simulator is not None else 0.05
        emb = kwargs.pop("embodiment", None) or bundle.embodiment.to_planner_spec(control_dt_s=dt_s)
        sim_spec = kwargs.pop("sim_spec", bundle.simulator)
        if hasattr(port, "_trajectory_mode"):
            port._trajectory_mode = bool(str(ident.get("controller_mode") or "").lower() == "trajectory")
        pri_cam = kwargs.pop("primary_camera", None) or (
            bundle.embodiment.primary_camera
            if bundle.embodiment.primary_camera
            else (bundle.simulator.primary_camera if bundle.simulator is not None else "agentview")
        )
        if "wrist_camera" in kwargs:
            wri_cam = kwargs.pop("wrist_camera")
        else:
            wri_cam = bundle.embodiment.wrist_camera
        return cls(
            port,
            sam_client,
            graspnet_client,
            primary_camera=pri_cam,
            wrist_camera=wri_cam,
            embodiment=emb,
            sim_spec=sim_spec,
            **kwargs,
        )

    def _use_port_boolean_hold(self) -> bool:
        return str(getattr(self.embodiment, "hold_feedback_mode", "finger_gap")).strip().lower() == "port_boolean"

    def _port_holding_bool(self, prop: dict, arm: Optional[str] = None) -> Tuple[Optional[bool], bool]:
        eff_arm = self.active_arm if arm is None else arm
        fn = getattr(self.port, "port_holding_bool", None)
        if callable(fn):
            return fn(prop, arm=eff_arm)
        return Direct6DoFPort.port_holding_bool(prop, arm=eff_arm)

    def _port_finger_gap(self, prop: dict, arm: Optional[str] = None) -> float:
        eff_arm = self.active_arm if arm is None else arm
        if eff_arm:
            return self.port.finger_gap(
                prop,
                mode=self.embodiment.finger_qpos_mode,
                max_width_m=self.embodiment.max_width_m,
                arm=eff_arm,
            )
        return self.port.finger_gap(
            prop,
            mode=self.embodiment.finger_qpos_mode,
            max_width_m=self.embodiment.max_width_m,
        )

    def _port_gripper_state(self, prop: dict, arm: Optional[str] = None) -> Optional[str]:
        eff_arm = self.active_arm if arm is None else arm
        fn = getattr(self.port, "gripper_state", None)
        if callable(fn):
            return fn(prop, arm=eff_arm)
        return Direct6DoFPort.gripper_state(prop, arm=eff_arm)

    @staticmethod
    def _compute_held_geometry_in_tcp(
        obj_pts: Optional[np.ndarray],
        T_close: np.ndarray,
    ) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], Optional[np.ndarray], float, bool]:
        """Compute object principal axis, major XY axis, normal, elongation, and reliability in closed-TCP frame."""
        axis_tcp: Optional[np.ndarray] = None
        axis_reliable = False
        if obj_pts is not None and np.asarray(obj_pts).shape[0] >= 10:
            pts_arr = np.asarray(obj_pts, dtype=np.float64).reshape(-1, 3)
            centered = pts_arr - np.mean(pts_arr, axis=0, keepdims=True)
            cov = (centered.T @ centered) / float(pts_arr.shape[0])
            evals, evecs = np.linalg.eigh(cov)
            if float(evals[-1]) / max(float(evals[-2]), 1e-8) >= 1.8:
                v_w = evecs[:, -1]
                v_t = T_close[:3, :3].T @ v_w
                vn = float(np.linalg.norm(v_t))
                if vn > 1e-6 and math.isfinite(vn):
                    axis_tcp = v_t / vn
                    axis_reliable = True
        m_xy, _yd, elong_p, s_norm = _compute_obj_pca_axes(obj_pts) if obj_pts is not None and len(obj_pts) >= 6 else (None, None, 1.0, None)
        major_xy_tcp: Optional[np.ndarray] = None
        if m_xy is not None:
            v_m3 = np.array([float(m_xy[0]), float(m_xy[1]), 0.0], dtype=np.float64)
            mt = T_close[:3, :3].T @ v_m3
            mn = float(np.linalg.norm(mt))
            if mn > 1e-6 and math.isfinite(mn):
                major_xy_tcp = mt / mn
        normal_tcp: Optional[np.ndarray] = None
        if s_norm is not None:
            nt = T_close[:3, :3].T @ np.asarray(s_norm, dtype=np.float64).reshape(3)
            nn = float(np.linalg.norm(nt))
            if nn > 1e-6 and math.isfinite(nn):
                normal_tcp = nt / nn
        return axis_tcp, major_xy_tcp, normal_tcp, float(elong_p), axis_reliable

    _UNVERIFIED_HOLD_SRCS: Tuple[str, ...] = ("gap_missing", "state_unknown", "release_unverified")

    @staticmethod
    def _empty_arm_held_dict() -> Dict[str, Any]:
        return {
            "held_id": None,
            "held_label": None,
            "held_status": "released",
            "held_size": None,
            "held_obj_offset_tcp": None,
            "held_pts_tcp": None,
            "held_principal_axis_tcp": None,
            "held_major_axis_xy_tcp": None,
            "held_normal_tcp": None,
            "held_elongation": 1.0,
            "held_reoriented": False,
            "held_axis_reliable": False,
            "held_grasp_gap_m": None,
            "held_close_gap_m": None,
            "held_lift_gap_m": None,
        }

    def _clear_arm_held(self, arm: Optional[str] = None) -> None:
        """Clear all held-object geometry/identity fields and mark ``released`` for one arm."""
        target_arm = arm if arm is not None else getattr(self, "active_arm", None)
        if target_arm and hasattr(self, "_arm_held"):
            self._arm_held[target_arm] = self._empty_arm_held_dict()
        if (not target_arm) or (target_arm == getattr(self, "active_arm", None)):
            self.held_id = None
            self.held_label = None
            self.held_status = "released"
            self.held_size = None
            self.held_obj_offset_tcp = None
            self.held_pts_tcp = None
            self.held_principal_axis_tcp = None
            self.held_major_axis_xy_tcp = None
            self.held_normal_tcp = None
            self.held_elongation = 1.0
            self.held_reoriented = False
            self.held_axis_reliable = False
            self.held_grasp_gap_m = None
            self.held_close_gap_m = None
            self.held_lift_gap_m = None
            if getattr(self, "active_arm", None) and hasattr(self, "_arm_held"):
                self._save_arm_held()

    def _clear_active_held_state(self) -> None:
        """Clear held-object tracking fields for the active arm and persist."""
        self._clear_arm_held(getattr(self, "active_arm", None))

    def _handle_unheld_before_skill(self, hold_src: str) -> str:
        """Apply unified 3-state transition when a skill finds the arm not confirmed holding.

        Returns ``"unverified"`` when evidence is missing/ambiguous (retaining ``held_id`` to
        block duplicate grasps and placement bookkeeping) or ``"released"`` when confirmed empty.
        """
        if hold_src in self._UNVERIFIED_HOLD_SRCS:
            if getattr(self, "held_id", None) is not None:
                self.held_status = "unverified"
                self._save_arm_held()
                return "unverified"
            return "unverified"
        self._clear_active_held_state()
        return "released"

    @staticmethod
    def _release_widened(g_pre: float, g_post: float, max_w: float) -> bool:
        """Return True only when measured gripper width independently widened after open."""
        if not math.isfinite(g_post):
            return False
        if math.isfinite(g_pre):
            return bool(
                (g_post - g_pre) >= 0.012
                or (g_post >= max_w - 0.005 and g_post > g_pre + 0.002)
            )
        return bool(g_post >= max_w - 0.008)

    def _check_arm_available_for_empty_hand(
        self,
        pt_base: np.ndarray,
        *,
        arm: Optional[str] = None,
        skill: str = "pick",
        allow_auto_switch: bool = True,
    ) -> Optional[dict]:
        """Resolve the executing arm FIRST, then refuse if that arm is occupied or unverified."""
        self._save_arm_held()
        prop_occ = self.port.proprioception()
        arm_explicit = bool(arm and self._arm_names and str(arm).strip().lower() in self._arm_names)

        def _arm_occ_info(side: Optional[str]) -> Tuple[bool, bool, bool, Optional[str], Optional[int], str]:
            if side is not None and self._arm_names:
                rec_s = self._arm_held.get(side) if isinstance(self._arm_held.get(side), dict) else {}
                c_id = rec_s.get("held_id")
                c_status = str(rec_s.get("held_status") or ("holding" if c_id is not None else "released"))
                st_s = self._port_gripper_state(prop_occ, arm=side)
                gap_s = self._port_finger_gap(prop_occ, arm=side)
            else:
                c_id = self.held_id
                c_status = str(getattr(self, "held_status", "holding" if c_id is not None else "released"))
                st_s = self._port_gripper_state(prop_occ)
                gap_s = self._port_finger_gap(prop_occ)
            c_held = c_id is not None
            if c_held and c_status not in ("holding", "unverified"):
                c_status = "holding"
            if self._use_port_boolean_hold():
                h_b, _ = self._port_holding_bool(prop_occ, arm=side if self._arm_names else None)
                p_hold = bool(h_b is True)
                p_unknown = bool(st_s not in ("open", "closed") or h_b is None)
            else:
                p_hold = bool(st_s == "closed" and math.isfinite(gap_s) and gap_s > float(self.embodiment.min_hold_gap_m))
                p_unknown = bool(st_s not in ("open", "closed") or (st_s == "closed" and not math.isfinite(gap_s)))
            return c_held, p_hold, p_unknown, st_s, c_id, c_status

        if self._arm_names:
            if arm_explicit:
                chosen_arm = str(arm).strip().lower()
            else:
                pref = "left" if float(pt_base[1]) >= 0.0 else "right"
                other = "right" if pref == "left" else "left"
                pref_c, pref_p, pref_u, _, _, _ = _arm_occ_info(pref)
                oth_c, oth_p, oth_u, _, _, _ = _arm_occ_info(other)
                if allow_auto_switch and (pref_c or pref_p or pref_u) and not (oth_c or oth_p):
                    chosen_arm = other
                else:
                    chosen_arm = pref
            c_held, p_hold, p_unknown, st0, c_id, c_status = _arm_occ_info(chosen_arm)
            other_free = None
            for cand_s in self._arm_names:
                if cand_s != chosen_arm:
                    oc, op, ou, _, _, _ = _arm_occ_info(cand_s)
                    if not (oc or op or (oc and ou)):
                        other_free = cand_s
                        break
            target_arm = chosen_arm
        else:
            c_held, p_hold, p_unknown, st0, c_id, c_status = _arm_occ_info(None)
            other_free = None
            target_arm = self.active_arm

        if c_held or p_hold:
            if c_status == "unverified" or (c_held and p_unknown):
                f_stage = "occupied_unverified"
            elif c_held and st0 == "open":
                f_stage = "occupied_cache_conflict"
            else:
                f_stage = "occupied"
            arm_tag = f"arm '{target_arm}'" if target_arm else "gripper"
            hint = (
                f"; switch to free arm '{other_free}' or place/verify first"
                if other_free
                else "; place, release, or verify the held object first"
            )
            return {
                "ok": False,
                "skill": skill,
                "arm": target_arm,
                "failed_stage": f_stage,
                "held_id": c_id,
                "held_status": c_status if c_held else "holding",
                "message": f"{skill} refused: {arm_tag} is occupied (held_id={c_id}, status={c_status}, gripper={st0}){hint}",
            }

        if self._arm_names:
            self._select_bimanual_arm_for_point(pt_base, arm=target_arm)
        return None

    def _save_arm_held(self) -> None:
        if not self.active_arm:
            return
        cur_status = getattr(self, "held_status", None)
        if cur_status not in ("holding", "released", "unverified"):
            cur_status = "holding" if self.held_id is not None else "released"
        if self.held_id is None:
            cur_status = "released"
        elif cur_status == "released":
            cur_status = "holding"
        self._arm_held[self.active_arm] = {
            "held_id": self.held_id,
            "held_label": self.held_label,
            "held_status": cur_status,
            "held_size": self.held_size.copy() if self.held_size is not None else None,
            "held_obj_offset_tcp": self.held_obj_offset_tcp.copy() if self.held_obj_offset_tcp is not None else None,
            "held_pts_tcp": self.held_pts_tcp.copy() if self.held_pts_tcp is not None else None,
            "held_principal_axis_tcp": self.held_principal_axis_tcp.copy() if self.held_principal_axis_tcp is not None else None,
            "held_major_axis_xy_tcp": self.held_major_axis_xy_tcp.copy() if self.held_major_axis_xy_tcp is not None else None,
            "held_normal_tcp": self.held_normal_tcp.copy() if self.held_normal_tcp is not None else None,
            "held_elongation": float(self.held_elongation),
            "held_reoriented": bool(self.held_reoriented),
            "held_axis_reliable": bool(self.held_axis_reliable or (self.held_principal_axis_tcp is not None)),
            "held_grasp_gap_m": (float(self.held_grasp_gap_m) if self.held_grasp_gap_m is not None and math.isfinite(float(self.held_grasp_gap_m)) else None),
            "held_close_gap_m": (float(self.held_close_gap_m) if self.held_close_gap_m is not None and math.isfinite(float(self.held_close_gap_m)) else None),
            "held_lift_gap_m": (float(self.held_lift_gap_m) if self.held_lift_gap_m is not None and math.isfinite(float(self.held_lift_gap_m)) else None),
        }

    def _load_arm_held(self, arm: str) -> None:
        st = self._arm_held.get(arm) or {}
        self.held_id = st.get("held_id")
        self.held_label = st.get("held_label")
        raw_st = st.get("held_status")
        if self.held_id is None:
            self.held_status = "released"
        elif raw_st in ("holding", "unverified"):
            self.held_status = str(raw_st)
        else:
            self.held_status = "holding"
        hs = st.get("held_size")
        self.held_size = hs.copy() if hs is not None else None
        ho = st.get("held_obj_offset_tcp")
        self.held_obj_offset_tcp = ho.copy() if ho is not None else None
        hp = st.get("held_pts_tcp")
        self.held_pts_tcp = hp.copy() if hp is not None else None
        ha = st.get("held_principal_axis_tcp")
        self.held_principal_axis_tcp = ha.copy() if ha is not None else None
        hm = st.get("held_major_axis_xy_tcp")
        self.held_major_axis_xy_tcp = hm.copy() if hm is not None else None
        hn = st.get("held_normal_tcp")
        self.held_normal_tcp = hn.copy() if hn is not None else None
        self.held_elongation = float(st.get("held_elongation", 1.0))
        self.held_reoriented = bool(st.get("held_reoriented", False))
        self.held_axis_reliable = bool(st.get("held_axis_reliable", False) or (self.held_principal_axis_tcp is not None))
        raw_gg = st.get("held_grasp_gap_m")
        self.held_grasp_gap_m = float(raw_gg) if raw_gg is not None and math.isfinite(float(raw_gg)) else None
        raw_cg = st.get("held_close_gap_m")
        self.held_close_gap_m = float(raw_cg) if raw_cg is not None and math.isfinite(float(raw_cg)) else None
        raw_lg = st.get("held_lift_gap_m")
        self.held_lift_gap_m = float(raw_lg) if raw_lg is not None and math.isfinite(float(raw_lg)) else None

    def _arm_shoulder_y(self, arm: Optional[str]) -> float:
        if not self._arm_names:
            return 0.0
        sh_y_off = float(getattr(self.embodiment, "arm_shoulder_y_m", 0.0) or 0.0)
        if arm == "left":
            return sh_y_off
        if arm == "right":
            return -sh_y_off
        return 0.0

    def _arm_is_holding(self, prop: dict, arm: Optional[str] = None) -> bool:
        if self._arm_names:
            self._save_arm_held()
        side = self.active_arm if arm is None else arm
        if side is None or side == self.active_arm:
            hid = self.held_id
        else:
            hid = (self._arm_held.get(side) or {}).get("held_id")
        if hid is None:
            return False
        st = self._port_gripper_state(prop, arm=side)
        if self._use_port_boolean_hold():
            h_b, _ = self._port_holding_bool(prop, arm=side)
            return bool(st == "closed" and h_b is True)
        gap = self._port_finger_gap(prop, arm=side)
        return bool(
            st == "closed"
            and math.isfinite(gap)
            and gap > float(self.embodiment.min_hold_gap_m)
        )

    def _filter_all_arms(
        self,
        pts_base: np.ndarray,
        T_cur: np.ndarray,
        *,
        holding: bool = False,
        header: Optional[dict] = None,
    ) -> np.ndarray:
        """Filter active arm plus any inactive/capture-time arm poses (bimanual safe)."""
        active_sh = self._arm_shoulder_y(self.active_arm)
        extra: List[Tuple[np.ndarray, float, bool]] = []
        arms_src: Optional[dict] = None
        arms_prop: Optional[dict] = None
        if isinstance(header, dict) and isinstance(header.get("arms"), dict):
            arms_src = header["arms"]
            arms_prop = header
        elif self._arm_names:
            try:
                pr = self.port.proprioception()
                if isinstance(pr, dict) and isinstance(pr.get("arms"), dict):
                    arms_src = pr["arms"]
                    arms_prop = pr
            except Exception:
                arms_src = None
        if isinstance(arms_src, dict):
            for side, ad in arms_src.items():
                if side == self.active_arm or not isinstance(ad, dict) or ad.get("tcp_root") is None:
                    continue
                side_hold = self._arm_is_holding(arms_prop, arm=side) if arms_prop is not None else False
                extra.append((np.asarray(ad["tcp_root"], dtype=np.float64), self._arm_shoulder_y(side), side_hold))
        # Also filter capture-time arm poses so parked/residual arm ghosts never trigger false roofs.
        if self._scene_arm_tcps:
            for side, T_cap in self._scene_arm_tcps.items():
                if T_cap is None:
                    continue
                side_hold = self._arm_is_holding(arms_prop, arm=side) if arms_prop is not None else False
                extra.append((np.asarray(T_cap, dtype=np.float64), self._arm_shoulder_y(side), side_hold))
        return _filter_robot_arm_points(
            pts_base,
            T_cur,
            self.embodiment,
            holding=holding,
            shoulder_y_m=active_sh,
            extra_arms=extra if extra else None,
        )

    def _select_bimanual_arm_for_point(self, pt_base: np.ndarray, arm: Optional[str] = None) -> None:
        if not self._arm_names:
            return
        want_arm = (
            str(arm).strip().lower()
            if (arm and str(arm).strip().lower() in self._arm_names)
            else ("left" if float(pt_base[1]) >= 0.0 else "right")
        )
        if want_arm != self.active_arm:
            if self.held_id is None:
                cur_home = self._arm_home_tcp.get(self.active_arm) if self.active_arm else self._home_tcp
                if cur_home is not None:
                    try:
                        if float(np.linalg.norm(self.port.tcp_pose()[:3, 3] - cur_home[:3, 3])) > 0.08:
                            self.retract_home()
                    except Exception:
                        pass
            self.use_arm(want_arm)

    def use_arm(self, arm: str) -> dict:
        """Switch active arm and matching wrist camera while preserving per-arm held objects."""
        if not self._arm_names:
            return {"ok": False, "skill": "use_arm", "message": "embodiment is single-arm"}
        side = str(arm or "").strip().lower()
        if side not in self._arm_names:
            return {"ok": False, "skill": "use_arm", "message": f"unknown arm {arm!r}; expected {list(self._arm_names)}"}
        if self.active_arm:
            self._save_arm_held()
        self.active_arm = side
        if hasattr(self.port, "active_arm"):
            self.port.active_arm = side
        cam = self._arm_wrist_cam.get(side)
        if cam:
            self.wrist_camera = cam
        self._load_arm_held(side)
        if side in self._arm_home_tcp:
            self._home_tcp = self._arm_home_tcp[side].copy()
        return {
            "ok": True,
            "skill": "use_arm",
            "active_arm": side,
            "wrist_camera": self.wrist_camera,
            "held_id": self.held_id,
            "held_label": self.held_label,
            "message": f"switched active arm to {side} (wrist_cam={self.wrist_camera})",
        }

    def retract_home(self, arm: Optional[str] = None) -> dict:
        """Lift and retract the specified (or active) arm safely to its initial home pose."""
        prev_arm = self.active_arm
        target_arm = str(arm).strip().lower() if arm else self.active_arm
        if target_arm and self._arm_names and target_arm != self.active_arm:
            sw = self.use_arm(target_arm)
            if not sw.get("ok"):
                return sw
        home = self._arm_home_tcp.get(self.active_arm) if self.active_arm else self._home_tcp
        if home is None:
            home = self._home_tcp
        if home is None:
            if prev_arm and prev_arm != self.active_arm:
                self.use_arm(prev_arm)
            return {"ok": False, "skill": "retract_home", "message": "home TCP not yet recorded"}
        T_now = self.port.tcp_pose()
        safe_z = min(
            float(self.embodiment.z_ceiling_m),
            max(float(T_now[2, 3]) + 0.08, float(home[2, 3])),
        )
        if safe_z > float(T_now[2, 3]) + 0.02:
            T_up = T_now.copy()
            T_up[2, 3] = safe_z
            self.port.move_tcp_6dof(T_up, tol_pos=0.025, tol_rot_rad=0.25, step_m=0.09, max_steps_per_wp=16)
        ok, _ = self.port.move_tcp_6dof(home, tol_pos=0.030, tol_rot_rad=0.25, step_m=0.10, max_steps_per_wp=18)
        used = self.active_arm
        final_err = float(np.linalg.norm(self.port.tcp_pose()[:3, 3] - home[:3, 3]))
        home_ok = bool(ok or final_err <= 0.05)
        if prev_arm and prev_arm != self.active_arm:
            self.use_arm(prev_arm)
        return {
            "ok": home_ok,
            "skill": "retract_home",
            "arm": used,
            "err_m": round(final_err, 4),
            "message": (
                f"retracted {used or 'active'} arm home"
                if home_ok
                else f"failed to retract {used or 'active'} arm home (err={final_err:.3f}m)"
            ),
        }

    def _default_down_rotation(self) -> np.ndarray:
        return np.asarray(self.embodiment.default_down_rotation, dtype=np.float64).reshape(3, 3)

    def _horizontal_axes(self) -> Tuple[np.ndarray, np.ndarray]:
        """Return unit 2D ``(right_xy, away_xy)`` axes honoring ``sim_spec.semantic_frame`` when table-anchored."""
        if (
            self.sim_spec is not None
            and str(getattr(self.sim_spec.semantic_frame, "convention", "")) == "table_world"
        ):
            r_raw = np.asarray(self.sim_spec.semantic_frame.right_vec[:2], dtype=np.float64)
            b_raw = np.asarray(self.sim_spec.semantic_frame.back_vec[:2], dtype=np.float64)
            rn = float(np.linalg.norm(r_raw))
            bn = float(np.linalg.norm(b_raw))
            if rn > 1e-6 and bn > 1e-6:
                return r_raw / rn, b_raw / bn
        return _camera_horizontal_axes(self.T_base_cam_cv)

    def _in_workspace(self, pt: np.ndarray) -> bool:
        cx_b, cy_b, cz_b = float(pt[0]), float(pt[1]), float(pt[2])
        rad_xy = math.hypot(cx_b, cy_b)
        inner_r = float(self.embodiment.ws_inner_radius_m)
        inner_z = max(0.08, float(self.embodiment.base_exclusion_z_min_m))
        return not (
            cx_b < self.ws_x_range[0]
            or cx_b > self.ws_x_range[1]
            or cy_b < self.ws_y_range[0]
            or cy_b > self.ws_y_range[1]
            or rad_xy > self.ws_max_radius_m
            or cz_b < self.ws_z_range[0]
            or cz_b > self.ws_z_range[1]
            or (rad_xy < inner_r and cz_b > inner_z)
        )

    def _clip_points_to_workspace(self, pts: np.ndarray) -> np.ndarray:
        arr = np.asarray(pts, dtype=np.float64).reshape(-1, 3)
        if arr.shape[0] == 0:
            return arr
        rad_xy = np.hypot(arr[:, 0], arr[:, 1])
        inner_r = float(self.embodiment.ws_inner_radius_m)
        inner_z = max(0.08, float(self.embodiment.base_exclusion_z_min_m))
        keep = (
            (arr[:, 0] >= self.ws_x_range[0])
            & (arr[:, 0] <= self.ws_x_range[1])
            & (arr[:, 1] >= self.ws_y_range[0])
            & (arr[:, 1] <= self.ws_y_range[1])
            & (rad_xy <= self.ws_max_radius_m)
            & (arr[:, 2] >= self.ws_z_range[0])
            & (arr[:, 2] <= self.ws_z_range[1])
            & ~((rad_xy < inner_r) & (arr[:, 2] > inner_z))
        )
        return arr[keep]

    def observe(
        self,
        prompts: Sequence[str],
        *,
        threshold: Optional[float] = None,
        active_recenter: bool = False,
        allow_held_arm_targets: bool = False,
    ) -> dict:
        """Segment task-relevant open-vocab phrases across primary (+ wrist) views and fuse in 3D."""
        self._ensure_initial_odom()
        if active_recenter and self.held_id is None and self._home_tcp is not None:
            try:
                T_now = self.port.tcp_pose()
                if float(np.linalg.norm(T_now[:3, 3] - self._home_tcp[:3, 3])) > 0.10:
                    home_z = float(self._home_tcp[2, 3])
                    if float(T_now[2, 3]) < home_z - 0.08:
                        has_roof = False
                        if self.scene_pts_base is not None and self.scene_pts_base.shape[0] > 0:
                            bg_rc = _filter_robot_arm_points(
                                self.scene_pts_base, T_now, self.embodiment, holding=False
                            )
                            if bg_rc.shape[0] > 0:
                                d_xy_rc = np.linalg.norm(bg_rc[:, :2] - T_now[:2, 3], axis=1)
                                in_z_rc = (
                                    (bg_rc[:, 2] >= float(T_now[2, 3]) + 0.05)
                                    & (bg_rc[:, 2] <= float(T_now[2, 3]) + 0.30)
                                )
                                has_roof = int(np.count_nonzero((d_xy_rc <= 0.14) & in_z_rc)) >= 15
                        if not has_roof:
                            T_lift_rc = T_now.copy()
                            T_lift_rc[2, 3] = min(float(self.embodiment.z_ceiling_m) - 0.03, home_z)
                            if float(T_lift_rc[2, 3]) > float(T_now[2, 3]) + 0.02:
                                self.port.move_tcp_6dof(
                                    T_lift_rc, tol_pos=0.030, tol_rot_rad=0.25, step_m=0.10, max_steps_per_wp=12
                                )
                    self.port.move_tcp_6dof(
                        self._home_tcp, tol_pos=0.030, tol_rot_rad=0.25, step_m=0.10, max_steps_per_wp=14
                    )
            except Exception:
                pass
        clean_prompts = [p.strip() for p in prompts if str(p).strip()]
        if not clean_prompts and self.last_prompts:
            clean_prompts = list(self.last_prompts)
        clean_prompts = list(dict.fromkeys(clean_prompts))[:24]
        self.last_prompts = clean_prompts

        kin = self.port.kinematics()
        cap_pri = self.capture_raw(self.primary_camera, kin=kin)
        rgb, depth, fovy, T_bc = cap_pri["rgb"], cap_pri["depth"], cap_pri["fovy"], cap_pri["T_base_cam_cv"]
        h, w = rgb.shape[:2]
        self._last_primary_depth = depth
        self._last_primary_fovy = float(fovy)

        cap_wri: Optional[dict] = None
        if self.enable_dual_view and self.wrist_camera and self.wrist_camera in (kin.get("views") or {}):
            try:
                cap_wri = self.capture_raw(self.wrist_camera, kin=kin)
            except Exception:
                cap_wri = None
        self._last_wrist_cap = cap_wri

        extra_caps: Dict[str, dict] = {}
        if self.enable_dual_view and self.extra_cameras:
            kin_views = kin.get("views") or {}
            for ecam in self.extra_cameras:
                if ecam and ecam not in (self.primary_camera, self.wrist_camera) and ecam in kin_views:
                    try:
                        ecap = self.capture_raw(ecam, kin=kin)
                        ed = np.asarray(ecap.get("depth"), dtype=np.float64)
                        valid_ed = ed[np.isfinite(ed) & (ed > 0.01)]
                        # Skip side cameras clipped inside open doors/walls (>=55% pixels closer than 22cm).
                        if valid_ed.size > 0 and float(np.mean(valid_ed < 0.22)) >= 0.55:
                            continue
                        extra_caps[ecam] = ecap
                    except Exception:
                        pass
        self._last_extra_caps = extra_caps

        tcp_T = self.port.tcp_pose(cap_pri["header"])
        if self._arm_names and isinstance(cap_pri["header"].get("arms"), dict):
            cap_arms: Dict[str, np.ndarray] = {}
            for _side in self._arm_names:
                _ad = cap_pri["header"]["arms"].get(_side)
                if isinstance(_ad, dict) and _ad.get("tcp_root") is not None:
                    _T_side = np.asarray(_ad["tcp_root"], dtype=np.float64).reshape(4, 4).copy()
                    cap_arms[_side] = _T_side
                    if _side not in self._arm_home_tcp:
                        self._arm_home_tcp[_side] = _T_side.copy()
            self._scene_arm_tcps = cap_arms
        else:
            self._scene_arm_tcps = {self.active_arm or "main": tcp_T.copy()}
        if self.active_arm and self.active_arm not in self._arm_home_tcp:
            self._arm_home_tcp[self.active_arm] = tcp_T.copy()
        if self._home_tcp is None:
            self._home_tcp = tcp_T.copy()
        arm_ctx = self._collect_arm_filter_context(cap_pri["header"], tcp_T)
        currently_holding = bool(arm_ctx["currently_holding"])
        arm_holding_map: Dict[str, bool] = arm_ctx["arm_holding_map"]
        all_held_ids: set[int] = arm_ctx["all_held_ids"]
        holding_arm_tcps: Dict[str, np.ndarray] = arm_ctx["holding_arm_tcps"]
        extra_body_arms: List[Tuple[np.ndarray, float, bool]] = arm_ctx["extra_body_arms"]
        body_filtered_records: List[Dict[str, Any]] = []
        suppressed_records: List[Dict[str, Any]] = []

        # Dual-view 3D scene point cloud with robot-body self-exclusion (base + TCP(s) + forearm capsule(s)).
        room_max_depth = 6.5 if self.embodiment.mobile_base else 4.0
        stride_pri = 2 if max(h, w) >= 512 else 1
        pts_cv_pri, pts_base_pri = _unproject_opencv_cloud(depth, fovy, T_bc, max_depth=room_max_depth, stride=stride_pri)
        if pts_base_pri.shape[0] > 0:
            filtered_pri = self._filter_all_arms(
                pts_base_pri, tcp_T, holding=currently_holding, header=cap_pri["header"]
            )
            if filtered_pri.shape[0] >= 50:
                pts_base_pri = filtered_pri

        scene_chunks: List[np.ndarray] = []
        if pts_base_pri.shape[0] > 0:
            scene_chunks.append(pts_base_pri)

        for _ecam, ecap in extra_caps.items():
            e_rgb, e_depth, e_fovy, e_T_bc = (
                ecap["rgb"], ecap["depth"], ecap["fovy"], ecap["T_base_cam_cv"]
            )
            eh, ew = e_rgb.shape[:2]
            stride_e = 2 if max(eh, ew) >= 512 else 1
            _, e_pts_base = _unproject_opencv_cloud(
                e_depth, e_fovy, e_T_bc, min_depth=0.05, max_depth=room_max_depth, stride=stride_e
            )
            if e_pts_base.shape[0] > 0:
                e_pts_base = self._filter_all_arms(
                    e_pts_base, tcp_T, holding=currently_holding, header=cap_pri["header"]
                )
                e_pts_base = self._clip_points_to_workspace(e_pts_base)
                if e_pts_base.shape[0] > 0:
                    scene_chunks.append(e_pts_base)

        if cap_wri is not None:
            w_rgb, w_depth, w_fovy, w_T_bc = (
                cap_wri["rgb"], cap_wri["depth"], cap_wri["fovy"], cap_wri["T_base_cam_cv"]
            )
            wh, ww = w_rgb.shape[:2]
            stride_wri = 3 if max(wh, ww) >= 512 else (2 if max(wh, ww) >= 256 else 1)
            _, w_pts_base = _unproject_opencv_cloud(
                w_depth, w_fovy, w_T_bc, min_depth=0.07, max_depth=2.0, stride=stride_wri
            )
            if w_pts_base.shape[0] > 0:
                w_pts_base = _filter_gripper_points(
                    w_pts_base,
                    tcp_T,
                    holding=currently_holding,
                    R_hand_to_tool=self.embodiment.R_hand_to_tool,
                    embodiment=self.embodiment,
                )
                w_pts_base = self._filter_all_arms(
                    w_pts_base, tcp_T, holding=currently_holding, header=cap_pri["header"]
                )
                w_pts_base = self._clip_points_to_workspace(w_pts_base)
                if w_pts_base.shape[0] > 0:
                    scene_chunks.append(w_pts_base)

        self.pri_scene_pts_base = pts_base_pri
        if pts_base_pri.shape[0] > 0:
            pri_cv_f = _world_to_opencv(pts_base_pri, T_bc)
            self.pri_scene_pts_cv = pri_cv_f[pri_cv_f[:, 2] > 0.05] if pri_cv_f.shape[0] > 0 else np.zeros((0, 3))
        else:
            self.pri_scene_pts_cv = pts_cv_pri

        if scene_chunks:
            if len(scene_chunks) > 1:
                fused_scene = _voxel_downsample(np.concatenate(scene_chunks, axis=0), voxel_m=0.004)
            else:
                fused_scene = scene_chunks[0]
            self.scene_pts_base = fused_scene
            pts_cv_all = _world_to_opencv(fused_scene, T_bc)
            self.scene_pts_cv = pts_cv_all[pts_cv_all[:, 2] > 0.05] if pts_cv_all.shape[0] > 0 else np.zeros((0, 3))
        else:
            self.scene_pts_base = pts_base_pri
            self.scene_pts_cv = pts_cv_pri

        thr = self.sam_threshold if threshold is None else float(threshold)

        def _sam_png(arr: np.ndarray) -> bytes:
            ah, aw = arr.shape[:2]
            if self.sam_min_px > 0 and max(ah, aw) > 0 and max(ah, aw) < self.sam_min_px:
                sc = float(self.sam_min_px) / float(max(ah, aw))
                up = Image.fromarray(np.asarray(arr, dtype=np.uint8)).resize(
                    (max(1, int(round(aw * sc))), max(1, int(round(ah * sc)))),
                    Image.BILINEAR,
                )
                return _png_bytes(np.asarray(up, dtype=np.uint8))
            return _png_bytes(arr)

        png_pri = _sam_png(rgb)
        png_wri = _sam_png(cap_wri["rgb"]) if cap_wri is not None else None
        png_extras = {ecam: _sam_png(ecap["rgb"]) for ecam, ecap in extra_caps.items()}

        def _segment_image(png_bytes: bytes, prompt_list: Sequence[str], thr_val: float) -> list:
            if not prompt_list:
                return []
            out_d: list = []
            for i in range(0, len(prompt_list), 16):
                chunk = list(prompt_list[i : i + 16])
                try:
                    out_d.extend(self.sam_client.segment(png_bytes, chunk, thr_val))
                except Exception:
                    continue
            return out_d

        def _segment_all_views(
            prompt_list: Sequence[str], thr_val: float
        ) -> Tuple[list, list, Dict[str, list]]:
            if not prompt_list:
                return [], [], {ec: [] for ec in png_extras}
            if png_wri is None and not png_extras:
                return _segment_image(png_pri, prompt_list, thr_val), [], {}
            n_workers = min(4, 1 + (1 if png_wri is not None else 0) + len(png_extras))
            with ThreadPoolExecutor(max_workers=n_workers) as pool:
                f_pri = pool.submit(_segment_image, png_pri, prompt_list, thr_val)
                f_wri = pool.submit(_segment_image, png_wri, prompt_list, thr_val) if png_wri is not None else None
                f_ext = {ec: pool.submit(_segment_image, ep, prompt_list, thr_val) for ec, ep in png_extras.items()}
                return (
                    f_pri.result(),
                    f_wri.result() if f_wri is not None else [],
                    {ec: fu.result() for ec, fu in f_ext.items()},
                )

        raw_pri, raw_wri, raw_extras = _segment_all_views(clean_prompts, thr)

        # Sort descending by score and deduplicate overlapping masks (IoU >= 0.65).
        def _merge_dets(
            dets_in: list,
            shape_hw: Tuple[int, int],
            existing: Optional[list] = None,
        ) -> List[Tuple[str, float, np.ndarray, Dict[str, float]]]:
            out_m = list(existing or [])
            min_mask_px = max(6, int(round(16.0 * (shape_hw[0] * shape_hw[1]) / (512.0 * 512.0))))
            dets_sorted = sorted(dets_in, key=lambda d: float(d[1]), reverse=True)
            for label, score, mask in dets_sorted:
                m_arr = np.asarray(mask, dtype=bool)
                if m_arr.shape != shape_hw:
                    if m_arr.ndim != 2 or m_arr.size == 0:
                        continue
                    m_img = Image.fromarray(m_arr.astype(np.uint8) * 255).resize(
                        (shape_hw[1], shape_hw[0]),
                        Image.NEAREST,
                    )
                    m_bool = np.asarray(m_img, dtype=np.uint8) > 127
                else:
                    m_bool = m_arr
                if int(np.count_nonzero(m_bool)) < min_mask_px:
                    continue
                dup = False
                for _m_lbl, _m_sc, m_mask, m_lbls in out_m:
                    if _mask_iou(m_bool, m_mask) >= 0.65:
                        m_lbls[str(label)] = max(m_lbls.get(str(label), 0.0), float(score))
                        dup = True
                        break
                if not dup:
                    out_m.append((str(label), float(score), m_bool, {str(label): float(score)}))
            return out_m

        merged_pri = _merge_dets(raw_pri, (h, w))
        merged_wri = (
            _merge_dets(raw_wri, (cap_wri["rgb"].shape[0], cap_wri["rgb"].shape[1]))
            if cap_wri is not None
            else []
        )
        merged_extras: Dict[str, list] = {
            ecam: _merge_dets(
                raw_extras.get(ecam) or [],
                (ecap["rgb"].shape[0], ecap["rgb"].shape[1]),
            )
            for ecam, ecap in extra_caps.items()
        }

        def _build_objs(
            merged_list: List[Tuple[str, float, np.ndarray, Dict[str, float]]],
            cam_name: str,
            cam_depth: np.ndarray,
            cam_fovy: float,
            cam_T_bc: np.ndarray,
            img_h: int,
            img_w: int,
            *,
            is_wrist: bool = False,
        ) -> List[TrackedObj]:
            out_objs: List[TrackedObj] = []
            max_area_frac = 0.50 if is_wrist else 0.45
            min_d = 0.07 if is_wrist else 0.05
            max_d = 2.0 if is_wrist else room_max_depth
            for idx, (label, score, m_bool, lbls) in enumerate(merged_list):
                ys, xs = np.nonzero(m_bool)
                if ys.size < 16:
                    continue
                if float(ys.size) / float(max(img_h * img_w, 1)) > max_area_frac:
                    continue
                _, o_pts = _unproject_opencv_cloud(
                    cam_depth, cam_fovy, cam_T_bc, mask=m_bool, min_depth=min_d, max_depth=max_d
                )
                if o_pts.shape[0] < 12:
                    continue
                n_raw_pts = o_pts.shape[0]
                o_pts = _filter_robot_body_for_object(
                    o_pts,
                    tcp_T,
                    self.embodiment,
                    holding=currently_holding,
                    shoulder_y_m=self._arm_shoulder_y(self.active_arm),
                    extra_arms=extra_body_arms if extra_body_arms else None,
                )
                if o_pts.shape[0] < 12 or o_pts.shape[0] < int(math.ceil(0.35 * n_raw_pts)):
                    body_filtered_records.append(
                        {
                            "label": str(label),
                            "view": str(cam_name),
                            "raw_pts": int(n_raw_pts),
                            "kept_pts": int(o_pts.shape[0]),
                        }
                    )
                    continue
                o_pts = _trim_depth_outliers(o_pts)
                o_pts = _voxel_downsample(o_pts, voxel_m=0.003)
                if o_pts.shape[0] < 10:
                    continue
                center, size, bmin = _robust_bbox(o_pts)
                bmax = bmin + size
                if not self._in_workspace(center):
                    continue
                x0, y0, x1, y1 = int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())
                edge_px = max(2, int(round(0.01 * min(img_w, img_h))))
                clipped = (x0 <= edge_px or y0 <= edge_px or x1 >= img_w - 1 - edge_px or y1 >= img_h - 1 - edge_px)
                crop_frac = float(self.embodiment.wrist_cam_crop_bottom_frac)
                if is_wrist and crop_frac > 0.0 and y1 >= int((1.0 - crop_frac - 0.02) * img_h):
                    clipped = True
                hollow_flag = is_truly_hollow(o_pts, center[:2], size[:2], float(bmin[2]), float(bmax[2]))
                c_xy = (
                    float(0.5 * (x0 + x1) / max(img_w, 1)),
                    float(0.5 * (y0 + y1) / max(img_h, 1)),
                )
                m_xy, y_deg, elong, s_norm = _compute_obj_pca_axes(o_pts)
                if is_wrist:
                    out_objs.append(
                        TrackedObj(
                            id=idx,
                            label=label,
                            score=score,
                            center=center,
                            size=size,
                            top_z=float(bmax[2]),
                            bottom_z=float(bmin[2]),
                            pts_base=o_pts,
                            mask=np.zeros((h, w), dtype=bool),
                            box_xyxy=(0, 0, 0, 0),
                            labels=dict(lbls),
                            img_xy=(0.5, 0.5),
                            views=(cam_name,),
                            primary_projected=False,
                            has_primary_box=False,
                            wrist_mask=m_bool,
                            wrist_box_xyxy=(x0, y0, x1, y1),
                            wrist_img_xy=c_xy,
                            wrist_clipped=clipped,
                            is_hollow=hollow_flag,
                            major_axis_xy=m_xy,
                            axis_yaw_deg=y_deg,
                            elongation=elong,
                            surface_normal=s_norm,
                        )
                    )
                else:
                    out_objs.append(
                        TrackedObj(
                            id=idx,
                            label=label,
                            score=score,
                            center=center,
                            size=size,
                            top_z=float(bmax[2]),
                            bottom_z=float(bmin[2]),
                            pts_base=o_pts,
                            mask=m_bool,
                            box_xyxy=(x0, y0, x1, y1),
                            labels=dict(lbls),
                            img_xy=c_xy,
                            views=(cam_name,),
                            primary_projected=False,
                            has_primary_box=True,
                            primary_clipped=clipped,
                            is_hollow=hollow_flag,
                            major_axis_xy=m_xy,
                            axis_yaw_deg=y_deg,
                            elongation=elong,
                            surface_normal=s_norm,
                        )
                    )
            return out_objs

        def _fuse_dual_view_objs(pri_list: List[TrackedObj], wri_list: List[TrackedObj]) -> List[TrackedObj]:
            if not wri_list:
                return list(pri_list)
            pairs: List[Tuple[float, int, int]] = []
            for wi, wo in enumerate(wri_list):
                w_bmin = wo.center - 0.5 * wo.size
                w_bmax = wo.center + 0.5 * wo.size
                s2 = max(float(wo.size[0]), float(wo.size[1]), 0.02)
                for pi, po in enumerate(pri_list):
                    p_bmin = po.center - 0.5 * po.size
                    p_bmax = po.center + 0.5 * po.size
                    d3 = float(np.linalg.norm(po.center - wo.center))
                    dxy = float(np.linalg.norm(po.center[:2] - wo.center[:2]))
                    z_overlap = (po.bottom_z <= wo.top_z + 0.03) and (wo.bottom_z <= po.top_z + 0.03)
                    s1 = max(float(po.size[0]), float(po.size[1]), 0.02)
                    xy_ratio = max(s1, s2) / min(s1, s2)
                    iou_3d = _aabb_iou_3d(p_bmin, p_bmax, w_bmin, w_bmax)
                    matched = (
                        (((d3 <= 0.065) or (dxy <= 0.065 and z_overlap)) and xy_ratio <= 2.5)
                        or (iou_3d >= 0.25)
                    )
                    if (not matched) and wo.wrist_clipped and wo.pts_base.shape[0] > 0:
                        in_p = np.all(
                            (wo.pts_base >= p_bmin - 0.03) & (wo.pts_base <= p_bmax + 0.03),
                            axis=1,
                        )
                        if float(np.mean(in_p)) >= 0.50:
                            matched = True
                    if matched:
                        pairs.append((d3, wi, pi))
            pairs.sort(key=lambda t: t[0])
            used_w: set[int] = set()
            used_p: set[int] = set()
            combined = list(pri_list)
            for _d3, wi, pi in pairs:
                if wi in used_w or pi in used_p:
                    continue
                used_w.add(wi)
                used_p.add(pi)
                po = combined[pi]
                wo = wri_list[wi]
                fused_pts = _merge_two_view_clouds(
                    po.pts_base,
                    wo.pts_base,
                    pri_clipped=po.primary_clipped,
                    wri_clipped=wo.wrist_clipped,
                    voxel_m=0.003,
                )
                center, size, bmin = _robust_bbox(fused_pts)
                bmax = bmin + size
                po.pts_base = fused_pts
                po.center = center
                po.size = size
                po.bottom_z = float(bmin[2])
                po.top_z = float(bmax[2])
                po.is_hollow = is_truly_hollow(fused_pts, center[:2], size[:2], float(bmin[2]), float(bmax[2]))
                for k_lbl, v_sc in wo.labels.items():
                    po.labels[k_lbl] = max(po.labels.get(k_lbl, 0.0), float(v_sc))
                if wo.score > po.score + 0.10:
                    po.label = wo.label
                po.score = max(po.score, wo.score)
                if self.wrist_camera not in po.views:
                    po.views = tuple(po.views) + (self.wrist_camera,)
                po.wrist_mask = wo.wrist_mask
                po.wrist_box_xyxy = wo.wrist_box_xyxy
                po.wrist_img_xy = wo.wrist_img_xy
                po.wrist_clipped = wo.wrist_clipped

            for wi, wo in enumerate(wri_list):
                if wi in used_w:
                    continue
                # Wrist-only recovered object: project into primary camera for SoM & image-frame coords.
                uv, pz = _project_base_to_opencv(wo.pts_base, T_bc, fovy, w, h)
                valid_p = (
                    np.isfinite(pz)
                    & (pz > 0.05)
                    & (uv[:, 0] >= 0.0)
                    & (uv[:, 0] < float(w))
                    & (uv[:, 1] >= 0.0)
                    & (uv[:, 1] < float(h))
                )
                if int(np.count_nonzero(valid_p)) >= 6:
                    u_in = uv[valid_p, 0]
                    v_in = uv[valid_p, 1]
                    x0 = int(max(0, math.floor(float(np.percentile(u_in, 3)))))
                    y0 = int(max(0, math.floor(float(np.percentile(v_in, 3)))))
                    x1 = int(min(w - 1, math.ceil(float(np.percentile(u_in, 97)))))
                    y1 = int(min(h - 1, math.ceil(float(np.percentile(v_in, 97)))))
                    wo.box_xyxy = (x0, y0, max(x0 + 1, x1), max(y0 + 1, y1))
                    wo.has_primary_box = True
                    wo.primary_projected = True
                    wo.img_xy = (
                        float(0.5 * (wo.box_xyxy[0] + wo.box_xyxy[2]) / max(w, 1)),
                        float(0.5 * (wo.box_xyxy[1] + wo.box_xyxy[3]) / max(h, 1)),
                    )
                    # Drop tiny border-clipped wrist slivers that already sit inside a primary object box.
                    w_area = int(np.count_nonzero(wo.wrist_mask)) if wo.wrist_mask is not None else 0
                    sliver_max_px = (
                        max(20, int(round(0.002 * cap_wri["rgb"].shape[0] * cap_wri["rgb"].shape[1])))
                        if cap_wri is not None
                        else 500
                    )
                    if wo.wrist_clipped and w_area < sliver_max_px:
                        bx0, by0, bx1, by1 = wo.box_xyxy
                        b_area = max(1, (bx1 - bx0) * (by1 - by0))
                        redundant = False
                        for po in pri_list:
                            px0, py0, px1, py1 = po.box_xyxy
                            ix0, iy0 = max(bx0, px0), max(by0, py0)
                            ix1, iy1 = min(bx1, px1), min(by1, py1)
                            inter = max(0, ix1 - ix0) * max(0, iy1 - iy0)
                            if (float(inter) / float(b_area)) >= 0.4:
                                redundant = True
                                break
                        if redundant:
                            continue
                else:
                    c_uv, c_z = _project_base_to_opencv(wo.center.reshape(1, 3), T_bc, fovy, w, h)
                    wo.box_xyxy = (0, 0, 0, 0)
                    wo.has_primary_box = False
                    wo.primary_projected = False
                    if c_z.size == 1 and math.isfinite(float(c_z[0])) and float(c_z[0]) > 0.05:
                        wo.img_xy = (
                            float(np.clip(c_uv[0, 0] / max(w, 1), 0.0, 1.0)),
                            float(np.clip(c_uv[0, 1] / max(h, 1), 0.0, 1.0)),
                        )
                    else:
                        wo.img_xy = (0.5, 0.5)
                wo.views = (self.wrist_camera,)
                combined.append(wo)
            return combined

        def _fuse_extra_view_objs(base_list: List[TrackedObj], ext_list: List[TrackedObj], ecam: str) -> List[TrackedObj]:
            if not ext_list:
                return list(base_list)
            pairs: List[Tuple[float, int, int]] = []
            for ei, eo in enumerate(ext_list):
                e_bmin = eo.center - 0.5 * eo.size
                e_bmax = eo.center + 0.5 * eo.size
                s2 = max(float(eo.size[0]), float(eo.size[1]), 0.02)
                for bi, bo in enumerate(base_list):
                    b_bmin = bo.center - 0.5 * bo.size
                    b_bmax = bo.center + 0.5 * bo.size
                    d3 = float(np.linalg.norm(bo.center - eo.center))
                    dxy = float(np.linalg.norm(bo.center[:2] - eo.center[:2]))
                    z_overlap = (bo.bottom_z <= eo.top_z + 0.03) and (eo.bottom_z <= bo.top_z + 0.03)
                    s1 = max(float(bo.size[0]), float(bo.size[1]), 0.02)
                    xy_ratio = max(s1, s2) / min(s1, s2)
                    iou_3d = _aabb_iou_3d(b_bmin, b_bmax, e_bmin, e_bmax)
                    matched = (
                        (((d3 <= 0.065) or (dxy <= 0.065 and z_overlap)) and xy_ratio <= 2.5)
                        or (iou_3d >= 0.25)
                    )
                    if matched:
                        pairs.append((d3, ei, bi))
            pairs.sort(key=lambda t: t[0])
            used_e: set[int] = set()
            used_b: set[int] = set()
            combined = list(base_list)
            for _d3, ei, bi in pairs:
                if ei in used_e or bi in used_b:
                    continue
                used_e.add(ei)
                used_b.add(bi)
                bo = combined[bi]
                eo = ext_list[ei]
                fused_pts = _merge_two_view_clouds(
                    bo.pts_base,
                    eo.pts_base,
                    pri_clipped=bo.primary_clipped,
                    wri_clipped=eo.primary_clipped,
                    voxel_m=0.003,
                )
                center, size, bmin = _robust_bbox(fused_pts)
                bmax = bmin + size
                bo.pts_base = fused_pts
                bo.center = center
                bo.size = size
                bo.bottom_z = float(bmin[2])
                bo.top_z = float(bmax[2])
                bo.is_hollow = is_truly_hollow(fused_pts, center[:2], size[:2], float(bmin[2]), float(bmax[2]))
                for k_lbl, v_sc in eo.labels.items():
                    bo.labels[k_lbl] = max(bo.labels.get(k_lbl, 0.0), float(v_sc))
                if eo.score > bo.score + 0.10:
                    bo.label = eo.label
                bo.score = max(bo.score, eo.score)
                if ecam not in bo.views:
                    bo.views = tuple(bo.views) + (ecam,)
                bo.extra_boxes_xyxy[ecam] = eo.box_xyxy

            for ei, eo in enumerate(ext_list):
                if ei in used_e:
                    continue
                eo.extra_boxes_xyxy[ecam] = eo.box_xyxy
                uv, pz = _project_base_to_opencv(eo.pts_base, T_bc, fovy, w, h)
                valid_p = (
                    np.isfinite(pz)
                    & (pz > 0.05)
                    & (uv[:, 0] >= 0.0)
                    & (uv[:, 0] < float(w))
                    & (uv[:, 1] >= 0.0)
                    & (uv[:, 1] < float(h))
                )
                if int(np.count_nonzero(valid_p)) >= 6:
                    u_in = uv[valid_p, 0]
                    v_in = uv[valid_p, 1]
                    x0 = int(max(0, math.floor(float(np.percentile(u_in, 3)))))
                    y0 = int(max(0, math.floor(float(np.percentile(v_in, 3)))))
                    x1 = int(min(w - 1, math.ceil(float(np.percentile(u_in, 97)))))
                    y1 = int(min(h - 1, math.ceil(float(np.percentile(v_in, 97)))))
                    eo.box_xyxy = (x0, y0, max(x0 + 1, x1), max(y0 + 1, y1))
                    eo.has_primary_box = True
                    eo.primary_projected = True
                    eo.img_xy = (
                        float(0.5 * (eo.box_xyxy[0] + eo.box_xyxy[2]) / max(w, 1)),
                        float(0.5 * (eo.box_xyxy[1] + eo.box_xyxy[3]) / max(h, 1)),
                    )
                else:
                    eo.box_xyxy = (0, 0, 0, 0)
                    eo.has_primary_box = False
                    eo.primary_projected = False
                eo.views = (ecam,)
                combined.append(eo)
            return combined

        def _build_and_fuse() -> List[TrackedObj]:
            pri_objs = _build_objs(merged_pri, self.primary_camera, depth, fovy, T_bc, h, w, is_wrist=False)
            for ecam, ecap in extra_caps.items():
                ext_objs = _build_objs(
                    merged_extras.get(ecam) or [],
                    ecam,
                    ecap["depth"],
                    ecap["fovy"],
                    ecap["T_base_cam_cv"],
                    ecap["rgb"].shape[0],
                    ecap["rgb"].shape[1],
                    is_wrist=False,
                )
                pri_objs = _fuse_extra_view_objs(pri_objs, ext_objs, ecam)
            if cap_wri is not None:
                wri_objs = _build_objs(
                    merged_wri,
                    self.wrist_camera,
                    cap_wri["depth"],
                    cap_wri["fovy"],
                    cap_wri["T_base_cam_cv"],
                    cap_wri["rgb"].shape[0],
                    cap_wri["rgb"].shape[1],
                    is_wrist=True,
                )
            else:
                wri_objs = []
            return _fuse_dual_view_objs(pri_objs, wri_objs)

        new_list = _build_and_fuse()

        # Low-recall open-vocab fallback across all views when specific phrases miss tabletop items.
        if len(new_list) < 3:
            seen_l = {p.lower() for p in clean_prompts}
            fb_prompts = [p for p in _FALLBACK_OPEN_PROMPTS if p not in seen_l]
            if fb_prompts:
                fb_pri, fb_wri, fb_extras = _segment_all_views(fb_prompts, min(thr, 0.25))
                if fb_pri or fb_wri or any(fb_extras.values()):
                    if fb_pri:
                        merged_pri = _merge_dets(fb_pri, (h, w), merged_pri)
                    for ecam, e_dets in fb_extras.items():
                        if e_dets:
                            ecap = extra_caps[ecam]
                            merged_extras[ecam] = _merge_dets(
                                e_dets, (ecap["rgb"].shape[0], ecap["rgb"].shape[1]), merged_extras.get(ecam)
                            )
                    if fb_wri and cap_wri is not None:
                        merged_wri = _merge_dets(
                            fb_wri, (cap_wri["rgb"].shape[0], cap_wri["rgb"].shape[1]), merged_wri
                        )
                    new_list = _build_and_fuse()

        def _dist_to_arms_map(center_xyz: np.ndarray) -> Dict[str, float]:
            return {
                str(side): round(float(np.linalg.norm(center_xyz - T_s[:3, 3])), 4)
                for side, T_s in self._scene_arm_tcps.items()
                if T_s is not None
            }

        # Suppress held-object self-detection near ANY holding arm's gripper so it never becomes a fake target/destination.
        new_list, sup_now = self._filter_held_arm_candidates(
            new_list, arm_ctx, allow_held_arm_targets=allow_held_arm_targets, radius_m=0.11
        )
        suppressed_records.extend(sup_now)

        # Persistent 3D object ID tracking across observe() turns (greedy nearest within 6.5 cm),
        # while keeping un-invalidated sticky Tier-2/3 objects alive if text-SAM temporarily misses them.
        prev_items = list(self.objects.items())
        tracked: Dict[int, TrackedObj] = {}
        tracked_prev_ids: Dict[int, Optional[int]] = {}
        used_prev: set[int] = set()
        if prev_items and new_list:
            pairs: List[Tuple[float, int, int]] = []
            for ni, nobj in enumerate(new_list):
                for pid, pobj in prev_items:
                    dist = float(np.linalg.norm(nobj.center - pobj.center))
                    if dist <= 0.065:
                        pairs.append((dist, ni, pid))
            pairs.sort(key=lambda t: t[0])
            used_new: set[int] = set()
            assigned: Dict[int, int] = {}
            prev_map = dict(prev_items)
            for _dist, ni, pid in pairs:
                if ni in used_new or pid in used_prev:
                    continue
                used_new.add(ni)
                used_prev.add(pid)
                assigned[ni] = pid
            for ni, nobj in enumerate(new_list):
                oid = assigned.get(ni)
                prev_oid = oid
                if oid is None:
                    oid = self._next_obj_id
                    self._next_obj_id += 1
                else:
                    pobj = prev_map[oid]
                    if pobj.sticky_grounded:
                        nobj.sticky_grounded = True
                        for kl, vs in pobj.labels.items():
                            nobj.labels[kl] = max(nobj.labels.get(kl, 0.0), float(vs))
                        if nobj.score <= pobj.score + 0.05 and pobj.label:
                            nobj.label = pobj.label
                nobj.id = oid
                nobj.missed_obs = 0
                tracked[oid] = nobj
                tracked_prev_ids[oid] = prev_oid
        else:
            for nobj in new_list:
                oid = self._next_obj_id
                self._next_obj_id += 1
                nobj.id = oid
                nobj.missed_obs = 0
                tracked[oid] = nobj
                tracked_prev_ids[oid] = None

        for pid, pobj in prev_items:
            if pid in used_prev:
                continue
            retain_sticky = bool(pobj.sticky_grounded)
            retain_mobile_container = bool(
                self.embodiment.mobile_base
                and pobj.missed_obs < 2
                and float(np.max(pobj.size)) >= 0.12
                and self._in_workspace(pobj.center)
            )
            if (not (retain_sticky or retain_mobile_container)) or pid in all_held_ids or pid in self._invalidated_sticky_ids:
                continue
            if (not allow_held_arm_targets) and any(
                float(np.linalg.norm(pobj.center - T_h[:3, 3])) < 0.11
                for T_h in holding_arm_tcps.values()
            ):
                continue
            p_bmin = np.array([pobj.center[0] - 0.5 * pobj.size[0], pobj.center[1] - 0.5 * pobj.size[1], pobj.bottom_z])
            p_bmax = p_bmin + pobj.size
            dup = False
            for tobj in tracked.values():
                if float(np.linalg.norm(tobj.center - pobj.center)) <= 0.065:
                    dup = True
                    break
                t_bmin = np.array([tobj.center[0] - 0.5 * tobj.size[0], tobj.center[1] - 0.5 * tobj.size[1], tobj.bottom_z])
                t_bmax = t_bmin + tobj.size
                if _aabb_iou_3d(p_bmin, p_bmax, t_bmin, t_bmax) >= 0.25:
                    dup = True
                    break
            if dup:
                continue
            if not retain_sticky:
                pobj.missed_obs += 1
            self._reproject_obj_boxes(
                pobj,
                pri_cap=cap_pri,
                wri_cap=cap_wri,
                update_primary=(not pobj.has_primary_box or pobj.primary_projected),
            )
            tracked[pid] = pobj
            tracked_prev_ids[pid] = pid

        self.objects = dict(sorted(tracked.items(), key=lambda kv: kv[0]))
        obj_list = list(self.objects.values())
        diag_arms: Dict[str, Any] = {}
        for side in (self._arm_names or (self.active_arm or "main",)):
            sh = (self._arm_held.get(side) or {}) if self._arm_names else {}
            hid = (self.held_id if side == (self.active_arm or "main") else sh.get("held_id"))
            hlbl = (self.held_label if side == (self.active_arm or "main") else sh.get("held_label"))
            T_s = self._scene_arm_tcps.get(side)
            diag_arms[side] = {
                "holding": bool(arm_holding_map.get(side, False)),
                "held_id": hid,
                "held_label": hlbl,
                "tcp_pos": ([round(float(v), 3) for v in T_s[:3, 3]] if T_s is not None else None),
            }
        prev_obj_map = {int(pid): pobj for pid, pobj in prev_items}
        def _obj_aspect(o: TrackedObj) -> float:
            return float(o.size[2]) / max(0.005, float(max(o.size[0], o.size[1])))
        tracked_diag: List[Dict[str, Any]] = []
        for o in obj_list:
            pv_id = tracked_prev_ids.get(int(o.id))
            asp_now = _obj_aspect(o)
            disp_prev: Optional[float] = None
            delta_asp: Optional[float] = None
            if pv_id is not None and pv_id in prev_obj_map:
                po = prev_obj_map[pv_id]
                disp_prev = _safe_round(float(np.linalg.norm(o.center - po.center)), 4)
                delta_asp = _safe_round(asp_now - _obj_aspect(po), 3)
            tracked_diag.append(
                {
                    "id": int(o.id),
                    "prev_id": pv_id,
                    "label": str(o.label),
                    "views": list(o.views),
                    "center": [round(float(v), 3) for v in o.center],
                    "size": [round(float(v), 3) for v in o.size],
                    "z_bounds": [round(float(o.bottom_z), 3), round(float(o.top_z), 3)],
                    "aspect_z_xy": _safe_round(asp_now, 3),
                    "disp_from_prev_m": disp_prev,
                    "delta_aspect_z_xy": delta_asp,
                    "dist_to_arms_m": _dist_to_arms_map(o.center),
                }
            )
        self.last_observe_diag = {
            "active_arm": self.active_arm,
            "arms": diag_arms,
            "body_filtered": body_filtered_records,
            "suppressed": suppressed_records,
            "tracked": tracked_diag,
        }
        self.last_som_rgb = render_som_image(rgb, obj_list, use_wrist=False, min_side=self.som_min_px)
        self.last_extra_som_rgbs = {
            ecam: render_som_image(ecap["rgb"], obj_list, cam_name=ecam, min_side=self.som_min_px)
            for ecam, ecap in extra_caps.items()
        }
        self.last_wrist_som_rgb = (
            render_som_image(cap_wri["rgb"], obj_list, use_wrist=True, min_side=self.som_min_px)
            if cap_wri is not None
            else None
        )
        self.last_crop_grid_rgb = render_crop_grid(
            rgb,
            obj_list,
            wrist_rgb=cap_wri["rgb"] if cap_wri is not None else None,
            extra_rgbs={ecam: ecap["rgb"] for ecam, ecap in extra_caps.items()} if extra_caps else None,
        )
        if self.embodiment.mobile_base and self._occ_map_2d is not None and self._room_memory is not None:
            try:
                odom_obs = self.port.odometry()
            except Exception:
                odom_obs = None
            if odom_obs is not None:
                self._room_mem_step += 1
                self._occ_map_2d.update_from_cloud(self.scene_pts_base, odom_obs)
                self._room_memory.update(obj_list, odom_obs, self._room_mem_step)
        return {
            "objects": [o.to_summary() for o in obj_list],
            "n_scene_pts": int(self.scene_pts_base.shape[0]),
            "som_rgb": self.last_som_rgb,
            "extra_som_rgbs": dict(self.last_extra_som_rgbs),
            "wrist_som_rgb": self.last_wrist_som_rgb,
            "crop_grid_rgb": self.last_crop_grid_rgb,
            "dual_view": bool(cap_wri is not None or extra_caps),
            "observe_diag": self.last_observe_diag,
        }

    def _sam_png_with_scale(self, arr: np.ndarray) -> Tuple[bytes, float]:
        ah, aw = arr.shape[:2]
        if self.sam_min_px > 0 and max(ah, aw) > 0 and max(ah, aw) < self.sam_min_px:
            sc = float(self.sam_min_px) / float(max(ah, aw))
            up = Image.fromarray(np.asarray(arr, dtype=np.uint8)).resize(
                (max(1, int(round(aw * sc))), max(1, int(round(ah * sc)))),
                Image.BILINEAR,
            )
            return _png_bytes(np.asarray(up, dtype=np.uint8)), sc
        return _png_bytes(arr), 1.0

    def _segment_box_point_cascade(
        self,
        rgb: np.ndarray,
        box_1000: Optional[Sequence[float]],
        point_1000: Optional[Sequence[float]],
        label: str,
        threshold: float = 0.22,
    ) -> List[Tuple[str, float, np.ndarray]]:
        """3-tier promptable SAM 3.1 cascade: full-frame box -> point -> zoomed 256x256 crop."""
        has_box_fn = callable(getattr(self.sam_client, "segment_box", None))
        has_pt_fn = callable(getattr(self.sam_client, "segment_point", None))
        if not (has_box_fn or has_pt_fn):
            return []
        h, w = rgb.shape[:2]
        min_mask_px = max(6, int(round(16.0 * (h * w) / (512.0 * 512.0))))
        max_mask_px = int(0.45 * h * w)
        png_full, scale = self._sam_png_with_scale(rgb)
        sw, sh = max(1.0, w * scale), max(1.0, h * scale)

        box_px: Optional[Tuple[float, float, float, float]] = None
        if box_1000 is not None and len(box_1000) == 4:
            x1, y1, x2, y2 = (float(np.clip(v, 0.0, 1000.0)) for v in box_1000)
            if x2 > x1 + 4.0 and y2 > y1 + 4.0:
                box_px = (x1 / 1000.0 * sw, y1 / 1000.0 * sh, x2 / 1000.0 * sw, y2 / 1000.0 * sh)
        pt_px: Optional[Tuple[float, float]] = None
        if point_1000 is not None and len(point_1000) == 2:
            pu, pv = (float(np.clip(v, 0.0, 1000.0)) for v in point_1000)
            pt_px = (pu / 1000.0 * sw, pv / 1000.0 * sh)
        elif box_px is not None:
            pt_px = (0.5 * (box_px[0] + box_px[2]), 0.5 * (box_px[1] + box_px[3]))

        def _filter_dets(dets_in: Sequence[Any]) -> List[Tuple[str, float, np.ndarray]]:
            kept: List[Tuple[str, float, np.ndarray]] = []
            for d in dets_in:
                try:
                    _dl, dsc, dm = d[0], float(d[1]), d[2]
                except Exception:
                    continue
                m_nat = _resize_mask_to(dm, (h, w))
                if m_nat is None:
                    continue
                area = int(np.count_nonzero(m_nat))
                if min_mask_px <= area <= max_mask_px:
                    kept.append((label, dsc, m_nat))
            kept.sort(key=lambda t: t[1], reverse=True)
            return kept

        # Tier 1: full-frame box prompt.
        if has_box_fn and box_px is not None:
            try:
                kept = _filter_dets(self.sam_client.segment_box(png_full, box_px, label=label, threshold=threshold))
                if kept:
                    return kept
            except Exception:
                pass

        # Tier 2: full-frame point prompt (with outside-box negative corners).
        if has_pt_fn and pt_px is not None:
            neg_pts: List[Tuple[float, float]] = []
            if box_px is not None:
                bx1, by1, bx2, by2 = box_px
                pad = max(8.0, 0.25 * max(bx2 - bx1, by2 - by1))
                for nx, ny in ((bx1 - pad, by1 - pad), (bx2 + pad, by1 - pad), (bx1 - pad, by2 + pad), (bx2 + pad, by2 + pad)):
                    if 0.0 <= nx < sw and 0.0 <= ny < sh:
                        neg_pts.append((nx, ny))
            try:
                kept = _filter_dets(
                    self.sam_client.segment_point(
                        png_full, pt_px[0], pt_px[1], label=label, neg_points=neg_pts or None, threshold=threshold
                    )
                )
                if kept:
                    return kept
            except Exception:
                pass

        # Tier 3: zoomed 256x256 bicubic crop around box/point mapped back to native (h, w).
        if box_1000 is not None and len(box_1000) == 4:
            x1, y1, x2, y2 = (float(np.clip(v, 0.0, 1000.0)) / 1000.0 for v in box_1000)
            cx1, cy1, cx2, cy2 = x1 * w, y1 * h, x2 * w, y2 * h
        elif point_1000 is not None and len(point_1000) == 2:
            pu, pv = (float(np.clip(v, 0.0, 1000.0)) / 1000.0 for v in point_1000)
            cx1, cy1, cx2, cy2 = pu * w - 0.14 * w, pv * h - 0.14 * h, pu * w + 0.14 * w, pv * h + 0.14 * h
        else:
            return []
        span = max(cx2 - cx1, cy2 - cy1, 16.0)
        half = 0.5 * span * 1.7
        mx, my = 0.5 * (cx1 + cx2), 0.5 * (cy1 + cy2)
        sx0 = max(0, int(math.floor(mx - half)))
        sy0 = max(0, int(math.floor(my - half)))
        sx1 = min(w, int(math.ceil(mx + half)))
        sy1 = min(h, int(math.ceil(my + half)))
        if sx1 - sx0 < 8 or sy1 - sy0 < 8:
            return []
        crop_arr = np.asarray(
            Image.fromarray(np.asarray(rgb[sy0:sy1, sx0:sx1], dtype=np.uint8)).resize((256, 256), Image.BICUBIC),
            dtype=np.uint8,
        )
        crop_png = _png_bytes(crop_arr)
        cw, ch = float(sx1 - sx0), float(sy1 - sy0)
        raw_crop: list = []
        try:
            if has_box_fn and box_1000 is not None and len(box_1000) == 4:
                cbx1 = float(np.clip((cx1 - sx0) / cw * 256.0, 0.0, 255.0))
                cby1 = float(np.clip((cy1 - sy0) / ch * 256.0, 0.0, 255.0))
                cbx2 = float(np.clip((cx2 - sx0) / cw * 256.0, 0.0, 255.0))
                cby2 = float(np.clip((cy2 - sy0) / ch * 256.0, 0.0, 255.0))
                if cbx2 > cbx1 + 2.0 and cby2 > cby1 + 2.0:
                    raw_crop = self.sam_client.segment_box(crop_png, (cbx1, cby1, cbx2, cby2), label=label, threshold=threshold)
            if not raw_crop and has_pt_fn and pt_px is not None:
                pu_nat = (pt_px[0] / scale) - sx0
                pv_nat = (pt_px[1] / scale) - sy0
                cpu = float(np.clip(pu_nat / cw * 256.0, 0.0, 255.0))
                cpv = float(np.clip(pv_nat / ch * 256.0, 0.0, 255.0))
                raw_crop = self.sam_client.segment_point(crop_png, cpu, cpv, label=label, threshold=threshold)
        except Exception:
            return []
        kept_crop: List[Tuple[str, float, np.ndarray]] = []
        for d in raw_crop:
            cm = _resize_mask_to(d[2], (sy1 - sy0, sx1 - sx0))
            if cm is None:
                continue
            full_m = np.zeros((h, w), dtype=bool)
            full_m[sy0:sy1, sx0:sx1] = cm
            area = int(np.count_nonzero(full_m))
            if min_mask_px <= area <= max_mask_px:
                kept_crop.append((label, float(d[1]), full_m))
        kept_crop.sort(key=lambda t: t[1], reverse=True)
        return kept_crop

    def _incremental_fuse_objects(
        self,
        new_objs: List[TrackedObj],
        *,
        is_wrist: bool,
        mark_sticky: bool = False,
    ) -> Tuple[int, int]:
        """Incrementally merge newly detected objects into ``self.objects`` without wiping old ones."""
        n_added = 0
        n_updated = 0
        pri_rgb = self.last_rgb
        pri_h, pri_w = (pri_rgb.shape[0], pri_rgb.shape[1]) if pri_rgb is not None else (128, 128)
        for no in new_objs:
            n_bmin = np.array([no.center[0] - 0.5 * no.size[0], no.center[1] - 0.5 * no.size[1], no.bottom_z])
            n_bmax = n_bmin + no.size
            best_oid: Optional[int] = None
            best_d = float("inf")
            for oid, eo in self.objects.items():
                e_bmin = np.array([eo.center[0] - 0.5 * eo.size[0], eo.center[1] - 0.5 * eo.size[1], eo.bottom_z])
                e_bmax = e_bmin + eo.size
                d3 = float(np.linalg.norm(eo.center - no.center))
                dxy = float(np.linalg.norm(eo.center[:2] - no.center[:2]))
                z_ov = (eo.bottom_z <= no.top_z + 0.03) and (no.bottom_z <= eo.top_z + 0.03)
                iou3 = _aabb_iou_3d(e_bmin, e_bmax, n_bmin, n_bmax)
                matched = (d3 <= 0.065) or (dxy <= 0.055 and z_ov) or (iou3 >= 0.25)
                if (not matched) and is_wrist and no.wrist_clipped and no.pts_base.shape[0] > 0:
                    in_e = np.all((no.pts_base >= e_bmin - 0.03) & (no.pts_base <= e_bmax + 0.03), axis=1)
                    if float(np.mean(in_e)) >= 0.50:
                        matched = True
                if matched and d3 < best_d:
                    best_d = d3
                    best_oid = oid
            if best_oid is not None:
                eo = self.objects[best_oid]
                fused = _merge_two_view_clouds(
                    eo.pts_base,
                    no.pts_base,
                    pri_clipped=eo.primary_clipped,
                    wri_clipped=no.wrist_clipped if is_wrist else no.primary_clipped,
                    voxel_m=0.003,
                )
                center, size, bmin = _robust_bbox(fused)
                bmax = bmin + size
                eo.pts_base = fused
                eo.center = center
                eo.size = size
                eo.bottom_z = float(bmin[2])
                eo.top_z = float(bmax[2])
                eo.is_hollow = is_truly_hollow(fused, center[:2], size[:2], float(bmin[2]), float(bmax[2]))
                for kl, vs in no.labels.items():
                    eo.labels[kl] = max(eo.labels.get(kl, 0.0), float(vs))
                if no.score > eo.score + 0.05:
                    eo.label = no.label
                    eo.score = no.score
                if is_wrist:
                    eo.wrist_mask = no.wrist_mask
                    eo.wrist_box_xyxy = no.wrist_box_xyxy
                    eo.wrist_img_xy = no.wrist_img_xy
                    eo.wrist_clipped = no.wrist_clipped
                    if self.wrist_camera not in eo.views:
                        eo.views = (*eo.views, self.wrist_camera)
                else:
                    if no.has_primary_box:
                        eo.box_xyxy = no.box_xyxy
                        eo.img_xy = no.img_xy
                        eo.has_primary_box = True
                        eo.primary_projected = False
                        eo.mask = no.mask
                    if self.primary_camera not in eo.views:
                        eo.views = (self.primary_camera, *eo.views)
                if mark_sticky:
                    eo.sticky_grounded = True
                    self._invalidated_sticky_ids.discard(best_oid)
                n_updated += 1
            else:
                oid = self._next_obj_id
                self._next_obj_id += 1
                no.id = oid
                if mark_sticky:
                    no.sticky_grounded = True
                    self._invalidated_sticky_ids.discard(oid)
                if is_wrist:
                    uv, z_cam = _project_base_to_opencv(
                        no.pts_base, self.T_base_cam_cv, self._last_primary_fovy, pri_w, pri_h
                    )
                    ok_uv = np.isfinite(z_cam) & (z_cam > 0.05) & np.all(np.isfinite(uv), axis=1)
                    if int(np.count_nonzero(ok_uv)) >= 3:
                        uu = np.clip(uv[ok_uv, 0], 0.0, float(pri_w - 1))
                        vv = np.clip(uv[ok_uv, 1], 0.0, float(pri_h - 1))
                        no.box_xyxy = (
                            int(np.percentile(uu, 3)),
                            int(np.percentile(vv, 3)),
                            int(np.percentile(uu, 97)),
                            int(np.percentile(vv, 97)),
                        )
                        no.has_primary_box = True
                        no.primary_projected = True
                        no.img_xy = (
                            float(0.5 * (no.box_xyxy[0] + no.box_xyxy[2]) / max(pri_w, 1)),
                            float(0.5 * (no.box_xyxy[1] + no.box_xyxy[3]) / max(pri_h, 1)),
                        )
                    else:
                        c_uv, c_z = _project_base_to_opencv(
                            no.center.reshape(1, 3), self.T_base_cam_cv, self._last_primary_fovy, pri_w, pri_h
                        )
                        no.has_primary_box = False
                        no.primary_projected = False
                        if c_z.size == 1 and math.isfinite(float(c_z[0])) and float(c_z[0]) > 0.05:
                            no.img_xy = (
                                float(np.clip(c_uv[0, 0] / max(pri_w, 1), 0.0, 1.0)),
                                float(np.clip(c_uv[0, 1] / max(pri_h, 1), 0.0, 1.0)),
                            )
                        else:
                            no.img_xy = (0.5, 0.5)
                    no.views = (self.wrist_camera,)
                else:
                    no.views = (self.primary_camera,)
                self.objects[oid] = no
                n_added += 1
        obj_list = list(self.objects.values())
        if self.last_rgb is not None:
            self.last_som_rgb = render_som_image(self.last_rgb, obj_list, use_wrist=False, min_side=self.som_min_px)
        w_rgb_use = self._last_wrist_cap["rgb"] if self._last_wrist_cap is not None else self.last_wrist_rgb
        if w_rgb_use is not None:
            self.last_wrist_som_rgb = render_som_image(w_rgb_use, obj_list, use_wrist=True, min_side=self.som_min_px)
        if self.last_rgb is not None:
            self.last_crop_grid_rgb = render_crop_grid(self.last_rgb, obj_list, wrist_rgb=w_rgb_use)
        return n_added, n_updated

    def _build_objs_from_dets(
        self,
        dets: Sequence[Tuple[str, float, np.ndarray, Dict[str, float]]],
        cam_name: str,
        cam_depth: np.ndarray,
        cam_fovy: float,
        cam_T_bc: np.ndarray,
        img_h: int,
        img_w: int,
        tcp_T: np.ndarray,
        *,
        is_wrist: bool,
        currently_holding: bool,
        reject_floor_slices: bool = False,
        arm_ctx: Optional[Dict[str, Any]] = None,
        allow_held_arm_targets: bool = False,
        rejected_out: Optional[List[Dict[str, Any]]] = None,
    ) -> List[TrackedObj]:
        eff_ctx = arm_ctx if arm_ctx is not None else self._collect_arm_filter_context(None, tcp_T)
        eff_hold = bool((not allow_held_arm_targets) and (currently_holding or eff_ctx.get("currently_holding", False)))
        holding_keys = set((eff_ctx.get("holding_arm_tcps") or {}).keys())
        extra_arms_raw: List[Tuple[np.ndarray, float, bool]] = eff_ctx.get("extra_body_arms") or []
        if allow_held_arm_targets and holding_keys:
            extra_arms: List[Tuple[np.ndarray, float, bool]] = [
                (T_ex, sh_ex, False) for (T_ex, sh_ex, hold_ex) in extra_arms_raw if not hold_ex
            ]
        else:
            extra_arms = extra_arms_raw
        out_objs: List[TrackedObj] = []
        max_area_frac = 0.50 if is_wrist else 0.45
        min_d, max_d = (0.07, 1.8) if is_wrist else (0.05, 4.0)
        edge_px = max(2, int(round(0.01 * min(img_w, img_h))))
        for idx, (label, score, m_bool, lbl_map) in enumerate(dets):
            ys, xs = np.nonzero(m_bool)
            if ys.size == 0:
                continue
            if float(ys.size) / float(max(img_h * img_w, 1)) > max_area_frac:
                continue
            crop_frac = float(self.embodiment.wrist_cam_crop_bottom_frac)
            if is_wrist and crop_frac > 0.0 and float(np.median(ys)) >= (1.0 - crop_frac) * float(img_h):
                continue
            _, o_pts = _unproject_opencv_cloud(cam_depth, cam_fovy, cam_T_bc, mask=m_bool, min_depth=min_d, max_depth=max_d)
            if o_pts.shape[0] < 12:
                continue
            n_raw_pts = o_pts.shape[0]
            o_pts = _filter_robot_body_for_object(
                o_pts,
                tcp_T,
                self.embodiment,
                holding=eff_hold,
                shoulder_y_m=self._arm_shoulder_y(self.active_arm),
                extra_arms=extra_arms if extra_arms else None,
            )
            if o_pts.shape[0] < 12 or o_pts.shape[0] < int(math.ceil(0.35 * n_raw_pts)):
                if rejected_out is not None:
                    rejected_out.append(
                        {
                            "label": str(label),
                            "view": str(cam_name),
                            "reason": "robot_or_held_body",
                            "raw_pts": int(n_raw_pts),
                            "kept_pts": int(o_pts.shape[0]),
                        }
                    )
                continue
            o_pts = _trim_depth_outliers(o_pts)
            o_pts = _voxel_downsample(o_pts, voxel_m=0.003)
            if o_pts.shape[0] < 10:
                continue
            if reject_floor_slices and _is_floor_slice(o_pts, self.scene_pts_base):
                continue
            center, size, bmin = _robust_bbox(o_pts)
            bmax = bmin + size
            if not self._in_workspace(center):
                continue
            x0, y0, x1, y1 = int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())
            clipped = (x0 <= edge_px or y0 <= edge_px or x1 >= img_w - 1 - edge_px or y1 >= img_h - 1 - edge_px)
            if is_wrist and crop_frac > 0.0 and y1 >= int((1.0 - crop_frac - 0.02) * img_h):
                clipped = True
            hollow_flag = is_truly_hollow(o_pts, center[:2], size[:2], float(bmin[2]), float(bmax[2]))
            c_xy = (float(0.5 * (x0 + x1) / max(img_w, 1)), float(0.5 * (y0 + y1) / max(img_h, 1)))
            m_xy, y_deg, elong, s_norm = _compute_obj_pca_axes(o_pts)
            if is_wrist:
                out_objs.append(
                    TrackedObj(
                        id=idx, label=label, score=score, center=center, size=size,
                        top_z=float(bmax[2]), bottom_z=float(bmin[2]), box_xyxy=(0, 0, 0, 0),
                        mask=m_bool, pts_base=o_pts, img_xy=c_xy, labels=dict(lbl_map),
                        views=(cam_name,), primary_projected=False, has_primary_box=False,
                        wrist_mask=m_bool, wrist_box_xyxy=(x0, y0, x1, y1), wrist_img_xy=c_xy,
                        wrist_clipped=clipped, is_hollow=hollow_flag,
                        major_axis_xy=m_xy, axis_yaw_deg=y_deg, elongation=elong, surface_normal=s_norm,
                    )
                )
            else:
                out_objs.append(
                    TrackedObj(
                        id=idx, label=label, score=score, center=center, size=size,
                        top_z=float(bmax[2]), bottom_z=float(bmin[2]), box_xyxy=(x0, y0, x1, y1),
                        mask=m_bool, pts_base=o_pts, img_xy=c_xy, labels=dict(lbl_map),
                        views=(cam_name,), primary_projected=False, has_primary_box=True,
                        primary_clipped=clipped, is_hollow=hollow_flag,
                        major_axis_xy=m_xy, axis_yaw_deg=y_deg, elongation=elong, surface_normal=s_norm,
                    )
                )
        out_objs, held_rej = self._filter_held_arm_candidates(
            out_objs, eff_ctx, allow_held_arm_targets=allow_held_arm_targets, radius_m=0.11
        )
        if rejected_out is not None and held_rej:
            rejected_out.extend(held_rej)
        return out_objs

    def ground_vlm_targets(
        self,
        items: Sequence[dict],
        *,
        camera: Optional[str] = None,
        threshold: float = 0.22,
        allow_held_arm_targets: bool = False,
    ) -> dict:
        """Segment VLM-grounded ``0..1000`` boxes/points via SAM 3.1 cascade and fuse incrementally."""
        cam = camera or self.primary_camera
        is_wrist = cam == self.wrist_camera
        if is_wrist:
            if self._last_wrist_cap is None:
                return {"ok": False, "n_added": 0, "n_updated": 0, "total_objs": len(self.objects), "failed_points_1000": [], "rejected": []}
            cap = self._last_wrist_cap
        else:
            if self.last_rgb is None or self._last_primary_depth is None:
                return {"ok": False, "n_added": 0, "n_updated": 0, "total_objs": len(self.objects), "failed_points_1000": [], "rejected": []}
            cap = {"rgb": self.last_rgb, "depth": self._last_primary_depth, "fovy": self._last_primary_fovy, "T_base_cam_cv": self.T_base_cam_cv}
        rgb, depth, fovy, T_bc = cap["rgb"], cap["depth"], float(cap["fovy"]), cap["T_base_cam_cv"]
        h, w = rgb.shape[:2]
        tcp_T = self.port.tcp_pose(cap.get("header"))
        arm_ctx = self._collect_arm_filter_context(cap.get("header"), tcp_T)
        currently_holding = bool(arm_ctx["currently_holding"])

        valid_dets: List[Tuple[str, float, np.ndarray, Dict[str, float]]] = []
        failed_pts: List[List[float]] = []
        rejected: List[Dict[str, Any]] = []
        for it in items:
            if not isinstance(it, dict):
                continue
            lbl = str(it.get("label") or it.get("query") or "object").strip()
            box_1000 = it.get("box_1000")
            pt_1000 = it.get("point_1000")
            if not lbl or (box_1000 is None and pt_1000 is None):
                continue
            cands = self._segment_box_point_cascade(rgb, box_1000, pt_1000, lbl, threshold=threshold)
            built_ok = False
            for c_lbl, c_sc, c_mask in cands:
                built = self._build_objs_from_dets(
                    [(c_lbl, c_sc, c_mask, {c_lbl: c_sc})], cam, depth, fovy, T_bc, h, w, tcp_T,
                    is_wrist=is_wrist, currently_holding=currently_holding, reject_floor_slices=True,
                    arm_ctx=arm_ctx, allow_held_arm_targets=allow_held_arm_targets, rejected_out=rejected,
                )
                if built:
                    valid_dets.append((c_lbl, c_sc, c_mask, {c_lbl: c_sc}))
                    built_ok = True
                    break
            if not built_ok:
                if pt_1000 is not None and len(pt_1000) == 2:
                    failed_pts.append([float(pt_1000[0]), float(pt_1000[1])])
                elif box_1000 is not None and len(box_1000) == 4:
                    failed_pts.append([0.5 * (float(box_1000[0]) + float(box_1000[2])), 0.5 * (float(box_1000[1]) + float(box_1000[3]))])

        new_objs = self._build_objs_from_dets(
            valid_dets, cam, depth, fovy, T_bc, h, w, tcp_T,
            is_wrist=is_wrist, currently_holding=currently_holding, reject_floor_slices=True,
            arm_ctx=arm_ctx, allow_held_arm_targets=allow_held_arm_targets, rejected_out=rejected,
        )
        new_objs, held_rej_post = self._filter_held_arm_candidates(
            new_objs, arm_ctx, allow_held_arm_targets=allow_held_arm_targets, radius_m=0.11
        )
        if held_rej_post:
            rejected.extend(held_rej_post)
        n_added, n_updated = (
            self._incremental_fuse_objects(new_objs, is_wrist=is_wrist, mark_sticky=True)
            if new_objs
            else (0, 0)
        )
        self.last_ground_diag = {
            "camera": str(cam),
            "active_arm": self.active_arm,
            "n_added": int(n_added),
            "n_updated": int(n_updated),
            "rejected": list(rejected),
        }
        return {
            "ok": (n_added + n_updated) > 0,
            "n_added": n_added,
            "n_updated": n_updated,
            "total_objs": len(self.objects),
            "failed_points_1000": failed_pts,
            "rejected": rejected,
        }

    def inspect_wrist(
        self,
        *,
        target_id: Optional[int] = None,
        point_1000: Optional[Sequence[float]] = None,
        prompts: Optional[Sequence[str]] = None,
        vlm_ground_fn: Optional[Callable[[np.ndarray, np.ndarray], Sequence[dict]]] = None,
        height_m: float = 0.25,
        allow_held_arm_targets: bool = False,
    ) -> dict:
        """Fly the wrist camera straight above a blurry/missing target using live camera-to-TCP offset."""
        if (not self.enable_dual_view) or (not self.wrist_camera):
            return {"ok": False, "skill": "inspect", "message": "wrist camera unavailable"}
        if self.is_holding():
            return {"ok": False, "skill": "inspect", "message": "cannot inspect with wrist camera while holding an object"}
        if len(self._wrist_inspect_pts) >= self.max_wrist_inspects:
            return {"ok": False, "skill": "inspect", "message": f"wrist inspect budget exhausted ({self.max_wrist_inspects})"}

        p_tgt: Optional[np.ndarray] = None
        tgt_obj: Optional[TrackedObj] = None
        if target_id is not None and target_id in self.objects:
            tgt_obj = self.objects[target_id]
            o = tgt_obj
            p_tgt = np.array([float(o.center[0]), float(o.center[1]), float(o.top_z)], dtype=np.float64)
        elif point_1000 is not None and len(point_1000) == 2 and self._last_primary_depth is not None:
            dh, dw = self._last_primary_depth.shape[:2]
            u = int(np.clip(round(float(point_1000[0]) / 1000.0 * (dw - 1)), 0, dw - 1))
            v = int(np.clip(round(float(point_1000[1]) / 1000.0 * (dh - 1)), 0, dh - 1))
            d_val = 0.0
            for rad in (1, 2, 4):
                patch = self._last_primary_depth[max(0, v - rad) : min(dh, v + rad + 1), max(0, u - rad) : min(dw, u + rad + 1)]
                good = patch[np.isfinite(patch) & (patch > 0.05) & (patch < 4.0)]
                if good.size > 0:
                    d_val = float(np.median(good))
                    break
            if d_val > 0.05:
                f = (dh / 2.0) / math.tan(math.radians(self._last_primary_fovy) / 2.0)
                cx, cy = (dw - 1) / 2.0, (dh - 1) / 2.0
                p_cv = np.array([(u - cx) * d_val / f, (v - cy) * d_val / f, d_val], dtype=np.float64)
                p_tgt = self.T_base_cam_cv[:3, :3] @ p_cv + self.T_base_cam_cv[:3, 3]
        if p_tgt is None:
            return {"ok": False, "skill": "inspect", "message": "could not resolve 3D target for wrist inspect"}
        if any(float(np.linalg.norm(prev[:2] - p_tgt[:2])) < 0.12 for prev in self._wrist_inspect_pts):
            return {"ok": False, "skill": "inspect", "message": "already inspected this region"}

        kin = self.port.kinematics()
        w_view = (kin.get("views") or {}).get(self.wrist_camera)
        if not w_view:
            return {"ok": False, "skill": "inspect", "message": "wrist camera missing from kinematics"}
        T_bc_wri = np.asarray(w_view["camera_to_base"], dtype=np.float64).reshape(4, 4)
        T_tcp_now = self.port.tcp_pose()
        p_cam_in_tcp = T_tcp_now[:3, :3].T @ (T_bc_wri[:3, 3] - T_tcp_now[:3, 3])
        T_tcp_cam = np.linalg.inv(T_tcp_now) @ T_bc_wri
        T_cam_tcp = np.linalg.inv(T_tcp_cam)

        R_scan = (
            self._default_down_rotation()
            if self.embodiment.orientation_controllable
            else T_tcp_now[:3, :3].copy()
        )
        cam_off_base = R_scan @ p_cam_in_tcp
        z_scan = float(np.clip(p_tgt[2] + float(height_m), self.ws_z_range[0] + 0.10, self.embodiment.z_ceiling_m - 0.05))
        margin = max(0.0, float(self.embodiment.inspect_margin_m))
        x_lo = self.ws_x_range[0] + margin
        x_hi = self.ws_x_range[1] - margin
        if x_lo > x_hi:
            x_lo, x_hi = self.ws_x_range[0], self.ws_x_range[1]
        y_lo = self.ws_y_range[0] + margin
        y_hi = self.ws_y_range[1] - margin
        if y_lo > y_hi:
            y_lo, y_hi = self.ws_y_range[0], self.ws_y_range[1]
        ws_center = np.array([0.5 * (x_lo + x_hi), 0.5 * (y_lo + y_hi)], dtype=np.float64)
        p_tcp_goal = np.array([
            float(np.clip(p_tgt[0] - cam_off_base[0], x_lo, x_hi)),
            float(np.clip(p_tgt[1] - cam_off_base[1], y_lo, y_hi)),
            z_scan,
        ], dtype=np.float64)

        def _make_T(xy: np.ndarray) -> np.ndarray:
            T = np.eye(4, dtype=np.float64)
            T[:3, :3] = R_scan
            T[:3, 3] = np.array([float(xy[0]), float(xy[1]), z_scan], dtype=np.float64)
            return T

        top_cands: List[Tuple[bool, np.ndarray]] = [
            (False, _make_T(p_tcp_goal[:2])),
            (False, _make_T(0.75 * p_tcp_goal[:2] + 0.25 * ws_center)),
        ]

        # Detect vertical-wall targets so we can inspect them head-on with an upright wrist camera.
        bg_obs = _filter_robot_arm_points(self.scene_pts_base, T_tcp_now, self.embodiment, holding=False)
        if bg_obs.shape[0] > 0 and tgt_obj is not None:
            bg_obs = extract_background_cloud(bg_obs, tgt_obj.pts_base, exclude_radius_m=0.015)

        if tgt_obj is not None:
            n_out = _estimate_outward_normal_xy(
                tgt_obj.pts_base, tgt_obj.center, self.T_base_cam_cv[:3, 3], scene_pts_base=self.scene_pts_base
            )
            p_focus = np.asarray(tgt_obj.center, dtype=np.float64).copy()
            ref_bot_z = float(tgt_obj.bottom_z)
            ref_top_z = float(tgt_obj.top_z)
        else:
            to_cam = self.T_base_cam_cv[:2, 3] - p_tgt[:2]
            tc_n = float(np.linalg.norm(to_cam))
            n_out = (
                np.array([to_cam[0] / tc_n, to_cam[1] / tc_n, 0.0], dtype=np.float64)
                if tc_n >= 1e-4
                else np.array([-1.0, 0.0, 0.0], dtype=np.float64)
            )
            p_focus = p_tgt.copy()
            ref_bot_z = float(p_tgt[2]) - 0.03
            ref_top_z = float(p_tgt[2]) + 0.03

        n_xy_norm = float(np.linalg.norm(n_out[:2]))
        n_out_u = np.array(
            [n_out[0] / max(1e-6, n_xy_norm), n_out[1] / max(1e-6, n_xy_norm), 0.0],
            dtype=np.float64,
        )
        has_back_wall = False
        if bg_obs.shape[0] > 0 and float(p_tgt[2]) > float(self.ws_z_range[0]) + 0.08:
            rel_xy = bg_obs[:, :2] - p_focus[:2]
            proj_back = rel_xy @ (-n_out_u[:2])
            perp = np.abs(rel_xy @ np.array([-n_out_u[1], n_out_u[0]], dtype=np.float64))
            in_z = (bg_obs[:, 2] >= ref_bot_z - 0.03) & (bg_obs[:, 2] <= ref_top_z + 0.04)
            back_pts = int(np.count_nonzero((proj_back >= 0.01) & (proj_back <= 0.12) & (perp <= 0.08) & in_z))
            has_back_wall = back_pts >= 10

        front_cands: List[Tuple[bool, np.ndarray]] = []
        if self.embodiment.orientation_controllable:
            world_up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
            z_lo_f = float(self.ws_z_range[0]) + 0.05
            z_hi_f = float(self.embodiment.z_ceiling_m) - 0.02
            tb_raw = np.array([-float(p_focus[0]), -float(p_focus[1]), 0.0], dtype=np.float64)
            tb_n = float(np.linalg.norm(tb_raw))
            to_base_u = (tb_raw / tb_n) if tb_n >= 1e-4 else np.array([-1.0, 0.0, 0.0], dtype=np.float64)
            tc_raw = np.array(
                [float(self.T_base_cam_cv[0, 3]) - float(p_focus[0]), float(self.T_base_cam_cv[1, 3]) - float(p_focus[1]), 0.0],
                dtype=np.float64,
            )
            tc_n = float(np.linalg.norm(tc_raw))
            to_cam_u = (tc_raw / tc_n) if tc_n >= 1e-4 else to_base_u.copy()

            view_normals: List[np.ndarray] = []
            cos_15 = math.cos(math.radians(15.0))
            if float(np.dot(n_out_u[:2], to_base_u[:2])) >= 0.35:
                view_normals.append(n_out_u)
            for cand_n in (to_base_u, to_cam_u):
                if all(float(np.dot(cand_n[:2], ex[:2])) < cos_15 for ex in view_normals):
                    view_normals.append(cand_n)

            for vn in view_normals:
                for d_standoff in (0.24, 0.28, 0.20, 0.34):
                    for tilt_deg in (0.0, 12.0, -10.0):
                        rad = math.radians(tilt_deg)
                        cam_z = -vn * math.cos(rad) + np.array([0.0, 0.0, -math.sin(rad)], dtype=np.float64)
                        cam_z = cam_z / max(float(np.linalg.norm(cam_z)), 1e-12)
                        cam_x = np.cross(cam_z, world_up)
                        cx_n = float(np.linalg.norm(cam_x))
                        if cx_n < 1e-6:
                            continue
                        cam_x = cam_x / cx_n
                        cam_y = np.cross(cam_z, cam_x)
                        cam_y = cam_y / max(float(np.linalg.norm(cam_y)), 1e-12)
                        T_base_cam_des = np.eye(4, dtype=np.float64)
                        T_base_cam_des[:3, :3] = np.column_stack([cam_x, cam_y, cam_z])
                        T_base_cam_des[:3, 3] = (
                            p_focus
                            + d_standoff * vn
                            + np.array([0.0, 0.0, d_standoff * math.sin(rad)], dtype=np.float64)
                        )
                        T_tcp_des = T_base_cam_des @ T_cam_tcp
                        pt_d = T_tcp_des[:3, 3]
                        if (
                            self.ws_x_range[0] <= float(pt_d[0]) <= self.ws_x_range[1]
                            and self.ws_y_range[0] <= float(pt_d[1]) <= self.ws_y_range[1]
                            and z_lo_f <= float(pt_d[2]) <= z_hi_f
                        ):
                            front_cands.append((True, T_tcp_des))

        prefer_front = (
            self.embodiment.orientation_controllable
            and (has_back_wall or float(p_focus[2]) >= float(self.embodiment.shoulder_z_m) + 0.25)
        )
        ordered_cands = (front_cands + top_cands) if prefer_front else (top_cands + front_cands)
        T_scan: Optional[np.ndarray] = None
        used_front_facing = False
        if ordered_cands:
            chains = [[T_c.tolist()] for _is_f, T_c in ordered_cands]
            ik_resp = self.port.ik_check(chains)
            res_l = (ik_resp or {}).get("results") if isinstance(ik_resp, dict) else None
            if isinstance(res_l, list) and len(res_l) == len(ordered_cands):
                for (is_f, T_c), ch_r in zip(ordered_cands, res_l):
                    if ch_r and bool(ch_r[0].get("reachable")):
                        T_scan = T_c
                        used_front_facing = bool(is_f)
                        break
            else:
                used_front_facing, T_scan = ordered_cands[0]
        if T_scan is None:
            return {"ok": False, "skill": "inspect", "message": "wrist inspect pose unreachable by IK"}

        self._wrist_inspect_pts.append(p_tgt.copy())
        self.port.move_tcp_collision_free(
            T_scan, bg_obs, prefer_high_transit=not used_front_facing,
            z_ceiling_m=self.embodiment.z_ceiling_m, step_m=0.12, tol_pos=0.022,
        )
        cap_w = self.capture_raw(self.wrist_camera)
        self._last_wrist_cap = cap_w
        self.last_wrist_rgb = cap_w["rgb"]
        for eo in self.objects.values():
            self._reproject_obj_boxes(eo, pri_cap=None, wri_cap=cap_w, update_primary=False)
        wh, ww = cap_w["rgb"].shape[:2]
        w_stride = 2 if max(wh, ww) >= 256 else 1
        _, w_pts_base = _unproject_opencv_cloud(
            cap_w["depth"], cap_w["fovy"], cap_w["T_base_cam_cv"], min_depth=0.07, max_depth=1.8, stride=w_stride
        )
        tcp_after = self.port.tcp_pose(cap_w["header"])
        inspect_arm_ctx = self._collect_arm_filter_context(cap_w.get("header"), tcp_after)
        if w_pts_base.shape[0] > 0:
            w_pts_base = self._filter_all_arms(
                w_pts_base,
                tcp_after,
                holding=bool(inspect_arm_ctx["currently_holding"]),
                header=cap_w.get("header"),
            )
            w_pts_base = self._clip_points_to_workspace(w_pts_base)
            if w_pts_base.shape[0] > 0:
                if self.scene_pts_base.shape[0] > 0:
                    self.scene_pts_base = _voxel_downsample(np.concatenate([self.scene_pts_base, w_pts_base], axis=0), voxel_m=0.004)
                else:
                    self.scene_pts_base = _voxel_downsample(w_pts_base, voxel_m=0.004)
                pts_cv_all = _world_to_opencv(self.scene_pts_base, self.T_base_cam_cv)
                self.scene_pts_cv = pts_cv_all[pts_cv_all[:, 2] > 0.05] if pts_cv_all.shape[0] > 0 else np.zeros((0, 3))

        scan_p = [str(p).strip() for p in (prompts or self.last_prompts) if str(p).strip()]
        seen_l = {p.lower() for p in scan_p}
        scan_p.extend(p for p in _FALLBACK_OPEN_PROMPTS if p not in seen_l)
        scan_p = list(dict.fromkeys(scan_p))[:24]
        png_w, _ = self._sam_png_with_scale(cap_w["rgb"])
        raw_w: list = []
        for i in range(0, len(scan_p), 16):
            try:
                raw_w.extend(self.sam_client.segment(png_w, scan_p[i : i + 16], 0.22))
            except Exception:
                continue
        min_mask_px = max(6, int(round(16.0 * (wh * ww) / (512.0 * 512.0))))
        merged_w: List[Tuple[str, float, np.ndarray, Dict[str, float]]] = []
        for d_lbl, d_sc, d_mask in sorted(raw_w, key=lambda d: float(d[1]), reverse=True):
            m_b = _resize_mask_to(d_mask, (wh, ww))
            if m_b is None or int(np.count_nonzero(m_b)) < min_mask_px:
                continue
            dup = False
            for _ml, _ms, mm, mlm in merged_w:
                if _mask_iou(m_b, mm) >= 0.65:
                    mlm[str(d_lbl)] = max(mlm.get(str(d_lbl), 0.0), float(d_sc))
                    dup = True
                    break
            if not dup:
                merged_w.append((str(d_lbl), float(d_sc), m_b, {str(d_lbl): float(d_sc)}))
        wri_objs = self._build_objs_from_dets(
            merged_w, self.wrist_camera, cap_w["depth"], cap_w["fovy"], cap_w["T_base_cam_cv"],
            wh, ww, tcp_after, is_wrist=True, currently_holding=bool(inspect_arm_ctx["currently_holding"]),
            reject_floor_slices=False, arm_ctx=inspect_arm_ctx, allow_held_arm_targets=allow_held_arm_targets,
        )
        n_added, n_updated = (
            self._incremental_fuse_objects(wri_objs, is_wrist=True, mark_sticky=True)
            if wri_objs
            else (0, 0)
        )
        if vlm_ground_fn is not None and (n_added + n_updated) == 0:
            try:
                cg = render_coord_grid(cap_w["rgb"], (), min_side=384)
                items = list(vlm_ground_fn(cap_w["rgb"], cg) or [])
                if items:
                    gr = self.ground_vlm_targets(
                        items,
                        camera=self.wrist_camera,
                        threshold=0.20,
                        allow_held_arm_targets=allow_held_arm_targets,
                    )
                    n_added += int(gr.get("n_added", 0))
                    n_updated += int(gr.get("n_updated", 0))
            except Exception:
                pass
        if (n_added + n_updated) == 0:
            # Ensure wrist SOM/crop previews still refresh with the new close-up frame.
            obj_list = list(self.objects.values())
            self.last_wrist_som_rgb = render_som_image(cap_w["rgb"], obj_list, use_wrist=True, min_side=self.som_min_px)
            if self.last_rgb is not None:
                self.last_crop_grid_rgb = render_crop_grid(
                    self.last_rgb,
                    obj_list,
                    wrist_rgb=cap_w["rgb"],
                    extra_rgbs=(
                        {ec: ec_cap["rgb"] for ec, ec_cap in self._last_extra_caps.items()}
                        if self._last_extra_caps
                        else None
                    ),
                )

        return {
            "ok": True,
            "skill": "inspect",
            "n_added": n_added,
            "n_updated": n_updated,
            "total_objs": len(self.objects),
            "objects": [o.to_summary() for o in self.objects.values()],
            "message": f"inspected wrist close-up (+{n_added} new, ~{n_updated} updated, total={len(self.objects)})",
        }

    def _augment_with_wrist_view(self, obj: TrackedObj) -> np.ndarray:
        """Merge ``robot0_eye_in_hand`` points inside ``obj``'s 3D box for sparse/tall/thin/recessed objects."""
        if self.wrist_camera in obj.views:
            return obj.pts_base
        if float(np.max(obj.size)) < 0.14 and obj.pts_base.shape[0] >= 40:
            # Small well-observed parts (e.g. handles) should stay tightly on their SAM3 mask
            # instead of pulling adjacent object points via an expanded unsegmented AABB.
            return obj.pts_base
        need_wrist = (
            obj.pts_base.shape[0] < 220
            or float(obj.size[2]) >= 0.11
            or float(min(obj.size[0], obj.size[1])) <= 0.055
            or float(obj.bottom_z) >= max(0.20, float(self.embodiment.base_exclusion_z_min_m) + 0.25)
        )
        if not need_wrist:
            return obj.pts_base
        try:
            cap_w = self.capture_raw(self.wrist_camera)
            w_stride = 2 if max(cap_w["depth"].shape[:2]) >= 256 else 1
            _, w_pts = _unproject_opencv_cloud(cap_w["depth"], cap_w["fovy"], cap_w["T_base_cam_cv"], stride=w_stride)
            if w_pts.shape[0] == 0:
                return obj.pts_base
            pad_m = 0.008 if float(min(obj.size[0], obj.size[1])) <= 0.06 else 0.025
            lo = np.percentile(obj.pts_base, 3, axis=0) - pad_m
            hi = np.percentile(obj.pts_base, 97, axis=0) + pad_m
            crop = w_pts[np.all((w_pts >= lo) & (w_pts <= hi), axis=1)]
            if crop.shape[0] < 20:
                return obj.pts_base
            return _voxel_downsample(np.concatenate([obj.pts_base, crop], axis=0), voxel_m=0.003)
        except Exception:
            return obj.pts_base

    def _has_wrist_held_points(self) -> Optional[bool]:
        """Check wrist depth for object points right between/ahead of fingertips after lift."""
        if (not self.enable_dual_view) or (not self.wrist_camera):
            return None
        try:
            cap_w = self.capture_raw(self.wrist_camera)
            w_stride = 2 if max(cap_w["depth"].shape[:2]) >= 256 else 1
            _, w_pts = _unproject_opencv_cloud(
                cap_w["depth"], cap_w["fovy"], cap_w["T_base_cam_cv"],
                min_depth=0.05, max_depth=0.35, stride=w_stride,
            )
            if w_pts.shape[0] == 0:
                return False
            T_tcp = self.port.tcp_pose(cap_w["header"])
            R_tool = _tool_rotation_from_tcp(T_tcp[:3, :3], self.embodiment.R_hand_to_tool)
            pts_tcp = (w_pts - T_tcp[:3, 3]) @ R_tool
            hw = max(0.045, 0.55 * float(self.embodiment.max_width_m))
            z_hi = max(0.085, float(self.embodiment.max_width_m) + 0.005)
            in_hold = (
                (np.abs(pts_tcp[:, 0]) <= hw)
                & (np.abs(pts_tcp[:, 1]) <= hw)
                & (pts_tcp[:, 2] >= 0.005)
                & (pts_tcp[:, 2] <= z_hi)
            )
            return bool(int(np.count_nonzero(in_hold)) >= 8)
        except Exception:
            return None

    def is_holding(self) -> bool:
        prop = self.port.proprioception()
        st = self._port_gripper_state(prop)
        if self._use_port_boolean_hold():
            h_b, _ = self._port_holding_bool(prop)
            return bool(st == "closed" and h_b is True)
        gap = self._port_finger_gap(prop)
        return bool(st == "closed" and math.isfinite(gap) and gap > float(self.embodiment.min_hold_gap_m))

    def verify_holding(
        self,
        *,
        label: str = "",
        use_vlm: bool = True,
        skip_gap_wide: bool = False,
    ) -> Tuple[bool, str]:
        """3-tier grasp verification: fast gap -> wrist depth -> EIH+VLM (or port booleans for ideal-attach)."""
        prop = self.port.proprioception()
        st = self._port_gripper_state(prop)
        if self._use_port_boolean_hold():
            h_b, h_handle = self._port_holding_bool(prop)
            if st not in ("open", "closed") or h_b is None:
                return False, "state_unknown"
            if st == "open":
                return (False, "release_unverified") if (h_b is True) else (False, "open")
            if h_b is True:
                return True, ("port_holding_handle" if h_handle else "port_holding")
            return False, "port_not_holding"
        gap = self._port_finger_gap(prop)
        if st not in ("open", "closed"):
            return False, "state_unknown"
        if st == "open":
            if (
                getattr(self, "held_status", "released") == "unverified"
                and getattr(self, "held_id", None) is not None
            ):
                ref_gap = self.held_grasp_gap_m if self.held_grasp_gap_m is not None else self.held_close_gap_m
                ref_f = float(ref_gap) if ref_gap is not None and math.isfinite(float(ref_gap)) else float("nan")
                if not self._release_widened(ref_f, gap, float(self.embodiment.max_width_m)):
                    return False, "release_unverified"
            return False, "open"
        width_reliable = bool(self.embodiment.width_grasp_check_reliable)
        gap_finite = math.isfinite(gap)
        if width_reliable and (not skip_gap_wide) and gap_finite and gap >= float(self.embodiment.hold_wide_gap_m):
            return True, "gap_wide"
        if width_reliable and (not gap_finite):
            return False, "gap_missing"
        wrist_depth = self._has_wrist_held_points()
        if width_reliable and gap_finite and gap <= float(self.embodiment.hold_flush_gap_m):
            # Reliable jaws closed flush at/near zero: never report holding=True from VLM/depth alone.
            if wrist_depth is True:
                self.hold_conflict_count += 1
                return False, "gap_flush_conflict"
            return False, "gap_flush"
        if (
            use_vlm
            and self.vlm_hold_fn is not None
            and self.enable_dual_view
            and self.wrist_camera
        ):
            try:
                w_rgb = self.capture_raw(self.wrist_camera)["rgb"]
                try:
                    p_rgb: Optional[np.ndarray] = self.capture_raw(self.primary_camera)["rgb"]
                except Exception:
                    p_rgb = self.last_rgb
                verdict = self.vlm_hold_fn(w_rgb, p_rgb, label or self.held_label or "object")
                if isinstance(verdict, bool):
                    return verdict, "eih_vlm"
            except Exception:
                pass
        if wrist_depth is True and (not width_reliable or (gap_finite and gap > float(self.embodiment.hold_wrist_min_gap_m))):
            return True, "gap_wrist_depth"
        if wrist_depth is False:
            return False, "wrist_empty"
        if not gap_finite:
            return False, "gap_missing"
        return bool(gap > float(self.embodiment.min_hold_gap_m)), "gap_only"

    def record_skill_outcome(
        self,
        skill: str,
        params: Optional[dict],
        res: Optional[dict],
        *,
        before_state: Optional[dict] = None,
        after_state: Optional[dict] = None,
    ) -> None:
        """Record a high-level skill outcome for task-agnostic loop & transfer state tracking."""
        p = dict(params or {})
        r = dict(res or {})
        sk = str(skill or "").strip().lower()
        eff_arm = str(r.get("arm") or p.get("arm") or self.active_arm or "").strip().lower()
        target_label: Optional[str] = None
        target_xy: Optional[Tuple[float, float]] = None
        held_id_before: Optional[int] = None

        if isinstance(before_state, dict):
            arms_b = before_state.get("arms")
            if eff_arm and isinstance(arms_b, dict) and isinstance(arms_b.get(eff_arm), dict):
                raw_hid = arms_b[eff_arm].get("held_id")
                held_id_before = int(raw_hid) if raw_hid is not None else None
            elif before_state.get("held_id") is not None:
                held_id_before = int(before_state["held_id"])

        oid = p.get("target_id") if p.get("target_id") is not None else p.get("dest_id")
        if oid is not None:
            try:
                oid_i = int(oid)
            except Exception:
                oid_i = None
            if oid_i is not None:
                obj_label_found: Optional[str] = None
                if isinstance(before_state, dict):
                    for o in before_state.get("objects") or ():
                        if isinstance(o, dict) and o.get("id") == oid_i:
                            obj_label_found = str(o.get("label") or "").strip() or None
                            pos = o.get("pos") or o.get("pos_base") or o.get("center") or o.get("center_m")
                            if isinstance(pos, (list, tuple)) and len(pos) >= 2:
                                target_xy = (float(pos[0]), float(pos[1]))
                            break
                if (obj_label_found is None or target_xy is None) and oid_i in self.objects:
                    obj = self.objects[oid_i]
                    if obj_label_found is None:
                        obj_label_found = str(obj.label or "").strip() or None
                    if target_xy is None:
                        target_xy = (float(obj.center[0]), float(obj.center[1]))
                # For place/place_at, the moved object identity comes from the held object before release, NOT dest_id.
                if sk not in ("place", "place_at"):
                    target_label = obj_label_found

        if isinstance(r.get("target_xy"), (list, tuple)) and len(r["target_xy"]) >= 2:
            target_xy = (float(r["target_xy"][0]), float(r["target_xy"][1]))
        elif p.get("x_m") is not None and p.get("y_m") is not None:
            try:
                target_xy = (float(p["x_m"]), float(p["y_m"]))
            except Exception:
                pass

        if sk in ("place", "place_at"):
            if isinstance(before_state, dict):
                arms_b = before_state.get("arms")
                if eff_arm and isinstance(arms_b, dict) and isinstance(arms_b.get(eff_arm), dict):
                    target_label = str(arms_b[eff_arm].get("held_label") or "").strip() or None
                if target_label is None:
                    target_label = str(before_state.get("held_label") or "").strip() or None
            if target_label is None and self.held_label:
                target_label = str(self.held_label).strip() or None

        eff_after = after_state if after_state is not None else self.state_summary()
        self.progress_tracker.record(
            skill,
            p,
            r,
            active_arm=self.active_arm,
            before_state=before_state,
            after_state=eff_after,
            target_label=target_label,
            target_xy=target_xy,
            held_id_before=held_id_before,
        )

    def physical_obs_snapshot(self) -> dict:
        """Task-agnostic, strict-JSON snapshot of TCPs, gripper gaps, finger slip, and held tilt."""
        prop = self.port.proprioception()
        if self._arm_names:
            self._save_arm_held()
        raw_arms = prop.get("arms") if isinstance(prop.get("arms"), dict) else {}
        sides = list(self._arm_names) if self._arm_names else [self.active_arm or "main"]
        arms_out: Dict[str, Any] = {}
        arm_pos: Dict[str, np.ndarray] = {}
        for side in sides:
            if self._arm_names:
                sh = self._arm_held.get(side) or {}
                hid = sh.get("held_id")
                hlbl = sh.get("held_label")
                axis_tcp = sh.get("held_principal_axis_tcp")
                axis_rel = bool(sh.get("held_axis_reliable", False) or (axis_tcp is not None))
                close_gap = sh.get("held_close_gap_m")
                lift_gap = sh.get("held_lift_gap_m")
                if close_gap is None:
                    close_gap = sh.get("held_grasp_gap_m")
                if lift_gap is None:
                    lift_gap = sh.get("held_grasp_gap_m")
            else:
                hid = self.held_id
                hlbl = self.held_label
                axis_tcp = self.held_principal_axis_tcp
                axis_rel = bool(self.held_axis_reliable or (axis_tcp is not None))
                close_gap = self.held_close_gap_m if self.held_close_gap_m is not None else self.held_grasp_gap_m
                lift_gap = self.held_lift_gap_m if self.held_lift_gap_m is not None else self.held_grasp_gap_m
            sgap = self._port_finger_gap(prop, arm=side if self._arm_names else None)
            sst = self._port_gripper_state(prop, arm=side if self._arm_names else None)
            if self._use_port_boolean_hold():
                hb_s, _ = self._port_holding_bool(prop, arm=side if self._arm_names else None)
                is_h = bool(hid is not None and sst == "closed" and hb_s is True)
            else:
                is_h = bool(hid is not None and sst == "closed" and math.isfinite(sgap) and sgap > float(self.embodiment.min_hold_gap_m))
            T_s: Optional[np.ndarray] = None
            if isinstance(raw_arms.get(side), dict) and raw_arms[side].get("tcp_root") is not None:
                T_s = np.asarray(raw_arms[side]["tcp_root"], dtype=np.float64).reshape(4, 4)
            elif side == (self.active_arm or "main"):
                try:
                    T_s = np.asarray(self.port.tcp_pose(prop), dtype=np.float64).reshape(4, 4)
                except Exception:
                    T_s = None
            tilt_deg: Optional[float] = None
            if is_h and T_s is not None and axis_tcp is not None and axis_rel:
                try:
                    v_w = T_s[:3, :3] @ np.asarray(axis_tcp, dtype=np.float64).reshape(3)
                    vn = float(np.linalg.norm(v_w))
                    if vn > 1e-6:
                        tilt_deg = _safe_round(math.degrees(math.acos(min(1.0, abs(float(v_w[2]) / vn)))), 2)
                except Exception:
                    tilt_deg = None
            gap_d_close: Optional[float] = None
            if is_h and close_gap is not None and math.isfinite(float(close_gap)) and math.isfinite(sgap):
                gap_d_close = _safe_round(float(sgap) - float(close_gap), 5)
            gap_d_lift: Optional[float] = None
            if is_h and lift_gap is not None and math.isfinite(float(lift_gap)) and math.isfinite(sgap):
                gap_d_lift = _safe_round(float(sgap) - float(lift_gap), 5)
            pos_list = None
            if T_s is not None:
                arm_pos[side] = T_s[:3, 3].copy()
                pos_list = [_safe_round(v, 4) for v in T_s[:3, 3]]
            arms_out[side] = {
                "tcp_pos": pos_list,
                "gripper_state": sst,
                "gripper_gap_m": _safe_round(sgap, 5),
                "holding": is_h,
                "held_id": hid,
                "held_label": hlbl,
                "held_status": (
                    str(sh.get("held_status") or ("holding" if hid is not None else "released"))
                    if self._arm_names
                    else str(getattr(self, "held_status", "holding" if hid is not None else "released"))
                ),
                "held_axis_reliable": bool(axis_rel and axis_tcp is not None) if is_h else None,
                "held_tilt_deg": tilt_deg,
                "held_tilt_source": ("pca_rigid_estimate" if tilt_deg is not None else None),
                "held_close_gap_m": _safe_round(close_gap, 5) if is_h and close_gap is not None else None,
                "held_lift_gap_m": _safe_round(lift_gap, 5) if is_h and lift_gap is not None else None,
                "held_gap_delta_from_close_m": gap_d_close,
                "held_gap_delta_from_lift_m": gap_d_lift,
                "held_gap_delta_m": gap_d_close,
            }
        out: Dict[str, Any] = {"active_arm": self.active_arm, "arms": arms_out}
        if "left" in arm_pos and "right" in arm_pos:
            out["inter_arm_dist_m"] = _safe_round(float(np.linalg.norm(arm_pos["left"] - arm_pos["right"])), 4)
            out["inter_arm_dy_m"] = _safe_round(float(arm_pos["left"][1] - arm_pos["right"][1]), 4)
        return out

    def state_summary(self) -> dict:
        prop = self.port.proprioception()
        gap = self._port_finger_gap(prop)
        st = self._port_gripper_state(prop)
        out: Dict[str, Any] = {
            "holding": self.held_id is not None and self.is_holding(),
            "held_id": self.held_id,
            "held_label": self.held_label,
            "held_status": str(getattr(self, "held_status", "holding" if self.held_id is not None else "released")),
            "gripper_state": st,
            "gripper_gap_m": _safe_round(gap, 4),
            "objects": [o.to_summary() for o in self.objects.values()],
        }
        if self._arm_names:
            self._save_arm_held()
            arms_summary: Dict[str, Any] = {}
            raw_arms = prop.get("arms") if isinstance(prop.get("arms"), dict) else {}
            for side in self._arm_names:
                sh = self._arm_held.get(side) or {}
                sgap = self._port_finger_gap(prop, arm=side)
                sst = self._port_gripper_state(prop, arm=side)
                if self._use_port_boolean_hold():
                    hb_s, _ = self._port_holding_bool(prop, arm=side)
                    arm_is_h = bool(sh.get("held_id") is not None and sst == "closed" and hb_s is True)
                else:
                    arm_is_h = (
                        sh.get("held_id") is not None
                        and sst == "closed"
                        and math.isfinite(sgap)
                        and sgap > float(self.embodiment.min_hold_gap_m)
                    )
                a_info: Dict[str, Any] = {
                    "gripper_state": sst,
                    "gripper_gap_m": _safe_round(sgap, 4),
                    "holding": arm_is_h,
                    "held_id": sh.get("held_id"),
                    "held_label": sh.get("held_label"),
                }
                if isinstance(raw_arms.get(side), dict) and raw_arms[side].get("tcp_root") is not None:
                    tr = np.asarray(raw_arms[side]["tcp_root"], dtype=np.float64).reshape(4, 4)
                    a_info["tcp_pos"] = [round(float(v), 3) for v in tr[:3, 3]]
                arms_summary[side] = a_info
            out["active_arm"] = self.active_arm
            out["arms"] = arms_summary
            out["table_center_xy"] = [round(0.5 * (float(self.ws_x_range[0]) + float(self.ws_x_range[1])), 2), 0.0]
        if self.embodiment.mobile_base and self._room_memory is not None and self._room_memory.entries:
            try:
                odom_s = self.port.odometry()
            except Exception:
                odom_s = None
            if odom_s is not None:
                out["room_memory"] = self._room_memory.summary_in_base(odom_s)
        if self.embodiment.mobile_base:
            boff = self.base_offset_from_start()
            if boff is not None:
                out["base_offset_from_start"] = boff
        prog = self.progress_tracker.summary()
        if prog is not None:
            out["progress"] = prog
        return out

    def _make_minor_axis_top_grasp(
        self,
        obj: TrackedObj,
        obj_pts: np.ndarray,
        bg_pts: np.ndarray,
        R_ref: np.ndarray,
    ) -> Tuple[Optional[GraspPlan], dict]:
        """Synthesize an IK- and collision-checked top-down grasp straddling the object's narrowest XY axis."""
        xy = obj_pts[:, :2] - np.mean(obj_pts[:, :2], axis=0, keepdims=True)
        jaw_dir = np.array([1.0, 0.0], dtype=np.float64)
        if xy.shape[0] >= 6:
            cov = xy.T @ xy / max(1, xy.shape[0])
            _, vecs = np.linalg.eigh(cov)
            jaw_dir = vecs[:, 0]
        x_ax = np.array([jaw_dir[0], jaw_dir[1], 0.0], dtype=np.float64)
        x_ax /= max(float(np.linalg.norm(x_ax)), 1e-12)
        z_ax = np.array([0.0, 0.0, -1.0], dtype=np.float64)
        y_ax = np.cross(z_ax, x_ax)
        T_fb = np.eye(4, dtype=np.float64)
        T_fb[:3, :3] = np.column_stack([x_ax, y_ax, z_ax])
        grasp_z = max(obj.bottom_z + 0.008, obj.top_z - min(0.035, 0.5 * float(obj.size[2])))
        T_fb[:3, 3] = np.array([obj.center[0], obj.center[1], grasp_z], dtype=np.float64)
        fb_plans, fb_stats = plan_6dof_grasps(
            [GraspCandidate(T_base_tcp=T_fb, score=0.50, width_m=float(min(0.07, min(obj.size[0], obj.size[1]) + 0.01)))],
            bg_pts,
            R_ref=R_ref,
            ik_check_fn=self.port.ik_check,
            pre_backoff_m=0.07,
            lift_m=0.10,
            max_tol_pts=6,
            target_center=obj.center,
            embodiment=self.embodiment,
        )
        return (fb_plans[0] if fb_plans else None), fb_stats

    def _refine_grasp_with_wrist(
        self,
        T_grasp: np.ndarray,
        obj: TrackedObj,
        is_hollow: bool,
        support_z: Optional[float],
        *,
        bg_pts: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, Optional[np.ndarray], float]:
        """Fast depth-only pre-grasp wrist refinement (no SAM3 call).

        Top-down grasps refine XY centroid and height Z; side/tilted grasps refine only
        horizontal XY in the tool approach frame (lateral centering + surface depth)
        while strictly preserving the planned grasp height Z.
        """
        T_c = np.asarray(T_grasp, dtype=np.float64).reshape(4, 4)
        if (not self.enable_dual_view) or (not self.wrist_camera):
            return T_c.copy(), None, 0.0
        try:
            cap_w = self.capture_raw(self.wrist_camera)
        except Exception:
            return T_c.copy(), None, 0.0
        w_stride = 2 if max(cap_w["depth"].shape[:2]) >= 256 else 1
        _, w_pts = _unproject_opencv_cloud(
            cap_w["depth"], cap_w["fovy"], cap_w["T_base_cam_cv"], min_depth=0.06, max_depth=0.45, stride=w_stride
        )
        if w_pts.shape[0] < 20:
            return T_c.copy(), None, 0.0
        tcp_T = self.port.tcp_pose(cap_w["header"])
        w_pts = _filter_gripper_points(
            w_pts,
            tcp_T,
            holding=False,
            R_hand_to_tool=self.embodiment.R_hand_to_tool,
            embodiment=self.embodiment,
        )
        if w_pts.shape[0] < 20:
            return T_c.copy(), None, 0.0

        r_xy = max(0.06, 0.5 * float(max(obj.size[0], obj.size[1])) + 0.03)
        z_floor = (float(support_z) + 0.005) if support_z is not None else (float(obj.bottom_z) - 0.015)
        keep = (
            (np.linalg.norm(w_pts[:, :2] - obj.center[:2], axis=1) <= r_xy)
            & (w_pts[:, 2] >= z_floor)
            & (w_pts[:, 2] <= float(obj.top_z) + 0.04)
        )
        pts = w_pts[keep]
        if bg_pts is not None and len(bg_pts) > 0 and pts.shape[0] > 0:
            bg_arr = np.asarray(bg_pts, dtype=np.float64).reshape(-1, 3)
            near_bg_mask = np.linalg.norm(bg_arr[:, :2] - obj.center[:2], axis=1) <= (r_xy + 0.04)
            bg_near = bg_arr[near_bg_mask]
            if bg_near.shape[0] > 0:
                bg_tree = cKDTree(bg_near)
                d_bg, _ = bg_tree.query(pts, k=1)
                pts = pts[d_bg >= 0.018]
        if pts.shape[0] < 20:
            return T_c.copy(), None, 0.0

        p3 = np.percentile(pts, 3, axis=0)
        p97 = np.percentile(pts, 97, axis=0)
        updated_cxy = 0.5 * (p3[:2] + p97[:2])
        if float(np.linalg.norm(updated_cxy - obj.center[:2])) > max(0.065, 0.5 * float(max(obj.size[0], obj.size[1])) + 0.035):
            return T_c.copy(), None, 0.0

        # Side/tilted approach-frame reactive refinement: strictly preserve planned Z.
        pinch_off_z = float(self.embodiment.pinch_center_z_m)
        p_pinch_c = T_c[:3, 3] + pinch_off_z * T_c[:3, 2]
        if float(T_c[2, 2]) >= -0.82:
            h_band = max(0.035, 0.25 * max(0.01, float(obj.top_z) - float(obj.bottom_z)))
            sl = pts[np.abs(pts[:, 2] - float(p_pinch_c[2])) <= h_band]
            if sl.shape[0] < 15:
                sl = pts
            x_jaw = T_c[:3, 0]
            rel_sl = sl - p_pinch_c
            u_lat = rel_sl @ x_jaw
            lat_err = 0.5 * (float(np.percentile(u_lat, 10)) + float(np.percentile(u_lat, 90)))
            if abs(lat_err) > 0.06:
                return T_c.copy(), updated_cxy, 0.0
            d_lat = float(np.clip(lat_err, -0.025, 0.025))
            # Purely lateral centering along jaw-opening axis (no depth push/pull, strictly preserves Z).
            shift_xy = (d_lat * x_jaw)[:2]
            T_ref = T_c.copy()
            T_ref[:2, 3] = T_c[:2, 3] + shift_xy
            T_ref[2, 3] = T_c[2, 3]
            delta_mm = 1000.0 * float(np.linalg.norm(T_ref[:3, 3] - T_c[:3, 3]))
            return T_ref, updated_cxy, delta_mm

        z_min = float(np.percentile(pts[:, 2], 2))
        z_max = float(np.percentile(pts[:, 2], 98))
        if is_hollow:
            rim = pts[pts[:, 2] >= (z_max - 0.015)]
            if rim.shape[0] < 8:
                return T_c.copy(), updated_cxy, 0.0
            d_xy = np.linalg.norm(rim[:, :2] - p_pinch_c[:2], axis=1)
            local = rim[d_xy <= 0.045]
            if local.shape[0] < 6:
                local = rim[np.argsort(d_xy)[: min(25, rim.shape[0])]]
            new_xy = np.median(local[:, :2], axis=0)
            new_pinch_z = max(z_min + 0.012, float(np.median(local[:, 2])) - 0.015)
        else:
            d_xy = np.linalg.norm(pts[:, :2] - p_pinch_c[:2], axis=1)
            local = pts[d_xy <= 0.045]
            if local.shape[0] < 12:
                local = pts
            new_xy = np.median(local[:, :2], axis=0)
            new_pinch_z = max(z_min + 0.006, float(np.percentile(local[:, 2], 90)) - 0.016)

        if abs(pinch_off_z) > 1e-6:
            base_floor = float(support_z) if support_z is not None else min(z_min, float(obj.bottom_z))
            tip_below = max(0.0, float(self.embodiment.finger_z_max_m) * float(-T_c[2, 2]))
            z_safe = base_floor + max(0.004, tip_below + 0.002)
            new_z = max(z_safe, float(new_pinch_z) - pinch_off_z * float(T_c[2, 2]))
            new_tcp_xy = new_xy - pinch_off_z * T_c[:2, 2]
        else:
            new_z = float(new_pinch_z)
            new_tcp_xy = new_xy

        raw_dxy = float(np.linalg.norm(new_tcp_xy - T_c[:2, 3]))
        if raw_dxy > 0.075:
            return T_c.copy(), updated_cxy, 0.0
        dxy = new_tcp_xy - T_c[:2, 3]
        dxy_n = float(np.linalg.norm(dxy))
        if dxy_n > 0.025:
            dxy = dxy * (0.025 / dxy_n)
        dz = float(np.clip(new_z - float(T_c[2, 3]), -0.015, 0.015))
        T_ref = T_c.copy()
        T_ref[:2, 3] = T_c[:2, 3] + dxy
        T_ref[2, 3] = T_c[2, 3] + dz
        delta_mm = 1000.0 * float(np.linalg.norm(T_ref[:3, 3] - T_c[:3, 3]))
        return T_ref, updated_cxy, delta_mm

    # ------------------------------------------------------------------ mobile base helpers
    def _rigid_transform_scene_after_base_move(
        self,
        odom_before: Optional[Tuple[float, float, float]],
        odom_after: Optional[Tuple[float, float, float]],
    ) -> None:
        """Transform tracked base-frame clouds, objects, and home TCP after mobile-base motion."""
        if odom_before is None or odom_after is None:
            return
        x0, y0, yaw0 = odom_before
        x1, y1, yaw1 = odom_after
        if math.hypot(x1 - x0, y1 - y0) < 1e-4 and abs((yaw1 - yaw0 + math.pi) % (2.0 * math.pi) - math.pi) < 1e-4:
            return
        d_yaw = yaw0 - yaw1
        c_d, s_d = math.cos(d_yaw), math.sin(d_yaw)
        R_no = np.array([[c_d, -s_d, 0.0], [s_d, c_d, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
        c1, s1 = math.cos(-yaw1), math.sin(-yaw1)
        dx_w, dy_w = x0 - x1, y0 - y1
        t_no = np.array([c1 * dx_w - s1 * dy_w, s1 * dx_w + c1 * dy_w, 0.0], dtype=np.float64)

        def _xform_pts(pts: np.ndarray) -> np.ndarray:
            if pts is None or pts.shape[0] == 0:
                return pts
            return (pts @ R_no.T) + t_no

        if self.scene_pts_base is not None and self.scene_pts_base.shape[0] > 0:
            self.scene_pts_base = _xform_pts(self.scene_pts_base)
            pts_cv_all = _world_to_opencv(self.scene_pts_base, self.T_base_cam_cv)
            self.scene_pts_cv = pts_cv_all[pts_cv_all[:, 2] > 0.05] if pts_cv_all.shape[0] > 0 else np.zeros((0, 3))
        if self.pri_scene_pts_base is not None and self.pri_scene_pts_base.shape[0] > 0:
            self.pri_scene_pts_base = _xform_pts(self.pri_scene_pts_base)
            pri_cv_all = _world_to_opencv(self.pri_scene_pts_base, self.T_base_cam_cv)
            self.pri_scene_pts_cv = pri_cv_all[pri_cv_all[:, 2] > 0.05] if pri_cv_all.shape[0] > 0 else np.zeros((0, 3))
        for obj in self.objects.values():
            obj.center = R_no @ obj.center + t_no
            if obj.pts_base is not None and obj.pts_base.shape[0] > 0:
                obj.pts_base = _xform_pts(obj.pts_base)
            obj.sticky_grounded = False
            obj.missed_obs = 0
        if getattr(self, "_wrist_inspect_pts", None):
            new_wp: List[np.ndarray] = []
            for wp in self._wrist_inspect_pts:
                arr_wp = np.asarray(wp, dtype=np.float64).reshape(-1)
                if arr_wp.size >= 3:
                    new_wp.append(R_no @ arr_wp[:3] + t_no)
            self._wrist_inspect_pts = new_wp
        if getattr(self, "_placed_spots", None):
            new_ps: Dict[int, List[np.ndarray]] = {}
            for dk, pts_l in self._placed_spots.items():
                x_pts: List[np.ndarray] = []
                for p_xy in pts_l:
                    arr_p = np.asarray(p_xy, dtype=np.float64).reshape(-1)
                    if arr_p.size >= 2:
                        p3 = R_no @ np.array([float(arr_p[0]), float(arr_p[1]), 0.0], dtype=np.float64) + t_no
                        x_pts.append(p3[:2].copy())
                new_ps[dk] = x_pts
            self._placed_spots = new_ps
        if hasattr(self, "_miss_spots"):
            self._miss_spots.clear()
        self._last_wrist_cap = None
        self._last_extra_caps = {}

    def move_base_local(
        self,
        dx_m: float = 0.0,
        dy_m: float = 0.0,
        dyaw_deg: float = 0.0,
    ) -> dict:
        """Move a mobile manipulator base by local ``(dx_m, dy_m, dyaw_deg)`` in its current frame."""
        if not self.embodiment.mobile_base:
            return {"ok": False, "skill": "move_base", "message": "embodiment has no mobile base"}
        self._ensure_initial_odom()
        odom0 = self.port.odometry()
        if odom0 is None:
            return {"ok": False, "skill": "move_base", "message": "port did not expose mobile-base odometry"}
        dx = float(np.clip(dx_m, -0.80, 0.80))
        dy = float(np.clip(dy_m, -0.80, 0.80))
        dyaw = float(np.clip(dyaw_deg, -90.0, 90.0))
        x0, y0, yaw0 = odom0
        c0, s0 = math.cos(yaw0), math.sin(yaw0)
        tx = x0 + c0 * dx - s0 * dy
        ty = y0 + s0 * dx + c0 * dy
        tyaw = yaw0 + math.radians(dyaw)
        trans_d = math.hypot(dx, dy)
        if self.held_id is not None and (trans_d > 0.14 or abs(dyaw) > 35.0):
            n_sub = max(
                1,
                int(math.ceil(trans_d / 0.12)) if trans_d > 0.14 else 1,
                int(math.ceil(abs(dyaw) / 30.0)) if abs(dyaw) > 35.0 else 1,
            )
            port_ok = True
            for k in range(1, n_sub + 1):
                frac = k / float(n_sub)
                port_ok = bool(
                    self.port.move_base(
                        x0 + frac * (tx - x0),
                        y0 + frac * (ty - y0),
                        yaw0 + frac * (tyaw - yaw0),
                        dt_s=self.port.step_dt_s,
                    )
                )
                if not port_ok:
                    break
        else:
            port_ok = bool(self.port.move_base(tx, ty, tyaw, dt_s=self.port.step_dt_s))
        odom1 = self.port.odometry()
        self._rigid_transform_scene_after_base_move(odom0, odom1)
        if odom1 is not None:
            dw_x = float(odom1[0]) - x0
            dw_y = float(odom1[1]) - y0
            dx_act = c0 * dw_x + s0 * dw_y
            dy_act = -s0 * dw_x + c0 * dw_y
            moved_m = math.hypot(dw_x, dw_y)
            actual_dyaw_deg = math.degrees((float(odom1[2]) - yaw0 + math.pi) % (2.0 * math.pi) - math.pi)
            pos_err_m = math.hypot(dx - dx_act, dy - dy_act)
            yaw_err_deg = abs((math.radians(dyaw) - math.radians(actual_dyaw_deg) + math.pi) % (2.0 * math.pi) - math.pi) * (180.0 / math.pi)
        else:
            dx_act, dy_act, moved_m, actual_dyaw_deg = 0.0, 0.0, 0.0, 0.0
            pos_err_m = trans_d
            yaw_err_deg = abs(dyaw)
        proj_m = ((dx * dx_act + dy * dy_act) / trans_d) if trans_d >= 1e-4 else 0.0

        wants_trans = bool(trans_d >= 0.004)
        wants_yaw = bool(abs(dyaw) >= 1.0)
        pos_tol_req = max(0.04, 0.25 * trans_d) if wants_trans else 0.05
        yaw_tol_req = max(6.0, 0.25 * abs(dyaw)) if wants_yaw else 12.0

        trans_ok = True
        trans_req_ok = True
        failed_stage: Optional[str] = None
        if wants_trans:
            if proj_m < -0.01:
                trans_ok = False
                trans_req_ok = False
                failed_stage = "reversed"
            elif proj_m < min(0.02, 0.25 * trans_d):
                trans_ok = False
                trans_req_ok = False
                failed_stage = "stalled"
            elif proj_m < 0.50 * trans_d and pos_err_m > pos_tol_req:
                trans_ok = False
                trans_req_ok = False
                failed_stage = "insufficient_progress"
            elif pos_err_m <= pos_tol_req:
                trans_ok = True
                trans_req_ok = True
            else:
                trans_ok = True
                trans_req_ok = False
        elif pos_err_m > pos_tol_req:
            trans_ok = False
            trans_req_ok = False
            failed_stage = "position_drift"

        yaw_ok = True
        yaw_req_ok = True
        if wants_yaw:
            yaw_proj = actual_dyaw_deg if dyaw > 0 else -actual_dyaw_deg
            if yaw_proj < min(1.0, 0.5 * abs(dyaw)):
                yaw_ok = False
                yaw_req_ok = False
                if failed_stage is None:
                    failed_stage = "yaw_reversed" if yaw_proj < -2.0 else "yaw_stalled"
            elif yaw_proj < min(3.0, 0.5 * abs(dyaw)) and yaw_err_deg > yaw_tol_req:
                yaw_ok = False
                yaw_req_ok = False
                if failed_stage is None:
                    failed_stage = "yaw_reversed" if yaw_proj < -2.0 else "yaw_stalled"
            elif yaw_err_deg <= yaw_tol_req:
                yaw_ok = True
                yaw_req_ok = True
            else:
                yaw_ok = True
                yaw_req_ok = False
        elif yaw_err_deg > yaw_tol_req:
            yaw_ok = False
            yaw_req_ok = False
            if failed_stage is None:
                failed_stage = "yaw_drift"

        if self.held_id is not None and not self.is_holding():
            self._clear_active_held_state()

        ok_final = bool(trans_ok and yaw_ok and (port_ok or (trans_req_ok and yaw_req_ok)))
        reached_req = bool(trans_req_ok and yaw_req_ok)
        if not ok_final and failed_stage is None:
            failed_stage = "incomplete"
        out_mb: Dict[str, Any] = {
            "ok": ok_final,
            "skill": "move_base",
            "requested_delta": [round(dx, 4), round(dy, 4), round(dyaw, 2)],
            "actual_delta": [round(dx_act, 4), round(dy_act, 4), round(actual_dyaw_deg, 2)],
            "proj_m": round(proj_m, 4),
            "pos_err_m": round(pos_err_m, 4),
            "yaw_err_deg": round(yaw_err_deg, 2),
            "moved_m": round(moved_m, 4),
            "dyaw_deg": round(actual_dyaw_deg, 2),
            "reached_requested_target": reached_req,
            "message": (
                f"move_base dx={dx:+.2f}m dy={dy:+.2f}m dyaw={dyaw:+.1f}deg "
                f"(proj={proj_m:+.3f}m, moved={moved_m:.3f}m, pos_err={pos_err_m:.3f}m, dyaw_act={actual_dyaw_deg:+.1f}deg)"
                + (f" stage={failed_stage}" if failed_stage else "")
            ),
        }
        if failed_stage is not None:
            out_mb["failed_stage"] = failed_stage
        return out_mb

    def _front_obstacle_x(self, *, y_half: float = 0.32, z_hi: Optional[float] = None) -> Optional[float]:
        """Return leading X distance of front corridor obstacles below countertop height."""
        if self.scene_pts_base is None or self.scene_pts_base.shape[0] < 15:
            return None
        pts = _filter_robot_arm_points(
            self.scene_pts_base, self.port.tcp_pose(), self.embodiment, holding=self.held_id is not None
        )
        if pts.shape[0] < 15:
            return None
        x_lo = max(0.10, float(self.embodiment.base_exclusion_radius_m) - 0.05)
        z_lo = float(self.ws_z_range[0]) + 0.06
        eff_z_hi = (
            float(self.embodiment.base_exclusion_z_min_m) + 0.14
            if z_hi is None
            else float(z_hi)
        )
        keep = (
            (pts[:, 0] >= x_lo)
            & (np.abs(pts[:, 1]) <= float(y_half))
            & (pts[:, 2] >= z_lo)
            & (pts[:, 2] <= eff_z_hi)
        )
        corridor = pts[keep]
        if corridor.shape[0] < 15:
            return None
        return float(np.percentile(corridor[:, 0], 5))

    def _move_base_safe_xy(self, dx: float, dy: float) -> dict:
        """Decoupled counter-safe base motion: slide laterally first, step back if snagged, then clamp forward."""
        odom_start = self.port.odometry()
        dx_f = float(np.clip(dx, -0.80, 0.80))
        dy_f = float(np.clip(dy, -0.80, 0.80))
        if abs(dy_f) >= 0.03:
            r_y = self.move_base_local(0.0, dy_f, 0.0)
            my = float(r_y.get("proj_m", r_y.get("moved_m", 0.0)))
            if abs(my) < min(0.05, 0.40 * abs(dy_f)):
                r_back = self.move_base_local(-0.12, 0.0, 0.0)
                mb = abs(float(r_back.get("proj_m", r_back.get("moved_m", 0.0))))
                if mb >= 0.03:
                    dy_rem = float(np.sign(dy_f) * max(0.0, abs(dy_f) - abs(my)))
                    if abs(dy_rem) >= 0.02:
                        self.move_base_local(0.0, dy_rem, 0.0)
                    if dx_f >= 0.0:
                        dx_f = float(np.clip(dx_f + 0.12, -0.80, 0.80))
        if dx_f > 0.03:
            front_x = self._front_obstacle_x()
            if front_x is not None:
                min_standoff = float(self.embodiment.base_exclusion_radius_m) + 0.15
                dx_f = min(dx_f, max(0.0, float(front_x) - min_standoff))
            if dx_f >= 0.03 and self.held_id is None and self._home_tcp is not None:
                T_now = self.port.tcp_pose()
                if float(T_now[2, 3]) < float(self._home_tcp[2, 3]) - 0.08 and float(T_now[0, 3]) > 0.25:
                    has_roof = False
                    if self.scene_pts_base is not None and self.scene_pts_base.shape[0] > 0:
                        bg_r = _filter_robot_arm_points(self.scene_pts_base, T_now, self.embodiment, holding=False)
                        if bg_r.shape[0] > 0:
                            d_xy_r = np.linalg.norm(bg_r[:, :2] - T_now[:2, 3], axis=1)
                            in_z_r = (bg_r[:, 2] >= float(T_now[2, 3]) + 0.05) & (bg_r[:, 2] <= float(T_now[2, 3]) + 0.25)
                            has_roof = int(np.count_nonzero((d_xy_r <= 0.14) & in_z_r)) >= 15
                    if not has_roof:
                        T_up = T_now.copy()
                        T_up[2, 3] = min(
                            float(self.embodiment.z_ceiling_m) - 0.03,
                            float(self._home_tcp[2, 3]),
                            float(T_now[2, 3]) + 0.15,
                        )
                        if float(T_up[2, 3]) > float(T_now[2, 3]) + 0.02:
                            self.port.move_tcp_6dof(T_up, tol_pos=0.025, tol_rot_rad=0.25, step_m=0.08, max_steps_per_wp=14)
        if abs(dx_f) >= 0.03:
            self.move_base_local(dx_f, 0.0, 0.0)
        odom_end = self.port.odometry()
        req_d = math.hypot(dx, dy)
        if odom_start is not None and odom_end is not None:
            c0, s0 = math.cos(float(odom_start[2])), math.sin(float(odom_start[2]))
            dw_x = float(odom_end[0]) - float(odom_start[0])
            dw_y = float(odom_end[1]) - float(odom_start[1])
            dx_net = c0 * dw_x + s0 * dw_y
            dy_net = -s0 * dw_x + c0 * dw_y
            net_moved = math.hypot(dw_x, dw_y)
            proj_net = ((dx * dx_net + dy * dy_net) / req_d) if req_d >= 1e-4 else 0.0
            pos_err = math.hypot(dx - dx_net, dy - dy_net)
            yaw_act_deg = math.degrees(
                (float(odom_end[2]) - float(odom_start[2]) + math.pi) % (2.0 * math.pi) - math.pi
            )
            yaw_err_deg = abs(yaw_act_deg)
        else:
            dx_net, dy_net, net_moved, proj_net, pos_err = 0.0, 0.0, 0.0, 0.0, req_d
            yaw_act_deg, yaw_err_deg = 0.0, 0.0
        pos_ok_net = bool(
            (pos_err <= 0.05)
            if req_d < 0.03
            else (proj_net >= max(0.02, 0.50 * req_d) or pos_err <= max(0.04, 0.25 * req_d))
        )
        yaw_ok_net = bool(yaw_err_deg <= 12.0)
        ok_net = bool(pos_ok_net and yaw_ok_net)
        reached_net = bool(
            yaw_ok_net
            and ((pos_err <= 0.05) if req_d < 0.03 else (pos_err <= max(0.04, 0.25 * req_d)))
        )
        out_safe: Dict[str, Any] = {
            "ok": ok_net,
            "skill": "move_base",
            "moved_m": round(net_moved, 4),
            "proj_m": round(proj_net, 4),
            "pos_err_m": round(pos_err, 4),
            "dyaw_deg": round(yaw_act_deg, 2),
            "yaw_err_deg": round(yaw_err_deg, 2),
            "reached_requested_target": reached_net,
            "message": (
                f"move_base dx={dx:+.2f}m dy={dy:+.2f}m dyaw=+0.0deg "
                f"(net_proj={proj_net:+.3f}m, moved={net_moved:.3f}m, pos_err={pos_err:.3f}m, dyaw_act={yaw_act_deg:+.1f}deg)"
            ),
        }
        if not ok_net:
            out_safe["failed_stage"] = "yaw_drift" if (pos_ok_net and not yaw_ok_net) else "position_drift"
        return out_safe

    def _navigate_world_waypoints(
        self,
        waypoints_world: Sequence[Tuple[float, float]],
        *,
        final_yaw_world: Optional[float] = None,
    ) -> dict:
        """Execute world-frame 2D waypoints sequentially via local base commands."""
        total_moved = 0.0
        steps_done = 0
        for wi, (wx, wy) in enumerate(waypoints_world):
            odom = self.port.odometry()
            if odom is None:
                return {"ok": False, "moved_m": round(total_moved, 4), "waypoints_done": steps_done, "message": "odometry unavailable"}
            ox, oy, oyaw = float(odom[0]), float(odom[1]), float(odom[2])
            dx_w, dy_w = float(wx) - ox, float(wy) - oy
            c, s = math.cos(oyaw), math.sin(oyaw)
            dx_l = c * dx_w + s * dy_w
            dy_l = -s * dx_w + c * dy_w
            is_last = (wi == len(waypoints_world) - 1)
            dyaw_deg = 0.0
            if is_last and final_yaw_world is not None:
                dyaw_rad = (float(final_yaw_world) - oyaw + math.pi) % (2.0 * math.pi) - math.pi
                dyaw_deg = math.degrees(dyaw_rad)
            if math.hypot(dx_l, dy_l) < 0.025 and abs(dyaw_deg) < 2.5:
                steps_done += 1
                continue
            r_step = self.move_base_local(dx_m=dx_l, dy_m=dy_l, dyaw_deg=dyaw_deg)
            total_moved += float(r_step.get("moved_m", 0.0))
            if not r_step.get("ok"):
                return {
                    "ok": False,
                    "moved_m": round(total_moved, 4),
                    "waypoints_done": steps_done,
                    "failed_stage": r_step.get("failed_stage") or "waypoint_failed",
                    "message": str(r_step.get("message") or "waypoint move failed"),
                }
            steps_done += 1
        if (not waypoints_world) and final_yaw_world is not None:
            odom = self.port.odometry()
            if odom is not None:
                dyaw_rad = (float(final_yaw_world) - float(odom[2]) + math.pi) % (2.0 * math.pi) - math.pi
                if abs(math.degrees(dyaw_rad)) >= 2.5:
                    r_rot = self.move_base_local(dx_m=0.0, dy_m=0.0, dyaw_deg=math.degrees(dyaw_rad))
                    return {
                        "ok": bool(r_rot.get("ok")),
                        "moved_m": round(total_moved, 4),
                        "waypoints_done": steps_done,
                        "message": str(r_rot.get("message") or "rotated"),
                    }
        return {"ok": True, "moved_m": round(total_moved, 4), "waypoints_done": steps_done, "message": f"navigated {steps_done} waypoints ({total_moved:.2f}m)"}

    def look_around(self, prompts: Optional[Sequence[str]] = None) -> dict:
        """Rotate 4x90 deg in place to build the 2D occupancy map and 3D room memory."""
        if not self.embodiment.mobile_base:
            return {"ok": False, "skill": "look_around", "message": "embodiment has no mobile base"}
        headings_scanned = 0
        eff_prompts = [str(p).strip() for p in (prompts or ()) if str(p).strip()]
        for _ in range(4):
            if self.sam_client is not None and eff_prompts:
                try:
                    self.observe(eff_prompts)
                except Exception:
                    pass
            elif self._occ_map_2d is not None:
                try:
                    cap = self.capture_raw(self.primary_camera)
                    odom_c = self.port.odometry()
                    if odom_c is not None and cap.get("depth") is not None:
                        _, pts_b = _unproject_opencv_cloud(
                            cap["depth"], float(cap["fovy"]), cap["T_base_cam_cv"],
                            min_depth=0.20, max_depth=5.0, stride=4,
                        )
                        self._occ_map_2d.update_from_cloud(pts_b, odom_c)
                except Exception:
                    pass
            headings_scanned += 1
            self.move_base_local(dx_m=0.0, dy_m=0.0, dyaw_deg=90.0)
        odom_end = None
        try:
            odom_end = self.port.odometry()
        except Exception:
            odom_end = None
        mem = self._room_memory.summary_in_base(odom_end) if (self._room_memory is not None and odom_end is not None) else []
        return {
            "ok": True,
            "skill": "look_around",
            "headings_scanned": headings_scanned,
            "objects_visible": len(self.objects),
            "room_memory": mem,
            "message": f"look_around completed {headings_scanned}x90deg scan ({len(mem)} landmarks in memory)",
        }

    def navigate_to_viewpoint(
        self,
        *,
        target_id: Optional[int] = None,
        landmark: Optional[str] = None,
        x_m: Optional[float] = None,
        y_m: Optional[float] = None,
        yaw_deg: Optional[float] = None,
    ) -> dict:
        """Navigate collision-free via 2D A* (with narrow-gate fallback) to a target, landmark, or base-frame pose."""
        if not self.embodiment.mobile_base:
            return {"ok": False, "skill": "navigate_to_viewpoint", "message": "embodiment has no mobile base"}
        odom = self.port.odometry()
        if odom is None:
            return {"ok": False, "skill": "navigate_to_viewpoint", "message": "odometry unavailable"}
        from steward.ego.nav_2d import base_to_world_xy
        ox, oy, oyaw = float(odom[0]), float(odom[1]), float(odom[2])
        goal_world_xy: Optional[Tuple[float, float]] = None
        target_world_xy: Optional[Tuple[float, float]] = None
        final_yaw: Optional[float] = None
        desc = ""
        if target_id is not None:
            if target_id not in self.objects:
                return {"ok": False, "skill": "navigate_to_viewpoint", "message": f"unknown target id {target_id}"}
            target_world_xy = base_to_world_xy(self.objects[target_id].center[:2], odom)
            desc = f"target [{target_id}] {self.objects[target_id].label}"
        elif landmark:
            if self._room_memory is None:
                return {"ok": False, "skill": "navigate_to_viewpoint", "message": "room memory unavailable"}
            hit = self._room_memory.lookup(landmark)
            if hit is None:
                return {"ok": False, "skill": "navigate_to_viewpoint", "message": f"landmark {landmark!r} not in room memory"}
            target_world_xy = (float(hit["world_pos"][0]), float(hit["world_pos"][1]))
            desc = f"landmark '{hit['label']}'"
        elif x_m is not None and y_m is not None:
            goal_world_xy = base_to_world_xy((float(x_m), float(y_m)), odom)
            if yaw_deg is not None:
                final_yaw = oyaw + math.radians(float(yaw_deg))
            desc = f"({float(x_m):.2f}, {float(y_m):.2f})"
        else:
            return {"ok": False, "skill": "navigate_to_viewpoint", "message": "specify target_id, landmark, or (x_m, y_m)"}

        inf_nom = float(self.embodiment.base_exclusion_radius_m) + 0.11
        inf_tight = max(0.05, float(self.embodiment.base_exclusion_radius_m) + 0.03)
        path: Optional[List[Tuple[float, float]]] = None
        if target_world_xy is not None:
            if self._occ_map_2d is not None:
                dock = self._occ_map_2d.find_docking_pose(
                    target_world_xy, (ox, oy),
                    standoff_m=0.58, inflation_m=inf_nom, tight_inflation_m=inf_tight,
                )
                if dock is not None:
                    goal_world_xy = (dock[0], dock[1])
                    final_yaw = dock[2]
                    path = self._occ_map_2d.plan_path(
                        (ox, oy), goal_world_xy, inf_nom, tight_inflation_m=inf_tight
                    )
            if goal_world_xy is None:
                ang = math.atan2(target_world_xy[1] - oy, target_world_xy[0] - ox)
                goal_world_xy = (target_world_xy[0] - 0.58 * math.cos(ang), target_world_xy[1] - 0.58 * math.sin(ang))
                final_yaw = ang
                path = [goal_world_xy]
        elif self._occ_map_2d is not None and goal_world_xy is not None:
            path = self._occ_map_2d.plan_path(
                (ox, oy), goal_world_xy, inf_nom, tight_inflation_m=inf_tight
            )
        if not path:
            return {"ok": False, "skill": "navigate_to_viewpoint", "failed_stage": "no_path", "message": f"no collision-free 2D path to {desc}"}
        res = self._navigate_world_waypoints(path, final_yaw_world=final_yaw)
        res["skill"] = "navigate_to_viewpoint"
        res["waypoints"] = len(path)
        res["message"] = f"navigate_to_viewpoint {desc}: {res['message']}"
        return res

    def approach_target(
        self,
        target_id: int,
        *,
        ideal_x: float = 0.56,
        ideal_y: float = 0.0,
    ) -> dict:
        """Shift mobile base to align the manipulator sweet-spot squarely in front of ``target_id``."""
        if not self.embodiment.mobile_base:
            return {"ok": False, "skill": "approach", "message": "embodiment has no mobile base"}
        if target_id not in self.objects:
            return {"ok": False, "skill": "approach", "message": f"unknown target id {target_id}"}
        obj = self.objects[target_id]
        cx, cy = float(obj.center[0]), float(obj.center[1])
        is_linear_port = bool((not self.embodiment.orientation_controllable) and self._use_port_boolean_hold())
        if self._occ_map_2d is not None:
            try:
                odom = self.port.odometry()
            except Exception:
                odom = None
            if odom is not None:
                from steward.ego.nav_2d import base_to_world_xy
                ox, oy, _ = float(odom[0]), float(odom[1]), float(odom[2])
                t_w = base_to_world_xy((cx, cy), odom)
                inf_nom = float(self.embodiment.base_exclusion_radius_m) + 0.11
                inf_tight = max(0.05, float(self.embodiment.base_exclusion_radius_m) + 0.03)
                far = math.hypot(cx, cy) > 1.15
                need_linear_dock = is_linear_port and (abs(cy) > 0.025 or cx < 0.42 or cx > 0.78)
                has_occ = bool(np.any(self._occ_map_2d.grid == 1))
                blocked_line = has_occ and (math.hypot(cx, cy) > 0.90) and (not self._occ_map_2d.segment_clear((ox, oy), t_w, inf_nom))
                if far or blocked_line or need_linear_dock:
                    dock = self._occ_map_2d.find_docking_pose(
                        t_w, (ox, oy),
                        standoff_m=float(ideal_x), inflation_m=inf_nom, tight_inflation_m=inf_tight,
                    )
                    if dock is not None:
                        path = self._occ_map_2d.plan_path((ox, oy), (dock[0], dock[1]), inf_nom, tight_inflation_m=inf_tight)
                        if path:
                            res_nav = self._navigate_world_waypoints(path, final_yaw_world=dock[2])
                            res_nav["skill"] = "approach"
                            res_nav["target_id"] = target_id
                            res_nav["mode"] = "astar_dock"
                            res_nav["message"] = f"approach [{target_id}] {obj.label} ({res_nav['message']})"
                            return res_nav
        dy = float(np.clip(cy - ideal_y, -0.75, 0.75))
        if cx > 0.76:
            dx = float(np.clip(cx - ideal_x, 0.0, 0.35))
        elif cx < 0.30:
            dx = float(np.clip(cx - 0.45, -0.25, 0.0))
        else:
            dx = 0.0
        if abs(dx) < (0.015 if is_linear_port else 0.03) and abs(dy) < (0.020 if is_linear_port else 0.03):
            return {
                "ok": True,
                "skill": "approach",
                "target_id": target_id,
                "moved_m": 0.0,
                "message": f"approach [{target_id}] {obj.label} already aligned (x={cx:.2f}, y={cy:.2f})",
            }
        res = self._move_base_safe_xy(dx, dy)
        res["skill"] = "approach"
        res["target_id"] = target_id
        res["message"] = f"approach [{target_id}] {obj.label} ({res['message']})"
        return res

    def _maybe_shift_base_for_target(self, obj: TrackedObj) -> bool:
        """Auto-shift mobile base laterally/forward when ``obj`` sits outside the arm sweet-spot."""
        if not self.embodiment.mobile_base:
            return False
        cx, cy = float(obj.center[0]), float(obj.center[1])
        if abs(cy) <= 0.28 and 0.24 <= cx <= 0.76:
            return False
        dy = float(np.clip(cy, -0.60, 0.60))
        dx = 0.0
        if cx > 0.76 or cx < 0.24:
            dx = float(np.clip(cx - 0.58, -0.25, 0.30))
        res = self._move_base_safe_xy(dx, dy)
        return bool(res.get("ok"))

    def _solve_base_shifted_ik(
        self,
        chains_4x4: Sequence[Sequence[np.ndarray]],
        max_attempts: int = 3,
        current_best_posture: Optional[float] = None,
    ) -> Optional[Tuple[int, Tuple[float, float]]]:
        """Whole-body SE(2) base + arm co-IK: rank feasible local base shifts by posture quality."""
        if (not self.embodiment.mobile_base) or (not chains_4x4):
            return None
        shifts: Tuple[Tuple[float, float], ...] = (
            (-0.18, 0.0),
            (-0.26, 0.0),
            (0.16, 0.0),
            (0.0, 0.18),
            (0.0, -0.18),
            (-0.16, 0.20),
            (-0.16, -0.20),
            (0.26, 0.0),
            (0.16, 0.20),
            (0.16, -0.20),
            (0.0, 0.32),
            (0.0, -0.32),
        )
        base_chains = [
            [np.asarray(T, dtype=np.float64).reshape(4, 4).copy() for T in ch]
            for ch in list(chains_4x4)[:4]
        ]
        batch_chains: List[list] = []
        meta: List[Tuple[float, float, int]] = []
        front_x = self._front_obstacle_x()
        min_standoff = float(self.embodiment.base_exclusion_radius_m) + (
            0.08 if current_best_posture is None else 0.15
        )
        for dx, dy in shifts:
            dx_eff = float(dx)
            if dx_eff > 0.03 and front_x is not None:
                dx_eff = min(dx_eff, max(0.0, float(front_x) - min_standoff))
                if dx_eff < 0.03:
                    continue
            for c_idx, ch in enumerate(base_chains):
                shifted_ch = []
                for T_src in ch:
                    T_s = T_src.copy()
                    T_s[0, 3] -= dx_eff
                    T_s[1, 3] -= float(dy)
                    shifted_ch.append(T_s.tolist())
                batch_chains.append(shifted_ch)
                meta.append((dx_eff, float(dy), c_idx))
        if not batch_chains:
            return None
        ik_resp = self.port.ik_check(batch_chains)
        res_list = (ik_resp or {}).get("results") if isinstance(ik_resp, dict) else None
        if not isinstance(res_list, list) or len(res_list) != len(meta):
            return None
        best_by_shift: Dict[Tuple[float, float], Tuple[float, float, int]] = {}
        for (dx, dy, c_idx), ch_res in zip(meta, res_list):
            if not (ch_res and all(bool(p.get("reachable")) for p in ch_res)):
                continue
            has_p = any("posture_cost" in p for p in ch_res)
            max_pc = max(float(p.get("posture_cost", 0.0)) for p in ch_res) if has_p else 0.0
            min_jm = min(float(p.get("joint_margin", 0.0)) for p in ch_res)
            if current_best_posture is not None and has_p and max_pc > float(current_best_posture) - 0.05:
                continue
            rank_score = max_pc - 0.40 * min_jm + 0.15 * math.hypot(dx, dy)
            key = (round(dx, 3), round(dy, 3))
            if key not in best_by_shift or rank_score < best_by_shift[key][0]:
                best_by_shift[key] = (rank_score, max_pc, c_idx)
        feasible = sorted(
            ((score, key[0], key[1], c_idx) for key, (score, _pc, c_idx) in best_by_shift.items()),
            key=lambda item: item[0],
        )
        for _score, dx, dy, c_idx in feasible[:max_attempts]:
            mv = self.move_base_local(dx, dy, 0.0)
            if float(mv.get("moved_m", 0.0)) >= 0.03:
                return c_idx, (dx, dy)
        return None

    @staticmethod
    def _ik_chain_needs_unwind(ch_res: Optional[Sequence[dict]]) -> bool:
        return bool(ch_res and any(bool(p.get("needs_unwind")) for p in ch_res if isinstance(p, dict)))

    def _is_arm_knotted(self, prop: Optional[dict] = None) -> Tuple[bool, str]:
        """Detect joint-limit self-lock / elbow flip using live joint encoders and limits."""
        if not self._joint_limits:
            return False, "no_limits"
        try:
            joints = (prop if prop is not None else self.port.proprioception()).get("joints") or {}
        except Exception:
            return False, "no_prop"
        skip_tokens = ("finger", "gripper", "torso", "mobilebase")
        arm_keys = [
            k for k in joints
            if k in self._joint_limits and not any(tok in k.lower() for tok in skip_tokens)
        ]
        if self._arm_names and self.active_arm:
            pref = f"{str(self.active_arm).lower()}_"
            active_keys = [k for k in arm_keys if k.lower().startswith(pref)]
            if active_keys:
                arm_keys = active_keys
        if len(arm_keys) < 4:
            return False, "few_joints"
        margins: List[float] = []
        devs: List[float] = []
        near_limit = 0
        for k in arm_keys:
            q = float(joints[k])
            lo, hi = self._joint_limits[k]
            span = max(hi - lo, 1e-6)
            m = min((q - lo) / span, (hi - q) / span)
            margins.append(m)
            at_home = False
            if k in self._initial_joints:
                d_init = abs(q - float(self._initial_joints[k]))
                devs.append(d_init)
                if d_init < 0.25:
                    at_home = True
            if m < 0.05 and not at_home:
                near_limit += 1
        mean_dev = float(np.mean(devs)) if devs else 0.0
        has_init = len(devs) > 0
        if near_limit >= 2 and mean_dev >= 0.95:
            return True, f"near_limit={near_limit},dev={mean_dev:.2f}rad"
        if near_limit >= 3 and ((not has_init) or mean_dev >= 0.60):
            return True, f"near_limit={near_limit},dev={mean_dev:.2f}rad"
        return False, "ok"

    def unwind_arm(self, *, allow_base_backoff: bool = True) -> bool:
        """Retract an empty knotted arm to neutral center-front pose so nullspace control unwinds joints."""
        if (
            self.held_id is not None
            or not self.embodiment.orientation_controllable
            or self._home_tcp is None
        ):
            return False
        T_now = self.port.tcp_pose()
        if (
            float(np.linalg.norm(T_now[:3, 3] - self._home_tcp[:3, 3])) < 0.08
            and not self._is_arm_knotted()[0]
        ):
            return True
        self.port.set_gripper("open")
        if (
            allow_base_backoff
            and self.embodiment.mobile_base
            and (float(T_now[0, 3]) < 0.30 or float(T_now[0, 3]) > 0.70 or abs(float(T_now[1, 3])) > 0.38)
        ):
            self.move_base_local(-0.14, 0.0, 0.0)
            T_now = self.port.tcp_pose()
        T_mid = np.eye(4, dtype=np.float64)
        T_mid[:3, :3] = self._default_down_rotation()
        z_hi_mid = min(float(self._home_tcp[2, 3]) + 0.06, float(self.embodiment.z_ceiling_m) - 0.06)
        z_mid = float(
            np.clip(
                max(float(T_now[2, 3]) + 0.08, float(self._home_tcp[2, 3])),
                float(self.ws_z_range[0]) + 0.14,
                max(float(self.ws_z_range[0]) + 0.14, z_hi_mid),
            )
        )
        if self._arm_names and self.active_arm:
            sh_y = abs(float(getattr(self.embodiment, "arm_shoulder_y_m", 0.0) or 0.0))
            side_mag = min(max(sh_y, 0.18), 0.28)
            y_side = side_mag if str(self.active_arm).lower() == "left" else -side_mag
            x_mid = max(0.42, float(T_now[0, 3]) + 0.12) if float(T_now[0, 3]) < 0.28 else max(0.42, float(self._home_tcp[0, 3]))
            T_mid[:3, 3] = [x_mid, y_side, z_mid]
        elif float(T_now[0, 3]) < 0.28:
            y_clear = 0.22 if float(T_now[1, 3]) >= 0.0 else -0.22
            T_mid[:3, 3] = [max(0.42, float(T_now[0, 3]) + 0.16), y_clear, z_mid]
        else:
            T_mid[:3, 3] = [0.42, 0.0, z_mid]
        self.port.move_tcp_6dof(T_mid, tol_pos=0.035, tol_rot_rad=0.28, step_m=0.08, max_steps_per_wp=16)
        self.port.move_tcp_6dof(self._home_tcp, tol_pos=0.03, tol_rot_rad=0.22, step_m=0.08, max_steps_per_wp=18)
        for s_i in range(6):
            self.port.step()
            if (s_i + 1) % 2 == 0 and not self._is_arm_knotted()[0]:
                break
        return not self._is_arm_knotted()[0]

    @staticmethod
    def _surrounding_rim_z(xy: np.ndarray, ref_z: float, bg_pts: Optional[np.ndarray]) -> Optional[float]:
        """Estimate the height of a surrounding basin/container rim from background scene points."""
        if bg_pts is None or bg_pts.shape[0] < 15:
            return None
        d_xy = np.linalg.norm(bg_pts[:, :2] - np.asarray(xy, dtype=np.float64)[:2], axis=1)
        in_ring = (
            (d_xy >= 0.12)
            & (d_xy <= 0.45)
            & (bg_pts[:, 2] >= float(ref_z) - 0.05)
            & (bg_pts[:, 2] <= float(ref_z) + 0.35)
        )
        ring_pts = bg_pts[in_ring]
        if ring_pts.shape[0] < 15:
            return None
        return float(np.percentile(ring_pts[:, 2], 92))

    @staticmethod
    def _is_in_container_cavity(obj: TrackedObj, bg_pts: Optional[np.ndarray]) -> bool:
        """Return True when ``obj`` is surrounded >=180deg by higher container walls in ``bg_pts``."""
        if bg_pts is None or bg_pts.shape[0] < 16:
            return False
        pts = np.asarray(bg_pts, dtype=np.float64).reshape(-1, 3)
        c_xy = np.asarray(obj.center[:2], dtype=np.float64)
        r_lo = max(0.025, 0.5 * float(max(obj.size[0], obj.size[1])) + 0.005)
        rel_xy = pts[:, :2] - c_xy
        d_xy = np.linalg.norm(rel_xy, axis=1)
        wall = pts[
            (d_xy >= r_lo)
            & (d_xy <= 0.18)
            & (pts[:, 2] >= float(obj.top_z) + 0.020)
            & (pts[:, 2] <= float(obj.top_z) + 0.25)
        ]
        if wall.shape[0] < 12:
            return False
        angles = np.arctan2(wall[:, 1] - c_xy[1], wall[:, 0] - c_xy[0])
        edges = np.linspace(-math.pi, math.pi, 9)
        occupied_sectors = 0
        for s_idx in range(8):
            cnt = int(np.count_nonzero((angles >= edges[s_idx]) & (angles < edges[s_idx + 1])))
            if cnt >= 3:
                occupied_sectors += 1
        return occupied_sectors >= 4

    # ------------------------------------------------------------------ 6-DoF skills
    def _extract_cgn_seed_cloud(
        self,
        obj: TrackedObj,
        obj_pts: np.ndarray,
        support_z: Optional[float],
    ) -> Optional[np.ndarray]:
        """For small parts (<18cm), seed CGN across the surrounding foreground parent object."""
        src_scene = (
            self.pri_scene_pts_base
            if (self.pri_scene_pts_base is not None and len(self.pri_scene_pts_base) >= 200)
            else self.scene_pts_base
        )
        if obj_pts is None or len(obj_pts) == 0 or src_scene is None or len(src_scene) == 0:
            return None
        if float(np.max(obj.size)) >= 0.18:
            return None
        z_floor = (float(support_z) + 0.012) if support_z is not None else (float(obj.bottom_z) - 0.05)
        scene = np.asarray(src_scene, dtype=np.float64).reshape(-1, 3)
        c_xy = np.asarray(obj.center[:2], dtype=np.float64)
        near = scene[
            (np.linalg.norm(scene[:, :2] - c_xy[None, :], axis=1) <= 0.24)
            & (scene[:, 2] >= z_floor)
            & (scene[:, 2] <= float(obj.top_z) + 0.12)
        ]
        try:
            T_cur = self.port.tcp_pose()
            near = self._filter_all_arms(near, T_cur, holding=False)
        except Exception:
            pass
        parts: List[np.ndarray] = [near] if len(near) > 0 else []
        using_pri_single_view = bool(self.pri_scene_pts_base is not None and len(self.pri_scene_pts_base) >= 200)
        if not (using_pri_single_view and len(near) >= 150):
            o_lo = np.asarray(obj.center, dtype=np.float64) - 0.5 * np.asarray(obj.size, dtype=np.float64) - 0.03
            o_hi = np.asarray(obj.center, dtype=np.float64) + 0.5 * np.asarray(obj.size, dtype=np.float64) + 0.03
            for other in self.objects.values():
                if other.id == obj.id or other.pts_base is None or len(other.pts_base) == 0:
                    continue
                p_lo = np.asarray(other.center, dtype=np.float64) - 0.5 * np.asarray(other.size, dtype=np.float64)
                p_hi = np.asarray(other.center, dtype=np.float64) + 0.5 * np.asarray(other.size, dtype=np.float64)
                if np.all(o_lo <= p_hi) and np.all(p_lo <= o_hi):
                    parts.append(np.asarray(other.pts_base, dtype=np.float64).reshape(-1, 3))
        if not parts:
            return None
        merged = np.vstack(parts)
        if merged.shape[0] < 150:
            return None
        obj_span = float(np.max(np.ptp(obj_pts[:, :2], axis=0)))
        m_span = float(np.max(np.ptp(merged[:, :2], axis=0)))
        if m_span <= obj_span * 1.10:
            return None
        obj_arr = np.asarray(obj_pts, dtype=np.float64).reshape(-1, 3)
        if obj_arr.shape[0] > 1000:
            obj_arr = obj_arr[np.linspace(0, obj_arr.shape[0] - 1, 1000, dtype=int)]
        rem = 4000 - obj_arr.shape[0]
        if merged.shape[0] > rem:
            merged = merged[np.linspace(0, merged.shape[0] - 1, rem, dtype=int)]
        return np.vstack([obj_arr, merged])

    def _plan_with_relax(
        self,
        candidates: List[GraspCandidate],
        bg_for_col: np.ndarray,
        *,
        R_ref: np.ndarray,
        R_locked: Optional[np.ndarray],
        floor_clamp_z: float,
        support_z: Optional[float],
        eff_lift_m: float,
        eff_rel_lift_m: float,
        eff_ik_retry_lift_m: float,
        max_plans: int,
        target_center: np.ndarray,
        prefer_geometric: bool,
        max_cgn_tilt_deg: Optional[float],
        eval_symmetric_roll: bool,
        shoulder_xy: Tuple[float, float],
    ) -> Tuple[List[GraspPlan], dict]:
        """Run plan_6dof_grasps strictly, then retry once with relaxed clearance/backoff if empty."""
        if not candidates:
            return [], {}
        plans, stats = plan_6dof_grasps(
            candidates,
            bg_for_col,
            R_ref=R_ref,
            R_locked=R_locked,
            floor_clamp_z=floor_clamp_z,
            support_z=support_z,
            ik_check_fn=self.port.ik_check,
            lift_m=eff_lift_m,
            ik_retry_lift_m=eff_ik_retry_lift_m,
            max_plans=max_plans,
            target_center=target_center,
            embodiment=self.embodiment,
            diverse_top_k=True,
            prefer_geometric=prefer_geometric,
            max_cgn_tilt_deg=max_cgn_tilt_deg,
            eval_symmetric_roll=eval_symmetric_roll,
            shoulder_xy=shoulder_xy,
        )
        if not plans:
            plans, rel_stats = plan_6dof_grasps(
                candidates,
                bg_for_col,
                R_ref=R_ref,
                R_locked=R_locked,
                floor_clamp_z=floor_clamp_z,
                support_z=support_z,
                ik_check_fn=self.port.ik_check,
                pre_backoff_m=0.06,
                lift_m=eff_rel_lift_m,
                ik_retry_backoff_m=0.04,
                ik_retry_lift_m=eff_ik_retry_lift_m,
                max_tol_pts=8,
                max_plans=max_plans,
                target_center=target_center,
                embodiment=self.embodiment,
                diverse_top_k=True,
                prefer_geometric=prefer_geometric,
                max_cgn_tilt_deg=max_cgn_tilt_deg,
                eval_symmetric_roll=eval_symmetric_roll,
                shoulder_xy=shoulder_xy,
            )
            stats = {**rel_stats, "relaxed_collision_retry": True}
        return plans, stats

    def _propose_pca_fallback_grasps(
        self,
        obj: TrackedObj,
        obj_pts: Optional[np.ndarray],
        bg_for_col: Optional[np.ndarray],
    ) -> Tuple[List[GraspCandidate], Optional[str], np.ndarray]:
        """Generate 3D PCA-driven side (upright) or oblique top-down (horizontal/flat) fallback grasps."""
        if not self.embodiment.orientation_controllable:
            return [], None, np.asarray(obj.center, dtype=np.float64)
        c_xy = np.asarray(obj.center[:2], dtype=np.float64)
        sh_y_off = float(getattr(self.embodiment, "arm_shoulder_y_m", 0.0) or 0.0)
        sh_y = (
            sh_y_off if self.active_arm == "left" else (-sh_y_off if self.active_arm == "right" else 0.0)
        ) if self._arm_names else 0.0
        rel_xy = c_xy - np.array([0.0, sh_y], dtype=np.float64)
        c_norm = float(np.linalg.norm(rel_xy))
        dir_in = rel_xy / max(c_norm, 1e-6) if c_norm >= 1e-4 else np.array([1.0, 0.0], dtype=np.float64)
        perp_xy = np.array([-dir_in[1], dir_in[0]], dtype=np.float64)
        h_span = float(obj.top_z) - float(obj.bottom_z)
        xy_max = max(float(obj.size[0]), float(obj.size[1]))

        v_major_3d: Optional[np.ndarray] = None
        if obj_pts is not None and obj_pts.shape[0] >= 6:
            pts_3d = np.asarray(obj_pts, dtype=np.float64).reshape(-1, 3)
            c3 = pts_3d - np.mean(pts_3d, axis=0, keepdims=True)
            cov3 = (c3.T @ c3) / float(max(1, pts_3d.shape[0]))
            _evals, _evecs = np.linalg.eigh(cov3)
            v_major_3d = _evecs[:, 2]
            proj_perp = (pts_3d[:, :2] - c_xy) @ perp_xy
            w_perp = float(np.percentile(proj_perp, 95) - np.percentile(proj_perp, 5))
        elif obj_pts is not None and obj_pts.shape[0] >= 4:
            proj_perp = (obj_pts[:, :2] - c_xy) @ perp_xy
            w_perp = float(np.percentile(proj_perp, 95) - np.percentile(proj_perp, 5))
        else:
            w_perp = float(min(obj.size[0], obj.size[1]))

        is_upright = bool(
            (v_major_3d is not None and abs(float(v_major_3d[2])) > 0.70 and h_span >= 0.05)
            or (h_span > xy_max * 1.15 and h_span >= 0.05)
        )
        if is_upright and w_perp <= float(self.embodiment.max_width_m):
            finger_len = max(0.02, float(self.embodiment.finger_z_max_m - self.embodiment.finger_z_min_m))
            depth_in = float(min(0.42 * w_perp, 0.45 * finger_len))
            if h_span > 0.04:
                z_min_s = float(obj.bottom_z) + 0.015
                z_max_s = float(obj.top_z) - 0.015
                raw_zs = [
                    float(np.clip(float(obj.bottom_z) + frac * h_span, z_min_s, z_max_s))
                    for frac in (0.35, 0.50, 0.65)
                ]
                side_zs: List[float] = []
                for zv in raw_zs:
                    if not any(abs(zv - prev) < 0.010 for prev in side_zs):
                        side_zs.append(zv)
            else:
                side_zs = [float(obj.center[2])]
            p_mid = np.array(
                [
                    float(obj.center[0]) + depth_in * float(dir_in[0]),
                    float(obj.center[1]) + depth_in * float(dir_in[1]),
                    float(side_zs[len(side_zs) // 2]),
                ],
                dtype=np.float64,
            )
            w_cand = float(np.clip(w_perp + 0.01, 0.015, float(self.embodiment.max_width_m)))
            side_cands: List[GraspCandidate] = []
            vertical_axis = np.array([0.0, 0.0, 1.0], dtype=np.float64)
            pitch_scores = {85.0: 0.60, 72.0: 0.56, 60.0: 0.52}
            for az_deg in (0.0, -25.0, 25.0):
                arad = math.radians(az_deg)
                ca, sa = math.cos(arad), math.sin(arad)
                dir_az = np.array(
                    [ca * dir_in[0] - sa * dir_in[1], sa * dir_in[0] + ca * dir_in[1]],
                    dtype=np.float64,
                )
                for pitch_deg in (85.0, 72.0, 60.0):
                    rad_p = math.radians(pitch_deg)
                    app_s = np.array(
                        [math.sin(rad_p) * dir_az[0], math.sin(rad_p) * dir_az[1], -math.cos(rad_p)],
                        dtype=np.float64,
                    )
                    cand_score = pitch_scores[pitch_deg] - (0.02 if az_deg != 0.0 else 0.0)
                    frames_s = _make_handle_tool_frames(app_s, vertical_axis, self.embodiment.R_hand_to_tool)
                    for z_s in side_zs:
                        p_side = np.array([float(p_mid[0]), float(p_mid[1]), float(z_s)], dtype=np.float64)
                        for R_cand in frames_s:
                            T_cand = np.eye(4, dtype=np.float64)
                            T_cand[:3, :3] = R_cand
                            T_cand[:3, 3] = p_side
                            side_cands.append(
                                GraspCandidate(
                                    T_base_tcp=T_cand,
                                    score=cand_score,
                                    width_m=w_cand,
                                    source="geometric_side",
                                )
                            )
            return side_cands, "side", p_mid

        # Non-upright / horizontal bar / flat object: align jaws perpendicular to 3D PCA major axis
        # with oblique top-down approach biased away from adjacent obstacles.
        if v_major_3d is not None and float(np.linalg.norm(v_major_3d[:2])) >= 0.25:
            axis_3d = v_major_3d / max(float(np.linalg.norm(v_major_3d)), 1e-6)
        elif obj.major_axis_xy is not None and float(np.linalg.norm(obj.major_axis_xy)) > 1e-4:
            maj = np.asarray(obj.major_axis_xy, dtype=np.float64).reshape(2)
            maj = maj / max(float(np.linalg.norm(maj)), 1e-6)
            axis_3d = np.array([float(maj[0]), float(maj[1]), 0.0], dtype=np.float64)
        else:
            axis_3d = np.array([float(perp_xy[0]), float(perp_xy[1]), 0.0], dtype=np.float64)

        ax_xy = axis_3d[:2]
        ax_xy_n = float(np.linalg.norm(ax_xy))
        if ax_xy_n >= 1e-4:
            cross_xy = np.array([-ax_xy[1] / ax_xy_n, ax_xy[0] / ax_xy_n], dtype=np.float64)
        else:
            cross_xy = perp_xy
        if obj_pts is not None and obj_pts.shape[0] >= 4:
            proj_cross = (obj_pts[:, :2] - c_xy) @ cross_xy
            w_cross = float(np.percentile(proj_cross, 95) - np.percentile(proj_cross, 5))
        else:
            w_cross = float(min(obj.size[0], obj.size[1]))

        if w_cross > float(self.embodiment.max_width_m):
            return [], None, np.asarray(obj.center, dtype=np.float64)

        base_dirs: List[np.ndarray] = [dir_in]
        if bg_for_col is not None and bg_for_col.shape[0] >= 6:
            d_near = np.linalg.norm(bg_for_col[:, :2] - c_xy[None, :], axis=1)
            near_bg = bg_for_col[d_near <= 0.18]
            if near_bg.shape[0] >= 6:
                bg_c = np.median(near_bg[:, :2], axis=0)
                away = c_xy - bg_c
                away_n = float(np.linalg.norm(away))
                if away_n > 0.02:
                    dir_clear_in = -away / away_n
                    if float(np.dot(dir_clear_in, dir_in)) < 0.90:
                        base_dirs.append(dir_clear_in)

        z_bar = max(float(obj.center[2]), float(obj.bottom_z) + 0.010)
        p_bar = np.array([float(obj.center[0]), float(obj.center[1]), z_bar], dtype=np.float64)
        w_cand = float(np.clip(w_cross + 0.01, 0.015, float(self.embodiment.max_width_m)))
        tilt_cands: List[GraspCandidate] = []
        for d0 in base_dirs:
            is_clear_dir = d0 is not dir_in
            for az_deg in (-20.0, 0.0, 20.0):
                arad = math.radians(az_deg)
                ca, sa = math.cos(arad), math.sin(arad)
                dir_az = np.array(
                    [ca * d0[0] - sa * d0[1], sa * d0[0] + ca * d0[1]],
                    dtype=np.float64,
                )
                for pitch_deg in (20.0, 35.0, 50.0):
                    rad_p = math.radians(pitch_deg)
                    app_s = np.array(
                        [math.sin(rad_p) * dir_az[0], math.sin(rad_p) * dir_az[1], -math.cos(rad_p)],
                        dtype=np.float64,
                    )
                    frames_t = _make_handle_tool_frames(app_s, axis_3d, self.embodiment.R_hand_to_tool)
                    sc_t = 0.54 + (0.02 if is_clear_dir else 0.0) - (0.01 if az_deg != 0.0 else 0.0)
                    for R_cand in frames_t:
                        T_cand = np.eye(4, dtype=np.float64)
                        T_cand[:3, :3] = R_cand
                        T_cand[:3, 3] = p_bar
                        tilt_cands.append(
                            GraspCandidate(
                                T_base_tcp=T_cand,
                                score=sc_t,
                                width_m=w_cand,
                                source="geometric_tilted",
                            )
                        )
        if not tilt_cands:
            return [], None, np.asarray(obj.center, dtype=np.float64)
        return tilt_cands, "tilted", p_bar

    def pick(
        self,
        target_id: int,
        _allow_base_ik: bool = True,
        arm: Optional[str] = None,
        lift: bool = True,
    ) -> dict:
        if target_id not in self.objects:
            return {"ok": False, "skill": "pick", "message": f"unknown target id {target_id}"}
        obj = self.objects[target_id]
        occ_err = self._check_arm_available_for_empty_hand(obj.center, arm=arm, skill="pick", allow_auto_switch=True)
        if occ_err is not None:
            return occ_err
        self._maybe_shift_base_for_target(obj)
        obj_pts = self._augment_with_wrist_view(obj)
        obj_pts_cv = _world_to_opencv(obj_pts, self.T_base_cam_cv)
        bg_pts = extract_background_cloud(self.scene_pts_base, obj_pts, exclude_radius_m=0.015)

        support_z = estimate_local_support_z(bg_pts, obj.center, obj.size, obj.bottom_z)
        ref_floor = float(support_z) if support_z is not None else float(obj.bottom_z)
        eff_h = float(obj.top_z) - ref_floor
        # Analytic support-plane separation: strip flat support pixels from 3D obstacle cloud for ALL object heights
        # and let plan_6dof_grasps enforce exact gripper-corner clearance against support_z.
        if support_z is not None and bg_pts.shape[0] > 0:
            bg_for_col = bg_pts[bg_pts[:, 2] > float(support_z) + 0.010]
        else:
            bg_for_col = bg_pts

        T_cur = self.port.tcp_pose()
        R_cur_tool = _tool_rotation_from_tcp(T_cur[:3, :3], self.embodiment.R_hand_to_tool)
        R_locked_pick = R_cur_tool if not self.embodiment.orientation_controllable else None
        R_pick_ref = (
            R_cur_tool
            if not self.embodiment.orientation_controllable
            else level_approach_rotation(R_cur_tool, max_tilt_deg=30.0)
        )

        using_pri_cgn = bool(self.pri_scene_pts_cv is not None and self.pri_scene_pts_cv.shape[0] >= 200)
        cgn_scene_cv = self.pri_scene_pts_cv if using_pri_cgn else self.scene_pts_cv
        obj_pts_cgn = (
            obj.pts_base
            if (using_pri_cgn and obj.pts_base is not None and len(obj.pts_base) >= 15)
            else obj_pts
        )
        obj_pts_cgn_cv = _world_to_opencv(obj_pts_cgn, self.T_base_cam_cv)
        seed_pts_base = self._extract_cgn_seed_cloud(obj, obj_pts_cgn, support_z)
        seed_pts_cv = _world_to_opencv(seed_pts_base, self.T_base_cam_cv) if seed_pts_base is not None else None
        if bool(getattr(self.embodiment, "use_cgn", True)) and self.graspnet is not None:
            cgn_cands = self.graspnet.propose(
                cgn_scene_cv, obj_pts_cgn_cv, self.T_base_cam_cv, seed_pts_cam=seed_pts_cv
            )
        else:
            cgn_cands = []
        cgn_seed_n = int(len(seed_pts_base)) if seed_pts_base is not None else 0
        cgn_scene_n = int(len(cgn_scene_cv))
        geo_cands = propose_geometric_grasps(
            obj_pts, support_z=support_z, embodiment=self.embodiment, R_locked=R_locked_pick
        )
        # Sidecar already thresholds at 0.05 and sorts descending; keep full CGN list.
        cgn_use = list(cgn_cands)
        raw_cands = list(cgn_use) + list(geo_cands)
        side_cands: List[GraspCandidate] = []

        sh_y_off_pick = float(getattr(self.embodiment, "arm_shoulder_y_m", 0.0) or 0.0)
        pick_shoulder_xy = (
            (0.0, sh_y_off_pick if self.active_arm == "left" else (-sh_y_off_pick if self.active_arm == "right" else 0.0))
            if self._arm_names
            else (0.0, 0.0)
        )
        eff_max_plans = 6 if self.vlm_grasp_fn is not None else 3

        low_res = bool(self.last_rgb is not None and max(self.last_rgb.shape[:2]) <= 256)
        in_cavity = self._is_in_container_cavity(obj, bg_pts)
        # Keep CGN and upright geometric proposals together in a balanced hybrid pool;
        # only trigger PCA side/tilted fallback when hybrid yields zero feasible plans.
        prefer_geo = bool(obj.is_hollow or ((low_res or in_cavity) and len(geo_cands) > 0 and not self.embodiment.orientation_controllable))
        cgn_tilt_cap = 88.0 if self.embodiment.orientation_controllable else None
        floor_clamp = ref_floor + 0.004
        eff_lift_m = 0.12 if lift else 0.02
        eff_rel_lift_m = 0.10 if lift else 0.02
        eff_ik_retry_lift_m = 0.04 if lift else 0.01
        plans: List[GraspPlan] = []
        stats: dict = {}
        hybrid_pool = list(cgn_use) + list(geo_cands)
        if hybrid_pool:
            plans, stats = self._plan_with_relax(
                hybrid_pool,
                bg_for_col,
                R_ref=R_pick_ref,
                R_locked=R_locked_pick,
                floor_clamp_z=floor_clamp,
                support_z=support_z,
                eff_lift_m=eff_lift_m,
                eff_rel_lift_m=eff_rel_lift_m,
                eff_ik_retry_lift_m=eff_ik_retry_lift_m,
                max_plans=eff_max_plans,
                target_center=obj.center,
                prefer_geometric=prefer_geo,
                max_cgn_tilt_deg=cgn_tilt_cap,
                eval_symmetric_roll=bool(self.embodiment.orientation_controllable),
                shoulder_xy=pick_shoulder_xy,
            )
            stats["cgn_raw"] = len(cgn_cands)
            stats["geo_raw"] = len(geo_cands)
            stats["in_cavity"] = bool(in_cavity)
            stats["hybrid"] = True

        # Strict 3D PCA side/tilted fallback ONLY when hybrid (CGN + upright geo) has zero feasible plans.
        if not plans and self.embodiment.orientation_controllable:
            pca_cands, pca_mode, pca_center = self._propose_pca_fallback_grasps(obj, obj_pts, bg_for_col)
            side_cands = list(pca_cands)
            if pca_cands:
                is_side_mode = pca_mode == "side"
                plans, pca_stats = plan_6dof_grasps(
                    pca_cands,
                    bg_for_col,
                    R_ref=pca_cands[0].T_base_tcp[:3, :3].copy(),
                    R_locked=R_locked_pick,
                    floor_clamp_z=floor_clamp,
                    ik_check_fn=self.port.ik_check,
                    pre_backoff_m=0.09 if is_side_mode else 0.07,
                    lift_m=(0.03 if lift else 0.01) if is_side_mode else (0.06 if lift else 0.02),
                    ik_retry_backoff_m=0.06 if is_side_mode else 0.04,
                    ik_retry_lift_m=(0.02 if lift else 0.01) if is_side_mode else (0.04 if lift else 0.01),
                    max_tol_pts=10,
                    max_plans=eff_max_plans,
                    target_center=pca_center,
                    embodiment=self.embodiment,
                    diverse_top_k=True,
                    prefer_geometric=True,
                    max_cgn_tilt_deg=95.0 if is_side_mode else 75.0,
                    eval_symmetric_roll=not is_side_mode,
                    shoulder_xy=pick_shoulder_xy,
                )
                stats = {
                    **pca_stats,
                    "cgn_raw": len(cgn_cands),
                    "geo_raw": len(geo_cands),
                    "side_raw" if is_side_mode else "tilt_raw": len(pca_cands),
                    "side_grasp_fallback" if is_side_mode else "tilted_grasp_fallback": True,
                }
        if not plans:
            if _allow_base_ik and self.embodiment.mobile_base:
                fb_pool = side_cands[:4] if side_cands else (list(geo_cands) + list(cgn_use))[:4]
                ik_chains: List[List[np.ndarray]] = []
                for c in fb_pool:
                    T_g = np.asarray(c.T_base_tcp, dtype=np.float64).reshape(4, 4).copy()
                    T_p = T_g.copy()
                    T_p[:3, 3] = T_g[:3, 3] - 0.08 * T_g[:3, 2]
                    ik_chains.append([T_p, T_g])
                if ik_chains and self._solve_base_shifted_ik(ik_chains) is not None:
                    return self.pick(target_id, _allow_base_ik=False, arm=arm, lift=lift)
            diag = (
                f"raw={stats.get('raw', 0)} (cgn={len(cgn_cands)}, geo={len(geo_cands)}), "
                f"cf={stats.get('collision_free', 0)}, ik={stats.get('ik_ok', 0)}"
            )
            return {
                "ok": False,
                "skill": "pick",
                "message": f"no feasible 6-DoF grasps for [{target_id}] {obj.label} ({diag})",
                "stats": stats,
            }

        if _allow_base_ik and self.embodiment.mobile_base and plans:
            lead_meta = plans[0].meta or {}
            lead_pc = float(lead_meta.get("posture_cost", 0.0))
            lead_jm = float(lead_meta.get("joint_margin", 0.0))
            if lead_pc > 0.26 or (0.0 < lead_jm < 0.06):
                ik_chains_p = [[gp.T_pre, gp.T_grasp] for gp in plans[:3]]
                if self._solve_base_shifted_ik(ik_chains_p, current_best_posture=lead_pc if lead_pc > 0.0 else None) is not None:
                    return self.pick(target_id, _allow_base_ik=False, arm=arm, lift=lift)

        if len(plans) >= 2 and self.vlm_grasp_fn is not None:
            plans_orig = list(plans)
            arm_tag = str(self.active_arm or "arm")
            cand_rgb = self._render_grasp_candidates_vis(plans_orig, obj, arm_tag)
            choice: Optional[int] = None
            if cand_rgb is not None:
                try:
                    raw_choice = self.vlm_grasp_fn(
                        cand_rgb, self.task_instruction, obj.label, arm_tag, len(plans_orig)
                    )
                    if raw_choice is not None and 1 <= int(raw_choice) <= len(plans_orig):
                        choice = int(raw_choice)
                except Exception as exc:  # noqa: BLE001
                    print(f"  [route_a] vlm_grasp_fn error: {exc!r}", flush=True)
                    choice = None
            if choice is not None:
                stats["vlm_grasp_choice"] = choice
                stats["vlm_grasp_candidates"] = len(plans_orig)
                plans = [plans_orig[choice - 1]] + [p for i, p in enumerate(plans_orig) if i != choice - 1][:2]
            else:
                plans = plans_orig[:3]
        else:
            plans = list(plans[:3])
        stats["cgn_seed_pts"] = cgn_seed_n
        stats["cgn_scene_pts"] = cgn_scene_n

        transit_obs = self._filter_all_arms(bg_pts, T_cur, holding=False)

        is_hollow_obj = bool(obj.is_hollow)
        obj_xy_rad = 0.5 * float(max(obj.size[0], obj.size[1]))
        max_off_xy = max(0.015, obj_xy_rad + 0.010)
        attempts_log: List[dict] = []
        unreachable_attempts = 0
        unwound_once = False
        for idx, gp in enumerate(plans, start=1):
            is_side_grasp = float(gp.T_grasp[2, 2]) > -0.50
            if (not unwound_once) and (self._is_arm_knotted()[0] or bool(gp.meta.get("needs_unwind"))):
                self.unwind_arm(allow_base_backoff=False)
                unwound_once = True
                self._maybe_shift_base_for_target(obj)
            self.port.set_gripper("open")
            self.port.move_tcp_collision_free(
                gp.T_pre, transit_obs, prefer_high_transit=not is_side_grasp,
                z_ceiling_m=self.embodiment.z_ceiling_m, step_m=0.11, tol_pos=0.018,
            )
            is_cgn_plan = str((gp.meta or {}).get("source", "")) == "cgn"
            if is_cgn_plan:
                # Trust CGN's local 6-DoF contact pose instead of shifting toward unsegmented wrist depth median.
                T_grasp_exec, updated_cxy, eih_mm = gp.T_grasp.copy(), None, 0.0
            else:
                T_grasp_exec, updated_cxy, eih_mm = self._refine_grasp_with_wrist(
                    gp.T_grasp, obj, is_hollow_obj, support_z, bg_pts=bg_for_col
                )
            is_flat_top = float(T_grasp_exec[2, 2]) < -0.70 and eff_h < 0.038
            pinch_off_pick = float(self.embodiment.pinch_center_z_m)
            if is_flat_top and (not is_cgn_plan):
                if abs(pinch_off_pick) > 1e-6:
                    tip_below = max(0.0, float(self.embodiment.finger_z_max_m) * float(-T_grasp_exec[2, 2]))
                    z_lo = ref_floor + max(0.004, tip_below + 0.002)
                    pinch_cap = min(float(obj.top_z) - 0.005, ref_floor + 0.009)
                    z_cap = max(z_lo, pinch_cap - pinch_off_pick * float(T_grasp_exec[2, 2]))
                else:
                    z_lo = ref_floor + 0.004
                    z_cap = max(z_lo, min(float(obj.top_z) - 0.005, ref_floor + 0.009))
                T_grasp_exec[2, 3] = max(z_lo, min(float(T_grasp_exec[2, 3]), z_cap))
                desc_tol_p, desc_tol_r, desc_step = 0.004, 0.08, 0.035
            elif is_side_grasp:
                desc_tol_p, desc_tol_r, desc_step = 0.008, 0.10, 0.025
            else:
                desc_tol_p, desc_tol_r, desc_step = 0.005, 0.09, 0.040
            self.port.move_tcp_6dof(
                T_grasp_exec, tol_pos=desc_tol_p, tol_rot_rad=desc_tol_r, step_m=desc_step, max_steps_per_wp=22
            )
            p_pre_close = self.port.tcp_pose()[:3, 3]
            xy_err = float(np.linalg.norm(p_pre_close[:2] - T_grasp_exec[:2, 3]))
            z_err = abs(float(p_pre_close[2] - T_grasp_exec[2, 3]))
            max_xy = max(0.045, 0.5 * obj_xy_rad + 0.025)
            max_z = 0.055
            if xy_err > max_xy or z_err > max_z:
                unreachable_attempts += 1
                vis_ab = self._save_grasp_pose_vis(
                    T_grasp_exec,
                    gp.T_grasp,
                    gp.T_pre,
                    gp.width_m,
                    obj,
                    attempt_idx=idx,
                    source=str(gp.meta.get("source", "cgn")),
                    score=float(gp.score),
                    eih_mm=float(eih_mm),
                    holding=False,
                    hold_src="aborted_unreachable",
                    aborted=True,
                )
                att_ab = {
                    "attempt": idx,
                    "source": gp.meta.get("source", "cgn"),
                    "score": round(gp.score, 3),
                    "ik_ok": gp.ik_ok,
                    "eih_delta_mm": round(eih_mm, 1),
                    "aborted_unreachable": True,
                    "xy_err_m": round(xy_err, 4),
                    "z_err_m": round(z_err, 4),
                    "holding": False,
                }
                if vis_ab:
                    att_ab["vis_path"] = vis_ab
                attempts_log.append(att_ab)
                self.port.move_tcp_6dof(gp.T_pre, tol_pos=0.022, tol_rot_rad=0.22, step_m=0.10, max_steps_per_wp=16)
                if (not unwound_once) and self._is_arm_knotted()[0]:
                    self.unwind_arm(allow_base_backoff=False)
                    unwound_once = True
                continue
            grip_close = self.port.set_gripper("close", min_hold_gap_m=self.embodiment.min_hold_gap_m)
            if self._use_port_boolean_hold() and (not self.embodiment.orientation_controllable) and (not bool(grip_close.get("holding"))):
                # Linear-arm ideal-attach micro-probe retries (+/-4 cm reach/lift + small yaw nudge).
                for pdx, pdz in ((0.04, 0.0), (-0.04, 0.0), (0.0, -0.03), (0.0, 0.03)):
                    self.port.set_gripper("open")
                    T_pr = T_grasp_exec.copy()
                    T_pr[0, 3] = float(np.clip(T_grasp_exec[0, 3] + pdx, self.ws_x_range[0], self.ws_x_range[1]))
                    T_pr[2, 3] = float(np.clip(T_grasp_exec[2, 3] + pdz, self.ws_z_range[0], self.ws_z_range[1]))
                    self.port.move_tcp_6dof(T_pr, tol_pos=0.015, tol_rot_rad=0.25, step_m=0.05, max_steps_per_wp=10)
                    grip_close = self.port.set_gripper("close", min_hold_gap_m=self.embodiment.min_hold_gap_m)
                    if bool(grip_close.get("holding")):
                        T_grasp_exec = T_pr
                        break
            T_close = self.port.tcp_pose()
            ref_xy = updated_cxy if updated_cxy is not None else obj.center[:2]
            ref_c3 = np.array([ref_xy[0], ref_xy[1], float(obj.center[2])], dtype=np.float64)
            raw_off = T_close[:3, :3].T @ (ref_c3 - T_close[:3, 3])
            off_xy_n = float(np.linalg.norm(raw_off[:2]))
            if off_xy_n > max_off_xy:
                raw_off[:2] *= max_off_xy / off_xy_n
            obj_max_dim = float(np.max(obj.size)) if obj.size is not None else 0.10
            z_lim_off = max(0.10, 0.75 * obj_max_dim)
            raw_off[2] = float(np.clip(raw_off[2], -z_lim_off, z_lim_off))
            cand_off = raw_off.copy()
            cand_pts_tcp: Optional[np.ndarray] = None
            if obj_pts is not None and obj_pts.shape[0] >= 6:
                n_pts_o = obj_pts.shape[0]
                if n_pts_o > 64:
                    sel_idx = np.linspace(0, n_pts_o - 1, 64, dtype=int)
                    pts_sub = np.asarray(obj_pts[sel_idx], dtype=np.float64)
                else:
                    pts_sub = np.asarray(obj_pts, dtype=np.float64)
                cand_pts_tcp = (pts_sub - T_close[:3, 3]) @ T_close[:3, :3]
            if not lift:
                # Cooperative two-arm grasp: stay anchored in place until the partner arm closes.
                prop_lift = self.port.proprioception()
                lift_gap = self._port_finger_gap(prop_lift)
                close_gap = float(grip_close.get("gap_m", 0.0))
                pred_w = float(gp.width_m)
                width_overshoot = bool(pred_w > 0.0 and close_gap > max(pred_w + 0.015, 2.0 * pred_w))
                if self._use_port_boolean_hold():
                    holding, hold_src = self.verify_holding(label=obj.label, use_vlm=False)
                else:
                    holding, hold_src = self.verify_holding(
                        label=obj.label,
                        use_vlm=True,
                        skip_gap_wide=width_overshoot,
                    )
                    if width_overshoot and hold_src != "gap_wide":
                        hold_src = f"{hold_src}_overshoot"
                    # Trust eih_vlm on thin handles (e.g. ~5mm wire handles): only override if jaws closed flush on air.
                    flush_thr = (
                        float(self.embodiment.hold_flush_gap_m)
                        if hold_src.startswith("eih_vlm")
                        else float(self.embodiment.min_hold_gap_m)
                    )
                    if (
                        holding
                        and bool(self.embodiment.width_grasp_check_reliable)
                        and close_gap < flush_thr
                    ):
                        holding = False
                        hold_src = "gap_flush_no_lift"
                actual_lift_d = 0.0
            else:
                has_pick_roof = False
                if transit_obs is not None and transit_obs.shape[0] > 0:
                    d_xy_pk = np.linalg.norm(transit_obs[:, :2] - T_grasp_exec[:2, 3], axis=1)
                    in_z_pk = (transit_obs[:, 2] >= float(T_grasp_exec[2, 3]) + 0.06) & (transit_obs[:, 2] <= float(T_grasp_exec[2, 3]) + 0.40)
                    has_pick_roof = int(np.count_nonzero((d_xy_pk <= 0.14) & in_z_pk)) >= 15
                if is_side_grasp and float(obj.top_z - obj.bottom_z) > 0.06 and has_pick_roof:
                    # Two-stage shelf extraction under a roof/shelf: small clearance lift first, then horizontal retract.
                    T_clear = T_grasp_exec.copy()
                    T_clear[2, 3] = min(float(self.embodiment.z_ceiling_m), float(T_grasp_exec[2, 3]) + 0.025)
                    self.port.move_tcp_6dof(T_clear, tol_pos=0.015, tol_rot_rad=0.18, step_m=0.05, max_steps_per_wp=12)
                    T_lift = T_clear.copy()
                    p_lift = T_clear[:3, 3] - 0.16 * T_grasp_exec[:3, 2]
                    p_lift[2] = float(np.clip(p_lift[2], float(self.ws_z_range[0]) + 0.04, float(self.embodiment.z_ceiling_m)))
                    T_lift[:3, 3] = p_lift
                elif is_side_grasp and float(obj.top_z - obj.bottom_z) > 0.06:
                    # Open-air upright object: lift cleanly straight up without yanking sideways.
                    T_lift = T_grasp_exec.copy()
                    T_lift[2, 3] = min(float(self.embodiment.z_ceiling_m) - 0.02, float(T_grasp_exec[2, 3]) + 0.09)
                else:
                    T_lift = gp.T_lift.copy()
                    T_lift[:2, 3] = T_grasp_exec[:2, 3]
                    rim_z_pick = self._surrounding_rim_z(T_grasp_exec[:2, 3], float(T_grasp_exec[2, 3]), transit_obs)
                    if rim_z_pick is not None and rim_z_pick > float(obj.top_z) + 0.07 and not has_pick_roof:
                        T_lift[2, 3] = min(
                            float(self.embodiment.z_ceiling_m) - 0.03,
                            max(float(T_lift[2, 3]), float(rim_z_pick) + 0.08),
                        )
                    if float(T_lift[2, 3]) > float(T_grasp_exec[2, 3]) + 0.05:
                        T_soft = T_grasp_exec.copy()
                        T_soft[2, 3] = float(T_grasp_exec[2, 3]) + 0.045
                        self.port.move_tcp_6dof(T_soft, tol_pos=0.015, tol_rot_rad=0.18, step_m=0.035, max_steps_per_wp=12)
                # IK-aware lift height step-down so unreachable ceilings never trigger stuck_no_lift false drops.
                dz_req = float(T_lift[2, 3]) - float(T_close[2, 3])
                if dz_req > 0.03 and hasattr(self.port, "ik_check"):
                    z_cap_l = float(self.embodiment.z_ceiling_m) - 0.01
                    lift_dzs: List[float] = []
                    for dz_c in (dz_req, 0.75 * dz_req, 0.50 * dz_req, 0.045):
                        dz_eff = min(float(dz_c), z_cap_l - float(T_close[2, 3]))
                        if dz_eff > 0.025 and all(abs(dz_eff - prev) > 0.008 for prev in lift_dzs):
                            lift_dzs.append(dz_eff)
                    if lift_dzs:
                        lift_cands = []
                        for dz_eff in lift_dzs:
                            Tl = T_lift.copy()
                            Tl[2, 3] = float(T_close[2, 3]) + dz_eff
                            lift_cands.append(Tl)
                        try:
                            ik_l = self.port.ik_check([[tl.tolist()] for tl in lift_cands], stop_on_first_reachable=True)
                            rl_list = (ik_l or {}).get("results") if isinstance(ik_l, dict) else None
                            if isinstance(rl_list, list) and len(rl_list) == len(lift_cands):
                                for Tl, ch in zip(lift_cands, rl_list):
                                    if ch and bool(ch[0].get("reachable")):
                                        T_lift = Tl
                                        break
                        except Exception:
                            pass
                self.port.move_tcp_6dof(T_lift, tol_pos=0.022, tol_rot_rad=0.20, step_m=0.055, max_steps_per_wp=20)
                p_after_lift = self.port.tcp_pose()[:3, 3]
                req_lift_vec = T_lift[:3, 3] - T_close[:3, 3]
                act_lift_vec = p_after_lift - T_close[:3, 3]
                req_lift_norm = float(np.linalg.norm(req_lift_vec))
                lift_proj_m = float(np.dot(act_lift_vec, req_lift_vec) / req_lift_norm) if req_lift_norm > 1e-6 else 0.0
                actual_dz = float(act_lift_vec[2])
                actual_lift_d = float(np.linalg.norm(act_lift_vec))
                if (not has_pick_roof) and float(req_lift_vec[2]) > 0.03:
                    lift_ok = bool(
                        actual_dz >= min(0.035, 0.50 * float(req_lift_vec[2]))
                        and lift_proj_m >= min(0.035, 0.50 * req_lift_norm)
                    )
                else:
                    lift_ok = bool(
                        req_lift_norm <= 0.03 or lift_proj_m >= min(0.035, 0.50 * req_lift_norm)
                    )
                prop_lift = self.port.proprioception()
                lift_gap = self._port_finger_gap(prop_lift)
                holding, hold_src = self.verify_holding(label=obj.label, use_vlm=True)
                if holding and (not lift_ok):
                    holding = False
                    hold_src = "stuck_no_lift"
                    self.port.set_gripper("open")
            vis_p = self._save_grasp_pose_vis(
                T_grasp_exec,
                gp.T_grasp,
                gp.T_pre,
                gp.width_m,
                obj,
                attempt_idx=idx,
                source=str(gp.meta.get("source", "cgn")),
                score=float(gp.score),
                eih_mm=float(eih_mm),
                holding=bool(holding),
                hold_src=str(hold_src),
            )
            att_rec = {
                "attempt": idx,
                "source": gp.meta.get("source", "cgn"),
                "score": round(gp.score, 3),
                "clearance_m": round(gp.clearance_m, 3),
                "ik_ok": gp.ik_ok,
                "eih_delta_mm": round(eih_mm, 1),
                "close_gap_m": grip_close["gap_m"],
                "lift_gap_m": _safe_round(lift_gap, 5),
                "hold_src": hold_src,
                "holding": holding,
            }
            if vis_p:
                att_rec["vis_path"] = vis_p
            attempts_log.append(att_rec)
            if holding:
                self.held_id = target_id
                self.held_label = obj.label
                self.held_status = "holding"
                self.held_size = obj.size.copy()
                self.held_obj_offset_tcp = cand_off
                self.held_pts_tcp = cand_pts_tcp
                axis_tcp, major_xy_tcp, normal_tcp, elong_p, axis_rel = self._compute_held_geometry_in_tcp(obj_pts, T_close)
                self.held_principal_axis_tcp = axis_tcp
                self.held_axis_reliable = bool(axis_rel)
                self.held_major_axis_xy_tcp = major_xy_tcp
                self.held_normal_tcp = normal_tcp
                self.held_elongation = float(elong_p)
                self.held_reoriented = False
                cg_val = grip_close.get("gap_m")
                self.held_close_gap_m = float(cg_val) if cg_val is not None and math.isfinite(float(cg_val)) else None
                self.held_lift_gap_m = float(lift_gap) if math.isfinite(float(lift_gap)) else None
                self.held_grasp_gap_m = self.held_close_gap_m if self.held_close_gap_m is not None else self.held_lift_gap_m
                self._save_arm_held()
                self._invalidated_sticky_ids.add(target_id)
                if target_id in self.objects:
                    self.objects[target_id].sticky_grounded = False
                self._miss_spots.clear()
                return {
                    "ok": True,
                    "skill": "pick",
                    "target_id": target_id,
                    "label": obj.label,
                    "message": (
                        f"picked [{target_id}] {obj.label} on attempt {idx}/{len(plans)} "
                        f"({gp.meta.get('source', 'cgn')}, score={gp.score:.3f}, eih={eih_mm:.1f}mm)"
                    ),
                    "stats": stats,
                    "attempts": attempts_log,
                }
            if idx < len(plans):
                self.port.set_gripper("open")
                self.port.move_tcp_6dof(gp.T_pre, tol_pos=0.020, tol_rot_rad=0.20, step_m=0.10, max_steps_per_wp=16)

        self.port.set_gripper("open")
        self._clear_active_held_state()
        if (
            unreachable_attempts == len(plans)
            and _allow_base_ik
            and self.embodiment.mobile_base
            and (not self._is_arm_knotted()[0])
        ):
            ik_chains_fb = [[gp.T_pre, gp.T_grasp] for gp in plans[:4]]
            if ik_chains_fb and self._solve_base_shifted_ik(ik_chains_fb) is not None:
                return self.pick(target_id, _allow_base_ik=False, arm=arm, lift=lift)
        miss_key = (
            str(self.active_arm or "arm"),
            int(round(float(obj.center[0]) / 0.03)),
            int(round(float(obj.center[1]) / 0.03)),
            int(round(float(obj.center[2]) / 0.03)),
        )
        miss_n = int(self._miss_spots.get(miss_key, 0)) + 1
        self._miss_spots[miss_key] = miss_n
        evict_hint = ""
        if miss_n >= 2:
            self.objects.pop(target_id, None)
            self._invalidated_sticky_ids.add(target_id)
            evict_hint = "; target evicted after repeated misses — call observe/inspect before retrying"
        return {
            "ok": False,
            "skill": "pick",
            "target_id": target_id,
            "message": f"missed [{target_id}] {obj.label} after {len(plans)} 6-DoF attempts{evict_hint}",
            "stats": stats,
            "attempts": attempts_log,
        }

    def place(
        self,
        dest_id: int,
        mode: str = "on",
        _allow_base_ik: bool = True,
        arm: Optional[str] = None,
        yaw_deg: Optional[float] = None,
        align_axis: Optional[str] = None,
    ) -> dict:
        if self._arm_names and arm and str(arm).strip().lower() in self._arm_names:
            want_arm = str(arm).strip().lower()
            if want_arm != self.active_arm:
                self.use_arm(want_arm)
        held_ok, hold_src = self.verify_holding(label=self.held_label or "", use_vlm=True)
        if not held_ok:
            h_status = self._handle_unheld_before_skill(hold_src)
            out_pl0: Dict[str, Any] = {
                "ok": False,
                "skill": "place",
                "holding": False if h_status == "released" else None,
                "held_status": h_status,
                "hold_src": hold_src,
                "message": (
                    f"holding state unverified before place ({hold_src}); kept held_id={self.held_id}"
                    if h_status == "unverified"
                    else f"gripper is empty before place ({hold_src})"
                ),
            }
            if h_status == "unverified":
                out_pl0["failed_stage"] = "hold_unverified"
            return out_pl0
        if dest_id not in self.objects:
            return {"ok": False, "skill": "place", "message": f"unknown destination id {dest_id}"}

        mode_aliases = {
            "in": "into",
            "inside": "into",
            "to": "at",
            "in_front_of": "front",
            "front_of": "front",
            "left_of": "left",
            "right_of": "right",
            "behind": "back",
            "back_of": "back",
        }
        norm_mode = str(mode or "on").strip().lower()
        norm_mode = mode_aliases.get(norm_mode, norm_mode)
        if norm_mode not in ("on", "into", "at", "front", "back", "left", "right"):
            norm_mode = "on"

        dest = self.objects[dest_id]
        held_h = float(self.held_size[2]) if self.held_size is not None else 0.05
        pre_lift_roof_above = False
        if self.embodiment.mobile_base:
            cx_d, cy_d = float(dest.center[0]), float(dest.center[1])
            if abs(cy_d) > 0.28 or cx_d > 0.76 or cx_d < 0.24:
                T_pre_mv = self.port.tcp_pose()
                bg_mv = self._filter_all_arms(self.scene_pts_base, T_pre_mv, holding=True)
                roof_above = False
                roof_z: Optional[float] = None
                if bg_mv.shape[0] > 0:
                    d_xy_mv = np.linalg.norm(bg_mv[:, :2] - T_pre_mv[:2, 3], axis=1)
                    in_z_mv = (bg_mv[:, 2] >= float(T_pre_mv[2, 3]) + 0.04) & (bg_mv[:, 2] <= float(T_pre_mv[2, 3]) + 0.35)
                    roof_pts_mv = bg_mv[(d_xy_mv <= 0.18) & in_z_mv]
                    if roof_pts_mv.shape[0] >= 15:
                        roof_above = True
                        pre_lift_roof_above = True
                        roof_z = float(np.percentile(roof_pts_mv[:, 2], 15))
                rim_z = self._surrounding_rim_z(T_pre_mv[:2, 3], float(T_pre_mv[2, 3]), bg_mv)
                target_lift_z = max(
                    float(T_pre_mv[2, 3]) + 0.14,
                    (float(rim_z) + held_h + 0.10) if rim_z is not None else -1e9,
                    float(dest.bottom_z) + held_h + 0.08,
                )
                z_max_mv = float(self.embodiment.z_ceiling_m) - 0.03
                if roof_above and roof_z is not None:
                    z_max_mv = min(z_max_mv, roof_z - 0.06)
                target_lift_z = min(z_max_mv, target_lift_z)
                if target_lift_z > float(T_pre_mv[2, 3]) + 0.02:
                    T_up_mv = T_pre_mv.copy()
                    T_up_mv[2, 3] = target_lift_z
                    self.port.move_tcp_6dof(T_up_mv, tol_pos=0.025, tol_rot_rad=0.25, step_m=0.065, max_steps_per_wp=26)
        self._maybe_shift_base_for_target(dest)
        # Guard against accidentally targeting a small handle as an enclosure cavity.
        if norm_mode == "into" and float(np.max(dest.size)) <= 0.11 and "handle" in dest.label.lower():
            return {
                "ok": False,
                "skill": "place",
                "message": (
                    f"[{dest_id}] {dest.label} appears to be a small handle rather than a "
                    "container/cavity; choose the container or interior ID instead"
                ),
            }

        held_h = float(self.held_size[2]) if self.held_size is not None else 0.05
        held_xy = float(max(self.held_size[0], self.held_size[1])) if self.held_size is not None else 0.06
        T_cur = self.port.tcp_pose()
        # Preserve rigid-body grasp orientation (do NOT force side/tilted grasps back toward vertical).
        R_place = T_cur[:3, :3].copy()
        off_tcp = self.held_obj_offset_tcp.copy() if self.held_obj_offset_tcp is not None else None
        local_z = float(dest.bottom_z)

        ox, oy = float(dest.center[0]), float(dest.center[1])
        free_spot_shifted = False
        is_roofed = False
        n_out = np.array([-1.0, 0.0, 0.0], dtype=np.float64)
        front_d = 0.10

        is_floating_goal = norm_mode == "at"
        if (not is_floating_goal) and norm_mode == "on" and float(np.max(dest.size)) <= 0.07:
            bg_dest = (
                extract_background_cloud(self.scene_pts_base, dest.pts_base, exclude_radius_m=0.015)
                if (self.scene_pts_base is not None and self.scene_pts_base.shape[0] > 0)
                else np.zeros((0, 3), dtype=np.float64)
            )
            sup_z_dest = estimate_local_support_z(bg_dest, dest.center, dest.size, dest.bottom_z)
            is_floating_goal = bool(
                (sup_z_dest is None and float(dest.bottom_z) >= float(self.ws_z_range[0]) + 0.08)
                or (sup_z_dest is not None and float(dest.bottom_z) - float(sup_z_dest) >= 0.08)
            )
        if norm_mode in ("front", "back", "left", "right"):
            right_xy, away_xy = self._horizontal_axes()
            dir_map = {
                "right": right_xy,
                "left": -right_xy,
                "back": away_xy,
                "front": -away_xy,
            }
            dir_xy = dir_map[norm_mode]
            if dest.pts_base is not None and dest.pts_base.shape[0] >= 10:
                proj = (dest.pts_base[:, :2] - dest.center[:2]) @ dir_xy
                dest_half = float(np.clip(np.percentile(proj, 95), 0.03, 0.25))
            else:
                dest_half = 0.5 * float(max(dest.size[0], dest.size[1]))
            base_shift = dest_half + 0.5 * held_xy + 0.012

            best_xy = dest.center[:2] + base_shift * dir_xy
            if self.scene_pts_base is not None and self.scene_pts_base.shape[0] > 0:
                sc = self.scene_pts_base
                far_tcp = np.linalg.norm(sc - T_cur[:3, 3], axis=1) > max(0.08, 0.5 * held_xy + 0.04)
                elev = sc[far_tcp & (sc[:, 2] > float(dest.bottom_z) + 0.025)]
                r_occ = max(0.04, 0.5 * held_xy)
                best_cnt: Optional[int] = None
                for s in (base_shift, base_shift + 0.05):
                    cand_xy = dest.center[:2] + s * dir_xy
                    cnt = int(np.count_nonzero(np.linalg.norm(elev[:, :2] - cand_xy, axis=1) <= r_occ)) if elev.shape[0] > 0 else 0
                    if best_cnt is None or cnt < best_cnt:
                        best_cnt = cnt
                        best_xy = cand_xy
                        if cnt == 0:
                            break
            ox, oy = float(best_xy[0]), float(best_xy[1])
            local_z = float(dest.bottom_z)
            if self.scene_pts_base is not None and self.scene_pts_base.shape[0] > 0:
                near_xy = np.linalg.norm(self.scene_pts_base[:, :2] - np.array([ox, oy]), axis=1) <= 0.06
                near_z = self.scene_pts_base[near_xy, 2]
                if near_z.size >= 8:
                    local_z = float(np.percentile(near_z, 15))
            oz = local_z + 0.015 + 0.35 * held_h
        else:
            ceil_z: Optional[float] = None
            bg_for_roof = self._filter_all_arms(self.scene_pts_base, T_cur, holding=True)
            if bg_for_roof.shape[0] > 0:
                bg_for_roof = extract_background_cloud(bg_for_roof, dest.pts_base, exclude_radius_m=0.015)

            if norm_mode == "into" and float(dest.size[2]) >= 0.16 and bg_for_roof.shape[0] >= 30:
                near_c = np.linalg.norm(bg_for_roof[:, :2] - dest.center[:2], axis=1) <= 0.06
                ceil_pts = bg_for_roof[near_c & (bg_for_roof[:, 2] >= float(dest.bottom_z) + 0.14)]
                if ceil_pts.shape[0] >= 12:
                    is_roofed = True
                    ceil_z = float(np.percentile(ceil_pts[:, 2], 15))
                    n_out = _estimate_outward_normal_xy(
                        dest.pts_base, dest.center, self.T_base_cam_cv[:3, 3], scene_pts_base=self.scene_pts_base
                    )
                    if dest.pts_base is not None and dest.pts_base.shape[0] >= 10:
                        proj_n = (dest.pts_base[:, :2] - dest.center[:2]) @ n_out[:2]
                        front_d = float(np.clip(np.percentile(proj_n, 95), 0.04, 0.25))

            if (not is_roofed) and norm_mode in ("into", "on") and float(dest.size[2]) < 0.08 and bg_for_roof.shape[0] >= 30:
                d_xy_r = np.linalg.norm(bg_for_roof[:, :2] - np.array([ox, oy]), axis=1)
                roof_pts = bg_for_roof[
                    (d_xy_r <= 0.12)
                    & (bg_for_roof[:, 2] >= float(dest.top_z) + 0.12)
                    & (bg_for_roof[:, 2] <= float(dest.top_z) + 0.45)
                ]
                if roof_pts.shape[0] >= 24:
                    span_x = float(np.ptp(roof_pts[:, 0]))
                    span_y = float(np.ptp(roof_pts[:, 1]))
                    xy_span = max(span_x, span_y)
                    min_xy_span = min(span_x, span_y)
                    z_spread = float(np.percentile(roof_pts[:, 2], 85) - np.percentile(roof_pts[:, 2], 15))
                    if xy_span >= 0.16 and min_xy_span >= 0.08 and z_spread <= 0.06:
                        is_roofed = True
                        ceil_z = float(np.percentile(roof_pts[:, 2], 15))
                        n_out = _estimate_outward_normal_xy(
                            dest.pts_base, dest.center, self.T_base_cam_cv[:3, 3], scene_pts_base=self.scene_pts_base
                        )
                        if dest.pts_base is not None and dest.pts_base.shape[0] >= 10:
                            proj_n = (dest.pts_base[:, :2] - dest.center[:2]) @ n_out[:2]
                            front_d = float(np.clip(np.percentile(proj_n, 95), 0.04, 0.25))

            if norm_mode == "on" or (norm_mode == "into" and not is_roofed):
                occ_xys: List[np.ndarray] = [
                    np.asarray(pt, dtype=np.float64) for pt in self._placed_spots.get(dest_id, [])
                ]
                if dest.pts_base is not None and dest.pts_base.shape[0] >= 6:
                    d_min_xy = np.percentile(dest.pts_base[:, :2], 5, axis=0) - 0.02
                    d_max_xy = np.percentile(dest.pts_base[:, :2], 95, axis=0) + 0.02
                    for o in self.objects.values():
                        if o.id in (dest_id, self.held_id):
                            continue
                        if float(o.top_z) <= float(dest.bottom_z) + 0.015:
                            continue
                        oxy = np.asarray(o.center[:2], dtype=np.float64)
                        if np.all((oxy >= d_min_xy) & (oxy <= d_max_xy)):
                            occ_xys.append(oxy)
                pref_side_y = 1.0 if self.active_arm == "left" else (-1.0 if self.active_arm == "right" else 0.0)
                ox, oy, free_spot_shifted = _find_free_place_xy(
                    dest,
                    self.scene_pts_base,
                    T_cur[:3, 3],
                    held_xy,
                    norm_mode,
                    occupied_xys=occ_xys,
                    prefer_side_y=pref_side_y,
                )

            finger_len = max(0.03, float(self.embodiment.finger_z_max_m - self.embodiment.finger_z_min_m))
            dest_h = float(dest.size[2])
            dest_min_xy = float(min(dest.size[0], dest.size[1]))
            is_deep_narrow_open = (not is_roofed) and norm_mode == "into" and dest_h >= 0.14 and dest_min_xy <= 0.30

            if is_roofed:
                if dest_h < 0.10:
                    oz = float(dest.top_z) + 0.020 + 0.35 * held_h
                    if ceil_z is not None:
                        oz = min(oz, ceil_z - 0.06)
                else:
                    oz = min(float(dest.bottom_z) + 0.03 + 0.45 * held_h, float(dest.top_z) - 0.07)
            elif is_floating_goal:
                oz = float(dest.center[2])
            elif norm_mode == "into":
                if dest_h < 0.06:
                    oz = float(dest.top_z) + 0.015 + 0.35 * held_h
                elif is_deep_narrow_open:
                    max_insert = min(0.035, 0.55 * finger_len)
                    oz = max(
                        float(dest.bottom_z) + 0.025 + 0.35 * held_h,
                        float(dest.top_z) - max_insert + 0.5 * held_h,
                    )
                else:
                    oz = float(dest.bottom_z) + 0.025 + 0.35 * held_h
            else:
                oz = float(dest.top_z) + 0.015 + 0.35 * held_h

        def _build(
            R_try: np.ndarray,
            *,
            ox_try: float = ox,
            oy_try: float = oy,
            use_horiz: bool = is_roofed,
            n_out_try: np.ndarray = n_out,
            app_scale: float = 1.0,
        ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
            if off_tcp is not None:
                wo = R_try @ off_tcp
                px = ox_try - float(wo[0])
                py = oy_try - float(wo[1])
                held_max_dim = float(np.max(self.held_size)) if self.held_size is not None else 0.10
                pz = oz - float(
                    np.clip(
                        wo[2],
                        -max(0.10, 0.75 * held_max_dim),
                        max(0.06, 0.50 * held_max_dim),
                    )
                )
            else:
                wo = np.zeros(3, dtype=np.float64)
                px, py, pz = ox_try, oy_try, oz
            # Exact rigid-body landing height from rotated held point cloud (prevents tipping/dropping).
            if (
                self.held_pts_tcp is not None
                and self.held_pts_tcp.shape[0] >= 6
                and (not use_horiz)
                and (not is_floating_goal)
                and norm_mode in ("on", "front", "back", "left", "right")
            ):
                rel_w = self.held_pts_tcp @ R_try.T
                bottom_below_tcp = max(0.0, -float(np.percentile(rel_w[:, 2], 3)))
                surf_target_z = float(dest.top_z) if norm_mode == "on" else float(local_z)
                tip_below_pl = max(0.0, float(self.embodiment.finger_z_max_m) * float(-R_try[2, 2]))
                pz = max(
                    surf_target_z + 0.008 + bottom_below_tcp,
                    surf_target_z + tip_below_pl + 0.002,
                )
            T_pl = np.eye(4, dtype=np.float64)
            T_pl[:3, :3] = R_try
            T_pl[:3, 3] = [px, py, pz]
            T_app = T_pl.copy()
            if use_horiz:
                T_app[:3, 3] = T_pl[:3, 3] + (front_d + 0.11 * float(app_scale)) * n_out_try
            else:
                base_app_z = max(pz + 0.10, float(dest.top_z) + 0.12)
                delta_z = max(0.0, base_app_z - pz) * float(app_scale)
                T_app[2, 3] = min(float(self.embodiment.z_ceiling_m), pz + delta_z)
            return T_app, T_pl, wo

        T_approach, T_place, applied_off = _build(R_place)
        # IK yaw search keeping object center aligned with destination target,
        # with adaptive approach-height step-down for tight ceiling/stacking clearances.
        default_yaws = [0.0, 20.0, -20.0, 45.0, -45.0, 90.0, -90.0, 180.0]
        yaw_sets: List[List[float]] = []
        if yaw_deg is not None:
            y0 = float(yaw_deg)
            yaw_sets.append([y0, y0 + 15.0, y0 - 15.0, y0 + 30.0, y0 - 30.0, y0 + 45.0, y0 - 45.0, y0 + 180.0])
        else:
            norm_align = str(align_axis).strip().lower() if align_axis else None
            tgt_xy: Optional[np.ndarray] = None
            if norm_align == "match_dest":
                tgt_xy = dest.major_axis_xy
            elif norm_align in ("front", "back", "left", "right"):
                if self.sim_spec is not None and getattr(self.sim_spec, "semantic_frame", None) is not None:
                    sf = self.sim_spec.semantic_frame
                    v_map = {
                        "front": sf.front_vec[:2],
                        "back": sf.back_vec[:2],
                        "left": sf.left_vec[:2],
                        "right": sf.right_vec[:2],
                    }
                    tgt_xy = np.asarray(v_map[norm_align], dtype=np.float64)
                else:
                    r_ax, a_ax = self._horizontal_axes()
                    v_map2 = {"right": r_ax, "left": -r_ax, "back": a_ax, "front": -a_ax}
                    tgt_xy = np.asarray(v_map2[norm_align], dtype=np.float64)
            elif norm_align in ("auto", None):
                if (
                    norm_mode == "on"
                    and self.held_major_axis_xy_tcp is not None
                    and dest.major_axis_xy is not None
                    and float(self.held_elongation) >= 1.30
                    and float(dest.elongation) >= 1.30
                ):
                    tgt_xy = dest.major_axis_xy
            if tgt_xy is not None and self.held_major_axis_xy_tcp is not None:
                cur_xy = (R_place @ self.held_major_axis_xy_tcp)[:2]
                cn = float(np.linalg.norm(cur_xy))
                tn = float(np.linalg.norm(tgt_xy))
                if cn > 0.25 and tn > 1e-4:
                    ang_cur = math.atan2(float(cur_xy[1]) / cn, float(cur_xy[0]) / cn)
                    ang_tgt = math.atan2(float(tgt_xy[1]) / tn, float(tgt_xy[0]) / tn)
                    diff_rad = (ang_tgt - ang_cur + 0.5 * math.pi) % math.pi - 0.5 * math.pi
                    dyaw = math.degrees(diff_rad)
                    yaw_sets.append([dyaw, dyaw + 180.0, dyaw + 6.0, dyaw - 6.0, dyaw + 186.0, dyaw + 174.0])
            yaw_sets.append(default_yaws)

        app_scales = (1.0, 0.75, 0.50, 0.25, 0.0)
        ik_found = False
        ik_no_oracle = False
        for yaw_cands in yaw_sets:
            for app_sc in app_scales:
                try_poses, chains = [], []
                for deg in yaw_cands:
                    rad = math.radians(deg)
                    c_y, s_y = math.cos(rad), math.sin(rad)
                    Rz = np.array([[c_y, -s_y, 0.0], [s_y, c_y, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
                    th, tp, wo = _build(Rz @ R_place, app_scale=app_sc)
                    try_poses.append((deg, th, tp, wo))
                    chains.append([th.tolist(), tp.tolist()])
                ik_resp = self.port.ik_check(chains, stop_on_first_reachable=True)
                res_list = (ik_resp or {}).get("results") if isinstance(ik_resp, dict) else None
                if isinstance(res_list, list) and len(res_list) == len(try_poses):
                    for (_deg, th, tp, wo), ch_res in zip(try_poses, res_list):
                        if len(ch_res) >= 2 and bool(ch_res[0].get("reachable")) and bool(ch_res[1].get("reachable")):
                            T_approach, T_place, applied_off = th, tp, wo
                            ik_found = True
                            break
                else:
                    ik_found = True
                    ik_no_oracle = True
                    break
                if ik_found or ik_no_oracle:
                    break
            if ik_found or ik_no_oracle:
                break

        place_ik_ok = ik_found
        # Elevated/deep-shelf fallback: only on genuinely elevated shelves or already-roofed enclosures (never open tabletops).
        dest_h = float(dest.size[2])
        dest_min_xy = float(min(dest.size[0], dest.size[1]))
        is_deep_narrow_open = (not is_roofed) and norm_mode == "into" and dest_h >= 0.14 and dest_min_xy <= 0.30
        allow_elevated_fb = bool(is_roofed or float(dest.bottom_z) > float(self.ws_z_range[0]) + 0.20)
        if (not ik_found) and allow_elevated_fb and self.embodiment.orientation_controllable and norm_mode in ("on", "into"):
            n_out_raw = (
                n_out
                if is_roofed
                else _estimate_outward_normal_xy(
                    dest.pts_base, dest.center, self.T_base_cam_cv[:3, 3], scene_pts_base=self.scene_pts_base
                )
            )
            n_np = float(np.linalg.norm(n_out_raw[:2]))
            n_out_p = np.array(
                [n_out_raw[0] / max(1e-6, n_np), n_out_raw[1] / max(1e-6, n_np), 0.0],
                dtype=np.float64,
            )
            if dest.pts_base is not None and dest.pts_base.shape[0] >= 10:
                proj_front = float(
                    np.percentile((dest.pts_base[:, :2] - np.array([ox, oy])) @ n_out_p[:2], 95)
                )
                front_margin = (
                    max(0.06, 0.5 * held_xy)
                    if float(max(dest.size[0], dest.size[1])) >= 0.18
                    else max(0.04, 0.5 * held_xy)
                )
                max_shift = max(0.0, proj_front - front_margin)
            else:
                max_shift = 0.0
            shifts = [0.0] + (
                [0.25 * max_shift, 0.50 * max_shift, 0.72 * max_shift, 0.90 * max_shift]
                if max_shift >= 0.03
                else []
            )

            R_down = self._default_down_rotation()
            yaw_in = math.atan2(float(-n_out_p[1]), float(-n_out_p[0]))
            cy_i, sy_i = math.cos(yaw_in), math.sin(yaw_in)
            Rz_in = np.array([[cy_i, -sy_i, 0.0], [sy_i, cy_i, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)

            fb_poses: List[Tuple[bool, np.ndarray, np.ndarray, np.ndarray]] = []
            fb_chains: List[list] = []
            for sh in shifts:
                ox_s = ox + float(sh) * float(n_out_p[0])
                oy_s = oy + float(sh) * float(n_out_p[1])
                for pitch_deg in (0.0, 35.0, 50.0, 65.0):
                    if pitch_deg == 0.0:
                        if sh == 0.0:
                            continue
                        R_cand = R_place
                        use_h = is_roofed
                        th, tp, wo = _build(R_cand, ox_try=ox_s, oy_try=oy_s, use_horiz=use_h, n_out_try=n_out_p)
                    else:
                        if is_deep_narrow_open:
                            continue
                        rad_p = math.radians(pitch_deg)
                        cp_p, sp_p = math.cos(-rad_p), math.sin(-rad_p)
                        Ry_p = np.array([[cp_p, 0.0, sp_p], [0.0, 1.0, 0.0], [-sp_p, 0.0, cp_p]], dtype=np.float64)
                        R_cand = Rz_in @ Ry_p @ R_down
                        use_h = True
                        th, tp, wo = _build(R_cand, ox_try=ox_s, oy_try=oy_s, use_horiz=True, n_out_try=n_out_p)
                        th[:3, 3] = tp[:3, 3] + min(0.18, front_d + 0.08) * n_out_p
                        th[2, 3] = min(float(self.embodiment.z_ceiling_m) - 0.03, float(tp[2, 3]) + 0.04)
                    fb_poses.append((use_h, th, tp, wo))
                    fb_chains.append([th.tolist(), tp.tolist()])
            if fb_chains:
                fb_resp = self.port.ik_check(fb_chains)
                fb_res = (fb_resp or {}).get("results") if isinstance(fb_resp, dict) else None
                if isinstance(fb_res, list) and len(fb_res) == len(fb_poses):
                    for (use_h, th, tp, wo), ch_res in zip(fb_poses, fb_res):
                        if len(ch_res) >= 2 and bool(ch_res[0].get("reachable")) and bool(ch_res[1].get("reachable")):
                            T_approach, T_place, applied_off = th, tp, wo
                            is_roofed = bool(is_roofed or use_h)
                            if use_h:
                                n_out = n_out_p.copy()
                            place_ik_ok = True
                            break

        if (not ik_found) and (not ik_no_oracle) and self.embodiment.orientation_controllable:
            # Far-edge wrist-tilt fallback (e.g. elevated pegs/racks near arm workspace limits).
            sh_y_pl = self._arm_shoulder_y(self.active_arm)
            ray_xy_pl = np.array([float(ox), float(oy) - sh_y_pl], dtype=np.float64)
            rn_pl = float(np.linalg.norm(ray_xy_pl))
            ray_xy_pl = (ray_xy_pl / rn_pl) if rn_pl >= 1e-4 else np.array([1.0, 0.0], dtype=np.float64)
            ax_pl = np.array([-float(ray_xy_pl[1]), float(ray_xy_pl[0]), 0.0], dtype=np.float64)
            K_pl = np.array(
                [[0.0, -ax_pl[2], ax_pl[1]], [ax_pl[2], 0.0, -ax_pl[0]], [-ax_pl[1], ax_pl[0], 0.0]],
                dtype=np.float64,
            )
            for tilt_deg in (20.0, 35.0):
                ang_t = math.radians(tilt_deg)
                R_tilt_p = np.eye(3, dtype=np.float64) + math.sin(ang_t) * K_pl + (1.0 - math.cos(ang_t)) * (K_pl @ K_pl)
                R_base_t = R_tilt_p @ R_place
                for app_sc in (0.5, 0.0):
                    t_poses, t_chains = [], []
                    for deg in (0.0, 45.0, -45.0, 90.0, -90.0, 180.0):
                        rad = math.radians(deg)
                        c_y, s_y = math.cos(rad), math.sin(rad)
                        Rz = np.array([[c_y, -s_y, 0.0], [s_y, c_y, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
                        th, tp, wo = _build(Rz @ R_base_t, app_scale=app_sc)
                        t_poses.append((th, tp, wo))
                        t_chains.append([th.tolist(), tp.tolist()])
                    ik_t = self.port.ik_check(t_chains, stop_on_first_reachable=True)
                    res_t = (ik_t or {}).get("results") if isinstance(ik_t, dict) else None
                    if isinstance(res_t, list) and len(res_t) == len(t_poses):
                        for (th, tp, wo), ch_res in zip(t_poses, res_t):
                            if len(ch_res) >= 2 and bool(ch_res[0].get("reachable")) and bool(ch_res[1].get("reachable")):
                                T_approach, T_place, applied_off = th, tp, wo
                                ik_found = True
                                place_ik_ok = True
                                break
                    if ik_found:
                        break
                if ik_found:
                    break

        if (not place_ik_ok) and _allow_base_ik and self.embodiment.mobile_base:
            if self._solve_base_shifted_ik([[T_approach, T_place]]) is not None:
                return self.place(dest_id, mode=mode, _allow_base_ik=False)

        obs_pts = self._filter_all_arms(self.scene_pts_base, T_cur, holding=True)
        if obs_pts.shape[0] > 0:
            obs_pts = extract_background_cloud(obs_pts, dest.pts_base, exclude_radius_m=0.020)

        has_start_roof = bool(pre_lift_roof_above)
        if not has_start_roof and obs_pts.shape[0] > 0:
            d_xy_st = np.linalg.norm(obs_pts[:, :2] - T_cur[:2, 3], axis=1)
            in_z_st = (obs_pts[:, 2] >= float(T_cur[2, 3]) + 0.04) & (obs_pts[:, 2] <= float(T_cur[2, 3]) + 0.35)
            has_start_roof = int(np.count_nonzero((d_xy_st <= 0.18) & in_z_st)) >= 15
        horiz_r = max(0.07, 0.5 * held_xy + 0.03)
        z_below_hold = max(0.06, min(0.18, held_h + 0.02))
        self.port.move_tcp_collision_free(
            T_approach, obs_pts, horiz_radius_m=horiz_r, z_below_m=z_below_hold, z_above_m=0.14,
            z_ceiling_m=self.embodiment.z_ceiling_m, prefer_high_transit=not (is_roofed or has_start_roof), step_m=0.045, tol_pos=0.018,
        )
        held_ok, hold_src = self.verify_holding(label=self.held_label or "", use_vlm=True)
        if not held_ok:
            h_status = self._handle_unheld_before_skill(hold_src)
            out_slt: Dict[str, Any] = {
                "ok": False,
                "skill": "place",
                "holding": False if h_status == "released" else None,
                "held_status": h_status,
                "hold_src": hold_src,
                "message": (
                    f"holding state unverified during transit ({hold_src}); kept held_id={self.held_id}"
                    if h_status == "unverified"
                    else f"object slipped from gripper during transit ({hold_src})"
                ),
            }
            if h_status == "unverified":
                out_slt["failed_stage"] = "hold_unverified"
            return out_slt
        if is_roofed:
            self.port.move_tcp_6dof(T_place, tol_pos=0.015, tol_rot_rad=0.18, step_m=0.05, max_steps_per_wp=18)
        elif norm_mode == "at":
            self.port.move_tcp_6dof(T_place, tol_pos=0.012, tol_rot_rad=0.15, step_m=0.045, max_steps_per_wp=18)
        else:
            self.port.move_tcp_6dof(
                T_place, tol_pos=0.012, tol_rot_rad=0.15, step_m=0.045,
                max_steps_per_wp=18, contact_stop_z=T_place[2, 3],
            )
        p_now_pl = self.port.tcp_pose()[:3, 3]
        place_err = float(np.linalg.norm(p_now_pl - T_place[:3, 3]))
        xy_err_pl = float(np.linalg.norm(p_now_pl[:2] - T_place[:2, 3]))
        z_above_pl = float(p_now_pl[2] - T_place[2, 3])
        if norm_mode == "into" and not is_roofed:
            can_release = bool(
                xy_err_pl <= max(0.045, 0.35 * dest_min_xy)
                and (-0.04 <= z_above_pl <= max(0.14, 0.55 * dest_h))
            )
        elif norm_mode == "into" and is_roofed:
            can_release = bool(
                xy_err_pl <= max(0.060, 0.45 * dest_min_xy)
                and abs(z_above_pl) <= 0.08
            )
        elif norm_mode == "on":
            can_release = bool(
                xy_err_pl <= max(0.060, 0.45 * dest_min_xy)
                and (-0.04 <= z_above_pl <= max(0.10, 0.04 + 0.5 * held_h))
            )
        else:
            # mode == "at": require tight horizontal & vertical alignment
            can_release = bool(xy_err_pl <= 0.050 and abs(z_above_pl) <= 0.060)
        if not can_release:
            self.port.move_tcp_6dof(
                T_approach, tol_pos=0.022, tol_rot_rad=0.20,
                step_m=0.07 if is_roofed else 0.08, max_steps_per_wp=16,
            )
            return {
                "ok": False,
                "skill": "place",
                "dest_id": dest_id,
                "mode": norm_mode,
                "failed_stage": "place_not_reached",
                "xy_err_m": round(xy_err_pl, 4),
                "z_err_m": round(z_above_pl, 4),
                "place_err_m": round(place_err, 4),
                "message": (
                    f"could not reach [{dest_id}] {dest.label} "
                    f"(xy_err={xy_err_pl:.3f}m, z_err={z_above_pl:+.3f}m, err={place_err:.3f}m); kept holding object"
                ),
            }
        prop_pre = self.port.proprioception()
        gap_pre = self._port_finger_gap(prop_pre)
        max_w = float(self.embodiment.max_width_m)
        self.port.set_gripper("open")
        for _ in range(2):
            self.port.step()
        prop_post = self.port.proprioception()
        st_post = self._port_gripper_state(prop_post)
        gap_post = self._port_finger_gap(prop_post)
        if self._use_port_boolean_hold():
            h_post, _ = self._port_holding_bool(prop_post)
            if st_post == "open" and h_post is False:
                release_status = "confirmed"
            elif st_post == "closed" or h_post is True:
                release_status = "not_released"
            else:
                release_status = "unverified"
        else:
            gap_widened = self._release_widened(gap_pre, gap_post, max_w)
            # Bounded physical open-settle wait when command/state is open but jaw is still moving.
            if st_post == "open" and (not gap_widened):
                prev_g = gap_post
                unchanged = 0
                max_unchanged = 4 if getattr(self.port, "_trajectory_mode", False) else 2
                for _ in range(8):
                    self.port.step()
                    prop_post = self.port.proprioception()
                    st_post = self._port_gripper_state(prop_post)
                    gap_post = self._port_finger_gap(prop_post)
                    gap_widened = self._release_widened(gap_pre, gap_post, max_w)
                    if gap_widened or st_post == "closed":
                        break
                    if math.isfinite(prev_g) and math.isfinite(gap_post) and abs(gap_post - prev_g) < 0.0005:
                        unchanged += 1
                        if unchanged >= max_unchanged:
                            break
                    elif not math.isfinite(gap_post):
                        break
                    else:
                        unchanged = 0
                    prev_g = gap_post
            if st_post == "closed" and (not gap_widened):
                release_status = "not_released"
            elif gap_widened and st_post != "closed":
                release_status = "confirmed"
            else:
                release_status = "unverified"
        if release_status != "confirmed":
            if self.held_grasp_gap_m is None and math.isfinite(gap_pre):
                self.held_grasp_gap_m = float(gap_pre)
            if self.held_close_gap_m is None and math.isfinite(gap_pre):
                self.held_close_gap_m = float(gap_pre)
            self.held_status = "unverified" if release_status == "unverified" else "holding"
            self._save_arm_held()
            return {
                "ok": False,
                "skill": "place",
                "dest_id": dest_id,
                "mode": norm_mode,
                "failed_stage": "release_not_confirmed",
                "release_status": release_status,
                "held_status": self.held_status,
                "gripper_cmd_sent": True,
                "observed_gripper_state": st_post,
                "gap_before_m": _safe_round(gap_pre, 5),
                "gap_after_m": _safe_round(gap_post, 5),
                "holding": True if self.held_status == "holding" else None,
                "message": (
                    f"place [{dest_id}] {dest.label} release {release_status} "
                    f"(state={st_post}, gap={_safe_round(gap_pre, 4)}->{_safe_round(gap_post, 4)}m); kept held_id={self.held_id}"
                ),
            }
        self.port.move_tcp_6dof(
            T_approach, tol_pos=0.022, tol_rot_rad=0.20,
            step_m=0.07 if is_roofed else 0.08, max_steps_per_wp=16,
        )
        # Ensure post-release clearance >= 0.30m (satisfies gripper_obj_far(0.25) and unoccludes cameras).
        p_after = self.port.tcp_pose()[:3, 3]
        if float(np.linalg.norm(p_after - T_place[:3, 3])) < 0.28:
            if (
                (not is_roofed)
                and self._arm_names
                and self.active_arm
                and self.active_arm in self._arm_home_tcp
            ):
                # Bimanual: retract cleanly to the active arm's own lateral home pose so it
                # doesn't sweep up in front of the central head camera or block the other arm.
                self.port.move_tcp_6dof(
                    self._arm_home_tcp[self.active_arm],
                    tol_pos=0.025,
                    tol_rot_rad=0.25,
                    step_m=0.09,
                    max_steps_per_wp=14,
                )
            else:
                T_far = T_approach.copy()
                if is_roofed:
                    n_out_u_r = n_out / max(float(np.linalg.norm(n_out[:2])), 1e-6)
                    p_far = T_place[:3, 3] + 0.30 * np.array([n_out_u_r[0], n_out_u_r[1], 0.0], dtype=np.float64)
                    r_far = float(np.linalg.norm(p_far[:2]))
                    if r_far > float(self.ws_max_radius_m) - 0.04:
                        p_far[:2] *= (float(self.ws_max_radius_m) - 0.04) / r_far
                    p_far[2] = float(np.clip(T_approach[2, 3], float(self.ws_z_range[0]) + 0.04, float(self.embodiment.z_ceiling_m) - 0.02))
                    T_far[:3, 3] = p_far
                else:
                    T_far[2, 3] = min(float(self.embodiment.z_ceiling_m) - 0.02, float(T_place[2, 3]) + 0.32)
                    xy_norm = float(np.linalg.norm(T_far[:2, 3]))
                    if xy_norm > 0.32:
                        T_far[:2, 3] *= (xy_norm - 0.06) / xy_norm
                self.port.move_tcp_6dof(T_far, tol_pos=0.025, tol_rot_rad=0.25, step_m=0.09, max_steps_per_wp=14)

        prev_lbl = self.held_label
        self._miss_spots.clear()
        if dest_id >= 0:
            self._placed_spots.setdefault(dest_id, []).append(np.array([ox, oy], dtype=np.float64))
        self._clear_active_held_state()
        extras = []
        if is_roofed:
            extras.append("horizontal_insert")
        if free_spot_shifted:
            extras.append("free_spot_shifted")
        extra_s = f", {', '.join(extras)}" if extras else ""
        return {
            "ok": True,
            "skill": "place",
            "dest_id": dest_id,
            "mode": norm_mode,
            "release_status": release_status,
            "held_status": "released",
            "free_spot_shifted": free_spot_shifted,
            "horizontal_insert": is_roofed,
            "message": (
                f"placed {prev_lbl or 'object'} {norm_mode} [{dest_id}] {dest.label} "
                f"(off_xy=({applied_off[0]:+.3f},{applied_off[1]:+.3f}){extra_s})"
            ),
        }

    def place_at(
        self,
        x_m: float,
        y_m: float,
        *,
        arm: Optional[str] = None,
        yaw_deg: Optional[float] = None,
        align_axis: Optional[str] = None,
    ) -> dict:
        """Place the held object onto an open tabletop coordinate ``(x_m, y_m)`` in base frame."""
        cx = float(np.clip(float(x_m), float(self.ws_x_range[0]), float(self.ws_x_range[1])))
        cy = float(np.clip(float(y_m), float(self.ws_y_range[0]), float(self.ws_y_range[1])))
        local_z = float(self.ws_z_range[0]) + 0.04
        if self.scene_pts_base is not None and self.scene_pts_base.shape[0] > 0:
            sc = self.scene_pts_base
            d_xy = np.linalg.norm(sc[:, :2] - np.array([cx, cy], dtype=np.float64), axis=1)
            near_z = sc[d_xy <= 0.10, 2]
            if near_z.size >= 8:
                local_z = float(np.percentile(near_z, 15))
            else:
                local_z = float(np.percentile(sc[:, 2], 15))

        tmp_id = -999
        while tmp_id in self.objects:
            tmp_id -= 1
        pts_v = np.array(
            [
                [cx - 0.02, cy - 0.02, local_z],
                [cx + 0.02, cy - 0.02, local_z],
                [cx - 0.02, cy + 0.02, local_z],
                [cx + 0.02, cy + 0.02, local_z],
            ],
            dtype=np.float64,
        )
        virt = TrackedObj(
            id=tmp_id,
            label=f"table_spot({cx:.2f},{cy:.2f})",
            score=1.0,
            center=np.array([cx, cy, local_z], dtype=np.float64),
            size=np.array([0.08, 0.08, 0.01], dtype=np.float64),
            top_z=local_z,
            bottom_z=local_z,
            pts_base=pts_v,
            mask=np.zeros((1, 1), dtype=bool),
            box_xyxy=(0, 0, 1, 1),
        )
        self.objects[tmp_id] = virt
        try:
            res = self.place(tmp_id, mode="on", arm=arm, yaw_deg=yaw_deg, align_axis=align_axis)
        finally:
            self.objects.pop(tmp_id, None)
        res["skill"] = "place_at"
        res["target_xy"] = [round(cx, 3), round(cy, 3)]
        res["table_z"] = round(local_z, 3)
        return res

    def _estimate_table_z(self) -> float:
        if self.scene_pts_base is not None and self.scene_pts_base.shape[0] > 0:
            return float(np.percentile(self.scene_pts_base[:, 2], 15))
        return float(self.ws_z_range[0]) + 0.04

    def move_held(
        self,
        *,
        dx_m: float = 0.0,
        dy_m: float = 0.0,
        dz_m: float = 0.0,
        roll_deg: float = 0.0,
        pitch_deg: float = 0.0,
        yaw_deg: float = 0.0,
        upright: bool = False,
        align_normal: Optional[str] = None,
        arm: Optional[str] = None,
    ) -> dict:
        """Translate, rotate, lift, align normal, or stand upright the object currently held by an arm."""
        if self._arm_names and arm and str(arm).strip().lower() in self._arm_names:
            want_arm = str(arm).strip().lower()
            if want_arm != self.active_arm:
                self.use_arm(want_arm)
        held_ok, hold_src = self.verify_holding(label=self.held_label or "", use_vlm=True)
        if not held_ok:
            h_status = self._handle_unheld_before_skill(hold_src)
            out_mh0: Dict[str, Any] = {
                "ok": False,
                "skill": "move_held",
                "holding": False if h_status == "released" else None,
                "held_status": h_status,
                "hold_src": hold_src,
                "message": (
                    f"holding state unverified before move_held ({hold_src}); kept held_id={self.held_id}"
                    if h_status == "unverified"
                    else f"gripper is empty before move_held ({hold_src})"
                ),
            }
            if h_status == "unverified":
                out_mh0["failed_stage"] = "hold_unverified"
            return out_mh0

        T_cur = self.port.tcp_pose()
        p_cur = T_cur[:3, 3].copy()
        R_cur = T_cur[:3, :3].copy()
        R_before = R_cur.copy()
        z_lo = float(self.ws_z_range[0]) + 0.03
        z_hi = float(self.embodiment.z_ceiling_m)
        norm_an = str(align_normal).strip().lower() if align_normal else None
        if norm_an not in ("up", "front"):
            norm_an = None
        has_euler = any(abs(float(a)) > 1e-3 for a in (roll_deg, pitch_deg, yaw_deg))
        conflicts: List[str] = []
        if upright and norm_an is not None:
            conflicts.append(f"upright=True with align_normal={norm_an!r}")
        if (upright or norm_an is not None) and has_euler:
            conflicts.append("upright/align_normal with explicit roll/pitch/yaw")
        if conflicts:
            return {
                "ok": False,
                "skill": "move_held",
                "arm": self.active_arm,
                "failed_stage": "conflicting_orientation_constraints",
                "tcp_pos": [round(float(v), 3) for v in p_cur],
                "actual_disp_m": 0.0,
                "actual_delta_m": [0.0, 0.0, 0.0],
                "rot_deg": 0.0,
                "pos_reached": False,
                "reached_requested_target": False,
                "holding": True,
                "hold_src": hold_src,
                "message": (
                    f"move_held ({self.active_arm or 'arm'}) rejected conflicting orientation constraints: "
                    + "; ".join(conflicts)
                ),
            }
        wants_rot = bool(upright) or (norm_an is not None) or has_euler
        wants_euler = (not upright) and (norm_an is None) and has_euler
        p_req = p_cur + np.array([float(dx_m), float(dy_m), float(dz_m)], dtype=np.float64)
        table_z = self._estimate_table_z()
        if norm_an is not None or upright:
            p_req[2] = max(float(p_req[2]), table_z + 0.16)
        p_tgt = np.array(
            [
                float(np.clip(p_req[0], float(self.ws_x_range[0]), float(self.ws_x_range[1]))),
                float(np.clip(p_req[1], float(self.ws_y_range[0]), float(self.ws_y_range[1]))),
                float(np.clip(p_req[2], z_lo, z_hi)),
            ],
            dtype=np.float64,
        )
        req_disp = float(np.linalg.norm(p_req - p_cur))
        clipped_disp = float(np.linalg.norm(p_tgt - p_cur))
        is_clipped = bool(float(np.linalg.norm(p_req - p_tgt)) > 1e-3)
        early_min_disp = min(0.012, max(0.003, 0.35 * req_disp))
        if (not wants_rot) and req_disp >= 0.004 and is_clipped and clipped_disp < early_min_disp:
            return {
                "ok": False,
                "skill": "move_held",
                "arm": self.active_arm,
                "failed_stage": "workspace_limit",
                "tcp_pos": [round(float(v), 3) for v in p_cur],
                "requested_target": [round(float(v), 4) for v in p_req],
                "clipped_target": [round(float(v), 4) for v in p_tgt],
                "actual_disp_m": 0.0,
                "actual_delta_m": [0.0, 0.0, 0.0],
                "rot_deg": 0.0,
                "clipped": True,
                "pos_reached": False,
                "reached_requested_target": False,
                "holding": True,
                "hold_src": hold_src,
                "message": (
                    f"move_held ({self.active_arm or 'arm'}) workspace_limit: requested "
                    f"{[round(float(v), 3) for v in p_req]} clipped to {[round(float(v), 3) for v in p_tgt]} "
                    f"(z_ceiling={z_hi:.3f}m, available_disp={clipped_disp:.3f}m)"
                ),
            }

        full_yaws = (0.0, 30.0, -30.0, 60.0, -60.0, 90.0, -90.0, 120.0, -120.0, 150.0, -150.0, 180.0)
        tilt_yaws = (0.0, 45.0, -45.0, 90.0, -90.0, 180.0)

        def _rotz(deg: float) -> np.ndarray:
            rad = math.radians(deg)
            c_y, s_y = math.cos(rad), math.sin(rad)
            return np.array([[c_y, -s_y, 0.0], [s_y, c_y, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)

        def _tilt_toward_ray(R_base: np.ndarray, pos_tgt: np.ndarray, tilt_deg: float) -> np.ndarray:
            sh_y_off = float(getattr(self.embodiment, "arm_shoulder_y_m", 0.0) or 0.0)
            sh_y = (
                (sh_y_off if self.active_arm == "left" else (-sh_y_off if self.active_arm == "right" else 0.0))
                if self._arm_names
                else 0.0
            )
            ray_xy = np.array([float(pos_tgt[0]), float(pos_tgt[1]) - sh_y], dtype=np.float64)
            rn = float(np.linalg.norm(ray_xy))
            if rn < 1e-4:
                ray_xy = np.array([1.0, 0.0], dtype=np.float64)
            else:
                ray_xy = ray_xy / rn
            # Horizontal axis perpendicular to shoulder-to-target ray so positive rotation pitches tool forward/outward.
            ax = np.array([-float(ray_xy[1]), float(ray_xy[0]), 0.0], dtype=np.float64)
            K = np.array([[0.0, -ax[2], ax[1]], [ax[2], 0.0, -ax[0]], [-ax[1], ax[0], 0.0]], dtype=np.float64)
            ang = math.radians(float(tilt_deg))
            R_tilt = np.eye(3, dtype=np.float64) + math.sin(ang) * K + (1.0 - math.cos(ang)) * (K @ K)
            return R_tilt @ R_base

        def _pick_first_reachable(tiers: List[List[np.ndarray]]) -> Tuple[Optional[np.ndarray], bool]:
            any_oracle = False
            for tier in tiers:
                if not tier:
                    continue
                ik_resp = self.port.ik_check([[t.tolist()] for t in tier], stop_on_first_reachable=True)
                res_l = (ik_resp or {}).get("results") if isinstance(ik_resp, dict) else None
                if isinstance(res_l, list) and len(res_l) == len(tier):
                    any_oracle = True
                    for Tc, ch in zip(tier, res_l):
                        if ch and bool(ch[0].get("reachable")):
                            return Tc, True
            return None, any_oracle

        cand_tiers: List[List[np.ndarray]] = []
        R_req = R_cur.copy()
        norm_tgts: Tuple[np.ndarray, ...] = ()
        if norm_an is not None:
            p_tgt[2] = float(np.clip(max(float(p_tgt[2]), table_z + 0.16), z_lo, z_hi))
            n_tcp = (
                self.held_normal_tcp
                if self.held_normal_tcp is not None
                else np.array([0.0, 0.0, 1.0], dtype=np.float64)
            )
            v_now = R_cur @ n_tcp
            if norm_an == "up":
                tgts = (np.array([0.0, 0.0, 1.0]), np.array([0.0, 0.0, -1.0]))
            else:
                fv = (
                    np.asarray(self.sim_spec.semantic_frame.front_vec, dtype=np.float64)
                    if (self.sim_spec is not None and getattr(self.sim_spec, "semantic_frame", None) is not None)
                    else np.array([1.0, 0.0, 0.0], dtype=np.float64)
                )
                tgts = (fv, -fv)
            norm_tgts = tgts
            t1: List[np.ndarray] = []
            t2: List[np.ndarray] = []
            p_bump = np.array([p_tgt[0], p_tgt[1], float(np.clip(p_tgt[2] + 0.05, z_lo, z_hi))], dtype=np.float64)
            for tgt_v in tgts:
                R_al = _rot_align_vectors(v_now, tgt_v, max_rad=math.pi) @ R_cur
                for yd in full_yaws:
                    Rz = _rotz(yd)
                    Tc = np.eye(4, dtype=np.float64)
                    Tc[:3, :3] = Rz @ R_al
                    Tc[:3, 3] = p_tgt
                    t1.append(Tc)
                    Tb = Tc.copy()
                    Tb[:3, 3] = p_bump
                    t2.append(Tb)
            cand_tiers.extend([t1, t2])
        elif upright:
            if self.held_principal_axis_tcp is None:
                return {
                    "ok": False,
                    "skill": "move_held",
                    "arm": self.active_arm,
                    "failed_stage": "unknown_object_axis",
                    "tcp_pos": [round(float(v), 3) for v in p_cur],
                    "requested_target": [round(float(v), 4) for v in p_req],
                    "clipped_target": [round(float(v), 4) for v in p_tgt],
                    "actual_disp_m": 0.0,
                    "actual_delta_m": [0.0, 0.0, 0.0],
                    "rot_deg": 0.0,
                    "clipped": is_clipped,
                    "pos_reached": False,
                    "reached_requested_target": False,
                    "holding": True,
                    "hold_src": hold_src,
                    "message": (
                        f"move_held ({self.active_arm or 'arm'}) upright refused: held object principal axis is unknown/unreliable"
                    ),
                }
            p_tgt[2] = float(np.clip(max(float(p_tgt[2]), table_z + 0.16), z_lo, z_hi))
            axis_tcp = np.asarray(self.held_principal_axis_tcp, dtype=np.float64).reshape(3)
            v_now = R_cur @ axis_tcp
            t1 = []
            t2 = []
            p_bump = np.array([p_tgt[0], p_tgt[1], float(np.clip(p_tgt[2] + 0.05, z_lo, z_hi))], dtype=np.float64)
            for target_z in (np.array([0.0, 0.0, 1.0]), np.array([0.0, 0.0, -1.0])):
                R_al = _rot_align_vectors(v_now, target_z, max_rad=math.pi) @ R_cur
                for yd in full_yaws:
                    Rz = _rotz(yd)
                    Tc = np.eye(4, dtype=np.float64)
                    Tc[:3, :3] = Rz @ R_al
                    Tc[:3, 3] = p_tgt
                    t1.append(Tc)
                    Tb = Tc.copy()
                    Tb[:3, 3] = p_bump
                    t2.append(Tb)
            cand_tiers.extend([t1, t2])
        elif wants_rot:
            rx, ry, rz = math.radians(float(roll_deg)), math.radians(float(pitch_deg)), math.radians(float(yaw_deg))
            cx, sx = math.cos(rx), math.sin(rx)
            cy, sy = math.cos(ry), math.sin(ry)
            cz, sz = math.cos(rz), math.sin(rz)
            Rx = np.array([[1.0, 0.0, 0.0], [0.0, cx, -sx], [0.0, sx, cx]], dtype=np.float64)
            Ry = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]], dtype=np.float64)
            Rz_e = np.array([[cz, -sz, 0.0], [sz, cz, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
            R_req = (Rz_e @ Ry @ Rx) @ R_cur
            # Explicit Euler request: preserve exact requested rotation (never enumerate free yaw that could cancel it).
            Tc = np.eye(4, dtype=np.float64)
            Tc[:3, :3] = R_req
            Tc[:3, 3] = p_tgt
            Tb = Tc.copy()
            Tb[:3, 3] = [p_tgt[0], p_tgt[1], float(np.clip(p_tgt[2] + 0.05, z_lo, z_hi))]
            cand_tiers.extend([[Tc], [Tb]])
        else:
            t1 = []
            for yd in full_yaws:
                Tc = np.eye(4, dtype=np.float64)
                Tc[:3, :3] = _rotz(yd) @ R_cur
                Tc[:3, 3] = p_tgt
                t1.append(Tc)
            t2 = []
            for tilt_d in (20.0, 35.0, 50.0):
                R_tilted = _tilt_toward_ray(R_cur, p_tgt, tilt_d)
                for yd in tilt_yaws:
                    Tc = np.eye(4, dtype=np.float64)
                    Tc[:3, :3] = _rotz(yd) @ R_tilted
                    Tc[:3, 3] = p_tgt
                    t2.append(Tc)
            cand_tiers.extend([t1, t2])
            delta_vec = p_tgt - p_cur
            for sc in (0.80, 0.65, 0.50):
                p_sc = np.array(
                    [
                        float(np.clip(p_cur[0] + sc * delta_vec[0], float(self.ws_x_range[0]), float(self.ws_x_range[1]))),
                        float(np.clip(p_cur[1] + sc * delta_vec[1], float(self.ws_y_range[0]), float(self.ws_y_range[1]))),
                        float(np.clip(p_cur[2] + sc * delta_vec[2], z_lo, z_hi)),
                    ],
                    dtype=np.float64,
                )
                t_sc: List[np.ndarray] = []
                for yd in full_yaws:
                    Tc = np.eye(4, dtype=np.float64)
                    Tc[:3, :3] = _rotz(yd) @ R_cur
                    Tc[:3, 3] = p_sc
                    t_sc.append(Tc)
                for tilt_d in (20.0, 35.0, 50.0):
                    R_tilted = _tilt_toward_ray(R_cur, p_sc, tilt_d)
                    for yd in tilt_yaws:
                        Tc = np.eye(4, dtype=np.float64)
                        Tc[:3, :3] = _rotz(yd) @ R_tilted
                        Tc[:3, 3] = p_sc
                        t_sc.append(Tc)
                cand_tiers.append(t_sc)

        T_chosen, had_oracle = _pick_first_reachable(cand_tiers)
        if T_chosen is None:
            if not had_oracle:
                T_chosen = cand_tiers[0][0]
            else:
                return {
                    "ok": False,
                    "skill": "move_held",
                    "arm": self.active_arm,
                    "failed_stage": "ik_unreachable",
                    "tcp_pos": [round(float(v), 3) for v in p_cur],
                    "requested_target": [round(float(v), 4) for v in p_req],
                    "clipped_target": [round(float(v), 4) for v in p_tgt],
                    "actual_disp_m": 0.0,
                    "actual_delta_m": [0.0, 0.0, 0.0],
                    "rot_deg": 0.0,
                    "clipped": is_clipped,
                    "pos_reached": False,
                    "reached_requested_target": False,
                    "holding": True,
                    "hold_src": hold_src,
                    "message": (
                        f"move_held ({self.active_arm or 'arm'}) no reachable IK pose for target "
                        f"{[round(float(v), 3) for v in p_tgt]} (stage=ik_unreachable)"
                    ),
                }

        if wants_rot and float(p_cur[2]) < float(T_chosen[2, 3]) - 0.03:
            T_lift = np.eye(4, dtype=np.float64)
            T_lift[:3, :3] = R_cur
            T_lift[:3, 3] = T_chosen[:3, 3]
            self.port.move_tcp_6dof(T_lift, tol_pos=0.020, tol_rot_rad=0.22, step_m=0.06, max_steps_per_wp=18)

        reached, _ = self.port.move_tcp_6dof(
            T_chosen, tol_pos=0.018, tol_rot_rad=0.18, step_m=0.055, max_steps_per_wp=22
        )
        T_after = self.port.tcp_pose()
        p_after = T_after[:3, 3]
        R_after = T_after[:3, :3]
        rot_ang_deg = rot_diff_deg(R_before, R_after)
        if rot_ang_deg > 20.0:
            R_delta = R_after @ R_before.T
            if self.held_size is not None:
                self.held_size = np.abs(R_delta) @ self.held_size
            if wants_rot:
                self.held_reoriented = True
            self._save_arm_held()
        actual_delta = p_after - p_cur
        actual_disp_m = float(np.linalg.norm(actual_delta))
        chosen_disp = float(np.linalg.norm(T_chosen[:3, 3] - p_cur))
        err = float(np.linalg.norm(p_after - T_chosen[:3, 3]))
        err_req = float(np.linalg.norm(p_after - p_req))
        rot_err_chosen_deg = float(rot_diff_deg(R_after, T_chosen[:3, :3]))
        target_reduced = bool(float(np.linalg.norm(T_chosen[:3, 3] - p_req)) > 0.012)
        still_held, hold_src = self.verify_holding(label=self.held_label or "", use_vlm=False)

        wants_trans = bool(req_disp >= 0.004)
        proj_disp = float(np.dot(actual_delta, (p_req - p_cur) / req_disp)) if wants_trans else 0.0
        min_proj = min(0.012, max(0.003, 0.35 * req_disp))
        pos_tol_chosen = min(0.045, max(0.004, 0.35 * chosen_disp)) if chosen_disp >= 0.004 else 0.030
        pos_tol_req = min(0.045, max(0.004, 0.35 * req_disp)) if req_disp >= 0.004 else 0.030
        if wants_trans:
            trans_ok = bool((proj_disp >= min_proj) and (reached or err <= pos_tol_chosen))
            trans_req_ok = bool(
                (proj_disp >= min_proj)
                and (err_req <= pos_tol_req)
                and ((not target_reduced) or err_req <= min(0.025, pos_tol_req))
            )
        else:
            # Pure rotation must also preserve TCP position against both chosen pose and requested pose.
            trans_ok = bool(err <= 0.030)
            trans_req_ok = bool(err <= 0.030 and err_req <= 0.030)

        if wants_euler:
            rot_err_req_deg = float(rot_diff_deg(R_after, R_req))
            req_rot_mag = float(rot_diff_deg(R_before, R_req))
        elif upright:
            axis_tcp_chk = np.asarray(self.held_principal_axis_tcp, dtype=np.float64).reshape(3)
            rot_err_req_deg = math.degrees(math.acos(min(1.0, abs(float((R_after @ axis_tcp_chk)[2])))))
            req_rot_mag = math.degrees(math.acos(min(1.0, abs(float((R_before @ axis_tcp_chk)[2])))))
        elif norm_an is not None and norm_tgts:
            n_tcp_chk = (
                self.held_normal_tcp
                if self.held_normal_tcp is not None
                else np.array([0.0, 0.0, 1.0], dtype=np.float64)
            )
            v_after = R_after @ n_tcp_chk
            v_before = R_before @ n_tcp_chk
            rot_err_req_deg = min(
                math.degrees(math.acos(float(np.clip(np.dot(v_after, t_v), -1.0, 1.0))))
                for t_v in norm_tgts
            )
            req_rot_mag = min(
                math.degrees(math.acos(float(np.clip(np.dot(v_before, t_v), -1.0, 1.0))))
                for t_v in norm_tgts
            )
        else:
            rot_err_req_deg = 0.0
            req_rot_mag = 0.0
        skipped_small_angle = bool(wants_rot and req_rot_mag <= 0.5)
        rot_tol_deg = min(15.0, max(1.5, 0.30 * req_rot_mag)) if req_rot_mag > 0.5 else 15.0
        rot_ok = (not wants_rot) or (rot_err_chosen_deg <= rot_tol_deg)
        rot_req_ok = (not wants_rot) or (rot_err_req_deg <= rot_tol_deg)

        unmet: List[str] = []
        if wants_trans and not trans_req_ok:
            unmet.append("translation")
        elif (not wants_trans) and not trans_req_ok:
            unmet.append("position_offset")
        if wants_rot and not rot_req_ok:
            unmet.append("rotation")

        pos_ok = bool(trans_ok and rot_ok)
        reached_requested = bool(pos_ok and trans_req_ok and rot_req_ok)
        failed_stage: Optional[str] = None
        if not pos_ok:
            if (not wants_trans) and (not trans_ok):
                failed_stage = "position_drift"
            elif wants_trans and proj_disp < min_proj and ((not wants_rot) or rot_ang_deg < 3.0):
                failed_stage = "workspace_limit" if is_clipped else "no_motion"
            elif wants_rot and not rot_ok:
                failed_stage = "rotation_incomplete"
            else:
                failed_stage = "motion_incomplete"
        if not still_held:
            self._clear_active_held_state()
        ok = bool(pos_ok and still_held)
        req_tag = "" if reached_requested else f" reached_req={reached_requested}"
        stage_tag = f" stage={failed_stage}" if failed_stage else ""
        unmet_tag = f" unmet={unmet}" if unmet else ""
        out_mh: Dict[str, Any] = {
            "ok": ok,
            "skill": "move_held",
            "arm": self.active_arm,
            "tcp_pos": [round(float(v), 3) for v in p_after],
            "requested_target": [round(float(v), 4) for v in p_req],
            "clipped_target": [round(float(v), 4) for v in p_tgt],
            "executed_target": [round(float(v), 4) for v in T_chosen[:3, 3]],
            "actual_disp_m": round(actual_disp_m, 4),
            "actual_delta_m": [round(float(v), 4) for v in actual_delta],
            "rot_deg": round(float(rot_ang_deg), 2),
            "rot_err_req_deg": round(float(rot_err_req_deg), 2),
            "clipped": is_clipped,
            "pos_reached": pos_ok,
            "reached_requested_target": reached_requested,
            "holding": still_held,
            "hold_src": hold_src,
            "message": (
                f"move_held ({self.active_arm or 'arm'}) -> pos={[round(float(v), 3) for v in p_after]} "
                f"upright={bool(upright)} err={err:.3f}m disp={actual_disp_m:.3f}m rot={rot_ang_deg:.1f}deg "
                f"holding={still_held}{req_tag}{stage_tag}{unmet_tag}"
            ),
        }
        if skipped_small_angle:
            out_mh["skipped_small_angle"] = True
        if unmet:
            out_mh["unmet"] = unmet
        if failed_stage is not None:
            out_mh["failed_stage"] = failed_stage
        return out_mh

    def shake(
        self,
        axis: str = "horizontal",
        amplitude_m: float = 0.08,
        cycles: int = 2,
        *,
        arm: Optional[str] = None,
    ) -> dict:
        """Shake the currently held object along a horizontal or vertical oscillation segment."""
        if self._arm_names and arm and str(arm).strip().lower() in self._arm_names:
            want_arm = str(arm).strip().lower()
            if want_arm != self.active_arm:
                self.use_arm(want_arm)
        held_ok, hold_src = self.verify_holding(label=self.held_label or "", use_vlm=True)
        if not held_ok:
            h_status = self._handle_unheld_before_skill(hold_src)
            out_sh0: Dict[str, Any] = {
                "ok": False,
                "skill": "shake",
                "holding": False if h_status == "released" else None,
                "held_status": h_status,
                "hold_src": hold_src,
                "message": (
                    f"holding state unverified before shake ({hold_src}); kept held_id={self.held_id}"
                    if h_status == "unverified"
                    else f"gripper is empty before shake ({hold_src})"
                ),
            }
            if h_status == "unverified":
                out_sh0["failed_stage"] = "hold_unverified"
            return out_sh0

        norm_axis = str(axis or "horizontal").strip().lower()
        amp = float(np.clip(float(amplitude_m), 0.03, 0.14))
        cyc = int(np.clip(int(cycles), 1, 4))
        T_cur = self.port.tcp_pose()
        R_hold = T_cur[:3, :3].copy()
        table_z = self._estimate_table_z()
        z_safe = float(
            np.clip(
                max(float(T_cur[2, 3]), table_z + 0.16),
                float(self.ws_z_range[0]) + 0.05,
                float(self.embodiment.z_ceiling_m) - 0.02,
            )
        )
        p_center = np.array([float(T_cur[0, 3]), float(T_cur[1, 3]), z_safe], dtype=np.float64)
        T_center = np.eye(4, dtype=np.float64)
        T_center[:3, :3] = R_hold
        T_center[:3, 3] = p_center

        v_axes = (
            [np.array([0.0, 0.0, 1.0], dtype=np.float64)]
            if norm_axis.startswith("vert")
            else [np.array([0.0, 1.0, 0.0], dtype=np.float64), np.array([1.0, 0.0, 0.0], dtype=np.float64)]
        )
        chosen: Optional[Tuple[np.ndarray, np.ndarray, float, np.ndarray]] = None
        for v in v_axes:
            for a_try in (amp, 0.7 * amp, 0.6 * amp):
                p_plus = p_center + a_try * v
                p_minus = p_center - a_try * v
                if (
                    p_plus[0] < self.ws_x_range[0] or p_plus[0] > self.ws_x_range[1]
                    or p_minus[0] < self.ws_x_range[0] or p_minus[0] > self.ws_x_range[1]
                    or p_plus[1] < self.ws_y_range[0] or p_plus[1] > self.ws_y_range[1]
                    or p_minus[1] < self.ws_y_range[0] or p_minus[1] > self.ws_y_range[1]
                    or p_plus[2] < self.ws_z_range[0] + 0.04 or p_plus[2] > self.embodiment.z_ceiling_m
                    or p_minus[2] < self.ws_z_range[0] + 0.04 or p_minus[2] > self.embodiment.z_ceiling_m
                ):
                    continue
                Tp = T_center.copy()
                Tp[:3, 3] = p_plus
                Tm = T_center.copy()
                Tm[:3, 3] = p_minus
                ik_r = self.port.ik_check([[Tp.tolist(), Tm.tolist()]], stop_on_first_reachable=True)
                res_s = (ik_r or {}).get("results") if isinstance(ik_r, dict) else None
                if isinstance(res_s, list) and res_s and len(res_s[0]) >= 2 and all(bool(x.get("reachable")) for x in res_s[0][:2]):
                    chosen = (Tp, Tm, a_try, v.copy())
                    break
                if res_s is None:
                    chosen = (Tp, Tm, a_try, v.copy())
                    break
            if chosen is not None:
                break

        if chosen is None:
            return {
                "ok": False,
                "skill": "shake",
                "axis": norm_axis,
                "cycles": cyc,
                "cycles_completed": 0,
                "amplitude_m": 0.0,
                "max_swing_m": 0.0,
                "axis_swing_m": 0.0,
                "max_ortho_m": 0.0,
                "end_drift_m": 0.0,
                "recentered": True,
                "holding": True,
                "hold_src": hold_src,
                "reached_requested_target": False,
                "failed_stage": "ik_unreachable",
                "message": f"shake refused ({norm_axis}): no reachable IK trajectory within workspace bounds",
            }

        T_plus, T_minus, used_amp, v_axis = chosen
        min_eff_swing = max(0.015, 0.35 * 2.0 * float(used_amp))
        max_ortho_tol = max(0.035, 0.45 * float(used_amp))
        self.port.move_tcp_6dof(T_center, tol_pos=0.025, tol_rot_rad=0.25, step_m=0.08, max_steps_per_wp=16)
        cycles_completed = 0
        max_swing_m = 0.0
        max_axis_swing_m = 0.0
        max_ortho_m = 0.0
        still_held = True
        dropped = False
        for _ in range(cyc):
            self.port.move_tcp_6dof(T_plus, tol_pos=0.025, tol_rot_rad=0.25, step_m=0.10, max_steps_per_wp=14)
            p_plus_act = self.port.tcp_pose()[:3, 3].copy()
            self.port.move_tcp_6dof(T_minus, tol_pos=0.025, tol_rot_rad=0.25, step_m=0.10, max_steps_per_wp=14)
            p_minus_act = self.port.tcp_pose()[:3, 3].copy()
            swing = float(np.linalg.norm(p_plus_act - p_minus_act))
            d_plus = p_plus_act - p_center
            d_minus = p_minus_act - p_center
            s_plus = float(np.dot(d_plus, v_axis))
            s_minus = float(np.dot(d_minus, v_axis))
            axis_swing = s_plus - s_minus
            ortho_plus = float(np.linalg.norm(d_plus - s_plus * v_axis))
            ortho_minus = float(np.linalg.norm(d_minus - s_minus * v_axis))
            ortho_cyc = max(ortho_plus, ortho_minus)
            max_swing_m = max(max_swing_m, swing)
            max_axis_swing_m = max(max_axis_swing_m, axis_swing)
            max_ortho_m = max(max_ortho_m, ortho_cyc)
            still_held, hold_src = self.verify_holding(label=self.held_label or "", use_vlm=False)
            if not still_held:
                dropped = True
                self._clear_active_held_state()
                break
            if (
                axis_swing >= min_eff_swing
                and s_plus > 0.20 * float(used_amp)
                and s_minus < -0.20 * float(used_amp)
                and ortho_cyc <= max_ortho_tol
            ):
                cycles_completed += 1
        end_drift_m = 0.0
        recentered = True
        if not dropped:
            self.port.move_tcp_6dof(T_center, tol_pos=0.025, tol_rot_rad=0.25, step_m=0.08, max_steps_per_wp=16)
            end_drift_m = float(np.linalg.norm(self.port.tcp_pose()[:3, 3] - p_center))
            recentered = bool(end_drift_m <= 0.04)
            still_held, hold_src = self.verify_holding(label=self.held_label or "", use_vlm=False)
            if not still_held:
                dropped = True
                self._clear_active_held_state()

        failed_stage: Optional[str] = None
        if dropped or not still_held:
            failed_stage = "dropped"
        elif cycles_completed == 0 and max_swing_m >= min_eff_swing * 0.5 and max_ortho_m >= min_eff_swing * 0.5:
            failed_stage = "axis_mismatch"
        elif cycles_completed == 0:
            failed_stage = "stalled"
        elif cycles_completed < cyc:
            failed_stage = "incomplete"
        elif not recentered:
            failed_stage = "recenter_drift"
        ok_shake = bool(still_held and cycles_completed >= cyc and recentered)
        out_sh: Dict[str, Any] = {
            "ok": ok_shake,
            "skill": "shake",
            "axis": norm_axis,
            "cycles": cyc,
            "cycles_completed": cycles_completed,
            "amplitude_m": round(float(used_amp), 3),
            "max_swing_m": round(float(max_swing_m), 4),
            "axis_swing_m": round(float(max_axis_swing_m), 4),
            "max_ortho_m": round(float(max_ortho_m), 4),
            "end_drift_m": round(float(end_drift_m), 4),
            "recentered": recentered,
            "holding": still_held,
            "hold_src": hold_src,
            "reached_requested_target": ok_shake,
            "message": (
                f"shook held object ({norm_axis}, amp={used_amp:.3f}m, cycles={cycles_completed}/{cyc}, "
                f"axis_swing={max_axis_swing_m:.3f}m, ortho={max_ortho_m:.3f}m, drift={end_drift_m:.3f}m, holding={still_held})"
                + (f" stage={failed_stage}" if failed_stage else "")
            ),
        }
        if failed_stage is not None:
            out_sh["failed_stage"] = failed_stage
        return out_sh

    def _plan_arm_grasps_for_bimanual(
        self,
        obj: TrackedObj,
        obj_pts: np.ndarray,
        arm: str,
        *,
        max_plans: int = 8,
    ) -> Tuple[List[GraspPlan], dict, np.ndarray]:
        """Generate collision-free 6-DoF grasp plans for one arm using the existing CGN+GEO pipeline."""
        self.use_arm(arm)
        obj_pts_use = np.asarray(obj_pts, dtype=np.float64)
        bg_pts = extract_background_cloud(self.scene_pts_base, obj_pts_use, exclude_radius_m=0.015)
        support_z = estimate_local_support_z(bg_pts, obj.center, obj.size, obj.bottom_z)
        ref_floor = float(support_z) if support_z is not None else float(obj.bottom_z)
        if support_z is not None and bg_pts.shape[0] > 0:
            bg_for_col = bg_pts[bg_pts[:, 2] > float(support_z) + 0.010]
        else:
            bg_for_col = bg_pts
        T_cur = self.port.tcp_pose()
        R_cur_tool = _tool_rotation_from_tcp(T_cur[:3, :3], self.embodiment.R_hand_to_tool)
        R_locked_pick = R_cur_tool if not self.embodiment.orientation_controllable else None
        R_pick_ref = (
            R_cur_tool
            if not self.embodiment.orientation_controllable
            else level_approach_rotation(R_cur_tool, max_tilt_deg=30.0)
        )
        using_pri_cgn = bool(self.pri_scene_pts_cv is not None and self.pri_scene_pts_cv.shape[0] >= 200)
        cgn_scene_cv = self.pri_scene_pts_cv if using_pri_cgn else self.scene_pts_cv
        obj_pts_cgn = (
            obj.pts_base
            if (using_pri_cgn and obj.pts_base is not None and len(obj.pts_base) >= 15)
            else obj_pts_use
        )
        obj_pts_cgn_cv = _world_to_opencv(obj_pts_cgn, self.T_base_cam_cv)
        seed_pts_base = self._extract_cgn_seed_cloud(obj, obj_pts_cgn, support_z)
        seed_pts_cv = _world_to_opencv(seed_pts_base, self.T_base_cam_cv) if seed_pts_base is not None else None
        if bool(getattr(self.embodiment, "use_cgn", True)) and self.graspnet is not None:
            cgn_cands = self.graspnet.propose(
                cgn_scene_cv, obj_pts_cgn_cv, self.T_base_cam_cv, seed_pts_cam=seed_pts_cv
            )
        else:
            cgn_cands = []
        geo_cands = propose_geometric_grasps(
            obj_pts_use, support_z=support_z, embodiment=self.embodiment, R_locked=R_locked_pick
        )
        sh_y = float(getattr(self.embodiment, "arm_shoulder_y_m", 0.0) or 0.0)
        shoulder_xy = (0.0, sh_y if arm == "left" else -sh_y)
        cgn_tilt_cap = 88.0 if self.embodiment.orientation_controllable else None
        floor_clamp = ref_floor + 0.004
        plans: List[GraspPlan] = []
        stats: dict = {}
        hybrid_pool = list(cgn_cands) + list(geo_cands)
        if hybrid_pool:
            plans, stats = self._plan_with_relax(
                hybrid_pool,
                bg_for_col,
                R_ref=R_pick_ref,
                R_locked=R_locked_pick,
                floor_clamp_z=floor_clamp,
                support_z=support_z,
                eff_lift_m=0.02,
                eff_rel_lift_m=0.02,
                eff_ik_retry_lift_m=0.01,
                max_plans=max_plans,
                target_center=obj.center,
                prefer_geometric=bool(obj.is_hollow),
                max_cgn_tilt_deg=cgn_tilt_cap,
                eval_symmetric_roll=bool(self.embodiment.orientation_controllable),
                shoulder_xy=shoulder_xy,
            )
            stats["cgn_raw"] = len(cgn_cands)
            stats["geo_raw"] = len(geo_cands)
        if not plans and self.embodiment.orientation_controllable:
            pca_cands, pca_mode, pca_center = self._propose_pca_fallback_grasps(obj, obj_pts_use, bg_for_col)
            if pca_cands:
                is_side_mode = pca_mode == "side"
                plans, stats = plan_6dof_grasps(
                    pca_cands,
                    bg_for_col,
                    R_ref=pca_cands[0].T_base_tcp[:3, :3].copy(),
                    R_locked=R_locked_pick,
                    floor_clamp_z=floor_clamp,
                    ik_check_fn=self.port.ik_check,
                    pre_backoff_m=0.09 if is_side_mode else 0.07,
                    lift_m=0.01 if is_side_mode else 0.02,
                    ik_retry_backoff_m=0.06 if is_side_mode else 0.04,
                    ik_retry_lift_m=0.01,
                    max_tol_pts=10,
                    max_plans=max_plans,
                    target_center=pca_center,
                    embodiment=self.embodiment,
                    diverse_top_k=True,
                    prefer_geometric=True,
                    max_cgn_tilt_deg=95.0 if is_side_mode else 75.0,
                    eval_symmetric_roll=not is_side_mode,
                    shoulder_xy=shoulder_xy,
                )
                stats["cgn_raw"] = len(cgn_cands)
                stats["geo_raw"] = len(geo_cands)
        return plans, stats, bg_for_col

    def bimanual_pick(
        self,
        left_target_id: int,
        right_target_id: int,
        *,
        lift_dz_m: float = 0.14,
        test_lift_dz_m: float = 0.025,
    ) -> dict:
        """Synchronized dual-arm pick with paired grasp ranking, simultaneous close, and test-lift check.

        Works for either two separate targets (one per arm) or a single shared target ID
        split into ``+Y`` (left) and ``-Y`` (right) grasp regions.
        """
        if not self._arm_names or ("left" not in self._arm_names) or ("right" not in self._arm_names):
            return {"ok": False, "skill": "bimanual_pick", "message": "embodiment is not bimanual"}
        if left_target_id not in self.objects or right_target_id not in self.objects:
            return {
                "ok": False,
                "skill": "bimanual_pick",
                "message": f"unknown target id(s) left={left_target_id} right={right_target_id}",
            }
        # Refuse to overwrite or implicitly release an already-occupied arm.
        self._save_arm_held()
        prop0 = self.port.proprioception()
        occupied: List[str] = []
        for s_chk in ("left", "right"):
            rec_s = self._arm_held.get(s_chk) if isinstance(self._arm_held.get(s_chk), dict) else {}
            if rec_s.get("held_id") is not None:
                occupied.append(f"{s_chk}:held_id={rec_s['held_id']}")
            elif self.active_arm == s_chk and self.held_id is not None:
                occupied.append(f"{s_chk}:active_held_id={self.held_id}")
            elif self._port_gripper_state(prop0, arm=s_chk) == "closed":
                occupied.append(f"{s_chk}:gripper_closed")
        if occupied:
            return {
                "ok": False,
                "skill": "bimanual_pick",
                "stage": "occupied",
                "message": f"bimanual_pick refused: arm(s) occupied or conflicting state ({', '.join(occupied)})",
            }
        l_id, r_id = int(left_target_id), int(right_target_id)
        if l_id != r_id:
            obj_l, obj_r = self.objects[l_id], self.objects[r_id]
            if float(obj_l.center[1]) < float(obj_r.center[1]):
                l_id, r_id = r_id, l_id
                obj_l, obj_r = obj_r, obj_l
            pts_l = np.asarray(obj_l.pts_base, dtype=np.float64)
            pts_r = np.asarray(obj_r.pts_base, dtype=np.float64)
        else:
            shared = self.objects[l_id]
            pts_all = np.asarray(shared.pts_base, dtype=np.float64)
            if pts_all.shape[0] < 30:
                return {
                    "ok": False,
                    "skill": "bimanual_pick",
                    "message": f"shared target [{l_id}] has too few 3D points to split ({pts_all.shape[0]})",
                }
            med_y = float(np.median(pts_all[:, 1]))
            mask_l = pts_all[:, 1] >= med_y
            mask_r = pts_all[:, 1] <= med_y
            pts_l = pts_all[mask_l]
            pts_r = pts_all[mask_r]
            if pts_l.shape[0] < 15 or pts_r.shape[0] < 15:
                return {
                    "ok": False,
                    "skill": "bimanual_pick",
                    "message": f"could not split shared target [{l_id}] into left/right halves (L={pts_l.shape[0]}, R={pts_r.shape[0]})",
                }
            obj_l = TrackedObj(
                id=shared.id,
                label=f"{shared.label} (left)",
                score=float(shared.score),
                center=np.mean(pts_l, axis=0),
                size=np.ptp(pts_l, axis=0),
                top_z=float(np.max(pts_l[:, 2])),
                bottom_z=float(np.min(pts_l[:, 2])),
                pts_base=pts_l,
                mask=shared.mask,
                box_xyxy=shared.box_xyxy,
                is_hollow=shared.is_hollow,
            )
            obj_r = TrackedObj(
                id=shared.id,
                label=f"{shared.label} (right)",
                score=float(shared.score),
                center=np.mean(pts_r, axis=0),
                size=np.ptp(pts_r, axis=0),
                top_z=float(np.max(pts_r[:, 2])),
                bottom_z=float(np.min(pts_r[:, 2])),
                pts_base=pts_r,
                mask=shared.mask,
                box_xyxy=shared.box_xyxy,
                is_hollow=shared.is_hollow,
            )

        plans_l, stats_l, _ = self._plan_arm_grasps_for_bimanual(obj_l, pts_l, "left", max_plans=8)
        plans_r, stats_r, _ = self._plan_arm_grasps_for_bimanual(obj_r, pts_r, "right", max_plans=8)
        if not plans_l or not plans_r:
            return {
                "ok": False,
                "skill": "bimanual_pick",
                "message": f"no feasible bimanual grasps (L={len(plans_l)}, R={len(plans_r)})",
                "stats": {"left": stats_l, "right": stats_r},
            }

        ranked_pairs = rank_bimanual_grasp_pairs(plans_l, plans_r, max_pairs=6)
        if not ranked_pairs:
            return {
                "ok": False,
                "skill": "bimanual_pick",
                "message": "no collision-separated left/right grasp pairs",
                "stats": {"left_plans": len(plans_l), "right_plans": len(plans_r)},
            }

        has_ik = callable(getattr(self.port, "ik_check", None))
        ik_kw = {"allow_single_shot": False, "skip_sym_fallback": True, "strict_path": True}

        def _pair_ik_ok(T_pre_l: np.ndarray, T_gr_l: np.ndarray, T_pre_r: np.ndarray, T_gr_r: np.ndarray) -> bool:
            if not has_ik:
                return True
            ik_l = self.port.ik_check([[T_pre_l.tolist(), T_gr_l.tolist()]], arm="left", **ik_kw)
            ik_r = self.port.ik_check([[T_pre_r.tolist(), T_gr_r.tolist()]], arm="right", **ik_kw)
            for resp in (ik_l, ik_r):
                if not isinstance(resp, dict) or not isinstance(resp.get("results"), list) or not resp["results"]:
                    return False
                ch = resp["results"][0]
                if not isinstance(ch, list) or len(ch) < 2 or not all(bool(x.get("reachable")) for x in ch):
                    return False
            return True

        feasible_pairs: List[Tuple[float, GraspPlan, GraspPlan, dict, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
        for pscore, pl, pr, pmeta in ranked_pairs:
            T_pre_l = np.round(np.asarray(pl.T_pre, dtype=np.float64).reshape(4, 4), 5)
            T_gr_l = np.round(np.asarray(pl.T_grasp, dtype=np.float64).reshape(4, 4), 5)
            T_pre_r = np.round(np.asarray(pr.T_pre, dtype=np.float64).reshape(4, 4), 5)
            T_gr_r = np.round(np.asarray(pr.T_grasp, dtype=np.float64).reshape(4, 4), 5)
            if _pair_ik_ok(T_pre_l, T_gr_l, T_pre_r, T_gr_r):
                feasible_pairs.append((pscore, pl, pr, pmeta, T_pre_l, T_gr_l, T_pre_r, T_gr_r))
            if len(feasible_pairs) >= 3:
                break

        if not feasible_pairs:
            return {
                "ok": False,
                "skill": "bimanual_pick",
                "message": f"all {len(ranked_pairs)} paired grasp candidates failed strict dual-arm IK",
                "stats": {"ranked_pairs": len(ranked_pairs)},
            }

        def _sync_step() -> dict:
            if getattr(self.port, "_trajectory_mode", False):
                self.port.step()
            else:
                for _ in range(15):
                    self.port.step()
            return self.port.proprioception()

        def _tcp_ok(
            prop_d: dict,
            side: str,
            T_tgt: np.ndarray,
            tol_m: float,
            max_rot_deg: Optional[float] = 20.0,
        ) -> Tuple[bool, Optional[np.ndarray]]:
            lps = prop_d.get("last_plan_status") if isinstance(prop_d.get("last_plan_status"), dict) else {}
            st_s = str((lps.get(side) or {}).get("status", "")) if isinstance(lps.get(side), dict) else ""
            if st_s == "Fail":
                return False, None
            aa = prop_d.get("arms") if isinstance(prop_d.get("arms"), dict) else {}
            sub = aa.get(side)
            if not isinstance(sub, dict) or sub.get("tcp_root") is None:
                return False, None
            mat = np.asarray(sub["tcp_root"], dtype=np.float64)
            if mat.shape != (4, 4) or not np.all(np.isfinite(mat)):
                return False, None
            err = float(np.linalg.norm(mat[:3, 3] - T_tgt[:3, 3]))
            if err > float(tol_m):
                return False, mat
            if max_rot_deg is not None:
                r_err = float(rot_diff_deg(mat[:3, :3], T_tgt[:3, :3]))
                if (not math.isfinite(r_err)) or r_err > float(max_rot_deg):
                    return False, mat
            return True, mat

        def _retreat_open(T_pre_l: np.ndarray, T_pre_r: np.ndarray) -> None:
            self.port.command({"arms": {"left": {"gripper": "open"}, "right": {"gripper": "open"}}})
            _sync_step()
            self.port.command(
                {
                    "arms": {
                        "left": {"tcp": T_pre_l.tolist(), "gripper": "open"},
                        "right": {"tcp": T_pre_r.tolist(), "gripper": "open"},
                    }
                }
            )
            _sync_step()

        def _check_arm_hold(side: str, obj_s: TrackedObj, gap_m: float, pred_w: float) -> Tuple[bool, str]:
            self.use_arm(side)
            if self._use_port_boolean_hold():
                return self.verify_holding(label=obj_s.label, use_vlm=False)
            overshoot = bool(pred_w > 0.0 and gap_m > max(pred_w + 0.015, 2.0 * pred_w))
            ok_h, src_h = self.verify_holding(label=obj_s.label, use_vlm=True, skip_gap_wide=overshoot)
            if overshoot and src_h != "gap_wide":
                src_h = f"{src_h}_overshoot"
            flush_thr = (
                float(self.embodiment.hold_flush_gap_m)
                if src_h.startswith("eih_vlm")
                else float(self.embodiment.min_hold_gap_m)
            )
            if ok_h and bool(self.embodiment.width_grasp_check_reliable) and gap_m < flush_thr:
                ok_h = False
                src_h = "gap_flush_no_lift"
            return ok_h, src_h

        def _store_arm_held_state(
            side: str,
            tid_s: int,
            obj_s: TrackedObj,
            T_cl: np.ndarray,
            pts_s: np.ndarray,
            grasp_gap_m: Optional[float] = None,
            close_gap_m: Optional[float] = None,
            lift_gap_m: Optional[float] = None,
        ) -> None:
            self.use_arm(side)
            ref_c3 = np.asarray(obj_s.center, dtype=np.float64)
            raw_off = T_cl[:3, :3].T @ (ref_c3 - T_cl[:3, 3])
            obj_max_dim = float(np.max(obj_s.size)) if obj_s.size is not None else 0.10
            raw_off[2] = float(np.clip(raw_off[2], -max(0.10, 0.75 * obj_max_dim), max(0.10, 0.75 * obj_max_dim)))
            self.held_id = tid_s
            self.held_label = obj_s.label
            self.held_size = obj_s.size.copy()
            self.held_obj_offset_tcp = raw_off
            if pts_s is not None and pts_s.shape[0] >= 6:
                sel = np.linspace(0, pts_s.shape[0] - 1, min(64, pts_s.shape[0]), dtype=int)
                self.held_pts_tcp = (pts_s[sel] - T_cl[:3, 3]) @ T_cl[:3, :3]
            else:
                self.held_pts_tcp = None
            axis_tcp, major_xy_tcp, normal_tcp, elong_p, axis_rel = self._compute_held_geometry_in_tcp(pts_s, T_cl)
            self.held_principal_axis_tcp = axis_tcp
            self.held_axis_reliable = bool(axis_rel)
            self.held_major_axis_xy_tcp = major_xy_tcp
            self.held_normal_tcp = normal_tcp
            self.held_elongation = float(elong_p)
            self.held_reoriented = False
            cg = close_gap_m if close_gap_m is not None else grasp_gap_m
            lg = lift_gap_m if lift_gap_m is not None else grasp_gap_m
            self.held_close_gap_m = float(cg) if cg is not None and math.isfinite(float(cg)) else None
            self.held_lift_gap_m = float(lg) if lg is not None and math.isfinite(float(lg)) else None
            self.held_grasp_gap_m = self.held_close_gap_m if self.held_close_gap_m is not None else self.held_lift_gap_m
            self.held_status = "holding"
            self._save_arm_held()

        def _clear_arm_held_state(side: str) -> None:
            self._clear_arm_held(side)

        def _check_closed_holding(side: str, obj_s: TrackedObj, prop_d: dict, pred_w: float) -> Tuple[bool, str, float]:
            gap_m = self._port_finger_gap(prop_d, arm=side)
            if self._use_port_boolean_hold():
                st_b = self._port_gripper_state(prop_d, arm=side)
                h_b, h_h = self._port_holding_bool(prop_d, arm=side)
                if st_b not in ("open", "closed") or h_b is None:
                    return False, "state_unknown", gap_m
                if st_b != "closed":
                    return False, "open", gap_m
                return (True, "port_holding_handle" if h_h else "port_holding", gap_m) if h_b is True else (False, "port_not_holding", gap_m)
            if not math.isfinite(gap_m):
                return False, "gap_missing", float("nan")
            if self._port_gripper_state(prop_d, arm=side) != "closed":
                return False, "open", gap_m
            max_closed_gap = max(0.0, float(self.embodiment.max_width_m) - 0.004)
            if bool(self.embodiment.width_grasp_check_reliable) and gap_m >= max_closed_gap:
                return False, "gap_too_wide_open", gap_m
            ok_h, src_h = _check_arm_hold(side, obj_s, gap_m, pred_w)
            return ok_h, src_h, gap_m

        attempts_log: List[dict] = []
        for idx, (pscore, pl, pr, pmeta, T_pre_l, T_gr_l, T_pre_r, T_gr_r) in enumerate(feasible_pairs, start=1):
            # 1. Open both grippers synchronously.
            self.port.command({"arms": {"left": {"gripper": "open"}, "right": {"gripper": "open"}}})
            _sync_step()
            # 2. Synchronized pre-grasp.
            self.port.command(
                {
                    "arms": {
                        "left": {"tcp": T_pre_l.tolist(), "gripper": "open"},
                        "right": {"tcp": T_pre_r.tolist(), "gripper": "open"},
                    }
                }
            )
            prop_pre = _sync_step()
            ok_pl, _ = _tcp_ok(prop_pre, "left", T_pre_l, 0.05)
            ok_pr, _ = _tcp_ok(prop_pre, "right", T_pre_r, 0.05)
            if not (ok_pl and ok_pr):
                attempts_log.append({"attempt": idx, "stage": "pre_grasp", "ok_l": ok_pl, "ok_r": ok_pr, "pair": pmeta})
                continue
            # 3. Synchronized approach (strict position + orientation check before closing).
            self.port.command(
                {
                    "arms": {
                        "left": {"tcp": T_gr_l.tolist(), "gripper": "open"},
                        "right": {"tcp": T_gr_r.tolist(), "gripper": "open"},
                    }
                }
            )
            prop_app = _sync_step()
            ok_al, mat_al = _tcp_ok(prop_app, "left", T_gr_l, 0.045, max_rot_deg=20.0)
            ok_ar, mat_ar = _tcp_ok(prop_app, "right", T_gr_r, 0.045, max_rot_deg=20.0)
            if not (ok_al and ok_ar and mat_al is not None and mat_ar is not None):
                attempts_log.append({"attempt": idx, "stage": "approach", "ok_l": ok_al, "ok_r": ok_ar, "pair": pmeta})
                _retreat_open(T_pre_l, T_pre_r)
                continue
            # 4. Synchronized close pinned at grasp pose, then verify post-close status/feedback.
            self.port.command(
                {
                    "arms": {
                        "left": {"tcp": T_gr_l.tolist(), "gripper": "close"},
                        "right": {"tcp": T_gr_r.tolist(), "gripper": "close"},
                    }
                }
            )
            prop_cl = _sync_step()
            ok_cl, mat_cl = _tcp_ok(prop_cl, "left", T_gr_l, 0.045, max_rot_deg=20.0)
            ok_cr, mat_cr = _tcp_ok(prop_cl, "right", T_gr_r, 0.045, max_rot_deg=20.0)
            if not (ok_cl and ok_cr and mat_cl is not None and mat_cr is not None):
                attempts_log.append({"attempt": idx, "stage": "close_pose", "ok_l": ok_cl, "ok_r": ok_cr, "pair": pmeta})
                _retreat_open(T_pre_l, T_pre_r)
                continue
            hold_l, hsrc_l, gap_l = _check_closed_holding("left", obj_l, prop_cl, float(pl.width_m))
            hold_r, hsrc_r, gap_r = _check_closed_holding("right", obj_r, prop_cl, float(pr.width_m))
            self._save_grasp_pose_vis(
                T_gr_l, pl.T_grasp, T_pre_l, pl.width_m, obj_l,
                attempt_idx=idx, source=f"bi_l_{pmeta['source_l']}", score=float(pl.score),
                eih_mm=0.0, holding=hold_l, hold_src=hsrc_l, arm="left",
            )
            self._save_grasp_pose_vis(
                T_gr_r, pr.T_grasp, T_pre_r, pr.width_m, obj_r,
                attempt_idx=idx, source=f"bi_r_{pmeta['source_r']}", score=float(pr.score),
                eih_mm=0.0, holding=hold_r, hold_src=hsrc_r, arm="right",
            )
            if not (hold_l and hold_r):
                attempts_log.append({
                    "attempt": idx,
                    "stage": "close_hold",
                    "hold_l": hold_l,
                    "hold_r": hold_r,
                    "hold_src_l": hsrc_l,
                    "hold_src_r": hsrc_r,
                    "close_gap_l_m": _safe_round(gap_l, 5),
                    "close_gap_r_m": _safe_round(gap_r, 5),
                    "pair": pmeta,
                })
                _retreat_open(T_pre_l, T_pre_r)
                continue

            # 5. Optional 2.5cm mini test-lift measured from post-close TCP baseline.
            want_lift = max(0.0, float(lift_dz_m))
            test_dz = min(max(0.0, float(test_lift_dz_m)), want_lift) if want_lift > 0.0 else 0.0
            actual_test_dz = 0.0
            if test_dz > 0.005:
                tl_res = self.dual_arm_move(dz_m=test_dz)
                prop_tl = self.port.proprioception()
                T_tl_l = mat_cl.copy()
                T_tl_l[2, 3] += test_dz
                T_tl_r = mat_cr.copy()
                T_tl_r[2, 3] += test_dz
                tl_ok_l, tl_mat_l = _tcp_ok(prop_tl, "left", T_tl_l, 0.05)
                tl_ok_r, tl_mat_r = _tcp_ok(prop_tl, "right", T_tl_r, 0.05)
                if tl_mat_l is not None and tl_mat_r is not None:
                    actual_test_dz = float(0.5 * (tl_mat_l[2, 3] + tl_mat_r[2, 3]) - 0.5 * (mat_cl[2, 3] + mat_cr[2, 3]))
                hold_tl_l, hsrc_tl_l, _ = _check_closed_holding("left", obj_l, prop_tl, float(pl.width_m))
                hold_tl_r, hsrc_tl_r, _ = _check_closed_holding("right", obj_r, prop_tl, float(pr.width_m))
                if (not tl_res.get("ok")) or (not (tl_ok_l and tl_ok_r and hold_tl_l and hold_tl_r)) or actual_test_dz < 0.010:
                    attempts_log.append({
                        "attempt": idx,
                        "stage": "test_lift",
                        "tl_ok": bool(tl_res.get("ok")),
                        "actual_test_dz_m": round(actual_test_dz, 4),
                        "hold_l": hold_tl_l,
                        "hold_r": hold_tl_r,
                        "hold_src_l": hsrc_tl_l,
                        "hold_src_r": hsrc_tl_r,
                        "pair": pmeta,
                    })
                    # Lower safely back to grasp pose; verify return BEFORE opening grippers.
                    self.port.command(
                        {
                            "arms": {
                                "left": {"tcp": mat_cl.tolist(), "gripper": "close"},
                                "right": {"tcp": mat_cr.tolist(), "gripper": "close"},
                            }
                        }
                    )
                    prop_low = _sync_step()
                    low_ok_l, low_mat_l = _tcp_ok(prop_low, "left", mat_cl, 0.045, max_rot_deg=20.0)
                    low_ok_r, low_mat_r = _tcp_ok(prop_low, "right", mat_cr, 0.045, max_rot_deg=20.0)
                    tl_rise_l = float(tl_mat_l[2, 3] - mat_cl[2, 3]) if tl_mat_l is not None else 0.0
                    tl_rise_r = float(tl_mat_r[2, 3] - mat_cr[2, 3]) if tl_mat_r is not None else 0.0
                    low_drop_l = float(tl_mat_l[2, 3] - low_mat_l[2, 3]) if (tl_mat_l is not None and low_mat_l is not None) else 0.0
                    low_drop_r = float(tl_mat_r[2, 3] - low_mat_r[2, 3]) if (tl_mat_r is not None and low_mat_r is not None) else 0.0
                    low_res_z_l = abs(float(low_mat_l[2, 3] - mat_cl[2, 3])) if low_mat_l is not None else float("inf")
                    low_res_z_r = abs(float(low_mat_r[2, 3] - mat_cr[2, 3])) if low_mat_r is not None else float("inf")
                    desc_ok_l = bool(low_ok_l and low_res_z_l <= 0.008 and (tl_rise_l <= 0.008 or low_drop_l >= 0.5 * tl_rise_l))
                    desc_ok_r = bool(low_ok_r and low_res_z_r <= 0.008 and (tl_rise_r <= 0.008 or low_drop_r >= 0.5 * tl_rise_r))
                    if not (desc_ok_l and desc_ok_r):
                        h_low_l, hsrc_low_l, gap_low_l = _check_closed_holding("left", obj_l, prop_low, float(pl.width_m))
                        h_low_r, hsrc_low_r, gap_low_r = _check_closed_holding("right", obj_r, prop_low, float(pr.width_m))
                        if h_low_l:
                            _store_arm_held_state("left", l_id, obj_l, mat_cl, pts_l)
                        else:
                            _clear_arm_held_state("left")
                        if h_low_r:
                            _store_arm_held_state("right", r_id, obj_r, mat_cr, pts_r)
                        else:
                            _clear_arm_held_state("right")
                        return {
                            "ok": False,
                            "skill": "bimanual_pick",
                            "left_target_id": l_id,
                            "right_target_id": r_id,
                            "holding": bool(h_low_l and h_low_r),
                            "holding_left": h_low_l,
                            "holding_right": h_low_r,
                            "hold_src_l": hsrc_low_l,
                            "hold_src_r": hsrc_low_r,
                            "after_gap_l_m": round(gap_low_l, 5) if math.isfinite(gap_low_l) else None,
                            "after_gap_r_m": round(gap_low_r, 5) if math.isfinite(gap_low_r) else None,
                            "failed_stage": "test_lift_recovery",
                            "attempts": attempts_log,
                            "message": (
                                f"bimanual_pick aborted without opening: return from test_lift incomplete/failed "
                                f"(desc_l={desc_ok_l}, desc_r={desc_ok_r}, res_z={low_res_z_l:.3f}/{low_res_z_r:.3f}m, "
                                f"hold_l={h_low_l}, hold_r={h_low_r})"
                            ),
                        }
                    _retreat_open(T_pre_l, T_pre_r)
                    continue

            # 6. Remaining coordinated lift (sync _arm_held strictly AFTER final lift check).
            rem_dz = want_lift - actual_test_dz if test_dz > 0.005 else want_lift
            lift_res: dict = {"ok": True, "scale": 1.0}
            if rem_dz > 0.005:
                lift_res = self.dual_arm_move(dz_m=rem_dz)
            prop_after = self.port.proprioception()
            hold_la, hsrc_la, gap_la = _check_closed_holding("left", obj_l, prop_after, float(pl.width_m))
            hold_ra, hsrc_ra, gap_ra = _check_closed_holding("right", obj_r, prop_after, float(pr.width_m))
            aa_a = prop_after.get("arms") if isinstance(prop_after.get("arms"), dict) else {}
            mat_la = np.asarray(aa_a["left"]["tcp_root"], dtype=np.float64) if ("left" in aa_a and aa_a["left"].get("tcp_root") is not None) else None
            mat_ra = np.asarray(aa_a["right"]["tcp_root"], dtype=np.float64) if ("right" in aa_a and aa_a["right"].get("tcp_root") is not None) else None
            finite_after = bool(
                mat_la is not None and mat_la.shape == (4, 4) and np.all(np.isfinite(mat_la))
                and mat_ra is not None and mat_ra.shape == (4, 4) and np.all(np.isfinite(mat_ra))
            )
            if finite_after:
                lp_a: Optional[List[float]] = [round(float(v), 3) for v in mat_la[:3, 3]]
                rp_a: Optional[List[float]] = [round(float(v), 3) for v in mat_ra[:3, 3]]
                z_diff: Optional[float] = abs(float(mat_la[2, 3]) - float(mat_ra[2, 3]))
                lift_dz_l = float(mat_la[2, 3] - mat_cl[2, 3])
                lift_dz_r = float(mat_ra[2, 3] - mat_cr[2, 3])
                total_lift_dz = 0.5 * (lift_dz_l + lift_dz_r)
                rot_err_l = float(rot_diff_deg(mat_la[:3, :3], mat_cl[:3, :3]))
                rot_err_r = float(rot_diff_deg(mat_ra[:3, :3], mat_cr[:3, :3]))
                rot_ok = bool(math.isfinite(rot_err_l) and math.isfinite(rot_err_r) and max(rot_err_l, rot_err_r) <= 20.0)
            else:
                lp_a, rp_a, z_diff = None, None, None
                lift_dz_l, lift_dz_r, total_lift_dz = actual_test_dz, actual_test_dz, actual_test_dz
                rot_err_l, rot_err_r, rot_ok = float("inf"), float("inf"), False

            # Store local object geometry in the EXACT frame where obj_l/obj_r and pts_l/pts_r were measured (mat_cl/mat_cr).
            if hold_la:
                _store_arm_held_state("left", l_id, obj_l, mat_cl, pts_l, close_gap_m=gap_l, lift_gap_m=gap_la)
            else:
                _clear_arm_held_state("left")
            if hold_ra:
                _store_arm_held_state("right", r_id, obj_r, mat_cr, pts_r, close_gap_m=gap_r, lift_gap_m=gap_ra)
            else:
                _clear_arm_held_state("right")
            holding_both = bool(hold_la and hold_ra)
            if holding_both:
                self._miss_spots.clear()
                self._invalidated_sticky_ids.add(l_id)
                self._invalidated_sticky_ids.add(r_id)
            reached_l = bool(want_lift <= 0.005 or (finite_after and lift_dz_l >= want_lift - 0.015))
            reached_r = bool(want_lift <= 0.005 or (finite_after and lift_dz_r >= want_lift - 0.015))
            reached_target = bool(reached_l and reached_r)
            lift_ok = bool(lift_res.get("ok")) and holding_both and finite_after and reached_target and rot_ok
            failed_stage: Optional[str] = None
            if not holding_both:
                failed_stage = "lift_hold"
            elif not finite_after:
                failed_stage = "lift_feedback"
            elif not rot_ok:
                failed_stage = "lift_rotation"
            elif not (bool(lift_res.get("ok")) and reached_target):
                failed_stage = "lift_incomplete"
            attempts_log.append({
                "attempt": idx,
                "stage": failed_stage or "done",
                "ok": lift_ok,
                "holding": holding_both,
                "holding_left": hold_la,
                "holding_right": hold_ra,
                "hold_src_l": hsrc_la,
                "hold_src_r": hsrc_ra,
                "pair": pmeta,
                "close_gap_l_m": _safe_round(gap_l, 5),
                "close_gap_r_m": _safe_round(gap_r, 5),
                "after_gap_l_m": _safe_round(gap_la, 5),
                "after_gap_r_m": _safe_round(gap_ra, 5),
                "test_lift_dz_m": round(actual_test_dz, 4),
                "lift_dz_l_m": round(lift_dz_l, 4),
                "lift_dz_r_m": round(lift_dz_r, 4),
                "total_lift_dz_m": round(total_lift_dz, 4),
                "requested_lift_dz_m": round(want_lift, 4),
                "reached_l": reached_l,
                "reached_r": reached_r,
                "reached_requested_target": reached_target,
                "rot_err_l_deg": round(rot_err_l, 2) if math.isfinite(rot_err_l) else None,
                "rot_err_r_deg": round(rot_err_r, 2) if math.isfinite(rot_err_r) else None,
                "lift_ok": lift_ok,
                "left_pos": lp_a,
                "right_pos": rp_a,
                "z_diff_m": round(z_diff, 4) if z_diff is not None else None,
            })
            return {
                "ok": lift_ok,
                "skill": "bimanual_pick",
                "left_target_id": l_id,
                "right_target_id": r_id,
                "holding": holding_both,
                "holding_left": hold_la,
                "holding_right": hold_ra,
                "hold_src_l": hsrc_la,
                "hold_src_r": hsrc_ra,
                "pair_meta": pmeta,
                "close_gap_l_m": _safe_round(gap_l, 5),
                "close_gap_r_m": _safe_round(gap_r, 5),
                "after_gap_l_m": _safe_round(gap_la, 5),
                "after_gap_r_m": _safe_round(gap_ra, 5),
                "pred_width_l_m": round(float(pl.width_m), 5),
                "pred_width_r_m": round(float(pr.width_m), 5),
                "test_lift_dz_m": round(actual_test_dz, 4),
                "lift_dz_l_m": round(lift_dz_l, 4),
                "lift_dz_r_m": round(lift_dz_r, 4),
                "total_lift_dz_m": round(total_lift_dz, 4),
                "requested_lift_dz_m": round(want_lift, 4),
                "reached_l": reached_l,
                "reached_r": reached_r,
                "reached_requested_target": reached_target,
                "rot_err_l_deg": round(rot_err_l, 2) if math.isfinite(rot_err_l) else None,
                "rot_err_r_deg": round(rot_err_r, 2) if math.isfinite(rot_err_r) else None,
                "failed_stage": failed_stage,
                "lift_ok": lift_ok,
                "lift_scale": lift_res.get("scale"),
                "lift_res": lift_res,
                "left_pos": lp_a,
                "right_pos": rp_a,
                "z_diff_m": round(z_diff, 4) if z_diff is not None else None,
                "attempts": attempts_log,
                "message": (
                    f"bimanual_pick L=[{l_id}]({pmeta['source_l']}, w={pl.width_m:.3f}m, gap={gap_l:.3f}->{gap_la:.3f}m, h={hold_la}, dz={lift_dz_l:.3f}m) "
                    f"R=[{r_id}]({pmeta['source_r']}, w={pr.width_m:.3f}m, gap={gap_r:.3f}->{gap_ra:.3f}m, h={hold_ra}, dz={lift_dz_r:.3f}m) "
                    f"req={want_lift:.3f}m reached={reached_target} rot_ok={rot_ok} -> left={lp_a} right={rp_a}"
                ),
            }

        self.port.command({"arms": {"left": {"gripper": "open"}, "right": {"gripper": "open"}}})
        _sync_step()
        return {
            "ok": False,
            "skill": "bimanual_pick",
            "left_target_id": l_id,
            "right_target_id": r_id,
            "attempts": attempts_log,
            "message": f"bimanual_pick failed after {len(feasible_pairs)} paired attempts",
        }

    def dual_arm_move(
        self,
        *,
        dx_m: float = 0.0,
        dy_m: float = 0.0,
        dz_m: float = 0.0,
        inward_y_m: float = 0.0,
    ) -> dict:
        """Translate both arms simultaneously by ``(dx_m, dy_m, dz_m)`` in base frame.

        Optional ``inward_y_m`` converges both arms symmetrically toward the centerline
        (left ``-inward_y_m``, right ``+inward_y_m``), clamped so ``left_y >= 0.04`` and
        ``right_y <= -0.04`` to prevent arm collision.
        """
        if not self._arm_names or len(self._arm_names) < 2:
            return {"ok": False, "skill": "dual_arm_move", "message": "embodiment is not bimanual"}
        if getattr(self, "active_arm", None) and hasattr(self, "_arm_held"):
            self._save_arm_held()
        prop = self.port.proprioception()
        arms_d = prop.get("arms") if isinstance(prop.get("arms"), dict) else {}
        if "left" not in arms_d or "right" not in arms_d:
            return {"ok": False, "skill": "dual_arm_move", "message": "port did not report both arm TCP poses"}
        arm_held_map = getattr(self, "_arm_held", {})
        has_gap_api = callable(getattr(self.port, "finger_gap", None))
        has_st_api = callable(getattr(self.port, "gripper_state", None))
        was_holding: Dict[str, bool] = {}
        for s_chk in ("left", "right"):
            rec_s = arm_held_map.get(s_chk) if isinstance(arm_held_map.get(s_chk), dict) else {}
            if has_st_api and rec_s.get("held_id") is not None:
                st_s = self._port_gripper_state(prop, arm=s_chk)
                if self._use_port_boolean_hold():
                    hb_s, _ = self._port_holding_bool(prop, arm=s_chk)
                    was_holding[s_chk] = bool(st_s == "closed" and hb_s is True)
                elif has_gap_api:
                    gap_s = self._port_finger_gap(prop, arm=s_chk)
                    was_holding[s_chk] = bool(
                        st_s == "closed"
                        and math.isfinite(gap_s)
                        and gap_s > float(self.embodiment.min_hold_gap_m)
                    )
                else:
                    was_holding[s_chk] = False
            else:
                was_holding[s_chk] = False
        T_l0 = np.asarray(arms_d["left"]["tcp_root"], dtype=np.float64).reshape(4, 4)
        T_r0 = np.asarray(arms_d["right"]["tcp_root"], dtype=np.float64).reshape(4, 4)
        inw = float(inward_y_m)
        if inw > 0.0:
            inw_eff = min(inw, max(0.0, float(T_l0[1, 3]) - 0.04), max(0.0, -0.04 - float(T_r0[1, 3])))
        else:
            inw_eff = inw
        delta_l = np.array([float(dx_m), float(dy_m) - inw_eff, float(dz_m)], dtype=np.float64)
        delta_r = np.array([float(dx_m), float(dy_m) + inw_eff, float(dz_m)], dtype=np.float64)
        z_lo = float(self.ws_z_range[0]) + 0.03
        z_hi = float(self.embodiment.z_ceiling_m)
        lo = np.array([float(self.ws_x_range[0]), float(self.ws_y_range[0]), z_lo], dtype=np.float64)
        hi = np.array([float(self.ws_x_range[1]), float(self.ws_y_range[1]), z_hi], dtype=np.float64)

        def _shared_ws_scale(p_l: np.ndarray, d_l: np.ndarray, p_r: np.ndarray, d_r: np.ndarray) -> float:
            s_lim = 1.0
            for p0, d in ((p_l, d_l), (p_r, d_r)):
                for j in range(3):
                    dj = float(d[j])
                    if dj > 1e-9:
                        s_lim = min(s_lim, max(0.0, (float(hi[j]) - float(p0[j])) / dj))
                    elif dj < -1e-9:
                        s_lim = min(s_lim, max(0.0, (float(lo[j]) - float(p0[j])) / dj))
            return max(0.0, float(s_lim))

        has_ik = callable(getattr(self.port, "ik_check", None))

        def _chain_reachable(resp: Any) -> bool:
            if not has_ik:
                return True
            if not isinstance(resp, dict) or resp.get("results") is None:
                return False
            rl = resp.get("results")
            if not isinstance(rl, list) or not rl or not isinstance(rl[0], list) or not rl[0]:
                return False
            return all(bool(step_r.get("reachable")) for step_r in rl[0])

        def _extract_finite_tcp(arms_map: Any, side: str) -> Optional[np.ndarray]:
            if not isinstance(arms_map, dict):
                return None
            sub = arms_map.get(side)
            if not isinstance(sub, dict) or sub.get("tcp_root") is None:
                return None
            try:
                arr = np.asarray(sub["tcp_root"], dtype=np.float64)
            except Exception:
                return None
            if arr.shape != (4, 4) or not np.all(np.isfinite(arr)):
                return None
            return arr

        chosen: Optional[Tuple[np.ndarray, np.ndarray, float]] = None
        dx_relaxes = (0.0, -0.05, -0.10) if float(dz_m) > 0.0 else (0.0,)
        ik_kw = {"allow_single_shot": False, "skip_sym_fallback": True, "strict_path": True}
        ik_error_seen = False
        ws_rejected = 0
        ik_checked = 0
        ik_rejected = 0
        for sc in (1.0, 0.75, 0.5):
            for dx_rel in dx_relaxes:
                shift_x = np.array([float(dx_rel), 0.0, 0.0], dtype=np.float64)
                d_l = sc * delta_l + shift_x
                d_r = sc * delta_r + shift_x
                s_lim = _shared_ws_scale(T_l0[:3, 3], d_l, T_r0[:3, 3], d_r)
                if s_lim < 0.25:
                    ws_rejected += 1
                    continue
                Tl = T_l0.copy()
                Tr = T_r0.copy()
                Tl[:3, 3] = T_l0[:3, 3] + s_lim * d_l
                Tr[:3, 3] = T_r0[:3, 3] + s_lim * d_r
                Tl = np.round(Tl, 5)
                Tr = np.round(Tr, 5)
                two_step = abs(float(Tl[2, 3] - T_l0[2, 3])) > 0.08 and abs(inw) < 1e-4
                if two_step:
                    Tl_mid = T_l0.copy()
                    Tl_mid[:3, 3] = 0.5 * (T_l0[:3, 3] + Tl[:3, 3])
                    Tr_mid = T_r0.copy()
                    Tr_mid[:3, 3] = 0.5 * (T_r0[:3, 3] + Tr[:3, 3])
                    Tl_mid = np.round(Tl_mid, 5)
                    Tr_mid = np.round(Tr_mid, 5)
                    chain_l = [Tl_mid.tolist(), Tl.tolist()]
                    chain_r = [Tr_mid.tolist(), Tr.tolist()]
                else:
                    chain_l = [Tl.tolist()]
                    chain_r = [Tr.tolist()]
                if has_ik:
                    ik_checked += 1
                    ik_l = self.port.ik_check([chain_l], arm="left", **ik_kw)
                    ik_r = self.port.ik_check([chain_r], arm="right", **ik_kw)
                    if (not isinstance(ik_l, dict) or ik_l.get("results") is None) or (
                        not isinstance(ik_r, dict) or ik_r.get("results") is None
                    ):
                        ik_error_seen = True
                        break
                    ok_pair = _chain_reachable(ik_l) and _chain_reachable(ik_r)
                    if not ok_pair:
                        ik_rejected += 1
                else:
                    ok_pair = True
                if ok_pair:
                    chosen = (Tl, Tr, round(sc * s_lim, 3))
                    break
            if chosen is not None or ik_error_seen:
                break
        if chosen is None:
            if ik_error_seen:
                fail_stage = "ik_service_error"
                reason_tag = "ik_check unavailable/error"
            elif ik_checked == 0 and ws_rejected > 0:
                fail_stage = "workspace_limit"
                reason_tag = f"workspace_limit (z_ceiling={z_hi:.3f}m, ws_rejected={ws_rejected}, ik_checked=0)"
            else:
                fail_stage = "ik_unreachable"
                reason_tag = f"unreachable by IK (ik_checked={ik_checked}, ik_rejected={ik_rejected}, ws_rejected={ws_rejected})"
            return {
                "ok": False,
                "skill": "dual_arm_move",
                "failed_stage": fail_stage,
                "ws_rejected": ws_rejected,
                "ik_checked": ik_checked,
                "ik_rejected": ik_rejected,
                "message": f"dual_arm_move delta={[float(dx_m), float(dy_m), float(dz_m)]} inward_y={inw} {reason_tag}",
            }

        T_l, T_r, used_scale = chosen
        if abs(float(T_l[2, 3] - T_l0[2, 3])) > 0.08 and abs(inw) < 1e-4:
            # Lift heavy two-handled objects in 2 smooth synchronized sub-steps.
            Tl_mid = T_l0.copy()
            Tl_mid[:3, 3] = 0.5 * (T_l0[:3, 3] + T_l[:3, 3])
            Tr_mid = T_r0.copy()
            Tr_mid[:3, 3] = 0.5 * (T_r0[:3, 3] + T_r[:3, 3])
            sub_targets = ((np.round(Tl_mid, 5), np.round(Tr_mid, 5)), (T_l, T_r))
        else:
            sub_targets = ((T_l, T_r),)

        def _audit_dual_arm_holding(prop_cur: dict) -> Tuple[List[str], List[str]]:
            lost_l: List[str] = []
            unk_l: List[str] = []
            use_pb = self._use_port_boolean_hold()
            if not (any(was_holding.values()) and has_st_api and (use_pb or has_gap_api)):
                return lost_l, unk_l
            max_w_d = float(self.embodiment.max_width_m)
            flush_d = float(self.embodiment.hold_flush_gap_m)
            for s_chk in ("left", "right"):
                if not was_holding.get(s_chk):
                    continue
                st_e = self._port_gripper_state(prop_cur, arm=s_chk)
                if use_pb:
                    hb_e, _ = self._port_holding_bool(prop_cur, arm=s_chk)
                    if st_e is None or (st_e not in ("open", "closed")) or hb_e is None:
                        unk_l.append(s_chk)
                        if getattr(self, "active_arm", None) == s_chk and getattr(self, "held_id", None) is not None:
                            self.held_status = "unverified"
                            self._save_arm_held()
                        elif hasattr(self, "_arm_held") and isinstance(self._arm_held.get(s_chk), dict) and self._arm_held[s_chk].get("held_id") is not None:
                            self._arm_held[s_chk]["held_status"] = "unverified"
                        continue
                    if st_e == "open" or hb_e is False:
                        lost_l.append(s_chk)
                        self._clear_arm_held(s_chk)
                    continue
                gap_e = self._port_finger_gap(prop_cur, arm=s_chk)
                if st_e is None or (st_e not in ("open", "closed")) or (st_e == "closed" and not math.isfinite(gap_e)):
                    unk_l.append(s_chk)
                    if getattr(self, "active_arm", None) == s_chk and getattr(self, "held_id", None) is not None:
                        self.held_status = "unverified"
                        self._save_arm_held()
                    elif hasattr(self, "_arm_held") and isinstance(self._arm_held.get(s_chk), dict) and self._arm_held[s_chk].get("held_id") is not None:
                        self._arm_held[s_chk]["held_status"] = "unverified"
                    continue
                lost = bool(
                    st_e == "open"
                    or (st_e == "closed" and math.isfinite(gap_e) and (gap_e <= flush_d or gap_e >= max_w_d - 0.005))
                )
                if lost:
                    lost_l.append(s_chk)
                    self._clear_arm_held(s_chk)
            return lost_l, unk_l

        prev_l = T_l0.copy()
        prev_r = T_r0.copy()
        z_skew = 0.0
        lp = [round(float(v), 3) for v in T_l0[:3, 3]]
        rp = [round(float(v), 3) for v in T_r0[:3, 3]]
        hold_lost_arms: List[str] = []
        hold_unknown_arms: List[str] = []
        for step_idx, (Tl_s, Tr_s) in enumerate(sub_targets):
            if step_idx > 0 and has_ik:
                ik_l_s = self.port.ik_check([[Tl_s.tolist()]], arm="left", **ik_kw)
                ik_r_s = self.port.ik_check([[Tr_s.tolist()]], arm="right", **ik_kw)
                if not (_chain_reachable(ik_l_s) and _chain_reachable(ik_r_s)):
                    hl, hu = _audit_dual_arm_holding(self.port.proprioception())
                    hold_lost_arms = sorted(set(hold_lost_arms) | set(hl))
                    hold_unknown_arms = sorted(set(hold_unknown_arms) | set(hu))
                    return {
                        "ok": False,
                        "motion_ok": False,
                        "skill": "dual_arm_move",
                        "stage": f"substep_{step_idx}_preflight",
                        "scale": used_scale,
                        "left_pos": lp,
                        "right_pos": rp,
                        "hold_lost": bool(hold_lost_arms),
                        "hold_lost_arms": hold_lost_arms,
                        "hold_unknown_arms": hold_unknown_arms,
                        "message": f"dual_arm_move substep {step_idx} unreachable from live midpoint",
                    }
            self.port.command(
                {
                    "arms": {
                        "left": {"tcp": Tl_s.tolist()},
                        "right": {"tcp": Tr_s.tolist()},
                    }
                }
            )
            if getattr(self.port, "_trajectory_mode", False):
                self.port.step()
            else:
                for _ in range(15):
                    self.port.step()
            p_step = self.port.proprioception()
            hl_s, hu_s = _audit_dual_arm_holding(p_step)
            hold_lost_arms = sorted(set(hold_lost_arms) | set(hl_s))
            hold_unknown_arms = sorted(set(hold_unknown_arms) | set(hu_s))
            lps = p_step.get("last_plan_status") if isinstance(p_step.get("last_plan_status"), dict) else {}
            l_st = str((lps.get("left") or {}).get("status", "")) if isinstance(lps.get("left"), dict) else ""
            r_st = str((lps.get("right") or {}).get("status", "")) if isinstance(lps.get("right"), dict) else ""
            aa_s = p_step.get("arms") if isinstance(p_step.get("arms"), dict) else {}
            mat_l = _extract_finite_tcp(aa_s, "left")
            mat_r = _extract_finite_tcp(aa_s, "right")
            if l_st == "Fail" or r_st == "Fail":
                lp_s = [round(float(v), 3) for v in (mat_l[:3, 3] if mat_l is not None else prev_l[:3, 3])]
                rp_s = [round(float(v), 3) for v in (mat_r[:3, 3] if mat_r is not None else prev_r[:3, 3])]
                return {
                    "ok": False,
                    "motion_ok": False,
                    "skill": "dual_arm_move",
                    "stage": f"substep_{step_idx}_plan",
                    "scale": used_scale,
                    "left_pos": lp_s,
                    "right_pos": rp_s,
                    "hold_lost": bool(hold_lost_arms),
                    "hold_lost_arms": hold_lost_arms,
                    "hold_unknown_arms": hold_unknown_arms,
                    "message": f"dual_arm_move aborted: IK plan failed ({lps})",
                }
            if mat_l is None or mat_r is None:
                return {
                    "ok": False,
                    "motion_ok": False,
                    "skill": "dual_arm_move",
                    "stage": f"substep_{step_idx}_feedback",
                    "scale": used_scale,
                    "hold_lost": bool(hold_lost_arms),
                    "hold_lost_arms": hold_lost_arms,
                    "hold_unknown_arms": hold_unknown_arms,
                    "message": f"dual_arm_move missing/nonfinite arm feedback at substep {step_idx} (arms={sorted(aa_s.keys())})",
                }
            lp_arr = mat_l[:3, 3]
            rp_arr = mat_r[:3, 3]
            lp = [round(float(v), 3) for v in lp_arr]
            rp = [round(float(v), 3) for v in rp_arr]
            dl_cmd = Tl_s[:3, 3] - prev_l[:3, 3]
            dr_cmd = Tr_s[:3, 3] - prev_r[:3, 3]
            dl_act = lp_arr - prev_l[:3, 3]
            dr_act = rp_arr - prev_r[:3, 3]
            req_l = float(np.linalg.norm(dl_cmd))
            req_r = float(np.linalg.norm(dr_cmd))
            err_l = float(np.linalg.norm(lp_arr - Tl_s[:3, 3]))
            err_r = float(np.linalg.norm(rp_arr - Tr_s[:3, 3]))
            prog_l = float(np.dot(dl_act, dl_cmd) / req_l) if req_l > 0.01 else req_l
            prog_r = float(np.dot(dr_act, dr_cmd) / req_r) if req_r > 0.01 else req_r
            z_skew = abs(float(dl_act[2]) - float(dr_act[2]))
            stalled = (
                (req_l > 0.01 and (err_l > 0.5 * req_l or prog_l < 0.4 * req_l))
                or (req_r > 0.01 and (err_r > 0.5 * req_r or prog_r < 0.4 * req_r))
            )
            if (not math.isfinite(z_skew)) or (not math.isfinite(err_l)) or (not math.isfinite(err_r)) or z_skew > 0.04 or max(err_l, err_r) > 0.045 or stalled:
                return {
                    "ok": False,
                    "motion_ok": False,
                    "skill": "dual_arm_move",
                    "stage": f"substep_{step_idx}_tracking",
                    "scale": used_scale,
                    "left_pos": lp,
                    "right_pos": rp,
                    "z_skew_m": round(z_skew, 4) if math.isfinite(z_skew) else None,
                    "hold_lost": bool(hold_lost_arms),
                    "hold_lost_arms": hold_lost_arms,
                    "hold_unknown_arms": hold_unknown_arms,
                    "message": (
                        f"dual_arm_move skew/error too large at substep {step_idx} "
                        f"(z_skew={z_skew:.3f}m, err_l={err_l:.3f}m/{req_l:.3f}m, err_r={err_r:.3f}m/{req_r:.3f}m)"
                        + (f" hold_lost={hold_lost_arms}" if hold_lost_arms else "")
                    ),
                }
            rot_l = float(rot_diff_deg(mat_l[:3, :3], Tl_s[:3, :3]))
            rot_r = float(rot_diff_deg(mat_r[:3, :3], Tr_s[:3, :3]))
            if (not math.isfinite(rot_l)) or (not math.isfinite(rot_r)) or max(rot_l, rot_r) > 20.0:
                return {
                    "ok": False,
                    "motion_ok": False,
                    "skill": "dual_arm_move",
                    "stage": f"substep_{step_idx}_rotation",
                    "scale": used_scale,
                    "left_pos": lp,
                    "right_pos": rp,
                    "rot_err_l_deg": round(rot_l, 2) if math.isfinite(rot_l) else None,
                    "rot_err_r_deg": round(rot_r, 2) if math.isfinite(rot_r) else None,
                    "hold_lost": bool(hold_lost_arms),
                    "hold_lost_arms": hold_lost_arms,
                    "hold_unknown_arms": hold_unknown_arms,
                    "message": (
                        f"dual_arm_move rotation error too large at substep {step_idx} "
                        f"(rot_l={rot_l:.1f}deg, rot_r={rot_r:.1f}deg)"
                        + (f" hold_lost={hold_lost_arms}" if hold_lost_arms else "")
                    ),
                }
            if hold_lost_arms:
                return {
                    "ok": False,
                    "motion_ok": True,
                    "skill": "dual_arm_move",
                    "stage": f"substep_{step_idx}_hold_lost",
                    "failed_stage": "hold_lost",
                    "scale": used_scale,
                    "left_pos": lp,
                    "right_pos": rp,
                    "z_skew_m": round(z_skew, 4),
                    "hold_lost": True,
                    "hold_lost_arms": hold_lost_arms,
                    "hold_unknown_arms": hold_unknown_arms,
                    "message": f"dual_arm_move stopped at substep {step_idx}: hold_lost={hold_lost_arms}",
                }
            prev_l = mat_l.copy()
            prev_r = mat_r.copy()
        ok_dm = not bool(hold_lost_arms)
        out_dm: Dict[str, Any] = {
            "ok": ok_dm,
            "motion_ok": True,
            "skill": "dual_arm_move",
            "scale": used_scale,
            "left_pos": lp,
            "right_pos": rp,
            "z_skew_m": round(z_skew, 4),
            "hold_lost": bool(hold_lost_arms),
            "hold_lost_arms": hold_lost_arms,
            "hold_unknown_arms": hold_unknown_arms,
            "message": (
                f"dual_arm_move scale={used_scale} -> left={lp} right={rp}"
                + (f" hold_lost={hold_lost_arms}" if hold_lost_arms else "")
            ),
        }
        if hold_lost_arms:
            out_dm["failed_stage"] = "hold_lost"
        return out_dm

    def pour(self, dest_id: int, _allow_base_ik: bool = True) -> dict:
        """Tilt a held container over ``dest_id`` to pour its contents out, keeping hold of the container."""
        held_ok, hold_src = self.verify_holding(label=self.held_label or "", use_vlm=True)
        if not held_ok:
            h_status = self._handle_unheld_before_skill(hold_src)
            out_p0: Dict[str, Any] = {
                "ok": False,
                "skill": "pour",
                "holding": False if h_status == "released" else None,
                "held_status": h_status,
                "hold_src": hold_src,
                "message": (
                    f"holding state unverified before pour ({hold_src}); kept held_id={self.held_id}"
                    if h_status == "unverified"
                    else f"gripper is empty before pour ({hold_src})"
                ),
            }
            if h_status == "unverified":
                out_p0["failed_stage"] = "hold_unverified"
            return out_p0
        if not self.embodiment.orientation_controllable:
            return {"ok": False, "skill": "pour", "message": "embodiment does not support 6-DoF pouring tilt"}
        if dest_id not in self.objects:
            return {"ok": False, "skill": "pour", "message": f"unknown destination id {dest_id}"}

        dest = self.objects[dest_id]
        held_h = float(self.held_size[2]) if self.held_size is not None else 0.06
        held_xy = float(max(self.held_size[0], self.held_size[1])) if self.held_size is not None else 0.10
        if self.embodiment.mobile_base:
            cx_d, cy_d = float(dest.center[0]), float(dest.center[1])
            if abs(cy_d) > 0.28 or cx_d > 0.76 or cx_d < 0.24:
                T_pre_mv = self.port.tcp_pose()
                bg_mv = self._filter_all_arms(self.scene_pts_base, T_pre_mv, holding=True)
                roof_above = False
                roof_z: Optional[float] = None
                if bg_mv.shape[0] > 0:
                    d_xy_mv = np.linalg.norm(bg_mv[:, :2] - T_pre_mv[:2, 3], axis=1)
                    in_z_mv = (bg_mv[:, 2] >= float(T_pre_mv[2, 3]) + 0.04) & (bg_mv[:, 2] <= float(T_pre_mv[2, 3]) + 0.35)
                    roof_pts_mv = bg_mv[(d_xy_mv <= 0.18) & in_z_mv]
                    if roof_pts_mv.shape[0] >= 15:
                        roof_above = True
                        roof_z = float(np.percentile(roof_pts_mv[:, 2], 15))
                rim_z = self._surrounding_rim_z(T_pre_mv[:2, 3], float(T_pre_mv[2, 3]), bg_mv)
                target_lift_z = max(
                    float(T_pre_mv[2, 3]) + 0.14,
                    (float(rim_z) + held_h + 0.10) if rim_z is not None else -1e9,
                    float(dest.top_z) + 0.10,
                )
                z_max_mv = float(self.embodiment.z_ceiling_m) - 0.03
                if roof_above and roof_z is not None:
                    z_max_mv = min(z_max_mv, roof_z - 0.06)
                target_lift_z = min(z_max_mv, target_lift_z)
                if target_lift_z > float(T_pre_mv[2, 3]) + 0.02:
                    T_up_mv = T_pre_mv.copy()
                    T_up_mv[2, 3] = target_lift_z
                    self.port.move_tcp_6dof(T_up_mv, tol_pos=0.025, tol_rot_rad=0.25, step_m=0.065, max_steps_per_wp=26)
        self._maybe_shift_base_for_target(dest)

        off_tcp = self.held_obj_offset_tcp.copy() if self.held_obj_offset_tcp is not None else np.zeros(3, dtype=np.float64)
        T_cur = self.port.tcp_pose()
        R_level_base = level_approach_rotation(T_cur[:3, :3], max_tilt_deg=25.0)
        hover_z = min(float(self.embodiment.z_ceiling_m) - 0.04, float(dest.top_z) + max(0.09, 0.55 * held_xy + 0.04))
        side_off = float(np.clip(0.45 * held_xy + 0.02, 0.04, 0.14))
        z_lo_p = float(self.ws_z_range[0]) + 0.06
        z_hi_p = float(self.embodiment.z_ceiling_m) - 0.02
        up_axis = np.array([0.0, 0.0, 1.0], dtype=np.float64)

        def _make_pose_fn(u_pour: np.ndarray, R_lvl: np.ndarray) -> Callable[[float, float], np.ndarray]:
            axis_tilt = np.cross(up_axis, u_pour)
            def _fn(theta_deg: float, shift_frac: float) -> np.ndarray:
                R_t = _rodrigues_rot(axis_tilt, math.radians(theta_deg)) @ R_lvl
                wo = R_t @ off_tcp
                c_tgt = np.array(
                    [
                        float(dest.center[0]) - (1.0 - shift_frac) * side_off * float(u_pour[0]),
                        float(dest.center[1]) - (1.0 - shift_frac) * side_off * float(u_pour[1]),
                        hover_z,
                    ],
                    dtype=np.float64,
                )
                p_tcp = c_tgt - np.array([float(wo[0]), float(wo[1]), float(np.clip(wo[2], -0.06, 0.04))], dtype=np.float64)
                p_tcp[2] = float(np.clip(p_tcp[2], z_lo_p, z_hi_p))
                T_out = np.eye(4, dtype=np.float64)
                T_out[:3, :3] = R_t
                T_out[:3, 3] = p_tcp
                return T_out
            return _fn

        pour_dirs = (
            np.array([0.0, 1.0, 0.0], dtype=np.float64),
            np.array([0.0, -1.0, 0.0], dtype=np.float64),
            np.array([1.0, 0.0, 0.0], dtype=np.float64),
            np.array([-1.0, 0.0, 0.0], dtype=np.float64),
        )
        yaw_offsets = (0.0, 45.0, -45.0, 90.0, -90.0)
        cand_fns: List[Tuple[Callable[[float, float], np.ndarray], np.ndarray, np.ndarray, np.ndarray]] = []
        chains: List[list] = []
        for u_pour in pour_dirs:
            for yaw_deg in yaw_offsets:
                rad = math.radians(yaw_deg)
                c_y, s_y = math.cos(rad), math.sin(rad)
                Rz = np.array([[c_y, -s_y, 0.0], [s_y, c_y, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
                pfn = _make_pose_fn(u_pour, Rz @ R_level_base)
                t_hov = pfn(0.0, 0.0)
                t_mid = pfn(55.0, 0.45)
                t_pour = pfn(110.0, 0.80)
                cand_fns.append((pfn, t_hov, t_mid, t_pour))
                chains.append([t_hov.tolist(), t_mid.tolist(), t_pour.tolist()])

        chosen_idx: Optional[int] = None
        ik_resp = self.port.ik_check(chains)
        res_list = (ik_resp or {}).get("results") if isinstance(ik_resp, dict) else None
        if isinstance(res_list, list) and len(res_list) == len(cand_fns):
            for i_c, ch_res in enumerate(res_list):
                if len(ch_res) >= 3 and all(bool(p.get("reachable")) for p in ch_res[:3]):
                    chosen_idx = i_c
                    break
            if chosen_idx is None:
                if _allow_base_ik and self.embodiment.mobile_base:
                    fb_chains = [[th, tm, tp] for _fn, th, tm, tp in cand_fns[:4]]
                    if self._solve_base_shifted_ik(fb_chains) is not None:
                        return self.pour(dest_id, _allow_base_ik=False)
                return {
                    "ok": False,
                    "skill": "pour",
                    "dest_id": dest_id,
                    "status": "unreachable",
                    "retried": False,
                    "vlm_reason": "",
                    "message": f"pour pose over [{dest_id}] {dest.label} unreachable by IK",
                }
        else:
            chosen_idx = 0

        pose_fn, T_hover, T_mid_tilt, T_pour = cand_fns[chosen_idx]
        obs_pts = _filter_robot_arm_points(self.scene_pts_base, T_cur, self.embodiment, holding=True)
        if obs_pts.shape[0] > 0:
            obs_pts = extract_background_cloud(obs_pts, dest.pts_base, exclude_radius_m=0.020)
        horiz_r = max(0.07, 0.5 * held_xy + 0.03)
        z_below_hold = max(0.06, min(0.18, held_h + 0.02))
        self.port.move_tcp_collision_free(
            T_hover, obs_pts, horiz_radius_m=horiz_r, z_below_m=z_below_hold, z_above_m=0.14,
            z_ceiling_m=self.embodiment.z_ceiling_m, prefer_high_transit=True, step_m=0.045, tol_pos=0.020,
        )
        T_after_hover = self.port.tcp_pose()
        hover_err_m = float(np.linalg.norm(T_after_hover[:3, 3] - T_hover[:3, 3]))
        hover_reached = bool(hover_err_m <= 0.08)
        if not hover_reached:
            return {
                "ok": False,
                "skill": "pour",
                "dest_id": dest_id,
                "status": "not_executed",
                "failed_stage": "hover_not_reached",
                "motion_ok": False,
                "hover_err_m": round(hover_err_m, 4),
                "max_tilt_deg": 0.0,
                "retried": False,
                "vlm_reason": "",
                "message": f"pour aborted: hover over [{dest_id}] {dest.label} not reached (err={hover_err_m:.3f}m)",
            }
        held_ok, hold_src = self.verify_holding(label=self.held_label or "", use_vlm=True)
        if not held_ok:
            h_status = self._handle_unheld_before_skill(hold_src)
            return {
                "ok": False,
                "skill": "pour",
                "dest_id": dest_id,
                "status": "unverified" if h_status == "unverified" else "slipped",
                "held_status": h_status,
                "failed_stage": "hold_unverified" if h_status == "unverified" else "slipped",
                "motion_ok": False,
                "hover_err_m": round(hover_err_m, 4),
                "max_tilt_deg": 0.0,
                "retried": False,
                "vlm_reason": "",
                "message": f"object slipped/unverified during transit before pour ({hold_src})",
            }

        def _snap(cam: Optional[str]) -> Optional[np.ndarray]:
            if not cam:
                return None
            try:
                return self.capture_raw(cam)["rgb"]
            except Exception:
                return None

        before_w = _snap(self.wrist_camera) if self.enable_dual_view else None
        before_p = _snap(self.primary_camera)
        if before_p is None:
            before_p = self.last_rgb

        R_pre_tilt = T_after_hover[:3, :3].copy()
        self.port.move_tcp_6dof(T_mid_tilt, tol_pos=0.025, tol_rot_rad=0.22, step_m=0.06, max_steps_per_wp=18)
        tilt_mid_deg = float(rot_diff_deg(self.port.tcp_pose()[:3, :3], R_pre_tilt))
        self.port.move_tcp_6dof(T_pour, tol_pos=0.025, tol_rot_rad=0.22, step_m=0.05, max_steps_per_wp=22)
        tilt_pour_deg = float(rot_diff_deg(self.port.tcp_pose()[:3, :3], R_pre_tilt))
        max_tilt_deg = max(tilt_mid_deg, tilt_pour_deg)
        for _ in range(10):
            self.port.step()
        self.port.move_tcp_6dof(T_mid_tilt, tol_pos=0.025, tol_rot_rad=0.22, step_m=0.06, max_steps_per_wp=18)
        self.port.move_tcp_6dof(T_hover, tol_pos=0.025, tol_rot_rad=0.22, step_m=0.06, max_steps_per_wp=18)
        return_rot_err_deg = float(rot_diff_deg(self.port.tcp_pose()[:3, :3], T_hover[:3, :3]))
        motion_ok = bool(hover_reached and max_tilt_deg >= 35.0)
        if not motion_ok:
            return {
                "ok": False,
                "skill": "pour",
                "dest_id": dest_id,
                "status": "not_executed",
                "failed_stage": "tilt_failed",
                "motion_ok": False,
                "hover_err_m": round(hover_err_m, 4),
                "max_tilt_deg": round(max_tilt_deg, 1),
                "return_rot_err_deg": round(return_rot_err_deg, 1),
                "retried": False,
                "vlm_reason": "",
                "message": f"pour tilt failed over [{dest_id}] {dest.label} (max_tilt={max_tilt_deg:.1f}deg < 35deg)",
            }

        still_holding, hold_after_src = self.verify_holding(label=self.held_label or "", use_vlm=True)
        container_slipped = False
        held_lbl = self.held_label or "container"
        if not still_holding:
            hs_after = self._handle_unheld_before_skill(hold_after_src)
            container_slipped = (hs_after == "released")

        after_w = _snap(self.wrist_camera) if self.enable_dual_view else None
        after_p = _snap(self.primary_camera)
        retried = False
        status = "unverified"
        reason = ""
        vlm_res: Optional[dict] = None
        if self.vlm_pour_fn is not None:
            try:
                vlm_res = self.vlm_pour_fn(before_w, after_w, before_p, after_p, held_lbl, dest.label)
            except Exception:
                vlm_res = None
            if isinstance(vlm_res, dict) and vlm_res.get("status") in ("poured", "still_inside", "spilled_outside"):
                status = str(vlm_res["status"])
                reason = str(vlm_res.get("reason") or "")
            if status == "still_inside" and not container_slipped:
                retried = True
                T_deep = pose_fn(130.0, 0.85)
                T_shake = pose_fn(115.0, 0.85)
                self.port.move_tcp_6dof(T_mid_tilt, tol_pos=0.025, tol_rot_rad=0.22, step_m=0.06, max_steps_per_wp=18)
                self.port.move_tcp_6dof(T_deep, tol_pos=0.028, tol_rot_rad=0.25, step_m=0.05, max_steps_per_wp=22)
                for _ in range(6):
                    self.port.step()
                self.port.move_tcp_6dof(T_shake, tol_pos=0.028, tol_rot_rad=0.25, step_m=0.05, max_steps_per_wp=12)
                for _ in range(2):
                    self.port.step()
                self.port.move_tcp_6dof(T_deep, tol_pos=0.028, tol_rot_rad=0.25, step_m=0.05, max_steps_per_wp=14)
                for _ in range(6):
                    self.port.step()
                self.port.move_tcp_6dof(T_mid_tilt, tol_pos=0.025, tol_rot_rad=0.22, step_m=0.06, max_steps_per_wp=18)
                self.port.move_tcp_6dof(T_hover, tol_pos=0.025, tol_rot_rad=0.22, step_m=0.06, max_steps_per_wp=18)
                still_holding2, hold_after_src = self.verify_holding(label=held_lbl, use_vlm=True)
                if not still_holding2:
                    hs_after2 = self._handle_unheld_before_skill(hold_after_src)
                    container_slipped = (hs_after2 == "released")
                after_w = _snap(self.wrist_camera) if self.enable_dual_view else None
                after_p = _snap(self.primary_camera)
                try:
                    vlm_res2 = self.vlm_pour_fn(before_w, after_w, before_p, after_p, held_lbl, dest.label)
                except Exception:
                    vlm_res2 = None
                if isinstance(vlm_res2, dict) and vlm_res2.get("status") in ("poured", "still_inside", "spilled_outside"):
                    status = str(vlm_res2["status"])
                    reason = str(vlm_res2.get("reason") or "")

        ok = bool(status in ("poured", "unverified") and not container_slipped)
        slip_tag = f"; warning: container slipped ({hold_after_src})" if container_slipped else "; still holding container"
        retry_tag = " (after shake retry)" if retried else ""
        reason_tag = f" ({reason})" if reason else ""
        if status == "still_inside":
            msg = f"pour {held_lbl} into [{dest_id}] {dest.label}: contents still inside{retry_tag}{reason_tag}{slip_tag}"
        elif status == "spilled_outside":
            msg = f"pour {held_lbl} into [{dest_id}] {dest.label}: contents spilled outside target{retry_tag}{reason_tag}{slip_tag}"
        else:
            msg = f"poured {held_lbl} into [{dest_id}] {dest.label} [{status}]{retry_tag}{reason_tag}{slip_tag}"
        return {
            "ok": ok,
            "skill": "pour",
            "dest_id": dest_id,
            "status": status,
            "motion_ok": motion_ok,
            "hover_err_m": round(hover_err_m, 4),
            "max_tilt_deg": round(max_tilt_deg, 1),
            "return_rot_err_deg": round(return_rot_err_deg, 1),
            "retried": retried,
            "vlm_reason": reason,
            "container_slipped": container_slipped,
            "message": msg,
        }

    def _try_flip_horizontal_hinged_lid(
        self,
        obj: TrackedObj,
        obj_pts: np.ndarray,
        bg_pts: np.ndarray,
        target_id: int,
    ) -> Optional[dict]:
        """Pure-3D flip primitive for flat tabletop hinged lids/covers (no protruding handle)."""
        if not self.embodiment.orientation_controllable or obj_pts is None or obj_pts.shape[0] < 10:
            return None
        if float(obj.bottom_z) > float(self.ws_z_range[0]) + 0.12:
            return None
        h_obj = float(obj.size[2])
        min_xy = float(min(obj.size[0], obj.size[1]))
        max_xy = float(max(obj.size[0], obj.size[1]))
        if h_obj > 0.095 or min_xy < 0.12 or (max_xy / max(h_obj, 1e-3)) < 2.2:
            return None
        if bg_pts is not None and bg_pts.shape[0] > 0:
            near_bg = np.linalg.norm(bg_pts[:, :2] - obj.center[:2], axis=1) <= 0.18
            tall_bg = int(np.count_nonzero(near_bg & (bg_pts[:, 2] >= float(obj.top_z) + 0.08)))
            if tall_bg >= 25:
                return None

        # Hinge direction u_hinge: minor horizontal PCA axis pointing away from robot base (fallback to radial).
        pts_xy = np.asarray(obj_pts[:, :2], dtype=np.float64)
        c_xy = np.mean(pts_xy, axis=0)
        rel_xy = pts_xy - c_xy
        cov = (rel_xy.T @ rel_xy) / max(float(pts_xy.shape[0]), 1.0)
        evals, evecs = np.linalg.eigh(cov)
        elong = float(math.sqrt(max(float(evals[-1]), 1e-9) / max(float(evals[0]), 1e-9)))
        if elong >= 1.15:
            u_hinge = evecs[:, 0].astype(np.float64)
        else:
            u_hinge = np.asarray(obj.center[:2], dtype=np.float64)
        u_n = float(np.linalg.norm(u_hinge))
        u_hinge = (u_hinge / u_n) if u_n > 1e-6 else np.array([1.0, 0.0], dtype=np.float64)
        if float(np.dot(u_hinge, obj.center[:2])) < 0.0:
            u_hinge = -u_hinge

        projs = rel_xy @ u_hinge
        p05 = float(np.percentile(projs, 5))
        p95 = float(np.percentile(projs, 95))
        lid_len = float(np.clip(p95 - p05, 0.10, 0.28))
        p_lip_xy = c_xy + p05 * u_hinge
        p_hinge_xy = c_xy + p95 * u_hinge
        z_top0 = float(obj.top_z)
        z_seam = float(obj.bottom_z) + 0.45 * h_obj
        z_floor_tip = float(self.ws_z_range[0]) + 0.008
        z_ceil = float(self.embodiment.z_ceiling_m)
        f_zmax = max(0.0, float(self.embodiment.finger_z_max_m))
        u_h3 = np.array([float(u_hinge[0]), float(u_hinge[1]), 0.0], dtype=np.float64)
        z_hat = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        jaw_lat = np.array([-float(u_hinge[1]), float(u_hinge[0]), 0.0], dtype=np.float64)

        def _lid_frame(pitch_down_deg: float) -> np.ndarray:
            pr = math.radians(pitch_down_deg)
            z_app = math.cos(pr) * u_h3 - math.sin(pr) * z_hat
            z_app /= max(float(np.linalg.norm(z_app)), 1e-12)
            x_ax = jaw_lat - float(np.dot(jaw_lat, z_app)) * z_app
            xn = float(np.linalg.norm(x_ax))
            x_ax = (x_ax / xn) if xn > 1e-6 else np.array([0.0, 1.0, 0.0], dtype=np.float64)
            y_ax = np.cross(z_app, x_ax)
            y_ax /= max(float(np.linalg.norm(y_ax)), 1e-12)
            return np.column_stack([x_ax, y_ax, z_app])

        def _port_is_done() -> bool:
            fn = getattr(self.port, "is_done", None)
            if callable(fn):
                try:
                    return bool(fn())
                except Exception:
                    return False
            return False

        def _check_lid_lifted() -> Tuple[bool, float]:
            if _port_is_done():
                return True, z_top0 + 0.15
            if not self.primary_camera:
                return False, z_top0
            try:
                cap = self.capture_raw(self.primary_camera)
                _, pts_now = _unproject_opencv_cloud(
                    cap["depth"], cap["fovy"], cap["T_base_cam_cv"], min_depth=0.05, max_depth=3.0, stride=2
                )
                if pts_now.shape[0] < 10:
                    return False, z_top0
                pts_now = self._filter_all_arms(pts_now, self.port.tcp_pose(), holding=False, header=cap.get("header"))
                d_xy = np.linalg.norm(pts_now[:, :2] - obj.center[:2], axis=1)
                near = pts_now[d_xy <= max(0.14, 0.65 * lid_len)]
                if near.shape[0] < 8:
                    return False, z_top0
                z_after = float(np.percentile(near[:, 2], 96))
                return (z_after >= z_top0 + 0.05), z_after
            except Exception:
                return False, z_top0

        def _retract_and_settle() -> None:
            self.port.set_gripper("open")
            if _port_is_done():
                return
            try:
                T_cur_l = self.port.tcp_pose()
                T_back = T_cur_l.copy()
                T_back[:3, 3] = T_cur_l[:3, 3] - 0.12 * u_h3
                T_back[2, 3] = min(z_ceil - 0.02, float(T_cur_l[2, 3]) + 0.06)
                self.port.move_tcp_6dof(T_back, tol_pos=0.025, tol_rot_rad=0.25, step_m=0.09, max_steps_per_wp=12)
                self.port.step(0.35)
            except Exception:
                pass

        # Attempt 1: closed-fingertip upper-lip scoop (near-level) + upward circular arc.
        R_wedge = _lid_frame(5.0)
        z_app_w = R_wedge[:, 2]
        z_lip_wedge = max(z_floor_tip, z_top0 - min(0.014, 0.32 * h_obj))
        p_tip_pre = np.array([p_lip_xy[0], p_lip_xy[1], z_lip_wedge], dtype=np.float64) - 0.06 * u_h3
        p_tip_in = np.array([p_lip_xy[0], p_lip_xy[1], z_lip_wedge], dtype=np.float64) + 0.025 * u_h3
        T_pre_w = np.eye(4, dtype=np.float64)
        T_pre_w[:3, :3] = R_wedge
        T_pre_w[:3, 3] = p_tip_pre - f_zmax * z_app_w
        T_in_w = np.eye(4, dtype=np.float64)
        T_in_w[:3, :3] = R_wedge
        T_in_w[:3, 3] = p_tip_in - f_zmax * z_app_w

        self.port.set_gripper("close")
        self.port.move_tcp_collision_free(
            T_pre_w, bg_pts, prefer_high_transit=True, z_ceiling_m=z_ceil, step_m=0.09, tol_pos=0.020
        )
        self.port.move_tcp_6dof(T_in_w, tol_pos=0.015, tol_rot_rad=0.18, step_m=0.04, max_steps_per_wp=16)
        p_hinge3 = np.array([float(p_hinge_xy[0]), float(p_hinge_xy[1]), z_top0], dtype=np.float64)
        arc_thetas_1 = (15.0, 35.0, 58.0, 82.0, 105.0)
        max_arc_z = 0.0
        for th_deg in arc_thetas_1:
            if _port_is_done():
                break
            th_r = math.radians(th_deg)
            p_tip_a = p_hinge3 - lid_len * math.cos(th_r) * u_h3 + lid_len * math.sin(th_r) * z_hat
            p_tip_a[2] = min(p_tip_a[2], z_ceil - 0.01)
            pitch_a = max(-35.0, 5.0 - 0.45 * th_deg)
            T_chosen_a: Optional[np.ndarray] = None
            for p_try in (pitch_a, pitch_a + 20.0, pitch_a + 40.0):
                R_a = _lid_frame(p_try)
                T_a = np.eye(4, dtype=np.float64)
                T_a[:3, :3] = R_a
                T_a[:3, 3] = p_tip_a - f_zmax * R_a[:, 2]
                T_a[2, 3] = min(float(T_a[2, 3]), z_ceil - 0.005)
                ik_a = self.port.ik_check([[T_a.tolist()]])
                res_a = (ik_a or {}).get("results") if isinstance(ik_a, dict) else None
                if (res_a is None) or (isinstance(res_a, list) and res_a and res_a[0] and bool(res_a[0][0].get("reachable"))):
                    T_chosen_a = T_a
                    break
            if T_chosen_a is None:
                continue
            self.port.move_tcp_6dof(T_chosen_a, tol_pos=0.022, tol_rot_rad=0.25, step_m=0.06, max_steps_per_wp=14)
            max_arc_z = max(max_arc_z, float(self.port.tcp_pose()[2, 3]))

        _retract_and_settle()
        lifted_1, z_after_1 = _check_lid_lifted()
        if lifted_1:
            return {
                "ok": True,
                "skill": "open",
                "target_id": target_id,
                "mode": "hinged_lid_flip",
                "attempt": 1,
                "pulled_m": round(max(0.0, z_after_1 - z_top0), 4),
                "message": f"flipped [{target_id}] {obj.label} lid open via hinged_lid_flip (dz={z_after_1 - z_top0:.3f}m)",
            }

        # Attempt 2: open-jaw upper front-lip pinch + circular arc flip.
        R_pinch = _lid_frame(30.0)
        p_lip_pinch = np.array([p_lip_xy[0], p_lip_xy[1], max(z_floor_tip + 0.005, z_top0 - 0.006)], dtype=np.float64) + 0.015 * u_h3
        T_pinch_l = np.eye(4, dtype=np.float64)
        T_pinch_l[:3, :3] = R_pinch
        T_pinch_l[:3, 3] = p_lip_pinch
        T_pinch_l = pinch_pose_to_tcp(T_pinch_l, self.embodiment)
        T_pre_l = T_pinch_l.copy()
        T_pre_l[:3, 3] = T_pinch_l[:3, 3] - 0.07 * R_pinch[:, 2]

        self.port.set_gripper("open")
        self.port.move_tcp_collision_free(
            T_pre_l, bg_pts, prefer_high_transit=True, z_ceiling_m=z_ceil, step_m=0.09, tol_pos=0.020
        )
        self.port.move_tcp_6dof(T_pinch_l, tol_pos=0.015, tol_rot_rad=0.18, step_m=0.04, max_steps_per_wp=16)
        self.port.set_gripper("close")
        for th_deg in (20.0, 45.0, 72.0, 100.0, 112.0):
            if _port_is_done():
                break
            th_r = math.radians(th_deg)
            p_p_a = p_hinge3 - lid_len * math.cos(th_r) * u_h3 + lid_len * math.sin(th_r) * z_hat
            p_p_a[2] = min(p_p_a[2], z_ceil - 0.01)
            R_a2 = _lid_frame(max(-25.0, 30.0 - 0.55 * th_deg))
            T_a2 = np.eye(4, dtype=np.float64)
            T_a2[:3, :3] = R_a2
            T_a2[:3, 3] = p_p_a
            T_a2 = pinch_pose_to_tcp(T_a2, self.embodiment)
            T_a2[2, 3] = min(float(T_a2[2, 3]), z_ceil - 0.005)
            ik_a2 = self.port.ik_check([[T_a2.tolist()]])
            res_a2 = (ik_a2 or {}).get("results") if isinstance(ik_a2, dict) else None
            if isinstance(res_a2, list) and res_a2 and res_a2[0] and (not bool(res_a2[0][0].get("reachable"))):
                continue
            self.port.move_tcp_6dof(T_a2, tol_pos=0.022, tol_rot_rad=0.25, step_m=0.06, max_steps_per_wp=14)
        _retract_and_settle()
        lifted_2, z_after_2 = _check_lid_lifted()
        return {
            "ok": bool(lifted_2),
            "skill": "open",
            "target_id": target_id,
            "mode": "hinged_lid_flip",
            "attempt": 2,
            "pulled_m": round(max(0.0, z_after_2 - z_top0), 4),
            "message": (
                f"flipped [{target_id}] {obj.label} lid open via hinged_lid_flip (dz={z_after_2 - z_top0:.3f}m)"
                if lifted_2
                else f"hinged_lid_flip on [{target_id}] {obj.label} did not lift lid (dz={z_after_2 - z_top0:.3f}m)"
            ),
        }

    def open_articulated(
        self,
        target_id: int,
        pull_dist_m: Optional[float] = None,
        _allow_base_ik: bool = True,
        arm: Optional[str] = None,
    ) -> dict:
        """Grasp handle via GraspNet 6-DoF (or outward-normal fallback) and pull with closed-loop 3D compliance."""
        if pull_dist_m is None:
            pull_dist_m = float(np.clip(0.55 * float(self.ws_max_radius_m), 0.45, 0.72))
        if target_id not in self.objects:
            return {"ok": False, "skill": "open", "message": f"unknown target id {target_id}"}
        obj = self.objects[target_id]
        occ_err = self._check_arm_available_for_empty_hand(obj.center, arm=arm, skill="open", allow_auto_switch=True)
        if occ_err is not None:
            return occ_err
        self._maybe_shift_base_for_target(obj)
        obj_pts = self._augment_with_wrist_view(obj)
        bg_pts = extract_background_cloud(self.scene_pts_base, obj_pts, exclude_radius_m=0.015)

        lid_res = self._try_flip_horizontal_hinged_lid(obj, obj_pts, bg_pts, target_id)
        if lid_res is not None:
            return lid_res

        n_out = _estimate_outward_normal_xy(
            obj_pts, obj.center, self.T_base_cam_cv[:3, 3], scene_pts_base=self.scene_pts_base
        )
        bar_axis = _estimate_handle_bar_axis(obj_pts, n_out)

        # Try GraspNet 6-DoF proposals on the handle/drawer region first.
        obj_pts_cv = _world_to_opencv(obj_pts, self.T_base_cam_cv)
        if bool(getattr(self.embodiment, "use_cgn", True)) and self.graspnet is not None:
            raw_cands = self.graspnet.propose(self.scene_pts_cv, obj_pts_cv, self.T_base_cam_cv, score_thresh=0.05)
        else:
            raw_cands = []
        # Filter handle candidates to align approach with inward drawer normal (-n_out) to avoid oblique jamming
        # and require jaw-opening axis (+X) perpendicular to elongated handle bar axis.
        if self.embodiment.orientation_controllable:
            aligned_cands = [
                c for c in raw_cands
                if float(np.dot(c.T_base_tcp[:3, 2], -n_out)) >= 0.45
                and (
                    bar_axis is None
                    or abs(float(np.dot(
                        _tool_rotation_from_tcp(c.T_base_tcp[:3, :3], self.embodiment.R_hand_to_tool)[:, 0],
                        bar_axis,
                    ))) <= 0.72
                )
            ]
        else:
            aligned_cands = list(raw_cands)
        T_cur = self.port.tcp_pose()
        R_cur_tool = _tool_rotation_from_tcp(T_cur[:3, :3], self.embodiment.R_hand_to_tool)
        R_locked_open = R_cur_tool if not self.embodiment.orientation_controllable else None
        plans, stats = plan_6dof_grasps(
            aligned_cands, bg_pts, R_ref=R_cur_tool, R_locked=R_locked_open, ik_check_fn=self.port.ik_check,
            pre_backoff_m=0.06, lift_m=0.0, ik_retry_backoff_m=0.04, ik_retry_lift_m=0.0,
            target_center=obj.center, max_plans=2, embodiment=self.embodiment,
            eval_symmetric_roll=bool(self.embodiment.orientation_controllable),
        )
        stats["aligned_candidates"] = len(aligned_cands)

        def _pick_geo_handle_pair(
            inward_nudge_m: float = 0.0,
        ) -> Optional[Tuple[np.ndarray, np.ndarray, dict]]:
            cand_pairs: List[Tuple[np.ndarray, np.ndarray]] = []
            app_tilt = -n_out + np.array([0.0, 0.0, -0.35], dtype=np.float64)
            for app_ax in (-n_out, app_tilt):
                app_u = app_ax / max(float(np.linalg.norm(app_ax)), 1e-12)
                for R_cand in _make_handle_tool_frames(app_u, bar_axis, self.embodiment.R_hand_to_tool):
                    Tg = np.eye(4, dtype=np.float64)
                    Tg[:3, :3] = R_cand
                    Tg[:3, 3] = obj.center.copy() - float(inward_nudge_m) * n_out
                    Tg = pinch_pose_to_tcp(Tg, self.embodiment)
                    Tp = Tg.copy()
                    Tp[:3, 3] = Tg[:3, 3] - 0.08 * app_u
                    cand_pairs.append((Tp, Tg))
            chains = [[tp.tolist(), tg.tolist()] for tp, tg in cand_pairs]
            ik_resp = self.port.ik_check(chains)
            res_ch = (ik_resp or {}).get("results") if isinstance(ik_resp, dict) else None
            if isinstance(res_ch, list) and len(res_ch) == len(cand_pairs):
                best_item: Optional[Tuple[float, np.ndarray, np.ndarray, dict]] = None
                for pair, cr in zip(cand_pairs, res_ch):
                    if len(cr) >= 2 and bool(cr[0].get("reachable")) and bool(cr[1].get("reachable")):
                        has_p = any("posture_cost" in r for r in cr[:2])
                        p_cost = max(float(r.get("posture_cost", 0.0)) for r in cr[:2]) if has_p else 0.0
                        j_margin = min(float(r.get("joint_margin", 0.0)) for r in cr[:2])
                        manip = min(float(r.get("manipulability", 0.0)) for r in cr[:2])
                        needs_u = any(bool(r.get("needs_unwind")) for r in cr[:2])
                        rank = p_cost - 0.45 * j_margin - 0.25 * min(1.0, manip / 0.06)
                        if best_item is None or rank < best_item[0]:
                            best_item = (
                                rank,
                                pair[0],
                                pair[1],
                                {"posture_cost": p_cost, "joint_margin": j_margin, "needs_unwind": needs_u},
                            )
                if best_item is not None:
                    return best_item[1], best_item[2], best_item[3]
                return None
            return cand_pairs[0][0], cand_pairs[0][1], {"posture_cost": 0.0, "joint_margin": 0.0, "needs_unwind": False}

        # Build grasp attempts: CGN first (+ one geometric inward-nudged retry on flush miss), or pure geometric handle.
        grasp_attempts: List[Tuple[str, np.ndarray, np.ndarray, bool, dict]] = []
        if plans:
            grasp_attempts.append(
                (
                    "graspnet_6dof",
                    plans[0].T_pre.copy(),
                    plans[0].T_grasp.copy(),
                    bool(plans[0].meta.get("needs_unwind")),
                    dict(plans[0].meta or {}),
                )
            )
            geo_retry = _pick_geo_handle_pair(inward_nudge_m=0.015)
            if geo_retry is not None:
                grasp_attempts.append(
                    ("geometric_handle_retry", geo_retry[0], geo_retry[1], bool(geo_retry[2].get("needs_unwind")), geo_retry[2])
                )
        else:
            geo_pair = _pick_geo_handle_pair(inward_nudge_m=0.0)
            if geo_pair is None:
                if _allow_base_ik and self.embodiment.mobile_base:
                    app_u0 = -n_out / max(float(np.linalg.norm(n_out)), 1e-12)
                    fb_chains = []
                    for R_fb in _make_handle_tool_frames(app_u0, bar_axis, self.embodiment.R_hand_to_tool)[:2]:
                        Tg_fb = np.eye(4, dtype=np.float64)
                        Tg_fb[:3, :3] = R_fb
                        Tg_fb[:3, 3] = obj.center.copy()
                        Tp_fb = Tg_fb.copy()
                        Tp_fb[:3, 3] = Tg_fb[:3, 3] - 0.08 * app_u0
                        fb_chains.append([Tp_fb, Tg_fb])
                    if fb_chains and self._solve_base_shifted_ik(fb_chains) is not None:
                        return self.open_articulated(target_id, pull_dist_m=pull_dist_m, _allow_base_ik=False, arm=arm)
                app_u0 = -n_out / max(float(np.linalg.norm(n_out)), 1e-12)
                R0 = _make_handle_tool_frames(app_u0, bar_axis, self.embodiment.R_hand_to_tool)[0]
                Tg0 = np.eye(4, dtype=np.float64)
                Tg0[:3, :3] = R0
                Tg0[:3, 3] = obj.center.copy()
                Tp0 = Tg0.copy()
                Tp0[:3, 3] = Tg0[:3, 3] - 0.08 * app_u0
                geo_pair = (Tp0, Tg0, {"posture_cost": 0.0, "joint_margin": 0.0, "needs_unwind": False})
            grasp_attempts.append(
                ("geometric_handle", geo_pair[0], geo_pair[1], bool(geo_pair[2].get("needs_unwind")), geo_pair[2])
            )

        if _allow_base_ik and self.embodiment.mobile_base and grasp_attempts:
            _m0, lead_pre, lead_grasp, lead_nu, lead_meta = grasp_attempts[0]
            lead_pc = float(lead_meta.get("posture_cost", 0.0))
            lead_jm = float(lead_meta.get("joint_margin", 0.0))
            if lead_pc > 0.24 or (0.0 < lead_jm < 0.07) or lead_nu:
                if self._solve_base_shifted_ik(
                    [[lead_pre, lead_grasp]],
                    current_best_posture=lead_pc if lead_pc > 0.0 else None,
                ) is not None:
                    return self.open_articulated(target_id, pull_dist_m=pull_dist_m, _allow_base_ik=False, arm=arm)

        mode = grasp_attempts[0][0]
        grasped = False
        gap_close = 0.0
        last_unreachable_err: Optional[float] = None
        for att_idx, (att_mode, T_pre, T_grasp, att_needs_unwind, _att_meta) in enumerate(grasp_attempts):
            mode = att_mode
            if self._is_arm_knotted()[0] or att_needs_unwind:
                self.unwind_arm(allow_base_backoff=False)
            self.port.set_gripper("open")
            self.port.move_tcp_collision_free(
                T_pre, bg_pts, prefer_high_transit=True,
                z_ceiling_m=self.embodiment.z_ceiling_m, step_m=0.09, tol_pos=0.020,
            )
            self.port.move_tcp_6dof(T_grasp, tol_pos=0.012, tol_rot_rad=0.15, step_m=0.045, max_steps_per_wp=22)
            grasp_err = float(np.linalg.norm(self.port.tcp_pose()[:3, 3] - T_grasp[:3, 3]))
            if grasp_err > 0.065:
                last_unreachable_err = grasp_err
                if _allow_base_ik and self.embodiment.mobile_base and att_idx == 0:
                    if self._solve_base_shifted_ik([[T_pre, T_grasp]]) is not None:
                        return self.open_articulated(target_id, pull_dist_m=pull_dist_m, _allow_base_ik=False, arm=arm)
                continue
            self.port.set_gripper("close")
            prop_oc = self.port.proprioception()
            if self._use_port_boolean_hold():
                hb_oc, hh_oc = self._port_holding_bool(prop_oc)
                gap_close = self._port_finger_gap(prop_oc)
                if hb_oc is True or hh_oc:
                    grasped = True
                    break
                if not self.embodiment.orientation_controllable:
                    for pdx, pdz in ((0.03, 0.0), (-0.03, 0.0)):
                        self.port.set_gripper("open")
                        T_hp = T_grasp.copy()
                        T_hp[0, 3] = float(np.clip(T_grasp[0, 3] + pdx, self.ws_x_range[0], self.ws_x_range[1]))
                        T_hp[2, 3] = float(np.clip(T_grasp[2, 3] + pdz, self.ws_z_range[0], self.ws_z_range[1]))
                        self.port.move_tcp_6dof(T_hp, tol_pos=0.015, tol_rot_rad=0.25, step_m=0.05, max_steps_per_wp=10)
                        self.port.set_gripper("close")
                        prop_oc = self.port.proprioception()
                        hb_oc, hh_oc = self._port_holding_bool(prop_oc)
                        if hb_oc is True or hh_oc:
                            grasped = True
                            break
                    if grasped:
                        break
            else:
                gap_close = self.port.finger_gap(
                    prop_oc,
                    mode=self.embodiment.finger_qpos_mode,
                    max_width_m=self.embodiment.max_width_m,
                )
                if (not bool(self.embodiment.width_grasp_check_reliable)) or gap_close > float(self.embodiment.hold_flush_gap_m):
                    grasped = True
                    break
            R_miss = self.port.tcp_pose()[:3, :3].copy()
            self.port.set_gripper("open")
            T_back = np.eye(4, dtype=np.float64)
            T_back[:3, :3] = R_miss
            T_back[:3, 3] = self.port.tcp_pose()[:3, 3] + 0.08 * n_out
            self.port.move_tcp_6dof(T_back, tol_pos=0.025, tol_rot_rad=0.25, step_m=0.08, max_steps_per_wp=14)
        if not grasped:
            self._invalidated_sticky_ids.add(target_id)
            obj.sticky_grounded = False
            fail_msg = (
                f"open [{target_id}] {obj.label} via {mode} could not reach handle (err={last_unreachable_err:.3f}m)"
                if last_unreachable_err is not None and gap_close <= 0.0
                else f"open [{target_id}] {obj.label} via {mode} missed handle (gripper closed flush gap={gap_close:.4f}m)"
            )
            return {
                "ok": False,
                "skill": "open",
                "target_id": target_id,
                "mode": mode,
                "pulled_m": 0.0,
                "stats": stats,
                "message": fail_msg,
            }

        p_start = self.port.tcp_pose()[:3, 3].copy()
        R_hold = self.port.tcp_pose()[:3, :3].copy()
        p_prev = p_start.copy()
        pull_dir = n_out.copy()
        R_cur_hold = R_hold.copy()
        pulled = 0.0
        gripped_during_pull = True
        probed_axis = False
        hit_end_stop = False
        z_lo_pull = min(float(self.ws_z_range[0]) + 0.04, float(p_start[2]))
        z_hi_pull = max(float(self.embodiment.z_ceiling_m) - 0.02, float(p_start[2]))
        pull_step_m = 0.06
        n_steps = max(2, int(math.ceil(float(pull_dist_m) / pull_step_m)))
        for step_idx in range(n_steps):
            rem_d = float(pull_dist_m) - pulled
            if rem_d <= 0.015:
                break
            delta_d = min(pull_step_m, rem_d)
            p_tgt = p_prev + delta_d * pull_dir
            p_tgt[2] = float(np.clip(p_tgt[2], z_lo_pull, z_hi_pull))
            T_pull = np.eye(4, dtype=np.float64)
            T_pull[:3, :3] = R_cur_hold
            T_pull[:3, 3] = p_tgt
            reached, _ = self.port.move_tcp_6dof(T_pull, tol_pos=0.018, tol_rot_rad=0.25, step_m=0.06, max_steps_per_wp=14)
            p_now = self.port.tcp_pose()[:3, 3].copy()
            dp = p_now - p_prev
            step_prog = float(np.linalg.norm(dp))
            pulled = float(np.linalg.norm(p_now - p_start))
            prop_on = self.port.proprioception()
            if self._use_port_boolean_hold():
                hb_on, hh_on = self._port_holding_bool(prop_on)
                if not (hb_on is True or hh_on):
                    gripped_during_pull = False
                    break
            else:
                gap_now = self.port.finger_gap(
                    prop_on,
                    mode=self.embodiment.finger_qpos_mode,
                    max_width_m=self.embodiment.max_width_m,
                )
                if bool(self.embodiment.width_grasp_check_reliable) and gap_now <= float(self.embodiment.hold_flush_gap_m):
                    gripped_during_pull = False
                    break
            # If an early straight pull stalls while still gripping, probe free orthogonal axes once.
            if (
                (not probed_axis)
                and step_idx <= 2
                and pulled < 0.12
                and (step_prog < 0.025 or (step_idx == 0 and step_prog < 0.048))
                and gripped_during_pull
                and self.embodiment.orientation_controllable
            ):
                orth_cands: List[np.ndarray] = []
                if pulled < 0.12:
                    if float(p_now[2]) > float(self.ws_z_range[0]) + 0.12:
                        orth_cands.append(np.array([0.0, 0.0, -1.0], dtype=np.float64))
                    if float(p_now[2]) < float(self.embodiment.z_ceiling_m) - 0.12:
                        orth_cands.append(np.array([0.0, 0.0, 1.0], dtype=np.float64))
                lat_xy = np.array([-n_out[1], n_out[0], 0.0], dtype=np.float64)
                lat_n = float(np.linalg.norm(lat_xy))
                if lat_n >= 1e-6:
                    lat_u = lat_xy / lat_n
                    orth_cands.extend([lat_u, -lat_u])
                probe_ok = False
                for orth in orth_cands:
                    cand_dir = 0.5 * pull_dir + 0.5 * orth
                    cd_n = float(np.linalg.norm(cand_dir))
                    if cd_n < 1e-6:
                        continue
                    cand_dir = cand_dir / cd_n
                    p_probe = p_now + pull_step_m * cand_dir
                    p_probe[2] = float(np.clip(p_probe[2], z_lo_pull, z_hi_pull))
                    R_probe = _rot_align_vectors(pull_dir, cand_dir, 0.22) @ R_cur_hold
                    T_probe = np.eye(4, dtype=np.float64)
                    T_probe[:3, :3] = R_probe
                    T_probe[:3, 3] = p_probe
                    self.port.move_tcp_6dof(T_probe, tol_pos=0.020, tol_rot_rad=0.28, step_m=0.06, max_steps_per_wp=14)
                    p_after = self.port.tcp_pose()[:3, 3].copy()
                    prop_op = self.port.proprioception()
                    if self._use_port_boolean_hold():
                        hb_op, hh_op = self._port_holding_bool(prop_op)
                        if not (hb_op is True or hh_op):
                            gripped_during_pull = False
                            break
                    else:
                        gap_probe = self.port.finger_gap(
                            prop_op,
                            mode=self.embodiment.finger_qpos_mode,
                            max_width_m=self.embodiment.max_width_m,
                        )
                        if bool(self.embodiment.width_grasp_check_reliable) and gap_probe <= float(self.embodiment.hold_flush_gap_m):
                            gripped_during_pull = False
                            break
                    probe_prog = float(np.linalg.norm(p_after - p_now))
                    if probe_prog >= 0.020:
                        new_d = (p_after - p_now) / probe_prog
                        R_cur_hold = _rot_align_vectors(pull_dir, new_d, 0.28) @ R_cur_hold
                        pull_dir = new_d
                        p_prev = p_after
                        pulled = max(pulled, float(np.linalg.norm(p_after - p_start)))
                        probed_axis = True
                        probe_ok = True
                        break
                if not gripped_during_pull:
                    break
                if probe_ok:
                    continue
                if step_prog < 0.015:
                    break
            # Stop immediately on drawer/door end-stops so short slides do not waste steps or over-pull.
            if step_idx >= 2 and (step_prog < 0.012 or (not reached and step_prog < 0.018)):
                hit_end_stop = True
                break
            # Unified 3D compliant tangent tracking for pivoting doors (horizontal or vertical hinge axes).
            if step_prog >= 0.018:
                dp_fwd = float(np.dot(dp, pull_dir))
                dp_orth = dp - dp_fwd * pull_dir
                if float(np.linalg.norm(dp_orth)) >= 0.015 and float(np.linalg.norm(dp_orth)) > 0.30 * max(0.01, abs(dp_fwd)):
                    new_dir = 0.5 * pull_dir + 0.5 * (dp / step_prog)
                    nd_n = float(np.linalg.norm(new_dir))
                    if nd_n >= 1e-6:
                        new_dir = new_dir / nd_n
                        if self.embodiment.orientation_controllable:
                            R_cur_hold = _rot_align_vectors(pull_dir, new_dir, 0.32) @ R_cur_hold
                        pull_dir = new_dir
            p_prev = p_now

        # Mobile-base step-back extension when arm hits reach/stall while still firmly gripping handle.
        if (
            self.embodiment.mobile_base
            and gripped_during_pull
            and pulled >= 0.03
            and pulled < float(pull_dist_m) - 0.06
        ):
            total_stepped = 0.0
            base_xy_raw = pull_dir[:2] if float(np.linalg.norm(pull_dir[:2])) >= 0.1 else n_out[:2]
            base_xy_u = base_xy_raw / max(float(np.linalg.norm(base_xy_raw)), 1e-6)
            for _ in range(3):
                if (not gripped_during_pull) or pulled >= float(pull_dist_m) - 0.06 or total_stepped >= 0.40:
                    break
                rem = float(np.clip(float(pull_dist_m) - pulled, 0.08, 0.16))
                if total_stepped + rem > 0.40:
                    rem = 0.40 - total_stepped
                if rem < 0.04:
                    break
                dx_b = float(rem * base_xy_u[0])
                dy_b = float(rem * base_xy_u[1])
                mv = self.move_base_local(dx_b, dy_b, 0.0)
                moved_m = float(mv.get("moved_m", 0.0))
                total_stepped += moved_m
                pulled += moved_m
                prop_om = self.port.proprioception()
                if self._use_port_boolean_hold():
                    hb_om, hh_om = self._port_holding_bool(prop_om)
                    if not (hb_om is True or hh_om):
                        gripped_during_pull = False
                        break
                else:
                    gap_after_mv = self.port.finger_gap(
                        prop_om,
                        mode=self.embodiment.finger_qpos_mode,
                        max_width_m=self.embodiment.max_width_m,
                    )
                    if bool(self.embodiment.width_grasp_check_reliable) and gap_after_mv <= float(self.embodiment.hold_flush_gap_m):
                        gripped_during_pull = False
                        break
                if moved_m < 0.02:
                    break

        stats["probed_axis"] = probed_axis
        stats["final_pull_dir"] = [round(float(x), 3) for x in pull_dir]
        self.port.set_gripper("open")
        T_back = np.eye(4, dtype=np.float64)
        T_back[:3, :3] = R_cur_hold
        p_back = self.port.tcp_pose()[:3, 3] + 0.08 * pull_dir
        p_back[2] = float(np.clip(p_back[2], z_lo_pull, z_hi_pull))
        T_back[:3, 3] = p_back
        self.port.move_tcp_6dof(T_back, tol_pos=0.025, tol_rot_rad=0.25, step_m=0.08, max_steps_per_wp=14)
        if self._is_arm_knotted()[0]:
            self.unwind_arm(allow_base_backoff=True)
        self._invalidated_sticky_ids.add(target_id)
        obj.sticky_grounded = False
        end_tag = " (reached end-stop)" if hit_end_stop else ""
        return {
            "ok": bool(pulled >= 0.04 and (gripped_during_pull or pulled >= 0.10)),
            "skill": "open",
            "target_id": target_id,
            "mode": mode,
            "pulled_m": round(pulled, 3),
            "stats": stats,
            "message": f"open [{target_id}] {obj.label} via {mode} pulled={pulled:.3f}m{end_tag}",
        }

    def push_object(
        self,
        obj: TrackedObj,
        push_dir_xy: Sequence[float],
        distance_m: float = 0.26,
        *,
        contact_z: Optional[float] = None,
        clearance_m: float = 0.045,
        stop_on_stall: bool = True,
        _allow_base_ik: bool = True,
        _retried_backoff: bool = False,
    ) -> dict:
        """General non-prehensile push primitive (upright paddle + overhead-block tilted fallback + IK check)."""
        d_raw = np.asarray(push_dir_xy, dtype=np.float64).ravel()[:2]
        d_norm = float(np.linalg.norm(d_raw))
        if d_norm < 1e-6:
            return {"ok": False, "mode": "none", "pushed_m": 0.0, "message": "push direction norm too small"}
        dirn = d_raw / d_norm
        dirn_3 = np.array([dirn[0], dirn[1], 0.0], dtype=np.float64)

        obj_r_max = 0.5 * float(max(obj.size[0], obj.size[1]))
        pts = np.asarray(obj.pts_base, dtype=np.float64).reshape(-1, 3) if obj.pts_base is not None else np.zeros((0, 3))
        if pts.shape[0] >= 8:
            proj = (pts[:, :2] - obj.center[:2]) @ dirn
            back_proj = float(np.percentile(proj, 5))
            surface_back_dist = float(np.clip(-back_proj, 0.01, max(0.01, obj_r_max)))
        else:
            proj = None
            back_proj = -obj_r_max
            surface_back_dist = max(0.01, obj_r_max)

        face_xy: Optional[np.ndarray] = None
        if contact_z is not None:
            push_z = float(contact_z)
        elif float(obj.size[2]) < 0.045:
            push_z = max(0.008, min(float(obj.center[2]) + 0.006, float(obj.top_z) - 0.002))
        else:
            z_lo = max(0.02, float(obj.bottom_z) + 0.025)
            z_hi = max(0.03, float(obj.top_z) - 0.020)
            if pts.shape[0] >= 8 and proj is not None:
                face_mask = proj <= (back_proj + 0.040)
                if int(np.count_nonzero(face_mask)) >= 4:
                    z_est = float(np.median(pts[face_mask, 2]))
                    face_xy = np.median(pts[face_mask, :2], axis=0)
                else:
                    z_est = float(obj.center[2])
            else:
                z_est = float(obj.center[2])
            push_z = float(np.clip(z_est, min(z_lo, z_hi), max(z_lo, z_hi)))

        max_r = (
            float(self.embodiment.push_max_radius_m)
            if self.embodiment.push_max_radius_m is not None
            else max(0.20, float(self.ws_max_radius_m) - 0.04)
        )
        if face_xy is not None:
            behind_xy = face_xy - dirn * float(clearance_m)
        else:
            behind_xy = obj.center[:2] - dirn * (surface_back_dist + float(clearance_m))
        total_sweep = float(distance_m) + float(clearance_m)
        end_xy = behind_xy + dirn * total_sweep
        if float(np.linalg.norm(behind_xy)) > max_r:
            behind_xy = behind_xy * (max_r / float(np.linalg.norm(behind_xy)))
        if float(np.linalg.norm(end_xy)) > max_r:
            end_xy = end_xy * (max_r / float(np.linalg.norm(end_xy)))

        T_cur = self.port.tcp_pose()
        bg_obs = _filter_robot_arm_points(self.scene_pts_base, T_cur, self.embodiment, holding=False)
        if bg_obs.shape[0] > 0:
            bg_obs = extract_background_cloud(bg_obs, obj.pts_base, exclude_radius_m=0.02)

        has_overhead_block = False
        if bg_obs.shape[0] > 0:
            mid_xy = 0.5 * (behind_xy + end_xy)
            d_b = np.linalg.norm(bg_obs[:, :2] - behind_xy, axis=1)
            d_m = np.linalg.norm(bg_obs[:, :2] - mid_xy, axis=1)
            in_z = (bg_obs[:, 2] >= push_z + 0.05) & (bg_obs[:, 2] <= push_z + 0.38)
            if int(np.count_nonzero(((d_b <= 0.08) | (d_m <= 0.08)) & in_z)) >= 12:
                has_overhead_block = True

        # Upright closed-finger paddle aligns local X perpendicular to push direction.
        R_down = self._default_down_rotation()
        push_ang = math.atan2(float(dirn[1]), float(dirn[0]))
        ref_ang = math.atan2(float(R_down[1, 0]), float(R_down[0, 0]))
        paddle_rad = math.atan2(
            math.sin(push_ang + 0.5 * math.pi - ref_ang),
            math.cos(push_ang + 0.5 * math.pi - ref_ang),
        )

        def _rz(rad: float) -> np.ndarray:
            c, s = math.cos(rad), math.sin(rad)
            return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)

        R_up = _rz(paddle_rad) @ R_down
        R_up_flip = _rz(paddle_rad + math.pi) @ R_down
        R_tilt40 = _make_tool_frame(np.array([dirn[0], dirn[1], -math.tan(math.radians(40.0))], dtype=np.float64))
        R_tilt28 = _make_tool_frame(np.array([dirn[0], dirn[1], -math.tan(math.radians(28.0))], dtype=np.float64))
        R_tilt15 = _make_tool_frame(np.array([dirn[0], dirn[1], -math.tan(math.radians(15.0))], dtype=np.float64))
        cand_specs = (
            [("forward_15", R_tilt15), ("tilted_28", R_tilt28), ("tilted_40", R_tilt40), ("upright_paddle", R_up), ("upright_paddle_flip", R_up_flip)]
            if has_overhead_block
            else [("upright_paddle", R_up), ("upright_paddle_flip", R_up_flip), ("tilted_40", R_tilt40), ("tilted_28", R_tilt28), ("forward_15", R_tilt15)]
        )

        def _build_chain(R_c: np.ndarray, e_xy: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
            T_st = np.eye(4, dtype=np.float64)
            T_st[:3, :3] = R_c
            T_st[:3, 3] = [float(behind_xy[0]), float(behind_xy[1]), push_z]
            T_pr = T_st.copy()
            pre_xy = behind_xy - dirn * 0.045
            if float(np.linalg.norm(pre_xy)) > max_r:
                pre_xy = pre_xy * (max_r / float(np.linalg.norm(pre_xy)))
            T_pr[:3, 3] = [float(pre_xy[0]), float(pre_xy[1]), push_z]
            T_en = T_st.copy()
            T_en[:3, 3] = [float(e_xy[0]), float(e_xy[1]), push_z]
            return T_pr, T_st, T_en

        chains: List[list] = []
        built_cands: List[Tuple[str, np.ndarray, np.ndarray, np.ndarray]] = []
        for m_name, R_c in cand_specs:
            tp, ts, te = _build_chain(R_c, end_xy)
            built_cands.append((m_name, tp, ts, te))
            chains.append([tp.tolist(), ts.tolist(), te.tolist()])

        feasible_cands: List[Tuple[str, np.ndarray, np.ndarray, np.ndarray, bool]] = []
        ik_resp = self.port.ik_check(chains)
        res_list = (ik_resp or {}).get("results") if isinstance(ik_resp, dict) else None

        def _cand_family(m_name: str) -> str:
            return "upright" if m_name.startswith("upright") else "horizontal"

        if isinstance(res_list, list) and len(res_list) == len(built_cands):
            for (m_name, tp, ts, te), ch in zip(built_cands, res_list):
                if len(ch) >= 3 and bool(ch[0].get("reachable")) and bool(ch[1].get("reachable")) and bool(ch[2].get("reachable")):
                    nw = self._ik_chain_needs_unwind(ch[:3])
                    if not feasible_cands:
                        feasible_cands.append((m_name, tp, ts, te, nw))
                    elif len(feasible_cands) < 2 and _cand_family(m_name) != _cand_family(feasible_cands[0][0]):
                        feasible_cands.append((m_name, tp, ts, te, nw))
                        break
            if not feasible_cands:
                short_xy = behind_xy + dirn * (0.65 * total_sweep)
                if float(np.linalg.norm(short_xy)) > max_r:
                    short_xy = short_xy * (max_r / float(np.linalg.norm(short_xy)))
                for (m_name, tp, ts, _te), ch in zip(built_cands, res_list):
                    if len(ch) >= 2 and bool(ch[1].get("reachable")):
                        te_s = ts.copy()
                        te_s[:2, 3] = short_xy
                        nw = self._ik_chain_needs_unwind(ch[:2])
                        if not feasible_cands:
                            feasible_cands.append((m_name, tp, ts, te_s, nw))
                        elif len(feasible_cands) < 2 and _cand_family(m_name) != _cand_family(feasible_cands[0][0]):
                            feasible_cands.append((m_name, tp, ts, te_s, nw))
                            break
            if not feasible_cands:
                if _allow_base_ik and self.embodiment.mobile_base:
                    push_chains = [[tp, ts, te] for _m, tp, ts, te in built_cands]
                    if self._solve_base_shifted_ik(push_chains) is not None:
                        return self.push_object(
                            obj,
                            push_dir_xy,
                            distance_m=distance_m,
                            contact_z=contact_z,
                            clearance_m=clearance_m,
                            stop_on_stall=stop_on_stall,
                            _allow_base_ik=False,
                            _retried_backoff=_retried_backoff,
                        )
                return {"ok": False, "mode": "none", "pushed_m": 0.0, "message": "push start pose unreachable by IK"}
        else:
            m0, tp0, ts0, te0 = built_cands[0]
            feasible_cands.append((m0, tp0, ts0, te0, False))

        chosen_mode, T_pre, T_start, T_end = feasible_cands[0][:4]
        p0 = self.port.tcp_pose()[:3, 3].copy()
        start_err = float("inf")
        reached_start = False
        for c_idx, (c_mode, c_pre, c_start, c_end, c_needs_unwind) in enumerate(feasible_cands):
            chosen_mode, T_pre, T_start, T_end = c_mode, c_pre, c_start, c_end
            if self._is_arm_knotted()[0] or c_needs_unwind:
                self.unwind_arm(allow_base_backoff=False)
            self.port.set_gripper("close")
            self.port.move_tcp_collision_free(
                T_pre,
                bg_obs,
                prefer_high_transit=bool(float(T_cur[2, 3]) > push_z + 0.05) and not has_overhead_block,
                z_ceiling_m=self.embodiment.z_ceiling_m,
                step_m=0.10,
                tol_pos=0.018,
            )
            self.port.move_tcp_6dof(T_start, tol_pos=0.014, tol_rot_rad=0.18, step_m=0.05, max_steps_per_wp=18)
            p0 = self.port.tcp_pose()[:3, 3].copy()
            start_err = float(np.linalg.norm(p0 - T_start[:3, 3]))
            if start_err <= 0.055:
                reached_start = True
                break
            if self._is_arm_knotted()[0]:
                self.unwind_arm(allow_base_backoff=False)
            if (
                c_idx == 0
                and (not _retried_backoff)
                and self.embodiment.mobile_base
                and start_err > 0.12
                and float(behind_xy[0]) < 0.45
            ):
                mv_bk = self.move_base_local(-0.14, 0.0, 0.0)
                if float(mv_bk.get("moved_m", 0.0)) >= 0.03:
                    return self.push_object(
                        obj,
                        push_dir_xy,
                        distance_m=distance_m,
                        contact_z=contact_z,
                        clearance_m=clearance_m,
                        stop_on_stall=stop_on_stall,
                        _allow_base_ik=False,
                        _retried_backoff=True,
                    )
        if not reached_start:
            return {
                "ok": False,
                "mode": chosen_mode,
                "pushed_m": 0.0,
                "message": f"failed to reach push start via {chosen_mode} (err={start_err:.3f}m)",
            }

        self.port.move_tcp_6dof(T_end, tol_pos=0.015, tol_rot_rad=0.22, step_m=0.04, max_steps_per_wp=24)
        p_end = self.port.tcp_pose()[:3, 3].copy()
        pushed = float(np.dot(p_end[:2] - p0[:2], dirn))

        # Horizontal backoff before lifting so the pushed drawer/object is never dragged back out.
        T_back = np.eye(4, dtype=np.float64)
        T_back[:3, :3] = T_end[:3, :3]
        back_p = p_end - 0.055 * dirn_3
        T_back[:3, 3] = back_p
        self.port.move_tcp_6dof(T_back, tol_pos=0.025, tol_rot_rad=0.25, step_m=0.08, max_steps_per_wp=12)
        T_up = T_back.copy()
        T_up[2, 3] = min(float(self.embodiment.z_ceiling_m), float(back_p[2]) + 0.08)
        self.port.move_tcp_6dof(T_up, tol_pos=0.025, tol_rot_rad=0.25, step_m=0.08, max_steps_per_wp=12)

        ok = bool(pushed >= 0.04)
        return {
            "ok": ok,
            "mode": chosen_mode,
            "pushed_m": round(pushed, 3),
            "message": f"push [{obj.id}] {obj.label} via {chosen_mode} pushed={pushed:.3f}m",
        }

    def close_articulated(self, target_id: int, push_dist_m: float = 0.34) -> dict:
        if target_id not in self.objects:
            return {"ok": False, "skill": "close", "message": f"unknown target id {target_id}"}
        obj = self.objects[target_id]
        self._maybe_shift_base_for_target(obj)
        n_out = _estimate_outward_normal_xy(
            obj.pts_base, obj.center, self.T_base_cam_cv[:3, 3], scene_pts_base=self.scene_pts_base
        )
        # Step mobile base back if an open door/drawer front encroaches on the robot's standoff envelope.
        if (
            self.embodiment.mobile_base
            and obj.pts_base is not None
            and len(obj.pts_base) >= 4
            and float(n_out[0]) < -0.25
        ):
            front_x = float(np.percentile(np.asarray(obj.pts_base, dtype=np.float64)[:, 0], 5))
            min_x = float(self.embodiment.base_exclusion_radius_m) + 0.16
            if front_x - 0.09 < min_x:
                dx_back = float(np.clip((front_x - 0.09) - (min_x + 0.06), -0.35, -0.06))
                self.move_base_local(dx_m=dx_back, dy_m=0.0, dyaw_deg=0.0)
        res = self.push_object(obj, -n_out[:2], distance_m=push_dist_m, clearance_m=0.045, stop_on_stall=True)
        self._invalidated_sticky_ids.add(target_id)
        obj.sticky_grounded = False
        return {
            "ok": bool(res["ok"]),
            "skill": "close",
            "target_id": target_id,
            "mode": res["mode"],
            "pushed_m": res["pushed_m"],
            "message": (
                f"close [{target_id}] {obj.label} via {res['mode']} pushed={res['pushed_m']:.3f}m"
                if res["ok"]
                else str(res["message"])
            ),
        }

    def toggle_control(self, target_id: int, state: str = "on", arm: Optional[str] = None) -> dict:
        """Toggle a rotary knob, dial, or switch via pinch+rotate, falling back to tangential sweep."""
        st = "off" if str(state).strip().lower() == "off" else "on"
        skill_name = f"turn_{st}"
        if target_id not in self.objects:
            return {"ok": False, "skill": skill_name, "message": f"unknown target id {target_id}"}
        obj = self.objects[target_id]
        occ_err = self._check_arm_available_for_empty_hand(obj.center, arm=arm, skill=skill_name, allow_auto_switch=True)
        if occ_err is not None:
            return occ_err
        self._maybe_shift_base_for_target(obj)
        max_xy_span = float(max(obj.size[0], obj.size[1]))
        if max_xy_span > 0.15:
            return {
                "ok": False,
                "skill": skill_name,
                "message": (
                    f"[{target_id}] {obj.label} is too wide ({max_xy_span:.2f}m) to be a knob/switch; "
                    "select the smaller knob/dial instead"
                ),
            }
        sign = 1.0 if st == "on" else -1.0
        right_xy, _ = self._horizontal_axes()
        T_cur = self.port.tcp_pose()
        bg_pts = _filter_robot_arm_points(self.scene_pts_base, T_cur, self.embodiment, holding=False)
        if bg_pts.shape[0] > 0:
            bg_pts = extract_background_cloud(bg_pts, obj.pts_base, exclude_radius_m=0.015)

        R0 = T_cur[:3, :3].copy() if not self.embodiment.orientation_controllable else self._default_down_rotation()
        T_pre = np.eye(4, dtype=np.float64)
        T_pre[:3, :3] = R0
        T_pre[:3, 3] = np.array([obj.center[0], obj.center[1], obj.top_z + 0.07], dtype=np.float64)

        # Geometric vertical-face control detection (e.g., latch/lever mounted on a vertical door/panel).
        n_out = _estimate_outward_normal_xy(
            obj.pts_base, obj.center, self.T_base_cam_cv[:3, 3], scene_pts_base=self.scene_pts_base
        )
        n_out_norm = float(np.linalg.norm(n_out[:2]))
        n_out_xy = (n_out[:2] / n_out_norm) if n_out_norm > 1e-6 else np.array([0.0, -1.0], dtype=np.float64)
        t_right_xy = np.array([-n_out_xy[1], n_out_xy[0]], dtype=np.float64)
        is_vertical_face = False
        if bg_pts.shape[0] > 0:
            rel_xy = bg_pts[:, :2] - obj.center[:2]
            proj_back = rel_xy @ (-n_out_xy)
            perp = np.abs(rel_xy @ t_right_xy)
            in_z = (bg_pts[:, 2] >= float(obj.bottom_z) - 0.03) & (bg_pts[:, 2] <= float(obj.top_z) + 0.06)
            back_mask = (proj_back >= 0.01) & (proj_back <= 0.12) & (perp <= 0.08) & in_z
            if int(np.count_nonzero(back_mask)) >= 10:
                z_span_back = float(
                    np.percentile(bg_pts[back_mask, 2], 95) - np.percentile(bg_pts[back_mask, 2], 5)
                )
                # Distinguish vertical-face latches (air in front at bottom_z) from countertop knobs
                # (flat horizontal surface extending forward in front of bottom_z even near a backsplash).
                front_horiz_mask = (
                    (proj_back >= -0.12)
                    & (proj_back <= 0.005)
                    & (perp <= 0.10)
                    & (np.abs(bg_pts[:, 2] - float(obj.bottom_z)) <= 0.025)
                )
                # Only flat/short countertop knobs (<5.5cm tall) are suppressed by a front tabletop;
                # taller door-mounted latches/locks keep vertical_arc_sweep even when low above a table.
                has_front_table = (
                    float(obj.size[2]) < 0.055
                    and int(np.count_nonzero(front_horiz_mask)) >= 8
                )
                is_vertical_face = (z_span_back >= 0.06) and (not has_front_table)

        # Phase A: pinch & rotary twist around world +Z for vertical-axis knobs/dials (6-DoF arms only).
        distant_pitched = False
        if self.embodiment.orientation_controllable and not is_vertical_face:
            T_grip = T_pre.copy()
            T_grip[2, 3] = max(obj.bottom_z + 0.004, obj.top_z - min(0.018, 0.55 * float(obj.size[2])))
            ik_top = self.port.ik_check([[T_pre.tolist(), T_grip.tolist()]])
            res_top = (ik_top or {}).get("results") if isinstance(ik_top, dict) else None
            top_ok = True
            if isinstance(res_top, list) and res_top and len(res_top[0]) >= 2:
                top_ok = bool(res_top[0][0].get("reachable")) and bool(res_top[0][1].get("reachable"))
            if not top_ok:
                dir_in = -n_out_xy
                yaw_in = math.atan2(float(dir_in[1]), float(dir_in[0]))
                ci, si = math.cos(yaw_in), math.sin(yaw_in)
                Rz_in = np.array([[ci, -si, 0.0], [si, ci, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
                R_down_base = self._default_down_rotation()
                fb_pairs: List[Tuple[np.ndarray, np.ndarray, np.ndarray]] = []
                fb_chains_t: List[list] = []
                for pitch_deg in (35.0, 50.0, 65.0):
                    rad_p = math.radians(pitch_deg)
                    cp_p, sp_p = math.cos(-rad_p), math.sin(-rad_p)
                    Ry_p = np.array([[cp_p, 0.0, sp_p], [0.0, 1.0, 0.0], [-sp_p, 0.0, cp_p]], dtype=np.float64)
                    for roll_deg in (0.0, 90.0):
                        rad_r = math.radians(roll_deg)
                        cr_r, sr_r = math.cos(rad_r), math.sin(rad_r)
                        Rz_loc = np.array([[cr_r, -sr_r, 0.0], [sr_r, cr_r, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
                        R_try = Rz_in @ Ry_p @ R_down_base @ Rz_loc
                        T_g_try = T_grip.copy()
                        T_g_try[:3, :3] = R_try
                        T_p_try = T_g_try.copy()
                        T_p_try[:3, 3] = T_g_try[:3, 3] - 0.07 * R_try[:, 2]
                        fb_pairs.append((R_try, T_p_try, T_g_try))
                        fb_chains_t.append([T_p_try.tolist(), T_g_try.tolist()])
                fb_ik = self.port.ik_check(fb_chains_t)
                fb_res_t = (fb_ik or {}).get("results") if isinstance(fb_ik, dict) else None
                if isinstance(fb_res_t, list) and len(fb_res_t) == len(fb_pairs):
                    for (R_try, T_p_try, T_g_try), ch_t in zip(fb_pairs, fb_res_t):
                        if len(ch_t) >= 2 and bool(ch_t[0].get("reachable")) and bool(ch_t[1].get("reachable")):
                            R0 = R_try
                            T_pre = T_p_try
                            T_grip = T_g_try
                            distant_pitched = True
                            break
            self.port.set_gripper("open")
            self.port.move_tcp_collision_free(
                T_pre, bg_pts, prefer_high_transit=True,
                z_ceiling_m=self.embodiment.z_ceiling_m, step_m=0.09, tol_pos=0.018,
            )
            self.port.move_tcp_6dof(
                T_grip, tol_pos=0.010, tol_rot_rad=0.12, step_m=0.04, max_steps_per_wp=16, contact_stop_z=T_grip[2, 3]
            )
            p_grip_act = self.port.tcp_pose()[:3, 3]
            grip_xy_err = float(np.linalg.norm(p_grip_act[:2] - T_grip[:2, 3]))
            grip_z_err = abs(float(p_grip_act[2] - T_grip[2, 3]))
            if grip_xy_err > 0.045 or grip_z_err > 0.055:
                return {
                    "ok": False,
                    "skill": skill_name,
                    "target_id": target_id,
                    "mode": "pinch_rotate",
                    "failed_stage": "approach_failed",
                    "grip_err_m": round(float(np.linalg.norm(p_grip_act - T_grip[:3, 3])), 4),
                    "xy_err_m": round(grip_xy_err, 4),
                    "z_err_m": round(grip_z_err, 4),
                    "message": (
                        f"{skill_name} [{target_id}] {obj.label} approach failed "
                        f"(xy_err={grip_xy_err:.3f}m, z_err={grip_z_err:.3f}m); skipped pinch/rotate"
                    ),
                }
            self.port.set_gripper("close")
            if self.is_holding():
                T_hold = self.port.tcp_pose()
                p_hold = T_hold[:3, 3].copy()
                R_hold = T_hold[:3, :3].copy()
                for deg in (sign * 45.0, sign * 90.0):
                    rad = math.radians(deg)
                    c_y, s_y = math.cos(rad), math.sin(rad)
                    Rz = np.array([[c_y, -s_y, 0.0], [s_y, c_y, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
                    T_rot = np.eye(4, dtype=np.float64)
                    T_rot[:3, :3] = Rz @ R_hold
                    T_rot[:3, 3] = p_hold
                    self.port.move_tcp_6dof(T_rot, tol_pos=0.018, tol_rot_rad=0.15, step_m=0.05, max_steps_per_wp=14)
                T_rot_after = self.port.tcp_pose()
                R_delta_rot = T_rot_after[:3, :3] @ R_hold.T
                actual_rot_deg = math.degrees(
                    math.atan2(
                        float(R_delta_rot[1, 0] - R_delta_rot[0, 1]),
                        float(R_delta_rot[0, 0] + R_delta_rot[1, 1]),
                    )
                )
                signed_prog_deg = float(sign) * actual_rot_deg
                rot_err_deg = abs(float(sign) * 90.0 - actual_rot_deg)
                self.port.set_gripper("open")
                self.port.move_tcp_6dof(T_pre, tol_pos=0.022, tol_rot_rad=0.25, step_m=0.08, max_steps_per_wp=14)
                rot_ok = bool(signed_prog_deg >= 25.0)
                out_pr_rot: Dict[str, Any] = {
                    "ok": rot_ok,
                    "skill": skill_name,
                    "target_id": target_id,
                    "mode": "pinch_rotate",
                    "actual_rot_deg": round(actual_rot_deg, 1),
                    "rot_err_deg": round(rot_err_deg, 1),
                    "message": (
                        f"{skill_name} [{target_id}] {obj.label} via pinch_rotate "
                        f"(tool_rot={actual_rot_deg:+.1f}deg, req={int(sign * 90)}deg)"
                    ),
                }
                if not rot_ok:
                    out_pr_rot["failed_stage"] = "rotation_failed"
                return out_pr_rot
            self.port.move_tcp_6dof(T_pre, tol_pos=0.022, tol_rot_rad=0.20, step_m=0.08, max_steps_per_wp=14)
        else:
            self.port.set_gripper("close")

        # Phase B1: front-approach arc sweep in the vertical face plane for wall/door-mounted latches/levers.
        if is_vertical_face:
            if obj.pts_base is not None and obj.pts_base.shape[0] >= 5:
                front_off = float(np.percentile((obj.pts_base[:, :2] - obj.center[:2]) @ n_out_xy, 75))
            else:
                front_off = 0.015
            lever_xy = obj.center[:2] + (front_off - 0.008) * n_out_xy
            z_lo = float(self.ws_z_range[0]) + 0.02
            z_hi = float(self.embodiment.z_ceiling_m)
            if st == "off":
                p_start = np.array(
                    [lever_xy[0] + 0.035 * t_right_xy[0], lever_xy[1] + 0.035 * t_right_xy[1], float(np.clip(obj.top_z + 0.025, z_lo, z_hi))],
                    dtype=np.float64,
                )
                p_mid = np.array(
                    [lever_xy[0] + 0.025 * t_right_xy[0], lever_xy[1] + 0.025 * t_right_xy[1], float(np.clip(obj.center[2] - 0.055, z_lo, z_hi))],
                    dtype=np.float64,
                )
                p_end = np.array(
                    [lever_xy[0] - 0.045 * t_right_xy[0], lever_xy[1] - 0.045 * t_right_xy[1], float(np.clip(obj.center[2] - 0.115, z_lo, z_hi))],
                    dtype=np.float64,
                )
            else:
                finger_len = abs(float(self.embodiment.finger_z_min_m))
                lever_xy_up = obj.center[:2] + front_off * n_out_xy
                z_lo_up = max(0.025, float(self.ws_z_range[0]) + 0.04)
                if self.embodiment.orientation_controllable and float(obj.size[2]) < 0.065:
                    # Compact side-mounted lever on 6-DoF arms (e.g. faucet handle): sweep tightly centered through lever.
                    z_start = float(np.clip(obj.bottom_z - 0.015, z_lo_up, obj.center[2]))
                    z_mid = float(np.clip(obj.center[2], z_lo_up, z_hi))
                    z_end = float(np.clip(obj.top_z + 0.035, z_mid, z_hi))
                    p_start = np.array(
                        [lever_xy_up[0] - 0.035 * t_right_xy[0], lever_xy_up[1] - 0.035 * t_right_xy[1], z_start],
                        dtype=np.float64,
                    )
                    p_mid = np.array(
                        [lever_xy_up[0] + 0.035 * t_right_xy[0], lever_xy_up[1] + 0.035 * t_right_xy[1], z_mid],
                        dtype=np.float64,
                    )
                    p_end = np.array(
                        [lever_xy_up[0] + 0.065 * t_right_xy[0], lever_xy_up[1] + 0.065 * t_right_xy[1], z_end],
                        dtype=np.float64,
                    )
                else:
                    z_start = float(np.clip(obj.bottom_z + 0.015 - finger_len, z_lo_up, obj.bottom_z - 0.015))
                    z_mid = float(np.clip(z_start + 0.030, z_lo_up, z_hi))
                    z_end = float(np.clip(obj.top_z - 0.040, z_mid + 0.04, z_hi))
                    p_start = np.array(
                        [lever_xy_up[0] - 0.055 * t_right_xy[0], lever_xy_up[1] - 0.055 * t_right_xy[1], z_start],
                        dtype=np.float64,
                    )
                    p_mid = np.array(
                        [lever_xy_up[0] + 0.060 * t_right_xy[0], lever_xy_up[1] + 0.060 * t_right_xy[1], z_mid],
                        dtype=np.float64,
                    )
                    p_end = np.array(
                        [lever_xy_up[0] + 0.105 * t_right_xy[0], lever_xy_up[1] + 0.105 * t_right_xy[1], z_end],
                        dtype=np.float64,
                    )
            p_pre = p_start + np.array([0.085 * n_out_xy[0], 0.085 * n_out_xy[1], 0.0], dtype=np.float64)
            p_ret = p_end + np.array([0.085 * n_out_xy[0], 0.085 * n_out_xy[1], 0.0], dtype=np.float64)

            def _pose(p: np.ndarray, R_use: Optional[np.ndarray] = None) -> np.ndarray:
                T_p = np.eye(4, dtype=np.float64)
                T_p[:3, :3] = R0 if R_use is None else R_use
                T_p[:3, 3] = p
                return T_p

            if self.embodiment.orientation_controllable:
                ik_v = self.port.ik_check([[_pose(p_pre).tolist(), _pose(p_start).tolist(), _pose(p_end).tolist()]])
                rv = (ik_v or {}).get("results") if isinstance(ik_v, dict) else None
                v_ok = True
                if isinstance(rv, list) and rv and len(rv[0]) >= 3:
                    v_ok = all(bool(item.get("reachable")) for item in rv[0][:3])
                if not v_ok:
                    dir_in = -n_out_xy
                    yaw_in = math.atan2(float(dir_in[1]), float(dir_in[0]))
                    ci, si = math.cos(yaw_in), math.sin(yaw_in)
                    Rz_in = np.array([[ci, -si, 0.0], [si, ci, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
                    R_down_base = self._default_down_rotation()
                    fb_R: List[np.ndarray] = []
                    fb_chains_v: List[list] = []
                    for pitch_deg in (35.0, 50.0, 65.0):
                        rad_p = math.radians(pitch_deg)
                        cp_p, sp_p = math.cos(-rad_p), math.sin(-rad_p)
                        Ry_p = np.array([[cp_p, 0.0, sp_p], [0.0, 1.0, 0.0], [-sp_p, 0.0, cp_p]], dtype=np.float64)
                        R_try = Rz_in @ Ry_p @ R_down_base
                        fb_R.append(R_try)
                        fb_chains_v.append([_pose(p_pre, R_try).tolist(), _pose(p_start, R_try).tolist(), _pose(p_end, R_try).tolist()])
                    fb_ik_v = self.port.ik_check(fb_chains_v)
                    fb_rv = (fb_ik_v or {}).get("results") if isinstance(fb_ik_v, dict) else None
                    if isinstance(fb_rv, list) and len(fb_rv) == len(fb_R):
                        for R_try, ch_v in zip(fb_R, fb_rv):
                            if len(ch_v) >= 3 and all(bool(item.get("reachable")) for item in ch_v[:3]):
                                R0 = R_try
                                break

            self.port.move_tcp_collision_free(
                _pose(p_pre), bg_pts, prefer_high_transit=True, z_ceiling_m=z_hi, step_m=0.09, tol_pos=0.018,
            )
            self.port.move_tcp_6dof(_pose(p_start), tol_pos=0.012, tol_rot_rad=0.18, step_m=0.045, max_steps_per_wp=18)
            p_at_start = np.asarray(self.port.tcp_pose()[:3, 3], dtype=np.float64).copy()
            err_start = float(np.linalg.norm(p_at_start - p_start))
            self.port.move_tcp_6dof(_pose(p_mid), tol_pos=0.014, tol_rot_rad=0.20, step_m=0.035, max_steps_per_wp=20)
            self.port.move_tcp_6dof(_pose(p_end), tol_pos=0.014, tol_rot_rad=0.20, step_m=0.035, max_steps_per_wp=22)
            p_at_end = np.asarray(self.port.tcp_pose()[:3, 3], dtype=np.float64).copy()
            sweep_vec = p_end - p_start
            sweep_len = float(np.linalg.norm(sweep_vec))
            proj_sweep = float(np.dot(p_at_end - p_at_start, sweep_vec / sweep_len)) if sweep_len > 1e-4 else 0.0
            self.port.move_tcp_6dof(_pose(p_ret), tol_pos=0.022, tol_rot_rad=0.25, step_m=0.08, max_steps_per_wp=14)
            self.port.set_gripper("open")
            reached_start = bool(err_start <= 0.045)
            min_sweep = min(0.030, max(0.015, 0.35 * sweep_len))
            swept_ok = bool(reached_start and proj_sweep >= min_sweep)
            contact_stopped = bool(reached_start and (0.015 <= proj_sweep < min_sweep))
            stage_v = None if swept_ok else ("start_unreachable" if not reached_start else ("no_motion" if abs(proj_sweep) < 0.010 else "sweep_incomplete"))
            out_v: Dict[str, Any] = {
                "ok": swept_ok,
                "skill": skill_name,
                "target_id": target_id,
                "mode": "vertical_arc_sweep",
                "reached_start": reached_start,
                "err_start_m": round(err_start, 4),
                "swept_m": round(proj_sweep, 4),
                "contact_stopped": contact_stopped,
                "message": (
                    f"{skill_name} [{target_id}] {obj.label} via vertical_arc_sweep "
                    f"(swept={proj_sweep:.3f}m, err_start={err_start:.3f}m)"
                    + (f" stage={stage_v}" if stage_v else "")
                ),
            }
            if stage_v is not None:
                out_v["failed_stage"] = stage_v
            return out_v

        # Phase B2: closed-gripper horizontal tangential sweep for flush knobs/levers/switches.
        s_xy = sign * right_xy
        z_sw = max(obj.bottom_z + 0.005, obj.top_z - min(0.012, 0.4 * float(obj.size[2])))
        T_sw_start = np.eye(4, dtype=np.float64)
        T_sw_start[:3, :3] = R0
        T_sw_start[:3, 3] = np.array(
            [obj.center[0] - 0.045 * s_xy[0], obj.center[1] - 0.045 * s_xy[1], z_sw], dtype=np.float64
        )
        T_sw_pre = T_sw_start.copy()
        T_sw_end = T_sw_start.copy()
        T_sw_end[:3, 3] = np.array(
            [obj.center[0] + 0.055 * s_xy[0], obj.center[1] + 0.055 * s_xy[1], z_sw], dtype=np.float64
        )
        T_sw_lift = T_sw_end.copy()
        if distant_pitched:
            T_sw_pre[:3, 3] = T_sw_start[:3, 3] - 0.06 * R0[:, 2]
            T_sw_lift[:3, 3] = T_sw_end[:3, 3] - 0.07 * R0[:, 2]
        else:
            T_sw_pre[2, 3] = obj.top_z + 0.06
            T_sw_lift[2, 3] = obj.top_z + 0.08

        if self.embodiment.orientation_controllable:
            self.port.move_tcp_6dof(T_sw_pre, tol_pos=0.020, tol_rot_rad=0.20, step_m=0.08, max_steps_per_wp=14)
        else:
            self.port.move_tcp_collision_free(
                T_sw_pre, bg_pts, prefer_high_transit=True,
                z_ceiling_m=self.embodiment.z_ceiling_m, step_m=0.09, tol_pos=0.020,
            )
        self.port.move_tcp_6dof(
            T_sw_start, tol_pos=0.012, tol_rot_rad=0.15, step_m=0.045, max_steps_per_wp=16, contact_stop_z=z_sw
        )
        p_sw_start = np.asarray(self.port.tcp_pose()[:3, 3], dtype=np.float64).copy()
        err_sw_start = float(np.linalg.norm(p_sw_start - T_sw_start[:3, 3]))
        self.port.move_tcp_6dof(T_sw_end, tol_pos=0.015, tol_rot_rad=0.20, step_m=0.035, max_steps_per_wp=16)
        p_sw_end = np.asarray(self.port.tcp_pose()[:3, 3], dtype=np.float64).copy()
        sw_vec = T_sw_end[:3, 3] - T_sw_start[:3, 3]
        sw_len = float(np.linalg.norm(sw_vec))
        proj_sw = float(np.dot(p_sw_end - p_sw_start, sw_vec / sw_len)) if sw_len > 1e-4 else 0.0
        self.port.move_tcp_6dof(T_sw_lift, tol_pos=0.022, tol_rot_rad=0.25, step_m=0.08, max_steps_per_wp=14)
        self.port.set_gripper("open")
        reached_sw_start = bool(err_sw_start <= 0.045)
        min_sw = min(0.030, max(0.015, 0.35 * sw_len))
        sw_ok = bool(reached_sw_start and proj_sw >= min_sw)
        sw_contact = bool(reached_sw_start and (0.015 <= proj_sw < min_sw))
        stage_sw = None if sw_ok else ("start_unreachable" if not reached_sw_start else ("no_motion" if abs(proj_sw) < 0.010 else "sweep_incomplete"))
        out_sw: Dict[str, Any] = {
            "ok": sw_ok,
            "skill": skill_name,
            "target_id": target_id,
            "mode": "tangential_sweep",
            "reached_start": reached_sw_start,
            "err_start_m": round(err_sw_start, 4),
            "swept_m": round(proj_sw, 4),
            "contact_stopped": sw_contact,
            "message": (
                f"{skill_name} [{target_id}] {obj.label} via tangential_sweep "
                f"(swept={proj_sw:.3f}m, err_start={err_sw_start:.3f}m)"
                + (f" stage={stage_sw}" if stage_sw else "")
            ),
        }
        if stage_sw is not None:
            out_sw["failed_stage"] = stage_sw
        return out_sw

    def reach(self, target_id: int, close_gripper: bool = True, arm: Optional[str] = None) -> dict:
        """Move TCP directly to a target object or visual goal marker center."""
        if target_id not in self.objects:
            return {"ok": False, "skill": "reach", "message": f"unknown target id {target_id}"}
        obj = self.objects[target_id]
        self._select_bimanual_arm_for_point(obj.center, arm=arm)
        T_cur = self.port.tcp_pose()
        R_tgt = (
            T_cur[:3, :3].copy()
            if not self.embodiment.orientation_controllable
            else level_approach_rotation(T_cur[:3, :3], max_tilt_deg=40.0)
        )
        T_tgt = np.eye(4, dtype=np.float64)
        T_tgt[:3, :3] = R_tgt
        T_tgt[:3, 3] = np.asarray(obj.center, dtype=np.float64).copy()
        T_pre = T_tgt.copy()
        T_pre[2, 3] = min(
            float(self.embodiment.z_ceiling_m),
            max(float(obj.top_z) + 0.08, float(obj.center[2]) + 0.08),
        )
        bg_obs = _filter_robot_arm_points(self.scene_pts_base, T_cur, self.embodiment, holding=False)
        if bg_obs.shape[0] > 0:
            bg_obs = extract_background_cloud(bg_obs, obj.pts_base, exclude_radius_m=0.020)
        if close_gripper:
            self.port.set_gripper("close")
        self.port.move_tcp_collision_free(
            T_pre,
            bg_obs,
            prefer_high_transit=True,
            z_ceiling_m=self.embodiment.z_ceiling_m,
            step_m=0.09,
            tol_pos=0.020,
        )
        self.port.move_tcp_6dof(T_tgt, tol_pos=0.012, tol_rot_rad=0.18, step_m=0.05, max_steps_per_wp=24)
        for _ in range(2):
            self.port.step()
        p_now = self.port.tcp_pose()[:3, 3]
        dist_err = float(np.linalg.norm(p_now - T_tgt[:3, 3]))
        ok = bool(dist_err <= 0.045)
        return {
            "ok": ok,
            "skill": "reach",
            "target_id": target_id,
            "err_m": round(dist_err, 4),
            "message": f"reach [{target_id}] {obj.label} err={dist_err:.3f}m",
        }

    def push_to(self, target_id: int, dest_id: int) -> dict:
        """Non-prehensile push of ``target_id`` toward ``dest_id`` in the horizontal plane."""
        if target_id not in self.objects:
            return {"ok": False, "skill": "push_to", "message": f"unknown target id {target_id}"}
        if dest_id not in self.objects:
            return {"ok": False, "skill": "push_to", "message": f"unknown destination id {dest_id}"}
        if int(target_id) == int(dest_id):
            return {
                "ok": False,
                "skill": "push_to",
                "target_id": target_id,
                "dest_id": dest_id,
                "failed_stage": "same_target_and_dest",
                "pushed_m": 0.0,
                "message": f"push_to refused: target_id and dest_id are identical ({target_id})",
            }
        obj = self.objects[target_id]
        dest = self.objects[dest_id]
        vec_xy = dest.center[:2] - obj.center[:2]
        dist = float(np.linalg.norm(vec_xy))
        if dist < 0.015:
            return {
                "ok": True,
                "skill": "push_to",
                "target_id": target_id,
                "dest_id": dest_id,
                "pushed_m": 0.0,
                "message": f"push_to [{target_id}] {obj.label} already at [{dest_id}] {dest.label}",
            }
        res = self.push_object(
            obj,
            vec_xy,
            distance_m=float(np.clip(dist + 0.02, 0.06, 0.45)),
            clearance_m=0.045,
        )
        self._invalidated_sticky_ids.add(target_id)
        obj.sticky_grounded = False
        return {
            "ok": bool(res["ok"]),
            "skill": "push_to",
            "target_id": target_id,
            "dest_id": dest_id,
            "mode": res.get("mode"),
            "pushed_m": res.get("pushed_m", 0.0),
            "message": (
                f"push_to [{target_id}] {obj.label} -> [{dest_id}] {dest.label} "
                f"via {res.get('mode')} pushed={res.get('pushed_m', 0.0):.3f}m"
                if res["ok"]
                else str(res["message"])
            ),
        }

    def press(
        self,
        target_id: int,
        direction: str = "auto",
        _allow_base_ik: bool = True,
        arm: Optional[str] = None,
    ) -> dict:
        """Press a button/handle either downward (``down``) or horizontally (``push``)."""
        if target_id not in self.objects:
            return {"ok": False, "skill": "press", "message": f"unknown target id {target_id}"}
        obj = self.objects[target_id]
        self._select_bimanual_arm_for_point(obj.center, arm=arm)
        self._maybe_shift_base_for_target(obj)
        raw_dir = str(direction or "auto").strip().lower()
        dir_aliases = {
            "top": "down",
            "topdown": "down",
            "vertical": "down",
            "side": "push",
            "forward": "push",
            "horizontal": "push",
            "in": "push",
        }
        norm_dir = dir_aliases.get(raw_dir, raw_dir)
        if norm_dir not in ("down", "push", "auto"):
            norm_dir = "auto"

        T_cur = self.port.tcp_pose()
        bg_obs = _filter_robot_arm_points(self.scene_pts_base, T_cur, self.embodiment, holding=False)
        if bg_obs.shape[0] > 0:
            bg_obs = extract_background_cloud(bg_obs, obj.pts_base, exclude_radius_m=0.015)

        n_out = _estimate_outward_normal_xy(
            obj.pts_base, obj.center, self.T_base_cam_cv[:3, 3], scene_pts_base=self.scene_pts_base
        )
        n_xy_norm = float(np.linalg.norm(n_out[:2]))
        n_out_u = np.array([n_out[0] / max(1e-6, n_xy_norm), n_out[1] / max(1e-6, n_xy_norm), 0.0], dtype=np.float64)
        has_back_wall = False
        if bg_obs.shape[0] > 0 and float(obj.bottom_z) > float(self.ws_z_range[0]) + 0.08:
            rel_xy = bg_obs[:, :2] - obj.center[:2]
            proj_back = rel_xy @ (-n_out_u[:2])
            perp = np.abs(rel_xy @ np.array([-n_out_u[1], n_out_u[0]], dtype=np.float64))
            in_z = (bg_obs[:, 2] >= float(obj.bottom_z) - 0.03) & (bg_obs[:, 2] <= float(obj.top_z) + 0.04)
            mask_back = (proj_back >= -0.01) & (proj_back <= 0.12) & (perp <= 0.08) & in_z
            back_pts = int(np.count_nonzero(mask_back))
            if back_pts >= 10:
                bz = bg_obs[mask_back, 2]
                z_span_back = float(np.percentile(bz, 95) - np.percentile(bz, 5))
                has_back_wall = z_span_back >= 0.06
        if norm_dir == "auto":
            norm_dir = "push" if has_back_wall else "down"

        if norm_dir == "push":
            # 6-DoF forward-pitched button/panel push so the palm clears door handles and pushes along -n_out.
            if self.embodiment.orientation_controllable and (
                has_back_wall or raw_dir in ("push", "side", "forward", "horizontal", "in")
            ):
                push_xy = -n_out_u[:2]
                yaw = math.atan2(float(push_xy[1]), float(push_xy[0]))
                cy, sy = math.cos(yaw), math.sin(yaw)
                Rz = np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
                R_base_down = self._default_down_rotation()
                def _count_static_box_hits(T_tcp: np.ndarray, pts_base: np.ndarray) -> int:
                    if pts_base is None or pts_base.shape[0] == 0:
                        return 0
                    R_tool = _tool_rotation_from_tcp(T_tcp[:3, :3], self.embodiment.R_hand_to_tool)
                    pts_t = (pts_base - T_tcp[:3, 3]) @ R_tool
                    hits = 0
                    for _bname, bmin, bmax in self.embodiment.static_boxes:
                        lo = np.asarray(bmin, dtype=np.float64)
                        hi = np.asarray(bmax, dtype=np.float64)
                        inside = np.all((pts_t >= lo) & (pts_t <= hi), axis=1)
                        hits += int(np.count_nonzero(inside))
                    return hits

                cands_p: List[Tuple[Tuple[int, int, int], np.ndarray, np.ndarray, np.ndarray, float, float]] = []
                for pitch_deg in (80.0, 70.0):
                    rad = math.radians(pitch_deg)
                    cp, sp = math.cos(-rad), math.sin(-rad)
                    Ry = np.array([[cp, 0.0, sp], [0.0, 1.0, 0.0], [-sp, 0.0, cp]], dtype=np.float64)
                    for roll_deg in (0.0, 90.0, -90.0):
                        rad_r = math.radians(roll_deg)
                        cr_r, sr_r = math.cos(rad_r), math.sin(rad_r)
                        Rz_loc = np.array([[cr_r, -sr_r, 0.0], [sr_r, cr_r, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
                        R_fwd = Rz @ Ry @ R_base_down @ Rz_loc
                        T_pre_f = np.eye(4, dtype=np.float64)
                        T_pre_f[:3, :3] = R_fwd
                        T_pre_f[:3, 3] = np.asarray(obj.center, dtype=np.float64) + 0.12 * n_out_u
                        T_prs_f = T_pre_f.copy()
                        T_prs_f[:3, 3] = np.asarray(obj.center, dtype=np.float64) - 0.03 * n_out_u
                        T_mid_f = T_pre_f.copy()
                        T_mid_f[:3, 3] = 0.5 * (T_pre_f[:3, 3] + T_prs_f[:3, 3])
                        T_ret_f = T_pre_f.copy()
                        T_ret_f[:3, 3] = np.asarray(obj.center, dtype=np.float64) + 0.18 * n_out_u
                        hits = _count_static_box_hits(T_prs_f, bg_obs) + _count_static_box_hits(T_mid_f, bg_obs)
                        rank = (hits, 0 if roll_deg == 0.0 else 1, 0 if pitch_deg == 80.0 else 1)
                        cands_p.append((rank, T_pre_f, T_prs_f, T_ret_f, pitch_deg, roll_deg))
                cands_p.sort(key=lambda item: item[0])
                chosen: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray, float, float]] = None
                ik_resp = self.port.ik_check([[tp.tolist(), tq.tolist(), tr.tolist()] for _rk, tp, tq, tr, _p, _r in cands_p])
                res_l = (ik_resp or {}).get("results") if isinstance(ik_resp, dict) else None
                if isinstance(res_l, list) and len(res_l) == len(cands_p):
                    for (_rk, T_pre_f, T_prs_f, T_ret_f, pitch_deg, roll_deg), ch_p in zip(cands_p, res_l):
                        if len(ch_p) >= 2 and bool(ch_p[0].get("reachable")) and bool(ch_p[1].get("reachable")):
                            T_ret_use = T_ret_f if (len(ch_p) >= 3 and bool(ch_p[2].get("reachable"))) else T_pre_f
                            chosen = (T_pre_f, T_prs_f, T_ret_use, pitch_deg, roll_deg)
                            break
                if chosen is None and cands_p and _allow_base_ik and self.embodiment.mobile_base:
                    if self._solve_base_shifted_ik([[c[1], c[2]] for c in cands_p[:2]]) is not None:
                        return self.press(target_id, direction=direction, _allow_base_ik=False, arm=arm)
                if chosen is not None:
                    T_pre_f, T_prs_f, T_ret_f, pitch_deg, roll_deg = chosen
                    self.port.set_gripper("close")
                    self.port.move_tcp_collision_free(
                        T_pre_f,
                        bg_obs,
                        prefer_high_transit=False,
                        z_ceiling_m=self.embodiment.z_ceiling_m,
                        step_m=0.09,
                        tol_pos=0.018,
                    )
                    p_start = self.port.tcp_pose()[:3, 3].copy()
                    self.port.move_tcp_6dof(
                        T_prs_f, tol_pos=0.010, tol_rot_rad=0.18, step_m=0.06, max_steps_per_wp=22
                    )
                    for _ in range(2):
                        self.port.step()
                    p_end = self.port.tcp_pose()[:3, 3].copy()
                    pushed_m = max(0.0, float(np.dot(p_end - p_start, -n_out_u)))
                    err_end = float(np.linalg.norm(p_end - T_prs_f[:3, 3]))
                    press_ok = bool(pushed_m >= 0.02 or err_end <= 0.04)
                    self.port.move_tcp_6dof(
                        T_ret_f, tol_pos=0.022, tol_rot_rad=0.22, step_m=0.08, max_steps_per_wp=14
                    )
                    out_pr: Dict[str, Any] = {
                        "ok": press_ok,
                        "skill": "press",
                        "target_id": target_id,
                        "direction": "push",
                        "mode": "forward_pitch_press",
                        "pitch_deg": pitch_deg,
                        "roll_deg": roll_deg,
                        "pushed_m": round(pushed_m, 4),
                        "message": f"press [{target_id}] {obj.label} (push, forward_pitch={pitch_deg:.0f}deg, roll={roll_deg:.0f}deg) pushed={pushed_m:.3f}m",
                    }
                    if not press_ok:
                        out_pr["failed_stage"] = "no_motion"
                    return out_pr
            res = self.push_object(obj, -n_out_u[:2], distance_m=0.10, clearance_m=0.045)
            return {
                "ok": bool(res["ok"]),
                "skill": "press",
                "target_id": target_id,
                "direction": "push",
                "mode": res.get("mode"),
                "pushed_m": res.get("pushed_m", 0.0),
                "message": (
                    f"press [{target_id}] {obj.label} (push) pushed={res.get('pushed_m', 0.0):.3f}m"
                    if res["ok"]
                    else str(res["message"])
                ),
            }

        R_down = self._default_down_rotation()
        R_tgt = T_cur[:3, :3].copy() if not self.embodiment.orientation_controllable else R_down
        cx, cy = float(obj.center[0]), float(obj.center[1])
        z_pre_p = min(float(self.embodiment.z_ceiling_m), float(obj.top_z) + 0.08)
        z_prs_p = max(float(self.ws_z_range[0]), min(float(obj.center[2]) - 0.03, float(obj.bottom_z)))

        down_cands: List[Tuple[np.ndarray, np.ndarray]] = []
        if self.embodiment.orientation_controllable:
            for yaw_off in (0.0, 30.0, -30.0, 60.0, -60.0, 90.0, -90.0):
                rad_y = math.radians(yaw_off)
                cy_o, sy_o = math.cos(rad_y), math.sin(rad_y)
                Rz_o = np.array([[cy_o, -sy_o, 0.0], [sy_o, cy_o, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
                T_pre_y = np.eye(4, dtype=np.float64)
                T_pre_y[:3, :3] = Rz_o @ R_tgt
                T_pre_y[:3, 3] = [cx, cy, z_pre_p]
                T_prs_y = T_pre_y.copy()
                T_prs_y[2, 3] = z_prs_p
                down_cands.append((T_pre_y, T_prs_y))
        else:
            T_pre0 = np.eye(4, dtype=np.float64)
            T_pre0[:3, :3] = R_tgt
            T_pre0[:3, 3] = [cx, cy, z_pre_p]
            T_prs0 = T_pre0.copy()
            T_prs0[2, 3] = z_prs_p
            down_cands.append((T_pre0, T_prs0))
        if self.embodiment.orientation_controllable:
            dir_to_obj = np.array([cx, cy], dtype=np.float64)
            dn = float(np.linalg.norm(dir_to_obj))
            if dn > 1e-4:
                yaw_d = math.atan2(float(dir_to_obj[1]), float(dir_to_obj[0]))
                cy_d, sy_d = math.cos(yaw_d), math.sin(yaw_d)
                Rz_d = np.array([[cy_d, -sy_d, 0.0], [sy_d, cy_d, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
                for pitch_deg in (25.0, 40.0):
                    rad_pd = math.radians(pitch_deg)
                    cp_d, sp_d = math.cos(-rad_pd), math.sin(-rad_pd)
                    Ry_d = np.array([[cp_d, 0.0, sp_d], [0.0, 1.0, 0.0], [-sp_d, 0.0, cp_d]], dtype=np.float64)
                    R_pd = Rz_d @ Ry_d @ R_down
                    T_pr_d = np.eye(4, dtype=np.float64)
                    T_pr_d[:3, :3] = R_pd
                    T_pr_d[:3, 3] = [cx, cy, z_pre_p]
                    T_ps_d = T_pr_d.copy()
                    T_ps_d[2, 3] = z_prs_p
                    down_cands.append((T_pr_d, T_ps_d))

        T_pre, T_press = down_cands[0]
        down_ik_ok = True
        ik_d = self.port.ik_check([[tp.tolist(), tq.tolist()] for tp, tq in down_cands], stop_on_first_reachable=True)
        res_d = (ik_d or {}).get("results") if isinstance(ik_d, dict) else None
        if isinstance(res_d, list) and len(res_d) == len(down_cands):
            down_ik_ok = False
            for (tp, tq), ch_d in zip(down_cands, res_d):
                if len(ch_d) >= 2 and bool(ch_d[0].get("reachable")) and bool(ch_d[1].get("reachable")):
                    T_pre, T_press = tp, tq
                    down_ik_ok = True
                    break
        if (not down_ik_ok) and _allow_base_ik and self.embodiment.mobile_base:
            if self._solve_base_shifted_ik([[T_pre, T_press]]) is not None:
                return self.press(target_id, direction=direction, _allow_base_ik=False, arm=arm)
        if not down_ik_ok:
            return {
                "ok": False,
                "skill": "press",
                "target_id": target_id,
                "direction": "down",
                "pressed_dz_m": 0.0,
                "err_m": round(float(np.linalg.norm(T_cur[:3, 3] - T_press[:3, 3])), 4),
                "failed_stage": "ik_unreachable",
                "message": f"press [{target_id}] {obj.label} (down) refused: no reachable IK pose",
            }

        self.port.set_gripper("close")
        self.port.move_tcp_collision_free(
            T_pre,
            bg_obs,
            prefer_high_transit=True,
            z_ceiling_m=self.embodiment.z_ceiling_m,
            step_m=0.09,
            tol_pos=0.018,
        )
        z_start = float(self.port.tcp_pose()[2, 3])
        self.port.move_tcp_6dof(T_press, tol_pos=0.012, tol_rot_rad=0.18, step_m=0.035, max_steps_per_wp=24)
        for _ in range(2):
            self.port.step()
        p_bottom = self.port.tcp_pose()[:3, 3].copy()
        pressed_dz = max(0.0, z_start - float(p_bottom[2]))
        err = float(np.linalg.norm(p_bottom - T_press[:3, 3]))
        self.port.move_tcp_6dof(T_pre, tol_pos=0.022, tol_rot_rad=0.20, step_m=0.08, max_steps_per_wp=14)
        ok = bool(pressed_dz >= 0.015 and err <= 0.08)
        out_pd: Dict[str, Any] = {
            "ok": ok,
            "skill": "press",
            "target_id": target_id,
            "direction": "down",
            "pressed_dz_m": round(pressed_dz, 4),
            "err_m": round(err, 4),
            "message": f"press [{target_id}] {obj.label} (down) dz={pressed_dz:.3f}m err={err:.3f}m",
        }
        if not ok:
            out_pd["failed_stage"] = "no_motion" if pressed_dz < 0.015 else "insufficient_progress"
        return out_pd
