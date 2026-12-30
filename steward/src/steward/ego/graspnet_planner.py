"""Contact-GraspNet 6-DoF grasp planning, gripper OBB collision checking, IK filtering,
and 3D point-cloud collision-aware waypoint planning for Steward's ``UniversalEgoRuntime``.

Activated when ``STEWARD_GRASPNET_URL`` is set. All geometry is general 3D robotics
(no task- or object-specific heuristics).
"""
from __future__ import annotations

import io
import json
import math
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Callable, List, Optional, Sequence, Tuple

import numpy as np
from scipy.spatial import cKDTree

from steward.ego.gripper_mesh import CollisionMeshTuple, get_gripper_mesh_collider
from steward.math3d import matrix_from_quat

# Proper rotation mapping OpenCV camera coords (x right, y down, z forward)
# into Steward camera coords (x forward, y left, z up). det == +1.
R_ST_FROM_CV = np.array(
    [
        [0.0, 0.0, 1.0],
        [-1.0, 0.0, 0.0],
        [0.0, -1.0, 0.0],
    ],
    dtype=np.float64,
)

# C2 parallel-jaw symmetry flip around gripper approach axis (+Z).
_R_FLIP_Z = np.diag([-1.0, -1.0, 1.0])


@dataclass(frozen=True)
class EmbodimentSpec:
    """Data-driven embodiment limits and gripper envelope for cross-simulator portability."""

    name: str = "panda_6dof"
    max_width_m: float = 0.080
    finger_thick_m: float = 0.018
    dof: int = 6
    mobile_base: bool = False
    bimanual: bool = False
    arms: Tuple[str, ...] = ()
    bimanual_shared_y_band_m: Optional[Tuple[float, float]] = None
    low_object_top_down_ratio: float = 0.0
    ws_x_range: Tuple[float, float] = (0.06, 0.95)
    ws_max_radius_m: float = 0.98
    ws_z_range: Tuple[float, float] = (-0.15, 0.62)
    z_ceiling_m: float = 0.45
    min_hold_gap_m: float = 0.008
    base_exclusion_radius_m: float = 0.24
    base_exclusion_z_min_m: float = 0.04
    shoulder_z_m: float = 0.36
    arm_shoulder_y_m: float = 0.0
    tcp_exclusion_radius_m: float = 0.14
    forearm_capsule_radius_m: float = 0.11
    ws_y_range: Tuple[float, float] = (-0.98, 0.98)
    orientation_controllable: bool = True
    width_grasp_check_reliable: bool = True
    hold_feedback_mode: str = "finger_gap"
    use_cgn: bool = True
    finger_qpos_mode: str = "opening_sum"
    control_dt_s: float = 0.05
    R_hand_to_tool: Optional[Tuple[Tuple[float, float, float], ...]] = None
    gripper_type: str = "parallel_jaw"
    finger_y_half_m: float = 0.012
    finger_z_min_m: float = -0.045
    finger_z_max_m: float = 0.012
    finger_open_clearance_m: float = 0.012
    flange_to_pinch_m: float = 0.0
    pinch_center_z_m: float = 0.0
    wrist_cam_crop_bottom_frac: float = 0.12
    extra_cameras: Tuple[str, ...] = ()
    ws_inner_radius_m: float = 0.16
    inspect_margin_m: float = 0.12
    push_max_radius_m: Optional[float] = None
    default_down_rotation: Tuple[Tuple[float, float, float], ...] = (
        (0.0, 1.0, 0.0),
        (1.0, 0.0, 0.0),
        (0.0, 0.0, -1.0),
    )
    hold_wide_gap_m: float = 0.015
    hold_flush_gap_m: float = 0.002
    hold_wrist_min_gap_m: float = 0.004
    static_boxes: Tuple[Tuple[str, Tuple[float, float, float], Tuple[float, float, float]], ...] = (
        ("palm", (-0.052, -0.032, -0.125), (0.052, 0.032, -0.045)),
        ("wrist", (-0.042, -0.042, -0.200), (0.042, 0.042, -0.125)),
    )
    collision_meshes: Tuple[CollisionMeshTuple, ...] = ()


DEFAULT_EMBODIMENT = EmbodimentSpec()


@dataclass
class GraspCandidate:
    """Raw 6-DoF grasp proposal in the robot root/base frame."""

    T_base_tcp: np.ndarray  # (4, 4)
    score: float
    width_m: float = 0.04
    contact_pt: Optional[np.ndarray] = None  # (3,)
    clearance_m: float = 0.0
    ik_ok: bool = False
    ik_score: float = 0.0
    rot_delta_deg: float = 0.0
    total_score: float = 0.0
    source: str = "cgn"


@dataclass
class GraspPlan:
    """Executable 6-DoF grasp plan ``[T_pre, T_grasp, T_lift]`` in robot base frame."""

    T_pre: np.ndarray
    T_grasp: np.ndarray
    T_lift: np.ndarray
    width_m: float
    score: float
    clearance_m: float
    ik_ok: bool
    meta: dict = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Camera frame conversion & depth unprojection
# ---------------------------------------------------------------------------
def steward_cam_pose_to_opencv_T(cam_pose: dict) -> np.ndarray:
    """Convert Steward ``{"p": [3], "q": [4]}`` camera pose to 4x4 ``T_base_cam_cv``."""
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = matrix_from_quat(cam_pose["q"]) @ R_ST_FROM_CV
    T[:3, 3] = np.asarray(cam_pose["p"], dtype=np.float64).reshape(3)
    return T


def world_pts_to_opencv(pts_base: np.ndarray, T_base_cam_cv: np.ndarray) -> np.ndarray:
    """Transform base/world-frame Nx3 points into OpenCV camera frame."""
    pts = np.asarray(pts_base, dtype=np.float64).reshape(-1, 3)
    if pts.shape[0] == 0:
        return np.zeros((0, 3), dtype=np.float64)
    T = np.asarray(T_base_cam_cv, dtype=np.float64).reshape(4, 4)
    return (pts - T[:3, 3]) @ T[:3, :3]


def _points_in_obbs(
    pts: np.ndarray,
    boxes: Sequence[Tuple[np.ndarray, np.ndarray, np.ndarray]],
    margin: float = 0.025,
) -> np.ndarray:
    """Return boolean mask of points inside any ``(center, half_size, R)`` OBB."""
    mask = np.zeros(pts.shape[0], dtype=bool)
    if pts.shape[0] == 0 or not boxes:
        return mask
    for center, half, rot in boxes:
        local = (pts - np.asarray(center, dtype=np.float64)) @ np.asarray(rot, dtype=np.float64)
        bound = np.asarray(half, dtype=np.float64) + float(margin)
        mask |= np.all(np.abs(local) <= bound, axis=1)
    return mask


def unproject_depth_to_clouds(
    depth: np.ndarray,
    fovy_deg: float,
    cam_pose: dict,
    *,
    self_boxes: Optional[Sequence[Tuple[np.ndarray, np.ndarray, np.ndarray]]] = None,
    self_margin: float = 0.025,
    min_depth: float = 0.05,
    max_depth: float = 4.0,
    stride: int = 1,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Unproject a depth image into OpenCV camera & base-frame point clouds.

    Returns ``(pts_cv, pts_base, T_base_cam_cv)``. Matches Steward's exact pinhole
    convention (``universal_runtime.py::_backproject_mask``).
    """
    d_arr = np.asarray(depth, dtype=np.float64)
    h, w = d_arr.shape[:2]
    T_bc = steward_cam_pose_to_opencv_T(cam_pose)
    if h == 0 or w == 0 or fovy_deg <= 1e-3:
        return np.zeros((0, 3)), np.zeros((0, 3)), T_bc

    f = (float(h) / 2.0) / math.tan(math.radians(float(fovy_deg)) / 2.0)
    cx, cy = (float(w) - 1.0) / 2.0, (float(h) - 1.0) / 2.0

    step = max(1, int(stride))
    ys = np.arange(0, h, step, dtype=np.int32)
    xs = np.arange(0, w, step, dtype=np.int32)
    u_grid, v_grid = np.meshgrid(xs, ys)
    dv = d_arr[v_grid, u_grid]
    valid = np.isfinite(dv) & (dv > float(min_depth)) & (dv < float(max_depth))
    if not np.any(valid):
        return np.zeros((0, 3)), np.zeros((0, 3)), T_bc

    u = u_grid[valid].astype(np.float64)
    v = v_grid[valid].astype(np.float64)
    z = dv[valid]
    x = (u - cx) * z / f
    y = (v - cy) * z / f
    pts_cv = np.stack([x, y, z], axis=1)
    pts_base = pts_cv @ T_bc[:3, :3].T + T_bc[:3, 3]

    if self_boxes:
        on_robot = _points_in_obbs(pts_base, self_boxes, margin=self_margin)
        keep = ~on_robot
        pts_cv = pts_cv[keep]
        pts_base = pts_base[keep]

    return pts_cv, pts_base, T_bc


# ---------------------------------------------------------------------------
# SO(3) / C2 symmetry helpers
# ---------------------------------------------------------------------------
def rot_diff_deg(R_a: np.ndarray, R_b: np.ndarray) -> float:
    """Geodesic angle between two 3x3 rotation matrices in degrees."""
    c = max(-1.0, min(1.0, 0.5 * (float(np.trace(np.asarray(R_a) @ np.asarray(R_b).T)) - 1.0)))
    return math.degrees(math.acos(c))


def grasp_rot_diff_deg(R_a: np.ndarray, R_b: np.ndarray, *, symmetric_z: bool = True) -> float:
    """Rotation distance respecting parallel-jaw 180° flip symmetry around local +Z."""
    d0 = rot_diff_deg(R_a, R_b)
    if not symmetric_z:
        return d0
    d1 = rot_diff_deg(np.asarray(R_a) @ _R_FLIP_Z, R_b)
    return min(d0, d1)


def canonicalize_grasp_pose(T_grasp: np.ndarray, R_ref: Optional[np.ndarray]) -> np.ndarray:
    """Pick the closer of ``R`` and ``R @ diag(-1,-1,1)`` to ``R_ref`` (avoids >180° wrist flips)."""
    T = np.asarray(T_grasp, dtype=np.float64).reshape(4, 4).copy()
    if R_ref is None:
        return T
    R_cur = np.asarray(R_ref, dtype=np.float64).reshape(3, 3)
    R_orig = T[:3, :3]
    R_flip = R_orig @ _R_FLIP_Z
    if rot_diff_deg(R_flip, R_cur) < rot_diff_deg(R_orig, R_cur):
        T[:3, :3] = R_flip
    return T


def pinch_to_flange_pose(T_base_pinch: np.ndarray, spec: EmbodimentSpec) -> np.ndarray:
    """Convert canonical pinch-center tool pose (+Z approach, +X opening) to native flange/hand pose."""
    T = np.asarray(T_base_pinch, dtype=np.float64).reshape(4, 4).copy()
    R_pinch = T[:3, :3]
    p_pinch = T[:3, 3]
    p_flange = p_pinch - float(spec.flange_to_pinch_m) * R_pinch[:, 2]
    if spec.R_hand_to_tool is not None:
        R_ht = np.asarray(spec.R_hand_to_tool, dtype=np.float64).reshape(3, 3)
        R_flange = R_pinch @ R_ht.T
    else:
        R_flange = R_pinch.copy()
    T_out = np.eye(4, dtype=np.float64)
    T_out[:3, :3] = R_flange
    T_out[:3, 3] = p_flange
    return T_out


def flange_to_pinch_pose(T_base_flange: np.ndarray, spec: EmbodimentSpec) -> np.ndarray:
    """Convert native flange/hand pose into canonical pinch-center tool pose (+Z approach, +X opening)."""
    T = np.asarray(T_base_flange, dtype=np.float64).reshape(4, 4).copy()
    R_flange = T[:3, :3]
    p_flange = T[:3, 3]
    if spec.R_hand_to_tool is not None:
        R_ht = np.asarray(spec.R_hand_to_tool, dtype=np.float64).reshape(3, 3)
        R_pinch = R_flange @ R_ht
    else:
        R_pinch = R_flange.copy()
    p_pinch = p_flange + float(spec.flange_to_pinch_m) * R_pinch[:, 2]
    T_out = np.eye(4, dtype=np.float64)
    T_out[:3, :3] = R_pinch
    T_out[:3, 3] = p_pinch
    return T_out


def pinch_pose_to_tcp(T_base_pinch: np.ndarray, spec: EmbodimentSpec) -> np.ndarray:
    """Map a canonical pinch-center pose (+Z approach) into this embodiment's TCP pose."""
    T = np.asarray(T_base_pinch, dtype=np.float64).reshape(4, 4).copy()
    off = float(spec.pinch_center_z_m)
    if abs(off) > 1e-12:
        T[:3, 3] = T[:3, 3] - off * T[:3, 2]
    return T


def tcp_pose_to_pinch(T_base_tcp: np.ndarray, spec: EmbodimentSpec) -> np.ndarray:
    """Map this embodiment's TCP pose back into the canonical pinch-center frame (+Z approach)."""
    T = np.asarray(T_base_tcp, dtype=np.float64).reshape(4, 4).copy()
    off = float(spec.pinch_center_z_m)
    if abs(off) > 1e-12:
        T[:3, 3] = T[:3, 3] + off * T[:3, 2]
    return T


def adapt_cgn_candidates_for_embodiment(
    candidates: Sequence[GraspCandidate],
    spec: EmbodimentSpec,
    *,
    R_locked: Optional[np.ndarray] = None,
    width_margin_m: float = 0.0,
    max_locked_rot_deg: float = 55.0,
) -> Tuple[List[GraspCandidate], dict]:
    """Filter Panda-trained CGN proposals for a target parallel-jaw gripper's width & orientation limits."""
    max_w = float(spec.max_width_m) - float(width_margin_m) + 1e-4
    ori_ctrl = bool(spec.orientation_controllable)
    R_lock_mat = (
        np.asarray(R_locked, dtype=np.float64).reshape(3, 3)
        if (not ori_ctrl and R_locked is not None)
        else None
    )
    adapted: List[GraspCandidate] = []
    width_rejected = 0
    ori_rejected = 0
    for c in candidates:
        if float(c.width_m) > max_w:
            width_rejected += 1
            continue
        T_use = np.asarray(c.T_base_tcp, dtype=np.float64).reshape(4, 4).copy()
        src = str(getattr(c, "source", "cgn") or "cgn")
        if R_lock_mat is not None:
            T_chk = canonicalize_grasp_pose(T_use, R_lock_mat)
            if src == "cgn":
                diff_deg = grasp_rot_diff_deg(T_chk[:3, :3], R_lock_mat, symmetric_z=True)
                if diff_deg > float(max_locked_rot_deg):
                    ori_rejected += 1
                    continue
            T_use[:3, :3] = R_lock_mat
        adapted.append(
            GraspCandidate(
                T_base_tcp=T_use,
                score=float(c.score),
                width_m=float(c.width_m),
                contact_pt=None if c.contact_pt is None else np.asarray(c.contact_pt, dtype=np.float64).copy(),
                clearance_m=float(c.clearance_m),
                ik_ok=bool(c.ik_ok),
                ik_score=float(c.ik_score),
                rot_delta_deg=float(c.rot_delta_deg),
                total_score=float(c.total_score),
                source=src,
            )
        )
    return adapted, {"width_rejected": width_rejected, "ori_rejected": ori_rejected}


def slerp_rot(R_a: np.ndarray, R_b: np.ndarray, alpha: float) -> np.ndarray:
    """Interpolate rotation from ``R_a`` to ``R_b`` by ``alpha in [0, 1]`` via axis-angle."""
    a = max(0.0, min(1.0, float(alpha)))
    if a <= 0.0:
        return np.asarray(R_a, dtype=np.float64).copy()
    if a >= 1.0:
        return np.asarray(R_b, dtype=np.float64).copy()
    Ra = np.asarray(R_a, dtype=np.float64)
    Rb = np.asarray(R_b, dtype=np.float64)
    dR = Rb @ Ra.T
    c = max(-1.0, min(1.0, 0.5 * (float(np.trace(dR)) - 1.0)))
    ang = math.acos(c)
    if ang < 1e-8:
        return Ra.copy()
    w = np.array([dR[2, 1] - dR[1, 2], dR[0, 2] - dR[2, 0], dR[1, 0] - dR[0, 1]], dtype=np.float64)
    s = math.sin(ang)
    if s < 1e-6:
        k = np.sqrt(np.maximum((np.diag(dR) + 1.0) * 0.5, 0.0))
        k *= np.sign(w + (w == 0))
        n = float(np.linalg.norm(k))
        axis = k / max(n, 1e-12)
    else:
        axis = w / (2.0 * s)
    # Rodrigues formula for rotation by (a * ang) around unit axis.
    theta = a * ang
    K = np.array(
        [
            [0.0, -axis[2], axis[1]],
            [axis[2], 0.0, -axis[0]],
            [-axis[1], axis[0], 0.0],
        ],
        dtype=np.float64,
    )
    step_R = np.eye(3) + math.sin(theta) * K + (1.0 - math.cos(theta)) * (K @ K)
    return step_R @ Ra


def level_approach_rotation(R_cur: np.ndarray, max_tilt_deg: float = 40.0) -> np.ndarray:
    """Minimally rotate ``R_cur`` so local ``+Z`` points straight down if tilted past ``max_tilt_deg``.

    Preserves jaw yaw around world Z instead of snapping to a hardcoded orientation.
    """
    R = np.asarray(R_cur, dtype=np.float64).reshape(3, 3)
    app = R[:, 2]
    norm_a = float(np.linalg.norm(app))
    if norm_a < 1e-8:
        return R.copy()
    app = app / norm_a
    down = np.array([0.0, 0.0, -1.0], dtype=np.float64)
    cos_t = max(-1.0, min(1.0, float(np.dot(app, down))))
    tilt_deg = math.degrees(math.acos(cos_t))
    if tilt_deg <= float(max_tilt_deg):
        return R.copy()
    axis = np.cross(app, down)
    axis_n = float(np.linalg.norm(axis))
    if axis_n < 1e-6:
        # Antiparallel (+Z pointing straight up): rotate 180° around local +X.
        axis = R[:, 0] / max(float(np.linalg.norm(R[:, 0])), 1e-12)
        theta = math.pi
    else:
        axis = axis / axis_n
        theta = math.acos(cos_t)
    K = np.array(
        [
            [0.0, -axis[2], axis[1]],
            [axis[2], 0.0, -axis[0]],
            [-axis[1], axis[0], 0.0],
        ],
        dtype=np.float64,
    )
    R_align = np.eye(3) + math.sin(theta) * K + (1.0 - math.cos(theta)) * (K @ K)
    return R_align @ R


# ---------------------------------------------------------------------------
# Contact-GraspNet HTTP client
# ---------------------------------------------------------------------------
class GraspNetClient:
    """Thin HTTP client for ``cgn_npu_sidecar.py`` (``GET /health``, ``POST /predict``)."""

    def __init__(self, base_url: str, timeout_s: float = 30.0, max_scene_pts: int = 25000):
        self.base_url = base_url.rstrip("/")
        self.timeout_s = float(timeout_s)
        self.max_scene_pts = int(max_scene_pts)
        self._rng = np.random.default_rng(0)

    def health(self) -> dict:
        with urllib.request.urlopen(f"{self.base_url}/health", timeout=min(5.0, self.timeout_s)) as r:
            return json.loads(r.read().decode("utf-8"))

    def propose(
        self,
        scene_pts_cam: np.ndarray,
        obj_pts_cam: Optional[np.ndarray],
        T_base_cam_cv: np.ndarray,
        *,
        local_region: bool = True,
        score_thresh: float = 0.05,
        filter_dist_m: float = 0.015,
        max_grasps: int = 120,
        shift_to_pinch: bool = True,
        seed_pts_cam: Optional[np.ndarray] = None,
    ) -> List[GraspCandidate]:
        scene = np.asarray(scene_pts_cam, dtype=np.float32).reshape(-1, 3)
        if scene.shape[0] == 0:
            return []

        obj: Optional[np.ndarray] = None
        if obj_pts_cam is not None and len(obj_pts_cam) > 0:
            obj = np.asarray(obj_pts_cam, dtype=np.float32).reshape(-1, 3)
            if obj.shape[0] > 4000:
                idx_o = self._rng.choice(obj.shape[0], size=4000, replace=False)
                obj = obj[idx_o]

        seed: Optional[np.ndarray] = None
        if seed_pts_cam is not None and len(seed_pts_cam) > 0:
            seed = np.asarray(seed_pts_cam, dtype=np.float32).reshape(-1, 3)
            if seed.shape[0] > 4000:
                idx_s = self._rng.choice(seed.shape[0], size=4000, replace=False)
                seed = seed[idx_s]
        crop_ref = seed if seed is not None else obj

        # Crop wide local region around parent object BEFORE subsampling so PointNet++
        # retains tabletop context without distorting small-part density.
        # Keep obj/seed separate from scene; sidecar places seed_keep at the front cleanly.
        if local_region and crop_ref is not None and crop_ref.shape[0] >= 10:
            lo = np.percentile(crop_ref, 3, axis=0)
            hi = np.percentile(crop_ref, 97, axis=0)
            center = 0.5 * (lo + hi)
            size = float(np.clip(np.max(hi - lo) * 2.2, 0.45, 0.70))
            half = 0.5 * size
            in_box = np.all((scene >= center - half) & (scene <= center + half), axis=1)
            region = scene[in_box]
            if region.shape[0] >= 200:
                scene = region

        if scene.shape[0] > self.max_scene_pts:
            idx = self._rng.choice(scene.shape[0], size=self.max_scene_pts, replace=False)
            scene = scene[idx]

        T_bc_list = np.asarray(T_base_cam_cv, dtype=np.float64).reshape(4, 4)

        def _request(f_dist: float, s_thresh: float) -> List[GraspCandidate]:
            opts = {
                "local_region": bool(local_region),
                "score_thresh": float(s_thresh),
                "filter_dist_m": float(f_dist),
                "max_grasps": int(max_grasps),
                "shift_to_pinch": bool(shift_to_pinch),
            }
            buf = io.BytesIO()
            save_kwargs = {
                "scene_pts_cam": scene.astype(np.float32, copy=False),
                "T_base_cam": T_bc_list,
                "opts": np.array(json.dumps(opts)),
            }
            if obj is not None:
                save_kwargs["obj_pts_cam"] = obj.astype(np.float32, copy=False)
            if seed is not None:
                save_kwargs["seed_pts_cam"] = seed.astype(np.float32, copy=False)
            np.savez(buf, **save_kwargs)
            body = buf.getvalue()
            req = urllib.request.Request(
                f"{self.base_url}/predict",
                data=body,
                headers={"Content-Type": "application/octet-stream"},
                method="POST",
            )
            try:
                with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
            except (urllib.error.URLError, TimeoutError, json.JSONDecodeError):
                return []

            grasps = data.get("grasps_base") or []
            scores = data.get("scores") or []
            widths = data.get("widths_m") or []
            contacts = data.get("contact_pts_base") or []
            out: List[GraspCandidate] = []
            for i, g_raw in enumerate(grasps):
                T = np.asarray(g_raw, dtype=np.float64)
                if T.shape != (4, 4) or not np.all(np.isfinite(T)):
                    continue
                sc = float(scores[i]) if i < len(scores) else 0.0
                wd = float(widths[i]) if i < len(widths) else 0.04
                cp = np.asarray(contacts[i], dtype=np.float64) if i < len(contacts) else None
                out.append(GraspCandidate(T_base_tcp=T, score=sc, width_m=wd, contact_pt=cp))
            return out

        out = _request(filter_dist_m, score_thresh)
        if not out and obj is not None:
            out = _request(min(0.025, float(filter_dist_m) * 1.5), min(0.03, float(score_thresh)))
        return out


# ---------------------------------------------------------------------------
# Background cloud extraction & 3D Panda gripper OBB collision check
# ---------------------------------------------------------------------------
def extract_background_cloud(
    scene_pts_base: np.ndarray,
    target_pts_base: Optional[np.ndarray],
    exclude_radius_m: float = 0.015,
    max_pts: int = 12000,
) -> np.ndarray:
    """Remove points near ``target_pts_base`` from ``scene_pts_base``."""
    scene = np.asarray(scene_pts_base, dtype=np.float64).reshape(-1, 3)
    if scene.shape[0] == 0:
        return np.zeros((0, 3), dtype=np.float64)
    if target_pts_base is not None and len(target_pts_base) > 0:
        tgt = np.asarray(target_pts_base, dtype=np.float64).reshape(-1, 3)
        tree = cKDTree(tgt)
        dists, _ = tree.query(scene, k=1)
        bg = scene[dists > float(exclude_radius_m)]
    else:
        bg = scene
    if bg.shape[0] > max_pts:
        step = max(1, bg.shape[0] // max_pts)
        bg = bg[::step][:max_pts]
    return bg


def _orthonormal_frame_from_zx(z_axis: np.ndarray, x_hint: np.ndarray) -> np.ndarray:
    """Build right-handed ``R = [x, y, z]`` with ``+Z`` along approach and ``+X`` aligned to ``x_hint``."""
    z = np.asarray(z_axis, dtype=np.float64).reshape(3)
    z = z / max(float(np.linalg.norm(z)), 1e-12)
    x = np.asarray(x_hint, dtype=np.float64).reshape(3)
    x = x - float(np.dot(x, z)) * z
    if float(np.linalg.norm(x)) < 1e-6:
        fb = np.array([1.0, 0.0, 0.0], dtype=np.float64) if abs(z[0]) < 0.9 else np.array([0.0, 1.0, 0.0], dtype=np.float64)
        x = fb - float(np.dot(fb, z)) * z
    x = x / max(float(np.linalg.norm(x)), 1e-12)
    y = np.cross(z, x)
    y = y / max(float(np.linalg.norm(y)), 1e-12)
    return np.column_stack([x, y, z])


def _tilt_about_y(R: np.ndarray, tilt_deg: float) -> np.ndarray:
    th = math.radians(float(tilt_deg))
    c, s = math.cos(th), math.sin(th)
    Ry = np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=np.float64)
    return R @ Ry


def estimate_local_support_z(
    bg_pts_base: Optional[np.ndarray],
    obj_center: np.ndarray,
    obj_size: np.ndarray,
    obj_bottom_z: float,
) -> Optional[float]:
    """Estimate local supporting surface height in an XY annulus around the object."""
    if bg_pts_base is None:
        return None
    pts = np.asarray(bg_pts_base, dtype=np.float64).reshape(-1, 3)
    if pts.shape[0] < 10:
        return None
    c_xy = np.asarray(obj_center, dtype=np.float64).reshape(3)[:2]
    r_obj = 0.5 * float(max(obj_size[0], obj_size[1]))
    d_xy = np.linalg.norm(pts[:, :2] - c_xy, axis=1)
    in_ring = (
        (d_xy >= r_obj + 0.01)
        & (d_xy <= r_obj + 0.14)
        & (pts[:, 2] >= float(obj_bottom_z) - 0.06)
        & (pts[:, 2] <= float(obj_bottom_z) + 0.03)
    )
    ring_z = pts[in_ring, 2]
    if ring_z.size < 10:
        return None
    return float(np.percentile(ring_z, 25))


def is_truly_hollow(
    obj_pts: np.ndarray,
    center_xy: np.ndarray,
    xy_span: np.ndarray,
    z_min: float,
    z_max: float,
    hollow_span_thresh_m: float = 0.072,
) -> bool:
    """Return True when geometry matches an open-topped rim/cavity (bowls, cups, tall mugs)."""
    min_span = float(min(xy_span[0], xy_span[1]))
    height = float(z_max - z_min)
    if min_span <= float(hollow_span_thresh_m) or height >= 0.16:
        return False
    pts = np.asarray(obj_pts, dtype=np.float64).reshape(-1, 3)
    if pts.shape[0] < 12:
        return True
    r_core = 0.40 * (0.5 * min_span)
    d_xy = np.linalg.norm(pts[:, :2] - np.asarray(center_xy, dtype=np.float64).reshape(1, 2), axis=1)
    core_pts = pts[d_xy <= r_core]
    if core_pts.shape[0] < 5:
        return True
    return bool(float(np.percentile(core_pts[:, 2], 80)) < (float(z_max) - 0.012))


def propose_geometric_grasps(
    obj_pts_base: np.ndarray,
    *,
    support_z: Optional[float] = None,
    embodiment: Optional[EmbodimentSpec] = None,
    R_locked: Optional[np.ndarray] = None,
) -> List[GraspCandidate]:
    """Synthesize pure-3D geometric top-down rim (hollow) or minor-axis (solid/flat) grasps."""
    pts = np.asarray(obj_pts_base, dtype=np.float64).reshape(-1, 3)
    if pts.shape[0] < 10:
        return []
    spec = embodiment or DEFAULT_EMBODIMENT
    bmin = np.percentile(pts, 3, axis=0)
    bmax = np.percentile(pts, 97, axis=0)
    center_xy = 0.5 * (bmin[:2] + bmax[:2])
    xy_span = bmax[:2] - bmin[:2]
    z_min, z_max = float(bmin[2]), float(bmax[2])
    height = z_max - z_min
    down = np.array([0.0, 0.0, -1.0], dtype=np.float64)
    cands: List[GraspCandidate] = []

    if is_truly_hollow(pts, center_xy, xy_span, z_min, z_max):
        rim_pts = pts[pts[:, 2] >= (z_max - 0.015)]
        if rim_pts.shape[0] < 10:
            rim_pts = pts[np.argsort(pts[:, 2])[-min(48, pts.shape[0]) :]]
        angles = np.arctan2(rim_pts[:, 1] - center_xy[1], rim_pts[:, 0] - center_xy[0])
        edges = np.linspace(-math.pi, math.pi, 13)
        for s_idx in range(12):
            sec_pts = rim_pts[(angles >= edges[s_idx]) & (angles < edges[s_idx + 1])]
            if sec_pts.shape[0] < 3:
                continue
            rim_xyz = np.median(sec_pts, axis=0)
            radial_xy = rim_xyz[:2] - center_xy
            r_norm = float(np.linalg.norm(radial_xy))
            if r_norm < 1e-4:
                continue
            radial = np.array([radial_xy[0] / r_norm, radial_xy[1] / r_norm, 0.0], dtype=np.float64)
            grasp_z = max(z_min + 0.012, float(rim_xyz[2]) - 0.015)
            grasp_pos = np.array([float(rim_xyz[0]), float(rim_xyz[1]), grasp_z], dtype=np.float64)
            density_sc = min(1.0, sec_pts.shape[0] / 25.0)
            base_dist = float(np.linalg.norm(grasp_pos[:2]))
            ref_r = max(0.25, 0.5 * float(spec.ws_max_radius_m))
            reach_sc = max(0.0, 1.0 - max(0.0, base_dist - ref_r) / ref_r)
            R_vert = _orthonormal_frame_from_zx(down, radial)
            for tilt in (0.0, 12.0):
                if (not spec.orientation_controllable or spec.dof == 3) and R_locked is not None:
                    R_use = np.asarray(R_locked, dtype=np.float64).reshape(3, 3).copy()
                    if abs(tilt) > 1e-3:
                        continue
                else:
                    R_use = _tilt_about_y(R_vert, tilt)
                T = np.eye(4, dtype=np.float64)
                T[:3, :3] = R_use
                T[:3, 3] = grasp_pos
                sc = float(np.clip(0.42 + 0.12 * density_sc + 0.08 * reach_sc - (0.05 if tilt > 0.0 else 0.0), 0.38, 0.62))
                cands.append(GraspCandidate(T_base_tcp=T, score=sc, width_m=0.015, contact_pt=rim_xyz.copy(), source="geometric_rim"))
        return cands

    # Solid / flat / narrow object: project onto fixed jaw opening axis for 3-DoF arms, or PCA minor axis for 6-DoF.
    centered_xy = pts[:, :2] - center_xy
    fixed_locked = (not spec.orientation_controllable or spec.dof == 3) and R_locked is not None
    if fixed_locked:
        R_lock_mat = np.asarray(R_locked, dtype=np.float64).reshape(3, 3)
        jaw_2d = R_lock_mat[:2, 0].copy()
        j_norm = float(np.linalg.norm(jaw_2d))
        if j_norm < 1e-6:
            jaw_2d = np.array([1.0, 0.0], dtype=np.float64)
        else:
            jaw_2d /= j_norm
        perp_2d = np.array([-jaw_2d[1], jaw_2d[0]], dtype=np.float64)
        short_span = float(np.percentile(centered_xy @ jaw_2d, 96) - np.percentile(centered_xy @ jaw_2d, 4))
        long_span = float(np.percentile(centered_xy @ perp_2d, 96) - np.percentile(centered_xy @ perp_2d, 4))
        if short_span > spec.max_width_m + 0.015:
            return []
        long_axis = np.array([perp_2d[0], perp_2d[1], 0.0], dtype=np.float64)
        R_solid = R_lock_mat.copy()
    else:
        cov = (centered_xy.T @ centered_xy) / max(1, centered_xy.shape[0])
        _, eigvecs = np.linalg.eigh(cov)
        short_2d, long_2d = eigvecs[:, 0], eigvecs[:, 1]
        short_axis = np.array([short_2d[0], short_2d[1], 0.0], dtype=np.float64)
        long_axis = np.array([long_2d[0], long_2d[1], 0.0], dtype=np.float64)
        short_span = float(np.percentile(centered_xy @ short_2d, 96) - np.percentile(centered_xy @ short_2d, 4))
        long_span = float(np.percentile(centered_xy @ long_2d, 96) - np.percentile(centered_xy @ long_2d, 4))
        if short_span > spec.max_width_m + 0.025:
            return []
        R_solid = _orthonormal_frame_from_zx(down, short_axis)

    if support_z is not None and (z_max - float(support_z)) < 0.05:
        eff_z_min = min(z_min, float(support_z))
    elif height < 0.014:
        eff_z_min = z_max - 0.016
    else:
        eff_z_min = z_min
    eff_h = max(0.004, z_max - eff_z_min)

    if eff_h < 0.035:
        z_lo = eff_z_min + 0.004
        z_hi = max(z_lo, z_max - 0.003)
        z_levels = sorted({
            float(np.clip(eff_z_min + 0.45 * eff_h, z_lo, z_hi)),
            float(np.clip(z_max - 0.005, z_lo, z_hi)),
        })
    else:
        z_hi = max(z_min + 0.015, z_max - 0.004)
        z_levels = sorted({
            float(np.clip(max(z_min + 0.015, z_max - 0.020), z_min + 0.004, z_hi)),
            float(np.clip(max(z_min + 0.015, z_min + 0.55 * height), z_min + 0.004, z_hi)),
        })

    offsets = [-0.22 * long_span, 0.0, 0.22 * long_span] if long_span > 0.08 else [0.0]
    width_fit = max(0.0, 1.0 - max(0.0, short_span - 0.04) / max(spec.max_width_m, 1e-4))
    est_w = float(min(spec.max_width_m - 0.004, max(0.012, short_span + 0.004)))

    for off in offsets:
        p_xy = center_xy + off * long_axis[:2]
        off_pen = 0.05 if abs(off) > 1e-4 else 0.0
        for gz in z_levels:
            T = np.eye(4, dtype=np.float64)
            T[:3, :3] = R_solid
            T[:3, 3] = np.array([float(p_xy[0]), float(p_xy[1]), float(gz)], dtype=np.float64)
            sc = float(np.clip(0.44 + 0.14 * width_fit - off_pen, 0.38, 0.60))
            cands.append(GraspCandidate(T_base_tcp=T, score=sc, width_m=est_w, contact_pt=T[:3, 3].copy(), source="geometric_solid"))
    return cands


def _gripper_boxes_local(
    width_m: float,
    spec: Optional[EmbodimentSpec] = None,
    *,
    fingers_only: bool = False,
) -> List[Tuple[str, np.ndarray, np.ndarray]]:
    """Data-driven parallel-jaw gripper OBBs in canonical pinch-center frame (+Z approach, +X opening)."""
    s = spec or DEFAULT_EMBODIMENT
    max_half = max(0.015, 0.5 * float(s.max_width_m) - 0.001)
    min_half = min(max_half, 0.013 if float(width_m) < 0.028 else 0.022)
    half_open = min(max_half, max(min_half, 0.5 * float(width_m) + float(s.finger_open_clearance_m)))
    f_thick = float(s.finger_thick_m)
    fy = float(s.finger_y_half_m)
    fz0 = float(s.finger_z_min_m)
    fz1 = float(s.finger_z_max_m)
    boxes: List[Tuple[str, np.ndarray, np.ndarray]] = [
        (
            "left_finger",
            np.array([half_open, -fy, fz0], dtype=np.float64),
            np.array([half_open + f_thick, fy, fz1], dtype=np.float64),
        ),
        (
            "right_finger",
            np.array([-(half_open + f_thick), -fy, fz0], dtype=np.float64),
            np.array([-half_open, fy, fz1], dtype=np.float64),
        ),
    ]
    if not fingers_only:
        for bname, bmin, bmax in s.static_boxes:
            boxes.append(
                (
                    str(bname),
                    np.asarray(bmin, dtype=np.float64).reshape(3),
                    np.asarray(bmax, dtype=np.float64).reshape(3),
                )
            )
    return boxes


def _panda_boxes_local(
    width_m: float,
    spec: Optional[EmbodimentSpec] = None,
) -> List[Tuple[str, np.ndarray, np.ndarray]]:
    """Backwards-compatible alias for ``_gripper_boxes_local``."""
    return _gripper_boxes_local(width_m, spec=spec, fingers_only=False)


def _gripper_min_world_z(
    T_base_tcp: np.ndarray,
    width_m: float,
    spec: EmbodimentSpec,
    *,
    fingers_only: bool = False,
) -> float:
    """Return lowest world-frame Z across all oriented gripper geometry corners at ``T_base_tcp``."""
    collider = get_gripper_mesh_collider(spec)
    if collider is not None:
        extra_sb = [
            (str(bname), np.asarray(bmin, dtype=np.float64).reshape(3), np.asarray(bmax, dtype=np.float64).reshape(3))
            for bname, bmin, bmax in spec.static_boxes
        ]
        return collider.min_world_z(
            T_base_tcp, width_m, spec, fingers_only=fingers_only, extra_static_boxes=extra_sb
        )
    T = np.asarray(T_base_tcp, dtype=np.float64).reshape(4, 4)
    R = T[:3, :3]
    t_z = float(T[2, 3])
    boxes = _gripper_boxes_local(width_m, spec=spec, fingers_only=fingers_only)
    if not boxes:
        return t_z
    corners = []
    for _name, bmin, bmax in boxes:
        x0, y0, z0 = (float(v) for v in bmin)
        x1, y1, z1 = (float(v) for v in bmax)
        corners.append(
            np.array(
                [
                    [x0, y0, z0], [x0, y0, z1], [x0, y1, z0], [x0, y1, z1],
                    [x1, y0, z0], [x1, y0, z1], [x1, y1, z0], [x1, y1, z1],
                ],
                dtype=np.float64,
            )
        )
    all_c = np.vstack(corners)
    return float(np.min((all_c @ R.T)[:, 2]) + t_z)


def check_gripper_collision(
    T_base_tcp: np.ndarray,
    bg_pts_base: Optional[np.ndarray],
    width_m: float = 0.04,
    max_tol_pts: int = 2,
    embodiment: Optional[EmbodimentSpec] = None,
    *,
    fingers_only: bool = False,
) -> Tuple[bool, int, float]:
    """Check data-driven parallel-jaw gripper boxes against background point cloud.

    Returns ``(collision_free, hit_count, clearance_m)``.
    """
    if bg_pts_base is None or len(bg_pts_base) == 0:
        return True, 0, 0.15
    bg = np.asarray(bg_pts_base, dtype=np.float64).reshape(-1, 3)
    T = np.asarray(T_base_tcp, dtype=np.float64).reshape(4, 4)
    pts_local = (bg - T[:3, 3]) @ T[:3, :3]

    s = embodiment or DEFAULT_EMBODIMENT
    collider = get_gripper_mesh_collider(s)
    if collider is not None:
        extra_sb = [
            (str(bname), np.asarray(bmin, dtype=np.float64).reshape(3), np.asarray(bmax, dtype=np.float64).reshape(3))
            for bname, bmin, bmax in s.static_boxes
        ]
        local_r2 = np.sum((pts_local - np.array([0.0, 0.0, -0.08])) ** 2, axis=1)
        near_mask = local_r2 < (0.32 * 0.32)
        if not np.any(near_mask):
            return True, 0, 0.15
        return collider.check_collision(
            pts_local[near_mask],
            width_m,
            s,
            max_tol_pts=max_tol_pts,
            fingers_only=fingers_only,
            extra_static_boxes=extra_sb,
        )

    boxes = _gripper_boxes_local(width_m, spec=embodiment, fingers_only=fingers_only)
    max_corner_r = max(
        (float(np.max(np.linalg.norm(np.stack([np.abs(mn), np.abs(mx)], axis=0), axis=1))) for _, mn, mx in boxes),
        default=0.22,
    )
    prefilter_r = max(0.28, max_corner_r + 0.06)
    local_r2 = np.sum((pts_local - np.array([0.0, 0.0, -0.08])) ** 2, axis=1)
    near_mask = local_r2 < (prefilter_r * prefilter_r)
    if not np.any(near_mask):
        return True, 0, 0.15
    pts = pts_local[near_mask]

    total_hits = 0
    min_dist = 0.15
    for _name, mins, maxs in boxes:
        inside = np.all((pts >= mins) & (pts <= maxs), axis=1)
        total_hits += int(np.sum(inside))
        dx = np.maximum(np.maximum(mins[0] - pts[:, 0], 0.0), pts[:, 0] - maxs[0])
        dy = np.maximum(np.maximum(mins[1] - pts[:, 1], 0.0), pts[:, 1] - maxs[1])
        dz = np.maximum(np.maximum(mins[2] - pts[:, 2], 0.0), pts[:, 2] - maxs[2])
        d_box = np.sqrt(dx * dx + dy * dy + dz * dz)
        if d_box.size:
            min_dist = min(min_dist, float(np.min(d_box)))

    collision_free = total_hits <= int(max_tol_pts)
    return collision_free, total_hits, (0.0 if not collision_free else min(min_dist, 0.15))


def nms_grasps(
    cands: Sequence[GraspCandidate],
    pos_thresh_m: float = 0.012,
    rot_thresh_deg: float = 12.0,
    max_keep: int = 40,
) -> List[GraspCandidate]:
    """Greedy 6-DoF non-maximum suppression keeping diverse high-scoring candidates."""
    ordered = sorted(cands, key=lambda c: c.total_score, reverse=True)
    kept: List[GraspCandidate] = []
    for c in ordered:
        suppressed = False
        for k in kept:
            pos_d = float(np.linalg.norm(c.T_base_tcp[:3, 3] - k.T_base_tcp[:3, 3]))
            if pos_d < pos_thresh_m and grasp_rot_diff_deg(c.T_base_tcp[:3, :3], k.T_base_tcp[:3, :3]) < rot_thresh_deg:
                suppressed = True
                break
        if not suppressed:
            kept.append(c)
            if len(kept) >= max_keep:
                break
    return kept


def _make_pre_and_lift(
    T_grasp: np.ndarray,
    pre_backoff_m: float,
    lift_m: float,
) -> Tuple[np.ndarray, np.ndarray]:
    T_pre = T_grasp.copy()
    T_pre[:3, 3] = T_pre[:3, 3] - float(pre_backoff_m) * T_pre[:3, 2]
    T_lift = T_grasp.copy()
    T_lift[2, 3] = float(T_lift[2, 3]) + float(lift_m)
    return T_pre, T_lift


def plan_6dof_grasps(
    candidates: Sequence[GraspCandidate],
    bg_pts_base: Optional[np.ndarray],
    *,
    R_ref: Optional[np.ndarray] = None,
    ik_check_fn: Optional[Callable[[list], Optional[dict]]] = None,
    pre_backoff_m: float = 0.09,
    lift_m: float = 0.12,
    ik_retry_backoff_m: float = 0.05,
    ik_retry_lift_m: float = 0.07,
    max_tol_pts: int = 2,
    max_ik_candidates: int = 24,
    max_plans: int = 3,
    target_center: Optional[np.ndarray] = None,
    post_place_center: Optional[np.ndarray] = None,
    embodiment: Optional[EmbodimentSpec] = None,
    diverse_top_k: bool = True,
    prefer_geometric: bool = False,
    max_cgn_tilt_deg: Optional[float] = None,
    R_locked: Optional[np.ndarray] = None,
    floor_clamp_z: Optional[float] = None,
    support_z: Optional[float] = None,
    eval_symmetric_roll: bool = False,
    shoulder_xy: Optional[Tuple[float, float]] = None,
) -> Tuple[List[GraspPlan], dict]:
    """Canonicalize, adapt to target gripper, collision-filter, NMS, IK-verify, and rank 6-DoF grasp plans."""
    spec = embodiment or DEFAULT_EMBODIMENT
    stats = {
        "raw": len(candidates),
        "width_rejected": 0,
        "ori_rejected": 0,
        "pinch_center_z_m": float(spec.pinch_center_z_m),
        "collision_free": 0,
        "relaxed_collision": False,
        "finger_only_fallback": False,
        "nms": 0,
        "ik_checked": 0,
        "ik_ok": 0,
        "ik_relaxed": False,
    }
    if not candidates:
        return [], stats

    eff_R_locked = R_locked if R_locked is not None else (R_ref if not spec.orientation_controllable else None)
    work_cands, adapt_stats = adapt_cgn_candidates_for_embodiment(
        candidates, spec, R_locked=eff_R_locked
    )
    stats["width_rejected"] = adapt_stats["width_rejected"]
    stats["ori_rejected"] = adapt_stats["ori_rejected"]
    if not work_cands:
        return [], stats

    # CGN hor checkpoint on tilted overhead cameras emits backward-leaning approaches (z_x < 0)
    # outside 6-DoF fixed-base arm manifolds. Keep contact point p and jaw opening axis +X fixed
    # and sweep +Z into the forward-down reachable cone; all variants still pass collision + IK.
    if spec.orientation_controllable and (not spec.mobile_base) and int(getattr(spec, "dof", 6)) <= 6:
        fwd_targets = (
            np.array([0.4226, 0.0, -0.9063], dtype=np.float64),  # ~+25 deg forward
            np.array([0.7071, 0.0, -0.7071], dtype=np.float64),  # ~+45 deg forward
        )
        aug_cands: List[GraspCandidate] = list(work_cands)
        for c in work_cands:
            c_src = str(getattr(c, "source", "cgn") or "cgn")
            if c_src != "cgn":
                continue
            T_c = np.asarray(c.T_base_tcp, dtype=np.float64).reshape(4, 4)
            if float(T_c[0, 2]) >= -0.15:
                continue
            x_ax = T_c[:3, 0].copy()
            x_n = float(np.linalg.norm(x_ax))
            if x_n < 1e-6:
                continue
            x_ax /= x_n
            if abs(float(x_ax[0])) > 0.85:
                continue
            for tgt_z in fwd_targets:
                z_new = tgt_z - float(np.dot(tgt_z, x_ax)) * x_ax
                z_n = float(np.linalg.norm(z_new))
                if z_n < 1e-6:
                    continue
                z_new /= z_n
                if float(z_new[0]) < 0.15 or float(z_new[2]) > -0.35:
                    continue
                y_new = np.cross(z_new, x_ax)
                y_n = float(np.linalg.norm(y_new))
                if y_n < 1e-6:
                    continue
                y_new /= y_n
                T_new = np.eye(4, dtype=np.float64)
                T_new[:3, :3] = np.column_stack([x_ax, y_new, z_new])
                T_new[:3, 3] = T_c[:3, 3].copy()
                aug_cands.append(
                    GraspCandidate(
                        T_base_tcp=T_new,
                        score=0.72 * float(c.score),
                        width_m=float(c.width_m),
                        contact_pt=None if c.contact_pt is None else np.asarray(c.contact_pt, dtype=np.float64).copy(),
                        clearance_m=float(c.clearance_m),
                        ik_ok=bool(c.ik_ok),
                        ik_score=float(c.ik_score),
                        rot_delta_deg=float(c.rot_delta_deg),
                        total_score=float(c.total_score),
                        source=c_src,
                    )
                )
        work_cands = aug_cands

    if abs(float(spec.pinch_center_z_m)) > 1e-6:
        f_zmax = float(getattr(spec, "finger_z_max_m", 0.010))
        mapped_cands: List[GraspCandidate] = []
        for c in work_cands:
            T_tcp = pinch_pose_to_tcp(c.T_base_tcp, spec)
            c_src = str(getattr(c, "source", "cgn") or "cgn")
            if floor_clamp_z is not None and float(T_tcp[2, 2]) < -0.5:
                tip_below = max(0.0, f_zmax * float(-T_tcp[2, 2]))
                eff_floor_z = max(float(floor_clamp_z), float(floor_clamp_z) - 0.004 + tip_below + 0.002)
                T_tcp[2, 3] = max(eff_floor_z, float(T_tcp[2, 3]))
            mapped_cands.append(
                GraspCandidate(
                    T_base_tcp=T_tcp,
                    score=float(c.score),
                    width_m=float(c.width_m),
                    contact_pt=None if c.contact_pt is None else np.asarray(c.contact_pt, dtype=np.float64).copy(),
                    clearance_m=float(c.clearance_m),
                    ik_ok=bool(c.ik_ok),
                    ik_score=float(c.ik_score),
                    rot_delta_deg=float(c.rot_delta_deg),
                    total_score=float(c.total_score),
                    source=c_src,
                )
            )
        work_cands = mapped_cands

    # Soft tilt guard for noisy CGN proposals (falls back to keeping all if nothing passes).
    if max_cgn_tilt_deg is not None and spec.orientation_controllable:
        tilt_filtered: List[GraspCandidate] = []
        for raw in work_cands:
            src = str(getattr(raw, "source", "cgn") or "cgn")
            if src != "cgn":
                tilt_filtered.append(raw)
                continue
            T_g_chk = canonicalize_grasp_pose(raw.T_base_tcp, R_ref)
            tilt_deg = math.degrees(math.acos(float(np.clip(-float(T_g_chk[2, 2]), -1.0, 1.0))))
            if tilt_deg <= float(max_cgn_tilt_deg):
                tilt_filtered.append(raw)
        if tilt_filtered:
            work_cands = tilt_filtered

    def _filter_col(tol: int, *, fingers_only: bool = False) -> List[Tuple[GraspCandidate, np.ndarray, np.ndarray]]:
        passed: List[Tuple[GraspCandidate, np.ndarray, np.ndarray]] = []
        for raw in work_cands:
            T_g = canonicalize_grasp_pose(raw.T_base_tcp, R_ref)
            if support_z is not None:
                if _gripper_min_world_z(T_g, raw.width_m, spec, fingers_only=fingers_only) < float(support_z) - 0.006:
                    continue
            T_pre, T_lift = _make_pre_and_lift(T_g, pre_backoff_m, lift_m)
            ok_g, _, clr_g = check_gripper_collision(
                T_g, bg_pts_base, width_m=raw.width_m, max_tol_pts=tol, embodiment=spec, fingers_only=fingers_only
            )
            if not ok_g:
                continue
            ok_p, _, clr_p = check_gripper_collision(
                T_pre, bg_pts_base, width_m=raw.width_m, max_tol_pts=tol, embodiment=spec, fingers_only=fingers_only
            )
            if not ok_p:
                continue
            rot_d = grasp_rot_diff_deg(T_g[:3, :3], R_ref, symmetric_z=False) if R_ref is not None else 0.0
            cand = GraspCandidate(
                T_base_tcp=T_g,
                score=float(raw.score),
                width_m=float(raw.width_m),
                contact_pt=raw.contact_pt,
                clearance_m=min(clr_g, clr_p),
                rot_delta_deg=rot_d,
                source=str(getattr(raw, "source", "cgn") or "cgn"),
            )
            down_align = max(0.0, float(np.dot(T_g[:3, 2], np.array([0.0, 0.0, -1.0]))))
            center_bonus = 0.0
            if target_center is not None:
                p_pinch = tcp_pose_to_pinch(T_g, spec)[:3, 3]
                dist_c = float(np.linalg.norm(p_pinch - np.asarray(target_center, dtype=np.float64)))
                center_bonus = max(0.0, 1.0 - dist_c / 0.15)
            cand.total_score = (
                0.57 * cand.score
                + 0.20 * min(1.0, cand.clearance_m / 0.05)
                + 0.08 * down_align
                + 0.05 * center_bonus
                - 0.10 * (cand.rot_delta_deg / 180.0)
            )
            passed.append((cand, T_pre, T_lift))
        return passed

    filtered = _filter_col(max_tol_pts)
    if not filtered:
        filtered = _filter_col(max(6, max_tol_pts * 3))
        if filtered:
            stats["relaxed_collision"] = True
    # Controlled soft-collision fallback ONLY for fixed-orientation arms (e.g. Sawyer recessed handles).
    if not filtered and not spec.orientation_controllable:
        filtered = _filter_col(max(6, max_tol_pts * 3), fingers_only=True)
        if filtered:
            stats["finger_only_fallback"] = True
    stats["collision_free"] = len(filtered)
    if not filtered:
        return [], stats

    # Preserve pose map across NMS by keying on candidate identity.
    pose_map = {id(c): (tp, tl) for c, tp, tl in filtered}
    cand_pool = [c for c, _, _ in filtered]

    def _select_nms_with_tilt_bucket(pool: List[GraspCandidate], limit: int) -> List[GraspCandidate]:
        if limit <= 0 or not pool:
            return []
        if len(pool) > limit and spec.orientation_controllable:
            mod_pool = [c for c in pool if float(c.T_base_tcp[2, 2]) <= -0.57]
            if mod_pool:
                mod_keep = nms_grasps(mod_pool, max_keep=max(1, limit // 2))
                used_m = {id(c) for c in mod_keep}
                rest_keep = nms_grasps(pool, max_keep=limit)
                out_k = list(mod_keep)
                for c in rest_keep:
                    if id(c) not in used_m:
                        out_k.append(c)
                        used_m.add(id(c))
                        if len(out_k) >= limit:
                            break
                return out_k
        return nms_grasps(pool, max_keep=limit)

    geo_pool = [c for c in cand_pool if str(getattr(c, "source", "cgn") or "cgn") != "cgn"]
    cgn_pool = [c for c in cand_pool if str(getattr(c, "source", "cgn") or "cgn") == "cgn"]

    def _select_with_shoulder_priority(pool: List[GraspCandidate], limit: int) -> List[GraspCandidate]:
        if limit <= 0 or not pool:
            return []
        if spec.orientation_controllable and (not spec.mobile_base) and int(getattr(spec, "dof", 6)) <= 6:
            sx, sy = (float(shoulder_xy[0]), float(shoulder_xy[1])) if shoulder_xy is not None else (0.0, 0.0)
            friendly_pool: List[GraspCandidate] = []
            awkward_pool: List[GraspCandidate] = []
            for c in pool:
                app = c.T_base_tcp[:3, 2]
                p = c.T_base_tcp[:3, 3]
                dx, dy = float(p[0]) - sx, float(p[1]) - sy
                dn = math.hypot(dx, dy)
                reach_dot = (float(app[0]) * dx + float(app[1]) * dy) / max(dn, 1e-6) if dn > 1e-4 else float(app[0])
                is_friendly = (float(app[2]) <= -0.65) or (float(app[0]) >= -0.25 and reach_dot >= -0.35)
                if is_friendly:
                    friendly_pool.append(c)
                else:
                    awkward_pool.append(c)
            if friendly_pool:
                out_p = _select_nms_with_tilt_bucket(friendly_pool, limit)
                if len(out_p) < limit and awkward_pool:
                    used_ids = {id(c) for c in out_p}
                    backfill = _select_nms_with_tilt_bucket(awkward_pool, limit - len(out_p))
                    for c in backfill:
                        if id(c) not in used_ids:
                            out_p.append(c)
                            used_ids.add(id(c))
                            if len(out_p) >= limit:
                                break
                return out_p
        return _select_nms_with_tilt_bucket(pool, limit)

    if geo_pool and cgn_pool and len(cand_pool) > max_ik_candidates:
        # Balanced hybrid pre-IK quota so upright geometric grasps and 6-DoF CGN both reach IK/VLM.
        geo_lim = min(len(geo_pool), max(6, max_ik_candidates // 3))
        cgn_lim = max_ik_candidates - geo_lim
        nms_cgn = _select_with_shoulder_priority(cgn_pool, cgn_lim)
        if len(nms_cgn) < cgn_lim:
            geo_lim = min(len(geo_pool), max_ik_candidates - len(nms_cgn))
        nms_geo = _select_nms_with_tilt_bucket(geo_pool, geo_lim)
        seen_ids = set()
        merged_nms: List[GraspCandidate] = []
        for c in list(nms_geo) + list(nms_cgn):
            if id(c) not in seen_ids:
                seen_ids.add(id(c))
                merged_nms.append(c)
        merged_nms.sort(key=lambda c: c.total_score, reverse=True)
        nms_cands = merged_nms[:max_ik_candidates]
    else:
        nms_cands = _select_with_shoulder_priority(cand_pool, max_ik_candidates)
    stats["nms"] = len(nms_cands)

    final_entries: List[Tuple[GraspCandidate, np.ndarray, np.ndarray]] = []
    needs_unwind_map: Dict[int, bool] = {}
    posture_cost_map: Dict[int, float] = {}
    joint_margin_map: Dict[int, float] = {}
    if ik_check_fn is not None and nms_cands:
        def _eval_ik(backoff_val: float, lift_val: float, *, rot_tol_deg: Optional[float] = None):
            local_poses = {}
            local_unwind: Dict[int, bool] = {}
            local_posture: Dict[int, float] = {}
            local_margin: Dict[int, float] = {}
            chains_orig = []
            chains_flip = []
            flip_poses = {}
            use_sym = bool(eval_symmetric_roll and spec.orientation_controllable)
            for c in nms_cands:
                tp, tl = _make_pre_and_lift(c.T_base_tcp, backoff_val, lift_val)
                local_poses[id(c)] = (tp, tl)
                chain = [tp.tolist(), c.T_base_tcp.tolist(), tl.tolist()]
                if post_place_center is not None:
                    plc = np.asarray(post_place_center, dtype=np.float64).reshape(3)
                    T_post = np.eye(4, dtype=np.float64)
                    T_post[:3, :3] = c.T_base_tcp[:3, :3].copy()
                    T_post[:3, 3] = plc + np.array([0.0, 0.0, 0.055], dtype=np.float64)
                    chain.append(T_post.tolist())
                chains_orig.append(chain)
                if use_sym:
                    T_flip = c.T_base_tcp.copy()
                    T_flip[:3, :3] = T_flip[:3, :3] @ _R_FLIP_Z
                    tp_f, tl_f = _make_pre_and_lift(T_flip, backoff_val, lift_val)
                    flip_poses[id(c)] = (T_flip, tp_f, tl_f)
                    chain_f = [tp_f.tolist(), T_flip.tolist(), tl_f.tolist()]
                    if post_place_center is not None:
                        plc = np.asarray(post_place_center, dtype=np.float64).reshape(3)
                        T_post_f = np.eye(4, dtype=np.float64)
                        T_post_f[:3, :3] = T_flip[:3, :3].copy()
                        T_post_f[:3, 3] = plc + np.array([0.0, 0.0, 0.055], dtype=np.float64)
                        chain_f.append(T_post_f.tolist())
                    chains_flip.append(chain_f)

            submit_chains = (chains_orig + chains_flip) if use_sym else chains_orig
            if rot_tol_deg is not None:
                try:
                    ik_resp = ik_check_fn(submit_chains, rot_tol_deg=rot_tol_deg)
                except TypeError:
                    ik_resp = ik_check_fn(submit_chains)
            else:
                ik_resp = ik_check_fn(submit_chains)
            results = (ik_resp or {}).get("results") if isinstance(ik_resp, dict) else None
            n_cand = len(nms_cands)
            has_flip_results = bool(use_sym and isinstance(results, list) and len(results) == 2 * n_cand)
            if not (isinstance(results, list) and (len(results) == n_cand or has_flip_results)):
                return None, local_poses, local_unwind, local_posture, local_margin

            def _score_chain(chain_res):
                if len(chain_res) < 3:
                    return None
                ok_pre = bool(chain_res[0].get("reachable"))
                ok_grasp = bool(chain_res[1].get("reachable"))
                ok_lift = bool(chain_res[2].get("reachable"))
                if not (ok_pre and ok_grasp):
                    return None
                unwind_f = any(bool(r.get("needs_unwind")) for r in chain_res[:3])
                post_bonus = (
                    0.08
                    if (post_place_center is not None and len(chain_res) >= 4 and bool(chain_res[3].get("reachable")))
                    else 0.0
                )
                manip = min(float(r.get("manipulability", 0.0)) for r in chain_res[:2])
                j_margin = min(float(r.get("joint_margin", 0.0)) for r in chain_res[:2])
                has_posture = any("posture_cost" in r for r in chain_res[:2])
                p_cost = max(float(r.get("posture_cost", 0.0)) for r in chain_res[:2]) if has_posture else 0.0
                if has_posture:
                    posture_q = max(0.0, 1.0 - max(0.0, p_cost - 0.10) / 0.28)
                    ik_q = min(1.0, 0.30 * min(1.0, manip / 0.06) + 0.35 * min(1.0, j_margin / 0.15) + 0.35 * posture_q)
                else:
                    ik_q = min(1.0, 0.5 * min(1.0, manip / 0.06) + 0.5 * min(1.0, j_margin / 0.15))
                return (ok_lift, ik_q, post_bonus, unwind_f, has_posture, p_cost, j_margin)

            full_ok: List[Tuple[GraspCandidate, np.ndarray, np.ndarray]] = []
            part_ok: List[Tuple[GraspCandidate, np.ndarray, np.ndarray]] = []
            for idx_c, c in enumerate(nms_cands):
                s_orig = _score_chain(results[idx_c])
                s_flip = _score_chain(results[n_cand + idx_c]) if has_flip_results else None
                chose_flip = False
                chosen_s = s_orig
                if s_flip is not None:
                    if s_orig is None:
                        chosen_s = s_flip
                        chose_flip = True
                    else:
                        key_o = (int(s_orig[0]), s_orig[1], -s_orig[5], s_orig[6])
                        key_f = (int(s_flip[0]), s_flip[1], -s_flip[5], s_flip[6])
                        if key_f > key_o:
                            allow_flip = True
                            if R_ref is not None:
                                flip_rot_d = grasp_rot_diff_deg(
                                    flip_poses[id(c)][0][:3, :3], R_ref, symmetric_z=False
                                )
                                if flip_rot_d > 125.0:
                                    allow_flip = (s_flip[5] + 0.08 < s_orig[5]) or (s_orig[6] < 0.05)
                                if allow_flip and flip_rot_d > 135.0:
                                    s_flip = (
                                        s_flip[0],
                                        s_flip[1],
                                        s_flip[2],
                                        True,
                                        s_flip[4],
                                        s_flip[5],
                                        s_flip[6],
                                    )
                            if allow_flip:
                                chosen_s = s_flip
                                chose_flip = True
                if chosen_s is None:
                    continue
                ok_lift, ik_q, post_bonus, unwind_f, has_posture, p_cost, j_margin = chosen_s
                if chose_flip:
                    T_f, tp_f, tl_f = flip_poses[id(c)]
                    c.T_base_tcp = T_f
                    local_poses[id(c)] = (tp_f, tl_f)
                    if R_ref is not None:
                        c.rot_delta_deg = grasp_rot_diff_deg(T_f[:3, :3], R_ref, symmetric_z=False)
                local_unwind[id(c)] = unwind_f
                local_posture[id(c)] = p_cost
                local_margin[id(c)] = j_margin
                down_align = max(0.0, float(np.dot(c.T_base_tcp[:3, 2], np.array([0.0, 0.0, -1.0]))))
                c.ik_ok = ok_lift
                c.ik_score = ik_q
                if has_posture:
                    c.total_score = (
                        0.40 * c.score
                        + 0.20 * min(1.0, c.clearance_m / 0.05)
                        + 0.22 * ik_q
                        + 0.10 * down_align
                        + post_bonus
                        - 0.08 * (c.rot_delta_deg / 180.0)
                    )
                else:
                    c.total_score = (
                        0.45 * c.score
                        + 0.20 * min(1.0, c.clearance_m / 0.05)
                        + 0.15 * ik_q
                        + 0.10 * down_align
                        + post_bonus
                        - 0.10 * (c.rot_delta_deg / 180.0)
                    )
                tp, tl = local_poses[id(c)]
                if ok_lift:
                    full_ok.append((c, tp, tl))
                else:
                    tl_low = c.T_base_tcp.copy()
                    tl_low[2, 3] = float(tl_low[2, 3]) + 0.5 * float(lift_val)
                    part_ok.append((c, tp, tl_low))
            return (full_ok if full_ok else part_ok), local_poses, local_unwind, local_posture, local_margin

        entries, _, unwind_first, posture_first, margin_first = _eval_ik(pre_backoff_m, lift_m)
        if entries is not None:
            stats["ik_checked"] = len(nms_cands)
            needs_unwind_map = unwind_first
            posture_cost_map = posture_first
            joint_margin_map = margin_first
            if not entries:
                entries_retry, _, unwind_retry, posture_retry, margin_retry = _eval_ik(
                    ik_retry_backoff_m, ik_retry_lift_m, rot_tol_deg=15.0
                )
                if entries_retry:
                    entries = entries_retry
                    needs_unwind_map = unwind_retry
                    posture_cost_map = posture_retry
                    joint_margin_map = margin_retry
                    stats["ik_relaxed"] = True
            final_entries = entries
            stats["ik_ok"] = len(final_entries)
        else:
            final_entries = [(c, *pose_map[id(c)]) for c in nms_cands]
    else:
        final_entries = [(c, *pose_map[id(c)]) for c in nms_cands]

    final_entries.sort(key=lambda item: item[0].total_score, reverse=True)
    k_lim = max(1, int(max_plans))
    if diverse_top_k and (len(final_entries) > k_lim or (prefer_geometric and len(final_entries) > 1)):
        selected: List[Tuple[GraspCandidate, np.ndarray, np.ndarray]] = []
        if prefer_geometric:
            geo_lead = next(
                (it for it in final_entries if it[0].source != "cgn" and float(it[0].total_score) >= 0.34),
                None,
            )
            if geo_lead is not None:
                selected.append(geo_lead)
                if k_lim >= 2:
                    cgn_lead = next((it for it in final_entries if it[0].source == "cgn"), None)
                    if cgn_lead is not None:
                        selected.append(cgn_lead)
        if not selected:
            selected.append(final_entries[0])
            # Guarantee balanced source diversity (CGN vs geometric) for VLM when both families survive IK.
            if k_lim >= 2:
                lead_is_cgn = final_entries[0][0].source == "cgn"
                opp_quota = 2 if k_lim >= 4 else 1
                added_opp = 0
                for it in final_entries[1:]:
                    if (it[0].source == "cgn") != lead_is_cgn:
                        selected.append(it)
                        added_opp += 1
                        if added_opp >= opp_quota or len(selected) >= k_lim:
                            break
        for item in final_entries:
            if len(selected) >= k_lim:
                break
            if any(id(item[0]) == id(s[0]) for s in selected):
                continue
            c = item[0]
            if all(
                (float(np.linalg.norm(c.T_base_tcp[:3, 3] - s[0].T_base_tcp[:3, 3])) >= 0.025)
                or (grasp_rot_diff_deg(c.T_base_tcp[:3, :3], s[0].T_base_tcp[:3, :3]) >= 25.0)
                or (c.source != s[0].source)
                for s in selected
            ):
                selected.append(item)
        if len(selected) < k_lim:
            used_ids = {id(s[0]) for s in selected}
            for item in final_entries:
                if id(item[0]) not in used_ids:
                    selected.append(item)
                    if len(selected) >= k_lim:
                        break
    else:
        selected = final_entries[:k_lim]

    plans = [
        GraspPlan(
            T_pre=tp,
            T_grasp=c.T_base_tcp,
            T_lift=tl,
            width_m=c.width_m,
            score=c.total_score,
            clearance_m=c.clearance_m,
            ik_ok=c.ik_ok,
            meta={
                "source": c.source,
                "cgn_score": round(c.score, 4),
                "ik_score": round(c.ik_score, 4),
                "rot_delta_deg": round(c.rot_delta_deg, 1),
                "needs_unwind": bool(needs_unwind_map.get(id(c), False)),
                "posture_cost": round(float(posture_cost_map.get(id(c), 0.0)), 4),
                "joint_margin": round(float(joint_margin_map.get(id(c), 0.0)), 4),
            },
        )
        for c, tp, tl in selected
    ]
    return plans, stats


# ---------------------------------------------------------------------------
# 3D point-cloud collision-aware waypoint planner
# ---------------------------------------------------------------------------
def segment_obstacle_hits(
    p_a: np.ndarray,
    p_b: np.ndarray,
    obs_pts: Optional[np.ndarray],
    horiz_radius_m: float = 0.06,
    z_below_m: float = 0.04,
    z_above_m: float = 0.14,
) -> Tuple[int, float]:
    """Count obstacle points inside swept vertical cylinder along ``p_a -> p_b``."""
    if obs_pts is None:
        return 0, float("-inf")
    pts = np.asarray(obs_pts, dtype=np.float64).reshape(-1, 3)
    if pts.shape[0] == 0:
        return 0, float("-inf")

    a = np.asarray(p_a, dtype=np.float64).reshape(3)
    b = np.asarray(p_b, dtype=np.float64).reshape(3)
    d = b - a
    d_xy = d[:2]
    d_xy_sq = float(np.dot(d_xy, d_xy))

    if d_xy_sq < 1e-12:
        p_xy = np.broadcast_to(a[:2], (pts.shape[0], 2))
        z_lo = min(float(a[2]), float(b[2])) - float(z_below_m)
        z_hi = max(float(a[2]), float(b[2])) + float(z_above_m)
        in_corr = np.linalg.norm(pts[:, :2] - p_xy, axis=1) <= float(horiz_radius_m)
        hits = int(np.sum(in_corr & (pts[:, 2] > z_lo) & (pts[:, 2] < z_hi)))
    else:
        t = np.clip(((pts[:, :2] - a[:2]) @ d_xy) / d_xy_sq, 0.0, 1.0)
        proj_xy = a[:2] + t[:, None] * d_xy[None, :]
        proj_z = a[2] + t * d[2]
        in_corr = np.linalg.norm(pts[:, :2] - proj_xy, axis=1) <= float(horiz_radius_m)
        hits = int(
            np.sum(
                in_corr
                & (pts[:, 2] > proj_z - float(z_below_m))
                & (pts[:, 2] < proj_z + float(z_above_m))
            )
        )

    z_cap = max(float(a[2]), float(b[2]), 0.45) + 0.05
    corr_z = pts[in_corr & (pts[:, 2] <= z_cap), 2]
    corridor_max_z = float(np.percentile(corr_z, 98)) if corr_z.size >= 4 else float("-inf")
    return hits, corridor_max_z


def _dedup_waypoints(p_start: np.ndarray, wps: Sequence[np.ndarray], tol: float = 1e-3) -> List[np.ndarray]:
    out: List[np.ndarray] = []
    prev = p_start
    for wp in wps:
        arr = np.asarray(wp, dtype=np.float64).reshape(3)
        if float(np.linalg.norm(arr - prev)) > tol:
            out.append(arr)
            prev = arr
    return out


def _path_cost(
    p_start: np.ndarray,
    wps: Sequence[np.ndarray],
    obs_pts: Optional[np.ndarray],
    horiz_radius_m: float,
    z_below_m: float,
    z_above_m: float,
) -> Tuple[int, float]:
    total_hits = 0
    total_len = 0.0
    prev = p_start
    for wp in wps:
        h, _ = segment_obstacle_hits(prev, wp, obs_pts, horiz_radius_m, z_below_m, z_above_m)
        total_hits += h
        total_len += float(np.linalg.norm(wp - prev))
        prev = wp
    return total_hits, total_len


def plan_collision_free_waypoints(
    p_start: Sequence[float],
    p_goal: Sequence[float],
    obs_pts: Optional[np.ndarray],
    *,
    horiz_radius_m: float = 0.06,
    z_below_m: float = 0.04,
    z_above_m: float = 0.14,
    z_ceiling_m: float = 0.45,
    max_tol_pts: int = 3,
    prefer_high_transit: bool = False,
    xy_bounds: Tuple[Tuple[float, float], Tuple[float, float]] = ((0.20, 0.85), (-0.48, 0.48)),
) -> List[np.ndarray]:
    """Choose the shortest collision-free 3D waypoint path from ``p_start`` to ``p_goal``.

    Strategies tried in order:
      1. Direct segment (if collision-free and no high-transit descent guard needed).
      2. Over-obstacle gate: vertical lift -> horizontal cruise -> vertical descend.
      3. Lateral XY detour at cruise height around obstacles taller than ``z_ceiling_m``.
    """
    a = np.asarray(p_start, dtype=np.float64).reshape(3)
    b = np.asarray(p_goal, dtype=np.float64).reshape(3)
    if obs_pts is None or len(obs_pts) == 0:
        return _dedup_waypoints(a, [b])

    d_xy = b[:2] - a[:2]
    horiz_dist = float(np.linalg.norm(d_xy))
    if horiz_dist < 0.02:
        return _dedup_waypoints(a, [b])

    direct_hits, corr_max_z = segment_obstacle_hits(a, b, obs_pts, horiz_radius_m, z_below_m, z_above_m)
    if direct_hits <= max_tol_pts and not (prefer_high_transit and a[2] > b[2] + 0.05 and horiz_dist > 0.08):
        return _dedup_waypoints(a, [b])

    # Strategy 2: over-obstacle gate.
    needed_z = max(float(a[2]), float(b[2]))
    if math.isfinite(corr_max_z):
        needed_z = max(needed_z, corr_max_z + float(z_below_m) + 0.05)
    cruise_z = min(float(z_ceiling_m), max(needed_z, float(b[2]) + 0.08))
    gate_wps = _dedup_waypoints(
        a,
        [
            np.array([a[0], a[1], cruise_z], dtype=np.float64),
            np.array([b[0], b[1], cruise_z], dtype=np.float64),
            b,
        ],
    )
    gate_hits, gate_len = _path_cost(a, gate_wps, obs_pts, horiz_radius_m, z_below_m, z_above_m)
    if gate_hits <= max_tol_pts:
        return gate_wps

    # Strategy 3: lateral XY detour around tall obstacles.
    best_wps = gate_wps
    best_cost = (gate_hits, gate_len)
    perp = np.array([-d_xy[1] / horiz_dist, d_xy[0] / horiz_dist], dtype=np.float64)
    (xmin, xmax), (ymin, ymax) = xy_bounds
    for side in (1.0, -1.0):
        for offset in (0.10, 0.16, 0.22, 0.28):
            shift = side * offset * perp
            w1_xy = np.clip(a[:2] + shift, [xmin, ymin], [xmax, ymax])
            w2_xy = np.clip(b[:2] + shift, [xmin, ymin], [xmax, ymax])
            cand_wps = _dedup_waypoints(
                a,
                [
                    np.array([a[0], a[1], cruise_z], dtype=np.float64),
                    np.array([w1_xy[0], w1_xy[1], cruise_z], dtype=np.float64),
                    np.array([w2_xy[0], w2_xy[1], cruise_z], dtype=np.float64),
                    np.array([b[0], b[1], cruise_z], dtype=np.float64),
                    b,
                ],
            )
            cost = _path_cost(a, cand_wps, obs_pts, horiz_radius_m, z_below_m, z_above_m)
            if cost < best_cost:
                best_cost = cost
                best_wps = cand_wps
            if cost[0] <= max_tol_pts:
                return cand_wps
    return best_wps


def rank_bimanual_grasp_pairs(
    plans_left: Sequence[GraspPlan],
    plans_right: Sequence[GraspPlan],
    *,
    min_sep_m: float = 0.08,
    min_y_gap_m: float = 0.04,
    min_path_sep_m: float = 0.08,
    min_path_y_gap_m: float = 0.02,
    palm_offset_m: float = 0.06,
    max_pairs: int = 6,
) -> List[Tuple[float, GraspPlan, GraspPlan, dict]]:
    """Rank symmetric/balanced left-right grasp pairs using pure 3D geometry and posture.

    Hard safety filters keep the left arm on the ``+Y`` side of the right arm and
    separate both grasp centers AND sampled ``T_pre -> T_grasp`` TCP/palm envelopes.
    Balance penalties are soft so asymmetric objects remain graspable while preferring
    level, width-matched pairs.
    """
    scored: List[Tuple[float, GraspPlan, GraspPlan, dict]] = []
    for pl in plans_left:
        T_l = np.asarray(pl.T_grasp, dtype=np.float64).reshape(4, 4)
        Tp_l = np.asarray(pl.T_pre, dtype=np.float64).reshape(4, 4)
        p_l = T_l[:3, 3]
        pp_l = Tp_l[:3, 3]
        z_l = T_l[:3, 2]
        zp_l = Tp_l[:3, 2]
        w_l = float(pl.width_m)
        meta_l = pl.meta or {}
        jm_l = float(meta_l.get("joint_margin", 0.0) or 0.0)
        pc_l = float(meta_l.get("posture_cost", 0.0) or 0.0)
        for pr in plans_right:
            T_r = np.asarray(pr.T_grasp, dtype=np.float64).reshape(4, 4)
            Tp_r = np.asarray(pr.T_pre, dtype=np.float64).reshape(4, 4)
            p_r = T_r[:3, 3]
            pp_r = Tp_r[:3, 3]
            z_r = T_r[:3, 2]
            zp_r = Tp_r[:3, 2]
            y_gap = float(p_l[1] - p_r[1])
            sep = float(np.linalg.norm(p_l - p_r))
            if y_gap < float(min_y_gap_m) or sep < float(min_sep_m):
                continue
            # Sample T_pre -> T_grasp paths to reject crossing/converging approaches and palm collisions.
            path_clear = True
            min_psep = sep
            for u in (0.0, 0.25, 0.5, 0.75, 1.0):
                ql = (1.0 - u) * pp_l + u * p_l
                qr = (1.0 - u) * pp_r + u * p_r
                zlu = (1.0 - u) * zp_l + u * z_l
                zru = (1.0 - u) * zp_r + u * z_r
                n_zl = float(np.linalg.norm(zlu))
                n_zr = float(np.linalg.norm(zru))
                if n_zl > 1e-6:
                    zlu = zlu / n_zl
                if n_zr > 1e-6:
                    zru = zru / n_zr
                palm_l = ql - float(palm_offset_m) * zlu
                palm_r = qr - float(palm_offset_m) * zru
                tcp_d = float(np.linalg.norm(ql - qr))
                palm_d = float(np.linalg.norm(palm_l - palm_r))
                min_psep = min(min_psep, tcp_d, palm_d)
                if (
                    float(ql[1] - qr[1]) < float(min_path_y_gap_m)
                    or tcp_d < float(min_path_sep_m)
                    or palm_d < float(min_path_sep_m)
                ):
                    path_clear = False
                    break
            if not path_clear:
                continue
            w_r = float(pr.width_m)
            meta_r = pr.meta or {}
            jm_r = float(meta_r.get("joint_margin", 0.0) or 0.0)
            pc_r = float(meta_r.get("posture_cost", 0.0) or 0.0)
            base = 0.5 * (float(pl.score) + float(pr.score))
            dz = abs(float(p_l[2] - p_r[2]))
            dw = abs(w_l - w_r)
            dx = abs(float(p_l[0] - p_r[0]))
            ori_z_diff = abs(float(z_l[2] - z_r[2]))
            ori_x_diff = abs(float(z_l[0] - z_r[0]))
            opposing_y = max(0.0, -float(z_l[1]) * float(z_r[1]))
            ik_bonus = 0.10 * min(jm_l, jm_r) - 0.12 * 0.5 * (pc_l + pc_r)
            pair_score = (
                base
                - 4.0 * dz
                - 2.5 * dw
                - 1.0 * dx
                - 0.35 * ori_z_diff
                - 0.25 * ori_x_diff
                + 0.25 * opposing_y
                + ik_bonus
            )
            diag = {
                "pair_score": round(float(pair_score), 4),
                "dz_m": round(dz, 4),
                "dw_m": round(dw, 4),
                "dx_m": round(dx, 4),
                "sep_m": round(sep, 4),
                "min_path_sep_m": round(min_psep, 4),
                "y_gap_m": round(y_gap, 4),
                "width_l_m": round(w_l, 4),
                "width_r_m": round(w_r, 4),
                "source_l": str(meta_l.get("source", "cgn")),
                "source_r": str(meta_r.get("source", "cgn")),
            }
            scored.append((float(pair_score), pl, pr, diag))
    scored.sort(key=lambda item: item[0], reverse=True)
    return scored[: max(1, int(max_pairs))]

