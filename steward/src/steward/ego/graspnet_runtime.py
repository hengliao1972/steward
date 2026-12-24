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
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image, ImageDraw
from scipy.spatial import cKDTree

from steward.ego.graspnet_planner import (
    GraspCandidate,
    GraspNetClient,
    GraspPlan,
    extract_background_cloud,
    level_approach_rotation,
    plan_6dof_grasps,
    plan_collision_free_waypoints,
    rot_diff_deg,
    slerp_rot,
)

FINGER_SETTLE_M = 0.0005
FINGER_HOLD_GAP_M = 0.004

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
    "bowl", "plate", "can", "box", "bottle", "carton", "basket", "cup", "handle",
)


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


def _estimate_outward_normal_xy(
    obj_pts_base: np.ndarray,
    obj_center: np.ndarray,
    cam_pos: np.ndarray,
    scene_pts_base: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Estimate unit horizontal outward normal pointing away from neighboring cabinet mass toward open air."""
    to_cam = np.array([cam_pos[0] - obj_center[0], cam_pos[1] - obj_center[1]], dtype=np.float64)
    if float(np.linalg.norm(to_cam)) < 1e-4:
        to_cam = np.array([-1.0, 0.0], dtype=np.float64)
    to_cam /= float(np.linalg.norm(to_cam))

    ref_dir = to_cam
    has_mass_dir = False
    if scene_pts_base is not None and scene_pts_base.shape[0] >= 30:
        sc = np.asarray(scene_pts_base, dtype=np.float64).reshape(-1, 3)
        if obj_pts_base is not None and obj_pts_base.shape[0] >= 6:
            z_lo = float(np.percentile(obj_pts_base[:, 2], 5)) - 0.02
            z_hi = float(np.percentile(obj_pts_base[:, 2], 95)) + 0.18
        else:
            z_lo = float(obj_center[2]) - 0.05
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
                has_mass_dir = True

    if obj_pts_base is not None and obj_pts_base.shape[0] >= 12:
        xy = obj_pts_base[:, :2] - np.mean(obj_pts_base[:, :2], axis=0, keepdims=True)
        cov = xy.T @ xy / max(1, xy.shape[0])
        vals, vecs = np.linalg.eigh(cov)
        if vals[1] > 2.2 * max(vals[0], 1e-8):
            # Elongated handle/front edge: normal is orthogonal to major horizontal axis.
            n_cand = vecs[:, 0].copy()
            if float(np.dot(n_cand, ref_dir)) < 0.0:
                n_cand = -n_cand
            return np.array([n_cand[0], n_cand[1], 0.0], dtype=np.float64)
    if has_mass_dir:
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
) -> Tuple[float, float, bool]:
    """Pick an unoccupied XY spot inside a wide destination footprint when center is occupied."""
    cx0, cy0 = float(dest.center[0]), float(dest.center[1])
    if (
        float(max(dest.size[0], dest.size[1])) < 0.12
        or scene_pts_base is None
        or scene_pts_base.shape[0] < 30
        or dest.pts_base is None
        or dest.pts_base.shape[0] < 6
    ):
        return cx0, cy0, False

    bmin_xy = np.percentile(dest.pts_base[:, :2], 5, axis=0)
    bmax_xy = np.percentile(dest.pts_base[:, :2], 95, axis=0)
    if mode == "on":
        surf_z = float(np.percentile(dest.pts_base[:, 2], 70))
    else:
        surf_z = float(dest.bottom_z) + 0.02

    pts = np.asarray(scene_pts_base, dtype=np.float64).reshape(-1, 3)
    in_xy = np.all((pts[:, :2] >= bmin_xy - 0.02) & (pts[:, :2] <= bmax_xy + 0.02), axis=1)
    in_z = (pts[:, 2] > surf_z + 0.030) & (pts[:, 2] < surf_z + 0.25)
    far_tcp = np.linalg.norm(pts - np.asarray(tcp_pos, dtype=np.float64).reshape(3), axis=1) > max(
        0.09, 0.5 * float(held_xy) + 0.04
    )
    elev = pts[in_xy & in_z & far_tcp]
    if elev.shape[0] == 0:
        return cx0, cy0, False

    r_chk = max(0.038, 0.45 * float(held_xy))
    center_xy = np.array([cx0, cy0], dtype=np.float64)
    center_cnt = int(np.count_nonzero(np.linalg.norm(elev[:, :2] - center_xy, axis=1) <= r_chk))
    if center_cnt <= 12:
        return cx0, cy0, False

    span = np.maximum(bmax_xy - bmin_xy, 1e-4)
    inset = np.minimum(0.03, 0.22 * span)
    lo = bmin_xy + inset
    hi = bmax_xy - inset
    xs = np.linspace(float(lo[0]), float(hi[0]), 3)
    ys = np.linspace(float(lo[1]), float(hi[1]), 3)
    best_key: Optional[Tuple[int, float]] = None
    best_xy = (cx0, cy0)
    for gx in xs:
        for gy in ys:
            cand = np.array([gx, gy], dtype=np.float64)
            cnt = int(np.count_nonzero(np.linalg.norm(elev[:, :2] - cand, axis=1) <= r_chk))
            dist = float(np.linalg.norm(cand - center_xy))
            key = (cnt, dist)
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

    def to_summary(self) -> dict:
        return {
            "id": self.id,
            "label": self.label,
            "score": round(float(self.score), 3),
            "pos": [round(float(v), 3) for v in self.center],
            "size": [round(float(v), 3) for v in self.size],
            "top_z": round(float(self.top_z), 3),
            "bottom_z": round(float(self.bottom_z), 3),
            "n_pts": int(self.pts_base.shape[0]),
            "img_xy": [round(float(self.img_xy[0]), 2), round(float(self.img_xy[1]), 2)],
        }


def render_som_image(rgb: np.ndarray, objs: Sequence[TrackedObj]) -> np.ndarray:
    """Render clean Set-of-Mark overlay with true-color pixels, colored boxes, and ``[id]`` tags."""
    img = Image.fromarray(np.asarray(rgb, dtype=np.uint8).copy())
    draw = ImageDraw.Draw(img)
    h, w = img.height, img.width
    for o in objs:
        col = _SOM_PALETTE[o.id % len(_SOM_PALETTE)]
        x0, y0, x1, y1 = o.box_xyxy
        draw.rectangle([x0, y0, x1, y1], outline=col, width=2)
        tag = f"[{o.id}] {o.label}"
        tx = max(2, min(x0, w - 90))
        ty = max(2, y0 - 14) if y0 >= 16 else min(h - 16, y1 + 2)
        tw = min(w - tx - 1, max(28, 7 * len(tag) + 6))
        draw.rectangle([tx, ty, tx + tw, ty + 14], fill=col)
        draw.text((tx + 3, ty + 1), tag[: max(4, (tw - 4) // 6)], fill=(15, 15, 15))
    return np.asarray(img, dtype=np.uint8)


def render_crop_grid(
    rgb: np.ndarray,
    objs: Sequence[TrackedObj],
    cell_px: int = 160,
    max_cols: int = 4,
) -> Optional[np.ndarray]:
    """Tile zoomed crops of every tracked object with ``[id] label`` headers for VLM verification."""
    if not objs:
        return None
    arr = np.asarray(rgb, dtype=np.uint8)
    h, w = arr.shape[:2]
    n = len(objs)
    cols = max(1, min(int(max_cols), n))
    rows = int(math.ceil(n / cols))
    header_h = 20
    tile_h = int(cell_px) + header_h
    tile_w = int(cell_px)
    grid = Image.new("RGB", (cols * tile_w, rows * tile_h), (24, 24, 24))
    draw = ImageDraw.Draw(grid)
    src = Image.fromarray(arr)
    for idx, o in enumerate(objs):
        r, c = divmod(idx, cols)
        x0, y0, x1, y1 = o.box_xyxy
        bw, bh = max(1, x1 - x0), max(1, y1 - y0)
        pad_x = max(8, int(round(0.18 * bw)))
        pad_y = max(8, int(round(0.18 * bh)))
        cx0 = max(0, x0 - pad_x)
        cy0 = max(0, y0 - pad_y)
        cx1 = min(w, x1 + pad_x)
        cy1 = min(h, y1 + pad_y)
        crop = src.crop((cx0, cy0, cx1, cy1)).resize((tile_w, int(cell_px)), Image.LANCZOS)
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

    def __init__(self, base_url: str, timeout_s: float = 60.0):
        self.base_url = base_url.rstrip("/")
        self.timeout_s = float(timeout_s)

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
        return json.loads(self._get("/identity", timeout=10.0).decode("utf-8"))

    def proprioception(self) -> dict:
        return json.loads(self._get("/sensors/proprioception", timeout=10.0).decode("utf-8"))

    def kinematics(self) -> dict:
        return json.loads(self._get("/sensors/kinematics", timeout=10.0).decode("utf-8"))

    def rgbd(self, camera: str = "agentview") -> dict:
        return _decode_rgbd_npz(self._get(f"/sensors/rgbd?camera={camera}", timeout=self.timeout_s))

    def command(self, cmd: dict) -> dict:
        return self._post("/command", cmd, timeout=15.0)

    def step(self, seconds: float = 0.05) -> float:
        res = self._post("/clock/wait", {"seconds": float(seconds), "timeoutS": 30.0}, timeout=35.0)
        return float(res["t"])

    def ik_check(self, chains: list, **kwargs) -> Optional[dict]:
        payload = {"chains": chains, **kwargs}
        try:
            return self._post("/ik", payload, timeout=20.0)
        except Exception:
            return None

    def tcp_pose(self, prop: Optional[dict] = None) -> np.ndarray:
        p = prop if prop is not None else self.proprioception()
        raw = p.get("tcp")
        if raw is not None:
            arr = np.asarray(raw, dtype=np.float64)
            if arr.shape == (4, 4) and np.all(np.isfinite(arr)):
                return arr
        return np.asarray(json.loads(self._get("/tcp").decode("utf-8"))["tcp"], dtype=np.float64).reshape(4, 4)

    @staticmethod
    def finger_gap(prop: dict) -> float:
        fq = (prop.get("gripper") or {}).get("fingerQpos") or []
        return float(sum(abs(float(q)) for q in fq))

    def set_gripper(self, action: str, max_settle_steps: int = 10) -> dict:
        self.command({"gripper": action})
        prev_gap: Optional[float] = None
        settled_cnt = 0
        gap = 0.0
        for step_i in range(max_settle_steps):
            self.step(0.05)
            prop = self.proprioception()
            gap = self.finger_gap(prop)
            if prev_gap is not None and abs(gap - prev_gap) < FINGER_SETTLE_M:
                settled_cnt += 1
                if step_i >= 2 and settled_cnt >= 2:
                    break
            else:
                settled_cnt = 0
            prev_gap = gap
        holding = bool(action == "close" and gap > FINGER_HOLD_GAP_M)
        return {"state": action, "gap_m": round(gap, 5), "holding": holding}

    def move_tcp_6dof(
        self,
        T_goal: np.ndarray,
        *,
        tol_pos: float = 0.012,
        tol_rot_rad: float = 0.10,
        step_m: float = 0.085,
        max_steps_per_wp: int = 18,
        contact_stop_z: Optional[float] = None,
    ) -> Tuple[bool, bool]:
        """Interpolate Cartesian + SLERP directly via ``{"tcp": 4x4}``; returns ``(reached, contact_stopped)``."""
        T_cur = self.tcp_pose()
        T_tgt = np.asarray(T_goal, dtype=np.float64).reshape(4, 4)
        p0, R0 = T_cur[:3, 3].copy(), T_cur[:3, :3].copy()
        p1, R1 = T_tgt[:3, 3].copy(), T_tgt[:3, :3].copy()
        dist = float(np.linalg.norm(p1 - p0))
        ang_rad = math.radians(rot_diff_deg(R0, R1))
        n_wp = max(1, int(math.ceil(max(dist / max(step_m, 0.01), ang_rad / 0.35))))
        descending = contact_stop_z is not None and p1[2] < p0[2] - 0.005

        reached = True
        contact_stopped = False
        for k in range(1, n_wp + 1):
            frac = k / n_wp
            T_wp = np.eye(4, dtype=np.float64)
            T_wp[:3, :3] = slerp_rot(R0, R1, frac)
            T_wp[:3, 3] = p0 + frac * (p1 - p0)
            self.command({"tcp": np.round(T_wp, 5).tolist()})
            is_last = (k == n_wp)
            wp_tol_p = tol_pos if is_last else max(tol_pos * 2.0, 0.028)
            wp_tol_r = tol_rot_rad if is_last else max(tol_rot_rad * 2.0, 0.28)
            prev_T: Optional[np.ndarray] = None
            stall = 0
            for tick in range(max_steps_per_wp):
                self.step(0.05)
                T_now = self.tcp_pose()
                dp = float(np.linalg.norm(T_now[:3, 3] - T_wp[:3, 3]))
                da = math.radians(rot_diff_deg(T_now[:3, :3], T_wp[:3, :3]))
                if dp <= wp_tol_p and da <= wp_tol_r:
                    break
                if prev_T is not None:
                    d_pos = float(np.linalg.norm(T_now[:3, 3] - prev_T[:3, 3]))
                    d_deg = rot_diff_deg(T_now[:3, :3], prev_T[:3, :3])
                    if d_pos < 0.001 and d_deg < 0.5:
                        stall += 1
                        if descending and tick >= 2 and stall >= 3 and T_now[2, 3] <= float(contact_stop_z) + 0.055:
                            contact_stopped = True
                            break
                        if stall >= 5:
                            if is_last:
                                reached = False
                            break
                    else:
                        stall = 0
                prev_T = T_now
            else:
                if is_last:
                    T_now = self.tcp_pose()
                    reached = float(np.linalg.norm(T_now[:3, 3] - p1)) <= wp_tol_p * 1.5
            if contact_stopped:
                break
        return reached, contact_stopped

    def move_tcp_collision_free(
        self,
        T_goal: np.ndarray,
        obs_pts: Optional[np.ndarray],
        *,
        horiz_radius_m: float = 0.06,
        z_below_m: float = 0.04,
        z_above_m: float = 0.14,
        z_ceiling_m: float = 0.55,
        prefer_high_transit: bool = False,
        step_m: float = 0.09,
        tol_pos: float = 0.015,
    ) -> bool:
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
        ok = True
        n = len(wps)
        for idx, wp_p in enumerate(wps):
            frac = (idx + 1) / n
            T_wp = np.eye(4, dtype=np.float64)
            T_wp[:3, :3] = slerp_rot(T_cur[:3, :3], T_tgt[:3, :3], frac)
            T_wp[:3, 3] = wp_p
            is_last = (idx == n - 1)
            r_ok, _ = self.move_tcp_6dof(
                T_wp,
                tol_pos=tol_pos if is_last else 0.025,
                tol_rot_rad=0.14 if is_last else 0.30,
                step_m=step_m,
                max_steps_per_wp=20,
            )
            ok = ok and r_ok
        return ok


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
        ws_max_radius_m: float = 0.98,
        ws_z_range: Tuple[float, float] = (-0.15, 0.62),
    ):
        self.port = port
        self.sam_client = sam_client
        self.graspnet = graspnet_client
        self.primary_camera = primary_camera
        self.wrist_camera = wrist_camera
        self.sam_threshold = float(sam_threshold)
        self.ws_x_range = (float(ws_x_range[0]), float(ws_x_range[1]))
        self.ws_max_radius_m = float(ws_max_radius_m)
        self.ws_z_range = (float(ws_z_range[0]), float(ws_z_range[1]))

        self.objects: Dict[int, TrackedObj] = {}
        self._next_obj_id: int = 0
        self._home_tcp: Optional[np.ndarray] = None
        self.last_rgb: Optional[np.ndarray] = None
        self.last_som_rgb: Optional[np.ndarray] = None
        self.last_crop_grid_rgb: Optional[np.ndarray] = None
        self.scene_pts_cv: np.ndarray = np.zeros((0, 3))
        self.scene_pts_base: np.ndarray = np.zeros((0, 3))
        self.T_base_cam_cv: np.ndarray = np.eye(4)
        self.last_prompts: List[str] = []

        self.held_id: Optional[int] = None
        self.held_label: Optional[str] = None
        self.held_size: Optional[np.ndarray] = None
        self.held_obj_offset_tcp: Optional[np.ndarray] = None
        self._last_gripper_closed: bool = False

    def capture_raw(self, camera: Optional[str] = None) -> dict:
        cam = camera or self.primary_camera
        kin = self.port.kinematics()
        rgbd = self.port.rgbd(cam)
        view = (kin.get("views") or {}).get(cam) or {}
        T_bc = np.asarray(view["camera_to_base"], dtype=np.float64).reshape(4, 4)
        fovy = float(view.get("fovy") or rgbd["fovy"])
        if cam == self.primary_camera:
            self.last_rgb = rgbd["rgb"]
            self.T_base_cam_cv = T_bc
        return {"rgb": rgbd["rgb"], "depth": rgbd["depth"], "fovy": fovy, "T_base_cam_cv": T_bc, "header": rgbd["header"]}

    def observe(self, prompts: Sequence[str], *, threshold: Optional[float] = None) -> dict:
        """Segment task-relevant open-vocab phrases, unproject with live ``camera_to_base``, render SoM."""
        clean_prompts = [p.strip() for p in prompts if str(p).strip()]
        if not clean_prompts and self.last_prompts:
            clean_prompts = list(self.last_prompts)
        clean_prompts = list(dict.fromkeys(clean_prompts))[:24]
        self.last_prompts = clean_prompts

        cap = self.capture_raw(self.primary_camera)
        rgb, depth, fovy, T_bc = cap["rgb"], cap["depth"], cap["fovy"], cap["T_base_cam_cv"]
        h, w = rgb.shape[:2]
        stride = 2 if max(h, w) >= 512 else 1
        pts_cv, pts_base = _unproject_opencv_cloud(depth, fovy, T_bc, stride=stride)
        # Drop points belonging to the robot arm very close to the current TCP when not holding.
        tcp_T = self.port.tcp_pose(cap["header"])
        if self._home_tcp is None:
            self._home_tcp = tcp_T.copy()
        tcp_p = tcp_T[:3, 3]
        if pts_base.shape[0] > 0 and self.held_id is None:
            near_tcp = np.linalg.norm(pts_base - tcp_p, axis=1) < 0.045
            if int(np.count_nonzero(~near_tcp)) >= 50:
                pts_cv = pts_cv[~near_tcp]
                pts_base = pts_base[~near_tcp]
        self.scene_pts_cv = pts_cv
        self.scene_pts_base = pts_base

        thr = self.sam_threshold if threshold is None else float(threshold)
        raw_dets: list = []
        if clean_prompts:
            png = _png_bytes(rgb)
            # Batch up to 16 prompts per SAM3 request.
            for i in range(0, len(clean_prompts), 16):
                chunk = clean_prompts[i : i + 16]
                raw_dets.extend(self.sam_client.segment(png, chunk, thr))

        # Sort descending by score and deduplicate overlapping masks (IoU > 0.65).
        def _merge_dets(dets_in: list, existing: Optional[list] = None) -> List[Tuple[str, float, np.ndarray, Dict[str, float]]]:
            out_m = list(existing or [])
            dets_sorted = sorted(dets_in, key=lambda d: float(d[1]), reverse=True)
            for label, score, mask in dets_sorted:
                m_bool = np.asarray(mask, dtype=bool)
                if m_bool.shape != (h, w) or int(np.count_nonzero(m_bool)) < 16:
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

        merged = _merge_dets(raw_dets)

        def _build_objs(merged_list: List[Tuple[str, float, np.ndarray, Dict[str, float]]]) -> Dict[int, TrackedObj]:
            out_objs: Dict[int, TrackedObj] = {}
            nid = 0
            for label, score, m_bool, lbls in merged_list:
                ys, xs = np.nonzero(m_bool)
                if ys.size < 16:
                    continue
                if float(ys.size) / float(max(h * w, 1)) > 0.45:
                    continue
                _, o_pts = _unproject_opencv_cloud(depth, fovy, T_bc, mask=m_bool)
                if o_pts.shape[0] < 12:
                    continue
                o_pts = _trim_depth_outliers(o_pts)
                o_pts = _voxel_downsample(o_pts, voxel_m=0.003)
                if o_pts.shape[0] < 10:
                    continue
                center, size, bmin = _robust_bbox(o_pts)
                bmax = bmin + size
                cx_b, cy_b, cz_b = float(center[0]), float(center[1]), float(center[2])
                rad_xy = math.hypot(cx_b, cy_b)
                # Filter out unreachable background structures (walls/rear cabinets) and robot pedestal.
                if (
                    cx_b < self.ws_x_range[0]
                    or cx_b > self.ws_x_range[1]
                    or rad_xy > self.ws_max_radius_m
                    or cz_b < self.ws_z_range[0]
                    or cz_b > self.ws_z_range[1]
                    or (rad_xy < 0.16 and cz_b > 0.08)
                ):
                    continue
                x0, y0, x1, y1 = int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())
                img_xy = (
                    float(0.5 * (x0 + x1) / max(w, 1)),
                    float(0.5 * (y0 + y1) / max(h, 1)),
                )
                out_objs[nid] = TrackedObj(
                    id=nid,
                    label=label,
                    score=score,
                    center=center,
                    size=size,
                    top_z=float(bmax[2]),
                    bottom_z=float(bmin[2]),
                    pts_base=o_pts,
                    mask=m_bool,
                    box_xyxy=(x0, y0, x1, y1),
                    labels=lbls,
                    img_xy=img_xy,
                )
                nid += 1
            return out_objs

        objs = _build_objs(merged)
        # Low-recall open-vocab fallback when specific phrases miss tabletop items (e.g. "cream cheese").
        if len(objs) < 3:
            png = _png_bytes(rgb)
            seen_l = {p.lower() for p in clean_prompts}
            fb_prompts = [p for p in _FALLBACK_OPEN_PROMPTS if p not in seen_l]
            if fb_prompts:
                try:
                    fb_dets = self.sam_client.segment(png, fb_prompts, min(thr, 0.25))
                except Exception:
                    fb_dets = []
                if fb_dets:
                    merged = _merge_dets(fb_dets, merged)
                    objs = _build_objs(merged)

        # Persistent 3D object ID tracking across observe() turns (greedy nearest within 6.5 cm).
        new_list = list(objs.values())
        if self.objects and new_list:
            prev_items = list(self.objects.items())
            pairs: List[Tuple[float, int, int]] = []
            for ni, nobj in enumerate(new_list):
                for pid, pobj in prev_items:
                    dist = float(np.linalg.norm(nobj.center - pobj.center))
                    if dist <= 0.065:
                        pairs.append((dist, ni, pid))
            pairs.sort(key=lambda t: t[0])
            used_new: set[int] = set()
            used_prev: set[int] = set()
            assigned: Dict[int, int] = {}
            for _dist, ni, pid in pairs:
                if ni in used_new or pid in used_prev:
                    continue
                used_new.add(ni)
                used_prev.add(pid)
                assigned[ni] = pid
            tracked: Dict[int, TrackedObj] = {}
            for ni, nobj in enumerate(new_list):
                oid = assigned.get(ni)
                if oid is None:
                    oid = self._next_obj_id
                    self._next_obj_id += 1
                nobj.id = oid
                tracked[oid] = nobj
            self.objects = dict(sorted(tracked.items(), key=lambda kv: kv[0]))
        else:
            tracked = {}
            for nobj in new_list:
                oid = self._next_obj_id
                self._next_obj_id += 1
                nobj.id = oid
                tracked[oid] = nobj
            self.objects = tracked
        obj_list = list(self.objects.values())
        self.last_som_rgb = render_som_image(rgb, obj_list)
        self.last_crop_grid_rgb = render_crop_grid(rgb, obj_list)
        return {
            "objects": [o.to_summary() for o in obj_list],
            "n_scene_pts": int(self.scene_pts_base.shape[0]),
            "som_rgb": self.last_som_rgb,
            "crop_grid_rgb": self.last_crop_grid_rgb,
        }

    def _augment_with_wrist_view(self, obj: TrackedObj) -> np.ndarray:
        """Merge ``robot0_eye_in_hand`` points inside ``obj``'s 3D box for sparse/tall/thin/recessed objects."""
        need_wrist = (
            obj.pts_base.shape[0] < 220
            or float(obj.size[2]) >= 0.11
            or float(min(obj.size[0], obj.size[1])) <= 0.055
            or float(obj.bottom_z) >= 0.20
        )
        if not need_wrist:
            return obj.pts_base
        try:
            cap_w = self.capture_raw(self.wrist_camera)
            _, w_pts = _unproject_opencv_cloud(cap_w["depth"], cap_w["fovy"], cap_w["T_base_cam_cv"], stride=2)
            if w_pts.shape[0] == 0:
                return obj.pts_base
            lo = np.percentile(obj.pts_base, 3, axis=0) - 0.025
            hi = np.percentile(obj.pts_base, 97, axis=0) + 0.025
            crop = w_pts[np.all((w_pts >= lo) & (w_pts <= hi), axis=1)]
            if crop.shape[0] < 20:
                return obj.pts_base
            return _voxel_downsample(np.concatenate([obj.pts_base, crop], axis=0), voxel_m=0.003)
        except Exception:
            return obj.pts_base

    def is_holding(self) -> bool:
        prop = self.port.proprioception()
        gap = self.port.finger_gap(prop)
        st = (prop.get("gripper") or {}).get("state")
        return bool(st == "closed" and gap > FINGER_HOLD_GAP_M)

    def state_summary(self) -> dict:
        prop = self.port.proprioception()
        gap = self.port.finger_gap(prop)
        st = (prop.get("gripper") or {}).get("state")
        return {
            "holding": self.held_id is not None and self.is_holding(),
            "held_id": self.held_id,
            "held_label": self.held_label,
            "gripper_state": st,
            "gripper_gap_m": round(gap, 4),
            "objects": [o.to_summary() for o in self.objects.values()],
        }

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
        )
        return (fb_plans[0] if fb_plans else None), fb_stats

    # ------------------------------------------------------------------ 6-DoF skills
    def pick(self, target_id: int) -> dict:
        if target_id not in self.objects:
            return {"ok": False, "skill": "pick", "message": f"unknown target id {target_id}"}
        obj = self.objects[target_id]
        obj_pts = self._augment_with_wrist_view(obj)
        obj_pts_cv = _world_to_opencv(obj_pts, self.T_base_cam_cv)
        bg_pts = extract_background_cloud(self.scene_pts_base, obj_pts, exclude_radius_m=0.015)

        raw_cands = self.graspnet.propose(self.scene_pts_cv, obj_pts_cv, self.T_base_cam_cv)
        T_cur = self.port.tcp_pose()
        plans, stats = plan_6dof_grasps(
            raw_cands,
            bg_pts,
            R_ref=T_cur[:3, :3],
            ik_check_fn=self.port.ik_check,
            target_center=obj.center,
        )
        # Relaxed clearance/backoff retry when strict CGN filtering drops all candidates.
        if not plans and raw_cands:
            plans, rel_stats = plan_6dof_grasps(
                raw_cands,
                bg_pts,
                R_ref=T_cur[:3, :3],
                ik_check_fn=self.port.ik_check,
                pre_backoff_m=0.06,
                lift_m=0.10,
                ik_retry_backoff_m=0.04,
                max_tol_pts=8,
                target_center=obj.center,
            )
            stats = {**rel_stats, "relaxed_collision_retry": True}
        # For thin/flat tabletop objects (height <= 4.5cm), always arm a minor-axis top-down grasp:
        # as the sole attempt if CGN returned 0 plans, or as the final retry slot after CGN misses.
        if float(obj.size[2]) <= 0.045:
            fb_plan, fb_stats = self._make_minor_axis_top_grasp(obj, obj_pts, bg_pts, T_cur[:3, :3])
            if fb_plan is not None:
                if not plans:
                    plans = [fb_plan]
                    stats = {**fb_stats, "geometric_fallback": True}
                else:
                    plans = list(plans[:2]) + [fb_plan]
                    stats = {**stats, "minor_axis_fallback_armed": True}
        elif not plans and float(min(obj.size[0], obj.size[1])) <= 0.14:
            # General geometric fallback for any graspable-sized object when CGN yields 0 feasible plans.
            fb_plan, fb_stats = self._make_minor_axis_top_grasp(obj, obj_pts, bg_pts, T_cur[:3, :3])
            if fb_plan is not None:
                plans = [fb_plan]
                stats = {**fb_stats, "geometric_fallback": True}
        if not plans:
            diag = (
                f"raw={stats.get('raw', 0)}, cf={stats.get('collision_free', 0)}, "
                f"ik={stats.get('ik_reachable', 0)}"
            )
            return {
                "ok": False,
                "skill": "pick",
                "message": f"no feasible 6-DoF grasps for [{target_id}] {obj.label} ({diag})",
                "stats": stats,
            }

        transit_obs = bg_pts
        if transit_obs.shape[0] > 0:
            transit_obs = transit_obs[np.linalg.norm(transit_obs - T_cur[:3, 3], axis=1) > 0.08]

        attempts_log: List[dict] = []
        for idx, gp in enumerate(plans, start=1):
            self.port.set_gripper("open")
            self.port.move_tcp_collision_free(gp.T_pre, transit_obs, prefer_high_transit=True, step_m=0.09, tol_pos=0.018)
            self.port.move_tcp_6dof(gp.T_grasp, tol_pos=0.010, tol_rot_rad=0.10, step_m=0.045, max_steps_per_wp=18)
            grip_close = self.port.set_gripper("close")
            T_close = self.port.tcp_pose()
            raw_off = T_close[:3, :3].T @ (obj.center - T_close[:3, 3])
            cand_off = raw_off.copy() if float(np.linalg.norm(raw_off)) <= 0.15 else None
            self.port.move_tcp_6dof(gp.T_lift, tol_pos=0.022, tol_rot_rad=0.20, step_m=0.08, max_steps_per_wp=18)
            holding = self.is_holding()
            attempts_log.append({
                "attempt": idx,
                "score": round(gp.score, 3),
                "clearance_m": round(gp.clearance_m, 3),
                "ik_ok": gp.ik_ok,
                "close_gap_m": grip_close["gap_m"],
                "holding": holding,
            })
            if holding:
                self.held_id = target_id
                self.held_label = obj.label
                self.held_size = obj.size.copy()
                self.held_obj_offset_tcp = cand_off
                return {
                    "ok": True,
                    "skill": "pick",
                    "target_id": target_id,
                    "label": obj.label,
                    "message": f"picked [{target_id}] {obj.label} on attempt {idx}/{len(plans)} (score={gp.score:.3f})",
                    "stats": stats,
                    "attempts": attempts_log,
                }
            if idx < len(plans):
                self.port.set_gripper("open")
                self.port.move_tcp_6dof(gp.T_pre, tol_pos=0.020, tol_rot_rad=0.20, step_m=0.08, max_steps_per_wp=16)

        self.port.set_gripper("open")
        # Lift vertically to a safe clear height with level wrist so missed picks don't trap local IK or waste steps.
        T_now = self.port.tcp_pose()
        T_ret = T_now.copy()
        T_ret[:3, :3] = level_approach_rotation(T_now[:3, :3], max_tilt_deg=15.0)
        T_ret[2, 3] = max(float(T_now[2, 3]) + 0.16, 0.34)
        self.port.move_tcp_6dof(T_ret, tol_pos=0.025, tol_rot_rad=0.25, step_m=0.09, max_steps_per_wp=12)
        self.held_id = None
        self.held_label = None
        self.held_size = None
        self.held_obj_offset_tcp = None
        return {
            "ok": False,
            "skill": "pick",
            "target_id": target_id,
            "message": f"missed [{target_id}] {obj.label} after {len(plans)} 6-DoF attempts",
            "stats": stats,
            "attempts": attempts_log,
        }

    def place(self, dest_id: int, mode: str = "on") -> dict:
        if not self.is_holding():
            self.held_id = None
            return {"ok": False, "skill": "place", "message": "gripper is empty before place"}
        if dest_id not in self.objects:
            return {"ok": False, "skill": "place", "message": f"unknown destination id {dest_id}"}

        mode_aliases = {
            "in": "into",
            "inside": "into",
            "in_front_of": "front",
            "front_of": "front",
            "left_of": "left",
            "right_of": "right",
            "behind": "back",
            "back_of": "back",
        }
        norm_mode = str(mode or "on").strip().lower()
        norm_mode = mode_aliases.get(norm_mode, norm_mode)
        if norm_mode not in ("on", "into", "front", "back", "left", "right"):
            norm_mode = "on"

        dest = self.objects[dest_id]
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
        R_place = level_approach_rotation(T_cur[:3, :3], max_tilt_deg=40.0)
        off_tcp = self.held_obj_offset_tcp.copy() if self.held_obj_offset_tcp is not None else None

        ox, oy = float(dest.center[0]), float(dest.center[1])
        free_spot_shifted = False
        is_roofed = False
        n_out = np.array([-1.0, 0.0, 0.0], dtype=np.float64)
        front_d = 0.10

        if norm_mode in ("front", "back", "left", "right"):
            right_xy, away_xy = _camera_horizontal_axes(self.T_base_cam_cv)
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
            if norm_mode == "into" and float(dest.size[2]) >= 0.16 and self.scene_pts_base is not None and self.scene_pts_base.shape[0] >= 30:
                near_c = np.linalg.norm(self.scene_pts_base[:, :2] - dest.center[:2], axis=1) <= 0.06
                ceil_pts = self.scene_pts_base[near_c & (self.scene_pts_base[:, 2] >= float(dest.bottom_z) + 0.14)]
                if ceil_pts.shape[0] >= 12:
                    is_roofed = True
                    n_out = _estimate_outward_normal_xy(
                        dest.pts_base, dest.center, self.T_base_cam_cv[:3, 3], scene_pts_base=self.scene_pts_base
                    )
                    if dest.pts_base is not None and dest.pts_base.shape[0] >= 10:
                        proj_n = (dest.pts_base[:, :2] - dest.center[:2]) @ n_out[:2]
                        front_d = float(np.clip(np.percentile(proj_n, 95), 0.04, 0.25))

            if norm_mode == "on":
                ox, oy, free_spot_shifted = _find_free_place_xy(
                    dest, self.scene_pts_base, T_cur[:3, 3], held_xy, norm_mode
                )

            if is_roofed:
                oz = min(float(dest.bottom_z) + 0.03 + 0.45 * held_h, float(dest.top_z) - 0.07)
            elif norm_mode == "into":
                oz = float(dest.bottom_z) + 0.025 + 0.35 * held_h
            else:
                oz = float(dest.top_z) + 0.015 + 0.35 * held_h

        def _build(R_try: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
            if off_tcp is not None:
                wo = R_try @ off_tcp
                px = ox - float(wo[0])
                py = oy - float(wo[1])
                pz = oz - float(np.clip(wo[2], -0.06, 0.035))
            else:
                wo = np.zeros(3, dtype=np.float64)
                px, py, pz = ox, oy, oz
            T_pl = np.eye(4, dtype=np.float64)
            T_pl[:3, :3] = R_try
            T_pl[:3, 3] = [px, py, pz]
            T_app = T_pl.copy()
            if is_roofed:
                T_app[:3, 3] = T_pl[:3, 3] + (front_d + 0.11) * n_out
            else:
                T_app[2, 3] = max(pz + 0.10, float(dest.top_z) + 0.12)
            return T_app, T_pl, wo

        T_approach, T_place, applied_off = _build(R_place)
        # IK yaw search keeping object center aligned with destination target.
        yaw_cands = [0.0, 30.0, -30.0, 60.0, -60.0, 90.0, -90.0, 180.0]
        try_poses, chains = [], []
        for deg in yaw_cands:
            rad = math.radians(deg)
            c_y, s_y = math.cos(rad), math.sin(rad)
            Rz = np.array([[c_y, -s_y, 0.0], [s_y, c_y, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
            th, tp, wo = _build(Rz @ R_place)
            try_poses.append((deg, th, tp, wo))
            chains.append([th.tolist(), tp.tolist()])
        ik_resp = self.port.ik_check(chains)
        res_list = (ik_resp or {}).get("results") if isinstance(ik_resp, dict) else None
        if isinstance(res_list, list) and len(res_list) == len(try_poses):
            for (_deg, th, tp, wo), ch_res in zip(try_poses, res_list):
                if len(ch_res) >= 2 and bool(ch_res[0].get("reachable")) and bool(ch_res[1].get("reachable")):
                    T_approach, T_place, applied_off = th, tp, wo
                    break

        obs_pts = self.scene_pts_base
        if obs_pts.shape[0] > 0:
            obs_pts = obs_pts[np.linalg.norm(obs_pts - T_cur[:3, 3], axis=1) > max(0.08, 0.5 * held_xy + 0.04)]
            obs_pts = extract_background_cloud(obs_pts, dest.pts_base, exclude_radius_m=0.020)

        horiz_r = max(0.06, 0.5 * held_xy + 0.02)
        self.port.move_tcp_collision_free(
            T_approach, obs_pts, horiz_radius_m=horiz_r, z_below_m=0.05, z_above_m=0.14,
            prefer_high_transit=True, step_m=0.09, tol_pos=0.018,
        )
        if is_roofed:
            self.port.move_tcp_6dof(T_place, tol_pos=0.015, tol_rot_rad=0.18, step_m=0.05, max_steps_per_wp=18)
        else:
            self.port.move_tcp_6dof(
                T_place, tol_pos=0.012, tol_rot_rad=0.15, step_m=0.045,
                max_steps_per_wp=18, contact_stop_z=T_place[2, 3],
            )
        self.port.set_gripper("open")
        for _ in range(2):
            self.port.step(0.05)
        self.port.move_tcp_6dof(
            T_approach, tol_pos=0.022, tol_rot_rad=0.20,
            step_m=0.07 if is_roofed else 0.08, max_steps_per_wp=16,
        )

        prev_lbl = self.held_label
        self.held_id = None
        self.held_label = None
        self.held_size = None
        self.held_obj_offset_tcp = None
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
            "free_spot_shifted": free_spot_shifted,
            "horizontal_insert": is_roofed,
            "message": (
                f"placed {prev_lbl or 'object'} {norm_mode} [{dest_id}] {dest.label} "
                f"(off_xy=({applied_off[0]:+.3f},{applied_off[1]:+.3f}){extra_s})"
            ),
        }

    def open_articulated(self, target_id: int, pull_dist_m: float = 0.22) -> dict:
        """Grasp handle via GraspNet 6-DoF (or outward-normal fallback) and pull along ``+n_out``."""
        if target_id not in self.objects:
            return {"ok": False, "skill": "open", "message": f"unknown target id {target_id}"}
        obj = self.objects[target_id]
        obj_pts = self._augment_with_wrist_view(obj)
        n_out = _estimate_outward_normal_xy(
            obj_pts, obj.center, self.T_base_cam_cv[:3, 3], scene_pts_base=self.scene_pts_base
        )

        # Try GraspNet 6-DoF proposals on the handle/drawer region first.
        obj_pts_cv = _world_to_opencv(obj_pts, self.T_base_cam_cv)
        bg_pts = extract_background_cloud(self.scene_pts_base, obj_pts, exclude_radius_m=0.015)
        raw_cands = self.graspnet.propose(self.scene_pts_cv, obj_pts_cv, self.T_base_cam_cv, score_thresh=0.05)
        # Filter handle candidates to align approach with inward drawer normal (-n_out) to avoid oblique jamming.
        aligned_cands = [
            c for c in raw_cands
            if float(np.dot(c.T_base_tcp[:3, 2], -n_out)) >= 0.45
        ]
        T_cur = self.port.tcp_pose()
        plans, stats = plan_6dof_grasps(
            aligned_cands, bg_pts, R_ref=T_cur[:3, :3], ik_check_fn=self.port.ik_check,
            pre_backoff_m=0.06, lift_m=0.0, ik_retry_backoff_m=0.04, ik_retry_lift_m=0.0,
            target_center=obj.center, max_plans=2,
        )
        stats["aligned_candidates"] = len(aligned_cands)

        # Pick approach pose: best aligned CGN grasp, or IK-verified geometric handle grasp along -n_out.
        if plans:
            T_grasp = plans[0].T_grasp.copy()
            T_pre = plans[0].T_pre.copy()
            mode = "graspnet_6dof"
        else:
            T_grasp = np.eye(4, dtype=np.float64)
            T_grasp[:3, :3] = _make_tool_frame(-n_out)
            T_grasp[:3, 3] = obj.center.copy()
            T_pre = T_grasp.copy()
            T_pre[:3, 3] = T_grasp[:3, 3] + 0.08 * n_out
            ik_resp = self.port.ik_check([[T_pre.tolist(), T_grasp.tolist()]])
            res_ch = (ik_resp or {}).get("results") or []
            if res_ch and len(res_ch[0]) >= 2 and not (res_ch[0][0].get("reachable") and res_ch[0][1].get("reachable")):
                # Slight downward tilt (20 deg) when horizontal reach is tight near joint limits.
                app_tilt = (-n_out + np.array([0.0, 0.0, -0.35], dtype=np.float64))
                T_grasp[:3, :3] = _make_tool_frame(app_tilt)
                T_pre = T_grasp.copy()
                T_pre[:3, 3] = T_grasp[:3, 3] - 0.08 * T_grasp[:3, 2]
            mode = "geometric_handle"

        self.port.set_gripper("open")
        self.port.move_tcp_collision_free(T_pre, bg_pts, prefer_high_transit=True, step_m=0.09, tol_pos=0.020)
        self.port.move_tcp_6dof(T_grasp, tol_pos=0.012, tol_rot_rad=0.15, step_m=0.045, max_steps_per_wp=18)
        self.port.set_gripper("close")

        p_start = self.port.tcp_pose()[:3, 3].copy()
        R_hold = self.port.tcp_pose()[:3, :3].copy()
        pulled = 0.0
        for step_d in (0.05, 0.10, 0.15, pull_dist_m):
            T_pull = np.eye(4, dtype=np.float64)
            T_pull[:3, :3] = R_hold
            T_pull[:3, 3] = p_start + float(step_d) * n_out
            reached, _ = self.port.move_tcp_6dof(T_pull, tol_pos=0.018, tol_rot_rad=0.25, step_m=0.06, max_steps_per_wp=14)
            pulled = float(np.dot(self.port.tcp_pose()[:3, 3] - p_start, n_out))
            if not reached and step_d >= 0.10:
                break

        self.port.set_gripper("open")
        T_back = np.eye(4, dtype=np.float64)
        T_back[:3, :3] = R_hold
        T_back[:3, 3] = self.port.tcp_pose()[:3, 3] + 0.08 * n_out
        self.port.move_tcp_6dof(T_back, tol_pos=0.025, tol_rot_rad=0.25, step_m=0.08, max_steps_per_wp=14)
        return {
            "ok": pulled >= 0.04,
            "skill": "open",
            "target_id": target_id,
            "mode": mode,
            "pulled_m": round(pulled, 3),
            "stats": stats,
            "message": f"open [{target_id}] {obj.label} via {mode} pulled={pulled:.3f}m",
        }

    def close_articulated(self, target_id: int, push_dist_m: float = 0.26) -> dict:
        if target_id not in self.objects:
            return {"ok": False, "skill": "close", "message": f"unknown target id {target_id}"}
        obj = self.objects[target_id]
        n_out = _estimate_outward_normal_xy(
            obj.pts_base, obj.center, self.T_base_cam_cv[:3, 3], scene_pts_base=self.scene_pts_base
        )
        if obj.pts_base is not None and obj.pts_base.shape[0] >= 10:
            proj_n = (obj.pts_base[:, :2] - obj.center[:2]) @ n_out[:2]
            front_d = float(np.clip(np.percentile(proj_n, 95), 0.0, 0.25))
        else:
            front_d = 0.0
        p_front = obj.center + front_d * n_out
        p_front[2] = max(float(obj.center[2]), float(obj.bottom_z) + 0.035)
        T_start = np.eye(4, dtype=np.float64)
        T_start[:3, :3] = _make_tool_frame(-n_out)
        T_start[:3, 3] = p_front + 0.06 * n_out

        bg_pts = extract_background_cloud(self.scene_pts_base, obj.pts_base, exclude_radius_m=0.02)
        self.port.set_gripper("close")
        self.port.move_tcp_collision_free(T_start, bg_pts, prefer_high_transit=True, step_m=0.09, tol_pos=0.020)
        p0 = self.port.tcp_pose()[:3, 3].copy()
        pushed = 0.0
        for step_d in (0.08, 0.17, float(push_dist_m)):
            T_push = T_start.copy()
            T_push[:3, 3] = p_front - float(step_d) * n_out
            reached, _ = self.port.move_tcp_6dof(T_push, tol_pos=0.020, tol_rot_rad=0.25, step_m=0.06, max_steps_per_wp=16)
            pushed = float(np.dot(p0 - self.port.tcp_pose()[:3, 3], n_out))
            if not reached and step_d >= 0.14:
                break
        self.port.move_tcp_6dof(T_start, tol_pos=0.025, tol_rot_rad=0.25, step_m=0.08, max_steps_per_wp=14)
        return {
            "ok": pushed >= 0.03,
            "skill": "close",
            "target_id": target_id,
            "pushed_m": round(pushed, 3),
            "message": f"close [{target_id}] {obj.label} pushed={pushed:.3f}m",
        }

    def toggle_control(self, target_id: int, state: str = "on") -> dict:
        """Toggle a rotary knob, dial, or switch via pinch+rotate, falling back to tangential sweep."""
        st = "off" if str(state).strip().lower() == "off" else "on"
        skill_name = f"turn_{st}"
        if target_id not in self.objects:
            return {"ok": False, "skill": skill_name, "message": f"unknown target id {target_id}"}
        obj = self.objects[target_id]
        sign = 1.0 if st == "on" else -1.0
        right_xy, _ = _camera_horizontal_axes(self.T_base_cam_cv)
        bg_pts = extract_background_cloud(self.scene_pts_base, obj.pts_base, exclude_radius_m=0.015)

        R0 = np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, -1.0]], dtype=np.float64)
        T_pre = np.eye(4, dtype=np.float64)
        T_pre[:3, :3] = R0
        T_pre[:3, 3] = np.array([obj.center[0], obj.center[1], obj.top_z + 0.07], dtype=np.float64)

        # Phase A: pinch & rotary twist around world +Z for vertical-axis knobs/dials.
        T_grip = T_pre.copy()
        T_grip[2, 3] = max(obj.bottom_z + 0.004, obj.top_z - min(0.018, 0.55 * float(obj.size[2])))
        self.port.set_gripper("open")
        self.port.move_tcp_collision_free(T_pre, bg_pts, prefer_high_transit=True, step_m=0.09, tol_pos=0.018)
        self.port.move_tcp_6dof(
            T_grip, tol_pos=0.010, tol_rot_rad=0.12, step_m=0.04, max_steps_per_wp=16, contact_stop_z=T_grip[2, 3]
        )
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
            self.port.set_gripper("open")
            self.port.move_tcp_6dof(T_pre, tol_pos=0.022, tol_rot_rad=0.25, step_m=0.08, max_steps_per_wp=14)
            return {
                "ok": True,
                "skill": skill_name,
                "target_id": target_id,
                "mode": "pinch_rotate",
                "message": f"{skill_name} [{target_id}] {obj.label} via pinch_rotate ({int(sign * 90)}deg)",
            }

        # Phase B: closed-gripper horizontal tangential sweep for flush knobs/levers/switches.
        self.port.move_tcp_6dof(T_pre, tol_pos=0.022, tol_rot_rad=0.20, step_m=0.08, max_steps_per_wp=14)
        s_xy = sign * right_xy
        z_sw = max(obj.bottom_z + 0.005, obj.top_z - min(0.012, 0.4 * float(obj.size[2])))
        T_sw_start = np.eye(4, dtype=np.float64)
        T_sw_start[:3, :3] = R0
        T_sw_start[:3, 3] = np.array(
            [obj.center[0] - 0.045 * s_xy[0], obj.center[1] - 0.045 * s_xy[1], z_sw], dtype=np.float64
        )
        T_sw_pre = T_sw_start.copy()
        T_sw_pre[2, 3] = obj.top_z + 0.06
        T_sw_end = T_sw_start.copy()
        T_sw_end[:3, 3] = np.array(
            [obj.center[0] + 0.055 * s_xy[0], obj.center[1] + 0.055 * s_xy[1], z_sw], dtype=np.float64
        )
        T_sw_lift = T_sw_end.copy()
        T_sw_lift[2, 3] = obj.top_z + 0.08

        self.port.move_tcp_6dof(T_sw_pre, tol_pos=0.020, tol_rot_rad=0.20, step_m=0.08, max_steps_per_wp=14)
        self.port.move_tcp_6dof(
            T_sw_start, tol_pos=0.012, tol_rot_rad=0.15, step_m=0.045, max_steps_per_wp=16, contact_stop_z=z_sw
        )
        self.port.move_tcp_6dof(T_sw_end, tol_pos=0.015, tol_rot_rad=0.20, step_m=0.035, max_steps_per_wp=16)
        self.port.move_tcp_6dof(T_sw_lift, tol_pos=0.022, tol_rot_rad=0.25, step_m=0.08, max_steps_per_wp=14)
        return {
            "ok": True,
            "skill": skill_name,
            "target_id": target_id,
            "mode": "tangential_sweep",
            "message": f"{skill_name} [{target_id}] {obj.label} via tangential_sweep",
        }

    def press(self, target_id: int) -> dict:
        return self.toggle_control(target_id, state="on")
