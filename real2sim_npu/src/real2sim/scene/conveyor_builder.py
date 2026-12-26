"""Universal zero-oracle procedural conveyor belt detector & real-actuated roller-belt builder.

Capabilities:
1. Auto-detects static conveyor-belt candidates in any MuJoCo XML scene using general geometric
   and appearance cues (elongated flat slab, aspect ratio >= 2.8, optional industrial keywords
   and dark-green/dark-gray surface), with zero scene-ID or video-name hardcoding.
2. Estimates steady 1D belt linear velocity (direction + m/s) directly from real video frames via
   homography-stabilized dense optical flow projected onto the belt's 2D camera-space travel axis.
3. Upgrades a static box belt into a real physically-actuated MuJoCo roller-belt conveyor:
   - Dense array of hinged <cylinder> rollers with <velocity> actuators (pure frictional contact,
     zero external force / teleportation) whose top tangent matches the original belt z_top exactly.
   - Industrial visual assembly: brushed-aluminum side guardrails with T-slot accents, base frame,
     machined end drive drums with bearing blocks, compact side motor housing, and procedural
     ribbed rubber belt texture.
   - Automatic <keyframe> qpos/ctrl synchronization and `expand_ctrl_for_conveyor(...)` helper.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import shutil
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import cv2
import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation as Rot

HERE = Path(__file__).resolve().parent
PERCEPTION_DIR = HERE.parent / "perception"
if str(PERCEPTION_DIR) not in sys.path:
    sys.path.insert(0, str(PERCEPTION_DIR))


CONVEYOR_KEYWORDS = ("conveyor", "belt", "roller", "track", "feeder", "transport")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _parse_floats(text: str | None) -> list[float]:
    if not text:
        return []
    return [float(x) for x in text.strip().split()]


def _fmt_floats(vals: list[float] | np.ndarray, prec: int = 6) -> str:
    return " ".join(f"{float(v):.{prec}f}" for v in vals)


def _quat_from_rotmat(R: np.ndarray) -> np.ndarray:
    """Return MuJoCo quaternion (w, x, y, z) from 3x3 rotation matrix."""
    q_xyzw = Rot.from_matrix(R).as_quat()
    return np.array([q_xyzw[3], q_xyzw[0], q_xyzw[1], q_xyzw[2]], dtype=np.float64)


def _generate_procedural_textures(out_dir: Path) -> tuple[Path, Path]:
    """Create procedural ribbed rubber roller texture and brushed aluminum texture."""
    out_dir.mkdir(parents=True, exist_ok=True)
    belt_tex = out_dir / "conveyor_belt_ribbed_tex.png"
    alum_tex = out_dir / "conveyor_alum_brushed_tex.png"

    # 1) Dark industrial green-slate rubber with high-contrast grip ribs (clearly shows rotation)
    h, w = 256, 256
    base = np.zeros((h, w, 3), dtype=np.uint8)
    # RGB: deep industrial rubber green-slate
    base[:, :] = (34, 72, 58)
    rng = np.random.default_rng(42)
    noise = rng.integers(-6, 7, size=(h, w, 1))
    base = np.clip(base.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    # Periodic raised ribs along circumference (rows) so roller spin is visually unmistakable
    for r0 in range(0, h, 32):
        base[r0:r0 + 5, :] = np.clip(base[r0:r0 + 5, :].astype(np.int16) + 28, 0, 255).astype(np.uint8)
        base[r0 + 5:r0 + 8, :] = np.clip(base[r0 + 5:r0 + 8, :].astype(np.int16) - 18, 0, 255).astype(np.uint8)
    # Subtle edge wear guides near left/right margins
    base[:, 8:14] = (68, 118, 96)
    base[:, w - 14:w - 8] = (68, 118, 96)
    ok1 = cv2.imwrite(str(belt_tex), cv2.cvtColor(base, cv2.COLOR_RGB2BGR))
    if not ok1:
        raise IOError(f"Failed to write procedural belt texture: {belt_tex}")

    # 2) Brushed extruded aluminum for rails & housing
    alum = np.full((128, 256, 3), 186, dtype=np.uint8)
    streaks = rng.integers(-14, 15, size=(128, 1, 1))
    alum = np.clip(alum.astype(np.int16) + streaks, 140, 225).astype(np.uint8)
    # T-slot center groove
    alum[54:74, :] = (78, 84, 88)
    alum[52:54, :] = (218, 222, 226)
    alum[74:76, :] = (130, 136, 140)
    ok2 = cv2.imwrite(str(alum_tex), cv2.cvtColor(alum, cv2.COLOR_RGB2BGR))
    if not ok2:
        raise IOError(f"Failed to write procedural aluminum texture: {alum_tex}")
    return belt_tex, alum_tex


def detect_conveyor_candidates(
    scene_xml: Path,
    keyframe: str = "stand",
    min_score: float = 4.0,
) -> list[dict[str, Any]]:
    """Detect static conveyor-belt box geoms in a MuJoCo scene via general geometry + cues."""
    m = mj.MjModel.from_xml_path(str(scene_xml))
    d = mj.MjData(m)
    kid = mj.mj_name2id(m, mj.mjtObj.mjOBJ_KEY, keyframe)
    if kid >= 0:
        mj.mj_resetDataKeyframe(m, d, kid)
    else:
        mj.mj_resetData(m, d)
    mj.mj_forward(m, d)

    # Identify bodies belonging to articulated trees (hinge/slide/ball joints) vs top-level free bodies
    articulated_bodies: set[int] = set()
    free_bodies: set[int] = set()
    actuated_roller_centers: list[np.ndarray] = []
    for j in range(m.njnt):
        bi_j = int(m.jnt_bodyid[j])
        jt = int(m.jnt_type[j])
        if jt == int(mj.mjtJoint.mjJNT_FREE):
            free_bodies.add(bi_j)
        else:
            articulated_bodies.add(bi_j)

    # Detect already-actuated roller conveyors (velocity actuators on cylindrical hinge rollers)
    for ai in range(m.nu):
        trn_id = int(m.actuator_trnid[ai, 0])
        if trn_id < 0 or trn_id >= m.njnt:
            continue
        if int(m.jnt_type[trn_id]) != int(mj.mjtJoint.mjJNT_HINGE):
            continue
        bi_r = int(m.jnt_bodyid[trn_id])
        # Check if this body has a cylinder geom
        has_cyl = False
        for gi_r in range(m.ngeom):
            if int(m.geom_bodyid[gi_r]) == bi_r and int(m.geom_type[gi_r]) == int(mj.mjtGeom.mjGEOM_CYLINDER):
                has_cyl = True
                break
        if has_cyl:
            actuated_roller_centers.append(d.xpos[bi_r].copy())

    # Precompute horizontal box slabs for pure-geometric multi-tier shelf/rack rejection
    horiz_boxes: list[tuple[int, np.ndarray, float, float]] = []
    for gj in range(m.ngeom):
        if int(m.geom_type[gj]) != int(mj.mjtGeom.mjGEOM_BOX):
            continue
        Rj = d.geom_xmat[gj].reshape(3, 3)
        z_dj = np.abs(Rj[2, :])
        uj = int(np.argmax(z_dj))
        if z_dj[uj] < 0.90:
            continue
        hj = [k for k in range(3) if k != uj]
        szj = m.geom_size[gj]
        hl_j = float(max(szj[hj[0]], szj[hj[1]]))
        hw_j = float(min(szj[hj[0]], szj[hj[1]]))
        horiz_boxes.append((gj, d.geom_xpos[gj].copy(), hl_j, hw_j))

    candidates: list[dict[str, Any]] = []
    for gi in range(m.ngeom):
        if int(m.geom_type[gi]) != int(mj.mjtGeom.mjGEOM_BOX):
            continue
        bi = int(m.geom_bodyid[gi])
        # Exclude any geom belonging to an articulated kinematic subtree (robots, doors, drawers)
        cur = bi
        is_articulated = False
        has_free_ancestor = False
        while cur > 0:
            if cur in articulated_bodies:
                is_articulated = True
                break
            if cur in free_bodies:
                has_free_ancestor = True
            cur = int(m.body_parentid[cur])
        if is_articulated:
            continue

        gname = mj.mj_id2name(m, mj.mjtObj.mjOBJ_GEOM, gi) or f"geom_{gi}"
        bname = mj.mj_id2name(m, mj.mjtObj.mjOBJ_BODY, bi) or f"body_{bi}"
        mat_id = int(m.geom_matid[gi])
        mname = (mj.mj_id2name(m, mj.mjtObj.mjOBJ_MATERIAL, mat_id) or "") if mat_id >= 0 else ""

        size = m.geom_size[gi].copy()  # half-extents in geom local frame
        R = d.geom_xmat[gi].reshape(3, 3).copy()
        pos = d.geom_xpos[gi].copy()

        # Identify which local axis aligns most closely with world +Z
        z_dots = np.abs(R[2, :])
        up_idx = int(np.argmax(z_dots))
        if z_dots[up_idx] < 0.90:
            continue  # Not a horizontal slab

        horiz_idxs = [i for i in range(3) if i != up_idx]
        if size[horiz_idxs[0]] >= size[horiz_idxs[1]]:
            long_idx, wide_idx = horiz_idxs[0], horiz_idxs[1]
        else:
            long_idx, wide_idx = horiz_idxs[1], horiz_idxs[0]

        half_l = float(size[long_idx])
        half_w = float(size[wide_idx])
        half_h = float(size[up_idx])
        z_top = float(pos[2] + half_h)

        # General geometric bounds for a tabletop/floor conveyor belt surface
        if half_w < 0.025 or half_w > 0.35:
            continue
        if half_l < 0.15 or half_l > 2.50:
            continue
        if half_h > 0.08:
            continue
        if z_top < 0.25:
            continue
        aspect = half_l / max(1e-6, half_w)
        if aspect < 2.8:
            continue

        # Exclude thin side rails/walls (very narrow and taller than wide)
        if half_w < 0.025 or half_h > half_w * 0.85:
            continue

        # Compute general semantic + appearance + flanking-rail geometry score
        text_l = f"{bname} {gname} {mname}".lower()
        is_rail_or_frame = any(
            k in text_l for k in (
                "rail_left", "rail_right", "rail_side", "rail_l", "rail_r",
                "guardrail", "frame", "end_", "motor", "guard", "leg", "apron", "edge_",
                "shelf", "rack", "keyboard", "desk", "cable", "partition", "cabinet",
                "drawer", "monitor", "chair", "stool", "mat_base",
            )
        )
        if is_rail_or_frame:
            continue

        # Pure geometric check 1: skip slabs directly underneath an already-actuated roller array
        if len(actuated_roller_centers) >= 5:
            rc = np.asarray(actuated_roller_centers, dtype=np.float64)
            in_xy = (np.abs(rc[:, 0] - pos[0]) <= max(half_l, half_w) + 0.08) & (
                np.abs(rc[:, 1] - pos[1]) <= max(half_l, half_w) + 0.08
            )
            in_z = (rc[:, 2] >= z_top - 0.03) & (rc[:, 2] <= z_top + 0.08)
            if int(np.sum(in_xy & in_z)) >= 5:
                continue

        # Pure geometric check 2: skip multi-tier vertically stacked shelves/racks
        is_stacked_shelf = False
        for gj, pj, hl_j, hw_j in horiz_boxes:
            if gj == gi:
                continue
            dz = abs(float(pj[2] - pos[2]))
            if 0.10 <= dz <= 0.65:
                dxy = float(np.hypot(pj[0] - pos[0], pj[1] - pos[1]))
                if dxy <= max(0.12, half_w * 0.6) and (0.70 * half_l <= hl_j <= 1.45 * half_l):
                    is_stacked_shelf = True
                    break
        if is_stacked_shelf:
            continue

        kw_hit = any(k in text_l for k in CONVEYOR_KEYWORDS)
        rgba = m.geom_rgba[gi].copy()
        if mat_id >= 0:
            rgba = m.mat_rgba[mat_id].copy()
        r_c, g_c, b_c = float(rgba[0]), float(rgba[1]), float(rgba[2])
        lum = 0.299 * r_c + 0.587 * g_c + 0.114 * b_c
        dark_green_or_gray = (lum < 0.45) or (g_c > r_c * 1.15 and g_c > b_c * 1.02 and lum < 0.60)

        u_long = R[:, long_idx].copy()
        u_long[2] = 0.0
        u_long /= max(1e-9, float(np.linalg.norm(u_long)))
        u_up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        u_wide = np.cross(u_up, u_long)
        u_wide /= max(1e-9, float(np.linalg.norm(u_wide)))

        # Pure geometric cue: check if thin parallel side rails flank both +/-u_wide edges of this slab
        has_left_flank = False
        has_right_flank = False
        for gj in range(m.ngeom):
            if gj == gi or int(m.geom_type[gj]) != int(mj.mjtGeom.mjGEOM_BOX):
                continue
            dp = d.geom_xpos[gj] - pos
            if abs(float(dp[2])) > 0.08:
                continue
            lat = float(np.dot(dp[:2], u_wide[:2]))
            lon = abs(float(np.dot(dp[:2], u_long[:2])))
            if lon > half_l * 0.25:
                continue
            sz_j = m.geom_size[gj]
            if float(np.max(sz_j)) < half_l * 0.65:
                continue
            if float(np.min(sz_j)) > 0.025:
                continue
            if half_w * 0.85 <= lat <= half_w + 0.04:
                has_right_flank = True
            elif -(half_w + 0.04) <= lat <= -half_w * 0.85:
                has_left_flank = True
        has_flanking_rails = has_left_flank and has_right_flank

        # Free-jointed bodies are only accepted when they are substantial conveyor assemblies
        if has_free_ancestor:
            if not (half_l >= 0.22 and aspect >= 3.5 and (has_flanking_rails or kw_hit)):
                continue

        # Non-keyword slabs without flanking rails must be substantial elongated belts (rejects keyboards/pads)
        if (not kw_hit) and (not has_flanking_rails):
            if half_l < 0.22 or aspect < 4.0:
                continue

        score = 0.0
        if kw_hit:
            score += 5.0
        if "belt" in text_l:
            score += 3.0
        if has_flanking_rails:
            score += 2.5
        if aspect >= 3.5:
            score += 2.0
        elif aspect >= 2.8:
            score += 1.0
        if half_h <= 0.025:
            score += 1.5
        if dark_green_or_gray:
            score += 1.5

        if score < min_score:
            continue

        candidates.append({
            "geom_id": gi,
            "geom_name": gname,
            "geom_has_explicit_name": mj.mj_id2name(m, mj.mjtObj.mjOBJ_GEOM, gi) is not None,
            "geom_size_raw": np.round(size, 6).tolist(),
            "up_idx": up_idx,
            "body_id": bi,
            "body_name": bname,
            "parent_is_free_body": has_free_ancestor,
            "material_name": mname,
            "score": round(score, 3),
            "keyword_hit": kw_hit,
            "has_flanking_rails": has_flanking_rails,
            "dark_surface": dark_green_or_gray,
            "aspect_ratio": round(aspect, 3),
            "center_xyz": np.round(pos, 6).tolist(),
            "z_top": round(z_top, 6),
            "half_l": round(half_l, 6),
            "half_w": round(half_w, 6),
            "half_h": round(half_h, 6),
            "u_long": np.round(u_long, 6).tolist(),
            "u_wide": np.round(u_wide, 6).tolist(),
            "u_up": [0.0, 0.0, 1.0],
        })

    candidates.sort(key=lambda c: (-c["score"], -c["aspect_ratio"]))
    return candidates


def _project_world_to_px(pts_w: np.ndarray, cam: dict[str, Any]) -> np.ndarray:
    """Project (N, 3) world points to (N, 2) pixel coordinates."""
    rel = pts_w - cam["pos"][None, :]
    pts_c = rel @ cam["mat"]  # OpenGL: +X right, +Y up, -Z forward
    z = np.maximum(1e-4, -pts_c[:, 2])
    u = cam["cx"] + cam["fx"] * (pts_c[:, 0] / z)
    v = cam["cy"] - cam["fy"] * (pts_c[:, 1] / z)
    return np.stack([u, v], axis=-1)


def _get_camera_info(scene_xml: Path, camera_name: str = "main_cam", keyframe: str = "stand", width: int = 640, height: int = 480) -> dict[str, Any]:
    m = mj.MjModel.from_xml_path(str(scene_xml))
    d = mj.MjData(m)
    kid = mj.mj_name2id(m, mj.mjtObj.mjOBJ_KEY, keyframe)
    if kid >= 0:
        mj.mj_resetDataKeyframe(m, d, kid)
    mj.mj_forward(m, d)
    cam_id = mj.mj_name2id(m, mj.mjtObj.mjOBJ_CAMERA, camera_name)
    if cam_id < 0:
        cam_id = 0
    fovy_deg = float(m.cam_fovy[cam_id])
    fy = 0.5 * height / math.tan(math.radians(fovy_deg) * 0.5)
    return {
        "width": width,
        "height": height,
        "fx": fy,
        "fy": fy,
        "cx": 0.5 * (width - 1),
        "cy": 0.5 * (height - 1),
        "pos": d.cam_xpos[cam_id].copy(),
        "mat": d.cam_xmat[cam_id].reshape(3, 3).copy(),
    }


def estimate_belt_velocity_from_video(
    video_path: Path,
    belt: dict[str, Any],
    scene_xml: Path,
    camera_name: str = "main_cam",
    keyframe: str = "stand",
) -> dict[str, Any]:
    """Estimate steady 1D conveyor linear speed (m/s) along +u_long from video optical flow."""
    from video_motion_tracker import estimate_camera_homography

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return {"estimated": False, "v_m_s": 0.0, "reason": "cannot_open_video"}
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    n_total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    w_vid = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 640)
    h_vid = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 480)

    cam = _get_camera_info(scene_xml, camera_name=camera_name, keyframe=keyframe, width=w_vid, height=h_vid)
    c = np.asarray(belt["center_xyz"], dtype=np.float64)
    u_l = np.asarray(belt["u_long"], dtype=np.float64)
    u_w = np.asarray(belt["u_wide"], dtype=np.float64)
    hl, hw = float(belt["half_l"]), float(belt["half_w"])
    z_top = float(belt["z_top"])

    # Belt top surface corners in world coords
    corners_w = np.array([
        [c[0] - hl * u_l[0] - hw * u_w[0], c[1] - hl * u_l[1] - hw * u_w[1], z_top],
        [c[0] + hl * u_l[0] - hw * u_w[0], c[1] + hl * u_l[1] - hw * u_w[1], z_top],
        [c[0] + hl * u_l[0] + hw * u_w[0], c[1] + hl * u_l[1] + hw * u_w[1], z_top],
        [c[0] - hl * u_l[0] + hw * u_w[0], c[1] - hl * u_l[1] + hw * u_w[1], z_top],
    ], dtype=np.float64)
    corners_px = _project_world_to_px(corners_w, cam)
    p_start = _project_world_to_px(np.array([[c[0] - hl * u_l[0], c[1] - hl * u_l[1], z_top]]), cam)[0]
    p_end = _project_world_to_px(np.array([[c[0] + hl * u_l[0], c[1] + hl * u_l[1], z_top]]), cam)[0]
    axis_px = p_end - p_start
    axis_len_px = float(np.linalg.norm(axis_px))
    if axis_len_px < 12.0:
        cap.release()
        return {"estimated": False, "v_m_s": 0.0, "reason": "belt_projection_too_small"}
    axis_unit = axis_px / axis_len_px
    meters_per_px = (2.0 * hl) / axis_len_px

    mask = np.zeros((h_vid, w_vid), dtype=np.uint8)
    poly = np.round(corners_px).astype(np.int32).reshape(-1, 1, 2)
    cv2.fillConvexPoly(mask, poly, 255)
    mask_bool = mask > 0
    if int(mask_bool.sum()) < 80:
        cap.release()
        return {"estimated": False, "v_m_s": 0.0, "reason": "belt_mask_outside_frame"}

    # Sample up to 12 pairs spaced by ~0.15s
    stride = max(1, int(round(fps * 0.15)))
    sample_indices = np.linspace(0, max(0, n_total - stride - 1), min(12, max(1, n_total // max(1, stride)))).astype(int)
    vel_samples: list[float] = []
    for idx in sample_indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
        ok1, f1 = cap.read()
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx + stride))
        ok2, f2 = cap.read()
        if not (ok1 and ok2):
            continue
        H, inlier_ratio = estimate_camera_homography(f1, f2)
        if inlier_ratio >= 0.25:
            f2_stab = cv2.warpPerspective(f2, H, (w_vid, h_vid), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        else:
            f2_stab = f2
        g1 = cv2.cvtColor(f1, cv2.COLOR_BGR2GRAY)
        g2 = cv2.cvtColor(f2_stab, cv2.COLOR_BGR2GRAY)
        flow = cv2.calcOpticalFlowFarneback(g1, g2, None, 0.5, 3, 15, 3, 5, 1.2, 0)
        f_belt = flow[mask_bool]
        proj_px = f_belt[:, 0] * axis_unit[0] + f_belt[:, 1] * axis_unit[1]
        # Focus on active top-quartile moving pixels (texture/object riding on belt)
        abs_p = np.abs(proj_px)
        thr = float(np.percentile(abs_p, 75))
        active = proj_px[abs_p >= max(0.25, thr)]
        if len(active) >= 20:
            med_px = float(np.median(active))
            dt_s = stride / max(1.0, fps)
            vel_samples.append((med_px * meters_per_px) / dt_s)
    cap.release()

    if not vel_samples:
        return {"estimated": False, "v_m_s": 0.0, "reason": "no_significant_belt_flow"}
    v_med = float(np.median(vel_samples))
    v_clamped = float(np.clip(v_med, -0.35, 0.35))
    return {
        "estimated": True,
        "v_m_s": round(v_clamped, 4),
        "raw_samples_m_s": [round(v, 4) for v in vel_samples],
        "meters_per_px": round(meters_per_px, 6),
        "belt_mask_pixels": int(mask_bool.sum()),
    }


def expand_ctrl_for_conveyor(
    ctrl: np.ndarray,
    n_new_rollers: int,
    omega: float | np.ndarray = 0.0,
) -> np.ndarray:
    """Append conveyor roller angular velocity targets (rad/s) to an existing (T, nu) ctrl array."""
    ctrl_arr = np.asarray(ctrl, dtype=np.float64)
    if ctrl_arr.ndim != 2:
        raise ValueError(f"Expected 2D ctrl array, got shape {ctrl_arr.shape}")
    if n_new_rollers <= 0:
        return ctrl_arr.copy()
    T = ctrl_arr.shape[0]
    if np.ndim(omega) == 0:
        extra = np.full((T, n_new_rollers), float(omega), dtype=np.float64)
    else:
        w_arr = np.asarray(omega, dtype=np.float64)
        if w_arr.ndim == 1 and len(w_arr) == T:
            extra = np.repeat(w_arr[:, None], n_new_rollers, axis=1)
        elif w_arr.shape == (T, n_new_rollers):
            extra = w_arr
        else:
            raise ValueError(f"Incompatible omega shape {w_arr.shape} for T={T}, n_new_rollers={n_new_rollers}")
    return np.hstack([ctrl_arr, extra])


def upgrade_conveyor_in_xml(
    scene_xml: Path,
    out_xml: Path,
    belt: dict[str, Any],
    speed_ms: float = 0.06,
    roller_radius: float | None = None,
    keyframe: str = "stand",
    mount_mode: str = "auto",
) -> dict[str, Any]:
    """Procedurally upgrade a static box belt into a real velocity-actuated roller-belt conveyor.

    Preserves exact top surface z_top, syncs <keyframe> qpos/ctrl, and adds industrial visual details.
    mount_mode:
      - 'auto': mount rollers & visual assembly inside parent body subtree if parent_is_free_body else worldbody.
      - 'parent': mount inside the target belt's parent body subtree (rigidly moves with free-body housing).
      - 'world': mount directly under worldbody.
    """
    if mount_mode not in ("auto", "parent", "world"):
        raise ValueError(f"Unsupported mount_mode: {mount_mode!r}")
    out_xml.parent.mkdir(parents=True, exist_ok=True)
    # Copy sibling non-XML assets and absolutize relative compiler asset dirs if out_xml is in a new directory
    if scene_xml.parent.resolve() != out_xml.parent.resolve():
        for ext in ("*.png", "*.jpg", "*.jpeg", "*.stl", "*.obj", "*.msh"):
            for src_f in scene_xml.parent.glob(ext):
                dst_f = out_xml.parent / src_f.name
                if not dst_f.exists():
                    shutil.copy2(src_f, dst_f)
        src_assets = scene_xml.parent / "assets"
        dst_assets = out_xml.parent / "assets"
        if src_assets.is_dir() and not dst_assets.exists():
            dst_assets.symlink_to(src_assets.resolve())

    # Read pre-upgrade model counts and timestep for exact keyframe sync & stability scaling
    m_old = mj.MjModel.from_xml_path(str(scene_xml))
    d_old = mj.MjData(m_old)
    kid_old = mj.mj_name2id(m_old, mj.mjtObj.mjOBJ_KEY, keyframe)
    if kid_old >= 0:
        mj.mj_resetDataKeyframe(m_old, d_old, kid_old)
    mj.mj_forward(m_old, d_old)
    old_nq = int(m_old.nq)
    old_nu = int(m_old.nu)
    dt_old = max(1e-4, float(m_old.opt.timestep))

    tree = ET.parse(str(scene_xml))
    root = tree.getroot()
    if scene_xml.parent.resolve() != out_xml.parent.resolve():
        for el in root.iter():
            if el.tag in ("mesh", "texture", "hfield", "skin", "include"):
                fv = el.get("file")
                if fv and not Path(fv).is_absolute():
                    cand_f = (scene_xml.parent / fv).resolve()
                    if cand_f.exists():
                        el.set("file", str(cand_f))
    worldbody = root.find("worldbody")
    if worldbody is None:
        raise RuntimeError("Missing <worldbody> in scene XML")

    # Respect non-empty <compiler texturedir/assetdir> when saving procedural textures
    tex_out_dir = out_xml.parent
    comp_el = root.find("compiler")
    if comp_el is not None:
        tdir = comp_el.get("texturedir") or comp_el.get("assetdir")
        if tdir:
            cand_dir = Path(tdir) if Path(tdir).is_absolute() else (out_xml.parent / tdir)
            tex_out_dir = cand_dir
    belt_tex, alum_tex = _generate_procedural_textures(tex_out_dir)

    asset = root.find("asset")
    if asset is None:
        asset = ET.SubElement(root, "asset")
    actuator = root.find("actuator")
    if actuator is None:
        actuator = ET.SubElement(root, "actuator")

    # Add procedural textures & materials (avoid name collisions)
    existing_tex = {e.get("name") for e in asset.findall("texture")}
    existing_mat = {e.get("name") for e in asset.findall("material")}
    if "conveyor_ribbed_tex" not in existing_tex:
        ET.SubElement(asset, "texture", {
            "name": "conveyor_ribbed_tex",
            "type": "2d",
            "file": belt_tex.name,
        })
    if "conveyor_alum_tex" not in existing_tex:
        ET.SubElement(asset, "texture", {
            "name": "conveyor_alum_tex",
            "type": "2d",
            "file": alum_tex.name,
        })
    if "conveyor_roller_mat" not in existing_mat:
        ET.SubElement(asset, "material", {
            "name": "conveyor_roller_mat",
            "texture": "conveyor_ribbed_tex",
            "texrepeat": "2 1",
            "specular": "0.18",
            "shininess": "0.25",
            "rgba": "1 1 1 1",
        })
    if "conveyor_roller_alt_mat" not in existing_mat:
        ET.SubElement(asset, "material", {
            "name": "conveyor_roller_alt_mat",
            "texture": "conveyor_ribbed_tex",
            "texrepeat": "2 1",
            "specular": "0.18",
            "shininess": "0.25",
            "rgba": "0.86 0.92 0.89 1",
        })
    if "conveyor_alum_mat" not in existing_mat:
        ET.SubElement(asset, "material", {
            "name": "conveyor_alum_mat",
            "texture": "conveyor_alum_tex",
            "texrepeat": "4 1",
            "specular": "0.65",
            "shininess": "0.75",
            "reflectance": "0.12",
            "rgba": "0.92 0.94 0.96 1",
        })
    if "conveyor_drum_mat" not in existing_mat:
        ET.SubElement(asset, "material", {
            "name": "conveyor_drum_mat",
            "specular": "0.75",
            "shininess": "0.85",
            "rgba": "0.48 0.50 0.53 1",
        })
    if "conveyor_motor_mat" not in existing_mat:
        ET.SubElement(asset, "material", {
            "name": "conveyor_motor_mat",
            "specular": "0.35",
            "shininess": "0.45",
            "rgba": "0.18 0.21 0.24 1",
        })

    # Disable collision on the original static belt box geom and recess it slightly below the roller top
    # Supports both named geoms and unnamed geoms (matched by body_name + box size fallback)
    target_gname = belt["geom_name"]
    target_bname = belt["body_name"]
    has_explicit_name = bool(belt.get("geom_has_explicit_name", True))
    raw_sz = np.asarray(belt.get("geom_size_raw", [belt["half_w"], belt["half_l"], belt["half_h"]]), dtype=np.float64)
    up_idx = int(belt.get("up_idx", 2))
    matched_target_geom = False
    for b_el in worldbody.iter("body"):
        bn = b_el.get("name") or ""
        for g_el in b_el.findall("geom"):
            is_match = False
            if has_explicit_name and g_el.get("name") == target_gname:
                is_match = True
            elif (not has_explicit_name) and bn == target_bname and (g_el.get("type", "sphere") == "box"):
                gsz = _parse_floats(g_el.get("size"))
                if len(gsz) == 3 and np.allclose(gsz, raw_sz, atol=1e-3):
                    is_match = True
            if is_match:
                g_el.set("contype", "0")
                g_el.set("conaffinity", "0")
                g_el.set("rgba", "0.12 0.20 0.17 1")
                sz = _parse_floats(g_el.get("size"))
                if len(sz) == 3 and 0 <= up_idx < 3:
                    sz[up_idx] = max(0.002, sz[up_idx] * 0.45)
                    g_el.set("size", _fmt_floats(sz, 5))
                matched_target_geom = True
    if not matched_target_geom:
        # Also check direct children of worldbody (body_id == 0)
        for g_el in worldbody.findall("geom"):
            if has_explicit_name and g_el.get("name") == target_gname:
                g_el.set("contype", "0")
                g_el.set("conaffinity", "0")
                g_el.set("rgba", "0.12 0.20 0.17 1")
                sz = _parse_floats(g_el.get("size"))
                if len(sz) == 3 and 0 <= up_idx < 3:
                    sz[up_idx] = max(0.002, sz[up_idx] * 0.45)
                    g_el.set("size", _fmt_floats(sz, 5))

    # Strictly collect ONLY static, non-jointed, non-mocap housing bodies near the belt for internal contact exclusion
    c_xyz = np.asarray(belt["center_xyz"], dtype=np.float64)
    half_l = float(belt["half_l"])
    half_w = float(belt["half_w"])
    half_h = float(belt["half_h"])
    z_top = float(belt["z_top"])
    max_housing_dist = math.hypot(half_l, half_w) + 0.15

    def _is_strictly_static_body(bname: str) -> bool:
        bi = mj.mj_name2id(m_old, mj.mjtObj.mjOBJ_BODY, bname)
        if bi <= 0:
            return False
        if int(m_old.body_mocapid[bi]) >= 0:
            return False
        cur = bi
        while cur > 0:
            if int(m_old.body_jntnum[cur]) > 0:
                return False
            cur = int(m_old.body_parentid[cur])
        dist = float(np.linalg.norm(d_old.xpos[bi][:2] - c_xyz[:2]))
        return dist <= max_housing_dist

    housing_body_names: list[str] = []
    has_existing_rails = False
    has_existing_motor = False
    for b_el in worldbody.iter("body"):
        bn = b_el.get("name") or ""
        if not bn:
            continue
        # Always include the conveyor's own housing body (even if free-jointed tabletop assembly)
        # so internal rails/end-rollers don't collide with the new micro-rollers, while external payloads still do.
        if bn == target_bname:
            housing_body_names.append(bn)
            for g_el in b_el.findall("geom"):
                gn_l = (g_el.get("name") or "").lower()
                if gn_l == target_gname.lower():
                    continue
                if "rail" in gn_l and "cap" not in gn_l:
                    has_existing_rails = True
                    g_el.set("material", "conveyor_alum_mat")
                    g_el.set("rgba", "0.92 0.94 0.96 1")
                elif "motor" in gn_l:
                    has_existing_motor = True
                    g_el.set("material", "conveyor_motor_mat")
                    g_el.set("rgba", "0.18 0.21 0.24 1")
            continue
        if not _is_strictly_static_body(bn):
            continue
        bn_l = bn.lower()
        if "conveyor_rail" in bn_l:
            has_existing_rails = True
            housing_body_names.append(bn)
            for g_el in b_el.findall("geom"):
                g_el.set("material", "conveyor_alum_mat")
                g_el.set("rgba", "0.92 0.94 0.96 1")
        elif "conveyor_motor" in bn_l:
            has_existing_motor = True
            housing_body_names.append(bn)
            for g_el in b_el.findall("geom"):
                g_el.set("material", "conveyor_motor_mat")
                g_el.set("rgba", "0.18 0.21 0.24 1")
        elif any(k in bn_l for k in ("conveyor_frame", "conveyor_end", "belt_frame", "conveyor_base", "belt_support")):
            housing_body_names.append(bn)

    # Compute exact roller array frame
    u_long = np.asarray(belt["u_long"], dtype=np.float64)
    u_wide = np.asarray(belt["u_wide"], dtype=np.float64)
    u_up = np.array([0.0, 0.0, 1.0], dtype=np.float64)

    # Dense micro-rollers (radius 7-9mm, pitch ~1.15*r) so small objects ride smoothly with <0.3mm ripple.
    # Adjacent rollers and static conveyor housing are excluded from internal self-contact in <contact>.
    r_rol = float(roller_radius) if roller_radius is not None else float(np.clip(min(0.0085, max(0.007, half_h * 0.95)), 0.007, 0.009))
    pitch = 1.15 * r_rol
    end_inset = r_rol + 0.004
    usable_len = max(2.0 * r_rol, 2.0 * (half_l - end_inset))
    n_rollers = max(6, int(math.floor(usable_len / pitch)) + 1)
    s_coords = np.linspace(-(half_l - end_inset), +(half_l - end_inset), n_rollers)
    roller_half_w = max(0.015, half_w - 0.003)
    z_roller = z_top - r_rol

    # Cylinder local +Z axis must align with roller hinge axis = u_wide = cross(u_up, u_long).
    # Check right-hand rule: if axis = +u_wide and omega > 0, velocity at top (r_vec = +r * u_up) is
    # v = cross(omega * u_wide, r * u_up) = omega * r * cross(u_wide, u_up) = omega * r * (+u_long)!
    # Verify: cross(u_up, u_long) = u_wide => cross(u_wide, u_up) = +u_long. Exact!
    R_roller = np.column_stack([u_long, -u_up, u_wide])  # det = (u_long x (-u_up)) . u_wide = (+u_wide).u_wide = +1
    q_roller = _quat_from_rotmat(R_roller)

    # Assembly frame for visual housing/rails: X=u_wide, Y=u_long, Z=u_up (det = +1 since u_wide x u_long = -u_up? Wait!)
    # Check: u_wide = cross(u_up, u_long) => cross(u_long, u_wide) = +u_up => R_assy = [u_long, u_wide, u_up] has det=+1!
    R_assy = np.column_stack([u_long, u_wide, u_up])
    q_assy = _quat_from_rotmat(R_assy)

    # Resolve mount parent element & coordinate transform (world vs parent body subtree)
    parent_is_free = bool(belt.get("parent_is_free_body", False))
    target_body_el = None
    for b_el in worldbody.iter("body"):
        if (b_el.get("name") or "") == target_bname:
            target_body_el = b_el
            break
    bi_parent = mj.mj_name2id(m_old, mj.mjtObj.mjOBJ_BODY, target_bname) if target_bname else -1
    use_parent_mount = (
        (mount_mode == "parent" or (mount_mode == "auto" and parent_is_free))
        and target_body_el is not None
        and bi_parent > 0
    )
    mount_el = target_body_el if use_parent_mount else worldbody
    resolved_mount = "parent" if use_parent_mount else "world"

    if use_parent_mount:
        p_parent = d_old.xpos[bi_parent].copy()
        R_parent = d_old.xmat[bi_parent].reshape(3, 3).copy()
    else:
        p_parent = np.zeros(3, dtype=np.float64)
        R_parent = np.eye(3, dtype=np.float64)

    def _to_mount_frame(p_w: np.ndarray, R_w: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        p_loc = R_parent.T @ (p_w - p_parent)
        R_loc = R_parent.T @ R_w
        return p_loc, _quat_from_rotmat(R_loc)

    # 1) Add industrial visual details (end drive drums, bearing blocks, aluminum rails if missing, motor + status LED)
    p_assy_loc, q_assy_loc = _to_mount_frame(np.array([c_xyz[0], c_xyz[1], z_top], dtype=np.float64), R_assy)
    assy_body = ET.SubElement(mount_el, "body", {
        "name": "conveyor_assembly_visual",
        "pos": _fmt_floats(p_assy_loc, 5),
        "quat": _fmt_floats(q_assy_loc, 6),
    })
    # End drive drums (purely visual machined steel drums at both ends)
    drum_r = r_rol * 1.22
    for tag, sx in (("near", -half_l - 0.002), ("far", +half_l + 0.002)):
        ET.SubElement(assy_body, "geom", {
            "name": f"conveyor_drum_{tag}",
            "type": "cylinder",
            "pos": _fmt_floats([sx, 0.0, -r_rol], 5),
            "quat": "0.707107 -0.707107 0 0",  # local Z -> assembly +Y (u_wide)
            "size": _fmt_floats([drum_r, half_w + 0.008], 5),
            "material": "conveyor_drum_mat",
            "contype": "0",
            "conaffinity": "0",
        })
        # Bearing blocks at left/right ends of each drum
        for s_side, sy in (("l", -(half_w + 0.012)), ("r", +(half_w + 0.012))):
            ET.SubElement(assy_body, "geom", {
                "name": f"conveyor_bearing_{tag}_{s_side}",
                "type": "box",
                "pos": _fmt_floats([sx, sy, -r_rol], 5),
                "size": _fmt_floats([0.012, 0.008, 0.014], 5),
                "material": "conveyor_motor_mat",
                "contype": "0",
                "conaffinity": "0",
            })

    # If the original scene had no aluminum side guardrails, add clean extruded rails + frame
    if not has_existing_rails:
        rail_h = max(0.018, half_h * 2.2)
        for s_side, sy in (("left", -(half_w + 0.011)), ("right", +(half_w + 0.011))):
            ET.SubElement(assy_body, "geom", {
                "name": f"conveyor_guardrail_{s_side}",
                "type": "box",
                "pos": _fmt_floats([0.0, sy, -rail_h * 0.35], 5),
                "size": _fmt_floats([half_l + 0.014, 0.009, rail_h * 0.55], 5),
                "material": "conveyor_alum_mat",
                "contype": "0",
                "conaffinity": "0",
            })
        ET.SubElement(assy_body, "geom", {
            "name": "conveyor_base_bed",
            "type": "box",
            "pos": _fmt_floats([0.0, 0.0, -(2.0 * r_rol + 0.010)], 5),
            "size": _fmt_floats([half_l + 0.012, half_w + 0.016, 0.010], 5),
            "material": "conveyor_motor_mat",
            "contype": "0",
            "conaffinity": "0",
        })
    else:
        # Add slim anodized top-trim caps along existing rails for crisp industrial contrast
        for s_side, sy in (("left", -(half_w + 0.011)), ("right", +(half_w + 0.011))):
            ET.SubElement(assy_body, "geom", {
                "name": f"conveyor_rail_trim_{s_side}",
                "type": "box",
                "pos": _fmt_floats([0.0, sy, 0.0035], 5),
                "size": _fmt_floats([half_l + 0.004, 0.004, 0.0025], 5),
                "material": "conveyor_drum_mat",
                "contype": "0",
                "conaffinity": "0",
            })

    if not has_existing_motor:
        ET.SubElement(assy_body, "geom", {
            "name": "conveyor_drive_motor_box",
            "type": "box",
            "pos": _fmt_floats([half_l - 0.04, -(half_w + 0.036), -r_rol], 5),
            "size": _fmt_floats([0.032, 0.022, 0.024], 5),
            "material": "conveyor_motor_mat",
            "contype": "0",
            "conaffinity": "0",
        })
    # Subtle green power status indicator on the drive end
    ET.SubElement(assy_body, "geom", {
        "name": "conveyor_power_led",
        "type": "sphere",
        "pos": _fmt_floats([half_l - 0.015, -(half_w + 0.014), 0.006], 5),
        "size": "0.0045",
        "rgba": "0.15 0.92 0.35 1",
        "contype": "0",
        "conaffinity": "0",
    })

    # 2) Append real hinged <cylinder> roller bodies & <velocity> actuators at the END of worldbody & actuator
    # Scale kv dynamically by model timestep dt so explicit Euler stability (kv * dt / I <= 1.2 < 2.0) always holds
    roller_inertia = 0.001
    kv_safe = min(0.25, 1.2 * roller_inertia / dt_old)
    roller_names: list[str] = []
    for idx, s_val in enumerate(s_coords):
        p_rol = np.array([
            c_xyz[0] + float(s_val) * u_long[0],
            c_xyz[1] + float(s_val) * u_long[1],
            z_roller,
        ], dtype=np.float64)
        b_name = f"conveyor_roller_{idx:03d}"
        j_name = f"{b_name}_j"
        g_name = f"{b_name}_g"
        a_name = f"{b_name}_v"
        roller_names.append(b_name)

        p_rol_loc, q_rol_loc = _to_mount_frame(p_rol, R_roller)
        rb = ET.SubElement(mount_el, "body", {
            "name": b_name,
            "pos": _fmt_floats(p_rol_loc, 6),
            "quat": _fmt_floats(q_rol_loc, 6),
        })
        ET.SubElement(rb, "inertial", {
            "pos": "0 0 0",
            "mass": "0.15",
            "diaginertia": "0.001 0.001 0.001",
        })
        ET.SubElement(rb, "joint", {
            "name": j_name,
            "type": "hinge",
            "axis": "0 0 1",
            "damping": "0.002",
        })
        ET.SubElement(rb, "geom", {
            "name": g_name,
            "type": "cylinder",
            "size": _fmt_floats([r_rol, roller_half_w], 5),
            "material": "conveyor_roller_mat" if (idx % 2 == 0) else "conveyor_roller_alt_mat",
            "contype": "1",
            "conaffinity": "1",
            "condim": "4",
            "friction": "1.20 0.020 0.002",
            "solref": "0.005 1.0",
            "solimp": "0.95 0.99 0.001 0.5 2",
        })
        ET.SubElement(actuator, "velocity", {
            "name": a_name,
            "joint": j_name,
            "kv": f"{kv_safe:.4f}",
            "forcerange": "-2.0 2.0",
        })

    # Exclude internal self-contact between overlapping adjacent rollers and static conveyor housing
    contact_el = root.find("contact")
    if contact_el is None:
        contact_el = ET.SubElement(root, "contact")
    for i in range(n_rollers):
        for j in range(i + 1, min(n_rollers, i + 3)):
            ET.SubElement(contact_el, "exclude", {
                "body1": roller_names[i],
                "body2": roller_names[j],
            })
        for h_bn in housing_body_names:
            ET.SubElement(contact_el, "exclude", {
                "body1": roller_names[i],
                "body2": h_bn,
            })

    # 3) Synchronize all <keyframe><key .../> qpos and ctrl dimensions
    # Compute exact DFS qpos insertion offset when mounted inside a parent body subtree
    if use_parent_mount:
        end_sub = bi_parent
        for bi_cand in range(bi_parent + 1, m_old.nbody):
            cur = bi_cand
            in_sub = False
            while cur > 0:
                if cur == bi_parent:
                    in_sub = True
                    break
                cur = int(m_old.body_parentid[cur])
            if in_sub:
                end_sub = bi_cand
            else:
                break
        insert_qpos_idx = 0
        for ji in range(m_old.njnt):
            if int(m_old.jnt_bodyid[ji]) <= end_sub:
                jt = int(m_old.jnt_type[ji])
                jdim = 7 if jt == int(mj.mjtJoint.mjJNT_FREE) else (4 if jt == int(mj.mjtJoint.mjJNT_BALL) else 1)
                insert_qpos_idx = max(insert_qpos_idx, int(m_old.jnt_qposadr[ji]) + jdim)
    else:
        insert_qpos_idx = old_nq

    omega_init = float(speed_ms) / max(1e-6, r_rol)
    kf_el = root.find("keyframe")
    synced_keys: list[str] = []
    if kf_el is not None:
        for k_el in kf_el.findall("key"):
            kname = k_el.get("name") or "unnamed"
            qpos_vals = _parse_floats(k_el.get("qpos"))
            if len(qpos_vals) == old_nq:
                qpos_vals = qpos_vals[:insert_qpos_idx] + ([0.0] * n_rollers) + qpos_vals[insert_qpos_idx:]
                k_el.set("qpos", " ".join(f"{v:g}" for v in qpos_vals))
            ctrl_vals = _parse_floats(k_el.get("ctrl"))
            if len(ctrl_vals) == old_nu:
                ctrl_vals.extend([0.0] * n_rollers)
                k_el.set("ctrl", " ".join(f"{v:g}" for v in ctrl_vals))
            synced_keys.append(kname)

    tree.write(str(out_xml), encoding="utf-8", xml_declaration=False)

    # Smoke-load the upgraded XML with MuJoCo to guarantee compile validity
    m_new = mj.MjModel.from_xml_path(str(out_xml))
    d_new = mj.MjData(m_new)
    kid_new = mj.mj_name2id(m_new, mj.mjtObj.mjOBJ_KEY, keyframe)
    if kid_new >= 0:
        mj.mj_resetDataKeyframe(m_new, d_new, kid_new)
    mj.mj_forward(m_new, d_new)

    return {
        "input_xml": str(scene_xml),
        "output_xml": str(out_xml),
        "output_sha256": sha256_file(out_xml),
        "target_belt_geom": target_gname,
        "target_belt_body": belt["body_name"],
        "mount_mode": resolved_mount,
        "qpos_insert_idx": insert_qpos_idx,
        "n_rollers": n_rollers,
        "roller_radius_m": round(r_rol, 5),
        "roller_pitch_m": round(pitch, 5),
        "z_top_m": round(z_top, 6),
        "speed_ms": round(float(speed_ms), 5),
        "omega_rad_s": round(omega_init, 4),
        "old_nq_nu": [old_nq, old_nu],
        "new_nq_nu": [int(m_new.nq), int(m_new.nu)],
        "roller_act_slice": [old_nu, int(m_new.nu)],
        "synced_keyframes": synced_keys,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Auto-detect and upgrade static conveyor belts to real actuated roller-belts.")
    ap.add_argument("scene_xml", type=Path, help="Input MuJoCo XML scene")
    ap.add_argument("out_xml", type=Path, help="Output upgraded MuJoCo XML scene")
    ap.add_argument("--video", type=Path, default=None, help="Optional reference video for optical-flow belt velocity estimation")
    ap.add_argument("--speed-ms", type=float, default=None, help="Override conveyor speed in m/s along +u_long")
    ap.add_argument("--default-speed-ms", type=float, default=0.05, help="Fallback speed in m/s when video flow is absent")
    ap.add_argument("--roller-radius", type=float, default=None, help="Optional roller radius in meters (default auto 0.008-0.011)")
    ap.add_argument("--mount-mode", choices=("auto", "parent", "world"), default="auto", help="Mount rollers in parent body subtree (default auto for free-body conveyors) or worldbody")
    ap.add_argument("--keyframe", default="stand", help="Keyframe name for forward kinematics & smoke test")
    ap.add_argument("--camera", default="main_cam", help="Camera name for video optical-flow projection")
    ap.add_argument("--report-json", type=Path, default=None, help="Optional path to write JSON build report")
    args = ap.parse_args()

    cands = detect_conveyor_candidates(args.scene_xml, keyframe=args.keyframe)
    if not cands:
        print(json.dumps({"upgraded": False, "reason": "no_conveyor_candidate_detected"}, indent=2))
        sys.exit(2)

    belt = cands[0]
    flow_info: dict[str, Any] = {"estimated": False, "v_m_s": 0.0, "reason": "no_video_provided"}
    if args.video is not None and args.video.exists():
        flow_info = estimate_belt_velocity_from_video(
            args.video, belt, args.scene_xml, camera_name=args.camera, keyframe=args.keyframe
        )

    if args.speed_ms is not None:
        speed_ms = float(args.speed_ms)
        speed_source = "cli_override"
    elif flow_info.get("estimated"):
        v_est = float(flow_info.get("v_m_s", 0.0))
        if abs(v_est) >= 0.01:
            speed_ms = v_est
            speed_source = "video_optical_flow"
        else:
            speed_ms = 0.0
            speed_source = "video_optical_flow_stationary"
    else:
        speed_ms = float(args.default_speed_ms)
        speed_source = "default_fallback"

    res = upgrade_conveyor_in_xml(
        args.scene_xml,
        args.out_xml,
        belt,
        speed_ms=speed_ms,
        roller_radius=args.roller_radius,
        keyframe=args.keyframe,
        mount_mode=args.mount_mode,
    )
    out = {
        "upgraded": True,
        "detected_candidates": len(cands),
        "selected_belt": belt,
        "flow_estimation": flow_info,
        "speed_source": speed_source,
        "upgrade": res,
    }
    if args.report_json is not None:
        args.report_json.parent.mkdir(parents=True, exist_ok=True)
        args.report_json.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
