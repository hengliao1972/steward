"""Pure render-only, zero-oracle egocentric gaze & 3rd-person auto-framing helpers for MuJoCo.

This module NEVER mutates physics state (qpos, qvel, ctrl, masses, inertias, or collisions)
and NEVER reads non-robot free-body positions, task goals, or scene-specific names as gaze
or framing targets (body/geom/site names are inspected strictly for generic kinematic
robot/wrist/head/sensor discovery).

Two main capabilities:
1. ``GazeCameraController``:
   - Strictly anchors the camera origin to the robot's real head/forehead world position:
     prefers a robot-mounted head camera/site inside the robot kinematic tree (e.g. ``d435``,
     ``head_cam``, ``cam_left_high``) when present, otherwise uses the calibrated
     ``torso_link`` forehead offset (synchronized with ``isolated_verify._make_torso_head_camera``).
   - Decouples the physical downward sensor mount tilt (``sensor_pitch_down_deg``) from the
     smooth damped gimbal tilt adjustment (``max_gaze_pitch_delta_deg``) and mechanical neck
     bounds (``min_neck_pitch_deg``, ``min_world_pitch_deg``).
   - Tracks the robot's own active wrists & distal hand/palm/gripper extent (strictly inside
     ``robot_body_ids``, zero free-body oracle) blended with the chest-front tabletop
     workspace reference, with NDC framing-margin pull and raised-near-face palm damping.
   - Surface-aware near-eye torso hiding in ``mjvScene`` ONLY (``rgba[3]=0``), never hiding
     robot arms, hands, palms, fingers, or scene objects, and reporting ``hidden_geoms`` plus
     full per-frame & episode diagnostics via ``summarize_gaze_diagnostics``.

2. ``auto_frame_action_camera`` & ``evaluate_action_camera_view``:
   - Unified zero-oracle 3rd-person camera selector and existing-camera auditor.
   - Uses robot forward heading (front-oblique 3/4 preference), multi-timestamp robot
     end-effector trajectory sampling (``sample_robot_trajectory_states``), and step-through
     ``mj.mj_ray`` occlusion checks that detect BOTH static obstacles (walls, shelves,
     gantry uprights/posts) AND robot self-occlusion (humanoid torso/back/base blocking the
     manipulation zone), while focusing tightly on upper-body + manipulation action zone.
"""
from __future__ import annotations

from dataclasses import dataclass
import heapq
import math
from pathlib import Path
from typing import Any, Sequence

import mujoco as mj
import numpy as np

try:
    from scipy.spatial import ConvexHull as _ScipyConvexHull
except Exception:
    _ScipyConvexHull = None

DEFAULT_HEAD_HIDE_KEYWORDS: tuple[str, ...] = (
    "head",
    "neck",
    "mid360",
    "d435",
    "helmet",
    "logo",
)

# Never hide robot arm/hand/effector geoms even if a keyword substring collides.
_NEVER_HIDE_ROBOT_KEYWORDS: tuple[str, ...] = (
    "shoulder",
    "upper_arm",
    "elbow",
    "forearm",
    "wrist",
    "palm",
    "hand",
    "finger",
    "thumb",
    "gripper",
    "jaw",
    "ee_link",
    "tcp",
)

_HEAD_SENSOR_KEYWORDS: tuple[str, ...] = (
    "head_cam",
    "head_camera",
    "d435",
    "cam_left_high",
    "egocentric_cam",
    "ego_cam",
    "robot_head_cam",
)

DEFAULT_HEAD_LOCAL_OFFSET: tuple[float, float, float] = (0.11, 0.0, 0.44)
DEFAULT_SENSOR_PITCH_DOWN_DEG: float = 56.0
DEFAULT_HEAD_FOVY_DEG: float = 84.0

_VISUAL_GEOM_GROUPS = np.array([1, 1, 1, 0, 0, 0], dtype=np.uint8)
_WORLD_UP = np.array([0.0, 0.0, 1.0], dtype=np.float64)


def _unit(v: np.ndarray, fallback: np.ndarray | None = None) -> np.ndarray:
    n = float(np.linalg.norm(v))
    if n < 1e-12 or not math.isfinite(n):
        if fallback is not None:
            return fallback.copy()
        return np.array([1.0, 0.0, 0.0], dtype=np.float64)
    return (v / n).astype(np.float64, copy=False)


def _horizontal_unit(v: np.ndarray, fallback: np.ndarray | None = None) -> np.ndarray:
    h = np.array([float(v[0]), float(v[1]), 0.0], dtype=np.float64)
    return _unit(h, fallback=fallback)


def _angle_diff_deg(a_deg: float, b_deg: float) -> float:
    return float((a_deg - b_deg + 180.0) % 360.0 - 180.0)


def _slerp_unit(
    u: np.ndarray,
    v: np.ndarray,
    t: float,
    max_step_rad: float | None = None,
) -> np.ndarray:
    """Spherical linear interpolation between two unit vectors with optional angle cap."""
    u = _unit(u)
    v = _unit(v, fallback=u)
    dot = float(np.clip(np.dot(u, v), -1.0, 1.0))
    omega = math.acos(dot)
    if omega < 1e-9:
        return v
    step = float(np.clip(t, 0.0, 1.0)) * omega
    if max_step_rad is not None and max_step_rad >= 0.0:
        step = min(step, max_step_rad)
    frac = step / omega
    if omega > math.pi - 1e-4:
        if frac >= 1.0 - 1e-12:
            return v
        ortho = np.cross(u, _WORLD_UP)
        if float(np.linalg.norm(ortho)) < 1e-6:
            ortho = np.cross(u, np.array([1.0, 0.0, 0.0], dtype=np.float64))
        ortho = _unit(ortho)
        return _unit(math.cos(step) * u + math.sin(step) * ortho)
    sin_o = math.sin(omega)
    return _unit((math.sin((1.0 - frac) * omega) / sin_o) * u + (math.sin(frac * omega) / sin_o) * v)


def _body_children_map(m: mj.MjModel) -> dict[int, list[int]]:
    children: dict[int, list[int]] = {bi: [] for bi in range(m.nbody)}
    for bi in range(1, m.nbody):
        children[int(m.body_parentid[bi])].append(bi)
    return children


def _body_subtree(children: dict[int, list[int]], root_b: int) -> set[int]:
    out: set[int] = set()
    stack = [int(root_b)]
    while stack:
        cur = stack.pop()
        if cur not in out:
            out.add(cur)
            stack.extend(children.get(cur, ()))
    return out


def find_body_by_suffix(
    m: mj.MjModel,
    suffixes: Sequence[str],
    allowed_body_ids: set[int] | None = None,
) -> int:
    """Find first body matching an exact name or suffix (optionally restricted to ``allowed_body_ids``)."""
    for sfx in suffixes:
        bid = mj.mj_name2id(m, mj.mjtObj.mjOBJ_BODY, sfx)
        if bid >= 0 and (allowed_body_ids is None or int(bid) in allowed_body_ids):
            return int(bid)
    for sfx in suffixes:
        for bi in range(m.nbody):
            if allowed_body_ids is not None and bi not in allowed_body_ids:
                continue
            bname = mj.mj_id2name(m, mj.mjtObj.mjOBJ_BODY, bi) or ""
            if bname.endswith(sfx):
                return int(bi)
    lower_sfxs = tuple(s.lower() for s in suffixes)
    for sfx in lower_sfxs:
        for bi in range(m.nbody):
            if allowed_body_ids is not None and bi not in allowed_body_ids:
                continue
            bname = (mj.mj_id2name(m, mj.mjtObj.mjOBJ_BODY, bi) or "").lower()
            if bname == sfx or bname.endswith(sfx):
                return int(bi)
    return -1


def discover_robot_body_ids(m: mj.MjModel) -> set[int]:
    """Identify articulated robot bodies purely from joint/actuator kinematics (zero-oracle)."""
    children = _body_children_map(m)

    actuated_jnts: set[int] = set()
    for ai in range(m.nu):
        trntype = int(m.actuator_trntype[ai])
        if trntype in (int(mj.mjtTrn.mjTRN_JOINT), int(mj.mjtTrn.mjTRN_JOINTINPARENT)):
            jid = int(m.actuator_trnid[ai, 0])
            if 0 <= jid < m.njnt:
                actuated_jnts.add(jid)

    articulated_roots: set[int] = set()
    actuated_bodies: set[int] = set()
    mount_ancestors: set[int] = set()
    free_roots: set[int] = set()
    for ji in range(m.njnt):
        jtype = int(m.jnt_type[ji])
        bi = int(m.jnt_bodyid[ji])
        if bi <= 0:
            continue
        if jtype == int(mj.mjtJoint.mjJNT_FREE):
            free_roots.add(bi)
        elif jtype in (
            int(mj.mjtJoint.mjJNT_HINGE),
            int(mj.mjtJoint.mjJNT_SLIDE),
            int(mj.mjtJoint.mjJNT_BALL),
        ):
            if ji in actuated_jnts or not actuated_jnts:
                articulated_roots.add(bi)
                actuated_bodies.add(bi)
                parent = int(m.body_parentid[bi])
                if parent > 0:
                    mount_ancestors.add(parent)

    def _top_root(bi: int) -> int:
        cur = int(bi)
        while cur > 0 and int(m.body_parentid[cur]) > 0:
            cur = int(m.body_parentid[cur])
        return cur

    # Separate primary multi-link robot trees (serial actuated depth >= 3, e.g. humanoid /
    # 6-7 DoF arms / dual arms) from auxiliary 1-DoF scene mechanisms (e.g. actuated conveyor
    # rollers, drawers, doors) purely by kinematic chain depth (zero scene-name hardcoding).
    tree_max_depth: dict[int, int] = {}
    for bi in actuated_bodies:
        depth = 0
        cur = bi
        while cur > 0:
            if cur in actuated_bodies:
                depth += 1
            cur = int(m.body_parentid[cur])
        tr = _top_root(bi)
        if depth > tree_max_depth.get(tr, 0):
            tree_max_depth[tr] = depth

    if tree_max_depth:
        global_max_depth = max(tree_max_depth.values())
        if global_max_depth >= 3:
            primary_trees = {tr for tr, d_val in tree_max_depth.items() if d_val >= 3}
        else:
            primary_trees = {tr for tr, d_val in tree_max_depth.items() if d_val == global_max_depth}
        articulated_roots = {rb for rb in articulated_roots if _top_root(rb) in primary_trees}
        mount_ancestors = {ma for ma in mount_ancestors if _top_root(ma) in primary_trees}

    robot_ids: set[int] = set(mount_ancestors)
    for rb in articulated_roots:
        robot_ids.update(_body_subtree(children, rb))
    # Only admit a free-joint root (e.g. humanoid floating pelvis) if it strictly owns
    # articulated non-free robot joints in its subtree. Standalone free objects are NEVER
    # admitted regardless of body name (e.g. "storage_base", "pelvis_prop").
    for fb in free_roots:
        sub = _body_subtree(children, fb)
        if sub & articulated_roots:
            robot_ids.update(sub)
        else:
            robot_ids.difference_update(sub)
    return robot_ids


def _validate_robot_body_ids(m: mj.MjModel, robot_body_ids: set[int] | None) -> set[int]:
    """Return validated robot body IDs (unconditionally rejects non-robot bodies, even in robot-less scenes)."""
    discovered = discover_robot_body_ids(m)
    if robot_body_ids is None:
        return discovered
    supplied = {int(bi) for bi in robot_body_ids}
    invalid = {bi for bi in supplied if not (0 <= bi < m.nbody) or bi not in discovered}
    if invalid:
        raise ValueError(
            f"robot_body_ids contains non-robot bodies {sorted(invalid)} outside validated kinematic tree"
        )
    return supplied


def discover_hand_body_ids(
    m: mj.MjModel,
    robot_body_ids: set[int] | None = None,
) -> list[int]:
    """Discover robot end-effector (wrist/hand/gripper) body IDs strictly within the validated robot tree."""
    rids = _validate_robot_body_ids(m, robot_body_ids)
    if not rids:
        return []

    suffix_groups: tuple[tuple[str, ...], ...] = (
        ("wrist_yaw_link",),
        ("wrist_pitch_link",),
        ("wrist_roll_link",),
        ("palm_link", "palm"),
        ("_hand", "hand", "hand_link", "hand_base_link"),
        ("gripper_base", "gripper_base_link", "_gripper", "gripper"),
        ("link6", "ee_link", "tcp_link", "tool0"),
    )
    sorted_rids = sorted(rids)
    for group in suffix_groups:
        found: list[int] = []
        for bi in sorted_rids:
            bname = (mj.mj_id2name(m, mj.mjtObj.mjOBJ_BODY, bi) or "").lower()
            if any(k in bname for k in ("finger", "thumb", "index", "middle", "ring", "pinky", "ankle", "foot", "mount", "cam")):
                continue
            if any(bname == sfx or bname.endswith(sfx) for sfx in group):
                found.append(bi)
        if found:
            return found

    # Generic kinematic fallback (e.g., simple 1-link test arm): distal-most actuated bodies.
    children = _body_children_map(m)
    leaves = [bi for bi in sorted_rids if not (set(children.get(bi, ())) & rids)]
    return leaves[:2]


def discover_hand_extent_body_ids(
    m: mj.MjModel,
    robot_body_ids: set[int] | None = None,
    hand_body_ids: Sequence[int] | None = None,
) -> list[int]:
    """Discover wrist + distal palm/finger/gripper bodies strictly inside validated ``robot_body_ids``."""
    rids = _validate_robot_body_ids(m, robot_body_ids)
    if not rids:
        if hand_body_ids:
            raise ValueError(
                f"hand_body_ids {list(hand_body_ids)} cannot be validated: no articulated robot tree exists"
            )
        return []
    if hand_body_ids is not None:
        base_hands = [int(hb) for hb in hand_body_ids]
        bad_hands = [hb for hb in base_hands if hb not in rids]
        if bad_hands:
            raise ValueError(
                f"hand_body_ids contains non-robot bodies {sorted(bad_hands)} outside validated kinematic tree"
            )
    else:
        base_hands = discover_hand_body_ids(m, robot_body_ids=rids)
    children = _body_children_map(m)
    extent: set[int] = set()
    for hb in base_hands:
        for bi in _body_subtree(children, hb):
            if bi in rids:
                extent.add(bi)
    # Also include any distal palm/gripper/finger links in rids if hand_body_ids missed them.
    for bi in sorted(rids):
        bname = (mj.mj_id2name(m, mj.mjtObj.mjOBJ_BODY, bi) or "").lower()
        if any(k in bname for k in ("ankle", "foot", "hip", "knee", "pelvis", "torso", "head", "neck")):
            continue
        if any(k in bname for k in ("wrist", "palm", "hand", "finger", "thumb", "gripper", "jaw")):
            extent.add(bi)
    return sorted(extent)


@dataclass(frozen=True)
class HeadSensorMount:
    """Resolved head camera/site mount preserving live sensor identity and full transform."""

    source: str
    obj_type: str  # "camera", "site", or "torso_fallback"
    obj_id: int
    body_id: int
    local_offset_in_torso: tuple[float, float, float]
    sensor_pitch_down_deg: float
    mounting_yaw_deg: float = 0.0
    mounting_roll_deg: float = 0.0
    site_optical_axis: str = "-z"  # "-z" or "+x"
    use_calibrated_pitch_override: bool = False
    camera_fovy_deg: float | None = None


def _extract_yaw_pitch_roll_from_sensor_frame(
    fwd_loc: np.ndarray,
    up_loc: np.ndarray,
) -> tuple[float, float, float]:
    """Return ``(yaw_deg, pitch_down_deg, roll_deg)`` in torso frame (+X fwd, +Y left, +Z up)."""
    f = _unit(fwd_loc)
    u = _unit(up_loc, fallback=_WORLD_UP)
    horiz = math.hypot(float(f[0]), float(f[1]))
    yaw_deg = math.degrees(math.atan2(float(f[1]), float(f[0])))
    pitch_down_deg = math.degrees(math.atan2(-float(f[2]), max(1e-6, horiz)))
    # Zero-roll reference up in the torso frame: project torso +Z orthogonal to f.
    right_nom = np.cross(f, _WORLD_UP)
    if float(np.linalg.norm(right_nom)) < 1e-6:
        right_nom = np.cross(f, np.array([1.0, 0.0, 0.0], dtype=np.float64))
    right_nom = _unit(right_nom)
    up_nom = _unit(np.cross(right_nom, f))
    u_perp = _unit(u - float(np.dot(u, f)) * f, fallback=up_nom)
    roll_deg = math.degrees(math.atan2(float(np.dot(u_perp, right_nom)), float(np.dot(u_perp, up_nom))))
    return float(yaw_deg), float(pitch_down_deg), float(roll_deg)


def discover_head_sensor_mount(
    m: mj.MjModel,
    torso_id: int,
    robot_body_ids: set[int] | None = None,
    *,
    fallback_offset: Sequence[float] = DEFAULT_HEAD_LOCAL_OFFSET,
    fallback_pitch_down_deg: float = DEFAULT_SENSOR_PITCH_DOWN_DEG,
) -> HeadSensorMount:
    """Discover robot-mounted head camera/site strictly inside the validated robot tree.

    Preserves the live MuJoCo camera/site ID and full mounting orientation (yaw, pitch, roll)
    so runtime poses follow articulated neck/head joints dynamically via ``resolve_head_sensor_pose``.
    """
    fb_off = tuple(float(x) for x in fallback_offset)
    fb_pitch = float(fallback_pitch_down_deg)
    rids = _validate_robot_body_ids(m, robot_body_ids)
    if not rids or torso_id < 0 or torso_id >= m.nbody or int(torso_id) not in rids:
        raise ValueError(
            f"torso_id {torso_id} must belong to validated robot_body_ids (zero-oracle guard; discovered={len(rids)})"
        )

    children = _body_children_map(m)
    head_bodies: set[int] = {int(torso_id)}
    stack = list(children.get(int(torso_id), ()))
    while stack:
        cur = stack.pop()
        if cur in head_bodies or cur not in rids:
            continue
        bname = (mj.mj_id2name(m, mj.mjtObj.mjOBJ_BODY, cur) or "").lower()
        if any(k in bname for k in _NEVER_HIDE_ROBOT_KEYWORDS) or any(k in bname for k in ("hip", "knee", "ankle", "foot", "leg")):
            continue
        head_bodies.add(cur)
        stack.extend(children.get(cur, ()))

    d_ref = mj.MjData(m)
    mj.mj_forward(m, d_ref)
    R_t = d_ref.xmat[torso_id].reshape(3, 3)
    p_t = np.asarray(d_ref.xpos[torso_id], dtype=np.float64)

    # 1) Prefer robot-mounted camera inside head/torso bodies.
    for cid in range(m.ncam):
        bid = int(m.cam_bodyid[cid])
        if bid <= 0 or bid not in head_bodies:
            continue
        cname = mj.mj_id2name(m, mj.mjtObj.mjOBJ_CAMERA, cid) or f"cam_{cid}"
        clow = cname.lower()
        if any(kw in clow for kw in _HEAD_SENSOR_KEYWORDS) or bid != torso_id:
            cpos = np.asarray(d_ref.cam_xpos[cid], dtype=np.float64)
            R_c = d_ref.cam_xmat[cid].reshape(3, 3)
            cfwd_world = _unit(-R_c[:, 2])
            cup_world = _unit(R_c[:, 1])
            loc_off = R_t.T @ (cpos - p_t)
            fwd_loc = _unit(R_t.T @ cfwd_world)
            up_loc = _unit(R_t.T @ cup_world)
            yaw_deg, pitch_down, roll_deg = _extract_yaw_pitch_roll_from_sensor_frame(fwd_loc, up_loc)
            if np.all(np.isfinite(loc_off)) and math.isfinite(pitch_down):
                pitch_down = float(np.clip(pitch_down, -10.0, 82.0))
                cam_fovy = float(m.cam_fovy[cid]) if float(m.cam_fovy[cid]) > 1.0 else None
                return HeadSensorMount(
                    source=f"robot_camera:{cname}",
                    obj_type="camera",
                    obj_id=int(cid),
                    body_id=int(bid),
                    local_offset_in_torso=(float(loc_off[0]), float(loc_off[1]), float(loc_off[2])),
                    sensor_pitch_down_deg=pitch_down,
                    mounting_yaw_deg=yaw_deg,
                    mounting_roll_deg=roll_deg,
                    camera_fovy_deg=cam_fovy,
                )

    # 2) Next prefer robot-mounted camera/sensor site inside head/torso bodies.
    for sid in range(m.nsite):
        bid = int(m.site_bodyid[sid])
        if bid <= 0 or bid not in head_bodies:
            continue
        sname = mj.mj_id2name(m, mj.mjtObj.mjOBJ_SITE, sid) or f"site_{sid}"
        slow = sname.lower()
        if "imu" in slow:
            continue
        if any(kw in slow for kw in _HEAD_SENSOR_KEYWORDS):
            spos = np.asarray(d_ref.site_xpos[sid], dtype=np.float64)
            R_s = d_ref.site_xmat[sid].reshape(3, 3)
            loc_off = R_t.T @ (spos - p_t)
            x_loc = _unit(R_t.T @ R_s[:, 0])
            nz_loc = _unit(R_t.T @ (-R_s[:, 2]))
            if float(nz_loc[0]) > float(x_loc[0]) + 0.15:
                opt_axis = "-z"
                fwd_loc = nz_loc
                up_loc = _unit(R_t.T @ R_s[:, 1])
            else:
                opt_axis = "+x"
                fwd_loc = x_loc
                up_loc = _unit(R_t.T @ R_s[:, 2])
            yaw_deg, pitch_down, roll_deg = _extract_yaw_pitch_roll_from_sensor_frame(fwd_loc, up_loc)
            if np.all(np.isfinite(loc_off)) and math.isfinite(pitch_down):
                unpitched = pitch_down < 5.0
                eff_pitch = fb_pitch if unpitched else float(np.clip(pitch_down, 5.0, 82.0))
                return HeadSensorMount(
                    source=f"robot_site:{sname}",
                    obj_type="site",
                    obj_id=int(sid),
                    body_id=int(bid),
                    local_offset_in_torso=(float(loc_off[0]), float(loc_off[1]), float(loc_off[2])),
                    sensor_pitch_down_deg=eff_pitch,
                    mounting_yaw_deg=yaw_deg,
                    mounting_roll_deg=roll_deg,
                    site_optical_axis=opt_axis,
                    use_calibrated_pitch_override=unpitched,
                )

    return HeadSensorMount(
        source="calibrated_torso_fallback",
        obj_type="torso_fallback",
        obj_id=-1,
        body_id=int(torso_id),
        local_offset_in_torso=fb_off,
        sensor_pitch_down_deg=fb_pitch,
    )


def _rotate_vec_align(vec: np.ndarray, src_dir: np.ndarray, dst_dir: np.ndarray) -> np.ndarray:
    """Apply the minimal-angle 3D rotation mapping unit ``src_dir`` to ``dst_dir`` onto ``vec``."""
    s = _unit(src_dir)
    t = _unit(dst_dir, fallback=s)
    v = np.asarray(vec, dtype=np.float64)
    c = float(np.clip(np.dot(s, t), -1.0, 1.0))
    if c > 1.0 - 1e-12:
        return v.copy()
    if c < -1.0 + 1e-12:
        # 180-deg flip around an axis orthogonal to s
        ax = np.cross(s, _WORLD_UP)
        if float(np.linalg.norm(ax)) < 1e-6:
            ax = np.cross(s, np.array([1.0, 0.0, 0.0], dtype=np.float64))
        ax = _unit(ax)
        return 2.0 * float(np.dot(v, ax)) * ax - v
    k = np.cross(s, t)
    s_ang = float(np.linalg.norm(k))
    k_u = k / s_ang
    return v * c + np.cross(k_u, v) * s_ang + k_u * (float(np.dot(k_u, v)) * (1.0 - c))


def apply_oriented_camera_to_scene(
    scene: mj.MjvScene,
    eye: np.ndarray,
    view_dir: np.ndarray,
    view_up: np.ndarray,
) -> None:
    """Apply exact 3-DOF camera pose ``(eye, forward, up)`` (including nonzero roll) in ``mjvScene`` ONLY."""
    e = np.asarray(eye, dtype=np.float64)
    f = _unit(np.asarray(view_dir, dtype=np.float64))
    u_raw = np.asarray(view_up, dtype=np.float64)
    u = _unit(u_raw - float(np.dot(u_raw, f)) * f, fallback=dir_to_xyaxes(f)[1])
    for k in range(2):
        scene.camera[k].pos[:] = e
        scene.camera[k].forward[:] = f
        scene.camera[k].up[:] = u


def resolve_head_sensor_pose(
    m: mj.MjModel,
    d: mj.MjData,
    mount: HeadSensorMount,
    torso_id: int,
    *,
    pitch_override_deg: float | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate live ``(eye_world, fwd_world, up_world, R_ref_frame)`` from current ``MjData``.

    Preserves the COMPLETE 3-DOF live sensor orientation (position, yaw, pitch, AND roll)
    on both robot-mounted cameras and sites. ``R_ref_frame`` has columns
    ``[ref_fwd, ref_left, ref_up]`` preserving the sensor's live roll basis.
    Fail-closed: unconditionally verifies ``torso_id`` and any mounted camera/site body belong
    to the validated kinematic robot tree.
    """
    rids = discover_robot_body_ids(m)
    if not rids or torso_id < 0 or torso_id >= m.nbody or int(torso_id) not in rids:
        raise ValueError(
            f"torso_id {torso_id} must belong to validated robot_body_ids (zero-oracle guard; discovered={len(rids)})"
        )
    R_t = d.xmat[torso_id].reshape(3, 3)

    if mount.obj_type == "camera" and 0 <= mount.obj_id < m.ncam:
        cid = int(mount.obj_id)
        if int(m.cam_bodyid[cid]) not in rids:
            raise ValueError(
                f"Head sensor camera {cid} is attached to non-robot body {int(m.cam_bodyid[cid])}"
            )
        eye = np.asarray(d.cam_xpos[cid], dtype=np.float64).copy()
        R_c = d.cam_xmat[cid].reshape(3, 3)
        right = _unit(R_c[:, 0])
        up = _unit(R_c[:, 1])
        fwd = _unit(-R_c[:, 2])
        left = -right
        if pitch_override_deg is not None:
            # Rotate around live sensor left axis from sensor's reference pitch to pitch_override_deg
            delta_rad = math.radians(float(pitch_override_deg) - float(mount.sensor_pitch_down_deg))
            c_d, s_d = math.cos(delta_rad), math.sin(delta_rad)
            fwd_new = _unit(c_d * fwd - s_d * up)
            up_new = _unit(s_d * fwd + c_d * up)
            fwd, up = fwd_new, up_new
        # Un-pitch around live sensor left axis by sensor_pitch_down_deg to obtain zero-pitch
        # reference frame that strictly preserves live articulated neck yaw AND sensor mounting roll!
        pr0 = math.radians(float(mount.sensor_pitch_down_deg))
        ref_fwd = _unit(math.cos(pr0) * fwd + math.sin(pr0) * up)
        ref_up = _unit(-math.sin(pr0) * fwd + math.cos(pr0) * up)
        ref_left = _unit(np.cross(ref_up, ref_fwd), fallback=left)
        R_ref = np.column_stack([ref_fwd, ref_left, ref_up])
        return eye, fwd, up, R_ref

    if mount.obj_type == "site" and 0 <= mount.obj_id < m.nsite:
        sid = int(mount.obj_id)
        if int(m.site_bodyid[sid]) not in rids:
            raise ValueError(
                f"Head sensor site {sid} is attached to non-robot body {int(m.site_bodyid[sid])}"
            )
        eye = np.asarray(d.site_xpos[sid], dtype=np.float64).copy()
        R_s = d.site_xmat[sid].reshape(3, 3)
        if mount.site_optical_axis == "-z":
            raw_fwd = _unit(-R_s[:, 2])
            raw_up = _unit(R_s[:, 1])
            raw_left = _unit(-R_s[:, 0])
        else:
            raw_fwd = _unit(R_s[:, 0])
            raw_up = _unit(R_s[:, 2])
            raw_left = _unit(R_s[:, 1])
        if mount.use_calibrated_pitch_override:
            # Unpitched site: live site frame IS the zero-pitch rolled reference; pitch down around live left!
            R_ref = np.column_stack([raw_fwd, raw_left, raw_up])
            pd = float(pitch_override_deg if pitch_override_deg is not None else mount.sensor_pitch_down_deg)
            pr = math.radians(pd)
            fwd = _unit(math.cos(pr) * raw_fwd - math.sin(pr) * raw_up)
            up = _unit(math.sin(pr) * raw_fwd + math.cos(pr) * raw_up)
            return eye, fwd, up, R_ref
        fwd, up = raw_fwd, raw_up
        if pitch_override_deg is not None:
            delta_rad = math.radians(float(pitch_override_deg) - float(mount.sensor_pitch_down_deg))
            c_d, s_d = math.cos(delta_rad), math.sin(delta_rad)
            fwd_new = _unit(c_d * fwd - s_d * up)
            up_new = _unit(s_d * fwd + c_d * up)
            fwd, up = fwd_new, up_new
        pr0 = math.radians(float(mount.sensor_pitch_down_deg))
        ref_fwd = _unit(math.cos(pr0) * fwd + math.sin(pr0) * up)
        ref_up = _unit(-math.sin(pr0) * fwd + math.cos(pr0) * up)
        ref_left = _unit(np.cross(ref_up, ref_fwd), fallback=raw_left)
        R_ref = np.column_stack([ref_fwd, ref_left, ref_up])
        return eye, fwd, up, R_ref

    # Calibrated torso_link forehead fallback
    loc_off = np.asarray(mount.local_offset_in_torso, dtype=np.float64)
    eye = (np.asarray(d.xpos[torso_id], dtype=np.float64) + R_t @ loc_off).astype(np.float64, copy=True)
    pd = float(pitch_override_deg if pitch_override_deg is not None else mount.sensor_pitch_down_deg)
    pr = math.radians(pd)
    fwd = _unit(math.cos(pr) * R_t[:, 0] - math.sin(pr) * R_t[:, 2])
    up = _unit(math.sin(pr) * R_t[:, 0] + math.cos(pr) * R_t[:, 2])
    return eye, fwd, up, R_t


def discover_head_sensor_extrinsics(
    m: mj.MjModel,
    torso_id: int,
    robot_body_ids: set[int] | None = None,
    *,
    fallback_offset: Sequence[float] = DEFAULT_HEAD_LOCAL_OFFSET,
    fallback_pitch_down_deg: float = DEFAULT_SENSOR_PITCH_DOWN_DEG,
) -> tuple[np.ndarray, float, str]:
    """Backward-compatible wrapper returning ``(local_offset_in_torso, sensor_pitch_down_deg, source)``."""
    mount = discover_head_sensor_mount(
        m,
        torso_id,
        robot_body_ids=robot_body_ids,
        fallback_offset=fallback_offset,
        fallback_pitch_down_deg=fallback_pitch_down_deg,
    )
    return (
        np.asarray(mount.local_offset_in_torso, dtype=np.float64),
        float(mount.sensor_pitch_down_deg),
        mount.source,
    )


def collect_head_geom_ids(
    m: mj.MjModel,
    keywords: Sequence[str] = DEFAULT_HEAD_HIDE_KEYWORDS,
    robot_body_ids: set[int] | None = None,
) -> set[int]:
    """Identify robot head/neck/sensor/logo geoms for render-only near-camera hiding.

    Fail-closed: validates ``robot_body_ids`` against the articulated kinematic robot tree
    (rejecting non-robot bodies even in robot-less scenes) and returns an empty set if no
    articulated robot tree exists. Explicitly excludes arm, wrist, hand, palm, finger, and
    gripper bodies so manipulation limbs are never hidden.
    """
    rids = _validate_robot_body_ids(m, robot_body_ids)
    if not rids:
        return set()
    head_ids: set[int] = set()
    kws = tuple(k.lower() for k in keywords)
    for gi in range(m.ngeom):
        bi = int(m.geom_bodyid[gi])
        if bi not in rids:
            continue
        gname = (mj.mj_id2name(m, mj.mjtObj.mjOBJ_GEOM, gi) or "").lower()
        bname = (mj.mj_id2name(m, mj.mjtObj.mjOBJ_BODY, bi) or "").lower()
        mid = int(m.geom_dataid[gi])
        mname = (mj.mj_id2name(m, mj.mjtObj.mjOBJ_MESH, mid) or "").lower() if mid >= 0 else ""
        if any(nk in bname for nk in _NEVER_HIDE_ROBOT_KEYWORDS):
            continue
        if any(kw in s for kw in kws for s in (gname, bname, mname)):
            head_ids.add(gi)
    return head_ids


def _point_to_triangles_min_dist(point: np.ndarray, verts: np.ndarray, faces: np.ndarray) -> float:
    """Exact minimum Euclidean distance from ``point`` (3,) to all triangles ``faces`` (F, 3)."""
    p = np.asarray(point, dtype=np.float64)
    a = verts[faces[:, 0]]
    b = verts[faces[:, 1]]
    c = verts[faces[:, 2]]
    ab = b - a
    ac = c - a
    ap = p[None, :] - a

    d1 = np.einsum("ij,ij->i", ab, ap)
    d2 = np.einsum("ij,ij->i", ac, ap)
    bp = p[None, :] - b
    d3 = np.einsum("ij,ij->i", ab, bp)
    d4 = np.einsum("ij,ij->i", ac, bp)
    cp = p[None, :] - c
    d5 = np.einsum("ij,ij->i", ab, cp)
    d6 = np.einsum("ij,ij->i", ac, cp)

    vc = d1 * d4 - d3 * d2
    vb = d5 * d2 - d1 * d6
    va = d3 * d6 - d5 * d4

    # Default to face interior projection
    denom_f = va + vb + vc
    safe_df = np.where(np.abs(denom_f) > 1e-18, denom_f, 1.0)
    v_int = np.clip(vb / safe_df, 0.0, 1.0)
    w_int = np.clip(vc / safe_df, 0.0, 1.0)
    closest = a + v_int[:, None] * ab + w_int[:, None] * ac

    # Edge BC
    m_bc = (va <= 0.0) & ((d4 - d3) >= 0.0) & ((d5 - d6) >= 0.0)
    if np.any(m_bc):
        num = d4[m_bc] - d3[m_bc]
        den = num + (d5[m_bc] - d6[m_bc])
        w = np.where(np.abs(den) > 1e-18, num / np.where(np.abs(den) > 1e-18, den, 1.0), 0.0)
        closest[m_bc] = b[m_bc] + w[:, None] * (c[m_bc] - b[m_bc])

    # Edge AC
    m_ac = (vb <= 0.0) & (d2 >= 0.0) & (d6 <= 0.0)
    if np.any(m_ac):
        den = d2[m_ac] - d6[m_ac]
        w = np.where(np.abs(den) > 1e-18, d2[m_ac] / np.where(np.abs(den) > 1e-18, den, 1.0), 0.0)
        closest[m_ac] = a[m_ac] + w[:, None] * ac[m_ac]

    # Vertex C
    m_c = (d6 >= 0.0) & (d5 <= d6)
    if np.any(m_c):
        closest[m_c] = c[m_c]

    # Edge AB
    m_ab = (vc <= 0.0) & (d1 >= 0.0) & (d3 <= 0.0)
    if np.any(m_ab):
        den = d1[m_ab] - d3[m_ab]
        v = np.where(np.abs(den) > 1e-18, d1[m_ab] / np.where(np.abs(den) > 1e-18, den, 1.0), 0.0)
        closest[m_ab] = a[m_ab] + v[:, None] * ab[m_ab]

    # Vertex B
    m_b = (d3 >= 0.0) & (d4 <= d3)
    if np.any(m_b):
        closest[m_b] = b[m_b]

    # Vertex A
    m_a = (d1 <= 0.0) & (d2 <= 0.0)
    if np.any(m_a):
        closest[m_a] = a[m_a]

    diff = closest - p[None, :]
    return float(np.sqrt(np.min(np.einsum("ij,ij->i", diff, diff))))


def _geom_surface_dist_to_point(
    m: mj.MjModel,
    g_pos: np.ndarray,
    g_mat: np.ndarray,
    gid: int,
    cam_p: np.ndarray,
) -> float:
    """Compute exact surface distance for sphere/box/capsule/cylinder/triangle-mesh (rbound fallback otherwise)."""
    gtype = int(m.geom_type[gid])
    rel = cam_p - g_pos
    cdist = float(np.linalg.norm(rel))
    sz = m.geom_size[gid]
    if gtype == int(mj.mjtGeom.mjGEOM_SPHERE):
        return max(0.0, cdist - float(sz[0]))
    if gtype == int(mj.mjtGeom.mjGEOM_BOX):
        local = np.abs(g_mat.T @ rel)
        excess = np.maximum(0.0, local - np.asarray(sz[:3], dtype=np.float64))
        return float(np.linalg.norm(excess))
    if gtype in (int(mj.mjtGeom.mjGEOM_CAPSULE), int(mj.mjtGeom.mjGEOM_CYLINDER)):
        local = g_mat.T @ rel
        r = float(sz[0])
        hh = float(sz[1])
        radial = max(0.0, math.hypot(float(local[0]), float(local[1])) - r)
        axial = max(0.0, abs(float(local[2])) - hh)
        if gtype == int(mj.mjtGeom.mjGEOM_CAPSULE):
            z_clamped = float(np.clip(local[2], -hh, hh))
            pt_seg = np.array([0.0, 0.0, z_clamped], dtype=np.float64)
            return max(0.0, float(np.linalg.norm(local - pt_seg)) - r)
        return math.hypot(radial, axial)
    if gtype == int(mj.mjtGeom.mjGEOM_MESH):
        mid = int(m.geom_dataid[gid])
        if 0 <= mid < m.nmesh:
            va = int(m.mesh_vertadr[mid])
            vn = int(m.mesh_vertnum[mid])
            if vn > 0:
                local_cam = g_mat.T @ rel
                verts = np.asarray(m.mesh_vert[va : va + vn], dtype=np.float64)
                vdiff = verts - local_cam[None, :]
                vdist_min = float(np.sqrt(np.min(np.einsum("ij,ij->i", vdiff, vdiff))))
                fa = int(m.mesh_faceadr[mid])
                fn = int(m.mesh_facenum[mid])
                if fn > 0:
                    faces = np.asarray(m.mesh_face[fa : fa + fn], dtype=np.int32)
                    if faces.ndim == 2 and faces.shape[1] == 3 and int(faces.max()) < vn:
                        if fn > 256:
                            # Exact AABB cull using upper bound vdist_min (any triangle farther than closest vertex cannot improve!)
                            tri_v = verts[faces]
                            t_lo = tri_v.min(axis=1)
                            t_hi = tri_v.max(axis=1)
                            r_cull = vdist_min + 1e-9
                            cand = np.all(
                                (local_cam[None, :] >= t_lo - r_cull) & (local_cam[None, :] <= t_hi + r_cull),
                                axis=1,
                            )
                            if np.any(cand):
                                faces = faces[cand]
                            else:
                                return vdist_min
                        return _point_to_triangles_min_dist(local_cam, verts, faces)
                return vdist_min
    rbound = float(m.geom_rbound[gid])
    return max(0.0, cdist - max(0.0, rbound))


def _geom_label(m: mj.MjModel, gid: int) -> str:
    gn = mj.mj_id2name(m, mj.mjtObj.mjOBJ_GEOM, gid)
    if gn:
        return gn
    mid = int(m.geom_dataid[gid])
    if mid >= 0:
        mn = mj.mj_id2name(m, mj.mjtObj.mjOBJ_MESH, mid)
        if mn:
            return f"mesh:{mn}#{gid}"
    bn = mj.mj_id2name(m, mj.mjtObj.mjOBJ_BODY, int(m.geom_bodyid[gid])) or "body"
    return f"{bn}#g{gid}"


def hide_near_head_geoms_in_scene(
    m: mj.MjModel,
    scene: mj.MjvScene,
    cam_pos: np.ndarray,
    head_geom_ids: set[int],
    torso_id: int = -1,
    near_dist_m: float = 0.22,
    near_surface_dist_m: float = 0.20,
) -> list[str]:
    """Set ``rgba[3]=0`` in ``mjvScene`` ONLY for validated robot head/sensor geoms and near-eye torso surfaces.

    Fail-closed: unconditionally validates robot membership against ``discover_robot_body_ids(m)``
    and enforces ``_NEVER_HIDE_ROBOT_KEYWORDS`` on every hidden geom regardless of caller-supplied
    ``head_geom_ids`` or ``torso_id``. Never hides robot arms, hands, palms, fingers, or objects.
    """
    valid_rids = discover_robot_body_ids(m)
    if not valid_rids:
        return []
    cam_p = np.asarray(cam_pos, dtype=np.float64)
    torso_surface_bodies: set[int] = set()
    if torso_id >= 0 and int(torso_id) in valid_rids:
        tname = (mj.mj_id2name(m, mj.mjtObj.mjOBJ_BODY, int(torso_id)) or "").lower()
        if not any(nk in tname for nk in _NEVER_HIDE_ROBOT_KEYWORDS):
            torso_surface_bodies.add(int(torso_id))
            for bi in range(1, m.nbody):
                if bi not in valid_rids or int(m.body_parentid[bi]) != int(torso_id) or int(m.body_jntnum[bi]) != 0:
                    continue
                bname = (mj.mj_id2name(m, mj.mjtObj.mjOBJ_BODY, bi) or "").lower()
                if any(nk in bname for nk in _NEVER_HIDE_ROBOT_KEYWORDS):
                    continue
                if "chest" in bname or "torso" in bname:
                    torso_surface_bodies.add(bi)
    hidden: list[str] = []
    seen_labels: set[str] = set()
    for i in range(scene.ngeom):
        g = scene.geoms[i]
        if g.objtype != mj.mjtObj.mjOBJ_GEOM:
            continue
        gid = int(g.objid)
        if gid < 0 or gid >= m.ngeom:
            continue
        bi = int(m.geom_bodyid[gid])
        if bi not in valid_rids:
            continue
        bname = (mj.mj_id2name(m, mj.mjtObj.mjOBJ_BODY, bi) or "").lower()
        if any(nk in bname for nk in _NEVER_HIDE_ROBOT_KEYWORDS):
            continue
        should_hide = False
        if gid in head_geom_ids:
            should_hide = True
        elif torso_surface_bodies and bi in torso_surface_bodies:
            g_pos = np.asarray(g.pos, dtype=np.float64)
            cdist = float(np.linalg.norm(g_pos - cam_p))
            if cdist < near_dist_m:
                should_hide = True
            elif near_surface_dist_m > 0.0:
                g_mat = np.asarray(g.mat, dtype=np.float64).reshape(3, 3)
                sdist = _geom_surface_dist_to_point(m, g_pos, g_mat, gid, cam_p)
                if sdist < near_surface_dist_m:
                    should_hide = True
        if should_hide:
            g.rgba[3] = 0.0
            lbl = _geom_label(m, gid)
            if lbl not in seen_labels:
                seen_labels.add(lbl)
                hidden.append(lbl)
    hidden.sort()
    return hidden


def make_free_camera_from_eye_dir(
    eye: np.ndarray,
    view_dir: np.ndarray,
    distance: float = 0.02,
) -> mj.MjvCamera:
    """Construct a horizon-level ``mjCAMERA_FREE`` placed at ``eye`` looking along ``view_dir``."""
    eye_v = np.asarray(eye, dtype=np.float64)
    vdir = _unit(np.asarray(view_dir, dtype=np.float64))
    dist = max(1e-4, float(distance))
    cam = mj.MjvCamera()
    mj.mjv_defaultCamera(cam)
    cam.type = mj.mjtCamera.mjCAMERA_FREE
    cam.lookat[:] = eye_v + dist * vdir
    cam.distance = dist
    cam.azimuth = float(np.rad2deg(np.arctan2(vdir[1], vdir[0])))
    cam.elevation = float(np.rad2deg(np.arcsin(np.clip(vdir[2], -0.9999, 0.9999))))
    return cam


def dir_to_xyaxes(view_dir: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Convert a world view direction to MuJoCo ``xyaxes`` (camera right, camera up)."""
    fwd = _unit(np.asarray(view_dir, dtype=np.float64))
    right = np.cross(fwd, _WORLD_UP)
    if float(np.linalg.norm(right)) < 1e-6:
        right = np.array([0.0, -1.0, 0.0], dtype=np.float64)
    right = _unit(right)
    up = _unit(np.cross(right, fwd))
    return right, up


def _camera_right_up(view_dir: np.ndarray, view_up: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Return orthonormal ``(right, up)`` respecting optional arbitrary ``view_up`` roll."""
    fwd = _unit(np.asarray(view_dir, dtype=np.float64))
    if view_up is not None:
        u_raw = np.asarray(view_up, dtype=np.float64)
        u_perp = u_raw - float(np.dot(u_raw, fwd)) * fwd
        if float(np.linalg.norm(u_perp)) > 1e-6:
            up = _unit(u_perp)
            right = _unit(np.cross(fwd, up))
            up = _unit(np.cross(right, fwd))
            return right, up
    return dir_to_xyaxes(fwd)


def compute_camera_horizon_roll_deg(
    view_dir: np.ndarray,
    view_up: np.ndarray | None = None,
) -> float:
    """Return signed camera horizon roll in degrees relative to world ``+Z`` projected orthogonal to ``view_dir``.

    ``0.0`` means the camera horizontal axis is strictly level with the world horizon.
    Positive values roll the camera clockwise around ``view_dir``.
    """
    fwd = _unit(np.asarray(view_dir, dtype=np.float64))
    if view_up is None:
        return 0.0
    right_h, up_h = dir_to_xyaxes(fwd)
    _, up = _camera_right_up(fwd, view_up=view_up)
    return float(math.degrees(math.atan2(float(np.dot(up, right_h)), float(np.dot(up, up_h)))))


def _project_points_ndc(
    cam_pos: np.ndarray,
    view_dir: np.ndarray,
    fovy_deg: float,
    aspect: float,
    points: np.ndarray,
    min_depth: float = 0.05,
    view_up: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Project (N, 3) points into NDC ``(u, v, in_front)`` using exact ``view_up`` when supplied."""
    fwd = _unit(view_dir)
    right, up = _camera_right_up(fwd, view_up=view_up)
    tan_y = math.tan(math.radians(fovy_deg) * 0.5)
    tan_x = tan_y * aspect
    rel = points - cam_pos[None, :]
    depth = rel @ fwd
    in_front = depth > min_depth
    safe_d = np.where(in_front, depth, 1.0)
    u = (rel @ right) / (safe_d * tan_x)
    v = (rel @ up) / (safe_d * tan_y)
    return u, v, in_front


def _project_bbox_extents(
    cam_pos: np.ndarray,
    view_dir: np.ndarray,
    fovy_deg: float,
    aspect: float,
    corners: np.ndarray,
    view_up: np.ndarray | None = None,
) -> tuple[float, float, float, float, bool]:
    """Project 3D points into NDC ``[-1, 1]`` and return ``(umin, umax, vmin, vmax, all_in_front)``."""
    u, v, in_front = _project_points_ndc(
        cam_pos, view_dir, fovy_deg, aspect, corners, min_depth=0.12, view_up=view_up
    )
    if not bool(np.all(in_front)):
        return -np.inf, np.inf, -np.inf, np.inf, False
    return float(u.min()), float(u.max()), float(v.min()), float(v.max()), True


@dataclass
class ExactTargetGeometry:
    """Exact analytic 3D primitive union for sound perspective NDC projection and certified feasibility."""

    points: np.ndarray  # (N, 3) exact vertices: workspace corners, box corners, exact mesh convex-hull verts
    spheres: np.ndarray  # (Ns, 4) rows [cx, cy, cz, radius] (spheres + capsule end-spheres)
    disks: np.ndarray  # (Nd, 7) rows [cx, cy, cz, ax, ay, az, radius] (cylinder end-disks)
    ellipsoids: list[tuple[np.ndarray, np.ndarray, float]]  # (center, Q_world_3x3, r_min)

    def is_empty(self) -> bool:
        return (
            len(self.points) == 0
            and len(self.spheres) == 0
            and len(self.disks) == 0
            and len(self.ellipsoids) == 0
        )


def _empty_target_geometry() -> ExactTargetGeometry:
    return ExactTargetGeometry(
        points=np.zeros((0, 3), dtype=np.float64),
        spheres=np.zeros((0, 4), dtype=np.float64),
        disks=np.zeros((0, 7), dtype=np.float64),
        ellipsoids=[],
    )


def _merge_target_geometry(
    base: ExactTargetGeometry,
    extra_points: np.ndarray | None = None,
) -> ExactTargetGeometry:
    if extra_points is None or len(extra_points) == 0:
        return base
    ep = np.asarray(extra_points, dtype=np.float64).reshape(-1, 3)
    pts = np.vstack([base.points, ep]) if len(base.points) > 0 else ep.copy()
    return ExactTargetGeometry(
        points=pts,
        spheres=base.spheres,
        disks=base.disks,
        ellipsoids=base.ellipsoids,
    )


def _get_mesh_hull_verts(
    m: mj.MjModel,
    mid: int,
    cache: dict[int, np.ndarray] | None = None,
) -> np.ndarray:
    """Return exact 3D convex-hull vertices of mesh ``mid`` (every returned point is an actual mesh vertex)."""
    if cache is not None and mid in cache:
        return cache[mid]
    va = int(m.mesh_vertadr[mid])
    vn = int(m.mesh_vertnum[mid])
    verts = np.asarray(m.mesh_vert[va : va + vn], dtype=np.float64)
    out = verts
    if vn > 16 and _ScipyConvexHull is not None:
        try:
            hull = _ScipyConvexHull(verts)
            out = np.ascontiguousarray(verts[hull.vertices], dtype=np.float64)
        except Exception:
            out = verts
    if cache is not None:
        cache[mid] = out
    return out


def _collect_exact_target_geometry(
    m: mj.MjModel,
    d: mj.MjData,
    body_ids: Sequence[int],
    *,
    visual_only: bool = True,
    mesh_hull_cache: dict[int, np.ndarray] | None = None,
) -> ExactTargetGeometry:
    """Collect exact analytic primitive geometry for ``body_ids`` (zero sphere under-est, zero AABB over-est)."""
    bset = {int(bi) for bi in body_ids}
    if not bset:
        return _empty_target_geometry()

    def _collect(vis_only: bool) -> tuple[list[np.ndarray], list[list[float]], list[list[float]], list[tuple[np.ndarray, np.ndarray, float]]]:
        pts_chunks: list[np.ndarray] = []
        sph_rows: list[list[float]] = []
        dsk_rows: list[list[float]] = []
        ell_list: list[tuple[np.ndarray, np.ndarray, float]] = []
        for gi in range(m.ngeom):
            if int(m.geom_bodyid[gi]) not in bset:
                continue
            if vis_only and int(m.geom_group[gi]) > 2:
                continue
            gtype = int(m.geom_type[gi])
            if gtype == int(mj.mjtGeom.mjGEOM_PLANE):
                continue
            gpos = np.asarray(d.geom_xpos[gi], dtype=np.float64)
            gmat = d.geom_xmat[gi].reshape(3, 3)
            sz = m.geom_size[gi]
            if gtype == int(mj.mjtGeom.mjGEOM_BOX):
                sx, sy, sz_v = float(sz[0]), float(sz[1]), float(sz[2])
                local = np.array(
                    [[dx, dy, dz] for dx in (-sx, sx) for dy in (-sy, sy) for dz in (-sz_v, sz_v)],
                    dtype=np.float64,
                )
                pts_chunks.append(gpos[None, :] + local @ gmat.T)
            elif gtype == int(mj.mjtGeom.mjGEOM_SPHERE):
                r = float(sz[0])
                if r > 0.0:
                    sph_rows.append([float(gpos[0]), float(gpos[1]), float(gpos[2]), r])
                else:
                    pts_chunks.append(gpos[None, :])
            elif gtype == int(mj.mjtGeom.mjGEOM_CAPSULE):
                r = float(sz[0])
                hh = float(sz[1])
                axis = _unit(gmat[:, 2])
                p0 = gpos - hh * axis
                p1 = gpos + hh * axis
                if r > 0.0:
                    sph_rows.append([float(p0[0]), float(p0[1]), float(p0[2]), r])
                    sph_rows.append([float(p1[0]), float(p1[1]), float(p1[2]), r])
                else:
                    pts_chunks.append(np.vstack([p0, p1]))
            elif gtype == int(mj.mjtGeom.mjGEOM_CYLINDER):
                r = float(sz[0])
                hh = float(sz[1])
                axis = _unit(gmat[:, 2])
                p0 = gpos - hh * axis
                p1 = gpos + hh * axis
                if r > 0.0:
                    dsk_rows.append([float(p0[0]), float(p0[1]), float(p0[2]), float(axis[0]), float(axis[1]), float(axis[2]), r])
                    dsk_rows.append([float(p1[0]), float(p1[1]), float(p1[2]), float(axis[0]), float(axis[1]), float(axis[2]), r])
                else:
                    pts_chunks.append(np.vstack([p0, p1]))
            elif gtype == int(mj.mjtGeom.mjGEOM_ELLIPSOID):
                s0, s1, s2 = float(sz[0]), float(sz[1]), float(sz[2])
                if s0 > 0.0 and s1 > 0.0 and s2 > 0.0:
                    Q = gmat @ np.diag([s0 * s0, s1 * s1, s2 * s2]) @ gmat.T
                    ell_list.append((gpos.copy(), Q, min(s0, s1, s2)))
                else:
                    pts_chunks.append(gpos[None, :])
            elif gtype == int(mj.mjtGeom.mjGEOM_MESH):
                mid = int(m.geom_dataid[gi])
                if 0 <= mid < m.nmesh and int(m.mesh_vertnum[mid]) > 0:
                    hverts = _get_mesh_hull_verts(m, mid, cache=mesh_hull_cache)
                    pts_chunks.append(gpos[None, :] + hverts @ gmat.T)
                    continue
                r = float(m.geom_rbound[gi])
                if r > 0.0:
                    sph_rows.append([float(gpos[0]), float(gpos[1]), float(gpos[2]), r])
            else:
                r = float(m.geom_rbound[gi])
                if r > 0.0:
                    sph_rows.append([float(gpos[0]), float(gpos[1]), float(gpos[2]), r])
        return pts_chunks, sph_rows, dsk_rows, ell_list

    pts_c, sph_r, dsk_r, ell_l = _collect(visual_only)
    if not (pts_c or sph_r or dsk_r or ell_l) and visual_only:
        pts_c, sph_r, dsk_r, ell_l = _collect(False)
    if not (pts_c or sph_r or dsk_r or ell_l):
        pts_arr = np.asarray([d.xpos[bi] for bi in sorted(bset)], dtype=np.float64)
        return ExactTargetGeometry(
            points=pts_arr,
            spheres=np.zeros((0, 4), dtype=np.float64),
            disks=np.zeros((0, 7), dtype=np.float64),
            ellipsoids=[],
        )
    return ExactTargetGeometry(
        points=np.vstack(pts_c) if pts_c else np.zeros((0, 3), dtype=np.float64),
        spheres=np.asarray(sph_r, dtype=np.float64) if sph_r else np.zeros((0, 4), dtype=np.float64),
        disks=np.asarray(dsk_r, dtype=np.float64) if dsk_r else np.zeros((0, 7), dtype=np.float64),
        ellipsoids=ell_l,
    )


def _project_target_geometry_ndc(
    eye: np.ndarray,
    view_dir: np.ndarray,
    fovy_deg: float,
    aspect: float,
    geom: ExactTargetGeometry,
    *,
    min_depth: float = 0.05,
    view_up: np.ndarray | None = None,
) -> tuple[bool, float, float, float, float, float]:
    """Compute EXACT analytic perspective NDC bounds ``(ok, u_min, u_max, v_min, v_max, max_abs_ndc)``."""
    if geom.is_empty():
        return True, 0.0, 0.0, 0.0, 0.0, 0.0
    fwd = _unit(view_dir)
    right, up = _camera_right_up(fwd, view_up=view_up)
    tan_y = math.tan(math.radians(fovy_deg) * 0.5)
    tan_x = tan_y * aspect

    u_min = float("inf")
    u_max = -float("inf")
    v_min = float("inf")
    v_max = -float("inf")

    if len(geom.points) > 0:
        rel = geom.points - eye[None, :]
        z = rel @ fwd
        if bool(np.any(z < min_depth)):
            return False, -float("inf"), float("inf"), -float("inf"), float("inf"), float("inf")
        u = (rel @ right) / (z * tan_x)
        v = (rel @ up) / (z * tan_y)
        u_min = min(u_min, float(np.min(u)))
        u_max = max(u_max, float(np.max(u)))
        v_min = min(v_min, float(np.min(v)))
        v_max = max(v_max, float(np.max(v)))

    if len(geom.spheres) > 0:
        rel = geom.spheres[:, :3] - eye[None, :]
        r = geom.spheres[:, 3]
        z = rel @ fwd
        if bool(np.any(z - r < min_depth)):
            return False, -float("inf"), float("inf"), -float("inf"), float("inf"), float("inf")
        x = rel @ right
        y = rel @ up
        d_xz = np.hypot(x, z)
        th_x = np.arctan2(x, z)
        dl_x = np.arcsin(np.clip(r / np.maximum(d_xz, 1e-12), 0.0, 1.0))
        if bool(np.any(th_x + dl_x >= 0.5 * math.pi - 1e-9)) or bool(np.any(th_x - dl_x <= -0.5 * math.pi + 1e-9)):
            return False, -float("inf"), float("inf"), -float("inf"), float("inf"), float("inf")
        su_min = np.tan(th_x - dl_x) / tan_x
        su_max = np.tan(th_x + dl_x) / tan_x
        d_yz = np.hypot(y, z)
        th_y = np.arctan2(y, z)
        dl_y = np.arcsin(np.clip(r / np.maximum(d_yz, 1e-12), 0.0, 1.0))
        if bool(np.any(th_y + dl_y >= 0.5 * math.pi - 1e-9)) or bool(np.any(th_y - dl_y <= -0.5 * math.pi + 1e-9)):
            return False, -float("inf"), float("inf"), -float("inf"), float("inf"), float("inf")
        sv_min = np.tan(th_y - dl_y) / tan_y
        sv_max = np.tan(th_y + dl_y) / tan_y
        u_min = min(u_min, float(np.min(su_min)))
        u_max = max(u_max, float(np.max(su_max)))
        v_min = min(v_min, float(np.min(sv_min)))
        v_max = max(v_max, float(np.max(sv_max)))

    if len(geom.disks) > 0:
        rel = geom.disks[:, :3] - eye[None, :]
        ax = geom.disks[:, 3:6]
        r = geom.disks[:, 6]
        z = rel @ fwd
        az = ax @ fwd
        z_rad = r * np.sqrt(np.maximum(0.0, 1.0 - az * az))
        if bool(np.any(z - z_rad < min_depth)):
            return False, -float("inf"), float("inf"), -float("inf"), float("inf"), float("inf")
        r2 = r * r
        A = z * z - r2 * (1.0 - az * az)
        if bool(np.any(A <= 1e-12)):
            return False, -float("inf"), float("inf"), -float("inf"), float("inf"), float("inf")
        x = rel @ right
        ax_r = ax @ right
        Bx = -2.0 * (x * z + r2 * ax_r * az)
        Cx = x * x - r2 * (1.0 - ax_r * ax_r)
        sqx = np.sqrt(np.maximum(0.0, Bx * Bx - 4.0 * A * Cx))
        du_min = (-Bx - sqx) / (2.0 * A * tan_x)
        du_max = (-Bx + sqx) / (2.0 * A * tan_x)
        y = rel @ up
        ax_u = ax @ up
        By = -2.0 * (y * z + r2 * ax_u * az)
        Cy = y * y - r2 * (1.0 - ax_u * ax_u)
        sqy = np.sqrt(np.maximum(0.0, By * By - 4.0 * A * Cy))
        dv_min = (-By - sqy) / (2.0 * A * tan_y)
        dv_max = (-By + sqy) / (2.0 * A * tan_y)
        u_min = min(u_min, float(np.min(du_min)))
        u_max = max(u_max, float(np.max(du_max)))
        v_min = min(v_min, float(np.min(dv_min)))
        v_max = max(v_max, float(np.max(dv_max)))

    for c, Q, _ in geom.ellipsoids:
        rel = c - eye
        z = float(np.dot(rel, fwd))
        q_ff = float(fwd @ Q @ fwd)
        if z - math.sqrt(max(0.0, q_ff)) < min_depth:
            return False, -float("inf"), float("inf"), -float("inf"), float("inf"), float("inf")
        A = z * z - q_ff
        if A <= 1e-12:
            return False, -float("inf"), float("inf"), -float("inf"), float("inf"), float("inf")
        x = float(np.dot(rel, right))
        q_rf = float(right @ Q @ fwd)
        q_rr = float(right @ Q @ right)
        Bx = -2.0 * (x * z - q_rf)
        Cx = x * x - q_rr
        sqx = math.sqrt(max(0.0, Bx * Bx - 4.0 * A * Cx))
        u_min = min(u_min, (-Bx - sqx) / (2.0 * A * tan_x))
        u_max = max(u_max, (-Bx + sqx) / (2.0 * A * tan_x))
        y = float(np.dot(rel, up))
        q_uf = float(up @ Q @ fwd)
        q_uu = float(up @ Q @ up)
        By = -2.0 * (y * z - q_uf)
        Cy = y * y - q_uu
        sqy = math.sqrt(max(0.0, By * By - 4.0 * A * Cy))
        v_min = min(v_min, (-By - sqy) / (2.0 * A * tan_y))
        v_max = max(v_max, (-By + sqy) / (2.0 * A * tan_y))

    max_abs = float(max(abs(u_min), abs(u_max), abs(v_min), abs(v_max)))
    return True, float(u_min), float(u_max), float(v_min), float(v_max), max_abs


def _build_fixed_extremal_dirs() -> np.ndarray:
    dirs: list[list[float]] = []
    for dx in (-1.0, 0.0, 1.0):
        for dy in (-1.0, 0.0, 1.0):
            for dz in (-1.0, 0.0, 1.0):
                if dx == 0.0 and dy == 0.0 and dz == 0.0:
                    continue
                n = math.sqrt(dx * dx + dy * dy + dz * dz)
                dirs.append([dx / n, dy / n, dz / n])
    # 24 Fibonacci sphere directions
    golden = math.pi * (3.0 - math.sqrt(5.0))
    for i in range(24):
        y = 1.0 - (2.0 * i + 1.0) / 24.0
        rad = math.sqrt(max(0.0, 1.0 - y * y))
        th = golden * i
        dirs.append([math.cos(th) * rad, y, math.sin(th) * rad])
    return np.asarray(dirs, dtype=np.float64)


_EXTREMAL_DIRS_50 = _build_fixed_extremal_dirs()


def _subset_target_geometry(geom: ExactTargetGeometry, eye: np.ndarray) -> ExactTargetGeometry:
    """Extract an exact vertex subset (all actual vertices of ``geom.points``) + all analytic primitives."""
    if len(geom.points) <= 128:
        return ExactTargetGeometry(
            points=geom.points.copy(),
            spheres=geom.spheres,
            disks=geom.disks,
            ellipsoids=geom.ellipsoids,
        )
    rel = geom.points - eye[None, :]
    proj = rel @ _EXTREMAL_DIRS_50.T
    idxs = set(int(i) for i in np.argmax(proj, axis=0))
    idxs.add(int(np.argmin(np.sum(rel * rel, axis=1))))
    sel = geom.points[sorted(idxs)]
    return ExactTargetGeometry(
        points=np.ascontiguousarray(sel, dtype=np.float64),
        spheres=geom.spheres,
        disks=geom.disks,
        ellipsoids=geom.ellipsoids,
    )


def _target_geometry_centroid(geom: ExactTargetGeometry, fallback: np.ndarray) -> np.ndarray:
    chunks: list[np.ndarray] = []
    if len(geom.points) > 0:
        chunks.append(geom.points)
    if len(geom.spheres) > 0:
        chunks.append(geom.spheres[:, :3])
    if len(geom.disks) > 0:
        chunks.append(geom.disks[:, :3])
    for c, _, _ in geom.ellipsoids:
        chunks.append(c[None, :])
    if not chunks:
        return np.asarray(fallback, dtype=np.float64).copy()
    return np.mean(np.vstack(chunks), axis=0)


def _certify_global_infeasible(
    eye: np.ndarray,
    geom: ExactTargetGeometry,
    fovy_deg: float,
    aspect: float,
    margin: float,
    *,
    min_depth: float = 0.05,
) -> bool:
    """Fast 100%-sound global optical infeasibility certificate on ALL of S^2 (independent of neck/roll)."""
    if geom.is_empty():
        return False
    # 1) Unconditional near-plane certificate: max_{||v||=1} z_min(v) < min_depth
    if len(geom.points) > 0:
        if float(np.min(np.linalg.norm(geom.points - eye[None, :], axis=1))) < min_depth - 1e-9:
            return True
    if len(geom.spheres) > 0:
        sd = np.linalg.norm(geom.spheres[:, :3] - eye[None, :], axis=1) - geom.spheres[:, 3]
        if float(np.min(sd)) < min_depth - 1e-9:
            return True
    if len(geom.disks) > 0:
        if float(np.min(np.linalg.norm(geom.disks[:, :3] - eye[None, :], axis=1))) < min_depth - 1e-9:
            return True
    for c, _, r_min in geom.ellipsoids:
        if float(np.linalg.norm(c - eye)) - r_min < min_depth - 1e-9:
            return True

    # 2) Exact angular diameter certificate: two actual surface elements exceed 2 * frustum_corner_half_angle
    tan_y = math.tan(math.radians(fovy_deg) * 0.5)
    tan_x = tan_y * aspect
    max_diag_span = 2.0 * math.atan(margin * math.hypot(tan_x, tan_y))
    sub = _subset_target_geometry(geom, eye)
    dirs_list: list[np.ndarray] = []
    ang_r_list: list[float] = []
    if len(sub.points) > 0:
        rel = sub.points - eye[None, :]
        norms = np.linalg.norm(rel, axis=1)
        valid = norms > 1e-9
        if bool(np.any(valid)):
            dirs_list.append(rel[valid] / norms[valid, None])
            ang_r_list.extend([0.0] * int(np.sum(valid)))
    if len(sub.spheres) > 0:
        rel = sub.spheres[:, :3] - eye[None, :]
        norms = np.linalg.norm(rel, axis=1)
        rads = sub.spheres[:, 3]
        if bool(np.any(rads >= norms - 1e-9)):
            return True
        ang_s = np.arcsin(np.clip(rads / norms, 0.0, 1.0))
        if bool(np.any(2.0 * ang_s > max_diag_span + 1e-6)):
            return True
        dirs_list.append(rel / norms[:, None])
        ang_r_list.extend(float(x) for x in ang_s)
    if dirs_list:
        dirs = np.vstack(dirs_list)
        ang_r = np.asarray(ang_r_list, dtype=np.float64)
        dots = np.clip(dirs @ dirs.T, -1.0, 1.0)
        pair_ang = np.arccos(dots) + ang_r[:, None] + ang_r[None, :]
        if float(np.max(pair_ang)) > max_diag_span + 1e-6:
            return True
    return False


def _sample_body_geom_surface_points(
    m: mj.MjModel,
    d: mj.MjData,
    body_ids: Sequence[int],
    *,
    visual_only: bool = True,
) -> np.ndarray:
    """Return actual surface points for ``body_ids`` (compatibility wrapper over exact primitive collector)."""
    geom = _collect_exact_target_geometry(m, d, body_ids, visual_only=visual_only)
    chunks: list[np.ndarray] = []
    if len(geom.points) > 0:
        chunks.append(geom.points)
    if len(geom.spheres) > 0:
        for row in geom.spheres:
            c, r = row[:3], float(row[3])
            chunks.append(c[None, :] + r * _EXTREMAL_DIRS_50[:26])
    if len(geom.disks) > 0:
        for row in geom.disks:
            c, ax, r = row[:3], _unit(row[3:6]), float(row[6])
            ref = np.array([1.0, 0.0, 0.0]) if abs(float(ax[0])) < 0.9 else np.array([0.0, 1.0, 0.0])
            e1 = _unit(np.cross(ax, ref))
            e2 = _unit(np.cross(ax, e1))
            ang = np.linspace(0.0, 2.0 * math.pi, 12, endpoint=False)
            chunks.append(c[None, :] + r * (np.cos(ang)[:, None] * e1[None, :] + np.sin(ang)[:, None] * e2[None, :]))
    for c, _, _ in geom.ellipsoids:
        chunks.append(c[None, :])
    if not chunks:
        bset = sorted({int(bi) for bi in body_ids})
        return np.asarray([d.xpos[bi] for bi in bset], dtype=np.float64) if bset else np.zeros((0, 3), dtype=np.float64)
    return np.vstack(chunks)


def _min_body_geom_surface_dist(
    m: mj.MjModel,
    d: mj.MjData,
    body_ids: Sequence[int],
    cam_pos: np.ndarray,
) -> float | None:
    """Exact minimum surface distance from ``cam_pos`` to all visual geoms on ``body_ids``."""
    bset = {int(bi) for bi in body_ids}
    cands: list[tuple[float, int, np.ndarray]] = []
    for gi in range(m.ngeom):
        if int(m.geom_bodyid[gi]) not in bset or int(m.geom_group[gi]) > 2:
            continue
        if int(m.geom_type[gi]) == int(mj.mjtGeom.mjGEOM_PLANE):
            continue
        gpos = np.asarray(d.geom_xpos[gi], dtype=np.float64)
        lb = max(0.0, float(np.linalg.norm(cam_pos - gpos)) - max(0.0, float(m.geom_rbound[gi])))
        cands.append((lb, gi, gpos))
    if not cands:
        return None
    cands.sort(key=lambda item: item[0])
    best: float | None = None
    for lb, gi, gpos in cands:
        if best is not None and lb >= best:
            break
        sd = _geom_surface_dist_to_point(
            m,
            gpos,
            d.geom_xmat[gi].reshape(3, 3),
            gi,
            cam_pos,
        )
        if best is None or sd < best:
            best = sd
    return best


def _workspace_region_corners(
    ref_pt: np.ndarray,
    ref_fwd_xy: np.ndarray,
    *,
    half_lat_m: float = 0.16,
    half_fwd_m: float = 0.12,
    half_z_m: float = 0.05,
) -> np.ndarray:
    """Return 8 world corners of a robot-centric manipulation workspace region around ``ref_pt`` (zero-oracle)."""
    fwd = _horizontal_unit(ref_fwd_xy)
    left = _unit(np.cross(_WORLD_UP, fwd))
    pts = []
    for df in (-half_fwd_m, half_fwd_m):
        for dl in (-half_lat_m, half_lat_m):
            for dz in (-half_z_m, half_z_m):
                pts.append(ref_pt + df * fwd + dl * left + dz * _WORLD_UP)
    return np.asarray(pts, dtype=np.float64)


def _bbox_corners(lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    return np.array(
        [[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])],
        dtype=np.float64,
    )


@dataclass(frozen=True)
class GazeCameraConfig:
    """Configuration for ``GazeCameraController``."""

    mode: str = "gaze_damped"  # "gaze_damped" or "rigid"
    head_local_offset: tuple[float, float, float] = DEFAULT_HEAD_LOCAL_OFFSET
    use_model_sensor_extrinsics: bool = True
    fovy_deg: float = DEFAULT_HEAD_FOVY_DEG
    aspect: float = 4.0 / 3.0
    # Calibrated physical forehead camera downward mount tilt (decoupled from gaze delta)
    sensor_pitch_down_deg: float = DEFAULT_SENSOR_PITCH_DOWN_DEG
    max_gaze_pitch_delta_deg: float = 22.0
    # Optional explicit overrides (None -> inherit sensor_pitch_down_deg)
    rigid_pitch_down_deg: float | None = None
    nominal_pitch_down_deg: float | None = None
    nominal_ref_dist_m: float = 0.60
    # Forward-weighted wrist/hand bbox tracking (strictly robot proprioception)
    hand_blend_max: float = 0.65
    # Lateral blend damping along ref_left (1.0 = isotropic pull; <1.0 damps asymmetric single-arm yaw swing)
    hand_lateral_blend_scale: float = 0.35
    hand_reach_min_m: float = 0.02
    hand_reach_full_m: float = 0.32
    # Horizon-level roll stabilization in gaze_damped mode:
    # False (default) keeps camera up aligned with world +Z projected orthogonal to view_dir (0 deg horizon roll),
    # eliminating torso roll & spherical-holonomy table tilt; True preserves sensor mounting/torso roll.
    preserve_sensor_roll: bool = False
    # Optional legacy coordinate clamps (None = unclipped real 3D hand positions)
    hand_min_horiz_dist_m: float | None = None
    hand_z_drop_min_m: float | None = None
    hand_z_drop_max_m: float | None = None
    # Proximity threshold for hand intruding directly in front of the forehead lens
    near_hand_intrusion_m: float = 0.25
    # Framing margin in NDC to keep required hand extents + tabletop workspace inside safe core
    hand_framing_ndc_margin: float = 0.86
    # Maximum angular pull (deg) toward an infeasible minimax witness so stray peripheral hands never yank the tabletop off-center
    max_infeasible_framing_pull_deg: float = 6.0
    # Hard mechanical neck pan/tilt limits in torso_link local frame (deg)
    max_neck_yaw_deg: float = 55.0
    min_neck_pitch_deg: float = -75.0
    max_neck_pitch_deg: float = 25.0
    # World-frame elevation bounds (deg)
    min_world_pitch_deg: float = -80.0
    max_world_pitch_deg: float = 10.0
    # Temporal smoothing (frame-rate independent low-pass + angular slew limit)
    smooth_tau_s: float = 0.28
    ref_fwd_tau_s: float = 0.80
    max_ang_vel_deg_s: float = 120.0
    # Render-only near-head & near-chest surface hiding
    hide_near_dist_m: float = 0.22
    hide_near_surface_dist_m: float = 0.20
    head_hide_keywords: tuple[str, ...] = DEFAULT_HEAD_HIDE_KEYWORDS
    camera_distance_m: float = 0.02
    # When True, update() raises ValueError if simultaneous local + world gaze constraints are empty.
    fail_on_empty_constraints: bool = False

    def __post_init__(self) -> None:
        if self.mode not in ("gaze_damped", "rigid"):
            raise ValueError(f"Unsupported gaze mode {self.mode!r}; expected 'gaze_damped' or 'rigid'")
        scalar_floats: list[tuple[str, float]] = [
            ("fovy_deg", self.fovy_deg),
            ("aspect", self.aspect),
            ("sensor_pitch_down_deg", self.sensor_pitch_down_deg),
            ("max_gaze_pitch_delta_deg", self.max_gaze_pitch_delta_deg),
            ("nominal_ref_dist_m", self.nominal_ref_dist_m),
            ("hand_blend_max", self.hand_blend_max),
            ("hand_lateral_blend_scale", self.hand_lateral_blend_scale),
            ("hand_reach_min_m", self.hand_reach_min_m),
            ("hand_reach_full_m", self.hand_reach_full_m),
            ("near_hand_intrusion_m", self.near_hand_intrusion_m),
            ("hand_framing_ndc_margin", self.hand_framing_ndc_margin),
            ("max_infeasible_framing_pull_deg", self.max_infeasible_framing_pull_deg),
            ("max_neck_yaw_deg", self.max_neck_yaw_deg),
            ("min_neck_pitch_deg", self.min_neck_pitch_deg),
            ("max_neck_pitch_deg", self.max_neck_pitch_deg),
            ("min_world_pitch_deg", self.min_world_pitch_deg),
            ("max_world_pitch_deg", self.max_world_pitch_deg),
            ("smooth_tau_s", self.smooth_tau_s),
            ("ref_fwd_tau_s", self.ref_fwd_tau_s),
            ("max_ang_vel_deg_s", self.max_ang_vel_deg_s),
            ("hide_near_dist_m", self.hide_near_dist_m),
            ("hide_near_surface_dist_m", self.hide_near_surface_dist_m),
            ("camera_distance_m", self.camera_distance_m),
        ]
        if self.hand_min_horiz_dist_m is not None:
            scalar_floats.append(("hand_min_horiz_dist_m", self.hand_min_horiz_dist_m))
        if self.hand_z_drop_min_m is not None:
            scalar_floats.append(("hand_z_drop_min_m", self.hand_z_drop_min_m))
        if self.hand_z_drop_max_m is not None:
            scalar_floats.append(("hand_z_drop_max_m", self.hand_z_drop_max_m))
        if self.rigid_pitch_down_deg is not None:
            scalar_floats.append(("rigid_pitch_down_deg", self.rigid_pitch_down_deg))
        if self.nominal_pitch_down_deg is not None:
            scalar_floats.append(("nominal_pitch_down_deg", self.nominal_pitch_down_deg))
        for fname, fval in scalar_floats:
            if not math.isfinite(float(fval)):
                raise ValueError(f"{fname} must be finite, got {fval!r}")
        if not all(math.isfinite(float(x)) for x in self.head_local_offset) or len(self.head_local_offset) != 3:
            raise ValueError(f"head_local_offset must be 3 finite floats, got {self.head_local_offset!r}")
        if not (1.0 <= self.fovy_deg <= 170.0):
            raise ValueError("fovy_deg must be in [1, 170]")
        if self.aspect <= 0.0:
            raise ValueError("aspect must be > 0")
        if not (0.0 <= self.hand_blend_max <= 1.0):
            raise ValueError("hand_blend_max must be in [0, 1]")
        if not (0.0 <= self.hand_lateral_blend_scale <= 1.0):
            raise ValueError("hand_lateral_blend_scale must be in [0, 1]")
        if self.max_gaze_pitch_delta_deg < 0.0:
            raise ValueError("max_gaze_pitch_delta_deg must be >= 0")
        if self.max_infeasible_framing_pull_deg < 0.0:
            raise ValueError("max_infeasible_framing_pull_deg must be >= 0")
        if self.max_neck_yaw_deg <= 0.0 or self.max_neck_yaw_deg >= 120.0:
            raise ValueError("max_neck_yaw_deg must be in (0, 120)")
        if self.min_neck_pitch_deg >= self.max_neck_pitch_deg:
            raise ValueError("min_neck_pitch_deg must be < max_neck_pitch_deg")
        if self.min_world_pitch_deg >= self.max_world_pitch_deg:
            raise ValueError("min_world_pitch_deg must be < max_world_pitch_deg")
        if self.hand_reach_full_m <= self.hand_reach_min_m:
            raise ValueError("hand_reach_full_m must be > hand_reach_min_m")
        if self.smooth_tau_s < 0.0 or self.ref_fwd_tau_s < 0.0 or self.max_ang_vel_deg_s < 0.0:
            raise ValueError("smooth_tau_s, ref_fwd_tau_s, and max_ang_vel_deg_s must be >= 0")


class GazeCameraController:
    """Render-only egocentric head camera anchored to the robot's real forehead/sensor."""

    def __init__(
        self,
        m: mj.MjModel,
        config: GazeCameraConfig | None = None,
        *,
        torso_id: int | None = None,
        pelvis_id: int | None = None,
        hand_body_ids: Sequence[int] | None = None,
    ) -> None:
        self.model = m
        self.config = config if config is not None else GazeCameraConfig()
        self.robot_body_ids = discover_robot_body_ids(m)
        if not self.robot_body_ids:
            raise ValueError("Could not discover a validated articulated robot tree in MjModel")

        if torso_id is not None:
            self.torso_id = int(torso_id)
            if not (0 <= self.torso_id < m.nbody) or self.torso_id not in self.robot_body_ids:
                raise ValueError(
                    f"torso_id {self.torso_id} must belong to validated robot_body_ids (zero-oracle guard)"
                )
        else:
            self.torso_id = find_body_by_suffix(
                m, ("torso_link", "chest_link", "upper_body_link"), allowed_body_ids=self.robot_body_ids
            )
        if self.torso_id < 0:
            raise ValueError("Could not locate torso_link (or chest_link) body inside validated robot tree")

        if pelvis_id is not None:
            self.pelvis_id = int(pelvis_id)
            if self.pelvis_id >= m.nbody or self.pelvis_id < -1:
                raise ValueError(f"pelvis_id {self.pelvis_id} out of range [-1, {m.nbody})")
            if self.pelvis_id >= 0 and self.pelvis_id not in self.robot_body_ids:
                raise ValueError(
                    f"pelvis_id {self.pelvis_id} must belong to validated robot_body_ids (zero-oracle guard)"
                )
        else:
            self.pelvis_id = find_body_by_suffix(
                m, ("pelvis", "base_link", "base"), allowed_body_ids=self.robot_body_ids
            )

        if hand_body_ids is not None:
            validated_hands: list[int] = []
            for raw_b in hand_body_ids:
                bi = int(raw_b)
                if not (0 <= bi < m.nbody) or bi not in self.robot_body_ids:
                    raise ValueError(
                        f"hand_body_id {bi} must belong to validated robot_body_ids (zero-oracle guard)"
                    )
                validated_hands.append(bi)
            self.hand_body_ids = validated_hands
        else:
            self.hand_body_ids = discover_hand_body_ids(m, robot_body_ids=self.robot_body_ids)
        self.hand_extent_body_ids = discover_hand_extent_body_ids(
            m,
            robot_body_ids=self.robot_body_ids,
            hand_body_ids=self.hand_body_ids,
        )
        # Map each wrist/hand root body to its distal extent subtree (strictly within robot_body_ids)
        children = _body_children_map(m)
        self._hand_subtrees: dict[int, list[int]] = {}
        for hb in self.hand_body_ids:
            sub = sorted(bi for bi in _body_subtree(children, hb) if bi in self.robot_body_ids)
            self._hand_subtrees[hb] = sub if sub else [hb]

        self.head_geom_ids = collect_head_geom_ids(
            m,
            keywords=self.config.head_hide_keywords,
            robot_body_ids=self.robot_body_ids,
        )

        if self.config.use_model_sensor_extrinsics:
            self.sensor_mount = discover_head_sensor_mount(
                m,
                self.torso_id,
                self.robot_body_ids,
                fallback_offset=self.config.head_local_offset,
                fallback_pitch_down_deg=self.config.sensor_pitch_down_deg,
            )
            self._local_offset = np.asarray(self.sensor_mount.local_offset_in_torso, dtype=np.float64)
            self.sensor_pitch_down_deg = float(self.sensor_mount.sensor_pitch_down_deg)
            self.extrinsics_source = self.sensor_mount.source
        else:
            self.sensor_mount = HeadSensorMount(
                source="explicit_config_offset",
                obj_type="torso_fallback",
                obj_id=-1,
                body_id=int(self.torso_id),
                local_offset_in_torso=tuple(float(x) for x in self.config.head_local_offset),
                sensor_pitch_down_deg=float(self.config.sensor_pitch_down_deg),
            )
            self._local_offset = np.asarray(self.config.head_local_offset, dtype=np.float64)
            self.sensor_pitch_down_deg = float(self.config.sensor_pitch_down_deg)
            self.extrinsics_source = "explicit_config_offset"

        self.effective_rigid_pitch_down_deg = (
            float(self.config.rigid_pitch_down_deg)
            if self.config.rigid_pitch_down_deg is not None
            else self.sensor_pitch_down_deg
        )
        self.effective_nominal_pitch_down_deg = (
            float(self.config.nominal_pitch_down_deg)
            if self.config.nominal_pitch_down_deg is not None
            else self.sensor_pitch_down_deg
        )
        # Synchronize projection & rendered FOV with discovered robot camera when present
        self.effective_fovy_deg = (
            float(self.sensor_mount.camera_fovy_deg)
            if (
                self.config.use_model_sensor_extrinsics
                and self.sensor_mount.obj_type == "camera"
                and self.sensor_mount.camera_fovy_deg is not None
            )
            else float(self.config.fovy_deg)
        )

        self._dir_world: np.ndarray | None = None
        self._view_up_world: np.ndarray | None = None
        self._ref_fwd_xy: np.ndarray | None = None
        self._init_fwd_xy: np.ndarray | None = None
        self._last_time: float | None = None
        self._last_hidden_geoms: list[str] = []
        self._mesh_hull_cache: dict[int, np.ndarray] = {}

    def reset(self) -> None:
        """Clear filter state (call between episodes)."""
        self._dir_world = None
        self._view_up_world = None
        self._ref_fwd_xy = None
        self._init_fwd_xy = None
        self._last_time = None
        self._last_hidden_geoms = []

    def _effective_world_pitch_bounds(self) -> tuple[float, float]:
        """Intersect configured world elevation interval with physical ``[-pi/2, +pi/2]`` (preserving emptiness)."""
        w_lo = max(-0.5 * math.pi, math.radians(self.config.min_world_pitch_deg))
        w_hi = min(0.5 * math.pi, math.radians(self.config.max_world_pitch_deg))
        return w_lo, w_hi

    def _clamp_world_pitch(self, vdir: np.ndarray) -> tuple[np.ndarray, bool]:
        v = _unit(vdir)
        pitch = math.asin(float(np.clip(v[2], -1.0, 1.0)))
        lo, hi = self._effective_world_pitch_bounds()
        if lo > hi + 1e-12:
            # Empty effective world-pitch interval (entirely outside [-90, 90] deg)
            return v, True
        pitch_c = float(np.clip(pitch, lo, hi))
        if abs(pitch_c - pitch) < 1e-12:
            return v, False
        h = _horizontal_unit(v)
        return _unit(math.cos(pitch_c) * h + math.sin(pitch_c) * _WORLD_UP), True

    def _clamp_neck_limits(
        self,
        vdir_world: np.ndarray,
        R_torso: np.ndarray,
    ) -> tuple[np.ndarray, float, float, float, bool, bool, bool]:
        """Clamp ``vdir_world`` into decoupled sensor-mount delta + mechanical neck limits."""
        d_local = R_torso.T @ _unit(vdir_world)
        yaw = math.atan2(float(d_local[1]), float(d_local[0]))
        horiz = math.hypot(float(d_local[0]), float(d_local[1]))
        pitch = math.atan2(float(d_local[2]), horiz)

        yaw_lim = math.radians(self.config.max_neck_yaw_deg)
        p_mech_lo = max(-0.5 * math.pi, math.radians(self.config.min_neck_pitch_deg))
        p_mech_hi = min(0.5 * math.pi, math.radians(self.config.max_neck_pitch_deg))

        # Decoupled gaze pitch delta around the nominal/sensor mount pitch.
        base_pitch_deg = -self.effective_nominal_pitch_down_deg
        delta_lo = math.radians(base_pitch_deg - self.config.max_gaze_pitch_delta_deg)
        delta_hi = math.radians(base_pitch_deg + self.config.max_gaze_pitch_delta_deg)
        p_lo = max(-0.5 * math.pi, p_mech_lo, delta_lo)
        p_hi = min(0.5 * math.pi, p_mech_hi, delta_hi)
        yaw_c = float(np.clip(yaw, -yaw_lim, yaw_lim))
        clamped_yaw = abs(yaw_c - yaw) > 1e-9
        if p_lo > p_hi + 1e-12:
            # Empty intersection between mechanical neck pitch, gaze-delta, and physical [-90, 90] deg:
            # NEVER silently drop constraints; return a finite fallback while flagging BOTH clamps
            # so _is_dir_permitted / _clamp_simultaneous strictly reject it (is_permitted=False)!
            if p_mech_lo <= p_mech_hi:
                pitch_c = float(np.clip(pitch, p_mech_lo, p_mech_hi))
            else:
                pitch_c = float(np.clip(pitch, -0.5 * math.pi, 0.5 * math.pi))
            clamped_neck_pitch = True
            clamped_delta = True
        else:
            pitch_c = float(np.clip(pitch, p_lo, p_hi))
            clamped_neck_pitch = (pitch < p_mech_lo - 1e-9) or (pitch > p_mech_hi + 1e-9)
            clamped_delta = abs(pitch_c - pitch) > 1e-9 and not clamped_neck_pitch

        d_c_local = np.array(
            [
                math.cos(pitch_c) * math.cos(yaw_c),
                math.cos(pitch_c) * math.sin(yaw_c),
                math.sin(pitch_c),
            ],
            dtype=np.float64,
        )
        gaze_delta_deg = math.degrees(pitch_c) - (-self.sensor_pitch_down_deg)
        return (
            _unit(R_torso @ d_c_local),
            math.degrees(yaw_c),
            math.degrees(pitch_c),
            gaze_delta_deg,
            clamped_yaw,
            clamped_neck_pitch,
            clamped_delta,
        )

    def _compute_live_sensor_pose(
        self,
        d: mj.MjData,
        *,
        pitch_override_deg: float | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Resolve live ``(eye_world, sensor_fwd_world, sensor_up_world, R_ref_frame)`` from ``d``."""
        return resolve_head_sensor_pose(
            self.model,
            d,
            self.sensor_mount,
            self.torso_id,
            pitch_override_deg=pitch_override_deg,
        )

    def _compute_forehead_eye(self, d: mj.MjData) -> tuple[np.ndarray, np.ndarray]:
        eye, _, _, R_ref = self._compute_live_sensor_pose(d)
        return eye, R_ref

    def _compute_hand_target(
        self,
        d: mj.MjData,
        eye: np.ndarray,
        base_pos: np.ndarray,
        ref_fwd_xy: np.ndarray,
    ) -> tuple[np.ndarray | None, float, list[np.ndarray], list[np.ndarray]]:
        """Return ``(hand_target_world, blend_weight, active_wrist_pts, active_extent_pts)`` from robot hands only."""
        if not self.hand_body_ids or self.config.hand_blend_max <= 0.0:
            return None, 0.0, [], []

        cfg = self.config
        span = cfg.hand_reach_full_m - cfg.hand_reach_min_m
        weights: list[float] = []
        points: list[np.ndarray] = []
        active_wrist_pts: list[np.ndarray] = []
        active_extent_pts: list[np.ndarray] = []

        for bi in self.hand_body_ids:
            p = np.asarray(d.xpos[bi], dtype=np.float64)
            reach = float(np.dot((p - base_pos)[:2], ref_fwd_xy[:2]))
            w = float(np.clip((reach - cfg.hand_reach_min_m) / span, 0.0, 1.0))
            if w <= 0.0:
                continue
            rel_eye = p - eye
            eye_dist = float(np.linalg.norm(rel_eye))
            horiz = math.hypot(float(rel_eye[0]), float(rel_eye[1]))
            # Hands ahead of the forehead coronal plane are workspace-engaged.
            fwd_from_eye = float(np.dot(rel_eye[:2], ref_fwd_xy[:2]))
            intruding_near_eye = (eye_dist < cfg.near_hand_intrusion_m) or (
                horiz < 0.24 and float(rel_eye[2]) > -0.22
            )
            if fwd_from_eye > 0.02 and not intruding_near_eye:
                active_wrist_pts.append(p)
                for sub_bi in self._hand_subtrees.get(bi, [bi]):
                    active_extent_pts.append(np.asarray(d.xpos[sub_bi], dtype=np.float64))
            # Down-weight a raised palm hovering directly in front of the face (e.g. R4_01 end pose)
            # so it does not yank the camera upward off the tabletop workspace.
            if intruding_near_eye:
                w *= 0.25
            weights.append(w)
            points.append(p)

        w_sum = sum(weights)
        if w_sum <= 1e-9:
            return None, 0.0, active_wrist_pts, active_extent_pts

        weighted_mid = sum(w * p for w, p in zip(weights, points)) / w_sum
        if active_extent_pts:
            d_arr = np.asarray(active_extent_pts, dtype=np.float64)
            bbox_mid = 0.5 * (d_arr.min(axis=0) + d_arr.max(axis=0))
            raw_mid = 0.55 * weighted_mid + 0.45 * bbox_mid
        else:
            raw_mid = weighted_mid

        hand_pt = raw_mid.copy()
        # Only apply optional legacy coordinate clamps if explicitly configured by caller.
        if cfg.hand_min_horiz_dist_m is not None:
            delta_xy = np.array([hand_pt[0] - eye[0], hand_pt[1] - eye[1], 0.0], dtype=np.float64)
            fwd_comp = float(np.dot(delta_xy[:2], ref_fwd_xy[:2]))
            if fwd_comp < cfg.hand_min_horiz_dist_m:
                delta_xy[0] += (cfg.hand_min_horiz_dist_m - fwd_comp) * float(ref_fwd_xy[0])
                delta_xy[1] += (cfg.hand_min_horiz_dist_m - fwd_comp) * float(ref_fwd_xy[1])
                hand_pt[0] = eye[0] + delta_xy[0]
                hand_pt[1] = eye[1] + delta_xy[1]
        if cfg.hand_z_drop_min_m is not None or cfg.hand_z_drop_max_m is not None:
            z_lo = float(eye[2]) - float(cfg.hand_z_drop_max_m) if cfg.hand_z_drop_max_m is not None else -np.inf
            z_hi = float(eye[2]) - float(cfg.hand_z_drop_min_m) if cfg.hand_z_drop_min_m is not None else np.inf
            hand_pt[2] = float(np.clip(hand_pt[2], z_lo, z_hi))

        activity = min(1.0, max(weights))
        return hand_pt, float(cfg.hand_blend_max * activity), active_wrist_pts, active_extent_pts

    def _permitted_local_angle_bounds(self) -> tuple[float, float, float, float]:
        """Return ``(yaw_lo_rad, yaw_hi_rad, pitch_lo_rad, pitch_hi_rad)`` in ``R_ref`` frame.

        Intersects pitch limits with physical ``[-pi/2, +pi/2]`` and preserves true intersection
        semantics: if ``pitch_lo_rad > pitch_hi_rad``, the local pitch constraint set is explicitly EMPTY.
        """
        yaw_lim = math.radians(self.config.max_neck_yaw_deg)
        p_mech_lo = math.radians(self.config.min_neck_pitch_deg)
        p_mech_hi = math.radians(self.config.max_neck_pitch_deg)
        base_pitch_deg = -self.effective_nominal_pitch_down_deg
        delta_lo = math.radians(base_pitch_deg - self.config.max_gaze_pitch_delta_deg)
        delta_hi = math.radians(base_pitch_deg + self.config.max_gaze_pitch_delta_deg)
        p_lo = max(-0.5 * math.pi, p_mech_lo, delta_lo)
        p_hi = min(0.5 * math.pi, p_mech_hi, delta_hi)
        return -yaw_lim, yaw_lim, p_lo, p_hi

    def _select_minimal_pull_direction(
        self,
        d_des: np.ndarray,
        opt_dir: np.ndarray,
        opt_ext: float,
        eye: np.ndarray,
        req_geom: ExactTargetGeometry,
        R_ref: np.ndarray,
        sensor_fwd: np.ndarray,
        sensor_up: np.ndarray,
    ) -> np.ndarray:
        """Select a small-angular-displacement permitted direction from ``d_des`` toward feasible ``opt_dir``.

        Does NOT assume monotonicity of ``permitted(d) and ext(d) <= target_m`` along a geodesic:
        scans both the great-circle path and the local ``(yaw, pitch)`` chord in ``R_ref`` (which
        preserves constant local pitch bounds), picks the earliest feasible grid point on each path,
        refines locally in ``[t_prev, t_hit]``, and returns the verified candidate with minimum angular
        displacement from ``d_des`` (always falling back safely to verified ``opt_dir``).
        """
        cfg = self.config
        margin = float(cfg.hand_framing_ndc_margin)
        target_m = min(margin, max(float(opt_ext), margin - 0.05))
        d0 = _unit(d_des)
        d1 = _unit(opt_dir)

        def _check_cand(cand: np.ndarray) -> bool:
            if not self._is_dir_permitted(cand, R_ref, tol_rad=1e-4):
                return False
            cand_up = self._compute_view_up(cand, sensor_fwd, sensor_up)
            ok_c, _, _, _, _, ext_c = _project_target_geometry_ndc(
                eye,
                cand,
                self.effective_fovy_deg,
                cfg.aspect,
                req_geom,
                min_depth=0.05,
                view_up=cand_up,
            )
            return bool(ok_c and ext_c <= target_m)

        best_d = d1
        best_dot = float(np.clip(np.dot(d0, d1), -1.0, 1.0))

        loc0 = R_ref.T @ d0
        loc1 = R_ref.T @ d1
        y0 = math.atan2(float(loc0[1]), float(loc0[0]))
        p0 = math.atan2(float(loc0[2]), math.hypot(float(loc0[0]), float(loc0[1])))
        y1 = math.atan2(float(loc1[1]), float(loc1[0]))
        p1 = math.atan2(float(loc1[2]), math.hypot(float(loc1[0]), float(loc1[1])))
        dy = (y1 - y0 + math.pi) % (2.0 * math.pi) - math.pi

        def _path_geodesic(t: float) -> np.ndarray:
            return _slerp_unit(d0, d1, t)

        def _path_local_yp(t: float) -> np.ndarray:
            yt = y0 + t * dy
            pt = p0 + t * (p1 - p0)
            dl = np.array(
                [math.cos(pt) * math.cos(yt), math.cos(pt) * math.sin(yt), math.sin(pt)],
                dtype=np.float64,
            )
            return _unit(R_ref @ dl)

        n_steps = 16
        for path_fn in (_path_geodesic, _path_local_yp):
            hit_k = n_steps
            local_best = d1
            for k in range(1, n_steps):
                cand = path_fn(k / n_steps)
                if _check_cand(cand):
                    hit_k = k
                    local_best = cand
                    break
            lo_t = (hit_k - 1) / n_steps
            hi_t = hit_k / n_steps
            for _ in range(4):
                mid_t = 0.5 * (lo_t + hi_t)
                cand_m = path_fn(mid_t)
                if _check_cand(cand_m):
                    local_best = cand_m
                    hi_t = mid_t
                else:
                    lo_t = mid_t
            dot_b = float(np.clip(np.dot(d0, local_best), -1.0, 1.0))
            if dot_b > best_dot:
                best_dot = dot_b
                best_d = local_best
        return best_d

    def _compute_view_up(
        self,
        view_dir: np.ndarray,
        sensor_fwd: np.ndarray,
        sensor_up: np.ndarray,
    ) -> np.ndarray:
        """Compute camera up vector for ``view_dir`` under the active roll policy."""
        if self.config.mode == "rigid" or self.config.preserve_sensor_roll:
            return _unit(_rotate_vec_align(sensor_up, sensor_fwd, view_dir))
        return dir_to_xyaxes(view_dir)[1]

    def _is_dir_permitted(
        self,
        vdir: np.ndarray,
        R_ref: np.ndarray,
        *,
        tol_rad: float = 1e-4,
    ) -> bool:
        """Return True iff ``vdir`` simultaneously satisfies local (yaw, pitch, gaze-delta) AND world-pitch limits."""
        v = _unit(vdir)
        w_lo, w_hi = self._effective_world_pitch_bounds()
        yaw_lo, yaw_hi, p_lo, p_hi = self._permitted_local_angle_bounds()
        if w_lo > w_hi + 1e-12 or yaw_lo > yaw_hi + 1e-12 or p_lo > p_hi + 1e-12:
            return False
        wp = math.asin(float(np.clip(v[2], -1.0, 1.0)))
        if wp < w_lo - tol_rad or wp > w_hi + tol_rad:
            return False
        d_loc = R_ref.T @ v
        yaw = math.atan2(float(d_loc[1]), float(d_loc[0]))
        pitch = math.atan2(float(d_loc[2]), math.hypot(float(d_loc[0]), float(d_loc[1])))
        if yaw < yaw_lo - tol_rad or yaw > yaw_hi + tol_rad:
            return False
        if pitch < p_lo - tol_rad or pitch > p_hi + tol_rad:
            return False
        return True

    def _feasible_pitch_intervals_for_yaw(
        self,
        yaw_r: float,
        R_ref: np.ndarray,
    ) -> list[tuple[float, float]]:
        """Closed-form pitch intervals in ``[p_lo, p_hi]`` simultaneously satisfying world pitch at ``yaw_r``."""
        _, _, p_lo, p_hi = self._permitted_local_angle_bounds()
        w_lo, w_hi = self._effective_world_pitch_bounds()
        if p_lo > p_hi + 1e-12 or w_lo > w_hi + 1e-12:
            return []
        s_lo = math.sin(w_lo)
        s_hi = math.sin(w_hi)
        a = float(R_ref[2, 0]) * math.cos(yaw_r) + float(R_ref[2, 1]) * math.sin(yaw_r)
        b = float(R_ref[2, 2])
        amp = math.hypot(a, b)
        if amp < 1e-12:
            return [(p_lo, p_hi)] if (s_lo - 1e-12 <= 0.0 <= s_hi + 1e-12) else []
        c_lo = s_lo / amp
        c_hi = s_hi / amp
        if c_lo > 1.0 + 1e-12 or c_hi < -1.0 - 1e-12:
            return []
        u_lo = math.asin(float(np.clip(c_lo, -1.0, 1.0)))
        u_hi = math.asin(float(np.clip(c_hi, -1.0, 1.0)))
        phi = math.atan2(a, b)
        out: list[tuple[float, float]] = []
        for k in (-2, -1, 0, 1, 2):
            base = 2.0 * math.pi * k
            for seg_lo, seg_hi in (
                (base + u_lo - phi, base + u_hi - phi),
                (base + math.pi - u_hi - phi, base + math.pi - u_lo - phi),
            ):
                lo = max(p_lo, seg_lo)
                hi = min(p_hi, seg_hi)
                if lo <= hi + 1e-12:
                    out.append((lo, min(p_hi, max(lo, hi))))
        return out

    def _exact_simultaneous_feasibility_witness(
        self,
        R_ref: np.ndarray,
    ) -> tuple[bool, tuple[float, float] | None, list[float]]:
        """Exact closed-form continuous feasibility check over ``[yaw_lo, yaw_hi] x [p_lo, p_hi]`` & world pitch.

        Uses ``v_z(yaw, pitch) = cos(pitch) * r_xy * cos(yaw - psi) + sin(pitch) * b``:
        - Exact extrema over ``yaw in [yaw_lo, yaw_hi]`` occur strictly at ``Y_crit = {yaw_lo, yaw_hi} U {psi + k*pi}``.
        - Exact global ``[z_min_B, z_max_B]`` over the entire continuous rectangle is computed analytically.
        - Returns ``(is_nonempty, exact_witness_yp_or_None, critical_yaws)`` with ZERO sampling gaps:
          ``is_nonempty == False`` is a 100% analytical proof that NO ``(yaw, pitch)`` in the continuous box
          satisfies world-pitch bounds; ``is_nonempty == True`` always returns a verified feasible witness.
        """
        yaw_lo, yaw_hi, p_lo, p_hi = self._permitted_local_angle_bounds()
        w_lo, w_hi = self._effective_world_pitch_bounds()
        if yaw_lo > yaw_hi + 1e-12 or p_lo > p_hi + 1e-12 or w_lo > w_hi + 1e-12:
            return False, None, []

        s_lo = math.sin(w_lo)
        s_hi = math.sin(w_hi)
        r20 = float(R_ref[2, 0])
        r21 = float(R_ref[2, 1])
        b = float(R_ref[2, 2])
        r_xy = math.hypot(r20, r21)
        psi = math.atan2(r21, r20) if r_xy > 1e-12 else 0.0

        # Exact critical yaw points of a(yaw) = r_xy * cos(yaw - psi) on [yaw_lo, yaw_hi]
        y_crit: list[float] = [yaw_lo, yaw_hi]
        if r_xy > 1e-12:
            for k in range(-3, 4):
                yc = psi + k * math.pi
                if yaw_lo - 1e-12 <= yc <= yaw_hi + 1e-12:
                    y_crit.append(float(np.clip(yc, yaw_lo, yaw_hi)))

        def _a_of_y(yr: float) -> float:
            return r20 * math.cos(yr) + r21 * math.sin(yr)

        def _vz_of_yp(yr: float, pr: float) -> float:
            return _a_of_y(yr) * math.cos(pr) + b * math.sin(pr)

        y_min = min(y_crit, key=_a_of_y)
        y_max = max(y_crit, key=_a_of_y)

        def _pitch_extrema(yr: float) -> tuple[tuple[float, float], tuple[float, float]]:
            a = _a_of_y(yr)
            amp = math.hypot(a, b)
            cand_p: list[float] = [p_lo, p_hi]
            if amp > 1e-12:
                phi = math.atan2(a, b)
                for k in range(-3, 4):
                    pc = (0.5 * math.pi + k * math.pi) - phi
                    if p_lo - 1e-12 <= pc <= p_hi + 1e-12:
                        cand_p.append(float(np.clip(pc, p_lo, p_hi)))
            vals = [(p, _vz_of_yp(yr, p)) for p in cand_p]
            return min(vals, key=lambda kv: kv[1]), max(vals, key=lambda kv: kv[1])

        (p_min, z_min_b), _ = _pitch_extrema(y_min)
        _, (p_max, z_max_b) = _pitch_extrema(y_max)

        # Exact continuous IFF emptiness test on B = [yaw_lo, yaw_hi] x [p_lo, p_hi]
        if z_max_b < s_lo - 1e-12 or z_min_b > s_hi + 1e-12:
            return False, None, y_crit

        # Construct guaranteed exact witness in B!
        if s_lo - 1e-12 <= z_min_b <= s_hi + 1e-12:
            return True, (y_min, p_min), y_crit
        if s_lo - 1e-12 <= z_max_b <= s_hi + 1e-12:
            return True, (y_max, p_max), y_crit

        # Otherwise z_min_b < s_lo <= s_hi < z_max_b: check closed-form pitch intervals at y_max / y_min first
        for yc in (y_max, y_min):
            segs = self._feasible_pitch_intervals_for_yaw(yc, R_ref)
            if segs:
                return True, (yc, 0.5 * (segs[0][0] + segs[0][1])), y_crit

        # Subcase 3a: exact closed-form yaw solution along p = p_min where v_z(y_min, p_min) < s_lo <= v_z(y_max, p_min)
        z_mid = _vz_of_yp(y_max, p_min)
        denom = r_xy * math.cos(p_min)
        if z_mid >= s_lo - 1e-12 and denom > 1e-12:
            z_t = min(s_hi, max(s_lo, 0.5 * (s_lo + min(s_hi, z_mid))))
            c_val = float(np.clip((z_t - b * math.sin(p_min)) / denom, -1.0, 1.0))
            ang = math.acos(c_val)
            for sgn in (1.0, -1.0):
                for k in (-2, -1, 0, 1, 2):
                    ys = psi + sgn * ang + 2.0 * math.pi * k
                    if yaw_lo - 1e-9 <= ys <= yaw_hi + 1e-9:
                        ys_c = float(np.clip(ys, yaw_lo, yaw_hi))
                        if s_lo - 1e-9 <= _vz_of_yp(ys_c, p_min) <= s_hi + 1e-9:
                            return True, (ys_c, p_min), y_crit

        # Fallback symmetric check along p = p_max (handles numerical boundary ties)
        denom2 = r_xy * math.cos(p_max)
        if denom2 > 1e-12:
            z_t = 0.5 * (s_lo + s_hi)
            c_val = float(np.clip((z_t - b * math.sin(p_max)) / denom2, -1.0, 1.0))
            ang = math.acos(c_val)
            for sgn in (1.0, -1.0):
                for k in (-2, -1, 0, 1, 2):
                    ys = psi + sgn * ang + 2.0 * math.pi * k
                    if yaw_lo - 1e-9 <= ys <= yaw_hi + 1e-9:
                        ys_c = float(np.clip(ys, yaw_lo, yaw_hi))
                        if s_lo - 1e-9 <= _vz_of_yp(ys_c, p_max) <= s_hi + 1e-9:
                            return True, (ys_c, p_max), y_crit

        # Guaranteed unreachable under exact arithmetic; fail closed conservatively if degenerate
        return False, None, y_crit

    def _clamp_simultaneous(
        self,
        vdir_world: np.ndarray,
        R_ref: np.ndarray,
    ) -> tuple[np.ndarray, float, float, float, bool, bool, bool, bool, bool]:
        """Project ``vdir_world`` onto simultaneous (local neck/delta AND world-pitch) feasible set.

        Returns ``(v_out, yaw_deg, pitch_deg, gaze_delta_deg, clamped_world, clamped_yaw,
        clamped_neck_pitch, clamped_delta, is_permitted)``.
        Uses exact closed-form continuous feasibility (``_exact_simultaneous_feasibility_witness``) so
        narrow feasible intervals between grid samples are NEVER missed and ``is_permitted=False`` is
        returned ONLY when the continuous simultaneous constraint set is analytically empty.
        """
        v0 = _unit(vdir_world)
        v_w, cw1 = self._clamp_world_pitch(v0)
        v_c, yaw_d, pitch_d, delta_d, cy, cnp, cd = self._clamp_neck_limits(v_w, R_ref)
        if self._is_dir_permitted(v_c, R_ref, tol_rad=1e-5):
            return v_c, yaw_d, pitch_d, delta_d, cw1, cy, cnp, cd, True

        # Exact closed-form continuous feasibility check + witness + critical-yaw projection
        has_feas, exact_wit, y_crit = self._exact_simultaneous_feasibility_witness(R_ref)
        if not has_feas:
            return v_c, yaw_d, pitch_d, delta_d, True, cy, True, True, False

        yaw_lo, yaw_hi, p_lo, p_hi = self._permitted_local_angle_bounds()
        d_loc0 = R_ref.T @ v0
        raw_yaw = math.atan2(float(d_loc0[1]), float(d_loc0[0]))
        raw_pitch = math.atan2(float(d_loc0[2]), math.hypot(float(d_loc0[0]), float(d_loc0[1])))
        cand_yaws = (
            [float(np.clip(raw_yaw, yaw_lo, yaw_hi))]
            + list(y_crit)
            + ([exact_wit[0]] if exact_wit is not None else [])
            + list(np.linspace(yaw_lo, yaw_hi, 33))
        )
        best_dot = -2.0
        best_yp: tuple[float, float] | None = None
        for yr in cand_yaws:
            segs = self._feasible_pitch_intervals_for_yaw(float(yr), R_ref)
            for s_lo, s_hi in segs:
                pr = float(np.clip(raw_pitch, s_lo, s_hi))
                dl = np.array(
                    [math.cos(pr) * math.cos(yr), math.cos(pr) * math.sin(yr), math.sin(pr)],
                    dtype=np.float64,
                )
                vw = _unit(R_ref @ dl)
                dot = float(np.dot(vw, v0))
                if dot > best_dot:
                    best_dot = dot
                    best_yp = (float(yr), pr)
        if best_yp is None and exact_wit is not None:
            best_yp = exact_wit
        if best_yp is not None:
            yr, pr = best_yp
            dl = np.array(
                [math.cos(pr) * math.cos(yr), math.cos(pr) * math.sin(yr), math.sin(pr)],
                dtype=np.float64,
            )
            v_best = _unit(R_ref @ dl)
            p_mech_lo = math.radians(self.config.min_neck_pitch_deg)
            p_mech_hi = math.radians(self.config.max_neck_pitch_deg)
            cy_f = abs(yr - raw_yaw) > 1e-6
            cnp_f = (raw_pitch < p_mech_lo - 1e-6) or (raw_pitch > p_mech_hi + 1e-6)
            cd_f = abs(pr - raw_pitch) > 1e-6 and not cnp_f
            gd_deg = math.degrees(pr) - (-self.sensor_pitch_down_deg)
            return v_best, math.degrees(yr), math.degrees(pr), gd_deg, True, cy_f, cnp_f, cd_f, True
        return v_c, yaw_d, pitch_d, delta_d, True, cy, cnp, cd, False

    def _certify_cell_infeasible(
        self,
        eye: np.ndarray,
        v_c: np.ndarray,
        u_c: np.ndarray,
        delta_dir: float,
        sensor_fwd: np.ndarray,
        w_lo: float,
        w_hi: float,
        margin: float,
        sub_geom: ExactTargetGeometry,
        full_geom: ExactTargetGeometry,
        *,
        min_depth: float = 0.05,
        check_full_points: bool = False,
    ) -> tuple[bool, np.ndarray | None]:
        """100%-sound certificate that NO ``(yaw, pitch)`` in the cell can simultaneously fit ``full_geom`` & world pitch.

        Uses exact Lie-algebra SO(3) bounds matched to ``_compute_view_up``:
        - ``theta_B = delta_dir / cos(r_max / 2)`` when preserving parallel-transported sensor roll;
        - ``theta_B = delta_dir / cos(|el_c| + delta_dir)`` under horizon-level roll stabilization.
        Returns ``(certified_pruned, optional_new_cutting_vertex_from_full_geom)``.
        """
        chord_z = 2.0 * math.sin(0.5 * min(math.pi, delta_dir))
        if float(v_c[2]) + chord_z < math.sin(w_lo) - 1e-9 or float(v_c[2]) - chord_z > math.sin(w_hi) + 1e-9:
            return True, None

        if self.config.mode == "rigid" or self.config.preserve_sensor_roll:
            ang_s = math.acos(float(np.clip(np.dot(sensor_fwd, v_c), -1.0, 1.0)))
            r_max = ang_s + delta_dir
            if r_max >= math.pi - 0.08:
                return False, None
            theta_b = delta_dir / math.cos(0.5 * r_max)
        else:
            el_c = abs(math.asin(float(np.clip(v_c[2], -1.0, 1.0))))
            el_max_abs = el_c + delta_dir
            if el_max_abs >= 0.5 * math.pi - 0.08:
                return False, None
            theta_b = delta_dir / math.cos(el_max_abs)
        if theta_b >= math.pi - 1e-6:
            return False, None
        chord = 2.0 * math.sin(0.5 * theta_b)

        fovy = self.effective_fovy_deg
        tan_y = math.tan(math.radians(fovy) * 0.5)
        tan_x = tan_y * float(self.config.aspect)
        right, up = _camera_right_up(v_c, view_up=u_c)
        mx = margin * tan_x
        my = margin * tan_y
        inv_x = 1.0 / math.hypot(1.0, mx)
        inv_y = 1.0 / math.hypot(1.0, my)
        normals = np.array(
            [
                (right - mx * v_c) * inv_x,
                (-right - mx * v_c) * inv_x,
                (up - my * v_c) * inv_y,
                (-up - my * v_c) * inv_y,
            ],
            dtype=np.float64,
        )

        def _check_points(pts: np.ndarray) -> tuple[bool, np.ndarray | None]:
            if len(pts) == 0:
                return False, None
            rel = pts - eye[None, :]
            norms = np.linalg.norm(rel, axis=1)
            ub_z = rel @ v_c + norms * chord_z
            if bool(np.any(ub_z < min_depth - 1e-9)):
                return True, pts[int(np.argmin(ub_z))]
            lb = rel @ normals.T - norms[:, None] * chord
            mx_v = float(np.max(lb))
            if mx_v > 1e-9:
                idx = int(np.argmax(lb)) // 4
                return True, pts[idx]
            return False, None

        pruned, _ = _check_points(sub_geom.points)
        if pruned:
            return True, None

        if len(sub_geom.spheres) > 0:
            rel = sub_geom.spheres[:, :3] - eye[None, :]
            rad = sub_geom.spheres[:, 3]
            norms = np.linalg.norm(rel, axis=1)
            if bool(np.any(rel @ v_c - rad + norms * chord_z < min_depth - 1e-9)):
                return True, None
            if bool(np.any(rel @ normals.T + rad[:, None] - norms[:, None] * chord > 1e-9)):
                return True, None

        if len(sub_geom.disks) > 0:
            rel = sub_geom.disks[:, :3] - eye[None, :]
            ax = sub_geom.disks[:, 3:6]
            rad = sub_geom.disks[:, 6]
            norms = np.linalg.norm(rel, axis=1)
            az_ub = np.minimum(1.0, np.abs(ax @ v_c) + chord_z)
            ub_z = rel @ v_c + norms * chord_z - rad * np.sqrt(np.maximum(0.0, 1.0 - az_ub * az_ub))
            if bool(np.any(ub_z < min_depth - 1e-9)):
                return True, None
            an_ub = np.minimum(1.0, np.abs(ax @ normals.T) + chord)
            lb = (
                rel @ normals.T
                - norms[:, None] * chord
                + rad[:, None] * np.sqrt(np.maximum(0.0, 1.0 - an_ub * an_ub))
            )
            if bool(np.any(lb > 1e-9)):
                return True, None

        for c, _, r_min in sub_geom.ellipsoids:
            rel = c - eye
            nr = float(np.linalg.norm(rel))
            if float(np.dot(rel, v_c)) - r_min + nr * chord_z < min_depth - 1e-9:
                return True, None
            if float(np.max(normals @ rel)) + r_min - nr * chord > 1e-9:
                return True, None

        if check_full_points and len(full_geom.points) > len(sub_geom.points):
            pruned_f, cut_pt = _check_points(full_geom.points)
            if pruned_f:
                return True, cut_pt
        return False, None

    def _solve_rectangular_frustum_framing(
        self,
        eye: np.ndarray,
        geom: ExactTargetGeometry,
        R_ref: np.ndarray,
        sensor_fwd: np.ndarray,
        sensor_up: np.ndarray,
        *,
        init_dir: np.ndarray | None = None,
        certify_infeasibility: bool = True,
        max_bnb_nodes: int = 400,
    ) -> tuple[bool, bool, np.ndarray, np.ndarray, float]:
        """Exact analytic minimax solver + certified 2D branch-and-bound over simultaneous permitted bounds.

        Returns ``(feasible_within_margin, certified_infeasible, best_dir_world, best_up_world, min_ndc_extent)``.
        - ``feasible_within_margin=True`` ONLY when an explicitly constructed witness passes BOTH
          ``_is_dir_permitted`` (simultaneous local + world limits) AND exact full-geometry projection ``<= margin``.
        - ``certified_infeasible=True`` ONLY when mathematically certified (fast global S^2 certificate OR
          complete 2D branch-and-bound pruning of ``[yaw_lo, yaw_hi] x [p_lo, p_hi]`` with zero unpruned cells).
        """
        cfg = self.config
        margin = float(cfg.hand_framing_ndc_margin)
        fovy = self.effective_fovy_deg
        aspect = float(cfg.aspect)
        tan_y = math.tan(math.radians(fovy) * 0.5)
        tan_x = tan_y * aspect
        yaw_lo, yaw_hi, p_lo, p_hi = self._permitted_local_angle_bounds()
        w_lo, w_hi = self._effective_world_pitch_bounds()

        # Exact continuous simultaneous constraint-set emptiness check (zero sampling gaps!)
        has_sim_feas, exact_wit_yp, _ = self._exact_simultaneous_feasibility_witness(R_ref)
        if not has_sim_feas:
            d0 = _unit(sensor_fwd if init_dir is None else init_dir)
            u0 = self._compute_view_up(d0, sensor_fwd, sensor_up)
            return False, True, d0, u0, float("inf")

        if geom.is_empty():
            d0 = _unit(sensor_fwd if init_dir is None else init_dir)
            vc, _, _, _, _, _, _, _, perm = self._clamp_simultaneous(d0, R_ref)
            if not perm and exact_wit_yp is not None:
                yr_w, pr_w = exact_wit_yp
                vc = _unit(
                    R_ref
                    @ np.array(
                        [math.cos(pr_w) * math.cos(yr_w), math.cos(pr_w) * math.sin(yr_w), math.sin(pr_w)],
                        dtype=np.float64,
                    )
                )
                perm = self._is_dir_permitted(vc, R_ref, tol_rad=1e-4)
            u0 = self._compute_view_up(vc, sensor_fwd, sensor_up)
            return perm, (not perm), vc, u0, (0.0 if perm else float("inf"))

        sub_geom = _subset_target_geometry(geom, eye)
        has_extra_pts = len(geom.points) > len(sub_geom.points)

        def _dir_from_yp(yaw_r: float, pitch_r: float) -> np.ndarray:
            d_loc = np.array(
                [math.cos(pitch_r) * math.cos(yaw_r), math.cos(pitch_r) * math.sin(yaw_r), math.sin(pitch_r)],
                dtype=np.float64,
            )
            return _unit(R_ref @ d_loc)

        def _yp_from_dir(vdir: np.ndarray) -> tuple[float, float]:
            dl = R_ref.T @ _unit(vdir)
            return (
                math.atan2(float(dl[1]), float(dl[0])),
                math.atan2(float(dl[2]), math.hypot(float(dl[0]), float(dl[1]))),
            )

        def _append_cutting_point(pt: np.ndarray) -> None:
            nonlocal sub_geom
            if len(sub_geom.points) == 0:
                sub_geom = ExactTargetGeometry(
                    points=pt.reshape(1, 3).copy(),
                    spheres=sub_geom.spheres,
                    disks=sub_geom.disks,
                    ellipsoids=sub_geom.ellipsoids,
                )
                return
            if float(np.min(np.linalg.norm(sub_geom.points - pt[None, :], axis=1))) > 1e-7:
                sub_geom = ExactTargetGeometry(
                    points=np.vstack([sub_geom.points, pt.reshape(1, 3)]),
                    spheres=sub_geom.spheres,
                    disks=sub_geom.disks,
                    ellipsoids=sub_geom.ellipsoids,
                )

        def _eval_dir(
            vdir: np.ndarray,
            *,
            verify_full: bool = False,
            defer_full: bool = False,
        ) -> tuple[float, np.ndarray, np.ndarray, bool, tuple[float, float, float, float]]:
            vc, _, _, _, _, _, _, _, perm = self._clamp_simultaneous(vdir, R_ref)
            vu = self._compute_view_up(vc, sensor_fwd, sensor_up)
            if not perm or not self._is_dir_permitted(vc, R_ref, tol_rad=1e-4):
                return float("inf"), vc, vu, False, (-float("inf"), float("inf"), -float("inf"), float("inf"))
            ok_s, u0, u1, v0, v1, ext = _project_target_geometry_ndc(
                eye, vc, fovy, aspect, sub_geom, min_depth=0.05, view_up=vu
            )
            if not ok_s:
                return float("inf"), vc, vu, False, (-float("inf"), float("inf"), -float("inf"), float("inf"))
            if has_extra_pts and (verify_full or (not defer_full and ext <= margin + 1e-9)):
                ok_f, fu0, fu1, fv0, fv1, ext_f = _project_target_geometry_ndc(
                    eye, vc, fovy, aspect, geom, min_depth=0.05, view_up=vu
                )
                if not ok_f or ext_f > ext + 1e-7:
                    # Cutting plane: add violating actual mesh vertices into sub_geom
                    u_all, v_all, ok_all = _project_points_ndc(
                        eye, vc, fovy, aspect, geom.points, min_depth=0.05, view_up=vu
                    )
                    if not bool(np.all(ok_all)):
                        bad_idx = int(np.argmin((geom.points - eye[None, :]) @ vc))
                        _append_cutting_point(geom.points[bad_idx])
                    else:
                        _append_cutting_point(geom.points[int(np.argmax(np.abs(u_all)))])
                        _append_cutting_point(geom.points[int(np.argmax(np.abs(v_all)))])
                if not ok_f:
                    return float("inf"), vc, vu, False, (-float("inf"), float("inf"), -float("inf"), float("inf"))
                return ext_f, vc, vu, (ext_f <= margin + 1e-9), (fu0, fu1, fv0, fv1)
            return ext, vc, vu, (ext <= margin + 1e-9), (u0, u1, v0, v1)

        best_ext = float("inf")
        best_dir = _unit(sensor_fwd if init_dir is None else init_dir)
        best_up = self._compute_view_up(best_dir, sensor_fwd, sensor_up)
        best_ok = False

        # 1) Fast exact NDC minimax centering iterations from seeds (exact analytic bounds;
        #    evaluate sub_geom inside loop and verify full_geom once on best candidate -> 15x faster, 100% exact!)
        seeds: list[np.ndarray] = [sensor_fwd]
        if init_dir is not None:
            seeds.insert(0, _unit(init_dir))
        centroid = _target_geometry_centroid(sub_geom, eye + sensor_fwd)
        seeds.append(_unit(centroid - eye, fallback=sensor_fwd))

        for sd in seeds:
            cur = sd
            for _ in range(5):
                ext, vc, vu, ok, (u0, u1, v0, v1) = _eval_dir(cur, defer_full=True)
                if ext < best_ext:
                    best_ext, best_dir, best_up, best_ok = ext, vc, vu, ok
                if not math.isfinite(ext):
                    break
                right, up = _camera_right_up(vc, view_up=vu)
                u_mid = 0.5 * (u0 + u1)
                v_mid = 0.5 * (v0 + v1)
                if abs(u_mid) < 1e-3 and abs(v_mid) < 1e-3:
                    break
                cur = _unit(vc + (u_mid * tan_x) * right + (v_mid * tan_y) * up)

        # Verify best seed candidate against full_geom before declaring feasible!
        if best_ok and has_extra_pts:
            ext_f, vc_f, vu_f, ok_f, _ = _eval_dir(best_dir, verify_full=True)
            best_ext, best_dir, best_up, best_ok = ext_f, vc_f, vu_f, ok_f

        # 2) If not yet feasible within margin, sweep 7x7 grid + ALWAYS refine around the best candidate
        if not best_ok:
            yaws = np.linspace(yaw_lo, yaw_hi, 7)
            pitches = np.linspace(p_lo, p_hi, 7)
            for yr in yaws:
                for pr in pitches:
                    ext, vc, vu, ok, _ = _eval_dir(_dir_from_yp(float(yr), float(pr)), defer_full=True)
                    if ext < best_ext:
                        best_ext, best_dir, best_up, best_ok = ext, vc, vu, ok
            if best_ok and has_extra_pts:
                ext_f, vc_f, vu_f, ok_f, _ = _eval_dir(best_dir, verify_full=True)
                best_ext, best_dir, best_up, best_ok = ext_f, vc_f, vu_f, ok_f
            if not best_ok and math.isfinite(best_ext):
                cur = best_dir
                for _ in range(4):
                    ext, vc, vu, ok, (u0, u1, v0, v1) = _eval_dir(cur, defer_full=True)
                    if ext < best_ext:
                        best_ext, best_dir, best_up, best_ok = ext, vc, vu, ok
                    if not math.isfinite(ext):
                        break
                    right, up = _camera_right_up(vc, view_up=vu)
                    u_mid = 0.5 * (u0 + u1)
                    v_mid = 0.5 * (v0 + v1)
                    if abs(u_mid) < 1e-3 and abs(v_mid) < 1e-3:
                        break
                    cur = _unit(vc + (u_mid * tan_x) * right + (v_mid * tan_y) * up)
            if not best_ok and math.isfinite(best_ext):
                cy, cp = _yp_from_dir(best_dir)
                cy = float(np.clip(cy, yaw_lo, yaw_hi))
                cp = float(np.clip(cp, p_lo, p_hi))
                dy = max(1e-3, (yaw_hi - yaw_lo) / 6.0)
                dp = max(1e-3, (p_hi - p_lo) / 6.0)
                for _ in range(4):
                    dy *= 0.5
                    dp *= 0.5
                    for sy in (-1.0, 0.0, 1.0):
                        for sp in (-1.0, 0.0, 1.0):
                            if sy == 0.0 and sp == 0.0:
                                continue
                            yr = float(np.clip(cy + sy * dy, yaw_lo, yaw_hi))
                            pr = float(np.clip(cp + sp * dp, p_lo, p_hi))
                            ext, vc, vu, ok, _ = _eval_dir(_dir_from_yp(yr, pr), defer_full=True)
                            if ext < best_ext:
                                best_ext, best_dir, best_up, best_ok = ext, vc, vu, ok
                                cy, cp = yr, pr

        # Finalize exact full-geometry extent on best_dir if feasible or not certifying
        if best_ok:
            ext_f, vc_f, vu_f, ok_f, _ = _eval_dir(best_dir, verify_full=True)
            if ok_f:
                return True, False, vc_f, vu_f, float(ext_f)
            best_ext, best_dir, best_up, best_ok = ext_f, vc_f, vu_f, False

        if not certify_infeasibility:
            if math.isfinite(best_ext):
                ext_f, vc_f, vu_f, ok_f, _ = _eval_dir(best_dir, verify_full=True)
                return bool(ok_f), False, vc_f, vu_f, float(ext_f)
            return False, False, best_dir, best_up, float("inf")

        # 3) Fast 100%-sound global S^2 optical infeasibility certificate
        if _certify_global_infeasible(eye, geom, fovy, aspect, margin, min_depth=0.05):
            if math.isfinite(best_ext):
                ext_f, vc_f, vu_f, ok_f, _ = _eval_dir(best_dir, verify_full=True)
                if ok_f:
                    return True, False, vc_f, vu_f, float(ext_f)
                best_ext, best_dir, best_up = ext_f, vc_f, vu_f
            return False, True, best_dir, best_up, float(best_ext)

        # 4) Certified 2D Branch-and-Bound over [yaw_lo, yaw_hi] x [p_lo, p_hi]
        # Priority queue ordered largest-cell-first so coarse infeasible regions prune rapidly.
        heap: list[tuple[float, int, float, float, float, float, int]] = []
        seq = 0
        ny0, np0 = 4, 4
        y_edges = np.linspace(yaw_lo, yaw_hi, ny0 + 1)
        p_edges = np.linspace(p_lo, p_hi, np0 + 1)
        for iy in range(ny0):
            for ip in range(np0):
                y0_c, y1_c = float(y_edges[iy]), float(y_edges[iy + 1])
                p0_c, p1_c = float(p_edges[ip]), float(p_edges[ip + 1])
                dd = math.hypot(0.5 * (y1_c - y0_c), 0.5 * (p1_c - p0_c))
                heapq.heappush(heap, (-dd, seq, y0_c, y1_c, p0_c, p1_c, 0))
                seq += 1

        nodes_used = 0
        full_checks_used = 0
        max_depth = 10
        while heap and nodes_used < max_bnb_nodes:
            neg_dd, _, y0_c, y1_c, p0_c, p1_c, depth = heapq.heappop(heap)
            nodes_used += 1
            yc = 0.5 * (y0_c + y1_c)
            pc = 0.5 * (p0_c + p1_c)
            v_c = _dir_from_yp(yc, pc)
            u_c = self._compute_view_up(v_c, sensor_fwd, sensor_up)

            # Check cell center as a possible feasible witness!
            if self._is_dir_permitted(v_c, R_ref, tol_rad=1e-4):
                ext, vc, vu, ok, _ = _eval_dir(v_c)
                if ext < best_ext:
                    best_ext, best_dir, best_up = ext, vc, vu
                if ok:
                    return True, False, vc, vu, float(ext)

            # Attempt 100%-sound cell infeasibility certification (sub_geom first; cap expensive full_geom scans)
            delta_dir = -neg_dd
            do_full = has_extra_pts and depth == 3 and full_checks_used < 4
            if do_full:
                full_checks_used += 1
            pruned, cut_pt = self._certify_cell_infeasible(
                eye, v_c, u_c, delta_dir, sensor_fwd, w_lo, w_hi, margin, sub_geom, geom,
                min_depth=0.05, check_full_points=do_full,
            )
            if pruned:
                if cut_pt is not None:
                    _append_cutting_point(cut_pt)
                continue

            if depth >= max_depth:
                # Re-insert unpruned cell and stop cleanly -> inconclusive (NEVER falsely certified!)
                heapq.heappush(heap, (neg_dd, seq, y0_c, y1_c, p0_c, p1_c, depth))
                break

            # Split along longer dimension
            if (y1_c - y0_c) >= (p1_c - p0_c):
                ym = yc
                for a_y, b_y in ((y0_c, ym), (ym, y1_c)):
                    dd_c = math.hypot(0.5 * (b_y - a_y), 0.5 * (p1_c - p0_c))
                    heapq.heappush(heap, (-dd_c, seq, a_y, b_y, p0_c, p1_c, depth + 1))
                    seq += 1
            else:
                pm = pc
                for a_p, b_p in ((p0_c, pm), (pm, p1_c)):
                    dd_c = math.hypot(0.5 * (y1_c - y0_c), 0.5 * (b_p - a_p))
                    heapq.heappush(heap, (-dd_c, seq, y0_c, y1_c, a_p, b_p, depth + 1))
                    seq += 1

        certified_infeas = len(heap) == 0
        if math.isfinite(best_ext):
            ext_f, vc_f, vu_f, ok_f, _ = _eval_dir(best_dir, verify_full=True)
            if ok_f:
                return True, False, vc_f, vu_f, float(ext_f)
            best_ext, best_dir, best_up = ext_f, vc_f, vu_f
        return False, certified_infeas, best_dir, best_up, float(best_ext)

    def _post_update_framing_metrics(
        self,
        d: mj.MjData,
        eye: np.ndarray,
        view_dir: np.ndarray,
        view_up: np.ndarray,
        R_ref: np.ndarray,
        sensor_fwd: np.ndarray,
        sensor_up: np.ndarray,
        *,
        base_pos: np.ndarray | None = None,
        ref_fwd_xy: np.ndarray | None = None,
        workspace_region_pts: np.ndarray | None = None,
        view_dir_permitted: bool = True,
    ) -> dict[str, Any]:
        """Audit post-update exact primitive bounds, workspace region, certified feasibility, and proximity warnings."""
        cfg = self.config
        margin = float(cfg.hand_framing_ndc_margin)
        fovy = self.effective_fovy_deg
        if not self.hand_body_ids:
            if not view_dir_permitted:
                return {
                    "wrists_ndc": [],
                    "wrists_in_frame_count": 0,
                    "wrists_core_count": 0,
                    "wrists_total_count": 0,
                    "active_wrists_in_frame_count": 0,
                    "active_wrists_total_count": 0,
                    "projected_wrists_in_frame_count": 0,
                    "projected_wrists_core_count": 0,
                    "projected_active_hand_extents_in_margin": False,
                    "projected_both_hand_extents_in_margin": False,
                    "projected_workspace_in_margin": False,
                    "optics_feasible_active_workspace": False,
                    "optics_feasible_both_hands_workspace": False,
                    "optics_certified_infeasible_active_workspace": True,
                    "optics_certified_infeasible_both_hands_workspace": True,
                    "current_ndc_extent_active_workspace": None,
                    "current_ndc_extent_both_hands_workspace": None,
                    "min_achievable_ndc_active_workspace": None,
                    "min_achievable_ndc_both_hands_workspace": None,
                    "framing_status_active_workspace": "proven_infeasible_within_optics",
                    "framing_status_both_hands_workspace": "proven_infeasible_within_optics",
                    "near_eye_hand_proximity_warning": False,
                    "min_hand_eye_dist_m": None,
                    "min_hand_surface_dist_m": None,
                    "both_hands_angular_span_deg": None,
                    "pose_unframeable_both_hands": True,
                    "pose_unframeable_active_workspace": True,
                    "unframeable_reasons": ["empty_simultaneous_constraint_set"],
                }
            return {
                "wrists_ndc": [],
                "wrists_in_frame_count": 0,
                "wrists_core_count": 0,
                "wrists_total_count": 0,
                "active_wrists_in_frame_count": 0,
                "active_wrists_total_count": 0,
                "projected_wrists_in_frame_count": 0,
                "projected_wrists_core_count": 0,
                "projected_active_hand_extents_in_margin": True,
                "projected_both_hand_extents_in_margin": True,
                "projected_workspace_in_margin": True,
                "optics_feasible_active_workspace": True,
                "optics_feasible_both_hands_workspace": True,
                "optics_certified_infeasible_active_workspace": False,
                "optics_certified_infeasible_both_hands_workspace": False,
                "current_ndc_extent_active_workspace": 0.0,
                "current_ndc_extent_both_hands_workspace": 0.0,
                "min_achievable_ndc_active_workspace": 0.0,
                "min_achievable_ndc_both_hands_workspace": 0.0,
                "framing_status_active_workspace": "framed_within_margin",
                "framing_status_both_hands_workspace": "framed_within_margin",
                "near_eye_hand_proximity_warning": False,
                "min_hand_eye_dist_m": None,
                "min_hand_surface_dist_m": None,
                "both_hands_angular_span_deg": None,
                "pose_unframeable_both_hands": False,
                "pose_unframeable_active_workspace": False,
                "unframeable_reasons": [],
            }

        pts = np.asarray([d.xpos[bi] for bi in self.hand_body_ids], dtype=np.float64)
        u, v, in_front = _project_points_ndc(
            eye, view_dir, fovy, cfg.aspect, pts, min_depth=0.05, view_up=view_up
        )
        ndc_list: list[dict[str, Any]] = []
        in_frame_cnt = 0
        core_cnt = 0
        active_tot = 0
        active_vis = 0
        active_hand_ids: list[int] = []
        hand_dists: list[float] = []

        ref_x = _horizontal_unit(R_ref[:, 0]) if ref_fwd_xy is None else ref_fwd_xy
        for idx, bi in enumerate(self.hand_body_ids):
            bname = mj.mj_id2name(self.model, mj.mjtObj.mjOBJ_BODY, bi) or f"body_{bi}"
            rel_eye = pts[idx] - eye
            dist_eye = float(np.linalg.norm(rel_eye))
            hand_dists.append(dist_eye)
            fwd_eye = float(np.dot(rel_eye[:2], ref_x[:2]))
            ok_front = bool(in_front[idx])
            ui = float(u[idx])
            vi = float(v[idx])
            in_fr = bool(ok_front and abs(ui) <= 1.0 and abs(vi) <= 1.0)
            in_core = bool(ok_front and abs(ui) <= margin and abs(vi) <= margin)
            is_active = True
            if base_pos is not None and ref_fwd_xy is not None:
                reach = float(np.dot((pts[idx] - base_pos)[:2], ref_fwd_xy[:2]))
                is_active = reach >= 0.05 and fwd_eye > 0.0
            if in_fr:
                in_frame_cnt += 1
            if in_core:
                core_cnt += 1
            if is_active:
                active_tot += 1
                active_hand_ids.append(bi)
                if in_fr:
                    active_vis += 1
            ndc_list.append(
                {
                    "body": bname,
                    "u": round(ui, 4) if math.isfinite(ui) else None,
                    "v": round(vi, 4) if math.isfinite(vi) else None,
                    "dist_eye_m": round(dist_eye, 4),
                    "in_frame": in_fr,
                    "in_core": in_core,
                    "active": is_active,
                }
            )

        # EXACT analytic primitive projection for both-hands, active-hands, and workspace region
        # (exact boxes, exact mesh convex-hull vertices, exact sphere/capsule tangent silhouettes,
        # exact cylinder dual-disk quadratic silhouettes, exact ellipsoid quadrics — zero approximation!)
        all_ext_bodies = sorted(set(self.hand_extent_body_ids or self.hand_body_ids))
        both_geom = _collect_exact_target_geometry(
            self.model, d, all_ext_bodies, mesh_hull_cache=self._mesh_hull_cache
        )
        ok_b, _, _, _, _, ext_b_only = _project_target_geometry_ndc(
            eye, view_dir, fovy, cfg.aspect, both_geom, min_depth=0.05, view_up=view_up
        )
        both_ext_in_margin = bool(ok_b and ext_b_only <= margin + 1e-9)

        act_ext_bodies: list[int] = []
        for hb in active_hand_ids:
            act_ext_bodies.extend(self._hand_subtrees.get(hb, [hb]))
        act_ext_bodies = sorted(set(act_ext_bodies))
        if act_ext_bodies:
            act_geom = _collect_exact_target_geometry(
                self.model, d, act_ext_bodies, mesh_hull_cache=self._mesh_hull_cache
            )
            ok_a, _, _, _, _, ext_a_only = _project_target_geometry_ndc(
                eye, view_dir, fovy, cfg.aspect, act_geom, min_depth=0.05, view_up=view_up
            )
            act_ext_in_margin = bool(ok_a and ext_a_only <= margin + 1e-9)
        else:
            act_geom = _empty_target_geometry()
            act_ext_in_margin = True

        ws_in_margin = True
        ws_ext_only = 0.0
        if workspace_region_pts is not None and len(workspace_region_pts) > 0:
            ws_geom = _merge_target_geometry(_empty_target_geometry(), workspace_region_pts)
            ok_w, _, _, _, _, ws_ext_only = _project_target_geometry_ndc(
                eye, view_dir, fovy, cfg.aspect, ws_geom, min_depth=0.05, view_up=view_up
            )
            ws_in_margin = bool(ok_w and ws_ext_only <= margin + 1e-9)

        req_active_geom = _merge_target_geometry(act_geom, workspace_region_pts)
        req_both_geom = _merge_target_geometry(both_geom, workspace_region_pts)

        ok_ra, _, _, _, _, cur_ndc_act = _project_target_geometry_ndc(
            eye, view_dir, fovy, cfg.aspect, req_active_geom, min_depth=0.05, view_up=view_up
        )
        ok_rb, _, _, _, _, cur_ndc_both = _project_target_geometry_ndc(
            eye, view_dir, fovy, cfg.aspect, req_both_geom, min_depth=0.05, view_up=view_up
        )
        act_framed_now = bool(view_dir_permitted and ok_ra and cur_ndc_act <= margin + 1e-9)
        both_framed_now = bool(view_dir_permitted and ok_rb and cur_ndc_both <= margin + 1e-9)

        # Solve certified rectangular-frustum feasibility over simultaneous permitted limits
        if act_framed_now:
            feas_act, cert_infeas_act, _, _, min_ndc_act = self._solve_rectangular_frustum_framing(
                eye, req_active_geom, R_ref, sensor_fwd, sensor_up, init_dir=view_dir, certify_infeasibility=False
            )
            feas_act = True
            cert_infeas_act = False
            min_ndc_act = min(cur_ndc_act, min_ndc_act) if math.isfinite(min_ndc_act) else cur_ndc_act
            status_act = "framed_within_margin"
        else:
            feas_act, cert_infeas_act, _, _, min_ndc_act = self._solve_rectangular_frustum_framing(
                eye, req_active_geom, R_ref, sensor_fwd, sensor_up, init_dir=view_dir, certify_infeasibility=True
            )
            if feas_act:
                status_act = "missed_due_to_smoothing_or_tracking"
            elif cert_infeas_act:
                status_act = "proven_infeasible_within_optics"
            else:
                status_act = "unframed_search_inconclusive"

        if both_framed_now:
            feas_both, cert_infeas_both, _, _, min_ndc_both = self._solve_rectangular_frustum_framing(
                eye, req_both_geom, R_ref, sensor_fwd, sensor_up, init_dir=view_dir, certify_infeasibility=False
            )
            feas_both = True
            cert_infeas_both = False
            min_ndc_both = min(cur_ndc_both, min_ndc_both) if math.isfinite(min_ndc_both) else cur_ndc_both
            status_both = "framed_within_margin"
        else:
            feas_both, cert_infeas_both, _, _, min_ndc_both = self._solve_rectangular_frustum_framing(
                eye, req_both_geom, R_ref, sensor_fwd, sensor_up, init_dir=view_dir, certify_infeasibility=True
            )
            if feas_both:
                status_both = "missed_due_to_smoothing_or_tracking"
            elif cert_infeas_both:
                status_both = "proven_infeasible_within_optics"
            else:
                status_both = "unframed_search_inconclusive"

        # Independent physical proximity warning (exact minimum surface distance from hand geoms to eye)
        min_surf_d = _min_body_geom_surface_dist(self.model, d, all_ext_bodies, eye)
        min_orig_d = min(hand_dists) if hand_dists else None
        prox_d = min_surf_d if min_surf_d is not None else min_orig_d
        prox_warn = bool(prox_d is not None and prox_d < cfg.near_hand_intrusion_m)

        both_span_deg: float | None = None
        if len(pts) >= 2:
            vecs = pts - eye[None, :]
            norms = np.linalg.norm(vecs, axis=1, keepdims=True)
            valid = norms[:, 0] > 1e-6
            if int(np.sum(valid)) >= 2:
                dirs = vecs[valid] / norms[valid]
                both_span_deg = float(np.rad2deg(math.acos(float(np.min(np.clip(dirs @ dirs.T, -1.0, 1.0))))))

        # Strict certified-infeasibility reasons (NEVER conflated with smoothing lag, inconclusive search, or proximity!)
        unframeable_reasons: list[str] = []
        if not view_dir_permitted:
            unframeable_reasons.append("empty_simultaneous_constraint_set")
        if status_act == "proven_infeasible_within_optics":
            unframeable_reasons.append("active_hand_geom_and_workspace_certified_infeasible_in_frustum")
        if status_both == "proven_infeasible_within_optics":
            unframeable_reasons.append("both_hands_geom_and_workspace_certified_infeasible_in_frustum")

        return {
            "wrists_ndc": ndc_list,
            "wrists_in_frame_count": int(in_frame_cnt),
            "wrists_core_count": int(core_cnt),
            "wrists_total_count": len(self.hand_body_ids),
            "active_wrists_in_frame_count": int(active_vis),
            "active_wrists_total_count": int(active_tot),
            "projected_wrists_in_frame_count": int(in_frame_cnt),
            "projected_wrists_core_count": int(core_cnt),
            "projected_active_hand_extents_in_margin": bool(act_ext_in_margin),
            "projected_both_hand_extents_in_margin": bool(both_ext_in_margin),
            "projected_workspace_in_margin": bool(ws_in_margin),
            "optics_feasible_active_workspace": bool(feas_act),
            "optics_feasible_both_hands_workspace": bool(feas_both),
            "optics_certified_infeasible_active_workspace": bool(cert_infeas_act),
            "optics_certified_infeasible_both_hands_workspace": bool(cert_infeas_both),
            "current_ndc_extent_active_workspace": round(cur_ndc_act, 4) if math.isfinite(cur_ndc_act) else None,
            "current_ndc_extent_both_hands_workspace": round(cur_ndc_both, 4) if math.isfinite(cur_ndc_both) else None,
            "min_achievable_ndc_active_workspace": round(min_ndc_act, 4) if math.isfinite(min_ndc_act) else None,
            "min_achievable_ndc_both_hands_workspace": round(min_ndc_both, 4) if math.isfinite(min_ndc_both) else None,
            "framing_status_active_workspace": status_act,
            "framing_status_both_hands_workspace": status_both,
            "near_eye_hand_proximity_warning": prox_warn,
            "min_hand_eye_dist_m": round(min_orig_d, 4) if min_orig_d is not None else None,
            "min_hand_surface_dist_m": round(min_surf_d, 4) if min_surf_d is not None else None,
            "both_hands_angular_span_deg": round(both_span_deg, 2) if both_span_deg is not None else None,
            "pose_unframeable_both_hands": bool(status_both == "proven_infeasible_within_optics"),
            "pose_unframeable_active_workspace": bool(status_act == "proven_infeasible_within_optics"),
            "unframeable_reasons": unframeable_reasons,
        }

    def update(
        self,
        d: mj.MjData,
        sim_time: float | None = None,
    ) -> tuple[mj.MjvCamera, np.ndarray, dict[str, Any]]:
        """Update gaze state from ``d`` and return ``(camera, eye_world, diagnostics)``."""
        t_now = float(d.time if sim_time is None else sim_time)
        if not math.isfinite(t_now):
            raise ValueError(f"sim_time must be finite, got {t_now!r}")
        if self._last_time is not None and t_now < self._last_time - 1e-9:
            self.reset()
        dt = 0.0 if self._last_time is None else max(0.0, t_now - self._last_time)

        cfg = self.config
        if cfg.mode == "rigid":
            eye, view_dir, view_up, R_ref = self._compute_live_sensor_pose(
                d, pitch_override_deg=cfg.rigid_pitch_down_deg
            )
            self._dir_world = view_dir
            self._view_up_world = view_up
            self._last_time = t_now
            if (
                self.sensor_mount.obj_type == "camera"
                and self.sensor_mount.obj_id >= 0
                and cfg.rigid_pitch_down_deg is None
            ):
                cam = mj.MjvCamera()
                mj.mjv_defaultCamera(cam)
                cam.type = mj.mjtCamera.mjCAMERA_FIXED
                cam.fixedcamid = int(self.sensor_mount.obj_id)
                az_deg = float(np.rad2deg(math.atan2(float(view_dir[1]), float(view_dir[0]))))
                el_deg = float(np.rad2deg(math.asin(float(np.clip(view_dir[2], -0.9999, 0.9999)))))
            else:
                cam = make_free_camera_from_eye_dir(eye, view_dir, distance=cfg.camera_distance_m)
                az_deg = float(cam.azimuth)
                el_deg = float(cam.elevation)
            vis_metrics = self._post_update_framing_metrics(
                d, eye, view_dir, view_up, R_ref, view_dir, view_up
            )
            return cam, eye, {
                "mode": "rigid",
                "extrinsics_source": self.extrinsics_source,
                "sensor_pitch_down_deg": round(self.sensor_pitch_down_deg, 3),
                "mounting_yaw_deg": round(self.sensor_mount.mounting_yaw_deg, 3),
                "mounting_roll_deg": round(self.sensor_mount.mounting_roll_deg, 3),
                "gaze_pitch_delta_deg": 0.0,
                "eye_world": eye.tolist(),
                "view_dir": view_dir.tolist(),
                "view_up_world": view_up.tolist(),
                "sensor_up_world": view_up.tolist(),
                "camera_horizon_roll_deg": round(compute_camera_horizon_roll_deg(view_dir, view_up), 3),
                "azimuth_deg": az_deg,
                "elevation_deg": el_deg,
                "neck_yaw_deg": 0.0,
                "neck_pitch_deg": -self.effective_rigid_pitch_down_deg,
                "hand_weight": 0.0,
                "fovy_deg": self.effective_fovy_deg,
                "clamped_world_pitch": False,
                "clamped_neck_pitch": False,
                "clamped_neck_yaw": False,
                "clamped_gaze_delta": False,
                "desired_clamped_world_pitch": False,
                "desired_clamped_neck_pitch": False,
                "desired_clamped_neck_yaw": False,
                "desired_clamped_gaze_delta": False,
                "final_clamped_world_pitch": False,
                "final_clamped_neck_pitch": False,
                "final_clamped_neck_yaw": False,
                "final_clamped_gaze_delta": False,
                "desired_constraints_feasible": True,
                "final_constraints_feasible": True,
                "constraints_feasible": True,
                "constraint_violation": False,
                "hidden_geoms": list(self._last_hidden_geoms),
                **vis_metrics,
            }

        eye, sensor_fwd, sensor_up, R_ref = self._compute_live_sensor_pose(d)

        # Slow forward heading reference: follows live articulated sensor heading when a
        # robot camera/site is mounted on an articulated neck, otherwise pelvis/torso forward.
        if self.sensor_mount.obj_type in ("camera", "site") and self.sensor_mount.obj_id >= 0:
            live_fwd_xy = _horizontal_unit(R_ref[:, 0])
            if self._init_fwd_xy is None:
                self._init_fwd_xy = live_fwd_xy
            base_pos = (
                np.asarray(d.xpos[self.pelvis_id], dtype=np.float64)
                if self.pelvis_id >= 0
                else np.asarray(d.xpos[self.torso_id], dtype=np.float64)
            )
            self._ref_fwd_xy = live_fwd_xy
        else:
            if self._init_fwd_xy is None:
                if self.pelvis_id >= 0:
                    self._init_fwd_xy = _horizontal_unit(d.xmat[self.pelvis_id].reshape(3, 3)[:, 0])
                else:
                    self._init_fwd_xy = _horizontal_unit(R_ref[:, 0])
            if self.pelvis_id >= 0:
                base_pos = np.asarray(d.xpos[self.pelvis_id], dtype=np.float64)
                pel_fwd_xy = _horizontal_unit(
                    d.xmat[self.pelvis_id].reshape(3, 3)[:, 0],
                    fallback=self._init_fwd_xy,
                )
                if self._ref_fwd_xy is None:
                    self._ref_fwd_xy = pel_fwd_xy
                elif dt > 0.0 and cfg.ref_fwd_tau_s > 0.0:
                    a_ref = 1.0 - math.exp(-dt / cfg.ref_fwd_tau_s)
                    self._ref_fwd_xy = _slerp_unit(self._ref_fwd_xy, pel_fwd_xy, a_ref)
                else:
                    self._ref_fwd_xy = pel_fwd_xy
            else:
                base_pos = np.asarray(d.xpos[self.torso_id], dtype=np.float64)
                self._ref_fwd_xy = self._init_fwd_xy

        ref_fwd = self._ref_fwd_xy
        if (
            self.sensor_mount.obj_type in ("camera", "site")
            and self.sensor_mount.obj_id >= 0
            and cfg.nominal_pitch_down_deg is None
        ):
            ref_dir = sensor_fwd
        else:
            nom_p = math.radians(self.effective_nominal_pitch_down_deg)
            ref_dir = _unit(math.cos(nom_p) * ref_fwd - math.sin(nom_p) * _WORLD_UP)
        ref_pt = eye + cfg.nominal_ref_dist_m * ref_dir
        ws_corners = _workspace_region_corners(ref_pt, ref_fwd)

        hand_pt, w_hand, active_wrist_pts, active_extent_pts = self._compute_hand_target(d, eye, base_pos, ref_fwd)
        if hand_pt is not None and w_hand > 0.0:
            delta_pt = hand_pt - ref_pt
            # Damp asymmetric lateral pull along ref_left while preserving full forward/vertical tracking
            ref_left = _unit(np.cross(_WORLD_UP, ref_fwd))
            lat_comp = float(np.dot(delta_pt, ref_left))
            delta_damped = delta_pt - (1.0 - float(cfg.hand_lateral_blend_scale)) * lat_comp * ref_left
            target_pt = ref_pt + w_hand * delta_damped
        else:
            target_pt = ref_pt
            w_hand = 0.0

        d_des = _unit(target_pt - eye, fallback=ref_dir)

        # Rectangular-frustum completeness solver over actual active hand geom bounds + workspace region:
        # if d_des fails margin on required geometry, pull ONLY as far as needed toward the feasible witness!
        active_hand_body_subset: list[int] = []
        for bi in self.hand_body_ids:
            p = np.asarray(d.xpos[bi], dtype=np.float64)
            reach = float(np.dot((p - base_pos)[:2], ref_fwd[:2]))
            rel_eye = p - eye
            fwd_eye = float(np.dot(rel_eye[:2], ref_fwd[:2]))
            eye_dist = float(np.linalg.norm(rel_eye))
            if reach >= 0.05 and fwd_eye > 0.02 and eye_dist >= cfg.near_hand_intrusion_m:
                active_hand_body_subset.extend(self._hand_subtrees.get(bi, [bi]))
        if active_hand_body_subset and cfg.hand_blend_max > 0.0:
            act_geom = _collect_exact_target_geometry(
                self.model, d, sorted(set(active_hand_body_subset)), mesh_hull_cache=self._mesh_hull_cache
            )
            req_geom = _merge_target_geometry(act_geom, ws_corners)
            des_up = self._compute_view_up(d_des, sensor_fwd, sensor_up)
            ok_r, _, _, _, _, cur_ext = _project_target_geometry_ndc(
                eye, d_des, self.effective_fovy_deg, cfg.aspect, req_geom, min_depth=0.05, view_up=des_up
            )
            if (not ok_r) or cur_ext > cfg.hand_framing_ndc_margin:
                feas, _, opt_dir, _, opt_ext = self._solve_rectangular_frustum_framing(
                    eye, req_geom, R_ref, sensor_fwd, sensor_up, init_dir=d_des, certify_infeasibility=False
                )
                if feas:
                    d_des = self._select_minimal_pull_direction(
                        d_des, opt_dir, opt_ext, eye, req_geom, R_ref, sensor_fwd, sensor_up
                    )
                elif opt_ext < cur_ext and cfg.max_infeasible_framing_pull_deg > 0.0:
                    # When no feasible witness within margin was found, apply only a gentle bounded pull
                    # toward opt_dir so a raised/peripheral arm never yanks the tabletop workspace off-center.
                    d_des = _slerp_unit(
                        d_des,
                        opt_dir,
                        0.25,
                        max_step_rad=math.radians(cfg.max_infeasible_framing_pull_deg),
                    )

        d_target, _, _, _, des_clamped_world, des_clamped_yaw, des_clamped_neck_pitch, des_clamped_delta, des_permitted = (
            self._clamp_simultaneous(d_des, R_ref)
        )

        if self._dir_world is None or cfg.smooth_tau_s <= 0.0:
            d_smooth = d_target
        elif dt <= 0.0:
            d_smooth = self._dir_world
        else:
            alpha = 1.0 - math.exp(-dt / cfg.smooth_tau_s)
            max_step = math.radians(cfg.max_ang_vel_deg_s) * dt if cfg.max_ang_vel_deg_s > 0.0 else None
            d_smooth = _slerp_unit(self._dir_world, d_target, alpha, max_step_rad=max_step)

        (
            view_dir,
            neck_yaw_deg,
            neck_pitch_deg,
            gaze_delta_deg,
            fin_clamped_world,
            fin_clamped_yaw,
            fin_clamped_neck_pitch,
            fin_clamped_delta,
            fin_permitted,
        ) = self._clamp_simultaneous(d_smooth, R_ref)
        if not fin_permitted and cfg.fail_on_empty_constraints:
            raise ValueError(
                "Empty simultaneous gaze constraint set: no view direction satisfies local neck/gaze-delta "
                "and world-pitch bounds simultaneously"
            )
        # Apply active roll policy: horizon-level (0 deg roll) by default, or sensor roll if preserve_sensor_roll=True.
        view_up = self._compute_view_up(view_dir, sensor_fwd, sensor_up)
        self._dir_world = view_dir
        self._view_up_world = view_up
        self._last_time = t_now

        clamped_world = bool(des_clamped_world or fin_clamped_world)
        clamped_neck_pitch = bool(des_clamped_neck_pitch or fin_clamped_neck_pitch)
        clamped_yaw = bool(des_clamped_yaw or fin_clamped_yaw)
        clamped_delta = bool(des_clamped_delta or fin_clamped_delta)

        cam = make_free_camera_from_eye_dir(eye, view_dir, distance=cfg.camera_distance_m)
        vis_metrics = self._post_update_framing_metrics(
            d,
            eye,
            view_dir,
            view_up,
            R_ref,
            sensor_fwd,
            sensor_up,
            base_pos=base_pos,
            ref_fwd_xy=ref_fwd,
            workspace_region_pts=ws_corners,
            view_dir_permitted=bool(fin_permitted),
        )
        return cam, eye, {
            "mode": "gaze_damped",
            "extrinsics_source": self.extrinsics_source,
            "sensor_pitch_down_deg": round(self.sensor_pitch_down_deg, 3),
            "mounting_yaw_deg": round(self.sensor_mount.mounting_yaw_deg, 3),
            "mounting_roll_deg": round(self.sensor_mount.mounting_roll_deg, 3),
            "gaze_pitch_delta_deg": round(gaze_delta_deg, 3),
            "eye_world": eye.tolist(),
            "view_dir": view_dir.tolist(),
            "view_up_world": view_up.tolist(),
            "sensor_up_world": sensor_up.tolist(),
            "camera_horizon_roll_deg": round(compute_camera_horizon_roll_deg(view_dir, view_up), 3),
            "target_pt": target_pt.tolist(),
            "azimuth_deg": cam.azimuth,
            "elevation_deg": cam.elevation,
            "neck_yaw_deg": neck_yaw_deg,
            "neck_pitch_deg": neck_pitch_deg,
            "hand_weight": w_hand,
            "fovy_deg": self.effective_fovy_deg,
            "clamped_world_pitch": clamped_world,
            "clamped_neck_pitch": clamped_neck_pitch,
            "clamped_neck_yaw": clamped_yaw,
            "clamped_gaze_delta": clamped_delta,
            "desired_clamped_world_pitch": bool(des_clamped_world),
            "desired_clamped_neck_pitch": bool(des_clamped_neck_pitch),
            "desired_clamped_neck_yaw": bool(des_clamped_yaw),
            "desired_clamped_gaze_delta": bool(des_clamped_delta),
            "final_clamped_world_pitch": bool(fin_clamped_world),
            "final_clamped_neck_pitch": bool(fin_clamped_neck_pitch),
            "final_clamped_neck_yaw": bool(fin_clamped_yaw),
            "final_clamped_gaze_delta": bool(fin_clamped_delta),
            "desired_constraints_feasible": bool(des_permitted),
            "final_constraints_feasible": bool(fin_permitted),
            "constraints_feasible": bool(fin_permitted),
            "constraint_violation": not bool(fin_permitted),
            "hidden_geoms": list(self._last_hidden_geoms),
            **vis_metrics,
        }

    def hide_head_geoms(self, scene: mj.MjvScene, eye_pos: np.ndarray) -> list[str]:
        """Apply render-only hiding to ``scene`` after ``renderer.update_scene``."""
        hidden = hide_near_head_geoms_in_scene(
            self.model,
            scene,
            eye_pos,
            self.head_geom_ids,
            torso_id=self.torso_id,
            near_dist_m=self.config.hide_near_dist_m,
            near_surface_dist_m=self.config.hide_near_surface_dist_m,
        )
        self._last_hidden_geoms = hidden
        return hidden

    def render(
        self,
        renderer: mj.Renderer,
        d: mj.MjData,
        sim_time: float | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """Update camera, apply full 3-DOF orientation (including roll) in ``mjvScene``, render RGB, restore FOV."""
        cam, eye, info = self.update(d, sim_time=sim_time)
        orig_fovy = float(self.model.vis.global_.fovy)
        try:
            if cam.type == mj.mjtCamera.mjCAMERA_FIXED and int(cam.fixedcamid) >= 0:
                renderer.update_scene(d, camera=int(cam.fixedcamid))
            else:
                self.model.vis.global_.fovy = float(self.effective_fovy_deg)
                renderer.update_scene(d, camera=cam)
                vdir = np.asarray(info["view_dir"], dtype=np.float64)
                vup = np.asarray(info["view_up_world"], dtype=np.float64)
                apply_oriented_camera_to_scene(renderer.scene, eye, vdir, vup)
            hidden = self.hide_head_geoms(renderer.scene, eye)
            info["hidden_geoms"] = hidden
            frame = renderer.render().copy()
        finally:
            self.model.vis.global_.fovy = orig_fovy
        return frame, info


def summarize_gaze_diagnostics(frame_infos: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate per-frame ``GazeCameraController`` diagnostics into an auditable episode summary."""
    if not frame_infos:
        return {"num_frames": 0}
    elevs = [float(fi["elevation_deg"]) for fi in frame_infos if fi.get("elevation_deg") is not None]
    pitch_downs = [-e for e in elevs]
    neck_p = [float(fi["neck_pitch_deg"]) for fi in frame_infos if fi.get("neck_pitch_deg") is not None]
    abs_rolls: list[float] = []
    for fi in frame_infos:
        if fi.get("camera_horizon_roll_deg") is not None:
            abs_rolls.append(abs(float(fi["camera_horizon_roll_deg"])))
        elif fi.get("view_dir") is not None and fi.get("view_up_world") is not None:
            abs_rolls.append(abs(compute_camera_horizon_roll_deg(fi["view_dir"], fi["view_up_world"])))
    n = len(frame_infos)

    any_vis = 0
    all_vis = 0
    core_vis = 0
    active_vis_sum = 0
    active_tot_sum = 0
    act_ext_ok = 0
    both_ext_ok = 0
    ws_ok = 0
    unframe_both = 0
    unframe_active = 0
    framed_act = 0
    missed_smooth_act = 0
    infeas_act = 0
    inconc_act = 0
    framed_both = 0
    missed_smooth_both = 0
    infeas_both = 0
    inconc_both = 0
    prox_warn_cnt = 0
    unframe_reasons: set[str] = set()
    min_hand_dists: list[float] = []
    min_surf_dists: list[float] = []
    for fi in frame_infos:
        tot = int(fi.get("wrists_total_count") or 0)
        vis = int(fi.get("wrists_in_frame_count") or 0)
        core = int(fi.get("wrists_core_count") or 0)
        if tot > 0:
            if vis >= 1:
                any_vis += 1
            if vis >= tot:
                all_vis += 1
            if core >= 1:
                core_vis += 1
        active_vis_sum += int(fi.get("active_wrists_in_frame_count") or 0)
        active_tot_sum += int(fi.get("active_wrists_total_count") or 0)
        if fi.get("projected_active_hand_extents_in_margin"):
            act_ext_ok += 1
        if fi.get("projected_both_hand_extents_in_margin"):
            both_ext_ok += 1
        if fi.get("projected_workspace_in_margin", True):
            ws_ok += 1
        if fi.get("pose_unframeable_both_hands"):
            unframe_both += 1
        if fi.get("pose_unframeable_active_workspace"):
            unframe_active += 1
        st_a = fi.get("framing_status_active_workspace")
        if st_a == "framed_within_margin":
            framed_act += 1
        elif st_a == "missed_due_to_smoothing_or_tracking":
            missed_smooth_act += 1
        elif st_a == "proven_infeasible_within_optics":
            infeas_act += 1
        elif st_a == "unframed_search_inconclusive":
            inconc_act += 1
        st_b = fi.get("framing_status_both_hands_workspace")
        if st_b == "framed_within_margin":
            framed_both += 1
        elif st_b == "missed_due_to_smoothing_or_tracking":
            missed_smooth_both += 1
        elif st_b == "proven_infeasible_within_optics":
            infeas_both += 1
        elif st_b == "unframed_search_inconclusive":
            inconc_both += 1
        if fi.get("near_eye_hand_proximity_warning"):
            prox_warn_cnt += 1
        for r in fi.get("unframeable_reasons") or ():
            unframe_reasons.add(str(r))
        md = fi.get("min_hand_eye_dist_m")
        if md is not None and math.isfinite(float(md)):
            min_hand_dists.append(float(md))
        msd = fi.get("min_hand_surface_dist_m")
        if msd is not None and math.isfinite(float(msd)):
            min_surf_dists.append(float(msd))

    hidden_set: set[str] = set()
    for fi in frame_infos:
        for h in fi.get("hidden_geoms") or ():
            hidden_set.add(str(h))

    first = frame_infos[0]
    return {
        "num_frames": n,
        "mode": first.get("mode"),
        "extrinsics_source": first.get("extrinsics_source"),
        "sensor_pitch_down_deg": first.get("sensor_pitch_down_deg"),
        "mounting_yaw_deg": first.get("mounting_yaw_deg"),
        "mounting_roll_deg": first.get("mounting_roll_deg"),
        "fovy_deg": first.get("fovy_deg"),
        "elevation_deg_min": round(min(elevs), 2) if elevs else None,
        "elevation_deg_mean": round(sum(elevs) / len(elevs), 2) if elevs else None,
        "elevation_deg_max": round(max(elevs), 2) if elevs else None,
        "pitch_down_deg_min": round(min(pitch_downs), 2) if pitch_downs else None,
        "pitch_down_deg_mean": round(sum(pitch_downs) / len(pitch_downs), 2) if pitch_downs else None,
        "pitch_down_deg_max": round(max(pitch_downs), 2) if pitch_downs else None,
        "neck_pitch_deg_min": round(min(neck_p), 2) if neck_p else None,
        "neck_pitch_deg_max": round(max(neck_p), 2) if neck_p else None,
        "camera_horizon_roll_abs_deg_max": round(max(abs_rolls), 3) if abs_rolls else None,
        "camera_horizon_roll_abs_deg_mean": round(sum(abs_rolls) / len(abs_rolls), 3) if abs_rolls else None,
        # Honest projected coverage ratios (keeping legacy alias keys for backward compatibility)
        "projected_wrists_any_ratio": round(any_vis / n, 4),
        "projected_wrists_all_ratio": round(all_vis / n, 4),
        "projected_wrists_core_ratio": round(core_vis / n, 4),
        "projected_active_wrists_ratio": round(active_vis_sum / active_tot_sum, 4) if active_tot_sum > 0 else None,
        "projected_active_hand_extents_in_margin_ratio": round(act_ext_ok / n, 4),
        "projected_both_hand_extents_in_margin_ratio": round(both_ext_ok / n, 4),
        "projected_workspace_in_margin_ratio": round(ws_ok / n, 4),
        "wrists_any_visible_ratio": round(any_vis / n, 4),
        "wrists_all_visible_ratio": round(all_vis / n, 4),
        "wrists_core_visible_ratio": round(core_vis / n, 4),
        "active_wrists_visible_ratio": round(active_vis_sum / active_tot_sum, 4) if active_tot_sum > 0 else None,
        # Exact 4-class attribution (framed vs smoothing/tracking miss vs certified infeasible vs inconclusive)
        "framed_active_workspace_ratio": round(framed_act / n, 4),
        "missed_smoothing_active_workspace_ratio": round(missed_smooth_act / n, 4),
        "proven_infeasible_active_workspace_ratio": round(infeas_act / n, 4),
        "inconclusive_active_workspace_ratio": round(inconc_act / n, 4),
        "framed_both_hands_workspace_ratio": round(framed_both / n, 4),
        "missed_smoothing_both_hands_workspace_ratio": round(missed_smooth_both / n, 4),
        "proven_infeasible_both_hands_workspace_ratio": round(infeas_both / n, 4),
        "inconclusive_both_hands_workspace_ratio": round(inconc_both / n, 4),
        # Independent proximity warning (never conflated with optical infeasibility)
        "near_eye_hand_proximity_warning_ratio": round(prox_warn_cnt / n, 4),
        "min_hand_eye_dist_m": round(min(min_hand_dists), 4) if min_hand_dists else None,
        "min_hand_surface_dist_m": round(min(min_surf_dists), 4) if min_surf_dists else None,
        "pose_unframeable_both_hands_ratio": round(unframe_both / n, 4),
        "pose_unframeable_active_workspace_ratio": round(unframe_active / n, 4),
        "unframeable_reasons": sorted(unframe_reasons),
        # Total (desired OR final) and split clamp ratios so limiting is never underreported
        "world_pitch_clamp_ratio": round(sum(1 for fi in frame_infos if fi.get("clamped_world_pitch")) / n, 4),
        "neck_pitch_clamp_ratio": round(sum(1 for fi in frame_infos if fi.get("clamped_neck_pitch")) / n, 4),
        "neck_yaw_clamp_ratio": round(sum(1 for fi in frame_infos if fi.get("clamped_neck_yaw")) / n, 4),
        "gaze_delta_clamp_ratio": round(sum(1 for fi in frame_infos if fi.get("clamped_gaze_delta")) / n, 4),
        "desired_gaze_delta_clamp_ratio": round(
            sum(1 for fi in frame_infos if fi.get("desired_clamped_gaze_delta")) / n, 4
        ),
        "desired_neck_pitch_clamp_ratio": round(
            sum(1 for fi in frame_infos if fi.get("desired_clamped_neck_pitch")) / n, 4
        ),
        "desired_neck_yaw_clamp_ratio": round(
            sum(1 for fi in frame_infos if fi.get("desired_clamped_neck_yaw")) / n, 4
        ),
        "final_gaze_delta_clamp_ratio": round(
            sum(1 for fi in frame_infos if fi.get("final_clamped_gaze_delta")) / n, 4
        ),
        "constraint_violation_ratio": round(
            sum(1 for fi in frame_infos if fi.get("constraint_violation")) / n, 4
        ),
        "hidden_geoms": sorted(hidden_set),
    }


def compute_robot_bbox(
    m: mj.MjModel,
    d: mj.MjData,
    robot_body_ids: set[int] | None = None,
    *,
    visual_only: bool = True,
    floor_z: float | None = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute world-space AABB ``(bmin, bmax)`` of the robot's geoms at state ``d``."""
    rids = _validate_robot_body_ids(m, robot_body_ids)
    lo = np.full(3, np.inf, dtype=np.float64)
    hi = np.full(3, -np.inf, dtype=np.float64)
    for gi in range(m.ngeom):
        if int(m.geom_bodyid[gi]) not in rids:
            continue
        if visual_only and int(m.geom_group[gi]) > 2:
            continue
        if int(m.geom_type[gi]) == int(mj.mjtGeom.mjGEOM_PLANE):
            continue
        r = float(m.geom_rbound[gi])
        if r <= 0.0 or not math.isfinite(r):
            continue
        c = np.asarray(d.geom_xpos[gi], dtype=np.float64)
        lo = np.minimum(lo, c - r)
        hi = np.maximum(hi, c + r)
    if not np.all(np.isfinite(lo)) and visual_only:
        return compute_robot_bbox(m, d, robot_body_ids=rids, visual_only=False, floor_z=floor_z)
    if not np.all(np.isfinite(lo)):
        raise ValueError("Could not compute robot bounding box (no finite robot geoms found)")
    if floor_z is not None:
        fz = float(floor_z)
        if not math.isfinite(fz):
            raise ValueError(f"floor_z must be finite or None, got {floor_z!r}")
        lo[2] = min(float(hi[2]), max(fz, float(lo[2])))
    return lo, hi


def _is_geom_opaque(m: mj.MjModel, gid: int) -> bool:
    if gid < 0 or gid >= m.ngeom:
        return False
    matid = int(m.geom_matid[gid])
    alpha = float(m.mat_rgba[matid, 3]) if matid >= 0 else float(m.geom_rgba[gid, 3])
    return alpha >= 0.15


def _first_occluder_on_ray(
    m: mj.MjModel,
    d: mj.MjData,
    origin: np.ndarray,
    direction: np.ndarray,
    max_dist: float,
    robot_body_ids: set[int],
    *,
    ignore_body_ids: set[int] = frozenset(),  # type: ignore[assignment]
    include_robot_self: bool = True,
    ignore_free_bodies: bool = True,
    start_margin: float = 0.04,
    end_margin: float = 0.06,
    min_rbound_m: float = 0.02,
    max_skips: int = 48,
) -> tuple[float | None, str | None, str | None]:
    """Step-through raycast returning ``(dist, geom_name, kind)`` for first opaque occluder.

    ``kind`` is ``"static"`` (walls, shelves, tables, gantry posts/extrusions) or
    ``"robot_self"`` (robot torso/back/pelvis/base blocking the manipulation zone).
    Never stops early at a skipped dynamic/transparent geom without continuing past it.
    """
    dir_u = _unit(direction)
    traveled = max(0.0, float(start_margin))
    limit = float(max_dist) - max(0.0, float(end_margin))
    if limit <= traveled + 1e-4:
        return None, None, None
    geomid_arr = np.zeros(1, dtype=np.int32)
    for _ in range(max_skips):
        if traveled >= limit:
            return None, None, None
        pnt = origin + traveled * dir_u
        hit = float(mj.mj_ray(m, d, pnt, dir_u, _VISUAL_GEOM_GROUPS, 1, -1, geomid_arr))
        gid = int(geomid_arr[0])
        if hit < 0.0 or gid < 0:
            return None, None, None
        abs_dist = traveled + hit
        if abs_dist >= limit:
            return None, None, None
        bi = int(m.geom_bodyid[gid])
        gtype = int(m.geom_type[gid])
        is_floor_plane = False
        if gtype == int(mj.mjtGeom.mjGEOM_PLANE):
            # Only skip horizontal floor planes below both ray endpoints; vertical wall planes
            # and overhead ceiling planes are genuine static occluders!
            pnorm = d.geom_xmat[gid].reshape(3, 3)[:, 2]
            pz = float(d.geom_xpos[gid, 2])
            end_z = float(origin[2] + limit * dir_u[2])
            if abs(float(pnorm[2])) >= 0.85 and pz <= min(float(origin[2]), end_z) + 0.05:
                is_floor_plane = True
        if (
            is_floor_plane
            or not _is_geom_opaque(m, gid)
            or (gtype != int(mj.mjtGeom.mjGEOM_PLANE) and float(m.geom_rbound[gid]) < min_rbound_m)
            or bi in ignore_body_ids
        ):
            traveled = abs_dist + 0.003
            continue

        is_robot = bi in robot_body_ids
        is_static = int(m.body_weldid[bi]) == 0

        if is_robot:
            if not include_robot_self:
                traveled = abs_dist + 0.003
                continue
            return abs_dist, _geom_label(m, gid), "robot_self"
        if not is_static:
            if ignore_free_bodies:
                traveled = abs_dist + 0.003
                continue
            return abs_dist, _geom_label(m, gid), "dynamic"
        return abs_dist, _geom_label(m, gid), "static"
    return traveled, "max_skips_exceeded", "static"


def _first_static_occluder_dist(
    m: mj.MjModel,
    d: mj.MjData,
    origin: np.ndarray,
    direction: np.ndarray,
    max_dist: float,
    robot_body_ids: set[int],
    max_skips: int = 32,
) -> tuple[float | None, str | None]:
    """Backward-compatible wrapper returning first static opaque occluder <= ``max_dist``."""
    dist, gname, _ = _first_occluder_on_ray(
        m,
        d,
        origin,
        direction,
        max_dist,
        robot_body_ids,
        include_robot_self=False,
        ignore_free_bodies=True,
        start_margin=0.0,
        end_margin=0.0,
        min_rbound_m=0.02,
        max_skips=max_skips,
    )
    return dist, gname


def sample_robot_trajectory_states(
    m: mj.MjModel,
    keyframe: str | None,
    ctrl_npz: str | Path,
    sample_fracs: Sequence[float] = (0.0, 0.25, 0.50, 0.75, 1.0),
    settle_seconds: float = 0.0,
) -> list[np.ndarray]:
    """Replay ``ctrl_npz`` (+ optional settle tail) on a private ``MjData`` and return ``qpos`` snapshots.

    Strictly read-only with respect to any caller state and zero-oracle (records full ``qpos``
    only to position robot kinematics during ray/projection probing; non-robot free-body
    coordinates are never read as targets).
    """
    npz = np.load(str(ctrl_npz))
    ctrl_seq = np.asarray(npz["ctrl"], dtype=np.float64)
    if ctrl_seq.ndim != 2 or len(ctrl_seq) == 0 or ctrl_seq.shape[1] != m.nu:
        return []
    d_sim = mj.MjData(m)
    kid = -1
    if keyframe:
        kid = mj.mj_name2id(m, mj.mjtObj.mjOBJ_KEY, keyframe)
        if kid < 0:
            for alt in ("arm_home", "home", "stand"):
                kid = mj.mj_name2id(m, mj.mjtObj.mjOBJ_KEY, alt)
                if kid >= 0:
                    break
    if kid >= 0:
        mj.mj_resetDataKeyframe(m, d_sim, kid)
    else:
        mj.mj_resetData(m, d_sim)
    mj.mj_forward(m, d_sim)

    n_steps = len(ctrl_seq)
    n_settle = (
        int(math.ceil(float(settle_seconds) / float(m.opt.timestep) - 1e-12))
        if float(settle_seconds) > 0.0
        else 0
    )
    total_steps = n_steps + n_settle
    target_set = {int(np.clip(round(float(f) * n_steps), 0, n_steps)) for f in sample_fracs}
    if n_settle > 0:
        # Sample both intermediate (50%) and terminal (100%) settle states to cover settle transients
        target_set.add(n_steps + max(1, n_settle // 2))
        target_set.add(total_steps)
    target_steps = sorted(target_set)
    out: list[np.ndarray] = []
    if 0 in target_steps:
        out.append(d_sim.qpos.copy())
    next_idx = 1 if (target_steps and target_steps[0] == 0) else 0
    last_u = ctrl_seq[-1]
    for st in range(1, total_steps + 1):
        if next_idx >= len(target_steps):
            break
        d_sim.ctrl[:] = ctrl_seq[st - 1] if st <= n_steps else last_u
        mj.mj_step(m, d_sim)
        if not np.all(np.isfinite(d_sim.qpos)):
            break
        if st == target_steps[next_idx]:
            out.append(d_sim.qpos.copy())
            next_idx += 1
    return out


def _compute_robot_action_geometry(
    m: mj.MjModel,
    d: mj.MjData,
    rids: set[int],
    hand_ids: list[int],
    hand_extent_ids: list[int],
    trajectory_qpos: Sequence[np.ndarray] | None = None,
    robot_bbox: tuple[np.ndarray, np.ndarray] | None = None,
    workspace_bbox: tuple[np.ndarray, np.ndarray] | None = None,
    forward_workspace_m: float = 0.45,
) -> dict[str, Any]:
    """Compute zero-oracle robot forward axis, upper-body focus box, and manipulation action zone."""
    r_lo, r_hi = (
        (np.asarray(robot_bbox[0], dtype=np.float64), np.asarray(robot_bbox[1], dtype=np.float64))
        if robot_bbox is not None
        else compute_robot_bbox(m, d, robot_body_ids=rids)
    )
    r_height = max(0.20, float(r_hi[2] - r_lo[2]))
    torso_id = find_body_by_suffix(m, ("torso_link", "chest_link", "upper_body_link"), allowed_body_ids=rids)
    pel_id = find_body_by_suffix(m, ("pelvis", "base_link", "base"), allowed_body_ids=rids)
    is_humanoid = bool(
        (torso_id >= 0 and torso_id in rids)
        and (r_height >= 1.10 or (pel_id >= 0 and pel_id in rids and len(hand_ids) >= 2))
    )

    # Sample robot EE positions across trajectory states (or single current state) on private MjData.
    q_samples: list[np.ndarray] = (
        [np.asarray(q, dtype=np.float64) for q in trajectory_qpos if len(q) == m.nq]
        if trajectory_qpos
        else [d.qpos.copy()]
    )
    d_probe = mj.MjData(m)
    ee_samples_per_state: list[list[np.ndarray]] = []
    all_ee_pts: list[np.ndarray] = []
    all_extent_pts: list[np.ndarray] = []
    for q in q_samples:
        d_probe.qpos[:] = q
        mj.mj_forward(m, d_probe)
        st_ees = [np.asarray(d_probe.xpos[bi], dtype=np.float64).copy() for bi in hand_ids]
        if not st_ees:
            st_ees = [0.5 * (r_lo + r_hi)]
        ee_samples_per_state.append(st_ees)
        all_ee_pts.extend(st_ees)
        for bi in hand_extent_ids:
            all_extent_pts.append(np.asarray(d_probe.xpos[bi], dtype=np.float64).copy())

    ee_arr = np.asarray(all_ee_pts, dtype=np.float64)
    ee_lo = ee_arr.min(axis=0)
    ee_hi = ee_arr.max(axis=0)
    ee_mean = ee_arr.mean(axis=0)

    # Determine robot front direction (robot -> manipulation workspace) generically.
    # Find distinct arm base bodies for dual/single tabletop arms.
    arm_base_ids: list[int] = []
    for bi in sorted(rids):
        bname = (mj.mj_id2name(m, mj.mjtObj.mjOBJ_BODY, bi) or "").lower()
        if bname.endswith("base_link") or bname.endswith("_base") or bname.endswith("link0") or bname == "base":
            if int(m.body_parentid[bi]) == 0 or int(m.body_weldid[bi]) == 0 or bi == pel_id:
                arm_base_ids.append(bi)

    is_dual_tabletop = False
    if is_humanoid:
        ref_id = torso_id if torso_id >= 0 else pel_id
        robot_fwd_xy = _horizontal_unit(d.xmat[ref_id].reshape(3, 3)[:, 0])
    elif len(arm_base_ids) >= 2:
        bpts = np.asarray([d.xpos[bi] for bi in arm_base_ids], dtype=np.float64)
        base_span = float(np.max(np.linalg.norm(bpts[:, None, :2] - bpts[None, :, :2], axis=-1)))
        if base_span >= 0.35:
            is_dual_tabletop = True
            # Dual-arm workstation (e.g. ALOHA / dual Piper): find baseline normal and pick the
            # side with fewer static gantry/frame obstacles (pure ray-clearance test, zero hardcoding).
            # Find farthest pair of base points.
            i0, i1 = np.unravel_index(
                int(np.argmax(np.linalg.norm(bpts[:, None, :2] - bpts[None, :, :2], axis=-1))),
                (len(bpts), len(bpts)),
            )
            bvec = _horizontal_unit(bpts[i1] - bpts[i0])
            n_a = np.array([-bvec[1], bvec[0], 0.0], dtype=np.float64)
            n_b = -n_a
            # Probe ray clearance along n_a vs n_b from the workspace center to choose the open front!
            probe_orig = np.array([ee_mean[0], ee_mean[1], max(float(ee_mean[2]), float(bpts[:, 2].mean()) + 0.12)], dtype=np.float64)
            scores_ab = []
            for cand_n in (n_a, n_b):
                clr = 0.0
                for ang in (-25.0, 0.0, 25.0):
                    ar = math.radians(ang)
                    ca, sa = math.cos(ar), math.sin(ar)
                    rn = np.array([ca * cand_n[0] - sa * cand_n[1], sa * cand_n[0] + ca * cand_n[1], 0.25], dtype=np.float64)
                    hd, _, _ = _first_occluder_on_ray(
                        m, d, probe_orig, rn, 1.35, rids, include_robot_self=False, start_margin=0.08, end_margin=0.0
                    )
                    clr += 1.35 if hd is None else float(hd)
                scores_ab.append(clr)
            robot_fwd_xy = n_a if scores_ab[0] >= scores_ab[1] else n_b
        else:
            bmid = bpts.mean(axis=0)
            robot_fwd_xy = _horizontal_unit(ee_mean - bmid)
    elif arm_base_ids:
        bmid = np.asarray(d.xpos[arm_base_ids[0]], dtype=np.float64)
        diff_xy = ee_mean - bmid
        if float(np.linalg.norm(diff_xy[:2])) >= 0.06:
            robot_fwd_xy = _horizontal_unit(diff_xy)
        else:
            robot_fwd_xy = _horizontal_unit(d.xmat[arm_base_ids[0]].reshape(3, 3)[:, 0])
    elif pel_id >= 0:
        robot_fwd_xy = _horizontal_unit(d.xmat[pel_id].reshape(3, 3)[:, 0])
    else:
        robot_fwd_xy = np.array([0.0, 1.0, 0.0], dtype=np.float64)

    # Upper-body / arm focus bounding box (for tall humanoids, do not waste half the frame on shins/floor).
    upper_lo = r_lo.copy()
    upper_hi = r_hi.copy()
    if is_humanoid:
        pel_z = float(d.xpos[pel_id, 2]) if pel_id >= 0 else float(r_lo[2] + 0.50 * r_height)
        upper_lo[2] = max(float(r_lo[2]), min(pel_z - 0.12, float(ee_lo[2]) - 0.14))

    # Manipulation Action Zone (MAZ): multi-timestamp EE envelope + compact tabletop pad ahead of robot.
    if all_extent_pts:
        ext_arr = np.asarray(all_extent_pts, dtype=np.float64)
        maz_lo = np.minimum(ee_lo, ext_arr.min(axis=0))
        maz_hi = np.maximum(ee_hi, ext_arr.max(axis=0))
    else:
        maz_lo = ee_lo.copy()
        maz_hi = ee_hi.copy()

    if is_humanoid:
        # Include chest-front tabletop zone ahead of torso (strictly robot-relative, zero free-body oracle).
        tpos = np.asarray(d.xpos[torso_id], dtype=np.float64)
        front_tbl = tpos + np.array([robot_fwd_xy[0] * min(0.42, forward_workspace_m), robot_fwd_xy[1] * min(0.42, forward_workspace_m), -0.08])
        maz_lo = np.minimum(maz_lo, front_tbl - np.array([0.16, 0.16, 0.08]))
        maz_hi = np.maximum(maz_hi, front_tbl + np.array([0.16, 0.16, 0.10]))
    else:
        ee_span = float(np.linalg.norm(ee_hi - ee_lo))
        pad_xy = float(np.clip(0.18 * ee_span + 0.06, 0.08, 0.14))
        pad_z_lo = float(np.clip(0.14 * ee_span + 0.05, 0.06, 0.10))
        pad_z_hi = float(np.clip(0.10 * ee_span + 0.04, 0.05, 0.08))
        maz_lo = maz_lo - np.array([pad_xy, pad_xy, pad_z_lo])
        maz_hi = maz_hi + np.array([pad_xy, pad_xy, pad_z_hi])
        maz_lo[2] = max(float(r_lo[2]) - 0.04, float(maz_lo[2]))

    if workspace_bbox is not None:
        wb_lo = np.asarray(workspace_bbox[0], dtype=np.float64)
        wb_hi = np.asarray(workspace_bbox[1], dtype=np.float64)
        w_lo = np.minimum(upper_lo, wb_lo)
        w_hi = np.maximum(upper_hi, wb_hi)
        maz_lo = np.minimum(maz_lo, wb_lo)
        maz_hi = np.maximum(maz_hi, wb_hi)
    else:
        w_lo = np.minimum(upper_lo, maz_lo)
        w_hi = np.maximum(upper_hi, maz_hi)

    # Bias manipulation center slightly toward lower (working-height) EE poses when an arm
    # starts/ends parked high at home (e.g. Franka arm_home vs tabletop grasp poses).
    if len(ee_arr) >= 3 and not is_humanoid:
        z_med = float(np.median(ee_arr[:, 2]))
        low_pts = ee_arr[ee_arr[:, 2] <= z_med + 0.04]
        work_center = low_pts.mean(axis=0) if len(low_pts) > 0 else ee_mean
        maz_center = 0.55 * (0.5 * (maz_lo + maz_hi)) + 0.45 * work_center
    else:
        maz_center = 0.5 * (maz_lo + maz_hi)
    upper_center = 0.5 * (upper_lo + upper_hi)
    # Focus lookat squarely on the manipulation zone blended with upper robot context.
    if is_humanoid:
        lookat = np.array(
            [
                0.74 * maz_center[0] + 0.26 * upper_center[0],
                0.74 * maz_center[1] + 0.26 * upper_center[1],
                0.70 * maz_center[2] + 0.30 * upper_center[2],
            ],
            dtype=np.float64,
        )
    else:
        lookat = np.array(
            [
                0.80 * maz_center[0] + 0.20 * upper_center[0],
                0.80 * maz_center[1] + 0.20 * upper_center[1],
                0.74 * maz_center[2] + 0.26 * upper_center[2],
            ],
            dtype=np.float64,
        )

    return {
        "r_lo": r_lo,
        "r_hi": r_hi,
        "r_height": r_height,
        "upper_lo": upper_lo,
        "upper_hi": upper_hi,
        "upper_height": max(0.22, float(upper_hi[2] - upper_lo[2])),
        "maz_lo": maz_lo,
        "maz_hi": maz_hi,
        "maz_center": maz_center,
        "w_lo": w_lo,
        "w_hi": w_hi,
        "lookat": lookat,
        "robot_fwd_xy": robot_fwd_xy,
        "is_humanoid": is_humanoid,
        "is_dual_tabletop": is_dual_tabletop,
        "q_samples": q_samples,
        "ee_samples_per_state": ee_samples_per_state,
        "all_ee_arr": ee_arr,
        "hand_extent_set": set(hand_extent_ids) | set(hand_ids),
    }


def _has_camera_lens_clearance(
    m: mj.MjModel,
    d: mj.MjData,
    cam_pos: np.ndarray,
    robot_body_ids: set[int],
    clearance_m: float = 0.22,
) -> bool:
    """Exact analytic surface clearance from ``cam_pos`` to ALL static opaque scene geoms (zero ray gaps).

    Checks exact perpendicular distance to non-floor planes and exact surface distance to
    spheres, boxes, capsules, cylinders, and triangle meshes (with exact triangle-AABB pre-filter),
    honoring the full requested ``clearance_m``.
    """
    clr = float(clearance_m)
    if clr <= 0.0:
        return True
    cam_p = np.asarray(cam_pos, dtype=np.float64)
    for gid in range(m.ngeom):
        if int(m.geom_group[gid]) > 2:
            continue
        bi = int(m.geom_bodyid[gid])
        if bi in robot_body_ids:
            continue
        if int(m.body_weldid[bi]) != 0:
            continue
        if not _is_geom_opaque(m, gid):
            continue
        gtype = int(m.geom_type[gid])
        g_pos = np.asarray(d.geom_xpos[gid], dtype=np.float64)
        g_mat = d.geom_xmat[gid].reshape(3, 3)
        if gtype == int(mj.mjtGeom.mjGEOM_PLANE):
            pnorm = g_mat[:, 2]
            pdist = abs(float(np.dot(cam_p - g_pos, pnorm)))
            if pdist < clr:
                return False
            continue
        rbound = float(m.geom_rbound[gid])
        cdist = float(np.linalg.norm(cam_p - g_pos))
        if cdist - rbound >= clr:
            continue
        if gtype == int(mj.mjtGeom.mjGEOM_MESH):
            mid = int(m.geom_dataid[gid])
            if 0 <= mid < m.nmesh:
                va = int(m.mesh_vertadr[mid])
                vn = int(m.mesh_vertnum[mid])
                fa = int(m.mesh_faceadr[mid])
                fn = int(m.mesh_facenum[mid])
                if vn > 0 and fn > 0:
                    local_cam = g_mat.T @ (cam_p - g_pos)
                    verts = np.asarray(m.mesh_vert[va : va + vn], dtype=np.float64)
                    faces = np.asarray(m.mesh_face[fa : fa + fn], dtype=np.int32)
                    if faces.ndim == 2 and faces.shape[1] == 3 and int(faces.max()) < vn:
                        # Exact triangle AABB cull: a triangle cannot be within `clr` if its AABB is > clr away
                        tri_v = verts[faces]
                        t_lo = tri_v.min(axis=1)
                        t_hi = tri_v.max(axis=1)
                        cand_mask = np.all((local_cam[None, :] >= t_lo - clr) & (local_cam[None, :] <= t_hi + clr), axis=1)
                        if not np.any(cand_mask):
                            continue
                        sd = _point_to_triangles_min_dist(local_cam, verts, faces[cand_mask])
                        if sd < clr:
                            return False
                        continue
        sd = _geom_surface_dist_to_point(m, g_pos, g_mat, gid, cam_p)
        if sd < clr:
            return False
    return True


def evaluate_action_camera_view(
    m: mj.MjModel,
    d: mj.MjData,
    cam_pos: np.ndarray,
    view_dir: np.ndarray,
    fovy_deg: float,
    aspect: float,
    *,
    robot_body_ids: set[int] | None = None,
    trajectory_qpos: Sequence[np.ndarray] | None = None,
    action_geom: dict[str, Any] | None = None,
    wall_clearance_m: float = 0.22,
    view_up: np.ndarray | None = None,
) -> dict[str, Any]:
    """Audit any 3rd-person camera across sampled robot states for occlusion, exact surface lens clearance, and framing."""
    rids = _validate_robot_body_ids(m, robot_body_ids)
    hand_ids = discover_hand_body_ids(m, robot_body_ids=rids)
    hand_ext_ids = discover_hand_extent_body_ids(m, robot_body_ids=rids, hand_body_ids=hand_ids)
    geom = (
        action_geom
        if action_geom is not None
        else _compute_robot_action_geometry(
            m, d, rids, hand_ids, hand_ext_ids, trajectory_qpos=trajectory_qpos
        )
    )

    cam_p = np.asarray(cam_pos, dtype=np.float64)
    vdir = _unit(np.asarray(view_dir, dtype=np.float64))
    right, _ = _camera_right_up(vdir, view_up=view_up)

    q_samples: list[np.ndarray] = geom["q_samples"]
    ee_per_state: list[list[np.ndarray]] = geom["ee_samples_per_state"]
    ignore_ee = geom["hand_extent_set"]
    maz_center = geom["maz_center"]
    is_humanoid = bool(geom["is_humanoid"])
    robot_fwd_xy = geom["robot_fwd_xy"]

    d_probe = mj.MjData(m)
    static_occ = 0
    robot_self_occ = 0
    center_static_blocked = False
    center_self_blocked = False
    total_rays = 0
    blockers: list[str] = []
    seen_blockers: set[str] = set()

    for q, st_ees in zip(q_samples, ee_per_state):
        d_probe.qpos[:] = q
        mj.mj_forward(m, d_probe)
        ee_mid = np.mean(np.asarray(st_ees, dtype=np.float64), axis=0)
        # Probe points spanning the manipulation core + slight lateral offsets (catches thin gantry posts)
        # + tabletop contact height just below active wrists.
        probes: list[tuple[np.ndarray, bool]] = [
            (maz_center + np.array([0.0, 0.0, 0.02]), True),
            (ee_mid, True),
            (ee_mid + np.array([0.0, 0.0, -0.05]), False),
            (maz_center + 0.10 * right + np.array([0.0, 0.0, 0.03]), False),
            (maz_center - 0.10 * right + np.array([0.0, 0.0, 0.03]), False),
        ]
        for ep in st_ees[:2]:
            if float(np.linalg.norm(ep - ee_mid)) > 0.06:
                probes.append((ep, False))

        for pt, is_center in probes:
            total_rays += 1
            vec = pt - cam_p
            rlen = float(np.linalg.norm(vec))
            if rlen < 0.15:
                static_occ += 1
                if is_center:
                    center_static_blocked = True
                continue
            hd, gname, kind = _first_occluder_on_ray(
                m,
                d_probe,
                cam_p,
                vec,
                rlen,
                rids,
                ignore_body_ids=ignore_ee,
                include_robot_self=True,
                ignore_free_bodies=True,
                start_margin=0.04,
                end_margin=min(0.10, 0.15 * rlen),
            )
            if hd is None:
                # Reverse ray catches single-sided walls / inside-out room shells.
                rhd, rgname, rkind = _first_occluder_on_ray(
                    m,
                    d_probe,
                    pt,
                    -vec,
                    rlen,
                    rids,
                    ignore_body_ids=ignore_ee,
                    include_robot_self=True,
                    ignore_free_bodies=True,
                    start_margin=min(0.12, 0.16 * rlen),
                    end_margin=0.03,
                )
                if rhd is not None:
                    hd, gname, kind = rhd, rgname, rkind
            if hd is not None:
                if kind == "robot_self":
                    robot_self_occ += 1
                    if is_center:
                        center_self_blocked = True
                else:
                    static_occ += 1
                    if is_center:
                        center_static_blocked = True
                if gname and gname not in seen_blockers:
                    seen_blockers.add(gname)
                    blockers.append(gname)

    lens_clear = _has_camera_lens_clearance(m, d, cam_p, rids, clearance_m=float(wall_clearance_m))

    # Projection & framing quality across ALL sampled EE points + MAZ + upper robot (respecting view_up roll).
    all_ee_arr = geom["all_ee_arr"]
    u_ee, v_ee, ok_ee = _project_points_ndc(
        cam_p, vdir, fovy_deg, aspect, all_ee_arr, min_depth=0.12, view_up=view_up
    )
    ee_in_frame = np.logical_and(ok_ee, np.logical_and(np.abs(u_ee) <= 0.92, np.abs(v_ee) <= 0.92))
    ee_in_frame_ratio = float(np.mean(ee_in_frame)) if len(ee_in_frame) else 0.0

    mu0, mu1, mv0, mv1, m_ok = _project_bbox_extents(
        cam_p, vdir, fovy_deg, aspect, _bbox_corners(geom["maz_lo"], geom["maz_hi"]), view_up=view_up
    )
    maz_w_frac = float(0.5 * (mu1 - mu0)) if m_ok else 0.0
    maz_h_frac = float(0.5 * (mv1 - mv0)) if m_ok else 0.0

    uu0, uu1, uv0, uv1, u_ok = _project_bbox_extents(
        cam_p, vdir, fovy_deg, aspect, _bbox_corners(geom["upper_lo"], geom["upper_hi"]), view_up=view_up
    )
    upper_center = 0.5 * (geom["upper_lo"] + geom["upper_hi"])
    upper_spine = np.array(
        [[upper_center[0], upper_center[1], geom["upper_lo"][2]], [upper_center[0], upper_center[1], geom["upper_hi"][2]]],
        dtype=np.float64,
    )
    _, _, sv0, sv1, s_ok = _project_bbox_extents(
        cam_p, vdir, fovy_deg, aspect, upper_spine, view_up=view_up
    )
    upper_h_frac = float(0.5 * (sv1 - sv0)) if s_ok else 0.0

    cam_from_look = _horizontal_unit(cam_p - geom["lookat"])
    front_align = float(np.dot(cam_from_look[:2], robot_fwd_xy[:2]))

    total_occ = static_occ + robot_self_occ
    static_ratio = static_occ / max(1, total_rays)
    self_ratio = robot_self_occ / max(1, total_rays)
    occ_ratio = total_occ / max(1, total_rays)
    central_blocked = bool(center_static_blocked or center_self_blocked)

    reasons: list[str] = []
    if not lens_clear:
        reasons.append("lens_too_close")
    if center_static_blocked or static_ratio >= 0.20:
        reasons.append("static_occluded")
    if center_self_blocked or self_ratio >= 0.20:
        reasons.append("robot_torso_occluded")
    if is_humanoid and front_align < -0.25:
        reasons.append("behind_humanoid_back")
    if ee_in_frame_ratio < 0.80:
        reasons.append("ee_clipped_out_of_frame")
    if max(maz_w_frac, maz_h_frac) < 0.11 and upper_h_frac < 0.16:
        reasons.append("framing_too_distant")

    return {
        "acceptable": len(reasons) == 0,
        "rejection_reasons": reasons,
        "lens_clear": bool(lens_clear),
        "center_static_blocked": bool(center_static_blocked),
        "center_self_blocked": bool(center_self_blocked),
        "central_probe_occluded": central_blocked,
        "occluded": bool(center_static_blocked or static_ratio >= 0.20 or center_self_blocked or self_ratio >= 0.20),
        "static_occluded_rays": int(static_occ),
        "robot_self_occluded_rays": int(robot_self_occ),
        "occluded_rays": int(total_occ),
        "total_rays": int(total_rays),
        "static_occluded_ratio": round(static_ratio, 4),
        "robot_self_occluded_ratio": round(self_ratio, 4),
        "occluded_ray_ratio": round(occ_ratio, 4),
        "occluding_geoms": blockers,
        "front_align": round(front_align, 4),
        "ee_in_frame_ratio": round(ee_in_frame_ratio, 4),
        "maz_width_frac": round(maz_w_frac, 4),
        "maz_height_frac": round(maz_h_frac, 4),
        "upper_robot_height_frac": round(upper_h_frac, 4),
        "upper_robot_clipped": bool((not u_ok) or uu0 < -0.96 or uu1 > 0.96 or uv0 < -0.96 or uv1 > 0.96),
        "sampled_states_count": len(q_samples),
    }


def auto_frame_action_camera(
    m: mj.MjModel,
    d: mj.MjData,
    *,
    robot_bbox: tuple[np.ndarray, np.ndarray] | None = None,
    workspace_bbox: tuple[np.ndarray, np.ndarray] | None = None,
    target_height_frac: float = 0.58,
    height_frac_range: tuple[float, float] = (0.40, 0.74),
    fovy_deg: float = 48.0,
    aspect: float = 4.0 / 3.0,
    preferred_azimuth_deg: float | None = None,
    candidate_elevations_deg: Sequence[float] = (-32.0, -26.0, -38.0, -22.0),
    azimuth_step_deg: float = 15.0,
    frame_margin: float = 0.06,
    wall_clearance_m: float = 0.25,
    min_cam_z_m: float = 0.45,
    forward_workspace_m: float = 0.45,
    robot_body_ids: set[int] | None = None,
    trajectory_qpos: Sequence[np.ndarray] | None = None,
) -> tuple[mj.MjvCamera, dict[str, Any]]:
    """Automatically place an unobstructed front-3/4 ``mjCAMERA_FREE`` focusing on the manipulation zone.

    Strictly zero-oracle (never reads non-robot free-body positions or task goals) and checks
    BOTH static scene obstacles (walls, shelves, gantry posts) AND robot self-occlusion
    (humanoid torso/back/base blocking the hands/tabletop) across sampled trajectory states.
    """
    elevations = tuple(float(e) for e in candidate_elevations_deg)
    if len(elevations) == 0:
        raise ValueError("candidate_elevations_deg must be non-empty")
    if not all(math.isfinite(e) and -89.0 <= e <= 89.0 for e in elevations):
        raise ValueError(f"candidate_elevations_deg entries must be finite in [-89, 89], got {elevations!r}")
    candidate_elevations_deg = elevations
    if not (math.isfinite(fovy_deg) and 1.0 <= fovy_deg <= 170.0):
        raise ValueError(f"fovy_deg must be finite in [1, 170], got {fovy_deg!r}")
    if not (math.isfinite(aspect) and aspect > 0.0):
        raise ValueError(f"aspect must be finite and > 0, got {aspect!r}")
    if not (math.isfinite(target_height_frac) and 0.05 <= target_height_frac <= 0.99):
        raise ValueError(f"target_height_frac must be finite in [0.05, 0.99], got {target_height_frac!r}")
    if len(height_frac_range) != 2 or not (0.0 < height_frac_range[0] <= height_frac_range[1] <= 1.5):
        raise ValueError(f"height_frac_range must be a valid (lo, hi) pair, got {height_frac_range!r}")

    rids = _validate_robot_body_ids(m, robot_body_ids)
    hand_ids = discover_hand_body_ids(m, robot_body_ids=rids)
    hand_ext_ids = discover_hand_extent_body_ids(m, robot_body_ids=rids, hand_body_ids=hand_ids)
    geom = _compute_robot_action_geometry(
        m,
        d,
        rids,
        hand_ids,
        hand_ext_ids,
        trajectory_qpos=trajectory_qpos,
        robot_bbox=robot_bbox,
        workspace_bbox=workspace_bbox,
        forward_workspace_m=forward_workspace_m,
    )

    r_lo, r_hi = geom["r_lo"], geom["r_hi"]
    u_lo, u_hi = geom["upper_lo"], geom["upper_hi"]
    w_lo, w_hi = geom["w_lo"], geom["w_hi"]
    maz_lo, maz_hi = geom["maz_lo"], geom["maz_hi"]
    lookat = geom["lookat"]
    robot_fwd_xy = geom["robot_fwd_xy"]
    is_humanoid = bool(geom["is_humanoid"])

    u_height = geom["upper_height"]
    u_corners = _bbox_corners(u_lo, u_hi)
    w_corners = _bbox_corners(w_lo, w_hi)
    maz_corners = _bbox_corners(maz_lo, maz_hi)
    u_center = 0.5 * (u_lo + u_hi)
    u_spine = np.array(
        [[u_center[0], u_center[1], u_lo[2]], [u_center[0], u_center[1], u_hi[2]]],
        dtype=np.float64,
    )

    # Robot-centric front-oblique 3/4 azimuths!
    # In MuJoCo free-camera convention, view_dir points FROM camera TOWARD lookat,
    # so a camera positioned at angle (robot_fwd_yaw + off) around lookat has
    # azimuth = (robot_fwd_yaw + off + 180) mod 360.
    fwd_yaw_deg = float(np.rad2deg(math.atan2(float(robot_fwd_xy[1]), float(robot_fwd_xy[0]))))
    front_view_az = float((fwd_yaw_deg + 180.0 + 180.0) % 360.0 - 180.0)

    main_az_cam_side: float | None = None
    main_id = mj.mj_name2id(m, mj.mjtObj.mjOBJ_CAMERA, "main_cam")
    if main_id >= 0:
        mv = np.asarray(d.cam_xpos[main_id], dtype=np.float64) - lookat
        if float(np.linalg.norm(mv[:2])) > 0.05:
            main_az_cam_side = float(np.rad2deg(math.atan2(float(mv[1]), float(mv[0]))))

    if preferred_azimuth_deg is not None:
        base_az = float((preferred_azimuth_deg + 180.0) % 360.0 - 180.0)
        step = max(5.0, float(azimuth_step_deg))
        n_az = int(round(360.0 / step))
        az_candidates = [base_az]
        for k in range(1, n_az // 2 + 1):
            az_candidates.append(float((base_az + k * step + 180.0) % 360.0 - 180.0))
            if k * step < 180.0:
                az_candidates.append(float((base_az - k * step + 180.0) % 360.0 - 180.0))
    else:
        # Priority order: oblique front-3/4 (+/-45, +/-60, +/-35, +/-75, +/-90, +/-25), then side-rear.
        rel_cam_offsets = (
            45.0, -45.0, 60.0, -60.0, 35.0, -35.0, 75.0, -75.0,
            90.0, -90.0, 20.0, -20.0, 105.0, -105.0, 125.0, -125.0,
            0.0, 150.0, -150.0, 180.0,
        )
        az_candidates = [float((front_view_az + off + 180.0) % 360.0 - 180.0) for off in rel_cam_offsets]

    tan_y = math.tan(math.radians(fovy_deg) * 0.5)
    tan_x = tan_y * aspect
    frac_lo, frac_hi = height_frac_range
    # Compute focus distance from upper-body height AND manipulation zone extent (tighter than whole room).
    maz_span = max(0.28, float(np.linalg.norm(maz_hi - maz_lo)))
    dist_nom_u = (0.5 * u_height) / max(0.05, target_height_frac * tan_y)
    dist_nom_m = (0.5 * maz_span) / max(0.05, 0.62 * tan_y)
    max_nom = 2.05 if is_humanoid else 1.85
    dist_nom = float(np.clip(max(dist_nom_u, dist_nom_m), 0.82, max_nom))
    dist_min = float(np.clip(min(dist_nom_u, dist_nom_m) * 0.78, 0.82, dist_nom))
    dist_max = float(np.clip((0.5 * u_height) / max(0.05, frac_lo * tan_y), dist_nom, 2.35))

    best_acc_score = -1e18
    best_acceptable: tuple[float, float, float, dict[str, Any]] | None = None
    best_rej_score = -1e18
    best_rejected: tuple[float, float, float, dict[str, Any]] | None = None

    for az in az_candidates:
        az_r = math.radians(az)
        for el in candidate_elevations_deg:
            el_r = math.radians(float(el))
            # view_dir points FROM camera TOWARD lookat.
            vdir = np.array(
                [math.cos(el_r) * math.cos(az_r), math.cos(el_r) * math.sin(az_r), math.sin(el_r)],
                dtype=np.float64,
            )
            back_dir = -vdir
            right, up = dir_to_xyaxes(vdir)

            # Fit both manipulation action zone and upper robot comfortably inside viewport.
            usable_m = max(0.55, 1.0 - frame_margin)
            req_d_maz = dist_min
            for p_rel in (maz_corners - lookat[None, :]):
                z_off = float(np.dot(p_rel, vdir))
                u_abs = abs(float(np.dot(p_rel, right)))
                v_abs = abs(float(np.dot(p_rel, up)))
                req_d_maz = max(req_d_maz, u_abs / (usable_m * tan_x) - z_off, v_abs / (usable_m * tan_y) - z_off)

            req_d_all = req_d_maz
            for p_rel in (w_corners - lookat[None, :]):
                z_off = float(np.dot(p_rel, vdir))
                u_abs = abs(float(np.dot(p_rel, right)))
                v_abs = abs(float(np.dot(p_rel, up)))
                req_d_all = max(req_d_all, u_abs / (usable_m * tan_x) - z_off, v_abs / (usable_m * tan_y) - z_off)

            cand_dists = sorted(
                {
                    round(float(np.clip(req_d_maz * 1.06, dist_min, dist_max)), 3),
                    round(float(np.clip(req_d_all, dist_min, dist_max)), 3),
                    round(float(dist_nom), 3),
                }
            )
            for dist in cand_dists:
                pulled_in = False
                wall_geom: str | None = None
                hit_d, hit_g, _ = _first_occluder_on_ray(
                    m,
                    d,
                    lookat,
                    back_dir,
                    dist + wall_clearance_m,
                    rids,
                    include_robot_self=False,
                    ignore_free_bodies=True,
                    start_margin=0.06,
                    end_margin=0.0,
                )
                if hit_d is not None:
                    new_d = hit_d - wall_clearance_m
                    if new_d < 0.82:
                        continue
                    dist = min(dist, new_d)
                    pulled_in = True
                    wall_geom = hit_g

                cam_pos = lookat + dist * back_dir
                if cam_pos[2] < min_cam_z_m:
                    continue

                ev = evaluate_action_camera_view(
                    m,
                    d,
                    cam_pos,
                    vdir,
                    fovy_deg,
                    aspect,
                    robot_body_ids=rids,
                    action_geom=geom,
                    wall_clearance_m=wall_clearance_m,
                )

                uu0, uu1, uv0, uv1, u_ok = _project_bbox_extents(cam_pos, vdir, fovy_deg, aspect, u_corners)
                if not u_ok:
                    continue
                _, _, sv0, sv1, s_ok = _project_bbox_extents(cam_pos, vdir, fovy_deg, aspect, u_spine)
                if not s_ok:
                    continue
                mu0, mu1, mv0, mv1, m_ok = _project_bbox_extents(cam_pos, vdir, fovy_deg, aspect, maz_corners)

                h_frac = 0.5 * (sv1 - sv0)
                maz_extent = max(ev["maz_width_frac"], ev["maz_height_frac"])
                u_clip = (
                    max(0.0, (-1.0 + frame_margin) - uu0)
                    + max(0.0, uu1 - (1.0 - frame_margin))
                    + max(0.0, (-1.0 + frame_margin) - uv0)
                    + max(0.0, uv1 - (1.0 - frame_margin))
                )
                m_clip = (
                    (
                        max(0.0, (-1.0 + 0.5 * frame_margin) - mu0)
                        + max(0.0, mu1 - (1.0 - 0.5 * frame_margin))
                        + max(0.0, (-1.0 + 0.5 * frame_margin) - mv0)
                        + max(0.0, mv1 - (1.0 - 0.5 * frame_margin))
                    )
                    if m_ok
                    else 2.0
                )

                band_pen = max(0.0, frac_lo - h_frac) + max(0.0, h_frac - frac_hi)
                front_align = float(ev["front_align"])  # +1 = camera in front of robot looking at hands/chest
                # Prefer oblique front-3/4 (~35-70 deg off front axis) over dead-center front or behind-back!
                cam_side_az = float(np.rad2deg(math.atan2(float(back_dir[1]), float(back_dir[0]))))
                off_from_front = abs(_angle_diff_deg(cam_side_az, fwd_yaw_deg))
                oblique_bonus = max(0.0, 1.0 - abs(off_from_front - 50.0) / 55.0)
                rear_penalty = 40.0 if (is_humanoid and front_align < -0.15) else (12.0 if front_align < -0.35 else 0.0)

                az_sep_bonus = 0.0
                if main_az_cam_side is not None:
                    sep = abs(_angle_diff_deg(cam_side_az, main_az_cam_side))
                    az_sep_bonus = min(sep, 75.0) / 75.0

                pref_pen = (
                    abs(_angle_diff_deg(az, preferred_azimuth_deg)) / 180.0
                    if preferred_azimuth_deg is not None
                    else 0.0
                )
                el_pen = abs(float(el) - float(candidate_elevations_deg[0])) / 45.0
                # Reward steeper 3/4 downward viewing angles (-28..-36 deg) that look cleanly over table
                # rims and into plates/bowls/boxes instead of low side-on views.
                tabletop_el_bonus = max(0.0, 1.0 - abs(float(el) - (-32.0)) / 14.0)
                ee_clip_ratio = 1.0 - float(ev["ee_in_frame_ratio"])

                score = (
                    -160.0 * float(ev["static_occluded_ratio"])
                    - 140.0 * float(ev["robot_self_occluded_ratio"])
                    - (80.0 if ev["central_probe_occluded"] else 0.0)
                    - (80.0 if not ev["lens_clear"] else 0.0)
                    - 65.0 * ee_clip_ratio
                    - 42.0 * m_clip
                    - 18.0 * u_clip
                    - 20.0 * band_pen
                    - 7.0 * abs(h_frac - target_height_frac)
                    - 12.0 * abs(maz_extent - 0.62)
                    + 12.0 * front_align
                    + 4.5 * oblique_bonus
                    + 3.5 * tabletop_el_bonus
                    + 2.0 * az_sep_bonus
                    - rear_penalty
                    - 1.8 * pref_pen
                    - 0.4 * el_pen
                    - (0.5 if pulled_in else 0.0)
                )

                cand_info = {
                    "acceptable": bool(ev["acceptable"]),
                    "rejection_reasons": list(ev["rejection_reasons"]),
                    "lens_clear": bool(ev["lens_clear"]),
                    "center_static_blocked": bool(ev["center_static_blocked"]),
                    "center_self_blocked": bool(ev["center_self_blocked"]),
                    "central_probe_occluded": bool(ev["central_probe_occluded"]),
                    "fallback": not bool(ev["acceptable"]),
                    "cam_pos": cam_pos.round(4).tolist(),
                    "lookat": lookat.round(4).tolist(),
                    "distance_m": round(dist, 4),
                    "azimuth_deg": round(az, 2),
                    "elevation_deg": round(float(el), 2),
                    "fovy_deg": float(fovy_deg),
                    "estimated_robot_height_frac": round(h_frac, 4),
                    "robot_clipped": bool(u_clip > 0.0),
                    "workspace_clipped": bool(m_clip > 0.0),
                    "occluded_rays": int(ev["occluded_rays"]),
                    "static_occluded_rays": int(ev["static_occluded_rays"]),
                    "robot_self_occluded_rays": int(ev["robot_self_occluded_rays"]),
                    "total_rays": int(ev["total_rays"]),
                    "occluded_ray_ratio": float(ev["occluded_ray_ratio"]),
                    "static_occluded_ratio": float(ev["static_occluded_ratio"]),
                    "robot_self_occluded_ratio": float(ev["robot_self_occluded_ratio"]),
                    "occluding_geoms": list(ev["occluding_geoms"]),
                    "front_align": float(ev["front_align"]),
                    "ee_in_frame_ratio": float(ev["ee_in_frame_ratio"]),
                    "maz_width_frac": float(ev["maz_width_frac"]),
                    "maz_height_frac": float(ev["maz_height_frac"]),
                    "sampled_states_count": int(ev["sampled_states_count"]),
                    "is_humanoid": is_humanoid,
                    "pulled_in_by_wall": bool(pulled_in),
                    "wall_geom": wall_geom,
                    "score": round(score, 4),
                    "robot_bbox": [r_lo.round(4).tolist(), r_hi.round(4).tolist()],
                    "workspace_bbox": [w_lo.round(4).tolist(), w_hi.round(4).tolist()],
                    "manipulation_bbox": [maz_lo.round(4).tolist(), maz_hi.round(4).tolist()],
                }

                # Strictly filter through the full acceptance predicate before ranking!
                if ev["acceptable"]:
                    if score > best_acc_score:
                        best_acc_score = score
                        best_acceptable = (az, float(el), dist, cand_info)
                else:
                    if score > best_rej_score:
                        best_rej_score = score
                        best_rejected = (az, float(el), dist, cand_info)

    if best_acceptable is not None:
        az, el, dist, info = best_acceptable
    elif best_rejected is not None:
        az, el, dist, info = best_rejected
        info["fallback"] = True
        info["acceptable"] = False
    else:
        az = float(preferred_azimuth_deg if preferred_azimuth_deg is not None else (front_view_az + 45.0))
        az = float((az + 180.0) % 360.0 - 180.0)
        el = float(candidate_elevations_deg[0])
        dist = float(dist_nom)
        az_r, el_r = math.radians(az), math.radians(el)
        vdir = np.array([math.cos(el_r) * math.cos(az_r), math.cos(el_r) * math.sin(az_r), math.sin(el_r)])
        cam_pos = lookat - dist * vdir
        ev = evaluate_action_camera_view(
            m,
            d,
            cam_pos,
            vdir,
            fovy_deg,
            aspect,
            robot_body_ids=rids,
            action_geom=geom,
            wall_clearance_m=wall_clearance_m,
        )
        info = {
            "acceptable": False,
            "rejection_reasons": list(ev["rejection_reasons"]) or ["no_valid_candidate_in_search_grid"],
            "lens_clear": bool(ev["lens_clear"]),
            "center_static_blocked": bool(ev["center_static_blocked"]),
            "center_self_blocked": bool(ev["center_self_blocked"]),
            "central_probe_occluded": bool(ev["central_probe_occluded"]),
            "cam_pos": cam_pos.round(4).tolist(),
            "lookat": lookat.round(4).tolist(),
            "distance_m": round(dist, 4),
            "azimuth_deg": round(az, 2),
            "elevation_deg": round(el, 2),
            "fovy_deg": float(fovy_deg),
            "estimated_robot_height_frac": ev["upper_robot_height_frac"],
            "occluded_rays": int(ev["occluded_rays"]),
            "static_occluded_rays": int(ev["static_occluded_rays"]),
            "robot_self_occluded_rays": int(ev["robot_self_occluded_rays"]),
            "total_rays": int(ev["total_rays"]),
            "occluded_ray_ratio": float(ev["occluded_ray_ratio"]),
            "static_occluded_ratio": float(ev["static_occluded_ratio"]),
            "robot_self_occluded_ratio": float(ev["robot_self_occluded_ratio"]),
            "occluding_geoms": list(ev["occluding_geoms"]),
            "front_align": float(ev["front_align"]),
            "ee_in_frame_ratio": float(ev["ee_in_frame_ratio"]),
            "maz_width_frac": float(ev["maz_width_frac"]),
            "maz_height_frac": float(ev["maz_height_frac"]),
            "sampled_states_count": int(ev["sampled_states_count"]),
            "is_humanoid": is_humanoid,
            "fallback": True,
        }

    cam = mj.MjvCamera()
    mj.mjv_defaultCamera(cam)
    cam.type = mj.mjtCamera.mjCAMERA_FREE
    cam.lookat[:] = lookat
    cam.distance = dist
    cam.azimuth = az
    cam.elevation = el

    az_r, el_r = math.radians(az), math.radians(el)
    vdir = np.array([math.cos(el_r) * math.cos(az_r), math.cos(el_r) * math.sin(az_r), math.sin(el_r)])
    right, up = dir_to_xyaxes(vdir)
    info["xyaxes"] = [round(float(x), 6) for x in (*right, *up)]
    return cam, info
