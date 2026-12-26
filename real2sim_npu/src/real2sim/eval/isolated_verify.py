"""Completely independent offline physics replay & multi-view verification for frozen control packages.

Reads ONLY the frozen scene XML + frozen ctrl.npz. Runs pure mj_step with zero external forces,
zero state teleportation, and appends a mandatory 3.0-second post-action settling window.
Measures penetration, free-body displacements, settling drift, robot balance, and renders
main + action videos.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import os
import subprocess
from pathlib import Path
from typing import Any

import cv2
import mujoco as mj
import numpy as np


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _body_children_map(m: mj.MjModel) -> dict[int, list[int]]:
    children: dict[int, list[int]] = {bi: [] for bi in range(m.nbody)}
    for bi in range(1, m.nbody):
        children[int(m.body_parentid[bi])].append(bi)
    return children


def _body_subtree(children: dict[int, list[int]], root_b: int) -> set[int]:
    out: set[int] = set()
    stack = [root_b]
    while stack:
        cur = stack.pop()
        if cur not in out:
            out.add(cur)
            stack.extend(children.get(cur, ()))
    return out


def _actuated_joint_ids(m: mj.MjModel) -> set[int]:
    actuated: set[int] = set()
    for ai in range(m.nu):
        trntype = int(m.actuator_trntype[ai])
        if trntype in (int(mj.mjtTrn.mjTRN_JOINT), int(mj.mjtTrn.mjTRN_JOINTINPARENT)):
            jid = int(m.actuator_trnid[ai, 0])
            if 0 <= jid < m.njnt:
                actuated.add(jid)
    return actuated


def _unique_fallback_name(prefix: str, obj_id: int, reserved: set[str]) -> str:
    cand = f"{prefix}_{obj_id}"
    if cand not in reserved:
        reserved.add(cand)
        return cand
    k = 0
    while True:
        cand = f"__unnamed_{prefix}_{obj_id}" if k == 0 else f"__unnamed_{prefix}_{obj_id}_{k}"
        if cand not in reserved:
            reserved.add(cand)
            return cand
        k += 1


def discover_free_bodies(m: mj.MjModel) -> list[dict[str, Any]]:
    """Find all non-robot free-joint bodies (for post-freeze independent evaluation ONLY).

    Uses kinematic actuator membership in addition to canonical pelvis/base names so passive
    movable objects such as ``container_base`` are not silently dropped while floating-base
    actuated robots (e.g., ``robot_base``, ``g1_base``, ``pelvis``) remain excluded.
    """
    children = _body_children_map(m)
    actuated_jnts = _actuated_joint_ids(m)
    actuated_bodies = {
        int(m.jnt_bodyid[ji])
        for ji in actuated_jnts
        if 0 <= ji < m.njnt and int(m.jnt_bodyid[ji]) > 0
    }
    reserved_names: set[str] = {
        n
        for bi in range(m.nbody)
        if (n := mj.mj_id2name(m, mj.mjtObj.mjOBJ_BODY, bi))
    }
    out = []
    for ji in range(m.njnt):
        if m.jnt_type[ji] != mj.mjtJoint.mjJNT_FREE:
            continue
        bi = int(m.jnt_bodyid[ji])
        raw_name = mj.mj_id2name(m, mj.mjtObj.mjOBJ_BODY, bi)
        name = raw_name if raw_name else _unique_fallback_name("body", bi, reserved_names)
        if name in ("pelvis", "base", "world") or name.endswith("pelvis"):
            continue
        sub = _body_subtree(children, bi)
        if sub & actuated_bodies:
            continue
        out.append({"body_id": bi, "name": name, "qpos_adr": int(m.jnt_qposadr[ji])})
    return out


def discover_flex_objects(m: mj.MjModel) -> list[dict[str, Any]]:
    """Find all MuJoCo <flexcomp> deformable objects (for post-freeze independent evaluation ONLY)."""
    nflex = int(getattr(m, "nflex", 0))
    reserved_names: set[str] = {
        n
        for fi in range(nflex)
        if (n := mj.mj_id2name(m, mj.mjtObj.mjOBJ_FLEX, fi))
    }
    out = []
    for fi in range(nflex):
        raw_name = mj.mj_id2name(m, mj.mjtObj.mjOBJ_FLEX, fi)
        name = raw_name if raw_name else _unique_fallback_name("flex", fi, reserved_names)
        vadr = int(m.flex_vertadr[fi])
        vnum = int(m.flex_vertnum[fi])
        if vnum > 0:
            out.append({"flex_id": fi, "name": name, "vert_adr": vadr, "vert_num": vnum})
    return out


_SUPPORTED_RENDERERS = ("osmesa",)

VERIFY_SCHEMA_VERSION = "isolated_verify_v2.4"
GOAL_XY_ERR_MAX_MM = 40.0
ALT_COS_MIN = 0.70
ALT_TRAVEL_RATIO_MIN = 0.55
MIN_REQ_DISP_FLOOR_MM = 15.0
MIN_REQ_DISP_RATIO = 0.35
PEN_MAX_MM = 5.0
DRIFT_MAX_MM = 3.0
MIN_CERT_SETTLE_SECONDS = 3.0
SUPPORT_DROP_MAX_MM = 50.0
ELEVATED_DEST_MARGIN_MM = 150.0
PELVIS_DROP_STATIC_MAX_MM = 50.0
PELVIS_FINAL_Z_MIN_M = 0.55
PELVIS_MIN_Z_LOCO_M = 0.45
PELVIS_LOCO_TRAVEL_MIN_MM = 250.0


def _build_eval_thresholds() -> dict[str, float]:
    """Return canonical evaluator thresholds emitted into verify_report.json."""
    return {
        "goal_xy_err_max_mm": GOAL_XY_ERR_MAX_MM,
        "alt_cos_min": ALT_COS_MIN,
        "alt_travel_ratio_min": ALT_TRAVEL_RATIO_MIN,
        "min_req_disp_floor_mm": MIN_REQ_DISP_FLOOR_MM,
        "min_req_disp_ratio": MIN_REQ_DISP_RATIO,
        "pen_max_mm": PEN_MAX_MM,
        "drift_max_mm": DRIFT_MAX_MM,
        "min_settle_seconds": MIN_CERT_SETTLE_SECONDS,
        "support_drop_max_mm": SUPPORT_DROP_MAX_MM,
        "elevated_dest_margin_mm": ELEVATED_DEST_MARGIN_MM,
        "pelvis_drop_static_max_mm": PELVIS_DROP_STATIC_MAX_MM,
        "pelvis_final_z_min_m": PELVIS_FINAL_Z_MIN_M,
        "pelvis_min_z_loco_m": PELVIS_MIN_Z_LOCO_M,
        "pelvis_loco_travel_min_mm": PELVIS_LOCO_TRAVEL_MIN_MM,
        "container_min_wall_height_mm": round(CONTAINER_MIN_WALL_HEIGHT_M * 1000.0, 2),
        "container_min_inner_span_mm": round(CONTAINER_MIN_INNER_SPAN_M * 1000.0, 2),
        "container_max_extent_mm": round(CONTAINER_MAX_EXTENT_M * 1000.0, 2),
        "container_max_angular_gap_deg": CONTAINER_MAX_ANGULAR_GAP_DEG,
        "container_goal_assoc_tol_mm": round(CONTAINER_GOAL_ASSOC_TOL_M * 1000.0, 2),
        "container_slotted_max_angular_gap_deg": CONTAINER_SLOTTED_MAX_ANGULAR_GAP_DEG,
        "container_slotted_max_gap_chord_mm": round(CONTAINER_SLOTTED_MAX_GAP_CHORD_M * 1000.0, 2),
        "container_max_disp_mm": CONTAINER_MAX_DISP_MM,
        "container_max_tilt_deg": CONTAINER_MAX_TILT_DEG,
        "container_floor_below_tol_mm": round(CONTAINER_FLOOR_BELOW_TOL_M * 1000.0, 2),
        "container_min_footprint_inside_ratio": CONTAINER_MIN_FOOTPRINT_INSIDE_RATIO,
        "container_min_seated_below_rim_ratio": CONTAINER_MIN_SEATED_BELOW_RIM_RATIO,
        "container_max_rim_support_force_frac": CONTAINER_MAX_RIM_SUPPORT_FORCE_FRAC,
    }


def _finite_float(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def _safe_round(val: float | None, ndigits: int) -> float | None:
    if val is None or not math.isfinite(val):
        return None
    return round(float(val), ndigits)


def _classify_pass_branch(
    *,
    task_goal_pass: bool,
    exact_goal_pass: bool,
    alt_motion_pass: bool,
) -> str:
    """Return one of 'both' / 'exact_goal_40mm' / 'alt_cos_disp' / 'none'."""
    if not task_goal_pass:
        return "none"
    if exact_goal_pass and alt_motion_pass:
        return "both"
    if exact_goal_pass:
        return "exact_goal_40mm"
    if alt_motion_pass:
        return "alt_cos_disp"
    return "none"


def compute_balance_pass(
    *,
    nan_detected: bool,
    pelvis_drop_mm: float | None,
    pelvis_final_z: float | None,
    pelvis_min_z: float | None,
    pelvis_xy_travel_mm: float | None,
    has_pelvis: bool,
) -> bool:
    """Compute fail-closed bipedal balance verdict (stationary vs locomotion/crouching)."""
    if nan_detected:
        return False
    if not has_pelvis:
        return True
    if pelvis_drop_mm is None or pelvis_final_z is None or pelvis_min_z is None:
        return False
    if pelvis_xy_travel_mm is None:
        return False
    if pelvis_xy_travel_mm >= PELVIS_LOCO_TRAVEL_MIN_MM:
        # Locomotion / crouching tasks (e.g. walk+squat): require standing upright at end and no fall.
        return bool(pelvis_final_z >= PELVIS_FINAL_Z_MIN_M and pelvis_min_z >= PELVIS_MIN_Z_LOCO_M)
    # Stationary bipedal manipulation: strict pelvis drop <= 50.0mm and upright end height.
    return bool(pelvis_drop_mm <= PELVIS_DROP_STATIC_MAX_MM and pelvis_final_z >= PELVIS_FINAL_Z_MIN_M)


def _build_typed_targets(
    body_map: dict[str, dict[str, Any]],
    flex_map: dict[str, dict[str, Any]],
) -> dict[tuple[str, str], dict[str, Any]]:
    """Combine rigid body and flex object metrics using typed (namespace, name) keys so collisions never overwrite."""
    out: dict[tuple[str, str], dict[str, Any]] = {}
    for name, bm in body_map.items():
        out[("body", str(name))] = bm
    for name, fm in flex_map.items():
        out[("flex", str(name))] = fm
    return out


def compute_other_free_bodies_summary(
    all_targets: dict[tuple[str, str], dict[str, Any]] | dict[str, dict[str, Any]],
    matched_bodies: set[tuple[str, str]] | set[str],
) -> dict[str, Any]:
    """Summarize XY, signed Z, and 3D displacements of all non-target movable bodies/flex objects.

    Preserves typed (namespace, name) identities; when a rigid body and a flex object share the
    same name, emits disambiguated keys ``body:<name>`` and ``flex:<name>`` instead of overwriting.
    """
    typed_targets: dict[tuple[str, str], dict[str, Any]] = {}
    for key, bm in all_targets.items():
        if isinstance(key, tuple) and len(key) == 2:
            typed_targets[(str(key[0]), str(key[1]))] = bm
        else:
            typed_targets[("body", str(key))] = bm
    matched_typed: set[tuple[str, str]] = set()
    matched_plain: set[str] = set()
    for mk in matched_bodies:
        if isinstance(mk, tuple) and len(mk) == 2:
            matched_typed.add((str(mk[0]), str(mk[1])))
        else:
            matched_plain.add(str(mk))

    body_names = {n for (t, n) in typed_targets if t == "body"}
    flex_names = {n for (t, n) in typed_targets if t == "flex"}
    colliding_names = body_names & flex_names

    other_xy_raw: dict[str, float | None] = {}
    other_z_raw: dict[str, float | None] = {}
    other_3d_raw: dict[str, float | None] = {}
    for (obj_type, name), bm in typed_targets.items():
        if (obj_type, name) in matched_typed or (not matched_typed and name in matched_plain):
            continue
        disp_key = f"{obj_type}:{name}" if name in colliding_names else name
        d_xy = _finite_float(bm.get("disp_xy_mm"))
        d_z = _finite_float(bm.get("disp_z_mm"))
        d_3d = _finite_float(bm.get("disp_3d_mm"))
        if d_3d is None:
            raw_delta = bm.get("delta_xyz_m")
            if isinstance(raw_delta, (list, tuple, np.ndarray)) and len(raw_delta) >= 3:
                dx = _finite_float(raw_delta[0])
                dy = _finite_float(raw_delta[1])
                dz = _finite_float(raw_delta[2])
                if dx is not None and dy is not None and dz is not None:
                    d_3d = math.sqrt(dx * dx + dy * dy + dz * dz) * 1000.0
            if d_3d is None and d_xy is not None and d_z is not None:
                d_3d = math.hypot(d_xy, d_z)
        other_xy_raw[disp_key] = d_xy
        other_z_raw[disp_key] = d_z
        other_3d_raw[disp_key] = d_3d

    other_xy = {k: (round(v, 2) if v is not None else None) for k, v in other_xy_raw.items()}
    other_z = {k: (round(v, 2) if v is not None else None) for k, v in other_z_raw.items()}
    other_3d = {k: (round(v, 2) if v is not None else None) for k, v in other_3d_raw.items()}

    def _max_metric(raw_map: dict[str, float | None], *, use_abs: bool = False) -> tuple[float | None, str | None]:
        if not raw_map:
            return 0.0, None
        if any(v is None for v in raw_map.values()):
            return None, None
        best_name, best_val = max(
            ((k, abs(float(v)) if use_abs else float(v)) for k, v in raw_map.items() if v is not None),
            key=lambda kv: kv[1],
        )
        return round(best_val, 2), (best_name if best_val > 0.0 else None)

    max_xy, max_xy_name = _max_metric(other_xy_raw, use_abs=False)
    max_abs_z, max_abs_z_name = _max_metric(other_z_raw, use_abs=True)
    max_3d, max_3d_name = _max_metric(other_3d_raw, use_abs=False)
    return {
        "other_free_bodies_disp_mm": other_xy,
        "other_free_bodies_disp_z_mm": other_z,
        "other_free_bodies_disp_3d_mm": other_3d,
        "max_unintended_body_disp_mm": max_xy,
        "max_unintended_body_name": max_xy_name,
        "max_unintended_body_disp_xy_mm": max_xy,
        "max_unintended_body_disp_xy_name": max_xy_name,
        "max_unintended_body_abs_z_mm": max_abs_z,
        "max_unintended_body_abs_z_name": max_abs_z_name,
        "max_unintended_body_disp_3d_mm": max_3d,
        "max_unintended_body_disp_3d_name": max_3d_name,
    }


def _unstable_mj_warnings(d: mj.MjData) -> list[str]:
    """Return names of any triggered MuJoCo numerical-instability warnings (survives MuJoCo auto-reset)."""
    triggered: list[str] = []
    warn_arr = getattr(d, "warning", None)
    if warn_arr is None:
        return triggered
    for wname in ("mjWARN_BADQPOS", "mjWARN_BADQVEL", "mjWARN_BADQACC", "mjWARN_BADCTRL"):
        w_enum = getattr(mj.mjtWarning, wname, None)
        if w_enum is None:
            continue
        idx = int(w_enum)
        if 0 <= idx < len(warn_arr) and int(warn_arr[idx].number) > 0:
            triggered.append(wname)
    return triggered


def _sanitize_json_numbers(obj: Any) -> Any:
    """Replace non-finite floats (NaN/Inf) with None so failure reports always serialize with allow_nan=False."""
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {k: _sanitize_json_numbers(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_sanitize_json_numbers(v) for v in obj]
    if isinstance(obj, tuple):
        return [_sanitize_json_numbers(v) for v in obj]
    return obj


def _discover_robot_body_ids(m: mj.MjModel, free_bodies: list[dict[str, Any]]) -> set[int]:
    """Identify articulated robot bodies (including mount/free-base ancestors) purely from kinematics."""
    children: dict[int, list[int]] = {bi: [] for bi in range(m.nbody)}
    for bi in range(1, m.nbody):
        children[int(m.body_parentid[bi])].append(bi)

    def _subtree(root_b: int) -> set[int]:
        out: set[int] = set()
        stack = [root_b]
        while stack:
            cur = stack.pop()
            if cur not in out:
                out.add(cur)
                stack.extend(children.get(cur, ()))
        return out

    actuated_jnts: set[int] = set()
    for ai in range(m.nu):
        trntype = int(m.actuator_trntype[ai])
        if trntype in (int(mj.mjtTrn.mjTRN_JOINT), int(mj.mjtTrn.mjTRN_JOINTINPARENT)):
            jid = int(m.actuator_trnid[ai, 0])
            if 0 <= jid < m.njnt:
                actuated_jnts.add(jid)

    articulated_roots: set[int] = set()
    mount_ancestors: set[int] = set()
    free_roots: set[int] = set()
    for ji in range(m.njnt):
        jtype = int(m.jnt_type[ji])
        bi = int(m.jnt_bodyid[ji])
        if bi <= 0:
            continue
        if jtype == int(mj.mjtJoint.mjJNT_FREE):
            free_roots.add(bi)
        elif jtype in (int(mj.mjtJoint.mjJNT_HINGE), int(mj.mjtJoint.mjJNT_SLIDE), int(mj.mjtJoint.mjJNT_BALL)):
            if ji in actuated_jnts:
                articulated_roots.add(bi)
                parent = int(m.body_parentid[bi])
                if parent > 0:
                    mount_ancestors.add(parent)

    robot_ids: set[int] = set(mount_ancestors)
    for rb in articulated_roots:
        robot_ids.update(_subtree(rb))
    for fb in free_roots:
        sub = _subtree(fb)
        if sub & robot_ids:
            robot_ids.update(sub)
        else:
            bname = mj.mj_id2name(m, mj.mjtObj.mjOBJ_BODY, fb) or ""
            if bname in ("pelvis", "base") or bname.endswith("pelvis"):
                robot_ids.update(sub)
    for entry in free_bodies:
        robot_ids.difference_update(_subtree(int(entry["body_id"])))
    return robot_ids


def _count_final_robot_contacts(
    m: mj.MjModel,
    d: mj.MjData,
    free_bodies: list[dict[str, Any]],
    flex_objects: list[dict[str, Any]],
    robot_body_ids: set[int],
    dist_tol_m: float = 1e-4,
) -> tuple[dict[str, int | None], dict[str, int | None], int | None, str]:
    """Count non-excluded post-settle contacts (dist <= dist_tol_m) between robot and tracked objects.

    Fails closed (returns None counts and status='UNKNOWN:...') when robot_body_ids is empty,
    any contact distance is non-finite, or flex contacts cannot be inspected.
    """
    def _unknown(reason: str) -> tuple[dict[str, int | None], dict[str, int | None], int | None, str]:
        return (
            {fb["name"]: None for fb in free_bodies},
            {fo["name"]: None for fo in flex_objects},
            None,
            f"UNKNOWN:{reason}",
        )

    if not robot_body_ids:
        return _unknown("no_robot_bodies_discovered")

    children: dict[int, list[int]] = {bi: [] for bi in range(m.nbody)}
    for bi in range(1, m.nbody):
        children[int(m.body_parentid[bi])].append(bi)

    body_to_free: dict[int, str] = {}
    for fb in free_bodies:
        stack = [int(fb["body_id"])]
        while stack:
            cur = stack.pop()
            if cur not in body_to_free:
                body_to_free[cur] = fb["name"]
                stack.extend(children.get(cur, ()))

    flex_id_to_name = {int(fo["flex_id"]): fo["name"] for fo in flex_objects}
    free_counts: dict[str, int | None] = {fb["name"]: 0 for fb in free_bodies}
    flex_counts: dict[str, int | None] = {fo["name"]: 0 for fo in flex_objects}
    total = 0

    for ci in range(int(d.ncon)):
        c = d.contact[ci]
        if int(getattr(c, "exclude", 0)) != 0:
            continue
        dist = float(c.dist)
        if not math.isfinite(dist):
            return _unknown("non_finite_contact_dist")
        if dist > dist_tol_m:
            continue
        g1, g2 = int(c.geom1), int(c.geom2)
        b1 = int(m.geom_bodyid[g1]) if 0 <= g1 < m.ngeom else -1
        b2 = int(m.geom_bodyid[g2]) if 0 <= g2 < m.ngeom else -1
        r1, r2 = (b1 in robot_body_ids), (b2 in robot_body_ids)
        if r1 and b2 in body_to_free:
            free_counts[body_to_free[b2]] = int(free_counts[body_to_free[b2]] or 0) + 1
            total += 1
        elif r2 and b1 in body_to_free:
            free_counts[body_to_free[b1]] = int(free_counts[body_to_free[b1]] or 0) + 1
            total += 1
        elif flex_id_to_name:
            if not hasattr(c, "flex"):
                return _unknown("mjcontact_missing_flex_field")
            f1, f2 = int(c.flex[0]), int(c.flex[1])
            if r1 and f2 in flex_id_to_name:
                flex_counts[flex_id_to_name[f2]] = int(flex_counts[flex_id_to_name[f2]] or 0) + 1
                total += 1
            elif r2 and f1 in flex_id_to_name:
                flex_counts[flex_id_to_name[f1]] = int(flex_counts[flex_id_to_name[f1]] or 0) + 1
                total += 1
    return free_counts, flex_counts, total, "OK"


def resolve_aspect_matched_size(video_path: Path, max_width: int = 640, max_height: int = 480) -> tuple[int, int]:
    """Compute even-pixel render resolution (max_width-wide or max_height-high) matching video aspect.

    Follows the ``max(64, int(round(...)) // 2 * 2)`` even-pixel rounding convention of
    ``scene/visual_refiner.py:_matched_render_size`` while bounding within ``max_width x max_height``
    (e.g., 16:9 -> 640x360, 4:3 -> 640x480, 9:16 -> 270x480, 1:1 -> 480x480).
    """
    if not video_path.is_file():
        raise FileNotFoundError(f"Video for --match-video-aspect not found: {video_path}")
    cap = cv2.VideoCapture(str(video_path))
    try:
        if not cap.isOpened():
            raise ValueError(f"Failed to open video for --match-video-aspect: {video_path}")
        rw = int(round(float(cap.get(cv2.CAP_PROP_FRAME_WIDTH))))
        rh = int(round(float(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))))
        if rw <= 0 or rh <= 0:
            ok, frame = cap.read()
            if not ok or frame is None:
                raise ValueError(f"Could not read frame dimensions from video: {video_path}")
            rh, rw = int(frame.shape[0]), int(frame.shape[1])
    finally:
        cap.release()
    if rw <= 0 or rh <= 0:
        raise ValueError(f"Invalid video dimensions ({rw}x{rh}) in {video_path}")
    scale = min(float(max_width) / float(rw), float(max_height) / float(rh))
    w = max(64, int(round(rw * scale)) // 2 * 2)
    h = max(64, int(round(rh * scale)) // 2 * 2)
    return w, h


def _resolve_gl_env_label() -> str:
    """Return explicit MUJOCO_GL value or 'default_unset' (MuJoCo picks backend at import time)."""
    raw = os.environ.get("MUJOCO_GL", "").strip().lower()
    return raw if raw else "default_unset"


def _create_renderer(m: mj.MjModel, width: int, height: int, backend: str = "osmesa") -> Any:
    """Renderer extension point (currently supports only 'osmesa')."""
    if backend == "osmesa":
        gl_env = _resolve_gl_env_label()
        if gl_env not in ("default_unset", "osmesa"):
            raise ValueError(
                f"--renderer osmesa conflicts with MUJOCO_GL={gl_env!r}; unset MUJOCO_GL or set MUJOCO_GL=osmesa"
            )
        m.vis.global_.offwidth = max(int(m.vis.global_.offwidth), int(width))
        m.vis.global_.offheight = max(int(m.vis.global_.offheight), int(height))
        return mj.Renderer(m, height=height, width=width)
    raise ValueError(f"Unsupported renderer backend {backend!r}; expected one of {_SUPPORTED_RENDERERS}")


def _evaluate_single_vision_object(
    v_obj: dict[str, Any],
    typed_targets: dict[tuple[str, str], dict[str, Any]],
    obj_index: int,
    used_keys: set[tuple[str, str]],
    *,
    table_z: float | None = None,
    balance_pass: bool = True,
    settle_window_complete: bool = True,
) -> dict[str, Any]:
    """Evaluate one vision_spec object against the closest unmatched movable body/flex object (fail-closed)."""
    def _fail_entry(
        label_val: str,
        *,
        evaluated: bool,
        matched_body: str | None,
        matched_object_type: str | None = None,
        reason: str,
        extra: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        entry: dict[str, Any] = {
            "obj_index": obj_index,
            "label": label_val,
            "evaluated": evaluated,
            "matched_body": matched_body,
            "matched_object_type": matched_object_type,
            "goal_xy_err_mm": None,
            "goal_z_err_mm": None,
            "direction_cos_sim": None,
            "actual_disp_mm": None,
            "expected_disp_mm": None,
            "travel_ratio": None,
            "disp_sufficient": False,
            "degenerate_zero_disp_goal": False,
            "support_ref_z_m": None,
            "support_drop_mm": None,
            "dropped_below_support": None,
            "support_z_ok": False,
            "exact_goal_pass": False,
            "alt_motion_pass": False,
            "pass_branch": "none",
            "settle_window_complete": bool(settle_window_complete),
            "settle_drift_3s_mm": None,
            "settle_drift_3s_peak_mm": None,
            "peak_drift_3s_mm": None,
            "settle_3s_endpoint_ok": False,
            "settle_3s_peak_ok": False,
            "settle_3s_ok": False,
            "task_goal_pass": False,
            "task_goal_pass_with_balance": False,
            "reason": reason,
        }
        if extra:
            entry.update(extra)
        return entry

    if not isinstance(v_obj, dict):
        return _fail_entry(f"obj_{obj_index}", evaluated=False, matched_body=None, reason="invalid_object_entry")
    label = str(v_obj.get("label") or v_obj.get("name") or f"obj_{obj_index}")
    try:
        v_src = np.asarray(v_obj["source_xyz"], dtype=np.float64)
        v_dst = np.asarray(v_obj["destination_xyz"], dtype=np.float64)
        if v_src.ndim != 1 or v_dst.ndim != 1 or v_src.shape[0] < 2 or v_dst.shape[0] < 2:
            return _fail_entry(label, evaluated=False, matched_body=None, reason="invalid_source_or_dest_shape")
        src_ok = bool(np.all(np.isfinite(v_src[:2])))
        dst_ok = bool(np.all(np.isfinite(v_dst[:2])))
    except Exception:
        return _fail_entry(label, evaluated=False, matched_body=None, reason="missing_source_or_dest")
    if not (src_ok and dst_ok):
        return _fail_entry(label, evaluated=False, matched_body=None, reason="non_finite_source_or_dest")

    src_z = _finite_float(v_src[2]) if v_src.shape[0] >= 3 else None
    if v_src.shape[0] >= 3 and src_z is None:
        return _fail_entry(label, evaluated=False, matched_body=None, reason="non_finite_source_z")
    dst_z = _finite_float(v_dst[2]) if v_dst.shape[0] >= 3 else None
    if v_dst.shape[0] >= 3 and dst_z is None:
        return _fail_entry(label, evaluated=False, matched_body=None, reason="non_finite_dest_z")

    v_delta = v_dst[:2] - v_src[:2]
    v_dist = float(np.linalg.norm(v_delta))
    best_key: tuple[str, str] | None = None
    best_d = 1e9
    for key, bm in typed_targets.items():
        if key in used_keys:
            continue
        try:
            init_arr = np.asarray(bm["init_xyz"], dtype=np.float64)
        except Exception:
            continue
        if init_arr.ndim != 1 or init_arr.shape[0] < 2 or not np.all(np.isfinite(init_arr[:2])):
            continue
        d_init = float(np.linalg.norm(init_arr[:2] - v_src[:2]))
        if d_init < best_d:
            best_d = d_init
            best_key = key
    if best_key is None:
        return _fail_entry(
            label,
            evaluated=True,
            matched_body=None,
            matched_object_type=None,
            reason="no_unmatched_movable_body",
            extra={"expected_disp_mm": round(v_dist * 1000.0, 2)},
        )
    used_keys.add(best_key)
    best_type, best_name = best_key
    bm = typed_targets[best_key]
    try:
        actual_delta_arr = np.asarray(bm["delta_xyz_m"], dtype=np.float64)
        final_arr = np.asarray(bm["final_xyz"], dtype=np.float64)
        init_arr = np.asarray(bm["init_xyz"], dtype=np.float64)
    except Exception:
        return _fail_entry(
            label,
            evaluated=True,
            matched_body=best_name,
            matched_object_type=best_type,
            reason="missing_body_metrics",
            extra={"match_dist_xy_mm": round(best_d * 1000.0, 2), "expected_disp_mm": round(v_dist * 1000.0, 2)},
        )
    drift_val = _finite_float(bm.get("settle_drift_3s_mm"))
    peak_raw = bm.get("settle_drift_3s_peak_mm", bm.get("peak_drift_3s_mm"))
    peak_val = _finite_float(peak_raw)
    if (
        actual_delta_arr.ndim != 1
        or final_arr.ndim != 1
        or init_arr.ndim != 1
        or actual_delta_arr.shape[0] < 3
        or final_arr.shape[0] < 3
        or init_arr.shape[0] < 3
        or not (
            np.all(np.isfinite(actual_delta_arr[:3]))
            and np.all(np.isfinite(final_arr[:3]))
            and np.all(np.isfinite(init_arr[:3]))
        )
        or drift_val is None
        or peak_val is None
    ):
        return _fail_entry(
            label,
            evaluated=True,
            matched_body=best_name,
            matched_object_type=best_type,
            reason="non_finite_body_metrics",
            extra={
                "match_dist_xy_mm": round(best_d * 1000.0, 2),
                "expected_disp_mm": round(v_dist * 1000.0, 2),
                "settle_drift_3s_mm": round(drift_val, 3) if drift_val is not None else None,
                "settle_drift_3s_peak_mm": round(peak_val, 3) if peak_val is not None else None,
                "peak_drift_3s_mm": round(peak_val, 3) if peak_val is not None else None,
            },
        )
    actual_delta = actual_delta_arr[:2]
    final_xy = final_arr[:2]
    final_z = float(final_arr[2])
    init_z = float(init_arr[2])

    # Lower-bound support-height guard + elevated-destination check (active even when table_z is omitted via init_z fallback)
    table_z_clean = _finite_float(table_z)
    if table_z_clean is not None and dst_z is not None:
        if dst_z < table_z_clean - (SUPPORT_DROP_MAX_MM / 1000.0):
            support_ref_z_m: float | None = dst_z
        else:
            support_ref_z_m = min(table_z_clean, dst_z)
    elif table_z_clean is not None:
        support_ref_z_m = table_z_clean
    elif dst_z is not None:
        support_ref_z_m = min(init_z, dst_z)
    else:
        support_ref_z_m = init_z

    support_drop_mm = max(0.0, (support_ref_z_m - final_z) * 1000.0) if support_ref_z_m is not None else None
    dropped_below_support = bool(support_drop_mm is None or support_drop_mm > SUPPORT_DROP_MAX_MM)
    elev_ref_z = table_z_clean if table_z_clean is not None else init_z
    elevated_dest_z_ok = True
    if dst_z is not None and ((dst_z - elev_ref_z) * 1000.0 > ELEVATED_DEST_MARGIN_MM):
        elevated_dest_z_ok = bool(((dst_z - final_z) * 1000.0) <= ELEVATED_DEST_MARGIN_MM)
    support_z_ok = bool((not dropped_below_support) and elevated_dest_z_ok)
    goal_z_err_mm = abs(final_z - dst_z) * 1000.0 if dst_z is not None else None

    actual_dist = float(np.linalg.norm(actual_delta))
    goal_err_mm = float(np.linalg.norm(final_xy - v_dst[:2]) * 1000.0)
    cos_sim = float(np.dot(actual_delta, v_delta) / max(1e-9, actual_dist * v_dist)) if (actual_dist > 1e-4 and v_dist > 1e-4) else 0.0
    actual_disp_mm = actual_dist * 1000.0
    expected_disp_mm = v_dist * 1000.0
    travel_ratio = (actual_dist / v_dist) if v_dist > 1e-4 else None
    ref_src_z = src_z if src_z is not None else (init_z if dst_z is not None else None)
    expected_dz_m = (dst_z - ref_src_z) if (ref_src_z is not None and dst_z is not None) else 0.0
    expected_disp_z_mm = abs(expected_dz_m) * 1000.0
    actual_dz_m = float(actual_delta_arr[2])
    actual_disp_z_mm = abs(actual_dz_m) * 1000.0
    is_vertical_task = bool(
        expected_disp_mm < MIN_REQ_DISP_FLOOR_MM and expected_disp_z_mm >= MIN_REQ_DISP_FLOOR_MM
    )
    elevated_dest_requested = bool(
        dst_z is not None and ((dst_z - elev_ref_z) * 1000.0 > ELEVATED_DEST_MARGIN_MM)
    )
    is_lowering_task = bool(expected_dz_m * 1000.0 <= -MIN_REQ_DISP_FLOOR_MM)
    # Require strict vertical displacement + terminal Z agreement on:
    #   (1) pure vertical & vertically-dominant tasks (exp_dz >= exp_xy),
    #   (2) ALL lowering tasks (exp_dz <= -15mm; never a tabletop open-box rim drop),
    #   (3) elevated-destination / large-Z lifts (> ELEVATED_DEST_MARGIN_MM = 150mm),
    #   (4) lifts without a tabletop reference (table_z omitted -> no tabletop open-box rim semantics).
    # Horizontal-dominant moderate upward tabletop goals with table_z present (0 < dst_z - table_z <= 150mm,
    # e.g. FB06 open-box placement in frozen v2.3 test #10) retain downward open-box rim settlement tolerance
    # while STILL enforcing the universal upper-bound overshoot guard (z_upper_ok) below.
    requires_vertical_z_check = bool(
        is_vertical_task
        or is_lowering_task
        or elevated_dest_requested
        or (
            expected_disp_z_mm >= MIN_REQ_DISP_FLOOR_MM
            and (
                expected_disp_z_mm >= expected_disp_mm
                or expected_disp_z_mm > ELEVATED_DEST_MARGIN_MM
                or table_z_clean is None
            )
        )
    )
    rel_z_err_mm = (
        abs(actual_dz_m - expected_dz_m) * 1000.0
        if (ref_src_z is not None and dst_z is not None)
        else None
    )
    z_terminal_ok = bool(
        (goal_z_err_mm is not None and goal_z_err_mm <= GOAL_XY_ERR_MAX_MM)
        or (rel_z_err_mm is not None and rel_z_err_mm <= GOAL_XY_ERR_MAX_MM)
    )
    # Universal Z upper-bound guard (when dst_z is provided): rejects upward overshoot & unlowered finals
    # across ALL tasks while preserving valid body-origin vs COM Z-offset flat tabletop translations.
    z_upper_ok = True
    if dst_z is not None:
        over_abs_mm = (final_z - dst_z) * 1000.0
        over_rel_mm = (actual_dz_m - expected_dz_m) * 1000.0 if ref_src_z is not None else over_abs_mm
        if over_abs_mm > GOAL_XY_ERR_MAX_MM and over_rel_mm > GOAL_XY_ERR_MAX_MM:
            z_upper_ok = False

    if expected_disp_z_mm >= MIN_REQ_DISP_FLOOR_MM:
        min_req_disp_z_mm = max(MIN_REQ_DISP_FLOOR_MM, MIN_REQ_DISP_RATIO * expected_disp_z_mm)
        z_dir_ok = (expected_dz_m * actual_dz_m) > 0.0
        z_disp_ok = bool(z_dir_ok and actual_disp_z_mm >= min_req_disp_z_mm)
    else:
        min_req_disp_z_mm = 0.0
        z_dir_ok = True
        z_disp_ok = True

    if is_vertical_task:
        degenerate_zero_disp = False
        min_req_disp_mm = min_req_disp_z_mm
        disp_sufficient = z_disp_ok
        exact_goal_pass = bool(goal_err_mm <= GOAL_XY_ERR_MAX_MM and z_terminal_ok and z_upper_ok)
        # Vertical lift/lowering tasks require terminal Z agreement (never certify partial lifts or unbounded overshoot)
        alt_motion_pass = False
    else:
        degenerate_zero_disp = bool(
            expected_disp_mm < MIN_REQ_DISP_FLOOR_MM and actual_disp_mm < MIN_REQ_DISP_FLOOR_MM
        )
        min_req_disp_mm = max(MIN_REQ_DISP_FLOOR_MM, MIN_REQ_DISP_RATIO * expected_disp_mm)
        disp_sufficient = bool(
            (not degenerate_zero_disp)
            and (actual_disp_mm >= min_req_disp_mm)
            and ((not requires_vertical_z_check) or z_disp_ok)
        )
        exact_goal_pass = bool(
            (not degenerate_zero_disp)
            and z_upper_ok
            and (goal_err_mm <= GOAL_XY_ERR_MAX_MM)
            and ((not requires_vertical_z_check) or z_terminal_ok)
        )
        alt_motion_pass = bool(
            (not degenerate_zero_disp)
            and z_upper_ok
            and travel_ratio is not None
            and cos_sim >= ALT_COS_MIN
            and travel_ratio >= ALT_TRAVEL_RATIO_MIN
            and ((not requires_vertical_z_check) or z_terminal_ok)
        )
    moved_ok = bool(disp_sufficient and support_z_ok and z_upper_ok and (exact_goal_pass or alt_motion_pass))
    effective_peak_mm = max(drift_val, peak_val)
    settle_endpoint_ok = bool(settle_window_complete and (drift_val <= DRIFT_MAX_MM))
    settle_peak_ok = bool(settle_window_complete and (effective_peak_mm <= DRIFT_MAX_MM))
    settle_ok = bool(settle_window_complete and settle_endpoint_ok and settle_peak_ok)
    task_goal_pass = bool(moved_ok and settle_ok)
    pass_branch = _classify_pass_branch(
        task_goal_pass=task_goal_pass,
        exact_goal_pass=exact_goal_pass,
        alt_motion_pass=alt_motion_pass,
    )
    return {
        "obj_index": obj_index,
        "label": label,
        "evaluated": True,
        "matched_body": best_name,
        "matched_object_type": best_type,
        "match_dist_xy_mm": round(best_d * 1000.0, 2),
        "goal_xy_err_mm": round(goal_err_mm, 2),
        "goal_z_err_mm": round(goal_z_err_mm, 2) if goal_z_err_mm is not None else None,
        "direction_cos_sim": round(cos_sim, 4),
        "actual_disp_mm": round(actual_disp_mm, 2),
        "expected_disp_mm": round(expected_disp_mm, 2),
        "travel_ratio": round(travel_ratio, 4) if travel_ratio is not None else None,
        "min_req_disp_mm": round(min_req_disp_mm, 2),
        "disp_sufficient": disp_sufficient,
        "degenerate_zero_disp_goal": degenerate_zero_disp,
        "support_ref_z_m": round(support_ref_z_m, 4) if support_ref_z_m is not None else None,
        "support_drop_mm": round(support_drop_mm, 2) if support_drop_mm is not None else None,
        "dropped_below_support": dropped_below_support,
        "support_z_ok": support_z_ok,
        "exact_goal_pass": exact_goal_pass,
        "alt_motion_pass": alt_motion_pass,
        "pass_branch": pass_branch,
        "settle_window_complete": bool(settle_window_complete),
        "settle_drift_3s_mm": round(drift_val, 3),
        "settle_drift_3s_peak_mm": round(effective_peak_mm, 3),
        "peak_drift_3s_mm": round(effective_peak_mm, 3),
        "settle_3s_endpoint_ok": settle_endpoint_ok,
        "settle_3s_peak_ok": settle_peak_ok,
        "settle_3s_ok": settle_ok,
        "task_goal_pass": task_goal_pass,
        "task_goal_pass_with_balance": bool(task_goal_pass and balance_pass),
    }


def evaluate_task_check(
    vspec: dict[str, Any] | None,
    body_metrics: dict[str, dict[str, Any]],
    flex_metrics: dict[str, dict[str, Any]],
    *,
    balance_pass: bool = True,
    settle_window_complete: bool = True,
    raw_body_metrics: dict[str, dict[str, Any]] | None = None,
    raw_flex_metrics: dict[str, dict[str, Any]] | None = None,
    raw_targets: dict[str, dict[str, Any]] | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Evaluate all vision_spec objects with v2.3 branch/threshold/unintended-body transparency.

    Preserves separate ``('body', name)`` and ``('flex', name)`` identities so rigid bodies and
    flex objects with identical names never overwrite each other. When ``raw_body_metrics`` /
    ``raw_flex_metrics`` (or ``raw_targets``) are supplied, all threshold comparisons execute on
    unrounded float64 measurements while serialized report fields remain rounded for display.
    """
    thresholds = _build_eval_thresholds()
    vobjs = list((vspec or {}).get("objects") or []) if isinstance(vspec, dict) else []
    table_z = _finite_float(vspec.get("table_z")) if isinstance(vspec, dict) else None
    if not vobjs:
        return (
            {
                "evaluated": False,
                "task_eval_scope": "geometric_xy_support_settle_proxy",
                "semantic_terminal_verified": False,
                "settle_window_complete": bool(settle_window_complete),
                "support_z_ok": False,
                "pass_branch": "none",
                "per_object_pass_branches": [],
                "exact_goal_pass": False,
                "alt_motion_pass": False,
                "any_exact_goal_pass": False,
                "any_alt_motion_pass": False,
                "any_degenerate_zero_disp_goal": False,
                "task_goal_pass": False,
                "task_goal_pass_with_balance": False,
                "thresholds": thresholds,
                "other_free_bodies_disp_mm": {},
                "other_free_bodies_disp_z_mm": {},
                "other_free_bodies_disp_3d_mm": {},
                "max_unintended_body_disp_mm": None,
                "max_unintended_body_name": None,
                "max_unintended_body_disp_xy_mm": None,
                "max_unintended_body_disp_xy_name": None,
                "max_unintended_body_abs_z_mm": None,
                "max_unintended_body_abs_z_name": None,
                "max_unintended_body_disp_3d_mm": None,
                "max_unintended_body_disp_3d_name": None,
            },
            [],
        )

    if raw_body_metrics is not None or raw_flex_metrics is not None:
        typed_targets = _build_typed_targets(raw_body_metrics or {}, raw_flex_metrics or {})
    elif raw_targets is not None:
        typed_targets = {("body", str(k)): v for k, v in raw_targets.items()}
    else:
        typed_targets = _build_typed_targets(body_metrics, flex_metrics)

    used_keys: set[tuple[str, str]] = set()
    per_object_checks: list[dict[str, Any]] = []
    for idx_v, v_obj in enumerate(vobjs):
        per_object_checks.append(
            _evaluate_single_vision_object(
                v_obj,
                typed_targets,
                idx_v,
                used_keys,
                table_z=table_z,
                balance_pass=balance_pass,
                settle_window_complete=settle_window_complete,
            )
        )
    primary = per_object_checks[0]
    all_objects_pass = bool(
        len(per_object_checks) == len(vobjs)
        and all(c.get("task_goal_pass") is True for c in per_object_checks)
    )
    all_exact_goal_pass = bool(
        len(per_object_checks) == len(vobjs)
        and all(c.get("exact_goal_pass") is True for c in per_object_checks)
    )
    all_alt_motion_pass = bool(
        len(per_object_checks) == len(vobjs)
        and all(c.get("alt_motion_pass") is True for c in per_object_checks)
    )
    any_exact_goal_pass = bool(any(c.get("exact_goal_pass") is True for c in per_object_checks))
    any_alt_motion_pass = bool(any(c.get("alt_motion_pass") is True for c in per_object_checks))
    all_disp_sufficient = bool(
        len(per_object_checks) == len(vobjs)
        and all(c.get("disp_sufficient") is True for c in per_object_checks)
    )
    all_support_z_ok = bool(
        len(per_object_checks) == len(vobjs)
        and all(c.get("support_z_ok") is True for c in per_object_checks)
    )
    all_settle_endpoint_ok = bool(
        len(per_object_checks) == len(vobjs)
        and all(c.get("settle_3s_endpoint_ok") is True for c in per_object_checks)
    )
    all_settle_peak_ok = bool(
        len(per_object_checks) == len(vobjs)
        and all(c.get("settle_3s_peak_ok") is True for c in per_object_checks)
    )
    all_settle_ok = bool(settle_window_complete and all_settle_endpoint_ok and all_settle_peak_ok)

    if not all_objects_pass:
        agg_branch = "none"
    elif all_exact_goal_pass and all_alt_motion_pass:
        agg_branch = "both"
    elif all_exact_goal_pass:
        agg_branch = "exact_goal_40mm"
    elif all_alt_motion_pass:
        agg_branch = "alt_cos_disp"
    else:
        agg_branch = "mixed"

    matched_keys = {
        (str(c["matched_object_type"]), str(c["matched_body"]))
        for c in per_object_checks
        if c.get("matched_body") and c.get("matched_object_type")
    }
    other_summary = compute_other_free_bodies_summary(typed_targets, matched_keys)

    task_check = {
        "evaluated": True,
        "task_eval_scope": "geometric_xy_support_settle_proxy",
        "semantic_terminal_verified": False,
        "matched_body": primary.get("matched_body"),
        "matched_object_type": primary.get("matched_object_type"),
        "goal_xy_err_mm": primary.get("goal_xy_err_mm"),
        "goal_z_err_mm": primary.get("goal_z_err_mm"),
        "direction_cos_sim": primary.get("direction_cos_sim"),
        "actual_disp_mm": primary.get("actual_disp_mm"),
        "expected_disp_mm": primary.get("expected_disp_mm"),
        "travel_ratio": primary.get("travel_ratio"),
        "disp_sufficient": all_disp_sufficient,
        "any_degenerate_zero_disp_goal": bool(
            any(c.get("degenerate_zero_disp_goal") is True for c in per_object_checks)
        ),
        "support_drop_mm": primary.get("support_drop_mm"),
        "dropped_below_support": any(c.get("dropped_below_support") is True for c in per_object_checks),
        "support_z_ok": all_support_z_ok,
        "settle_window_complete": bool(settle_window_complete),
        "settle_drift_3s_mm": primary.get("settle_drift_3s_mm"),
        "settle_drift_3s_peak_mm": primary.get("settle_drift_3s_peak_mm"),
        "peak_drift_3s_mm": primary.get("peak_drift_3s_mm"),
        "settle_3s_endpoint_ok": all_settle_endpoint_ok,
        "settle_3s_peak_ok": all_settle_peak_ok,
        "settle_3s_ok": all_settle_ok,
        "exact_goal_pass": all_exact_goal_pass,
        "alt_motion_pass": all_alt_motion_pass,
        "any_exact_goal_pass": any_exact_goal_pass,
        "any_alt_motion_pass": any_alt_motion_pass,
        "pass_branch": agg_branch,
        "per_object_pass_branches": [c.get("pass_branch", "none") for c in per_object_checks],
        "primary_task_goal_pass": bool(primary.get("task_goal_pass") is True),
        "num_objects": len(vobjs),
        "num_passed": sum(1 for c in per_object_checks if c.get("task_goal_pass") is True),
        "all_objects_pass": all_objects_pass,
        "task_goal_pass": all_objects_pass,
        "task_goal_pass_with_balance": bool(all_objects_pass and balance_pass),
        "thresholds": thresholds,
        **other_summary,
        "per_object": per_object_checks,
    }
    return task_check, per_object_checks



# ---------------------------------------------------------------------------
# Generic geometric container-cavity detection & containment verification
# (purely MuJoCo model/data geometry; zero video/object-name hardcoding)
# ---------------------------------------------------------------------------
CONTAINER_MIN_WALL_HEIGHT_M = 0.012
CONTAINER_MIN_INNER_SPAN_M = 0.025
CONTAINER_MAX_EXTENT_M = 0.85
CONTAINER_MIN_WALL_COVERAGE = 0.88
CONTAINER_MIN_QUADRANT_COVERAGE = 0.75
CONTAINER_MAX_ANGULAR_GAP_DEG = 25.0
CONTAINER_SLOTTED_MIN_COVERAGE = 0.35
CONTAINER_SLOTTED_MIN_QUADRANT_COVERAGE = 0.30
CONTAINER_SLOTTED_MAX_ANGULAR_GAP_DEG = 15.0
CONTAINER_SLOTTED_MAX_GAP_CHORD_M = 0.016
CONTAINER_SLOTTED_MIN_QUADRANT_HITS = 8
CONTAINER_GOAL_ASSOC_TOL_M = 0.025
CONTAINER_GOAL_OUTER_WALL_TOL_M = 0.030
CONTAINER_MAX_DISP_MM = 80.0
CONTAINER_MAX_TILT_DEG = 25.0
CONTAINER_FLOOR_BELOW_TOL_M = 0.012
CONTAINER_MIN_FOOTPRINT_INSIDE_RATIO = 0.60
CONTAINER_MIN_SEATED_BELOW_RIM_RATIO = 0.15
CONTAINER_MAX_RIM_SUPPORT_FORCE_FRAC = 0.25
_CONTAINER_AZ_PROBE_N = 36
_CONTAINER_AZ_POLY_N = 72
_CONTAINER_AZ_SLOTTED_N = 180


def _rigid_body_subtree(m: mj.MjModel, children: dict[int, list[int]], root_b: int) -> list[int]:
    """Return rigid body subtree rooted at ``root_b`` (stopping at jointed or mocap child bodies)."""
    out: list[int] = []
    stack = [int(root_b)]
    seen: set[int] = set()
    while stack:
        cur = stack.pop()
        if cur in seen:
            continue
        seen.add(cur)
        out.append(cur)
        for ch in children.get(cur, ()):
            if int(m.body_jntnum[ch]) == 0 and int(m.body_mocapid[ch]) < 0:
                stack.append(ch)
    return out


def _body_can_move(m: mj.MjModel, bi: int) -> bool:
    """Return True if body ``bi`` or any ancestor has a joint or mocap degree of freedom."""
    cur = int(bi)
    visited: set[int] = set()
    while cur > 0 and cur not in visited:
        visited.add(cur)
        if int(m.body_jntnum[cur]) > 0 or int(m.body_mocapid[cur]) >= 0:
            return True
        cur = int(m.body_parentid[cur])
    return False


def _is_colliding_solid_geom(m: mj.MjModel, gi: int) -> bool:
    if gi < 0 or gi >= m.ngeom:
        return False
    if int(m.geom_type[gi]) == int(mj.mjtGeom.mjGEOM_PLANE):
        return False
    return bool(int(m.geom_contype[gi]) != 0 or int(m.geom_conaffinity[gi]) != 0)


def _geom_local_aabb(
    m: mj.MjModel,
    g_type: int,
    g_pos: np.ndarray,
    g_rot: np.ndarray,
    g_size: np.ndarray,
    geom_id: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute exact tight AABB of geom ``geom_id`` expressed in a local orthonormal frame."""
    if g_type == int(mj.mjtGeom.mjGEOM_BOX):
        half = np.abs(g_rot) @ g_size[:3]
        return g_pos - half, g_pos + half
    if g_type == int(mj.mjtGeom.mjGEOM_CYLINDER):
        r = float(g_size[0])
        h = float(g_size[1])
        u = g_rot[:, 2]
        half = np.abs(u) * h + r * np.sqrt(np.maximum(0.0, 1.0 - u * u))
        return g_pos - half, g_pos + half
    if g_type == int(mj.mjtGeom.mjGEOM_CAPSULE):
        r = float(g_size[0])
        h = float(g_size[1])
        u = g_rot[:, 2]
        half = np.abs(u) * h + r
        return g_pos - half, g_pos + half
    if g_type == int(mj.mjtGeom.mjGEOM_SPHERE):
        r = float(g_size[0])
        half = np.array([r, r, r], dtype=np.float64)
        return g_pos - half, g_pos + half
    if g_type == int(mj.mjtGeom.mjGEOM_ELLIPSOID):
        scaled = g_rot * g_size[:3][None, :]
        half = np.sqrt(np.sum(scaled * scaled, axis=1))
        return g_pos - half, g_pos + half
    if g_type == int(mj.mjtGeom.mjGEOM_MESH):
        mid = int(m.geom_dataid[geom_id])
        if 0 <= mid < m.nmesh:
            vadr = int(m.mesh_vertadr[mid])
            vnum = int(m.mesh_vertnum[mid])
            if vnum > 0:
                verts = np.asarray(m.mesh_vert[vadr:vadr + vnum], dtype=np.float64)
                v_loc = g_pos[None, :] + verts @ g_rot.T
                return v_loc.min(axis=0), v_loc.max(axis=0)
    rb = float(m.geom_rbound[geom_id])
    half = np.array([rb, rb, rb], dtype=np.float64)
    return g_pos - half, g_pos + half


def _extract_mesh_convex_hull_halfspaces(
    m: mj.MjModel,
    mid: int,
    verts_loc: np.ndarray,
    g_rot: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, float, np.ndarray] | None:
    """Extract exact MuJoCo convex-hull half-spaces (N, D, volume, hull_verts) with zero AABB fabrication.

    Prefers MuJoCo's native precompiled convex-hull polytope (``mesh_polynum``, ``mesh_polynormal``,
    ``mesh_polyvert*``); falls back to ``scipy.spatial.ConvexHull`` only when ``mesh_poly*`` is absent.
    Returns ``None`` (fail-closed) when a valid 3D convex hull cannot be obtained.
    """
    if (
        hasattr(m, "mesh_polynum")
        and hasattr(m, "mesh_polyadr")
        and hasattr(m, "mesh_polynormal")
        and hasattr(m, "mesh_polyvertadr")
        and hasattr(m, "mesh_polyvertnum")
        and hasattr(m, "mesh_polyvert")
    ):
        pnum = int(m.mesh_polynum[mid])
        padr = int(m.mesh_polyadr[mid])
        if pnum >= 4 and padr >= 0:
            normals_g = np.asarray(m.mesh_polynormal[padr:padr + pnum], dtype=np.float64)
            normals_loc = normals_g @ g_rot.T
            n_norms = np.linalg.norm(normals_loc, axis=1)
            if np.all(np.isfinite(normals_loc)) and np.all(n_norms > 1e-9):
                normals_loc = normals_loc / n_norms[:, None]
                offsets = np.empty(pnum, dtype=np.float64)
                used_vids: set[int] = set()
                centroid = verts_loc.mean(axis=0)
                vol_sum = 0.0
                valid_poly = True
                for k in range(pnum):
                    pv_adr = int(m.mesh_polyvertadr[padr + k])
                    pv_num = int(m.mesh_polyvertnum[padr + k])
                    if pv_num < 3:
                        valid_poly = False
                        break
                    p_idx = np.asarray(m.mesh_polyvert[pv_adr:pv_adr + pv_num], dtype=np.int64)
                    if np.any(p_idx < 0) or np.any(p_idx >= len(verts_loc)):
                        valid_poly = False
                        break
                    used_vids.update(int(x) for x in p_idx)
                    poly_v = verts_loc[p_idx]
                    nk = normals_loc[k]
                    offsets[k] = -float(np.dot(nk, poly_v[0]))
                    # Exact convex face area * height / 3 from interior centroid
                    h_k = float(np.dot(poly_v[0] - centroid, nk))
                    v0 = poly_v[0]
                    area_k = 0.0
                    for j in range(1, pv_num - 1):
                        area_k += 0.5 * float(np.dot(np.cross(poly_v[j] - v0, poly_v[j + 1] - v0), nk))
                    vol_sum += max(0.0, area_k) * max(0.0, h_k) / 3.0
                if valid_poly and np.all(np.isfinite(offsets)) and used_vids:
                    # Verify half-space containment of all mesh vertices within numerical tolerance
                    max_viol = float(np.max(verts_loc @ normals_loc.T + offsets[None, :]))
                    if math.isfinite(max_viol) and max_viol <= 1e-4:
                        hv = verts_loc[sorted(used_vids)]
                        return normals_loc, offsets, float(max(0.0, vol_sum)), hv
        # Native MuJoCo polytope arrays exist on MjModel; fail closed if native hull evidence is missing/invalid.
        return None

    # Secondary exact hull builder ONLY when MuJoCo build lacks mesh_poly* arrays
    try:
        from scipy.spatial import ConvexHull as _ConvexHull
    except Exception:
        return None
    if len(verts_loc) < 4:
        return None
    try:
        hull = _ConvexHull(verts_loc)
        eq = np.asarray(hull.equations, dtype=np.float64)
        if eq.ndim == 2 and eq.shape[1] == 4 and len(eq) >= 4 and np.all(np.isfinite(eq)):
            hv = verts_loc[np.asarray(hull.vertices, dtype=np.int64)]
            return eq[:, :3], eq[:, 3], float(max(0.0, float(hull.volume))), hv
    except Exception:
        return None
    return None


def _build_local_geom_entries(
    m: mj.MjModel,
    d: mj.MjData,
    geom_ids: list[int],
    origin_p: np.ndarray,
    R_frame: np.ndarray,
) -> list[dict[str, Any]]:
    """Precompute local-frame pose, tight AABB, and exact convex-hull solid for mesh geoms."""
    entries: list[dict[str, Any]] = []
    for gi in geom_ids:
        g_type = int(m.geom_type[gi])
        g_pos = R_frame.T @ (np.asarray(d.geom_xpos[gi], dtype=np.float64) - origin_p)
        g_rot = R_frame.T @ np.asarray(d.geom_xmat[gi], dtype=np.float64).reshape(3, 3)
        g_size = np.asarray(m.geom_size[gi], dtype=np.float64).copy()
        if not (np.all(np.isfinite(g_pos)) and np.all(np.isfinite(g_rot)) and np.all(np.isfinite(g_size))):
            continue
        lo, hi = _geom_local_aabb(m, g_type, g_pos, g_rot, g_size, gi)
        entry: dict[str, Any] = {
            "geom_id": gi,
            "type": g_type,
            "pos": g_pos,
            "rot": g_rot,
            "size": g_size,
            "lo": lo,
            "hi": hi,
        }
        if g_type == int(mj.mjtGeom.mjGEOM_MESH):
            entry["hull_valid"] = False
            mid = int(m.geom_dataid[gi])
            if 0 <= mid < m.nmesh:
                vadr = int(m.mesh_vertadr[mid])
                vnum = int(m.mesh_vertnum[mid])
                if vnum > 0:
                    verts = g_pos[None, :] + np.asarray(m.mesh_vert[vadr:vadr + vnum], dtype=np.float64) @ g_rot.T
                    entry["mesh_verts"] = verts
                    hull_data = _extract_mesh_convex_hull_halfspaces(m, mid, verts, g_rot)
                    if hull_data is not None:
                        normals, offsets, vol, hv = hull_data
                        entry["hull_normals"] = normals
                        entry["hull_offsets"] = offsets
                        entry["hull_volume"] = vol
                        entry["hull_verts"] = hv
                        entry["hull_valid"] = True
        entries.append(entry)
    return entries


def _ray_slab_t(o: np.ndarray, v: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> float | None:
    """Exact ray-AABB intersection distance (>= 0, or 0.0 if origin inside); None on miss."""
    t_enter = -math.inf
    t_exit = math.inf
    for k in range(3):
        vk = float(v[k])
        ok = float(o[k])
        lk = float(lo[k])
        hk = float(hi[k])
        if abs(vk) < 1e-12:
            if ok < lk - 1e-12 or ok > hk + 1e-12:
                return None
        else:
            t1 = (lk - ok) / vk
            t2 = (hk - ok) / vk
            if t1 > t2:
                t1, t2 = t2, t1
            if t1 > t_enter:
                t_enter = t1
            if t2 < t_exit:
                t_exit = t2
            if t_exit < t_enter:
                return None
    if t_exit < 0.0:
        return None
    return 0.0 if t_enter < 0.0 else float(t_enter)


def _ray_sphere_t(o: np.ndarray, v: np.ndarray, radius: float) -> float | None:
    a = float(np.dot(v, v))
    if a < 1e-15 or radius <= 0.0:
        return None
    b = float(np.dot(o, v))
    c = float(np.dot(o, o)) - radius * radius
    if c <= 0.0:
        return 0.0
    disc = b * b - a * c
    if disc < 0.0:
        return None
    s = math.sqrt(disc)
    t1 = (-b - s) / a
    t2 = (-b + s) / a
    if t2 < 0.0:
        return None
    return 0.0 if t1 < 0.0 else float(t1)


def _ray_cylinder_t(o: np.ndarray, v: np.ndarray, radius: float, half_h: float) -> float | None:
    if radius <= 0.0 or half_h <= 0.0:
        return None
    vz = float(v[2])
    oz = float(o[2])
    if abs(vz) < 1e-12:
        if abs(oz) > half_h + 1e-12:
            return None
        tz_lo, tz_hi = -math.inf, math.inf
    else:
        t1 = (-half_h - oz) / vz
        t2 = (half_h - oz) / vz
        tz_lo, tz_hi = (t1, t2) if t1 <= t2 else (t2, t1)
    a = float(v[0] * v[0] + v[1] * v[1])
    b = float(o[0] * v[0] + o[1] * v[1])
    c = float(o[0] * o[0] + o[1] * o[1]) - radius * radius
    if a < 1e-15:
        if c > 1e-12:
            return None
        tr_lo, tr_hi = -math.inf, math.inf
    else:
        disc = b * b - a * c
        if disc < 0.0:
            return None
        s = math.sqrt(disc)
        tr_lo = (-b - s) / a
        tr_hi = (-b + s) / a
    t_enter = max(tz_lo, tr_lo)
    t_exit = min(tz_hi, tr_hi)
    if t_exit < t_enter or t_exit < 0.0:
        return None
    return 0.0 if t_enter < 0.0 else float(t_enter)


def _ray_convex_hull_t(entry: dict[str, Any], o: np.ndarray, v: np.ndarray) -> float | None:
    """Exact Kay-Kajiya ray intersection against convex-hull half-spaces (fail-closed: never substitutes AABB)."""
    if not entry.get("hull_valid", False):
        return None
    normals = entry.get("hull_normals")
    offsets = entry.get("hull_offsets")
    if normals is None or offsets is None:
        return None
    num = -(normals @ o + offsets)
    den = normals @ v
    par = np.abs(den) < 1e-12
    if np.any(par & (num < -1e-9)):
        return None
    in_mask = den < -1e-12
    out_mask = den > 1e-12
    t_enter = float(np.max(num[in_mask] / den[in_mask])) if np.any(in_mask) else -math.inf
    t_exit = float(np.min(num[out_mask] / den[out_mask])) if np.any(out_mask) else math.inf
    if t_exit < t_enter - 1e-9 or t_exit < 0.0:
        return None
    return 0.0 if t_enter < 0.0 else float(t_enter)


def _ray_entry_t(entry: dict[str, Any], o: np.ndarray, v: np.ndarray) -> float | None:
    """Exact ray intersection distance (>= 0) against a single local-frame geom collision solid."""
    if _ray_slab_t(o, v, entry["lo"], entry["hi"]) is None:
        return None
    g_type = entry["type"]
    if g_type == int(mj.mjtGeom.mjGEOM_MESH):
        return _ray_convex_hull_t(entry, o, v)
    rot = entry["rot"]
    o_g = rot.T @ (o - entry["pos"])
    v_g = rot.T @ v
    sz = entry["size"]
    if g_type == int(mj.mjtGeom.mjGEOM_BOX):
        return _ray_slab_t(o_g, v_g, -sz[:3], sz[:3])
    if g_type == int(mj.mjtGeom.mjGEOM_CYLINDER):
        return _ray_cylinder_t(o_g, v_g, float(sz[0]), float(sz[1]))
    if g_type == int(mj.mjtGeom.mjGEOM_SPHERE):
        return _ray_sphere_t(o_g, v_g, float(sz[0]))
    if g_type == int(mj.mjtGeom.mjGEOM_CAPSULE):
        r, h = float(sz[0]), float(sz[1])
        hits = [
            _ray_cylinder_t(o_g, v_g, r, h),
            _ray_sphere_t(o_g - np.array([0.0, 0.0, h], dtype=np.float64), v_g, r),
            _ray_sphere_t(o_g + np.array([0.0, 0.0, h], dtype=np.float64), v_g, r),
        ]
        valid = [t for t in hits if t is not None]
        return min(valid) if valid else None
    if g_type == int(mj.mjtGeom.mjGEOM_ELLIPSOID):
        s = np.maximum(sz[:3], 1e-12)
        return _ray_sphere_t(o_g / s, v_g / s, 1.0)
    return None


def _raycast_entries(entries: list[dict[str, Any]], o: np.ndarray, v: np.ndarray) -> float | None:
    best: float | None = None
    for entry in entries:
        t = _ray_entry_t(entry, o, v)
        if t is not None and (best is None or t < best):
            best = t
            if best <= 1e-9:
                return 0.0
    return best


def _upright_alignment_matrix(R_init: np.ndarray) -> np.ndarray:
    """Compute exact body-local orthonormal rotation R_align so (R_init @ R_align)[:, 2] == [0, 0, 1]."""
    u_z = R_init.T @ np.array([0.0, 0.0, 1.0], dtype=np.float64)
    n_z = float(np.linalg.norm(u_z))
    if n_z < 1e-9:
        return np.eye(3, dtype=np.float64)
    u_z = u_z / n_z
    if u_z[2] >= 1.0 - 1e-12:
        return np.eye(3, dtype=np.float64)
    ref = np.array([1.0, 0.0, 0.0], dtype=np.float64) if abs(u_z[0]) < 0.9 else np.array([0.0, 1.0, 0.0], dtype=np.float64)
    u_x = ref - float(np.dot(ref, u_z)) * u_z
    u_x /= max(1e-12, float(np.linalg.norm(u_x)))
    u_y = np.cross(u_z, u_x)
    return np.column_stack([u_x, u_y, u_z])


def _max_circular_gap_count(valid: np.ndarray) -> int:
    """Return longest contiguous run of False values on a circular boolean ring."""
    n = len(valid)
    if n == 0:
        return 0
    if bool(np.all(valid)):
        return 0
    if not bool(np.any(valid)):
        return n
    doubled = np.concatenate([~valid, ~valid])
    best = 0
    cur = 0
    for flag in doubled:
        if flag:
            cur += 1
            if cur > best:
                best = cur
        else:
            cur = 0
    return min(best, n)


def _chord_2d(a1: float, r1: float, a2: float, r2: float) -> float:
    return math.hypot(r2 * math.cos(a2) - r1 * math.cos(a1), r2 * math.sin(a2) - r1 * math.sin(a1))


def _raycast_horizontal_single(
    entries: list[dict[str, Any]],
    cx: float,
    cy: float,
    z_slice: float,
    max_r: float,
    ang: float,
) -> tuple[bool, float]:
    """Cast a single horizontal ray at angle `ang`; return (inside_solid, hit_radius_or_nan)."""
    o = np.array([cx, cy, z_slice], dtype=np.float64)
    v = np.array([math.cos(ang), math.sin(ang), 0.0], dtype=np.float64)
    t = _raycast_entries(entries, o, v)
    if t is None:
        return False, math.nan
    if t <= 1e-6:
        return True, math.nan
    if t <= max_r:
        return False, float(t)
    return False, math.nan


def _dedup_sorted_polar_points(raw_pts: list[tuple[float, float]]) -> tuple[np.ndarray, np.ndarray]:
    """Normalize (angle, radius) wall hits into strictly increasing [0, 2*pi) order without dropping features."""
    two_pi = 2.0 * math.pi
    norm: list[tuple[float, float]] = []
    for a, r in raw_pts:
        if not (math.isfinite(a) and math.isfinite(r)):
            continue
        w = math.fmod(a, two_pi)
        if w < 0.0:
            w += two_pi
        if w >= two_pi - 1e-12:
            w = 0.0
        norm.append((w, float(r)))
    norm.sort(key=lambda pair: pair[0])
    dedup: list[tuple[float, float]] = []
    for w, r in norm:
        if dedup and abs(w - dedup[-1][0]) <= 1e-9:
            if r < dedup[-1][1]:
                dedup[-1] = (dedup[-1][0], r)
        else:
            dedup.append((w, r))
    if len(dedup) >= 2 and (two_pi - dedup[-1][0] + dedup[0][0]) <= 1e-9:
        if dedup[-1][1] < dedup[0][1]:
            dedup[0] = (dedup[0][0], dedup[-1][1])
        dedup.pop()
    return (
        np.array([p[0] for p in dedup], dtype=np.float64),
        np.array([p[1] for p in dedup], dtype=np.float64),
    )


def _max_slotted_chord_gap_m(
    radii: np.ndarray,
    angles: np.ndarray,
    *,
    entries: list[dict[str, Any]] | None = None,
    cx: float = 0.0,
    cy: float = 0.0,
    z_slice: float = 0.0,
    max_r: float = math.inf,
    max_chord_m: float = CONTAINER_SLOTTED_MAX_GAP_CHORD_M,
    max_rays: int = 1024,
    out_points: list[tuple[float, float]] | None = None,
) -> float:
    """Return max verified 2D opening/discontinuity chord (m) across all consecutive valid ray hits.

    When `entries` is provided, any consecutive pair whose coarse chord exceeds `max_chord_m`
    is adaptively bisected with live horizontal raycasts so continuous solid walls at shallow
    grazing angles (e.g. elongated rectangular trays with narrow slots) converge to sub-threshold
    chords while genuine openings > `max_chord_m` and adjacent radial jumps fail closed.
    When `out_points` is provided, ALL original and adaptively discovered valid `(angle, radius)`
    wall hits are recorded so inward wall features are preserved into containment polygon construction.
    """
    valid_idx = np.where(np.isfinite(radii))[0]
    if len(valid_idx) < 2:
        return math.inf
    if out_points is not None:
        for idx in valid_idx:
            out_points.append((float(angles[int(idx)]), float(radii[int(idx)])))
    thresh = float(max_chord_m) + 1e-9
    max_chord = 0.0
    m = len(valid_idx)
    budget = [max(0, int(max_rays))]
    min_edge_dtheta = 2e-4  # ~0.0115 deg (~0.09 mm arc at r=0.45 m) for hit/miss opening edges
    min_solid_dtheta = 1e-5  # ~0.00057 deg so steep grazing solid walls converge while radial jumps still fail closed
    max_depth = 14

    for k in range(m):
        i1 = int(valid_idx[k])
        i2 = int(valid_idx[(k + 1) % m])
        a1 = float(angles[i1])
        r1 = float(radii[i1])
        a2 = float(angles[i2])
        r2 = float(radii[i2])
        if k == m - 1:
            a2 += 2.0 * math.pi
        c0 = _chord_2d(a1, r1, a2, r2)
        if c0 <= thresh:
            if c0 > max_chord:
                max_chord = c0
            continue
        if entries is None:
            if c0 > max_chord:
                max_chord = c0
            continue

        stack: list[tuple[float, float, float, float, int]] = [(a1, r1, a2, r2, 0)]
        while stack:
            la, lr, ra, rr, depth = stack.pop()
            seg_chord = _chord_2d(la, lr, ra, rr)
            if seg_chord <= thresh:
                if seg_chord > max_chord:
                    max_chord = seg_chord
                continue
            if depth >= max_depth or (ra - la) <= min_solid_dtheta:
                # Radial discontinuity or unresolved wall gap > max_chord_m -> fail closed
                return max(max_chord, seg_chord)
            if budget[0] <= 0:
                return math.inf

            ma = 0.5 * (la + ra)
            budget[0] -= 1
            ins_m, mr = _raycast_horizontal_single(entries, cx, cy, z_slice, max_r, ma)
            if ins_m:
                return math.inf
            if math.isfinite(mr):
                if out_points is not None:
                    out_points.append((ma, mr))
                # Continuous grazing wall converges; radial jump still fails at depth/dtheta limit
                stack.append((ma, mr, ra, rr, depth + 1))
                stack.append((la, lr, ma, mr, depth + 1))
            else:
                # Genuine opening at midpoint: bisect both wall edges to locate exact gap chord
                l_lo_a, l_lo_r = la, lr
                l_hi_a = ma
                while (l_hi_a - l_lo_a) > min_edge_dtheta and budget[0] > 0:
                    mid_a = 0.5 * (l_lo_a + l_hi_a)
                    budget[0] -= 1
                    ins_l, mid_r = _raycast_horizontal_single(entries, cx, cy, z_slice, max_r, mid_a)
                    if ins_l:
                        return math.inf
                    if math.isfinite(mid_r):
                        if out_points is not None:
                            out_points.append((mid_a, mid_r))
                        sub_c = _chord_2d(l_lo_a, l_lo_r, mid_a, mid_r)
                        if sub_c > thresh:
                            stack.append((l_lo_a, l_lo_r, mid_a, mid_r, depth + 1))
                        elif sub_c > max_chord:
                            max_chord = sub_c
                        l_lo_a, l_lo_r = mid_a, mid_r
                    else:
                        l_hi_a = mid_a

                r_lo_a = ma
                r_hi_a, r_hi_r = ra, rr
                while (r_hi_a - r_lo_a) > min_edge_dtheta and budget[0] > 0:
                    mid_a = 0.5 * (r_lo_a + r_hi_a)
                    budget[0] -= 1
                    ins_r, mid_r = _raycast_horizontal_single(entries, cx, cy, z_slice, max_r, mid_a)
                    if ins_r:
                        return math.inf
                    if math.isfinite(mid_r):
                        if out_points is not None:
                            out_points.append((mid_a, mid_r))
                        sub_c = _chord_2d(mid_a, mid_r, r_hi_a, r_hi_r)
                        if sub_c > thresh:
                            stack.append((mid_a, mid_r, r_hi_a, r_hi_r, depth + 1))
                        elif sub_c > max_chord:
                            max_chord = sub_c
                        r_hi_a, r_hi_r = mid_a, mid_r
                    else:
                        r_lo_a = mid_a

                gap_chord = _chord_2d(l_lo_a, l_lo_r, r_hi_a, r_hi_r)
                if gap_chord > thresh:
                    return max(max_chord, gap_chord)
                if gap_chord > max_chord:
                    max_chord = gap_chord
    return max_chord


def _cast_horizontal_ring(
    entries: list[dict[str, Any]],
    cx: float,
    cy: float,
    z_slice: float,
    max_r: float,
    n_az: int,
) -> tuple[bool, np.ndarray, np.ndarray]:
    """Cast n_az horizontal rays; return (inside_solid, radii, angles)."""
    angles = np.linspace(0.0, 2.0 * math.pi, n_az, endpoint=False)
    o = np.array([cx, cy, z_slice], dtype=np.float64)
    radii = np.full(n_az, np.nan, dtype=np.float64)
    for k, ang in enumerate(angles):
        v = np.array([math.cos(ang), math.sin(ang), 0.0], dtype=np.float64)
        t = _raycast_entries(entries, o, v)
        if t is None:
            continue
        if t <= 1e-6:
            return True, radii, angles
        if t <= max_r:
            radii[k] = t
    return False, radii, angles


def _probe_horizontal_enclosure_detailed(
    entries: list[dict[str, Any]],
    cx: float,
    cy: float,
    z_slice: float,
    max_r: float,
    n_az: int = _CONTAINER_AZ_PROBE_N,
) -> tuple[bool, float, np.ndarray, np.ndarray, bool]:
    """Cast radial horizontal rays at z_slice; return (ok, cov, angles, radii, is_refined_points).

    Continuous walls require >=88% coverage, <=25 deg boundary-to-boundary gap, and >=75% per quadrant.
    Dense slotted perimeters (e.g. wire baskets, spoked rim plates, slotted rectangular trays) are checked at
    180-ray resolution with adaptive bisection and return ALL original + refined valid wall hit (angle, radius)
    pairs so inward geometric features are preserved verbatim into containment polygon construction.
    """
    inside_solid, radii, angles = _cast_horizontal_ring(entries, cx, cy, z_slice, max_r, n_az)
    if inside_solid:
        return False, 0.0, angles, radii, False
    valid = np.isfinite(radii)
    cov = float(np.mean(valid))
    q_step = max(1, n_az // 4)
    quad_hits = [
        int(np.sum(valid[q * q_step:(q + 1) * q_step if q < 3 else n_az]))
        for q in range(4)
    ]
    quad_covs = [
        float(np.mean(valid[q * q_step:(q + 1) * q_step if q < 3 else n_az]))
        for q in range(4)
    ]

    if cov >= CONTAINER_MIN_WALL_COVERAGE:
        gap_count = _max_circular_gap_count(valid)
        # Angular span between bracketing valid wall hits is (gap_count + 1) * step when gap_count > 0.
        max_gap_deg = 0.0 if gap_count == 0 else float(gap_count + 1) * (360.0 / float(n_az))
        if (
            max_gap_deg <= CONTAINER_MAX_ANGULAR_GAP_DEG + 1e-9
            and all(qc >= CONTAINER_MIN_QUADRANT_COVERAGE for qc in quad_covs)
        ):
            return True, cov, angles, radii, False

    # Dense slotted / spoked / wire-basket perimeter check (only triggered when coarse probe hits all 4 quadrants)
    if cov >= 0.25 and all(qh >= 1 for qh in quad_hits):
        n_fine = max(n_az, _CONTAINER_AZ_SLOTTED_N)
        inside_f, rad_f, ang_f = _cast_horizontal_ring(entries, cx, cy, z_slice, max_r, n_fine)
        if inside_f:
            return False, 0.0, angles, radii, False
        valid_f = np.isfinite(rad_f)
        cov_f = float(np.mean(valid_f))
        if cov_f >= CONTAINER_SLOTTED_MIN_COVERAGE:
            gap_count_f = _max_circular_gap_count(valid_f)
            max_gap_deg_f = 0.0 if gap_count_f == 0 else float(gap_count_f + 1) * (360.0 / float(n_fine))
            if max_gap_deg_f <= CONTAINER_SLOTTED_MAX_ANGULAR_GAP_DEG + 1e-9:
                q_step_f = max(1, n_fine // 4)
                quads_ok_f = True
                for q in range(4):
                    qs = valid_f[q * q_step_f:(q + 1) * q_step_f if q < 3 else n_fine]
                    if len(qs) == 0 or float(np.mean(qs)) < CONTAINER_SLOTTED_MIN_QUADRANT_COVERAGE or int(np.sum(qs)) < CONTAINER_SLOTTED_MIN_QUADRANT_HITS:
                        quads_ok_f = False
                        break
                if quads_ok_f:
                    refined_pts: list[tuple[float, float]] = []
                    max_chord_m = _max_slotted_chord_gap_m(
                        rad_f,
                        ang_f,
                        entries=entries,
                        cx=cx,
                        cy=cy,
                        z_slice=z_slice,
                        max_r=max_r,
                        out_points=refined_pts,
                    )
                    if math.isfinite(max_chord_m) and max_chord_m <= CONTAINER_SLOTTED_MAX_GAP_CHORD_M + 1e-9:
                        ref_ang, ref_rad = _dedup_sorted_polar_points(refined_pts)
                        if len(ref_rad) >= 4:
                            return True, cov_f, ref_ang, ref_rad, True
    return False, cov, angles, radii, False


def _probe_horizontal_enclosure(
    entries: list[dict[str, Any]],
    cx: float,
    cy: float,
    z_slice: float,
    max_r: float,
    n_az: int = _CONTAINER_AZ_PROBE_N,
) -> tuple[bool, float, np.ndarray]:
    """Compatibility wrapper returning (ok, cov, radii) for callers unpacking 3 values."""
    ok, cov, _ang, rad, _ref = _probe_horizontal_enclosure_detailed(entries, cx, cy, z_slice, max_r, n_az=n_az)
    return ok, cov, rad


def _polygon_from_enclosure_points(
    cx: float,
    cy: float,
    angles: np.ndarray,
    radii: np.ndarray,
    *,
    is_refined: bool = False,
) -> np.ndarray | None:
    """Build closed 2D inner cavity polygon from enclosure ray hits (preserves all adaptively refined wall features)."""
    m_az = len(radii)
    if m_az < 4 or len(angles) != m_az:
        return None
    valid_idx = np.where(np.isfinite(radii) & np.isfinite(angles))[0]
    if len(valid_idx) < 4:
        return None
    if is_refined:
        # Adaptively refined boundary: emit every verified hit vertex in exact sorted angular order (never bridge across notches)
        return np.column_stack([cx + radii[valid_idx] * np.cos(angles[valid_idx]), cy + radii[valid_idx] * np.sin(angles[valid_idx])])
    if len(valid_idx) >= int(math.ceil(CONTAINER_MIN_WALL_COVERAGE * m_az)):
        if len(valid_idx) < m_az:
            ext_idx = np.concatenate([valid_idx - m_az, valid_idx, valid_idx + m_az])
            ext_val = np.concatenate([radii[valid_idx], radii[valid_idx], radii[valid_idx]])
            rad_full = np.interp(np.arange(m_az, dtype=np.float64), ext_idx.astype(np.float64), ext_val)
        else:
            rad_full = radii
        return np.column_stack([cx + rad_full * np.cos(angles), cy + rad_full * np.sin(angles)])
    return np.column_stack([cx + radii[valid_idx] * np.cos(angles[valid_idx]), cy + radii[valid_idx] * np.sin(angles[valid_idx])])


def _build_exact_polygon_at_z(
    entries: list[dict[str, Any]],
    cx: float,
    cy: float,
    z_slice: float,
    max_r: float,
    n_az: int = _CONTAINER_AZ_PROBE_N,
) -> np.ndarray | None:
    """Trace closed 2D inner cavity polygon strictly at exact z_slice (ZERO vertical jitter)."""
    ok, _cov, ang, rad, is_ref = _probe_horizontal_enclosure_detailed(entries, cx, cy, z_slice, max_r, n_az=n_az)
    if not ok:
        return None
    return _polygon_from_enclosure_points(cx, cy, ang, rad, is_refined=is_ref)


def _build_inner_polygon_from_rays(
    entries: list[dict[str, Any]],
    cx: float,
    cy: float,
    z_slice: float,
    max_r: float,
    n_az: int = _CONTAINER_AZ_POLY_N,
) -> np.ndarray | None:
    """Trace closed 2D inner cavity wall polygon at z_slice (trying +-2mm seam jitter only)."""
    best_ang: np.ndarray | None = None
    best_radii: np.ndarray | None = None
    best_ref = False
    best_cov = -1.0
    for dz in (0.0, 0.002, -0.002):
        ok, cov, ang, rad, is_ref = _probe_horizontal_enclosure_detailed(entries, cx, cy, z_slice + dz, max_r, n_az=n_az)
        if ok and cov > best_cov:
            best_cov = cov
            best_ang = ang
            best_radii = rad
            best_ref = is_ref
            if cov >= 0.99:
                break
    if best_radii is None or best_ang is None:
        return None
    return _polygon_from_enclosure_points(cx, cy, best_ang, best_radii, is_refined=best_ref)


def _polygon_area_2d(poly: np.ndarray) -> float:
    x = poly[:, 0]
    y = poly[:, 1]
    return 0.5 * abs(float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))


def _points_in_polygon_2d(pts: np.ndarray, poly: np.ndarray) -> np.ndarray:
    """Vectorized ray-casting point-in-polygon test for pts (M, 2) and closed polygon (K, 2)."""
    px = pts[:, 0:1]
    py = pts[:, 1:2]
    ax = poly[:, 0][None, :]
    ay = poly[:, 1][None, :]
    bx = np.roll(poly[:, 0], -1)[None, :]
    by = np.roll(poly[:, 1], -1)[None, :]
    cond_y = (ay > py) != (by > py)
    denom = np.where(np.abs(by - ay) > 1e-15, by - ay, 1e-15)
    x_int = (bx - ax) * (py - ay) / denom + ax
    crossings = cond_y & (px < x_int)
    return (np.sum(crossings, axis=1) % 2) == 1


def _signed_distance_to_polygon_2d(q: np.ndarray, poly: np.ndarray) -> float:
    """Exact signed Euclidean distance from 2D point q to closed polygon (positive inside, negative outside)."""
    a = poly
    b = np.roll(poly, -1, axis=0)
    ab = b - a
    denom = np.sum(ab * ab, axis=1)
    t = np.clip(np.sum((q[None, :] - a) * ab, axis=1) / np.maximum(denom, 1e-18), 0.0, 1.0)
    proj = a + t[:, None] * ab
    d_min = float(np.sqrt(np.min(np.sum((q[None, :] - proj) ** 2, axis=1))))
    if d_min <= 1e-9:
        return 0.0
    inside = bool(_points_in_polygon_2d(q[None, :], poly)[0])
    return d_min if inside else -d_min


def _extract_cavity_from_entries(
    entries: list[dict[str, Any]],
    *,
    body_id: int,
    body_name: str,
    is_movable_body: bool,
    origin_p: np.ndarray,
    R_cav: np.ndarray,
    R_align: np.ndarray,
    goal_xy_local: np.ndarray | None = None,
    fallback_floor_z_local: float | None = None,
    is_static_cluster: bool = False,
) -> dict[str, Any] | None:
    """Detect whether a multi-geom collision collection forms an open-top, continuously walled cavity.

    Requires >= 2 valid collision solids (fails closed if any mesh geom lacks exact convex-hull
    evidence). Enforces boundary-to-boundary angular gap bounds and wall continuity right down
    to the floor (<= floor_z + 4mm) plus independent 3-band inner polygon construction.
    """
    if len(entries) < 2:
        return None
    if any(e["type"] == int(mj.mjtGeom.mjGEOM_MESH) and not e.get("hull_valid", False) for e in entries):
        return None
    lo = np.min(np.stack([e["lo"] for e in entries], axis=0), axis=0)
    hi = np.max(np.stack([e["hi"] for e in entries], axis=0), axis=0)
    ext = hi - lo
    if (
        ((not is_static_cluster) and (float(ext[0]) > CONTAINER_MAX_EXTENT_M or float(ext[1]) > CONTAINER_MAX_EXTENT_M))
        or float(ext[0]) < CONTAINER_MIN_INNER_SPAN_M
        or float(ext[1]) < CONTAINER_MIN_INNER_SPAN_M
        or float(ext[2]) < CONTAINER_MIN_WALL_HEIGHT_M
    ):
        return None

    if is_static_cluster and goal_xy_local is not None:
        gx0, gy0 = float(goal_xy_local[0]), float(goal_xy_local[1])
        xs = np.linspace(max(float(lo[0]), gx0 - 0.12), min(float(hi[0]), gx0 + 0.12), 9)
        ys = np.linspace(max(float(lo[1]), gy0 - 0.12), min(float(hi[1]), gy0 + 0.12), 9)
    else:
        nx = 13
        ny = 13
        xs = np.linspace(float(lo[0]) + 0.04 * float(ext[0]), float(hi[0]) - 0.04 * float(ext[0]), nx)
        ys = np.linspace(float(lo[1]) + 0.04 * float(ext[1]), float(hi[1]) - 0.04 * float(ext[1]), ny)
    z_ray_start = float(hi[2]) + 0.05
    v_down = np.array([0.0, 0.0, -1.0], dtype=np.float64)
    v_up = np.array([0.0, 0.0, 1.0], dtype=np.float64)

    recessed_pts: list[tuple[float, float, float]] = []
    for x in xs:
        for y in ys:
            t = _raycast_entries(entries, np.array([x, y, z_ray_start], dtype=np.float64), v_down)
            if t is not None:
                zh = z_ray_start - t
                if zh <= float(hi[2]) - CONTAINER_MIN_WALL_HEIGHT_M + 1e-6:
                    recessed_pts.append((float(x), float(y), float(zh)))

    candidate_seeds: list[tuple[float, float, float, bool]] = []
    if goal_xy_local is not None:
        gx, gy = float(goal_xy_local[0]), float(goal_xy_local[1])
        if (lo[0] <= gx <= hi[0]) and (lo[1] <= gy <= hi[1]):
            t_g = _raycast_entries(entries, np.array([gx, gy, z_ray_start], dtype=np.float64), v_down)
            if t_g is not None:
                zh_g = z_ray_start - t_g
                if zh_g <= float(hi[2]) - CONTAINER_MIN_WALL_HEIGHT_M + 1e-6:
                    candidate_seeds.append((gx, gy, float(zh_g), True))
            else:
                fz = float(fallback_floor_z_local) if fallback_floor_z_local is not None else float(lo[2])
                if fz <= float(hi[2]) - CONTAINER_MIN_WALL_HEIGHT_M + 1e-6:
                    candidate_seeds.append((gx, gy, fz, False))

    if recessed_pts:
        arr = np.asarray(recessed_pts, dtype=np.float64)
        min_rz = float(np.min(arr[:, 2]))
        low_band = arr[arr[:, 2] <= min_rz + 0.008]
        if len(low_band) > 0:
            med_x = float(np.median(low_band[:, 0]))
            med_y = float(np.median(low_band[:, 1]))
            t_m = _raycast_entries(entries, np.array([med_x, med_y, z_ray_start], dtype=np.float64), v_down)
            if t_m is not None:
                candidate_seeds.append((med_x, med_y, float(z_ray_start - t_m), True))
            mean_x = float(np.mean(low_band[:, 0]))
            mean_y = float(np.mean(low_band[:, 1]))
            t_mn = _raycast_entries(entries, np.array([mean_x, mean_y, z_ray_start], dtype=np.float64), v_down)
            if t_mn is not None:
                candidate_seeds.append((mean_x, mean_y, float(z_ray_start - t_mn), True))

    if not is_static_cluster:
        cx0 = 0.5 * float(lo[0] + hi[0])
        cy0 = 0.5 * float(lo[1] + hi[1])
        t_c0 = _raycast_entries(entries, np.array([cx0, cy0, z_ray_start], dtype=np.float64), v_down)
        if t_c0 is not None:
            zh0 = z_ray_start - t_c0
            if zh0 <= float(hi[2]) - CONTAINER_MIN_WALL_HEIGHT_M + 1e-6:
                candidate_seeds.append((cx0, cy0, float(zh0), True))
        else:
            fz = float(fallback_floor_z_local) if fallback_floor_z_local is not None else float(lo[2])
            if fz <= float(hi[2]) - CONTAINER_MIN_WALL_HEIGHT_M + 1e-6:
                candidate_seeds.append((cx0, cy0, fz, False))

    if not candidate_seeds:
        return None

    max_r = min(CONTAINER_MAX_EXTENT_M, float(math.hypot(float(ext[0]), float(ext[1]))) + 0.02)
    best_cand: dict[str, Any] | None = None

    for sx, sy, fz, has_floor in candidate_seeds:
        t_up = _raycast_entries(entries, np.array([sx, sy, fz + 0.0025], dtype=np.float64), v_up)
        if t_up is not None:
            continue
        max_possible_wall = float(hi[2]) - fz
        if max_possible_wall < CONTAINER_MIN_WALL_HEIGHT_M - 1e-6:
            continue
        z_levels: list[float] = list(
            np.linspace(fz + 0.003, float(hi[2]) - 0.001, 14)
        )
        for e in entries:
            elo_z, ehi_z = float(e["lo"][2]), float(e["hi"][2])
            if ehi_z > fz + 0.003:
                z_levels.append(min(float(hi[2]) - 0.001, ehi_z - 0.001))
                mid_ez = 0.5 * (max(elo_z, fz + 0.002) + ehi_z)
                if fz + 0.002 < mid_ez < float(hi[2]) - 0.0005:
                    z_levels.append(mid_ez)
        z_levels = sorted({round(z, 5) for z in z_levels if fz + 0.002 <= z <= float(hi[2]) - 0.0005})
        if not z_levels:
            continue

        enclosed_zs: list[tuple[float, np.ndarray, np.ndarray]] = []
        for zs in z_levels:
            ok, _cov, ang, rad, _ref = _probe_horizontal_enclosure_detailed(entries, sx, sy, zs, max_r, n_az=_CONTAINER_AZ_PROBE_N)
            if ok:
                enclosed_zs.append((zs, ang, rad))
        if not enclosed_zs:
            continue

        rim_z = max(z for z, _, _ in enclosed_zs)
        for e in entries:
            ehi_z = float(e["hi"][2])
            if rim_z <= ehi_z <= rim_z + 0.0025:
                ok_top, _, _ = _probe_horizontal_enclosure(entries, sx, sy, ehi_z - 0.0005, max_r, n_az=_CONTAINER_AZ_PROBE_N)
                if ok_top:
                    rim_z = max(rim_z, ehi_z)

        wall_h = rim_z - fz
        if wall_h < CONTAINER_MIN_WALL_HEIGHT_M - 1e-6:
            continue

        # Re-center seed inside the middle slice cavity for clean star-shaped polygon tracing
        z_mid_target = fz + 0.50 * wall_h
        mid_z, mid_ang, mid_rad = min(enclosed_zs, key=lambda item: abs(item[0] - z_mid_target))
        vmask = np.isfinite(mid_rad) & np.isfinite(mid_ang)
        hx = sx + mid_rad[vmask] * np.cos(mid_ang[vmask])
        hy = sy + mid_rad[vmask] * np.sin(mid_ang[vmask])
        rcx = 0.5 * float(np.min(hx) + np.max(hx))
        rcy = 0.5 * float(np.min(hy) + np.max(hy))
        t_rc_up = _raycast_entries(entries, np.array([rcx, rcy, fz + 0.0025], dtype=np.float64), v_up)
        if t_rc_up is None:
            t_rc_dn = _raycast_entries(entries, np.array([rcx, rcy, z_ray_start], dtype=np.float64), v_down)
            if has_floor and t_rc_dn is not None:
                fz_rc = float(z_ray_start - t_rc_dn)
                if abs(fz_rc - fz) <= 0.015:
                    sx, sy, fz = rcx, rcy, fz_rc
            elif not has_floor and t_rc_dn is None:
                sx, sy = rcx, rcy

        wall_h = rim_z - fz
        if wall_h < CONTAINER_MIN_WALL_HEIGHT_M - 1e-6:
            continue

        # Strict near-floor wall continuity check: walls must enclose within <=4mm of floor_z
        # (rejects raised walls starting 8mm+ above floor where small objects fit underneath).
        wall_base_z_local: float | None = None
        for dz_base in (0.0015, 0.0025, 0.0035, 0.0040):
            zb = fz + dz_base
            if zb >= rim_z - 0.001:
                break
            if _probe_horizontal_enclosure(entries, sx, sy, zb, max_r, n_az=_CONTAINER_AZ_PROBE_N)[0]:
                wall_base_z_local = zb
                break
        if wall_base_z_local is None:
            continue

        # Build exact 72-ray inner wall polygons independently at ALL 3 height bands (never inherit higher poly)
        z_lo = min(rim_z - 0.0015, max(fz + 0.003, fz + 0.22 * wall_h))
        z_mid = min(rim_z - 0.0015, max(fz + 0.003, fz + 0.50 * wall_h))
        z_hi = min(rim_z - 0.0012, max(fz + 0.003, fz + 0.82 * wall_h))
        poly_lo = _build_inner_polygon_from_rays(entries, sx, sy, z_lo, max_r, n_az=_CONTAINER_AZ_POLY_N)
        poly_mid = _build_inner_polygon_from_rays(entries, sx, sy, z_mid, max_r, n_az=_CONTAINER_AZ_POLY_N)
        poly_hi = _build_inner_polygon_from_rays(entries, sx, sy, z_hi, max_r, n_az=_CONTAINER_AZ_POLY_N)
        if poly_lo is None or poly_mid is None or poly_hi is None:
            continue

        inner_ext = poly_mid.max(axis=0) - poly_mid.min(axis=0)
        if (
            float(inner_ext[0]) < CONTAINER_MIN_INNER_SPAN_M
            or float(inner_ext[1]) < CONTAINER_MIN_INNER_SPAN_M
            or float(inner_ext[0]) > CONTAINER_MAX_EXTENT_M
            or float(inner_ext[1]) > CONTAINER_MAX_EXTENT_M
        ):
            continue

        area = _polygon_area_2d(poly_mid)
        if is_static_cluster:
            poly_lo_xy = poly_mid.min(axis=0) - 0.025
            poly_hi_xy = poly_mid.max(axis=0) + 0.025
            outer_lo = np.array([poly_lo_xy[0], poly_lo_xy[1], float(fz)], dtype=np.float64)
            outer_hi = np.array([poly_hi_xy[0], poly_hi_xy[1], float(rim_z)], dtype=np.float64)
        else:
            outer_lo = lo.copy()
            outer_hi = hi.copy()
        cand = {
            "body_id": int(body_id),
            "body_name": str(body_name),
            "is_movable_body": bool(is_movable_body),
            "geom_ids": {int(e["geom_id"]) for e in entries},
            "entries": entries,
            "max_r": float(max_r),
            "origin_init": origin_p.copy(),
            "R_cav_init": R_cav.copy(),
            "R_align": R_align.copy(),
            "center_local_xy": np.array([sx, sy], dtype=np.float64),
            "floor_z_local": float(fz),
            "wall_base_z_local": float(wall_base_z_local),
            "rim_z_local": float(rim_z),
            "wall_height_m": float(wall_h),
            "has_solid_floor": bool(has_floor),
            "outer_lo": outer_lo,
            "outer_hi": outer_hi,
            "z_bands": (float(z_lo), float(z_mid), float(z_hi)),
            "polys": (poly_lo, poly_mid, poly_hi),
            "inner_area_m2": float(area),
            "lo_z_world_init": float(origin_p[2] + lo[2]),
            "floor_z_world_init": float(origin_p[2] + fz),
            "rim_z_world_init": float(origin_p[2] + rim_z),
        }
        if best_cand is None or (cand["wall_height_m"], cand["inner_area_m2"]) > (
            best_cand["wall_height_m"],
            best_cand["inner_area_m2"],
        ):
            best_cand = cand
    return best_cand


def _select_poly_for_z(cav: dict[str, Any], z_local: float) -> np.ndarray:
    z_lo, z_mid, z_hi = cav["z_bands"]
    polys = cav["polys"]
    dists = (abs(z_local - z_lo), abs(z_local - z_mid), abs(z_local - z_hi))
    return polys[int(np.argmin(dists))]


def _geom_volume_estimate(entry: dict[str, Any]) -> float:
    """Analytical volume (m^3) of a collision geom for volume-weighted object sampling."""
    gt = entry["type"]
    sz = entry["size"]
    if gt == int(mj.mjtGeom.mjGEOM_BOX):
        vol = 8.0 * float(sz[0]) * float(sz[1]) * float(sz[2])
    elif gt == int(mj.mjtGeom.mjGEOM_CYLINDER):
        vol = 2.0 * math.pi * float(sz[0]) * float(sz[0]) * float(sz[1])
    elif gt == int(mj.mjtGeom.mjGEOM_SPHERE):
        vol = (4.0 / 3.0) * math.pi * (float(sz[0]) ** 3)
    elif gt == int(mj.mjtGeom.mjGEOM_CAPSULE):
        r, h = float(sz[0]), float(sz[1])
        vol = 2.0 * math.pi * r * r * h + (4.0 / 3.0) * math.pi * (r ** 3)
    elif gt == int(mj.mjtGeom.mjGEOM_ELLIPSOID):
        vol = (4.0 / 3.0) * math.pi * float(sz[0]) * float(sz[1]) * float(sz[2])
    elif gt == int(mj.mjtGeom.mjGEOM_MESH):
        vol = float(entry.get("hull_volume", 0.0))
        if vol <= 0.0:
            ext = np.maximum(entry["hi"] - entry["lo"], 1e-4)
            vol = float(ext[0] * ext[1] * ext[2])
    else:
        ext = np.maximum(entry["hi"] - entry["lo"], 1e-4)
        vol = float(ext[0] * ext[1] * ext[2])
    return max(1e-10, float(vol))


def _sample_object_points_in_frame(
    m: mj.MjModel,
    d: mj.MjData,
    obj_body_id: int,
    children: dict[int, list[int]],
    origin_p: np.ndarray,
    R_cav: np.ndarray,
) -> tuple[np.ndarray, float, float, np.ndarray, np.ndarray, set[int]] | None:
    """Return (com_local, bottom_z_local, top_z_local, sample_points_local, point_weights, obj_geom_ids)."""
    sub = _rigid_body_subtree(m, children, obj_body_id)
    gids: list[int] = []
    for bi in sub:
        gadr = int(m.body_geomadr[bi])
        gnum = int(m.body_geomnum[bi])
        for gi in range(gadr, gadr + gnum):
            if _is_colliding_solid_geom(m, gi):
                gids.append(gi)
    if not gids:
        return None
    entries = _build_local_geom_entries(m, d, gids, origin_p, R_cav)
    if not entries:
        return None
    lo = np.min(np.stack([e["lo"] for e in entries], axis=0), axis=0)
    hi = np.max(np.stack([e["hi"] for e in entries], axis=0), axis=0)
    bottom_z = float(lo[2])
    top_z = float(hi[2])

    pts_list: list[np.ndarray] = []
    wts_list: list[np.ndarray] = []
    for e in entries:
        gt = e["type"]
        gp = e["pos"]
        gr = e["rot"]
        sz = e["size"]
        vol = _geom_volume_estimate(e)
        if gt == int(mj.mjtGeom.mjGEOM_BOX):
            nx = min(9, max(3, int(math.ceil(2.0 * float(sz[0]) / 0.025)) + 1))
            ny = min(9, max(3, int(math.ceil(2.0 * float(sz[1]) / 0.025)) + 1))
            nz = min(9, max(5, int(math.ceil(2.0 * float(sz[2]) / 0.015)) + 1))
            gx, gy, gz = np.meshgrid(
                np.linspace(-0.95 * sz[0], 0.95 * sz[0], nx),
                np.linspace(-0.95 * sz[1], 0.95 * sz[1], ny),
                np.linspace(-0.95 * sz[2], 0.95 * sz[2], nz),
                indexing="ij",
            )
            loc = np.column_stack([gx.ravel(), gy.ravel(), gz.ravel()])
            g_pts = gp[None, :] + loc @ gr.T
        elif gt in (int(mj.mjtGeom.mjGEOM_CYLINDER), int(mj.mjtGeom.mjGEOM_CAPSULE)):
            r, h = float(sz[0]), float(sz[1])
            nz = min(13, max(5, int(math.ceil(2.0 * h / 0.015)) + 1))
            angs = np.linspace(0.0, 2.0 * math.pi, 8, endpoint=False)
            zs = np.linspace(-0.95 * h, 0.95 * h, nz)
            ring = np.array(
                [[0.0, 0.0, z] for z in zs]
                + [[0.95 * r * math.cos(a), 0.95 * r * math.sin(a), z] for z in zs for a in angs],
                dtype=np.float64,
            )
            if gt == int(mj.mjtGeom.mjGEOM_CAPSULE):
                caps = np.array([[0.0, 0.0, h + 0.95 * r], [0.0, 0.0, -(h + 0.95 * r)]], dtype=np.float64)
                ring = np.vstack([ring, caps])
            g_pts = gp[None, :] + ring @ gr.T
        elif gt in (int(mj.mjtGeom.mjGEOM_SPHERE), int(mj.mjtGeom.mjGEOM_ELLIPSOID)):
            rad = np.array([sz[0], sz[0], sz[0]], dtype=np.float64) if gt == int(mj.mjtGeom.mjGEOM_SPHERE) else sz[:3]
            axes = np.array([
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0], [-1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0], [0.0, -1.0, 0.0],
                [0.0, 0.0, 1.0], [0.0, 0.0, -1.0],
            ], dtype=np.float64)
            octs = np.array([
                [sx, sy, sz_i] for sx in (-1.0, 1.0) for sy in (-1.0, 1.0) for sz_i in (-1.0, 1.0)
            ], dtype=np.float64) / math.sqrt(3.0)
            mid_octs = octs * 0.5
            loc = np.vstack([axes, octs, mid_octs]) * (0.95 * rad[None, :])
            g_pts = gp[None, :] + loc @ gr.T
        elif gt == int(mj.mjtGeom.mjGEOM_MESH) and ("hull_verts" in e or "mesh_verts" in e):
            mv = e.get("hull_verts", e["mesh_verts"])
            if len(mv) > 256:
                idx = np.linspace(0, len(mv) - 1, 256, dtype=np.int64)
                mv = mv[idx]
            g_pts = mv
        else:
            c = 0.5 * (e["lo"] + e["hi"])
            g_pts = c[None, :]
        pts_list.append(g_pts)
        wts_list.append(np.full(len(g_pts), vol / float(max(1, len(g_pts))), dtype=np.float64))

    # Aggregate mass-weighted COM over the ENTIRE welded rigid subtree (consistent with sampled geoms!)
    total_mass = 0.0
    weighted_pos_w = np.zeros(3, dtype=np.float64)
    for bi in sub:
        bm = float(m.body_mass[bi])
        if (not math.isfinite(bm)) or bm < 0.0:
            return None
        if bm > 1e-12:
            xp = np.asarray(d.xipos[bi], dtype=np.float64)
            if not np.all(np.isfinite(xp)):
                return None
            weighted_pos_w += bm * xp
            total_mass += bm
    if total_mass > 1e-12:
        com_local = R_cav.T @ ((weighted_pos_w / total_mass) - origin_p)
    elif pts_list:
        pts_tmp = np.vstack(pts_list)
        wts_tmp = np.concatenate(wts_list)
        w_sum = float(np.sum(wts_tmp))
        com_local = (np.sum(pts_tmp * wts_tmp[:, None], axis=0) / w_sum) if w_sum > 0.0 else (0.5 * (lo + hi))
    else:
        com_local = 0.5 * (lo + hi)
    if not np.all(np.isfinite(com_local)):
        return None

    pts = np.vstack(pts_list) if pts_list else com_local[None, :]
    wts = np.concatenate(wts_list) if wts_list else np.ones(len(pts), dtype=np.float64)
    return com_local, bottom_z, top_z, pts, wts, {int(gi) for gi in gids}


def _has_rim_supported_load(
    m: mj.MjModel,
    d_final: mj.MjData,
    obj_geom_ids: set[int],
    container_geom_ids: set[int],
    origin_final: np.ndarray,
    R_cav_final: np.ndarray,
    rim_z_loc: float,
    rim_clearance_m: float,
    *,
    obj_flex_id: int | None = None,
) -> bool:
    """Distinguish true load-bearing interior support from rim support for rigid bodies AND <flexcomp> deformables.

    Uses mj_contactForce + upward normal projection so purely horizontal vertical-sidewall contacts
    (n_up < 0.15) cannot mask rim-supported weight. Fails closed if flex contacts are uninspectable.
    """
    if (not obj_geom_ids and obj_flex_id is None) or not container_geom_ids:
        return False
    up_vec = R_cav_final[:, 2]
    rim_upward_force = 0.0
    interior_upward_force = 0.0
    rim_up_normals = 0
    interior_up_normals = 0
    cf = np.zeros(6, dtype=np.float64)

    for ci in range(int(d_final.ncon)):
        c = d_final.contact[ci]
        if int(getattr(c, "exclude", 0)) != 0:
            continue
        dist = float(c.dist)
        if not math.isfinite(dist) or dist > 1e-3:
            continue
        g1, g2 = int(c.geom1), int(c.geom2)
        if obj_flex_id is not None:
            if not hasattr(c, "flex"):
                return True
            f1, f2 = int(c.flex[0]), int(c.flex[1])
            in1, in2 = (f1 == obj_flex_id), (f2 == obj_flex_id)
        else:
            in1, in2 = (g1 in obj_geom_ids), (g2 in obj_geom_ids)
        if in1 == in2:
            continue
        other_g = g1 if in2 else g2
        is_container_contact = other_g in container_geom_ids
        c_pos_w = np.asarray(c.pos, dtype=np.float64)
        frame = np.asarray(c.frame, dtype=np.float64).reshape(3, 3)
        if not (np.all(np.isfinite(c_pos_w)) and np.all(np.isfinite(frame))):
            continue
        # MuJoCo contact frame row 0 is normal pointing side1 -> side2
        sign = 1.0 if in2 else -1.0
        n_on_obj = sign * frame[0]
        n_up = float(np.dot(n_on_obj, up_vec))

        cf[:] = 0.0
        try:
            mj.mj_contactForce(m, d_final, ci, cf)
        except Exception:
            cf[:] = 0.0
        f_on_obj = sign * (frame.T @ cf[:3])
        f_up = float(np.dot(f_on_obj, up_vec)) if np.all(np.isfinite(f_on_obj)) else 0.0

        c_loc = R_cav_final.T @ (c_pos_w - origin_final)
        cz = float(c_loc[2])
        if is_container_contact and cz >= rim_z_loc - 0.006:
            if f_up > 0.0:
                rim_upward_force += f_up
            if n_up >= 0.25:
                rim_up_normals += 1
        elif cz <= rim_z_loc - rim_clearance_m:
            # Only upward-bearing interior contacts (floor/sloped-wall/seated support) count;
            # purely horizontal sidewall contacts (n_up < 0.15) cannot mask rim support!
            if n_up >= 0.15 and f_up > 0.0:
                interior_upward_force += f_up
            if n_up >= 0.25:
                interior_up_normals += 1

    total_up = rim_upward_force + interior_upward_force
    if total_up > 1e-4:
        return bool(rim_upward_force > CONTAINER_MAX_RIM_SUPPORT_FORCE_FRAC * total_up)
    return bool(rim_up_normals > 0 and interior_up_normals == 0)


def _find_matching_container_at_init(
    m: mj.MjModel,
    d_init: mj.MjData,
    goal_xy: np.ndarray,
    *,
    dst_z: float | None,
    table_z: float | None,
    ref_z_fallback: float | None = None,
    robot_body_ids: set[int],
    excluded_body_ids: set[int],
    children: dict[int, list[int]],
) -> dict[str, Any] | None:
    """Scan initial scene geometry around goal_xy for a walled/concave container."""
    matches: list[tuple[float, dict[str, Any]]] = []
    static_pool_gids: set[int] = set()
    matched_body_gids: set[int] = set()
    oversized_parents: set[int] = set()
    eff_z = dst_z if dst_z is not None else (table_z if table_z is not None else ref_z_fallback)

    def _world_geom_aabb(gi: int) -> tuple[np.ndarray, np.ndarray]:
        return _geom_local_aabb(
            m,
            int(m.geom_type[gi]),
            np.asarray(d_init.geom_xpos[gi], dtype=np.float64),
            np.asarray(d_init.geom_xmat[gi], dtype=np.float64).reshape(3, 3),
            np.asarray(m.geom_size[gi], dtype=np.float64),
            gi,
        )

    def _collect_small_static_geoms(gids: list[int]) -> None:
        for gi in gids:
            if not _is_colliding_solid_geom(m, gi):
                continue
            glo, ghi = _world_geom_aabb(gi)
            gext = ghi - glo
            if float(gext[0]) > CONTAINER_MAX_EXTENT_M or float(gext[1]) > CONTAINER_MAX_EXTENT_M:
                continue
            dx = max(0.0, float(glo[0] - goal_xy[0]), float(goal_xy[0] - ghi[0]))
            dy = max(0.0, float(glo[1] - goal_xy[1]), float(goal_xy[1] - ghi[1]))
            if math.hypot(dx, dy) > 0.45:
                continue
            if table_z is not None:
                if float(ghi[2]) <= table_z + 0.004 or float(glo[2]) > table_z + 0.55:
                    continue
            elif eff_z is not None:
                if float(ghi[2]) < eff_z - 0.30 or float(glo[2]) > eff_z + 0.35:
                    continue
            static_pool_gids.add(int(gi))

    w_adr = int(m.body_geomadr[0])
    w_num = int(m.body_geomnum[0])
    _collect_small_static_geoms(list(range(w_adr, w_adr + w_num)))

    for bi in range(1, m.nbody):
        if bi in robot_body_ids or bi in excluded_body_ids:
            continue
        body_movable = _body_can_move(m, bi)
        if not body_movable:
            gadr_b = int(m.body_geomadr[bi])
            gnum_b = int(m.body_geomnum[bi])
            _collect_small_static_geoms(list(range(gadr_b, gadr_b + gnum_b)))

        parent = int(m.body_parentid[bi])
        is_root = (
            (parent == 0)
            or (int(m.body_jntnum[bi]) > 0)
            or (int(m.body_mocapid[bi]) >= 0)
            or (parent in oversized_parents)
        )
        if not is_root:
            continue
        sub = [b for b in _rigid_body_subtree(m, children, bi) if b not in robot_body_ids and b not in excluded_body_ids]
        gids: list[int] = []
        for sb in sub:
            gadr = int(m.body_geomadr[sb])
            gnum = int(m.body_geomnum[sb])
            for gi in range(gadr, gadr + gnum):
                if _is_colliding_solid_geom(m, gi):
                    gids.append(gi)
        if not gids:
            continue
        wlos, whis = [], []
        for gi in gids:
            glo, ghi = _world_geom_aabb(gi)
            wlos.append(glo)
            whis.append(ghi)
        wlo = np.min(np.stack(wlos, axis=0), axis=0)
        whi = np.max(np.stack(whis, axis=0), axis=0)
        wext = whi - wlo
        if float(wext[0]) > CONTAINER_MAX_EXTENT_M or float(wext[1]) > CONTAINER_MAX_EXTENT_M:
            oversized_parents.add(bi)
            continue
        dx = max(0.0, float(wlo[0] - goal_xy[0]), float(goal_xy[0] - whi[0]))
        dy = max(0.0, float(wlo[1] - goal_xy[1]), float(goal_xy[1] - whi[1]))
        if math.hypot(dx, dy) > 0.05:
            continue
        if dst_z is not None:
            if float(wlo[2]) > dst_z + 0.08 or float(whi[2]) < dst_z - 0.30:
                continue
        elif table_z is not None:
            if abs(float(wlo[2]) - table_z) > 0.25:
                continue

        origin_p = np.asarray(d_init.xpos[bi], dtype=np.float64).copy()
        R_init = np.asarray(d_init.xmat[bi], dtype=np.float64).reshape(3, 3)
        R_align = _upright_alignment_matrix(R_init)
        R_cav = R_init @ R_align
        entries = _build_local_geom_entries(m, d_init, gids, origin_p, R_cav)
        goal_w = np.array([float(goal_xy[0]), float(goal_xy[1]), float(wlo[2])], dtype=np.float64)
        goal_loc = R_cav.T @ (goal_w - origin_p)
        bname = mj.mj_id2name(m, mj.mjtObj.mjOBJ_BODY, bi) or f"body_{bi}"
        fallback_fz = float(table_z - origin_p[2]) if table_z is not None else None
        cav = _extract_cavity_from_entries(
            entries,
            body_id=bi,
            body_name=bname,
            is_movable_body=body_movable,
            origin_p=origin_p,
            R_cav=R_cav,
            R_align=R_align,
            goal_xy_local=goal_loc[:2],
            fallback_floor_z_local=fallback_fz,
        )
        if cav is None:
            continue
        g_margin = _signed_distance_to_polygon_2d(goal_loc[:2], cav["polys"][1])
        in_outer_xy = bool(
            (cav["outer_lo"][0] <= goal_loc[0] <= cav["outer_hi"][0])
            and (cav["outer_lo"][1] <= goal_loc[1] <= cav["outer_hi"][1])
        )
        if (g_margin >= -CONTAINER_GOAL_ASSOC_TOL_M) or (in_outer_xy and g_margin >= -CONTAINER_GOAL_OUTER_WALL_TOL_M):
            matches.append((cav["inner_area_m2"], cav))
            matched_body_gids.update(cav["geom_ids"])

    remaining_static_gids = static_pool_gids - matched_body_gids
    if len(remaining_static_gids) >= 2:
        origin_s = np.array([float(goal_xy[0]), float(goal_xy[1]), 0.0], dtype=np.float64)
        eye3 = np.eye(3, dtype=np.float64)
        entries_s = _build_local_geom_entries(m, d_init, sorted(remaining_static_gids), origin_s, eye3)
        cav_s = _extract_cavity_from_entries(
            entries_s,
            body_id=0,
            body_name="worldbody_static_cavity",
            is_movable_body=False,
            origin_p=origin_s,
            R_cav=eye3,
            R_align=eye3,
            goal_xy_local=np.array([0.0, 0.0], dtype=np.float64),
            fallback_floor_z_local=table_z if table_z is not None else eff_z,
            is_static_cluster=True,
        )
        if cav_s is not None:
            g_margin = _signed_distance_to_polygon_2d(np.array([0.0, 0.0], dtype=np.float64), cav_s["polys"][1])
            in_outer_xy = bool(
                (cav_s["outer_lo"][0] <= 0.0 <= cav_s["outer_hi"][0])
                and (cav_s["outer_lo"][1] <= 0.0 <= cav_s["outer_hi"][1])
            )
            if (g_margin >= -CONTAINER_GOAL_ASSOC_TOL_M) or (in_outer_xy and g_margin >= -CONTAINER_GOAL_OUTER_WALL_TOL_M):
                matches.append((cav_s["inner_area_m2"], cav_s))

    if not matches:
        return None
    matches.sort(key=lambda item: (item[0], 0 if item[1]["body_id"] > 0 else 1))
    return matches[0][1]


def _empty_container_result() -> dict[str, Any]:
    return {
        "container_containment_checked": False,
        "container_containment_ok": None,
        "container_body_name": None,
        "container_interior_margin_mm": None,
        "container_fail_reason": None,
        "container_disp_mm": None,
        "container_tilt_deg": None,
        "container_floor_z_m": None,
        "container_rim_z_m": None,
        "container_wall_height_mm": None,
        "container_obj_bottom_z_m": None,
        "container_obj_bottom_above_floor_mm": None,
        "container_rim_clearance_below_mm": None,
        "container_footprint_inside_ratio": None,
    }


def evaluate_container_containment(
    m: mj.MjModel,
    d_init: mj.MjData,
    d_final: mj.MjData,
    vspec: dict[str, Any] | None,
    per_object_checks: list[dict[str, Any]],
    *,
    free_bodies: list[dict[str, Any]] | None = None,
    flex_objects: list[dict[str, Any]] | None = None,
    nan_detected: bool = False,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Verify container interior containment for all vision_spec objects purely from MuJoCo geometry."""
    vobjs = list((vspec or {}).get("objects") or []) if isinstance(vspec, dict) else []
    if not vobjs or not per_object_checks:
        return _empty_container_result(), []

    if free_bodies is None:
        free_bodies = discover_free_bodies(m)
    if flex_objects is None:
        flex_objects = discover_flex_objects(m)
    robot_body_ids = _discover_robot_body_ids(m, free_bodies)
    body_name_to_id = {fb["name"]: int(fb["body_id"]) for fb in free_bodies}
    flex_name_to_entry = {fo["name"]: fo for fo in flex_objects}
    children = _body_children_map(m)
    table_z = _finite_float(vspec.get("table_z")) if isinstance(vspec, dict) else None

    per_obj_results: list[dict[str, Any]] = []
    for idx_v, (v_obj, obj_chk) in enumerate(zip(vobjs, per_object_checks)):
        res = _empty_container_result()
        if not isinstance(v_obj, dict):
            per_obj_results.append(res)
            continue
        try:
            v_dst = np.asarray(v_obj["destination_xyz"], dtype=np.float64)
            if v_dst.ndim != 1 or v_dst.shape[0] < 2 or not np.all(np.isfinite(v_dst[:2])):
                per_obj_results.append(res)
                continue
        except Exception:
            per_obj_results.append(res)
            continue
        dst_z = _finite_float(v_dst[2]) if v_dst.shape[0] >= 3 else None

        matched_name = obj_chk.get("matched_body")
        matched_type = obj_chk.get("matched_object_type")
        excluded_ids: set[int] = set()
        matched_bi: int | None = None
        if matched_type == "body" and matched_name:
            matched_bi = body_name_to_id.get(str(matched_name))
            if matched_bi is not None:
                excluded_ids.update(_rigid_body_subtree(m, children, matched_bi))

        ref_z_fb: float | None = None
        if matched_bi is not None:
            ref_z_fb = _finite_float(d_init.xpos[matched_bi, 2])
        elif isinstance(v_obj.get("source_xyz"), (list, tuple)) and len(v_obj["source_xyz"]) >= 3:
            ref_z_fb = _finite_float(v_obj["source_xyz"][2])

        cav = _find_matching_container_at_init(
            m,
            d_init,
            v_dst[:2],
            dst_z=dst_z,
            table_z=table_z,
            ref_z_fallback=ref_z_fb,
            robot_body_ids=robot_body_ids,
            excluded_body_ids=excluded_ids,
            children=children,
        )
        if cav is None:
            per_obj_results.append(res)
            continue

        res["container_containment_checked"] = True
        res["container_body_name"] = cav["body_name"]
        res["container_wall_height_mm"] = round(float(cav["wall_height_m"] * 1000.0), 2)

        if nan_detected:
            res["container_containment_ok"] = False
            res["container_fail_reason"] = "nan_detected"
            per_obj_results.append(res)
            continue

        if not matched_name or (matched_type == "body" and matched_bi is None) or (
            matched_type == "flex" and str(matched_name) not in flex_name_to_entry
        ):
            res["container_containment_ok"] = False
            res["container_fail_reason"] = "no_matched_object"
            per_obj_results.append(res)
            continue

        floor_z_loc = float(cav["floor_z_local"])
        rim_z_loc = float(cav["rim_z_local"])
        wall_h = float(cav["wall_height_m"])
        cx_c, cy_c = float(cav["center_local_xy"][0]), float(cav["center_local_xy"][1])

        c_bi = int(cav["body_id"])
        if c_bi > 0:
            origin_final = np.asarray(d_final.xpos[c_bi], dtype=np.float64).copy()
            R_final_raw = np.asarray(d_final.xmat[c_bi], dtype=np.float64).reshape(3, 3)
            R_cav_final = R_final_raw @ cav["R_align"]
            if not (np.all(np.isfinite(origin_final)) and np.all(np.isfinite(R_cav_final))):
                res["container_containment_ok"] = False
                res["container_fail_reason"] = "non_finite_container_pose"
                per_obj_results.append(res)
                continue
            cav_floor_init_w = cav["origin_init"] + cav["R_cav_init"] @ np.array([cx_c, cy_c, floor_z_loc], dtype=np.float64)
            cav_floor_final_w = origin_final + R_cav_final @ np.array([cx_c, cy_c, floor_z_loc], dtype=np.float64)
            disp_mm = float(np.linalg.norm(cav_floor_final_w - cav_floor_init_w) * 1000.0)
            cos_tilt = float(np.clip(R_cav_final[2, 2], -1.0, 1.0))
            tilt_deg = float(math.degrees(math.acos(cos_tilt)))
        else:
            origin_final = cav["origin_init"].copy()
            R_cav_final = cav["R_cav_init"].copy()
            disp_mm = 0.0
            tilt_deg = 0.0

        # Evaluate world floor/rim Z at the cavity center (cx, cy) so world-local identities are invariant to arbitrary body-origin offsets
        floor_z_world_final = float((origin_final + R_cav_final @ np.array([cx_c, cy_c, floor_z_loc], dtype=np.float64))[2])
        rim_z_world_final = float((origin_final + R_cav_final @ np.array([cx_c, cy_c, rim_z_loc], dtype=np.float64))[2])

        res["container_disp_mm"] = round(disp_mm, 2)
        res["container_tilt_deg"] = round(tilt_deg, 2)
        res["container_floor_z_m"] = round(floor_z_world_final, 4)
        res["container_rim_z_m"] = round(rim_z_world_final, 4)

        obj_geom_ids: set[int] = set()
        obj_flex_id: int | None = None
        if matched_type == "body" and matched_bi is not None:
            sampled = _sample_object_points_in_frame(m, d_final, matched_bi, children, origin_final, R_cav_final)
            if sampled is None:
                res["container_containment_ok"] = False
                res["container_fail_reason"] = "missing_object_geometry"
                per_obj_results.append(res)
                continue
            obj_com_loc, obj_bottom_z_loc, obj_top_z_loc, obj_pts_loc, obj_wts_loc, obj_geom_ids = sampled
        else:
            fo = flex_name_to_entry[str(matched_name)]
            obj_flex_id = int(fo["flex_id"])
            verts_w = np.asarray(
                d_final.flexvert_xpos[fo["vert_adr"]:fo["vert_adr"] + fo["vert_num"]],
                dtype=np.float64,
            )
            if verts_w.size == 0 or not np.all(np.isfinite(verts_w)):
                res["container_containment_ok"] = False
                res["container_fail_reason"] = "non_finite_flex_geometry"
                per_obj_results.append(res)
                continue
            obj_pts_loc = (verts_w - origin_final[None, :]) @ R_cav_final
            obj_wts_loc = np.ones(len(obj_pts_loc), dtype=np.float64)
            obj_com_loc = obj_pts_loc.mean(axis=0)
            obj_bottom_z_loc = float(np.percentile(obj_pts_loc[:, 2], 5.0))
            obj_top_z_loc = float(np.max(obj_pts_loc[:, 2]))

        obj_bottom_z_world = float((origin_final + R_cav_final @ np.array([obj_com_loc[0], obj_com_loc[1], obj_bottom_z_loc]))[2])
        res["container_obj_bottom_z_m"] = round(obj_bottom_z_world, 4)
        res["container_obj_bottom_above_floor_mm"] = round((obj_bottom_z_loc - floor_z_loc) * 1000.0, 2)
        res["container_rim_clearance_below_mm"] = round((rim_z_loc - obj_bottom_z_loc) * 1000.0, 2)

        # Horizontal signed margin of COM against inner wall at seated height band
        z_com_slice = min(
            cav["z_bands"][2],
            max(cav["z_bands"][0], obj_bottom_z_loc + min(0.020, 0.50 * wall_h)),
        )
        poly_com = _select_poly_for_z(cav, z_com_slice)
        margin_m = _signed_distance_to_polygon_2d(obj_com_loc[:2], poly_com)
        margin_mm = float(margin_m * 1000.0)
        res["container_interior_margin_mm"] = round(margin_mm, 2)

        # Volume-weighted lower + near-rim horizontal footprint and interior-seating ratio
        rim_clearance_m = min(0.35 * wall_h, max(0.006, 0.20 * wall_h))
        near_rim_cap_z = rim_z_loc + min(0.030, max(0.015, 0.75 * wall_h))
        lower_mask = obj_pts_loc[:, 2] <= max(near_rim_cap_z, obj_bottom_z_loc + 0.030)
        lower_pts = obj_pts_loc[lower_mask] if np.any(lower_mask) else obj_pts_loc
        lower_wts = obj_wts_loc[lower_mask] if np.any(lower_mask) else obj_wts_loc
        z_lo, z_mid, z_hi = cav["z_bands"]
        poly_lo, poly_mid, poly_hi = cav["polys"]
        z_clamped = np.clip(lower_pts[:, 2], z_lo, z_hi)
        d0 = np.abs(z_clamped - z_lo)
        d1 = np.abs(z_clamped - z_mid)
        d2 = np.abs(z_clamped - z_hi)
        band_idx = np.argmin(np.column_stack([d0, d1, d2]), axis=1)
        inside_flags = np.zeros(len(lower_pts), dtype=bool)
        for bi_band, poly_b in ((0, poly_lo), (1, poly_mid), (2, poly_hi)):
            bm = band_idx == bi_band
            if np.any(bm):
                inside_flags[bm] = _points_in_polygon_2d(lower_pts[bm, :2], poly_b)
        tot_w = float(np.sum(lower_wts))
        footprint_ratio = float(np.sum(lower_wts[inside_flags]) / tot_w) if tot_w > 0.0 else 0.0
        seated_mask = inside_flags & (lower_pts[:, 2] <= rim_z_loc - rim_clearance_m)
        seated_below_rim_ratio = float(np.sum(lower_wts[seated_mask]) / tot_w) if tot_w > 0.0 else 0.0
        res["container_footprint_inside_ratio"] = round(footprint_ratio, 4)

        rim_supported_load = _has_rim_supported_load(
            m,
            d_final,
            obj_geom_ids,
            cav["geom_ids"],
            origin_final,
            R_cav_final,
            rim_z_loc,
            rim_clearance_m,
            obj_flex_id=obj_flex_id,
        )

        # Verify wall enclosure AND actual object containment strictly WITHIN the object's occupied vertical span
        # (handles thin 2mm objects cleanly, rejects open slots AND stepped narrow-lower/wide-upper cavities!)
        obj_enclosed_at_height = True
        if margin_mm > 0.0 and obj_bottom_z_loc < rim_z_loc:
            z_span_lo = max(floor_z_loc + 0.0002, obj_bottom_z_loc)
            z_span_hi = min(rim_z_loc - 0.0002, obj_top_z_loc)
            if z_span_hi <= z_span_lo + 1e-5:
                obj_enclosed_at_height = False
            else:
                sx_c, sy_c = float(cav["center_local_xy"][0]), float(cav["center_local_xy"][1])
                span = z_span_hi - z_span_lo
                probe_zs = (z_span_lo + 0.25 * span, z_span_lo + 0.50 * span, z_span_lo + 0.75 * span)
                slice_half = max(0.004, 0.30 * span)
                occ_mask = (obj_pts_loc[:, 2] >= z_span_lo - 0.001) & (obj_pts_loc[:, 2] <= z_span_hi + 0.001)
                occ_pts = obj_pts_loc[occ_mask] if np.any(occ_mask) else lower_pts
                occ_wts = obj_wts_loc[occ_mask] if np.any(occ_mask) else lower_wts
                occ_hits = 0
                for zp in probe_zs:
                    poly_zp = _build_exact_polygon_at_z(cav["entries"], sx_c, sy_c, zp, cav["max_r"], n_az=_CONTAINER_AZ_PROBE_N)
                    if poly_zp is None:
                        continue
                    if _signed_distance_to_polygon_2d(obj_com_loc[:2], poly_zp) <= 0.0:
                        continue
                    sm = np.abs(occ_pts[:, 2] - zp) <= slice_half
                    s_pts = occ_pts[sm] if np.any(sm) else occ_pts
                    s_wts = occ_wts[sm] if np.any(sm) else occ_wts
                    s_tot_w = float(np.sum(s_wts))
                    in_occ = _points_in_polygon_2d(s_pts[:, :2], poly_zp)
                    occ_fp = float(np.sum(s_wts[in_occ]) / s_tot_w) if s_tot_w > 0.0 else 0.0
                    if occ_fp >= CONTAINER_MIN_FOOTPRINT_INSIDE_RATIO:
                        occ_hits += 1
                obj_enclosed_at_height = occ_hits >= 2

        reasons: list[str] = []
        if margin_mm <= 0.0:
            reasons.append("object_outside_container_interior")
        elif footprint_ratio < CONTAINER_MIN_FOOTPRINT_INSIDE_RATIO:
            reasons.append("object_footprint_overhanging_wall")

        if obj_bottom_z_loc < floor_z_loc - CONTAINER_FLOOR_BELOW_TOL_M or float(obj_com_loc[2]) < floor_z_loc - 0.005:
            reasons.append("object_below_container_floor")
        if not obj_enclosed_at_height:
            reasons.append("object_beneath_wall_enclosure")

        if rim_supported_load:
            reasons.append("object_rim_supported_contact")
        if obj_bottom_z_loc > rim_z_loc - rim_clearance_m or (
            margin_mm > 0.0 and seated_below_rim_ratio < CONTAINER_MIN_SEATED_BELOW_RIM_RATIO
        ):
            reasons.append("object_perched_on_or_above_rim")

        if cav["is_movable_body"]:
            if disp_mm > CONTAINER_MAX_DISP_MM:
                reasons.append("container_displaced_excessively")
            if tilt_deg > CONTAINER_MAX_TILT_DEG:
                reasons.append("container_tipped_over")

        if reasons:
            res["container_containment_ok"] = False
            res["container_fail_reason"] = ";".join(reasons)
        else:
            res["container_containment_ok"] = True
            res["container_fail_reason"] = None
        per_obj_results.append(res)

    checked_entries = [c for c in per_obj_results if c.get("container_containment_checked") is True]
    if not checked_entries:
        return _empty_container_result(), per_obj_results

    failed_entries = [c for c in checked_entries if c.get("container_containment_ok") is not True]
    all_ok = len(failed_entries) == 0

    def _margin_sort_key(c: dict[str, Any]) -> float:
        mv = _finite_float(c.get("container_interior_margin_mm"))
        return -math.inf if mv is None else mv

    rep_entry = min(failed_entries, key=_margin_sort_key) if failed_entries else min(checked_entries, key=_margin_sort_key)
    agg = dict(rep_entry)
    agg["container_containment_checked"] = True
    agg["container_containment_ok"] = bool(all_ok)
    if all_ok:
        agg["container_fail_reason"] = None
    return agg, per_obj_results


def _run_e2rua_probe(report: dict[str, Any], vision_spec: dict[str, Any] | None) -> dict[str, Any]:
    """Run sibling rsi/e2rua_probe.py (works under ``python -IB``; catches import/runtime errors fail-closed)."""
    probe_path = Path(__file__).resolve().parent.parent / "rsi" / "e2rua_probe.py"
    if not probe_path.is_file():
        return {
            "available": False,
            "all_probes_pass": False,
            "error": f"e2rua_probe module not found at {probe_path}",
        }
    try:
        spec = importlib.util.spec_from_file_location("_v2_arch_e2rua_probe", probe_path)
        if spec is None or spec.loader is None:
            return {
                "available": False,
                "all_probes_pass": False,
                "error": f"Could not create module spec for {probe_path}",
            }
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        probe_fn = getattr(mod, "probe_verify_report", None)
        if probe_fn is None:
            return {
                "available": False,
                "all_probes_pass": False,
                "error": f"probe_verify_report symbol missing in {probe_path}",
            }
        res = dict(probe_fn(report, vision_spec))
        res["available"] = True
        return res
    except Exception as exc:
        return {
            "available": False,
            "all_probes_pass": False,
            "error": f"{type(exc).__name__}: {exc}",
        }


def _find_ffmpeg() -> str:
    import shutil
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return "ffmpeg"


def encode_mp4(frames_rgb: list[np.ndarray], out_mp4: Path, fps: float = 30.0) -> None:
    if not frames_rgb:
        return
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    h, w = frames_rgb[0].shape[:2]
    cmd = [
        _find_ffmpeg(), "-y", "-loglevel", "error",
        "-f", "rawvideo", "-vcodec", "rawvideo", "-pix_fmt", "rgb24",
        "-s", f"{w}x{h}", "-r", f"{fps:.3f}", "-i", "-",
        "-an", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
        str(out_mp4),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    assert proc.stdin is not None
    try:
        for frame in frames_rgb:
            proc.stdin.write(np.ascontiguousarray(frame, dtype=np.uint8).tobytes())
    finally:
        proc.stdin.close()
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"ffmpeg failed with rc={rc} for {out_mp4}")


def _collect_head_geom_ids(m: mj.MjModel) -> set[int]:
    """Identify robot head/neck/sensor/logo geoms for optional near-camera hiding (render-only, fail-closed)."""
    try:
        if __package__:
            from . import gaze_camera_helper as _gch  # type: ignore[import-not-found]
        else:
            import gaze_camera_helper as _gch  # type: ignore[import-not-found]
        rids = _gch.discover_robot_body_ids(m)
        return _gch.collect_head_geom_ids(m, robot_body_ids=rids)
    except Exception:
        pass
    # Fail-closed fallback: restrict strictly to articulated non-free robot trees (never free objects).
    children: dict[int, list[int]] = {bi: [] for bi in range(m.nbody)}
    for bi in range(1, m.nbody):
        children[int(m.body_parentid[bi])].append(bi)
    free_entries: list[dict[str, Any]] = []
    for ji in range(m.njnt):
        if int(m.jnt_type[ji]) == int(mj.mjtJoint.mjJNT_FREE):
            fb = int(m.jnt_bodyid[ji])
            # Exclude only standalone free objects (not floating humanoid bases with articulated children)
            stack = list(children.get(fb, ()))
            has_articulated = False
            while stack:
                cur = stack.pop()
                if int(m.body_jntnum[cur]) > 0:
                    has_articulated = True
                    break
                stack.extend(children.get(cur, ()))
            if not has_articulated:
                free_entries.append({"body_id": fb})
    rids = _discover_robot_body_ids(m, free_entries)
    if not rids:
        return set()
    head_ids: set[int] = set()
    head_kws = ("head", "neck", "mid360", "d435", "helmet", "logo")
    never_hide = (
        "shoulder", "upper_arm", "elbow", "forearm", "wrist",
        "palm", "hand", "finger", "thumb", "gripper", "jaw", "ee_link", "tcp",
    )
    for gi in range(m.ngeom):
        bi = int(m.geom_bodyid[gi])
        if bi not in rids:
            continue
        gname = (mj.mj_id2name(m, mj.mjtObj.mjOBJ_GEOM, gi) or "").lower()
        bname = (mj.mj_id2name(m, mj.mjtObj.mjOBJ_BODY, bi) or "").lower()
        if any(nk in bname for nk in never_hide):
            continue
        mid = int(m.geom_dataid[gi])
        mname = (mj.mj_id2name(m, mj.mjtObj.mjOBJ_MESH, mid) or "").lower() if mid >= 0 else ""
        if any(kw in s for kw in head_kws for s in (gname, bname, mname)):
            head_ids.add(gi)
    return head_ids


def _hide_near_head_geoms_at_pos(
    m: mj.MjModel,
    scene: mj.MjvScene,
    cam_pos: np.ndarray,
    head_geom_ids: set[int],
    near_dist_m: float = 0.22,
    near_surface_dist_m: float = 0.20,
) -> None:
    """Temporarily set rgba[3]=0 in mjvScene ONLY (zero physics/XML change) for validated robot head/near-eye torso geoms."""
    try:
        if __package__:
            from . import gaze_camera_helper as _gch  # type: ignore[import-not-found]
        else:
            import gaze_camera_helper as _gch  # type: ignore[import-not-found]
    except Exception:
        _gch = None
    if _gch is not None:
        rids = _gch.discover_robot_body_ids(m)
        if not rids:
            return
        torso_id = _gch.find_body_by_suffix(
            m, ("torso_link", "chest_link", "upper_body_link"), allowed_body_ids=rids
        )
        _gch.hide_near_head_geoms_in_scene(
            m,
            scene,
            cam_pos,
            head_geom_ids,
            torso_id=torso_id,
            near_dist_m=near_dist_m,
            near_surface_dist_m=near_surface_dist_m,
        )
        return
    # Fail-closed fallback without gaze_camera_helper: validate robot membership strictly
    children: dict[int, list[int]] = {bi: [] for bi in range(m.nbody)}
    for bi in range(1, m.nbody):
        children[int(m.body_parentid[bi])].append(bi)
    free_entries: list[dict[str, Any]] = []
    for ji in range(m.njnt):
        if int(m.jnt_type[ji]) == int(mj.mjtJoint.mjJNT_FREE):
            fb = int(m.jnt_bodyid[ji])
            stack = list(children.get(fb, ()))
            has_art = False
            while stack:
                cur = stack.pop()
                if int(m.body_jntnum[cur]) > 0:
                    has_art = True
                    break
                stack.extend(children.get(cur, ()))
            if not has_art:
                free_entries.append({"body_id": fb})
    rids = _discover_robot_body_ids(m, free_entries)
    if not rids:
        return
    torso_id = -1
    for bi in sorted(rids):
        bname = mj.mj_id2name(m, mj.mjtObj.mjOBJ_BODY, bi) or ""
        if bname == "torso_link" or bname.endswith("torso_link"):
            torso_id = bi
            break
    never_hide = (
        "shoulder", "upper_arm", "elbow", "forearm", "wrist",
        "palm", "hand", "finger", "thumb", "gripper", "jaw", "ee_link", "tcp",
    )
    for i in range(scene.ngeom):
        g = scene.geoms[i]
        if g.objtype != mj.mjtObj.mjOBJ_GEOM:
            continue
        gid = int(g.objid)
        if gid < 0 or gid >= m.ngeom:
            continue
        bi = int(m.geom_bodyid[gid])
        if bi not in rids:
            continue
        bname = (mj.mj_id2name(m, mj.mjtObj.mjOBJ_BODY, bi) or "").lower()
        if any(nk in bname for nk in never_hide):
            continue
        if gid in head_geom_ids:
            g.rgba[3] = 0.0
            continue
        if torso_id >= 0 and bi == torso_id:
            cdist = float(np.linalg.norm(np.asarray(g.pos) - cam_pos))
            sdist = max(0.0, cdist - float(m.geom_rbound[gid]))
            if cdist < near_dist_m or sdist < near_surface_dist_m:
                g.rgba[3] = 0.0


def _hide_near_head_geoms_in_scene(
    m: mj.MjModel,
    d: mj.MjData,
    scene: mj.MjvScene,
    cam_id: int,
    head_geom_ids: set[int],
    near_dist_m: float = 0.22,
) -> None:
    """Temporarily set rgba[3]=0 in mjvScene ONLY (zero physics/XML change) for head geoms occluding main_cam."""
    _hide_near_head_geoms_at_pos(m, scene, np.asarray(d.cam_xpos[cam_id]), head_geom_ids, near_dist_m=near_dist_m)


_FALLBACK_HEAD_OFFSET = np.array([0.11, 0.0, 0.44], dtype=np.float64)
_FALLBACK_HEAD_PITCH_DOWN_DEG = 56.0
_FALLBACK_HEAD_FOVY_DEG = 84.0


def _validated_robot_body_ids_for_render(m: mj.MjModel) -> set[int]:
    """Discover validated kinematic robot body IDs (strictly excluding non-robot free objects)."""
    try:
        if __package__:
            from . import gaze_camera_helper as _gch  # type: ignore[import-not-found]
        else:
            import gaze_camera_helper as _gch  # type: ignore[import-not-found]
        return set(_gch.discover_robot_body_ids(m))
    except ImportError:
        pass
    children: dict[int, list[int]] = {bi: [] for bi in range(m.nbody)}
    for bi in range(1, m.nbody):
        children[int(m.body_parentid[bi])].append(bi)
    free_entries: list[dict[str, Any]] = []
    for ji in range(m.njnt):
        if int(m.jnt_type[ji]) == int(mj.mjtJoint.mjJNT_FREE):
            fb = int(m.jnt_bodyid[ji])
            stack = list(children.get(fb, ()))
            has_art = False
            while stack:
                cur = stack.pop()
                if int(m.body_jntnum[cur]) > 0:
                    has_art = True
                    break
                stack.extend(children.get(cur, ()))
            if not has_art:
                free_entries.append({"body_id": fb})
    return _discover_robot_body_ids(m, free_entries)


def _find_validated_robot_torso_id(m: mj.MjModel) -> int:
    """Find robot ``torso_link`` UNCONDITIONALLY inside validated kinematic robot bodies (zero prop/free-body exception)."""
    rids = _validated_robot_body_ids_for_render(m)
    if not rids:
        return -1
    exact = mj.mj_name2id(m, mj.mjtObj.mjOBJ_BODY, "torso_link")
    if exact >= 0 and int(exact) in rids:
        return int(exact)
    for bi in sorted(rids):
        if (mj.mj_id2name(m, mj.mjtObj.mjOBJ_BODY, bi) or "").endswith("torso_link"):
            return int(bi)
    return -1


def _validate_robot_torso_id(m: mj.MjModel, torso_id: int) -> set[int]:
    """Fail-closed guard: UNCONDITIONALLY raise ValueError for any body outside validated kinematic robot bodies."""
    rids = _validated_robot_body_ids_for_render(m)
    if not rids or torso_id < 0 or torso_id >= m.nbody or int(torso_id) not in rids:
        raise ValueError(
            f"torso_id {torso_id} must belong to validated robot_body_ids (zero-oracle guard; discovered={len(rids)})"
        )
    return rids


def _resolve_torso_head_extrinsics(m: mj.MjModel, torso_id: int) -> tuple[np.ndarray, float, float]:
    """Resolve (local_offset, sensor_pitch_down_deg, fovy_deg) synchronized with gaze_camera_helper."""
    rids = _validate_robot_torso_id(m, torso_id)
    try:
        if __package__:
            from . import gaze_camera_helper as _gch  # type: ignore[import-not-found]
        else:
            import gaze_camera_helper as _gch  # type: ignore[import-not-found]
    except ImportError:
        return _FALLBACK_HEAD_OFFSET.copy(), _FALLBACK_HEAD_PITCH_DOWN_DEG, _FALLBACK_HEAD_FOVY_DEG
    mount = _gch.discover_head_sensor_mount(
        m,
        torso_id,
        robot_body_ids=rids,
        fallback_offset=_gch.DEFAULT_HEAD_LOCAL_OFFSET,
        fallback_pitch_down_deg=_gch.DEFAULT_SENSOR_PITCH_DOWN_DEG,
    )
    fovy = (
        float(mount.camera_fovy_deg)
        if (mount.obj_type == "camera" and mount.camera_fovy_deg is not None)
        else float(_gch.DEFAULT_HEAD_FOVY_DEG)
    )
    return (
        np.asarray(mount.local_offset_in_torso, dtype=np.float64),
        float(mount.sensor_pitch_down_deg),
        fovy,
    )


def _resolve_torso_head_mount(m: mj.MjModel, torso_id: int) -> Any:
    """Resolve full live HeadSensorMount when gaze_camera_helper is available, else None."""
    rids = _validate_robot_torso_id(m, torso_id)
    try:
        if __package__:
            from . import gaze_camera_helper as _gch  # type: ignore[import-not-found]
        else:
            import gaze_camera_helper as _gch  # type: ignore[import-not-found]
    except ImportError:
        return None
    return _gch.discover_head_sensor_mount(
        m,
        torso_id,
        robot_body_ids=rids,
        fallback_offset=_gch.DEFAULT_HEAD_LOCAL_OFFSET,
        fallback_pitch_down_deg=_gch.DEFAULT_SENSOR_PITCH_DOWN_DEG,
    )


def _apply_torso_head_orientation_to_scene(
    m: mj.MjModel,
    d: mj.MjData,
    scene: mj.MjvScene,
    torso_id: int,
    sensor_mount: Any = None,
) -> None:
    """Apply full live 3-DOF head sensor orientation (including site roll) to ``mjvScene``."""
    _validate_robot_torso_id(m, torso_id)
    mount = sensor_mount if sensor_mount is not None else _resolve_torso_head_mount(m, torso_id)
    if mount is None:
        return
    try:
        if __package__:
            from . import gaze_camera_helper as _gch  # type: ignore[import-not-found]
        else:
            import gaze_camera_helper as _gch  # type: ignore[import-not-found]
    except ImportError:
        return
    eye, vdir, vup, _ = _gch.resolve_head_sensor_pose(m, d, mount, torso_id)
    _gch.apply_oriented_camera_to_scene(scene, eye, vdir, vup)


def _make_torso_head_camera(
    m: mj.MjModel,
    d: mj.MjData,
    torso_id: int,
    *,
    local_offset: np.ndarray | None = None,
    pitch_down_deg: float | None = None,
    sensor_mount: Any = None,
) -> tuple[mj.MjvCamera, np.ndarray]:
    """Build a render-only camera attached to G1 live head sensor/forehead (synced with gaze_camera_helper)."""
    _validate_robot_torso_id(m, torso_id)
    if local_offset is None and pitch_down_deg is None:
        mount = sensor_mount if sensor_mount is not None else _resolve_torso_head_mount(m, torso_id)
        if mount is not None:
            try:
                if __package__:
                    from . import gaze_camera_helper as _gch  # type: ignore[import-not-found]
                else:
                    import gaze_camera_helper as _gch  # type: ignore[import-not-found]
            except ImportError:
                _gch = None
            if _gch is not None:
                eye, view_dir, _, _ = _gch.resolve_head_sensor_pose(m, d, mount, torso_id)
                if mount.obj_type == "camera" and 0 <= int(mount.obj_id) < m.ncam:
                    cam = mj.MjvCamera()
                    mj.mjv_defaultCamera(cam)
                    cam.type = mj.mjtCamera.mjCAMERA_FIXED
                    cam.fixedcamid = int(mount.obj_id)
                    return cam, eye
                return _gch.make_free_camera_from_eye_dir(eye, view_dir, distance=0.02), eye
    if local_offset is None or pitch_down_deg is None:
        ext_off, ext_pitch, _ = _resolve_torso_head_extrinsics(m, torso_id)
        if local_offset is None:
            local_offset = ext_off
        if pitch_down_deg is None:
            pitch_down_deg = ext_pitch
    R_t = d.xmat[torso_id].reshape(3, 3)
    eye = d.xpos[torso_id] + R_t @ np.asarray(local_offset, dtype=np.float64)
    fwd = R_t[:, 0]
    up = R_t[:, 2]
    pitch_rad = np.deg2rad(float(pitch_down_deg))
    view_dir = np.cos(pitch_rad) * fwd - np.sin(pitch_rad) * up
    view_dir /= max(1e-9, float(np.linalg.norm(view_dir)))
    cam = mj.MjvCamera()
    cam.type = mj.mjtCamera.mjCAMERA_FREE
    dist = 0.02
    cam.lookat[:] = eye + dist * view_dir
    cam.distance = dist
    cam.azimuth = float(np.rad2deg(np.arctan2(view_dir[1], view_dir[0])))
    cam.elevation = float(np.rad2deg(np.arcsin(np.clip(view_dir[2], -0.999, 0.999))))
    return cam, eye


def _resolve_keyframe_id(m: mj.MjModel, requested: str) -> tuple[int, str | None]:
    """Resolve keyframe name, allowing only exact arm-home alias fallback (home <-> arm_home)."""
    kid = mj.mj_name2id(m, mj.mjtObj.mjOBJ_KEY, requested)
    if kid >= 0:
        return int(kid), str(requested)
    alias_map = {"home": ("arm_home",), "arm_home": ("home",)}
    for alt in alias_map.get(requested, ()):
        alt_id = mj.mj_name2id(m, mj.mjtObj.mjOBJ_KEY, alt)
        if alt_id >= 0:
            return int(alt_id), str(alt)
    return -1, None


def _discover_immutable_static_body_ids(
    m: mj.MjModel,
    robot_body_ids: set[int],
    children: dict[int, list[int]],
) -> set[int]:
    """Return non-world, non-robot static bodies with zero DOFs on self, ancestors, and descendants.

    Excludes any body in the same non-world top-level kinematic tree as any robot body
    (protecting robot mounts, pedestals, sibling fixed covers, and welded sub-components).
    """
    def _top_root(bi: int) -> int:
        cur = bi
        while cur > 0 and int(m.body_parentid[cur]) > 0:
            cur = int(m.body_parentid[cur])
        return cur

    robot_top_roots: set[int] = {_top_root(rb) for rb in robot_body_ids if rb > 0}
    static_ids: set[int] = set()
    for bi in range(1, m.nbody):
        if bi in robot_body_ids or _top_root(bi) in robot_top_roots:
            continue
        if int(m.body_jntnum[bi]) != 0 or _body_can_move(m, bi):
            continue
        has_movable_or_robot_desc = False
        stack = list(children.get(bi, ()))
        seen: set[int] = set()
        while stack:
            cur = stack.pop()
            if cur in seen:
                continue
            seen.add(cur)
            if cur in robot_body_ids or int(m.body_jntnum[cur]) > 0 or int(m.body_mocapid[cur]) >= 0:
                has_movable_or_robot_desc = True
                break
            stack.extend(children.get(cur, ()))
        if not has_movable_or_robot_desc:
            static_ids.add(bi)
    return static_ids


def run_verify(
    scene_xml: Path,
    ctrl_npz: Path,
    out_dir: Path,
    keyframe: str = "stand",
    settle_seconds: float = 3.0,
    fps: float = 20.0,
    render_width: int = 640,
    render_height: int = 480,
    vision_json: Path | None = None,
    hide_head_in_main: bool = False,
    render_head_cam: bool = False,
    match_video_aspect: Path | None = None,
    renderer_backend: str = "osmesa",
    render_videos: bool = True,
) -> dict[str, Any]:
    if renderer_backend not in _SUPPORTED_RENDERERS:
        raise ValueError(f"Unsupported renderer backend {renderer_backend!r}; expected one of {_SUPPORTED_RENDERERS}")
    if not math.isfinite(settle_seconds) or settle_seconds < 0.0:
        raise ValueError(f"settle_seconds must be finite and >= 0, got {settle_seconds!r}")
    if not math.isfinite(fps) or fps <= 0.0:
        raise ValueError(f"fps must be finite and > 0, got {fps!r}")
    if vision_json is not None and not vision_json.is_file():
        raise FileNotFoundError(f"Vision spec JSON not found: {vision_json}")
    if match_video_aspect is not None:
        render_width, render_height = resolve_aspect_matched_size(
            match_video_aspect, max_width=render_width, max_height=render_height
        )
    out_dir.mkdir(parents=True, exist_ok=True)
    m = mj.MjModel.from_xml_path(str(scene_xml))
    d = mj.MjData(m)
    key_id, resolved_keyframe = _resolve_keyframe_id(m, keyframe)
    if key_id >= 0:
        mj.mj_resetDataKeyframe(m, d, key_id)
    else:
        mj.mj_resetData(m, d)
    mj.mj_forward(m, d)
    init_qpos = d.qpos.copy()
    init_mocap_pos = d.mocap_pos.copy() if int(m.nmocap) > 0 else None
    init_mocap_quat = d.mocap_quat.copy() if int(m.nmocap) > 0 else None

    npz = np.load(str(ctrl_npz))
    ctrl_seq = np.asarray(npz["ctrl"], dtype=np.float64)
    if ctrl_seq.ndim != 2 or len(ctrl_seq) == 0 or ctrl_seq.shape[1] != m.nu:
        raise ValueError(f"ctrl shape {ctrl_seq.shape} incompatible with m.nu={m.nu} (or empty)")
    if not np.all(np.isfinite(ctrl_seq)):
        raise ValueError("Non-finite control values detected")

    dt = float(m.opt.timestep)
    settle_steps = int(math.ceil((settle_seconds - 1e-12) / dt)) if settle_seconds > 0.0 else 0
    last_ctrl = ctrl_seq[-1].copy()
    total_steps = len(ctrl_seq) + settle_steps
    render_stride = max(1, int(round((1.0 / fps) / dt)))

    free_bodies = discover_free_bodies(m)
    flex_objects = discover_flex_objects(m)
    robot_body_ids_pre = _discover_robot_body_ids(m, free_bodies)
    body_children_pre = _body_children_map(m)
    static_immutable_body_ids = _discover_immutable_static_body_ids(m, robot_body_ids_pre, body_children_pre)
    init_pos = {fb["name"]: d.xpos[fb["body_id"]].copy() for fb in free_bodies}
    init_flex = {
        fo["name"]: d.flexvert_xpos[fo["vert_adr"]:fo["vert_adr"] + fo["vert_num"]].copy()
        for fo in flex_objects
    }
    pelvis_id = mj.mj_name2id(m, mj.mjtObj.mjOBJ_BODY, "pelvis")
    if pelvis_id < 0:
        for bi in range(m.nbody):
            bname = mj.mj_id2name(m, mj.mjtObj.mjOBJ_BODY, bi) or ""
            if bname.endswith("pelvis"):
                pelvis_id = bi
                break
    pelvis_init = d.xpos[pelvis_id].copy() if pelvis_id >= 0 else None

    # Cameras
    cam_names = [mj.mj_id2name(m, mj.mjtObj.mjOBJ_CAMERA, i) for i in range(m.ncam)]
    main_cam = "main_cam" if "main_cam" in cam_names else (cam_names[0] if cam_names else None)
    side_cam = None
    for cand in ("side_cam", "action_cam", "overview_cam"):
        if cand in cam_names:
            side_cam = cand
            break

    renderer = _create_renderer(m, width=render_width, height=render_height, backend=renderer_backend) if render_videos else None
    main_frames: list[np.ndarray] = []
    side_frames: list[np.ndarray] = []
    head_frames: list[np.ndarray] = []

    max_penetration_m = 0.0
    worst_contact_pair: list[str] = []
    ignored_static_self_events = 0
    ignored_static_self_pairs: dict[tuple[str, str, str], float] = {}
    end_action_pos: dict[str, np.ndarray] = {}
    end_action_flex: dict[str, np.ndarray] = {}
    end_action_flex_centroid: dict[str, np.ndarray] = {}
    settle_peak_drift_m: dict[str, float] = {}
    settle_peak_flex_drift_m: dict[str, float] = {}
    completed_settle_steps = 0
    pelvis_min_z = float(pelvis_init[2]) if pelvis_init is not None else None
    nan_detected = False
    unstable_warnings: list[str] = []

    head_geom_ids = _collect_head_geom_ids(m) if (render_videos and (hide_head_in_main or render_head_cam)) else set()
    main_cam_id = mj.mj_name2id(m, mj.mjtObj.mjOBJ_CAMERA, main_cam) if main_cam is not None else -1
    torso_id = _find_validated_robot_torso_id(m)
    orig_global_fovy = float(m.vis.global_.fovy)
    head_sensor_mount = (
        _resolve_torso_head_mount(m, torso_id) if (render_head_cam and torso_id >= 0) else None
    )
    _, _, head_ext_fovy_deg = (
        _resolve_torso_head_extrinsics(m, torso_id)
        if (render_head_cam and torso_id >= 0)
        else (_FALLBACK_HEAD_OFFSET.copy(), _FALLBACK_HEAD_PITCH_DOWN_DEG, _FALLBACK_HEAD_FOVY_DEG)
    )

    def capture() -> None:
        if renderer is None:
            return
        if main_cam is not None:
            renderer.update_scene(d, camera=main_cam)
            if hide_head_in_main and main_cam_id >= 0:
                _hide_near_head_geoms_in_scene(m, d, renderer.scene, main_cam_id, head_geom_ids)
            main_frames.append(renderer.render().copy())
        if side_cam is not None:
            renderer.update_scene(d, camera=side_cam)
            side_frames.append(renderer.render().copy())
        if render_head_cam and torso_id >= 0:
            try:
                hcam, eye_pos = _make_torso_head_camera(
                    m, d, torso_id, sensor_mount=head_sensor_mount
                )
                if hcam.type == mj.mjtCamera.mjCAMERA_FIXED and int(hcam.fixedcamid) >= 0:
                    renderer.update_scene(d, camera=int(hcam.fixedcamid))
                else:
                    m.vis.global_.fovy = head_ext_fovy_deg
                    renderer.update_scene(d, camera=hcam)
                    _apply_torso_head_orientation_to_scene(m, d, renderer.scene, torso_id, sensor_mount=head_sensor_mount)
                _hide_near_head_geoms_at_pos(m, renderer.scene, eye_pos, head_geom_ids, near_dist_m=0.22)
                head_frames.append(renderer.render().copy())
            finally:
                m.vis.global_.fovy = orig_global_fovy

    try:
        capture()
        for step in range(total_steps):
            u = ctrl_seq[step] if step < len(ctrl_seq) else last_ctrl
            d.ctrl[:] = u
            mj.mj_step(m, d)
            step_warnings = _unstable_mj_warnings(d)
            if (
                step_warnings
                or not (
                    np.all(np.isfinite(d.qpos))
                    and np.all(np.isfinite(d.qvel))
                    and np.all(np.isfinite(d.qacc))
                )
            ):
                nan_detected = True
                unstable_warnings = step_warnings
                break
            for ci in range(d.ncon):
                c = d.contact[ci]
                dist = float(c.dist)
                if not math.isfinite(dist):
                    nan_detected = True
                    break
                g1_id = int(c.geom1)
                g2_id = int(c.geom2)
                if g1_id >= 0 and g2_id >= 0:
                    b1 = int(m.geom_bodyid[g1_id])
                    b2 = int(m.geom_bodyid[g2_id])
                    if b1 == b2 and b1 in static_immutable_body_ids:
                        if dist < 0.0:
                            ignored_static_self_events += 1
                            pen_ign = -dist
                            gn1 = mj.mj_id2name(m, mj.mjtObj.mjOBJ_GEOM, g1_id) or f"g{g1_id}"
                            gn2 = mj.mj_id2name(m, mj.mjtObj.mjOBJ_GEOM, g2_id) or f"g{g2_id}"
                            bn = mj.mj_id2name(m, mj.mjtObj.mjOBJ_BODY, b1) or f"b{b1}"
                            pkey = (min(gn1, gn2), max(gn1, gn2), bn)
                            if pen_ign > ignored_static_self_pairs.get(pkey, 0.0):
                                ignored_static_self_pairs[pkey] = pen_ign
                        continue
                if dist < -max_penetration_m:
                    max_penetration_m = -dist
                    g1 = (mj.mj_id2name(m, mj.mjtObj.mjOBJ_GEOM, g1_id) if g1_id >= 0 else None) or f"g{g1_id}"
                    g2 = (mj.mj_id2name(m, mj.mjtObj.mjOBJ_GEOM, g2_id) if g2_id >= 0 else None) or f"g{g2_id}"
                    worst_contact_pair = [g1, g2]
            if nan_detected:
                break
            if pelvis_id >= 0 and pelvis_min_z is not None:
                pz = float(d.xpos[pelvis_id, 2])
                if math.isfinite(pelvis_min_z) and ((not math.isfinite(pz)) or pz < pelvis_min_z):
                    pelvis_min_z = pz
            if step == len(ctrl_seq) - 1:
                end_action_pos = {fb["name"]: d.xpos[fb["body_id"]].copy() for fb in free_bodies}
                end_action_flex = {
                    fo["name"]: d.flexvert_xpos[fo["vert_adr"]:fo["vert_adr"] + fo["vert_num"]].copy()
                    for fo in flex_objects
                }
                end_action_flex_centroid = {name: verts.mean(axis=0) for name, verts in end_action_flex.items()}
                settle_peak_drift_m = {fb["name"]: 0.0 for fb in free_bodies}
                settle_peak_flex_drift_m = {fo["name"]: 0.0 for fo in flex_objects}
            elif step >= len(ctrl_seq):
                completed_settle_steps += 1
                for fb in free_bodies:
                    name = fb["name"]
                    p_act = end_action_pos.get(name)
                    if p_act is not None:
                        drift_m = float(np.linalg.norm(d.xpos[fb["body_id"]] - p_act))
                        cur_peak = settle_peak_drift_m.get(name, 0.0)
                        if math.isfinite(cur_peak) and ((not math.isfinite(drift_m)) or drift_m > cur_peak):
                            settle_peak_drift_m[name] = drift_m
                for fo in flex_objects:
                    name = fo["name"]
                    c_act = end_action_flex_centroid.get(name)
                    if c_act is not None:
                        c_cur = d.flexvert_xpos[fo["vert_adr"]:fo["vert_adr"] + fo["vert_num"]].mean(axis=0)
                        drift_m = float(np.linalg.norm(c_cur - c_act))
                        cur_peak = settle_peak_flex_drift_m.get(name, 0.0)
                        if math.isfinite(cur_peak) and ((not math.isfinite(drift_m)) or drift_m > cur_peak):
                            settle_peak_flex_drift_m[name] = drift_m
            if (step + 1) % render_stride == 0 or step == total_steps - 1:
                capture()
    finally:
        if renderer is not None:
            renderer.close()

    final_pos = {fb["name"]: d.xpos[fb["body_id"]].copy() for fb in free_bodies}
    final_flex = {
        fo["name"]: d.flexvert_xpos[fo["vert_adr"]:fo["vert_adr"] + fo["vert_num"]].copy()
        for fo in flex_objects
    }
    if nan_detected:
        final_free_contacts: dict[str, int | None] = {fb["name"]: None for fb in free_bodies}
        final_flex_contacts: dict[str, int | None] = {fo["name"]: None for fo in flex_objects}
        total_final_robot_contacts: int | None = None
        final_contact_status = "UNKNOWN:nan_detected"
    else:
        robot_body_ids = _discover_robot_body_ids(m, free_bodies)
        final_free_contacts, final_flex_contacts, total_final_robot_contacts, final_contact_status = (
            _count_final_robot_contacts(m, d, free_bodies, flex_objects, robot_body_ids)
        )

    body_metrics: dict[str, dict[str, Any]] = {}
    raw_body_metrics: dict[str, dict[str, Any]] = {}
    for fb in free_bodies:
        name = fb["name"]
        p0 = init_pos[name]
        has_end_act = (not nan_detected) and (name in end_action_pos)
        p_act = end_action_pos[name] if has_end_act else final_pos[name]
        p_end = final_pos[name]
        end_m = float(np.linalg.norm(p_end - p_act)) if has_end_act else float("nan")
        peak_m = settle_peak_drift_m.get(name, float("nan")) if has_end_act else float("nan")
        if math.isfinite(end_m) and math.isfinite(peak_m):
            end_raw_mm = float(end_m * 1000.0)
            peak_raw_mm = float(max(end_m, peak_m) * 1000.0)
            drift_end_mm: float = round(end_raw_mm, 3)
            drift_peak_mm: float = round(peak_raw_mm, 3)
        else:
            end_raw_mm = float("nan")
            peak_raw_mm = float("nan")
            drift_end_mm = float("nan")
            drift_peak_mm = float("nan")
        delta_vec = p_end - p0
        disp_xy_raw_mm = float(np.linalg.norm(delta_vec[:2]) * 1000.0)
        disp_z_raw_mm = float(delta_vec[2] * 1000.0)
        disp_3d_raw_mm = float(np.linalg.norm(delta_vec) * 1000.0)
        raw_body_metrics[name] = {
            "init_xyz": p0.tolist(),
            "end_action_xyz": p_act.tolist() if has_end_act else [float("nan")] * 3,
            "final_xyz": p_end.tolist(),
            "delta_xyz_m": delta_vec.tolist(),
            "disp_xy_mm": disp_xy_raw_mm,
            "disp_z_mm": disp_z_raw_mm,
            "disp_3d_mm": disp_3d_raw_mm,
            "settle_drift_3s_mm": end_raw_mm,
            "settle_drift_3s_peak_mm": peak_raw_mm,
            "peak_drift_3s_mm": peak_raw_mm,
        }
        body_metrics[name] = {
            "init_xyz": np.round(p0, 5).tolist(),
            "end_action_xyz": np.round(p_act, 5).tolist() if has_end_act else [float("nan")] * 3,
            "final_xyz": np.round(p_end, 5).tolist(),
            "delta_xyz_m": np.round(delta_vec, 5).tolist(),
            "disp_xy_mm": _safe_round(disp_xy_raw_mm, 2),
            "disp_z_mm": _safe_round(disp_z_raw_mm, 2),
            "disp_3d_mm": _safe_round(disp_3d_raw_mm, 2),
            "settle_drift_3s_mm": drift_end_mm,
            "settle_drift_3s_peak_mm": drift_peak_mm,
            "peak_drift_3s_mm": drift_peak_mm,
            "final_robot_contact_count": final_free_contacts[name],
        }

    flex_metrics: dict[str, dict[str, Any]] = {}
    raw_flex_metrics: dict[str, dict[str, Any]] = {}
    for fo in flex_objects:
        name = fo["name"]
        v0 = init_flex[name]
        has_end_act = (not nan_detected) and (name in end_action_flex)
        v_act = end_action_flex[name] if has_end_act else final_flex[name]
        v_end = final_flex[name]
        c0, c_act, c_end = v0.mean(axis=0), v_act.mean(axis=0), v_end.mean(axis=0)
        max_vz = float(v_end[:, 2].max())
        end_m = float(np.linalg.norm(c_end - c_act)) if has_end_act else float("nan")
        peak_m = settle_peak_flex_drift_m.get(name, float("nan")) if has_end_act else float("nan")
        if math.isfinite(end_m) and math.isfinite(peak_m):
            end_raw_mm = float(end_m * 1000.0)
            peak_raw_mm = float(max(end_m, peak_m) * 1000.0)
            drift_end_mm = round(end_raw_mm, 3)
            drift_peak_mm = round(peak_raw_mm, 3)
        else:
            end_raw_mm = float("nan")
            peak_raw_mm = float("nan")
            drift_end_mm = float("nan")
            drift_peak_mm = float("nan")
        delta_vec = c_end - c0
        disp_xy_raw_mm = float(np.linalg.norm(delta_vec[:2]) * 1000.0)
        disp_z_raw_mm = float(delta_vec[2] * 1000.0)
        disp_3d_raw_mm = float(np.linalg.norm(delta_vec) * 1000.0)
        raw_flex_metrics[name] = {
            "init_xyz": c0.tolist(),
            "end_action_xyz": c_act.tolist() if has_end_act else [float("nan")] * 3,
            "final_xyz": c_end.tolist(),
            "delta_xyz_m": delta_vec.tolist(),
            "disp_xy_mm": disp_xy_raw_mm,
            "disp_z_mm": disp_z_raw_mm,
            "disp_3d_mm": disp_3d_raw_mm,
            "settle_drift_3s_mm": end_raw_mm,
            "settle_drift_3s_peak_mm": peak_raw_mm,
            "peak_drift_3s_mm": peak_raw_mm,
        }
        flex_metrics[name] = {
            "num_vertices": int(fo["vert_num"]),
            "init_xyz": np.round(c0, 5).tolist(),
            "end_action_xyz": np.round(c_act, 5).tolist() if has_end_act else [float("nan")] * 3,
            "final_xyz": np.round(c_end, 5).tolist(),
            "delta_xyz_m": np.round(delta_vec, 5).tolist(),
            "disp_xy_mm": _safe_round(disp_xy_raw_mm, 2),
            "disp_z_mm": _safe_round(disp_z_raw_mm, 2),
            "disp_3d_mm": _safe_round(disp_3d_raw_mm, 2),
            "max_vertex_lift_mm": _safe_round(float((v_end[:, 2].max() - v0[:, 2].max()) * 1000.0), 2),
            "final_max_vertex_z": round(max_vz, 5) if math.isfinite(max_vz) else None,
            "settle_drift_3s_mm": drift_end_mm,
            "settle_drift_3s_peak_mm": drift_peak_mm,
            "peak_drift_3s_mm": drift_peak_mm,
            "final_robot_contact_count": final_flex_contacts[name],
        }

    main_mp4 = out_dir / "main.mp4"
    side_mp4 = out_dir / "action.mp4"
    head_mp4 = out_dir / "head_cam.mp4"
    if render_videos:
        encode_mp4(main_frames, main_mp4, fps=fps)
        if side_frames:
            encode_mp4(side_frames, side_mp4, fps=fps)
        if head_frames:
            encode_mp4(head_frames, head_mp4, fps=fps)

    # Compute bipedal balance BEFORE task_check so task_goal_pass_with_balance is coupled accurately.
    has_pelvis = pelvis_id >= 0 and pelvis_init is not None
    pelvis_min_z_clean = _finite_float(pelvis_min_z) if has_pelvis else None
    pelvis_drop_raw = (
        _finite_float(float((pelvis_init[2] - pelvis_min_z_clean) * 1000.0))
        if (has_pelvis and pelvis_min_z_clean is not None)
        else None
    )
    pelvis_final_z_raw = _finite_float(float(d.xpos[pelvis_id, 2])) if has_pelvis else None
    pelvis_xy_travel_raw = (
        _finite_float(float(np.linalg.norm((d.xpos[pelvis_id] - pelvis_init)[:2]) * 1000.0))
        if has_pelvis
        else None
    )
    pelvis_drop_mm = _safe_round(pelvis_drop_raw, 2)
    pelvis_final_z = _safe_round(pelvis_final_z_raw, 4)
    pelvis_xy_travel_mm = _safe_round(pelvis_xy_travel_raw, 2)
    balance_pass = compute_balance_pass(
        nan_detected=nan_detected,
        pelvis_drop_mm=pelvis_drop_raw,
        pelvis_final_z=pelvis_final_z_raw,
        pelvis_min_z=pelvis_min_z_clean,
        pelvis_xy_travel_mm=pelvis_xy_travel_raw,
        has_pelvis=has_pelvis,
    )

    completed_settle_seconds_raw = float(completed_settle_steps * dt)
    required_settle_seconds = max(MIN_CERT_SETTLE_SECONDS, float(settle_seconds))
    settle_window_complete = bool(
        (not nan_detected)
        and (completed_settle_steps >= settle_steps)
        and (completed_settle_seconds_raw + 1e-9 >= required_settle_seconds)
    )

    vspec: dict[str, Any] | None = None
    vobjs: list[dict[str, Any]] = []
    if vision_json is not None:
        vspec = json.loads(vision_json.read_text(encoding="utf-8"))
        vobjs = list(vspec.get("objects") or []) if isinstance(vspec, dict) else []
    task_check, per_object_checks = evaluate_task_check(
        vspec,
        body_metrics,
        flex_metrics,
        balance_pass=balance_pass,
        settle_window_complete=settle_window_complete,
        raw_body_metrics=raw_body_metrics,
        raw_flex_metrics=raw_flex_metrics,
    )
    init_state_finite = bool(
        np.all(np.isfinite(init_qpos))
        and (init_mocap_pos is None or np.all(np.isfinite(init_mocap_pos)))
        and (init_mocap_quat is None or np.all(np.isfinite(init_mocap_quat)))
    )
    if vspec is not None and vobjs and init_state_finite:
        d_init = mj.MjData(m)
        if key_id >= 0:
            mj.mj_resetDataKeyframe(m, d_init, key_id)
        else:
            mj.mj_resetData(m, d_init)
        d_init.qpos[:] = init_qpos
        if init_mocap_pos is not None:
            d_init.mocap_pos[:] = init_mocap_pos
        if init_mocap_quat is not None:
            d_init.mocap_quat[:] = init_mocap_quat
        mj.mj_forward(m, d_init)
        container_summary, container_per_object = evaluate_container_containment(
            m,
            d_init,
            d,
            vspec,
            per_object_checks,
            free_bodies=free_bodies,
            flex_objects=flex_objects,
            nan_detected=nan_detected,
        )
        for obj_chk, c_res in zip(per_object_checks, container_per_object):
            obj_chk.update(c_res)
    else:
        container_summary = _empty_container_result()
        for obj_chk in per_object_checks:
            obj_chk.update(_empty_container_result())
    task_check.update(container_summary)

    require_task_eval = vision_json is not None
    task_passed = bool(task_check.get("task_goal_pass", False)) if require_task_eval else True

    all_raw_entries = list(raw_body_metrics.values()) + list(raw_flex_metrics.values())
    if not all_raw_entries:
        max_settle_drift_3s_raw_mm: float | None = 0.0
        max_settle_drift_3s_peak_raw_mm: float | None = 0.0
    else:
        end_drifts = [_finite_float(bm.get("settle_drift_3s_mm")) for bm in all_raw_entries]
        peak_drifts = [_finite_float(bm.get("settle_drift_3s_peak_mm")) for bm in all_raw_entries]
        max_settle_drift_3s_raw_mm = (
            None if any(v is None for v in end_drifts) else max(float(v) for v in end_drifts if v is not None)
        )
        max_settle_drift_3s_peak_raw_mm = (
            None if any(v is None for v in peak_drifts) else max(float(v) for v in peak_drifts if v is not None)
        )
    max_settle_drift_3s_mm = _safe_round(max_settle_drift_3s_raw_mm, 3)
    max_settle_drift_3s_peak_mm = _safe_round(max_settle_drift_3s_peak_raw_mm, 3)
    all_bodies_settle_3s_ok = bool(
        (not nan_detected)
        and settle_window_complete
        and (max_settle_drift_3s_raw_mm is not None)
        and (max_settle_drift_3s_peak_raw_mm is not None)
        and (max_settle_drift_3s_raw_mm <= DRIFT_MAX_MM)
        and (max_settle_drift_3s_peak_raw_mm <= DRIFT_MAX_MM)
    )

    thresholds = _build_eval_thresholds()
    max_pen_mm = _safe_round(max_penetration_m * 1000.0, 3)
    pen_pass = bool((not nan_detected) and (max_pen_mm is not None) and (max_penetration_m * 1000.0 <= PEN_MAX_MM))
    videos_out = (
        {
            "main": str(main_mp4) if (main_frames and main_mp4.is_file()) else None,
            "action": str(side_mp4) if (side_frames and side_mp4.is_file()) else None,
            "head_cam": str(head_mp4) if (head_frames and head_mp4.is_file()) else None,
        }
        if render_videos
        else {"main": None, "action": None, "head_cam": None}
    )

    report = {
        "schema_version": VERIFY_SCHEMA_VERSION,
        "scene_xml": str(scene_xml),
        "scene_sha256": sha256_file(scene_xml),
        "ctrl_npz": str(ctrl_npz),
        "ctrl_sha256": sha256_file(ctrl_npz),
        "dt": dt,
        "requested_keyframe": str(keyframe),
        "resolved_keyframe": resolved_keyframe,
        "action_steps": int(len(ctrl_seq)),
        "settle_steps": int(settle_steps),
        "requested_settle_seconds": round(float(settle_seconds), 6),
        "completed_settle_steps": int(completed_settle_steps),
        "completed_settle_seconds": round(completed_settle_seconds_raw, 6),
        "settle_window_complete": settle_window_complete,
        "all_bodies_settle_3s_ok": all_bodies_settle_3s_ok,
        "nan_detected": nan_detected,
        "unstable_mj_warnings": unstable_warnings,
        "max_penetration_mm": max_pen_mm,
        "penetration_pass_5mm": pen_pass,
        "balance_pass": balance_pass,
        "thresholds": thresholds,
        "task_eval_scope": task_check.get("task_eval_scope"),
        "semantic_terminal_verified": False,
        "strict_rsi_gate_scope": "physics_settle_contact_container_geometric_proxy",
        "task_check": task_check,
        "container_containment_checked": container_summary["container_containment_checked"],
        "container_containment_ok": container_summary["container_containment_ok"],
        "container_body_name": container_summary["container_body_name"],
        "container_interior_margin_mm": container_summary["container_interior_margin_mm"],
        "container_fail_reason": container_summary["container_fail_reason"],
        "container_disp_mm": container_summary["container_disp_mm"],
        "container_tilt_deg": container_summary["container_tilt_deg"],
        "container_floor_z_m": container_summary["container_floor_z_m"],
        "container_rim_z_m": container_summary["container_rim_z_m"],
        "container_wall_height_mm": container_summary["container_wall_height_mm"],
        "container_obj_bottom_z_m": container_summary["container_obj_bottom_z_m"],
        "container_obj_bottom_above_floor_mm": container_summary["container_obj_bottom_above_floor_mm"],
        "container_rim_clearance_below_mm": container_summary["container_rim_clearance_below_mm"],
        "container_footprint_inside_ratio": container_summary["container_footprint_inside_ratio"],
        "overall_physics_and_task_pass": bool(pen_pass and balance_pass and all_bodies_settle_3s_ok and task_passed),
        "worst_contact_pair": worst_contact_pair,
        "ignored_same_static_body_self_contacts": {
            "contact_events": int(ignored_static_self_events),
            "unique_pair_count": len(ignored_static_self_pairs),
            "max_ignored_penetration_mm": round(max(ignored_static_self_pairs.values(), default=0.0) * 1000.0, 3),
            "pairs": [
                {
                    "geom1": p[0],
                    "geom2": p[1],
                    "body": p[2],
                    "max_penetration_mm": round(v * 1000.0, 3),
                }
                for p, v in sorted(ignored_static_self_pairs.items(), key=lambda kv: -kv[1])
            ],
        },
        "pelvis_drop_mm": pelvis_drop_mm,
        "pelvis_final_z_m": pelvis_final_z,
        "pelvis_xy_travel_mm": pelvis_xy_travel_mm,
        "max_settle_drift_3s_mm": max_settle_drift_3s_mm,
        "max_settle_drift_3s_peak_mm": max_settle_drift_3s_peak_mm,
        "other_free_bodies_disp_mm": task_check.get("other_free_bodies_disp_mm", {}),
        "other_free_bodies_disp_z_mm": task_check.get("other_free_bodies_disp_z_mm", {}),
        "other_free_bodies_disp_3d_mm": task_check.get("other_free_bodies_disp_3d_mm", {}),
        "max_unintended_body_disp_mm": task_check.get("max_unintended_body_disp_mm"),
        "max_unintended_body_name": task_check.get("max_unintended_body_name"),
        "max_unintended_body_disp_xy_mm": task_check.get("max_unintended_body_disp_xy_mm"),
        "max_unintended_body_disp_xy_name": task_check.get("max_unintended_body_disp_xy_name"),
        "max_unintended_body_abs_z_mm": task_check.get("max_unintended_body_abs_z_mm"),
        "max_unintended_body_abs_z_name": task_check.get("max_unintended_body_abs_z_name"),
        "max_unintended_body_disp_3d_mm": task_check.get("max_unintended_body_disp_3d_mm"),
        "max_unintended_body_disp_3d_name": task_check.get("max_unintended_body_disp_3d_name"),
        "renderer": (
            "disabled"
            if not render_videos
            else (_resolve_gl_env_label() if renderer_backend == "osmesa" else renderer_backend)
        ),
        "renderer_requested": renderer_backend,
        "mujoco_gl_env": _resolve_gl_env_label(),
        "render_resolution": [int(render_width), int(render_height)] if render_videos else [0, 0],
        "final_robot_contact_count": total_final_robot_contacts,
        "final_robot_contact_status": final_contact_status,
        "final_robot_contact_detached": bool(final_contact_status == "OK" and total_final_robot_contacts == 0),
        "free_bodies": body_metrics,
        "flex_objects": flex_metrics,
        "videos": videos_out,
    }
    report = _sanitize_json_numbers(report)
    probe_per_object: list[dict[str, Any]] = []
    if vspec is not None and vobjs:
        for idx_v, (v_obj, obj_chk) in enumerate(zip(vobjs, per_object_checks)):
            sub_report = dict(report)
            sub_report["task_check"] = _sanitize_json_numbers(dict(obj_chk))
            mb = obj_chk.get("matched_body")
            mtype = obj_chk.get("matched_object_type")
            # Disambiguate colliding body/flex names so e2rua_probe inspects the exact matched namespace
            if mb and mtype == "body" and mb in (sub_report.get("flex_objects") or {}):
                sub_report["flex_objects"] = {k: v for k, v in sub_report["flex_objects"].items() if k != mb}
            elif mb and mtype == "flex" and mb in (sub_report.get("free_bodies") or {}):
                sub_report["free_bodies"] = {k: v for k, v in sub_report["free_bodies"].items() if k != mb}
            sub_vspec = {"table_z": vspec.get("table_z"), "objects": [v_obj]}
            p_res = _sanitize_json_numbers(_run_e2rua_probe(sub_report, sub_vspec))
            p_res["obj_index"] = idx_v
            p_res["label"] = obj_chk.get("label")
            probe_per_object.append(p_res)
        probe_res = probe_per_object[0]
        all_probes_all_objects_pass = bool(
            len(probe_per_object) == len(vobjs)
            and all(p.get("available") is True and p.get("all_probes_pass") is True for p in probe_per_object)
        )
    else:
        probe_res = _sanitize_json_numbers(_run_e2rua_probe(report, vspec))
        all_probes_all_objects_pass = bool(
            probe_res.get("available") is True and probe_res.get("all_probes_pass") is True
        )
    report["e2rua_probe"] = probe_res
    report["e2rua_probe_per_object"] = probe_per_object
    report["e2rua_all_objects_pass"] = all_probes_all_objects_pass
    all_tasks_gate_ok = bool(report["task_check"].get("all_objects_pass") is True) if require_task_eval else True
    container_checked = report.get("container_containment_checked") is True
    container_gate_ok = (not container_checked) or (report.get("container_containment_ok") is True)
    strict_fail_reasons: list[str] = []
    if report["nan_detected"] is not False:
        strict_fail_reasons.append("nan_detected")
    if report["settle_window_complete"] is not True:
        strict_fail_reasons.append("settle_window_incomplete")
    if report["all_bodies_settle_3s_ok"] is not True:
        strict_fail_reasons.append("all_bodies_settle_3s_failed")
    if report["overall_physics_and_task_pass"] is not True:
        strict_fail_reasons.append("overall_physics_or_task_failed")
    if not all_tasks_gate_ok:
        strict_fail_reasons.append("all_objects_task_failed")
    if not all_probes_all_objects_pass:
        strict_fail_reasons.append("e2rua_probe_failed")
    if report["final_robot_contact_detached"] is not True:
        strict_fail_reasons.append("final_robot_contact_not_detached")
    if not container_gate_ok:
        c_reason = report.get("container_fail_reason") or "container_containment_failed"
        strict_fail_reasons.append(f"container_containment:{c_reason}")
    report["strict_rsi_gate_fail_reasons"] = strict_fail_reasons
    # Strict aggregate gate couples physics + complete 3s all-body settle + ALL vision objects + per-object e2rua_probe + detachment + container containment.
    report["strict_rsi_gate_pass"] = bool(
        report["nan_detected"] is False
        and report["settle_window_complete"] is True
        and report["all_bodies_settle_3s_ok"] is True
        and report["overall_physics_and_task_pass"] is True
        and all_tasks_gate_ok
        and all_probes_all_objects_pass
        and report["final_robot_contact_detached"] is True
        and container_gate_ok
    )
    (out_dir / "verify_report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return report


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("scene_xml", type=Path)
    ap.add_argument("ctrl_npz", type=Path)
    ap.add_argument("out_dir", type=Path)
    ap.add_argument("--keyframe", default="stand")
    ap.add_argument("--settle-seconds", type=float, default=3.0)
    ap.add_argument("--vision-json", type=Path, default=None)
    ap.add_argument("--hide-head-in-main", action="store_true", help="Render-only: hide robot head geoms occluding main_cam")
    ap.add_argument("--render-head-cam", action="store_true", help="Render-only: also render torso_link forehead ego-eye head_cam.mp4 (fovy=74)")
    ap.add_argument("--match-video-aspect", type=Path, default=None, help="Render-only: match aspect ratio of this video with even-pixel 640-wide or 480-high resolution (default: 640x480)")
    ap.add_argument("--renderer", choices=_SUPPORTED_RENDERERS, default="osmesa", help="Renderer backend extension point (default: osmesa)")
    ap.add_argument("--no-render", action="store_true", help="Skip offscreen video rendering (physics & report verification only)")
    args = ap.parse_args()
    rep = run_verify(
        args.scene_xml,
        args.ctrl_npz,
        args.out_dir,
        keyframe=args.keyframe,
        settle_seconds=args.settle_seconds,
        vision_json=args.vision_json,
        hide_head_in_main=args.hide_head_in_main,
        render_head_cam=args.render_head_cam,
        match_video_aspect=args.match_video_aspect,
        renderer_backend=args.renderer,
        render_videos=not args.no_render,
    )
    print(json.dumps(rep, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
