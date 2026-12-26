"""Generic, zero-hardcoding metric support-surface height calibrator for MuJoCo Real2Sim scenes.

Runs strictly as a pre-freeze / pre-planning geometry calibration pass (NEVER mutates
input `frozen/` scenes in place). Given a scene XML and precomputed (or inline-cached)
`Depth-Anything-V2-Metric` depth + generic `SAM3` robot mask from `audit_table_heights.py`:

  1. Estimates the primary support-surface height adjustment `delta_z` using:
     - `metric_depth_cad` (default): strictly metric-depth anchored 2-point affine DA2 fit
       (`Z_true = a * Z_da2 + b` across corresponded robot-overlap and unoccluded floor
       anchors, compensating for DA2-Metric-Indoor's close-range additive offset), with
       single-arm robot-overlap fallback when no floor is visible. Skips elevated-camera
       scenes (which require upstream global scale / camera-height recalibration) and thick
       non-table slabs (e.g., mattresses).
     - `metric_plus_ergonomic` (opt-in): blends the metric-depth estimate with the standing
       humanoid CAD pelvis-relative working height (`pelvis_z - 0.04 m`) when both agree on
       sign, and falls back to that CAD guardrail for unanchored thin-slab tables whose height
       deviates by > 0.12 m.
     Strictly bounded (`|delta_z| <= max_delta_z`), triggered only when `|delta_z| >= min_delta_z`
     and `confidence >= min_confidence`, and optionally capped to preserve `t=0` distal hand
     clearance above the tabletop.

  2. Applies a rigid, geometrically consistent XML transformation to a staged output copy:
     - Shifts tabletop slabs, edge bands, aprons, upper braces, and BFS-stacked static tabletop
       props by `+delta_z` in each element's parent-body frame.
     - Stretches/compresses vertical table legs (box/cylinder/capsule or `fromto`) so their top
       moves by `+delta_z` while their bottom remains anchored to its exact original Z
       (floor or leveling foot — never floating or penetrating the floor). Keeps leveling feet,
       floor-resting fixtures, and low stretchers fixed.
     - Shifts all `freejoint` objects supported on the tabletop by `+delta_z` in both
       `<body pos>` and every `<keyframe><key qpos>` entry `qpos[qposadr + 2]`.
     - Shifts a fixed-base robot root only if it is mounted directly on the tabletop. Never
       shifts floating humanoid roots (`pelvis`).

  3. Verifies every accepted candidate before committing:
     - Strict XML structural & attribute whitelist audit (zero edits to collision, friction,
       inertia, gravity, solver, actuator, joint, material, light, camera, or movable-object
       `size` attributes; only whitelisted `pos`, leg `size`/`fromto`, and exact `qpos` Z slots).
     - Independent reload geometry check: tabletop Z moved by `delta_z` (±2 mm); every stretched
       leg bottom stays within ±2 mm of original Z and leg top moved by `delta_z` (±2 mm).
     - Independent 2.0 s gravity-settling check (`max_penetration_mm <= 5.0`, finite state,
       bounded per-object drift and tilt vs baseline).
     - Automatic removal/rollback of the candidate XML if any gate fails.
     - Optional before/after `main_cam` and interior `side_cam` comparison renders plus official
       256x192 CIE Lab / SSIM / Edge F1 vs real `t=0` frame.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import copy
import json
import math
import os
import sys
import tempfile
import time
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

os.environ.setdefault("MUJOCO_GL", "osmesa")
os.environ.setdefault("PYOPENGL_PLATFORM", "osmesa")

import cv2
import mujoco as mj
import numpy as np

# Ensure sibling modules in real2sim.scene are importable whether invoked as script or module.
_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

try:
    from .audit_table_heights import (  # noqa: E402
        _select_main_cam,
        _validate_safe_output_dir,
        body_subtree_aabb,
        classify_scene_bodies,
        detect_floor_z,
        detect_primary_support,
        estimate_metric_table_height,
        geom_world_aabb,
        is_colliding_geom,
        measure_robot_cad,
        reset_to_keyframe,
        select_keyframe_id,
        sha256_file,
    )
except ImportError:
    from audit_table_heights import (  # noqa: E402
        _select_main_cam,
        _validate_safe_output_dir,
        body_subtree_aabb,
        classify_scene_bodies,
        detect_floor_z,
        detect_primary_support,
        estimate_metric_table_height,
        geom_world_aabb,
        is_colliding_geom,
        measure_robot_cad,
        reset_to_keyframe,
        select_keyframe_id,
        sha256_file,
    )

_SIBLING_ASSET_EXTS = frozenset({".png", ".jpg", ".jpeg", ".stl", ".obj", ".msh", ".xml"})
_SIDE_CAM_PREFS = (
    "robot_side_cam",
    "side_cam",
    "oblique_cam",
    "overview_cam",
    "side_cam_r",
    "side_cam_left",
    "front_left_cam",
    "context_cam",
    "front_cam",
    "watch_cam",
)
_EVAL_W = 256
_EVAL_H = 192


# ---------------------------------------------------------------------------
# Atomic I/O & safe asset staging (never overwrites source or follows symlinks)
# ---------------------------------------------------------------------------
def _atomic_write_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.is_symlink():
        path.unlink()
    fd, tmp_name = tempfile.mkstemp(dir=str(path.parent), prefix=f".{path.name}.", suffix=".tmp")
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
            fh.flush()
        os.replace(tmp_path, path)
    except Exception:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def _safe_symlink(src: Path, dst: Path) -> None:
    src_r = src.resolve()
    if os.path.lexists(dst):
        if dst.is_symlink():
            if dst.resolve(strict=False) == src_r and dst.exists():
                return
            dst.unlink()
        else:
            if dst.resolve() == src_r:
                return
            raise FileExistsError(
                f"Refusing to stage over non-symlink {dst} (expected {src_r}); use a clean out_dir."
            )
    if dst.parent.resolve() == src_r.parent and dst.name == src_r.name:
        return
    dst.symlink_to(src_r)


def _stage_out_dir_links(scene_xml: Path, out_dir: Path, reserved_names: set[str]) -> None:
    src_dir = scene_xml.parent.resolve()
    dst_dir = out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    if src_dir == dst_dir:
        return
    for sub in ("assets", "menagerie"):
        cand = src_dir / sub
        if cand.is_dir():
            _safe_symlink(cand, out_dir / sub)
    for sib in src_dir.iterdir():
        if sib.name in reserved_names or sib.resolve() == scene_xml.resolve():
            continue
        if sib.is_file() and sib.suffix.lower() in _SIBLING_ASSET_EXTS:
            _safe_symlink(sib, out_dir / sib.name)


def _fmt_vec(vals: Any, ndigits: int = 6) -> str:
    fmt = f"{{:.{ndigits}f}}"
    return " ".join(fmt.format(float(v)) for v in vals)


def _parse_floats(raw: str | None) -> list[float] | None:
    if raw is None:
        return None
    parts = raw.split()
    if not parts:
        return None
    return [float(x) for x in parts]


def _quat_angle_deg(q0: np.ndarray, q1: np.ndarray) -> float:
    dot = abs(float(np.dot(q0, q1)))
    dot = max(-1.0, min(1.0, dot))
    return math.degrees(2.0 * math.acos(dot))


# ---------------------------------------------------------------------------
# Official visual-evaluation metrics (matches evaluation1217/release21/score.py)
# ---------------------------------------------------------------------------
def _compute_visual_metrics(real_bgr: np.ndarray, sim_bgr: np.ndarray) -> dict[str, Any]:
    a = cv2.resize(real_bgr, (_EVAL_W, _EVAL_H), interpolation=cv2.INTER_AREA)
    b = cv2.resize(sim_bgr, (_EVAL_W, _EVAL_H), interpolation=cv2.INTER_AREA)

    lab_r = cv2.cvtColor(a.astype(np.float32) / 255.0, cv2.COLOR_BGR2LAB)
    lab_s = cv2.cvtColor(b.astype(np.float32) / 255.0, cv2.COLOR_BGR2LAB)
    delta_e = float(np.linalg.norm(lab_r - lab_s, axis=2).mean())

    gray_r = cv2.cvtColor(a, cv2.COLOR_BGR2GRAY)
    gray_s = cv2.cvtColor(b, cv2.COLOR_BGR2GRAY)
    edge_r = cv2.Canny(gray_r, 50, 120) > 0
    edge_s = cv2.Canny(gray_s, 50, 120) > 0
    dist_r = cv2.distanceTransform((~edge_r).astype(np.uint8), cv2.DIST_L2, 5)
    dist_s = cv2.distanceTransform((~edge_s).astype(np.uint8), cv2.DIST_L2, 5)
    prec = float(np.mean(dist_r[edge_s] <= 3.0)) if edge_s.any() else 0.0
    rec = float(np.mean(dist_s[edge_r] <= 3.0)) if edge_r.any() else 0.0
    edge_f1 = 2.0 * prec * rec / max(prec + rec, 1e-10)

    u = gray_r.astype(np.float64)
    v = gray_s.astype(np.float64)
    mu = cv2.GaussianBlur(u, (11, 11), 1.5)
    mv = cv2.GaussianBlur(v, (11, 11), 1.5)
    su = cv2.GaussianBlur(u * u, (11, 11), 1.5) - mu * mu
    sv = cv2.GaussianBlur(v * v, (11, 11), 1.5) - mv * mv
    suv = cv2.GaussianBlur(u * v, (11, 11), 1.5) - mu * mv
    c1, c2 = (0.01 * 255.0) ** 2, (0.03 * 255.0) ** 2
    ssim_map = ((2.0 * mu * mv + c1) * (2.0 * suv + c2)) / ((mu * mu + mv * mv + c1) * (su + sv + c2))
    ssim = float(ssim_map[5:-5, 5:-5].mean())
    return {
        "ssim": round(ssim, 4),
        "edge_f1": round(edge_f1, 4),
        "delta_e": round(delta_e, 2),
    }


def _select_side_cam(m: mj.MjModel, main_cam_name: str | None) -> str | None:
    names = [mj.mj_id2name(m, mj.mjtObj.mjOBJ_CAMERA, i) for i in range(m.ncam)]
    for pref in _SIDE_CAM_PREFS:
        if pref in names and pref != main_cam_name:
            return pref
    for nm in names:
        if nm and nm != main_cam_name and "top" not in nm.lower():
            return nm
    return None


def _render_view(
    scene_xml: Path,
    keyframe: str | None,
    cam_name: str | None,
    width: int,
    height: int,
    free_lookat: list[float] | None = None,
) -> np.ndarray:
    m = mj.MjModel.from_xml_path(str(scene_xml))
    d = mj.MjData(m)
    reset_to_keyframe(m, d, keyframe)
    m.vis.global_.offwidth = max(int(m.vis.global_.offwidth), width)
    m.vis.global_.offheight = max(int(m.vis.global_.offheight), height)
    with mj.Renderer(m, height=height, width=width) as r:
        if cam_name is not None:
            r.update_scene(d, camera=cam_name)
        elif free_lookat is not None:
            fcam = mj.MjvCamera()
            mj.mjv_defaultFreeCamera(m, fcam)
            fcam.lookat[:] = free_lookat
            fcam.distance = 1.65
            fcam.elevation = -18.0
            fcam.azimuth = 38.0
            r.update_scene(d, camera=fcam)
        else:
            r.update_scene(d)
        rgb = r.render().copy()
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


def _label_tile(img: np.ndarray, text: str) -> np.ndarray:
    out = img.copy()
    cv2.rectangle(out, (0, 0), (out.shape[1], 24), (20, 20, 20), -1)
    cv2.putText(out, text, (6, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (240, 240, 240), 1, cv2.LINE_AA)
    return out


# ---------------------------------------------------------------------------
# Auto delta_z decision policy (100% generic, zero per-scene hardcoding)
# ---------------------------------------------------------------------------
def compute_recommended_delta_z(
    support: dict[str, Any],
    robot_cad: dict[str, Any],
    metric_est: dict[str, Any],
    floor_z: float,
    cam_z: float | None,
    mode: str = "metric_depth_cad",
    min_delta_z: float = 0.04,
    max_delta_z: float = 0.22,
    min_confidence: float = 0.60,
    respect_hand_clearance: bool = True,
    min_hand_clearance_m: float = 0.015,
    override_delta_z: float | None = None,
) -> dict[str, Any]:
    """Decide whether to calibrate support-surface height and compute strictly clamped delta_z."""
    if not support.get("found"):
        return {"trigger": False, "reason": "no_support_found", "delta_z_m": 0.0}

    table_z = float(support["table_z"])
    slab_th = float(support.get("slab_thickness_m", table_z - float(support["slab_z_bot"])))
    area_m2 = float(support.get("table_area_m2", float(support["table_dx"]) * float(support["table_dy"])))
    table_depth = float(support["table_depth"])
    family = str(robot_cad.get("family", "unknown"))
    pelvis_z = robot_cad.get("pelvis_z")
    cad_shoulder_z = robot_cad.get("cad_shoulder_z")
    hand_min_z = robot_cad.get("hand_min_z")
    cad_work_z = (float(pelvis_z) - 0.04) if (family == "unitree_g1" and pelvis_z is not None) else None
    n_act = int(robot_cad.get("n_actuated_jnts", 0))

    upper_z = (float(cad_shoulder_z) - 0.10) if cad_shoulder_z is not None else (floor_z + 1.15)
    lower_z = floor_z + 0.30

    def _clip_dz(target_val: float, raw_dz: float) -> float:
        tgt_c = float(np.clip(target_val, lower_z, upper_z))
        d_c = float(np.clip(tgt_c - table_z, -max_delta_z, max_delta_z))
        if raw_dz != 0.0 and d_c * raw_dz < 0.0:
            return 0.0
        return d_c

    def _apply_hand_cap(d_val: float) -> tuple[float, bool]:
        if respect_hand_clearance and d_val > 0.0 and hand_min_z is not None:
            hcl = float(hand_min_z) - table_z
            if hcl > 0.0:
                allowed_up = max(0.0, hcl - float(min_hand_clearance_m))
                if d_val > allowed_up:
                    return allowed_up, True
        return d_val, False

    if override_delta_z is not None:
        dz_raw = float(override_delta_z)
        dz_before = _clip_dz(table_z + dz_raw, dz_raw)
        dz, hand_capped = _apply_hand_cap(dz_before)
        return {
            "trigger": abs(dz) >= 1e-4,
            "source": "manual_override",
            "reason": "override_delta_z" if abs(dz) >= 1e-4 else "override_zero_or_capped",
            "delta_z_raw_m": round(dz_raw, 4),
            "delta_z_before_hand_cap_m": round(dz_before, 4),
            "delta_z_m": round(dz, 4),
            "target_table_z": round(table_z + dz, 4),
            "confidence": 1.0,
            "hand_capped": hand_capped,
        }

    # Global structural safety gates
    if metric_est.get("cam_elevated_above_g1"):
        return {
            "trigger": False,
            "reason": "cam_elevated_above_g1_needs_global_scale",
            "delta_z_m": 0.0,
        }
    if cam_z is not None and (float(cam_z) - floor_z) > 1.70:
        return {
            "trigger": False,
            "reason": "cam_height_gt_170cm_needs_global_scale",
            "delta_z_m": 0.0,
        }
    if slab_th > 0.14:
        return {
            "trigger": False,
            "reason": f"non_table_thick_slab({slab_th:.3f}m)",
            "delta_z_m": 0.0,
        }

    # Check metric-depth plane quality and valid anchored estimator
    metric_target: float | None = None
    metric_source: str | None = None
    metric_conf = float(metric_est.get("confidence", 0.0)) if metric_est.get("ok") else 0.0
    metric_skip_reason = "no_metric_estimate"

    if metric_est.get("ok"):
        tilt = float(metric_est.get("plane_tilt_err_deg", 99.0))
        in_ratio = float(metric_est.get("plane_inlier_ratio", 0.0))
        in_cnt = int(metric_est.get("plane_inlier_count", 0))
        if tilt > 15.0:
            metric_skip_reason = f"plane_tilt_gt_15deg({tilt:.1f})"
        elif in_ratio < 0.55 or in_cnt < 500:
            metric_skip_reason = f"low_plane_inliers(r={in_ratio:.2f},n={in_cnt})"
        elif metric_est.get("est_da2_affine_z") is not None:
            metric_target = float(metric_est["est_da2_affine_z"])
            metric_source = "da2_affine_robot_floor"
            metric_skip_reason = "ok"
        else:
            # For fixed single-arm tabletops with no visible floor, accept tight CAD robot overlap
            anchors = metric_est.get("anchors") or {}
            s_ov = anchors.get("s_overlap")
            ov_px = int(anchors.get("overlap_px", 0))
            ov_iqr = anchors.get("overlap_iqr")
            r_sim_d = anchors.get("robot_sim_depth_med_m")
            if (
                family == "single_arm"
                and n_act < 12
                and s_ov is not None
                and ov_px >= 400
                and ov_iqr is not None
                and float(ov_iqr) <= 0.25
                and r_sim_d is not None
                and float(r_sim_d) >= 0.40
                and metric_est.get("est_cad_cam_z") is not None
            ):
                metric_target = float(metric_est["est_cad_cam_z"])
                metric_source = "single_arm_cad_overlap"
                metric_skip_reason = "ok"
            else:
                metric_skip_reason = f"no_valid_affine_anchor({metric_est.get('affine_reject_reason')})"

    target_z: float | None = None
    source = "none"
    conf = 0.0

    if metric_target is not None:
        target_z = metric_target
        source = metric_source or "metric"
        conf = metric_conf
        if (
            mode == "metric_plus_ergonomic"
            and family == "unitree_g1"
            and cad_work_z is not None
            and area_m2 <= 2.5
            and (metric_target - table_z) * (cad_work_z - table_z) > 0.0
        ):
            target_z = 0.60 * metric_target + 0.40 * cad_work_z
            source = f"{source}_plus_cad_work_blend"
    elif mode == "metric_plus_ergonomic":
        tilt_ok = (not metric_est.get("ok")) or (float(metric_est.get("plane_tilt_err_deg", 0.0)) <= 15.0)
        if (
            family == "unitree_g1"
            and cad_work_z is not None
            and tilt_ok
            and area_m2 <= 2.5
            and table_depth >= 0.45
            and abs(table_z - cad_work_z) > 0.12
        ):
            target_z = cad_work_z
            source = "cad_ergonomic_fallback_unanchored"
            conf = 0.65
        else:
            return {
                "trigger": False,
                "reason": f"{metric_skip_reason};ergonomic_fallback_not_applicable",
                "delta_z_m": 0.0,
            }
    else:
        return {
            "trigger": False,
            "reason": metric_skip_reason,
            "delta_z_m": 0.0,
        }

    assert target_z is not None
    if conf < min_confidence:
        return {
            "trigger": False,
            "source": source,
            "reason": f"low_confidence({conf:.2f}<{min_confidence:.2f})",
            "delta_z_raw_m": round(target_z - table_z, 4),
            "delta_z_m": 0.0,
            "confidence": round(conf, 3),
        }

    dz_raw = float(target_z - table_z)
    dz_before_hand_cap = _clip_dz(target_z, dz_raw)
    dz, hand_capped = _apply_hand_cap(dz_before_hand_cap)

    if abs(dz) < min_delta_z:
        reason = (
            f"capped_below_min_delta_z_by_hand_clearance(raw={dz_raw:+.3f},cap={dz:+.3f})"
            if hand_capped
            else f"within_tolerance({dz:+.3f}m,thr={min_delta_z:.3f}m)"
        )
        return {
            "trigger": False,
            "source": source,
            "reason": reason,
            "delta_z_raw_m": round(dz_raw, 4),
            "delta_z_before_hand_cap_m": round(dz_before_hand_cap, 4),
            "delta_z_m": 0.0,
            "confidence": round(conf, 3),
            "hand_capped": hand_capped,
        }

    return {
        "trigger": True,
        "source": source,
        "reason": "triggered",
        "delta_z_raw_m": round(dz_raw, 4),
        "delta_z_before_hand_cap_m": round(dz_before_hand_cap, 4),
        "delta_z_m": round(dz, 4),
        "target_table_z": round(table_z + dz, 4),
        "confidence": round(conf, 3),
        "hand_capped": hand_capped,
    }


# ---------------------------------------------------------------------------
# Rigid-body role partitioning & XML mapping
# ---------------------------------------------------------------------------
def _point_in_member_xy(
    cx: float, cy: float, member_boxes: list[tuple[np.ndarray, np.ndarray]], pad: float
) -> bool:
    for lo, hi in member_boxes:
        if (float(lo[0]) - pad <= cx <= float(hi[0]) + pad) and (float(lo[1]) - pad <= cy <= float(hi[1]) + pad):
            return True
    return False


def _aabb_xy_overlap_frac(
    lo_a: np.ndarray, hi_a: np.ndarray, lo_b: np.ndarray, hi_b: np.ndarray
) -> float:
    ox = max(0.0, min(float(hi_a[0]), float(hi_b[0])) - max(float(lo_a[0]), float(lo_b[0])))
    oy = max(0.0, min(float(hi_a[1]), float(hi_b[1])) - max(float(lo_a[1]), float(lo_b[1])))
    area_a = max(float((hi_a[0] - lo_a[0]) * (hi_a[1] - lo_a[1])), 1e-8)
    return (ox * oy) / area_a


def partition_table_geometry(
    m: mj.MjModel,
    d: mj.MjData,
    cls: dict[str, Any],
    support: dict[str, Any],
    floor_z: float,
) -> dict[str, Any]:
    """Partition static geoms, free-joint bodies, and table-mounted robot roots into calibration roles."""
    static_bodies = cls["static_bodies"]
    children = cls["children"]

    prim_gids = set(int(g) for g in support["geom_ids"])
    x_lo, y_lo, z_bot_slab, x_hi, y_hi, z_top_slab = [float(v) for v in support["bbox"]]
    tbl_dx = x_hi - x_lo
    tbl_dy = y_hi - y_lo

    geom_boxes: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    for gi in range(m.ngeom):
        if int(m.geom_bodyid[gi]) in static_bodies and int(m.geom_type[gi]) != int(mj.mjtGeom.mjGEOM_PLANE):
            geom_boxes[gi] = geom_world_aabb(m, d, gi)

    member_boxes = [geom_boxes[gi] for gi in sorted(prim_gids) if gi in geom_boxes]

    # Role 1a: Primary cluster geoms
    shift_gids: set[int] = set(prim_gids)
    # Role 2: Vertical table legs (stretch keeping bottom fixed)
    leg_gids: set[int] = set()
    # Role 1b: Immediate aprons, edge bands, corner fills, and upper diagonal braces
    attach_gids: set[int] = set()

    # Two-pass partitioning for Role 1b (aprons/braces) BEFORE Role 2 (legs),
    # because on some tables (e.g., apron-mounted frames) vertical legs terminate at
    # the apron underside rather than directly at the tabletop slab underside.
    for gi, (lo, hi) in geom_boxes.items():
        if gi in prim_gids:
            continue
        dx, dy, dz = float(hi[0] - lo[0]), float(hi[1] - lo[1]), float(hi[2] - lo[2])
        cx, cy = 0.5 * float(lo[0] + hi[0]), 0.5 * float(lo[1] + hi[1])
        zb, zt = float(lo[2]), float(hi[2])
        gt = int(m.geom_type[gi])

        # Exclude huge room walls / floors / ceilings and floor-hugging pads
        if dx > tbl_dx + 0.20 or dy > tbl_dy + 0.20 or dz > 1.35 or zt <= floor_z + 0.08:
            continue
        if not _point_in_member_xy(cx, cy, member_boxes, pad=0.03):
            continue
        # Role 1b: edge bands, corner fills, aprons, under-panels (not reaching the floor)
        if zb > floor_z + 0.10 and (z_bot_slab - 0.10 <= zt <= z_top_slab + 0.025):
            if dz <= 0.35:
                attach_gids.add(gi)
                continue
            # Slender diagonal/upper brace (non-colliding, suspended above floor)
            sz = m.geom_size[gi]
            min_dim = float(np.min(sz[:2])) if gt in (int(mj.mjtGeom.mjGEOM_CYLINDER), int(mj.mjtGeom.mjGEOM_CAPSULE)) else float(np.min(sz))
            if (not is_colliding_geom(m, gi)) and min_dim <= 0.04 and zb > floor_z + 0.12 and dz <= 0.85:
                attach_gids.add(gi)
                continue

    apron_bots = [
        float(geom_boxes[gi][0][2])
        for gi in attach_gids
        if float(geom_boxes[gi][0][2]) >= z_bot_slab - 0.16
    ]
    frame_z_bot = min([z_bot_slab] + apron_bots)

    for gi, (lo, hi) in geom_boxes.items():
        if gi in prim_gids or gi in attach_gids:
            continue
        dx, dy, dz = float(hi[0] - lo[0]), float(hi[1] - lo[1]), float(hi[2] - lo[2])
        cx, cy = 0.5 * float(lo[0] + hi[0]), 0.5 * float(lo[1] + hi[1])
        zb, zt = float(lo[2]), float(hi[2])
        gt = int(m.geom_type[gi])
        R = d.geom_xmat[gi].reshape(3, 3)

        if dx > tbl_dx + 0.20 or dy > tbl_dy + 0.20 or dz > 1.35 or zt <= floor_z + 0.08:
            continue
        # Role 2: slender vertical leg spanning floor/foot up to slab or apron underside
        if (
            gt in (int(mj.mjtGeom.mjGEOM_BOX), int(mj.mjtGeom.mjGEOM_CYLINDER), int(mj.mjtGeom.mjGEOM_CAPSULE))
            and dx <= 0.22
            and dy <= 0.22
            and dz >= 0.12
            and zb <= floor_z + 0.10
            and (frame_z_bot - 0.03 <= zt <= z_top_slab + 0.02)
            and _point_in_member_xy(cx, cy, member_boxes, pad=0.02)
        ):
            if gt == int(mj.mjtGeom.mjGEOM_BOX):
                is_vert = float(np.max(np.abs(R[2, :]))) >= 0.90
            else:
                is_vert = abs(float(R[2, 2])) >= 0.90
            if is_vert:
                leg_gids.add(gi)

    shift_gids.update(attach_gids)

    # Role 1c: BFS-stacked static props resting on top of the tabletop (e.g., mats, conveyor frames, panel stands)
    bfs_queue = sorted(prim_gids)
    bfs_seen = set(shift_gids) | leg_gids
    stacked_static_gids: set[int] = set()
    while bfs_queue:
        cur = bfs_queue.pop(0)
        lo_c, hi_c = geom_boxes[cur]
        zt_c = float(hi_c[2])
        for gi, (lo, hi) in geom_boxes.items():
            if gi in bfs_seen:
                continue
            dx, dy, dz = float(hi[0] - lo[0]), float(hi[1] - lo[1]), float(hi[2] - lo[2])
            if dx > tbl_dx + 0.10 or dy > tbl_dy + 0.10 or dz > 0.90:
                continue
            zb, zt = float(lo[2]), float(hi[2])
            if zt <= z_top_slab - 0.02:
                continue
            if not (zt_c - 0.03 <= zb <= zt_c + 0.025):
                continue
            cx, cy = 0.5 * float(lo[0] + hi[0]), 0.5 * float(lo[1] + hi[1])
            if _aabb_xy_overlap_frac(lo, hi, lo_c, hi_c) >= 0.35 or (
                dx <= 0.25 and dy <= 0.25 and (float(lo_c[0]) - 0.01 <= cx <= float(hi_c[0]) + 0.01)
                and (float(lo_c[1]) - 0.01 <= cy <= float(hi_c[1]) + 0.01)
            ):
                if _point_in_member_xy(cx, cy, member_boxes, pad=0.05):
                    bfs_seen.add(gi)
                    stacked_static_gids.add(gi)
                    bfs_queue.append(gi)
    shift_gids.update(stacked_static_gids)

    # Role 3: Free-joint movable objects supported on (or stacked above) the tabletop
    free_candidates: list[dict[str, Any]] = []
    for fb in cls["object_free_roots"]:
        ab = body_subtree_aabb(m, d, fb, children)
        if ab is None:
            continue
        lo, hi = ab
        free_candidates.append({
            "body_id": fb,
            "name": mj.mj_id2name(m, mj.mjtObj.mjOBJ_BODY, fb) or f"body_{fb}",
            "lo": lo,
            "hi": hi,
            "cx": 0.5 * float(lo[0] + hi[0]),
            "cy": 0.5 * float(lo[1] + hi[1]),
        })

    # Seed from tabletop + stacked static props, then BFS across stacked free objects
    support_surfaces: list[tuple[np.ndarray, np.ndarray]] = [geom_boxes[gi] for gi in sorted(shift_gids) if gi in geom_boxes]
    shift_free_roots: set[int] = set()
    changed = True
    while changed:
        changed = False
        for fc in free_candidates:
            fb = fc["body_id"]
            if fb in shift_free_roots:
                continue
            lo, hi = fc["lo"], fc["hi"]
            zb = float(lo[2])
            if not _point_in_member_xy(fc["cx"], fc["cy"], member_boxes, pad=0.06):
                continue
            if zb < z_top_slab - 0.05 or zb > z_top_slab + 0.65:
                continue
            for slo, shi in support_surfaces:
                szt = float(shi[2])
                if szt - 0.05 <= zb <= szt + 0.08:
                    if _aabb_xy_overlap_frac(lo, hi, slo, shi) >= 0.25 or (
                        float(slo[0]) - 0.04 <= fc["cx"] <= float(shi[0]) + 0.04
                        and float(slo[1]) - 0.04 <= fc["cy"] <= float(shi[1]) + 0.04
                    ):
                        shift_free_roots.add(fb)
                        support_surfaces.append((lo, hi))
                        changed = True
                        break

    # Role 4: Fixed-base robot root mounted directly on the tabletop (NEVER floating roots)
    shift_robot_roots: list[int] = []
    floating_set = set(cls["floating_robot_roots"])
    for rb in cls["robot_roots"]:
        if rb in floating_set:
            continue
        ab = body_subtree_aabb(m, d, rb, children)
        if ab is None:
            continue
        rlo, rhi = ab
        rcx, rcy = float(d.xpos[rb, 0]), float(d.xpos[rb, 1])
        rz = float(d.xpos[rb, 2])
        if _point_in_member_xy(rcx, rcy, member_boxes, pad=0.06):
            if (z_top_slab - 0.08 <= float(rlo[2]) <= z_top_slab + 0.20) or (z_top_slab - 0.08 <= rz <= z_top_slab + 0.20):
                shift_robot_roots.append(rb)

    # Promote static child bodies that hold sites/cameras when ALL their geoms are shifted
    # (and they have no unshifted child bodies), so attached sites/cameras move with the prop.
    bodies_with_site_or_cam: set[int] = set()
    for si in range(m.nsite):
        bodies_with_site_or_cam.add(int(m.site_bodyid[si]))
    for ci in range(m.ncam):
        bodies_with_site_or_cam.add(int(m.cam_bodyid[ci]))

    shift_static_bodies: list[int] = []
    site_cam_conflicts: list[str] = []
    touched_static_bodies = sorted({int(m.geom_bodyid[gi]) for gi in shift_gids if int(m.geom_bodyid[gi]) > 0})
    for bi in touched_static_bodies:
        if bi not in bodies_with_site_or_cam:
            continue
        b_gids = list(range(int(m.body_geomadr[bi]), int(m.body_geomadr[bi]) + int(m.body_geomnum[bi])))
        has_unshifted_child = any(ch not in shift_static_bodies for ch in children.get(bi, ()))
        if b_gids and all(g in shift_gids for g in b_gids) and not has_unshifted_child:
            shift_static_bodies.append(bi)
            for g in b_gids:
                shift_gids.discard(g)
        else:
            site_cam_conflicts.append(mj.mj_id2name(m, mj.mjtObj.mjOBJ_BODY, bi) or f"body_{bi}")

    return {
        "primary_gids": sorted(prim_gids),
        "attach_gids": sorted(attach_gids),
        "stacked_static_gids": sorted(stacked_static_gids),
        "shift_gids": sorted(shift_gids),
        "shift_static_bodies": sorted(shift_static_bodies),
        "site_cam_conflicts": site_cam_conflicts,
        "leg_gids": sorted(leg_gids),
        "shift_free_roots": sorted(shift_free_roots),
        "shift_robot_roots": sorted(shift_robot_roots),
        "geom_boxes": geom_boxes,
    }


def _index_xml_elements(root: ET.Element) -> tuple[dict[str, ET.Element], dict[str, ET.Element]]:
    """Map named <geom> and <body> elements under <worldbody> (recursing into <frame>, skipping direct
    children of transformed <frame> elements whose baked pose is not in `d.xmat[parent_body]`)."""
    geom_by_name: dict[str, ET.Element] = {}
    body_by_name: dict[str, ET.Element] = {}
    dup_geoms: set[str] = set()
    dup_bodies: set[str] = set()
    wb = root.find("worldbody")
    if wb is None:
        return geom_by_name, body_by_name
    _FRAME_XFORM_ATTRS = ("pos", "quat", "euler", "axisangle", "xyaxes", "zaxis")

    def _walk(el: ET.Element, in_xform_frame: bool = False) -> None:
        for ch in el:
            if ch.tag == "frame":
                has_xf = any(ch.get(a) is not None for a in _FRAME_XFORM_ATTRS)
                _walk(ch, in_xform_frame=in_xform_frame or has_xf)
            elif ch.tag == "geom":
                nm = ch.get("name")
                if nm and not in_xform_frame:
                    if nm in geom_by_name:
                        dup_geoms.add(nm)
                    else:
                        geom_by_name[nm] = ch
            elif ch.tag == "body":
                nm = ch.get("name")
                if nm and not in_xform_frame:
                    if nm in body_by_name:
                        dup_bodies.add(nm)
                    else:
                        body_by_name[nm] = ch
                # Inside a child <body>, MuJoCo's d.xmat[body] already incorporates ancestor <frame> transforms.
                _walk(ch, in_xform_frame=False)

    _walk(wb, in_xform_frame=False)
    for nm in dup_geoms:
        geom_by_name.pop(nm, None)
    for nm in dup_bodies:
        body_by_name.pop(nm, None)
    return geom_by_name, body_by_name


def _shift_element_pos(
    el: ET.Element, R_parent: np.ndarray, dz: float, compiled_local_pos: np.ndarray
) -> str:
    cur = _parse_floats(el.get("pos"))
    if cur is None:
        base = np.asarray(compiled_local_pos, dtype=np.float64).copy()
    else:
        if len(cur) != 3:
            raise ValueError(f"Expected 3-vector pos on <{el.tag} name={el.get('name')!r}>, got {cur!r}")
        base = np.array(cur, dtype=np.float64)
    delta_local = R_parent.T @ np.array([0.0, 0.0, dz], dtype=np.float64)
    val = _fmt_vec(base + delta_local, 6)
    el.set("pos", val)
    return val


def _shift_geom_fromto(
    el: ET.Element, R_parent: np.ndarray, dz: float, top_only: bool, is_cylinder: bool = False, radius: float = 0.0
) -> str:
    ft = _parse_floats(el.get("fromto"))
    if ft is None or len(ft) != 6:
        raise ValueError(f"Expected 6-vector fromto on <geom name={el.get('name')!r}>")
    p0 = np.array(ft[:3], dtype=np.float64)
    p1 = np.array(ft[3:], dtype=np.float64)
    delta_local = R_parent.T @ np.array([0.0, 0.0, dz], dtype=np.float64)
    if top_only:
        z0 = float((R_parent @ p0)[2])
        z1 = float((R_parent @ p1)[2])
        if z0 >= z1:
            hi_p, lo_p = p0.copy(), p1.copy()
            hi_is_0 = True
        else:
            hi_p, lo_p = p1.copy(), p0.copy()
            hi_is_0 = False
        orig_axis_w = R_parent @ (hi_p - lo_p)
        orig_len = float(np.linalg.norm(orig_axis_w))
        if orig_len < 1e-6:
            raise ValueError(f"Degenerate fromto leg on {el.get('name')!r}")
        sin_old = math.sqrt(max(0.0, 1.0 - (orig_axis_w[2] / orig_len) ** 2))
        hi_new = hi_p + delta_local
        lo_new = lo_p.copy()
        if is_cylinder and radius > 0.0 and sin_old > 1e-4:
            # Adjust endpoints so radius-dependent cylinder bottom/top Z stay exact when tilt changes.
            for _ in range(4):
                ax_w = R_parent @ (hi_new - lo_new)
                ln_w = float(np.linalg.norm(ax_w))
                if ln_w < 1e-6:
                    break
                sin_new = math.sqrt(max(0.0, 1.0 - (ax_w[2] / ln_w) ** 2))
                corr = radius * (sin_new - sin_old)
                lo_new = lo_p + R_parent.T @ np.array([0.0, 0.0, corr], dtype=np.float64)
                hi_new = hi_p + R_parent.T @ np.array([0.0, 0.0, dz - corr], dtype=np.float64)
        if float(np.linalg.norm(hi_new - lo_new)) < 0.04:
            raise ValueError(f"Leg fromto collapsed below 4 cm on {el.get('name')!r}")
        p0, p1 = (hi_new, lo_new) if hi_is_0 else (lo_new, hi_new)
    else:
        p0 = p0 + delta_local
        p1 = p1 + delta_local
    val = _fmt_vec(np.concatenate([p0, p1]), 6)
    el.set("fromto", val)
    return val


def apply_height_transform_xml(
    orig_xml: Path,
    m: mj.MjModel,
    d: mj.MjData,
    part: dict[str, Any],
    dz: float,
) -> tuple[bytes, dict[str, Any]]:
    """Build calibrated XML bytes from `orig_xml` and return exact audit whitelist manifest."""
    if part.get("site_cam_conflicts"):
        raise ValueError(f"Partially shifted static bodies carry sites/cameras: {part['site_cam_conflicts']}")

    tree = ET.parse(orig_xml)
    root = copy.deepcopy(tree.getroot())
    geom_by_name, body_by_name = _index_xml_elements(root)

    expected_geom_attrs: dict[str, dict[str, str]] = {}
    expected_body_attrs: dict[str, dict[str, str]] = {}
    allowed_qpos_z_indices: set[int] = set()
    shifted_geom_names: list[str] = []
    shifted_static_body_names: list[str] = []
    stretched_leg_names: list[str] = []
    shifted_free_names: list[str] = []
    shifted_robot_names: list[str] = []
    missing_targets: list[str] = []

    def _parent_R(body_id: int) -> np.ndarray:
        if body_id <= 0:
            return np.eye(3, dtype=np.float64)
        return d.xmat[body_id].reshape(3, 3).copy()

    # 1a. Shift tabletop + attachments + stacked static props (individual geoms)
    for gi in part["shift_gids"]:
        gn = mj.mj_id2name(m, mj.mjtObj.mjOBJ_GEOM, gi)
        if not gn or gn not in geom_by_name:
            missing_targets.append(f"geom:{gn or gi}")
            continue
        el = geom_by_name[gn]
        Rp = _parent_R(int(m.geom_bodyid[gi]))
        if el.get("fromto") is not None:
            new_v = _shift_geom_fromto(el, Rp, dz, top_only=False)
            expected_geom_attrs[gn] = {"fromto": new_v}
        else:
            new_v = _shift_element_pos(el, Rp, dz, m.geom_pos[gi])
            expected_geom_attrs[gn] = {"pos": new_v}
        shifted_geom_names.append(gn)

    # 1b. Shift whole static child bodies when they carry sites/cameras and all geoms move together
    for bi in part.get("shift_static_bodies", ()):
        bn = mj.mj_id2name(m, mj.mjtObj.mjOBJ_BODY, bi)
        if not bn or bn not in body_by_name:
            missing_targets.append(f"static_body:{bn or bi}")
            continue
        el = body_by_name[bn]
        Rp = _parent_R(int(m.body_parentid[bi]))
        new_v = _shift_element_pos(el, Rp, dz, m.body_pos[bi])
        expected_body_attrs[bn] = {"pos": new_v}
        shifted_static_body_names.append(bn)

    # 2. Stretch/compress vertical legs (keep bottom fixed at original Z)
    for gi in part["leg_gids"]:
        gn = mj.mj_id2name(m, mj.mjtObj.mjOBJ_GEOM, gi)
        if not gn or gn not in geom_by_name:
            missing_targets.append(f"leg:{gn or gi}")
            continue
        el = geom_by_name[gn]
        Rp = _parent_R(int(m.geom_bodyid[gi]))
        gt = int(m.geom_type[gi])
        if el.get("fromto") is not None:
            new_v = _shift_geom_fromto(
                el, Rp, dz, top_only=True,
                is_cylinder=(gt == int(mj.mjtGeom.mjGEOM_CYLINDER)),
                radius=float(m.geom_size[gi, 0]),
            )
            expected_geom_attrs[gn] = {"fromto": new_v}
        else:
            sz = _parse_floats(el.get("size"))
            if sz is None:
                raise ValueError(f"Leg geom {gn!r} lacks explicit size attribute (uses default class)")
            Rg = d.geom_xmat[gi].reshape(3, 3)
            if gt == int(mj.mjtGeom.mjGEOM_BOX):
                if len(sz) != 3:
                    raise ValueError(f"Box leg {gn!r} expected 3-vector size, got {sz!r}")
                ax = int(np.argmax(np.abs(Rg[2, :])))
                cos_v = abs(float(Rg[2, ax]))
                new_h = sz[ax] + dz / (2.0 * cos_v)
                if new_h < 0.02:
                    raise ValueError(f"Box leg {gn!r} half-height collapsed to {new_h:.4f} m")
                sz[ax] = new_h
            elif gt in (int(mj.mjtGeom.mjGEOM_CYLINDER), int(mj.mjtGeom.mjGEOM_CAPSULE)):
                if len(sz) < 2:
                    raise ValueError(f"Cyl/cap leg {gn!r} expected >=2-vector size, got {sz!r}")
                cos_v = abs(float(Rg[2, 2]))
                new_h = sz[1] + dz / (2.0 * cos_v)
                if new_h < 0.02:
                    raise ValueError(f"Cyl/cap leg {gn!r} half-height collapsed to {new_h:.4f} m")
                sz[1] = new_h
            else:
                raise ValueError(f"Unsupported leg geom type {gt} on {gn!r}")
            new_sz = _fmt_vec(sz, 6)
            el.set("size", new_sz)
            new_pos = _shift_element_pos(el, Rp, 0.5 * dz, m.geom_pos[gi])
            expected_geom_attrs[gn] = {"size": new_sz, "pos": new_pos}
        stretched_leg_names.append(gn)

    # 3. Shift supported free-joint object bodies (+ collect their qpos Z slots)
    for fb in part["shift_free_roots"]:
        bn = mj.mj_id2name(m, mj.mjtObj.mjOBJ_BODY, fb)
        if not bn or bn not in body_by_name:
            missing_targets.append(f"free_body:{bn or fb}")
            continue
        el = body_by_name[bn]
        Rp = _parent_R(int(m.body_parentid[fb]))
        new_pos = _shift_element_pos(el, Rp, dz, m.body_pos[fb])
        expected_body_attrs[bn] = {"pos": new_pos}
        shifted_free_names.append(bn)
        jadr = int(m.body_jntadr[fb])
        jnum = int(m.body_jntnum[fb])
        for ji in range(jadr, jadr + jnum):
            if int(m.jnt_type[ji]) == int(mj.mjtJoint.mjJNT_FREE):
                allowed_qpos_z_indices.add(int(m.jnt_qposadr[ji]) + 2)

    # 4. Shift fixed-base robot roots mounted directly on the tabletop
    for rb in part["shift_robot_roots"]:
        bn = mj.mj_id2name(m, mj.mjtObj.mjOBJ_BODY, rb)
        if not bn or bn not in body_by_name:
            missing_targets.append(f"robot_body:{bn or rb}")
            continue
        el = body_by_name[bn]
        Rp = _parent_R(int(m.body_parentid[rb]))
        new_pos = _shift_element_pos(el, Rp, dz, m.body_pos[rb])
        expected_body_attrs[bn] = {"pos": new_pos}
        shifted_robot_names.append(bn)

    if missing_targets:
        raise ValueError(f"Targets missing or unnamed/included in XML: {missing_targets[:8]}")

    # 5. Update every <keyframe><key qpos> Z slot for shifted free objects
    n_keys_updated = 0
    if allowed_qpos_z_indices:
        for key_el in root.findall("./keyframe/key"):
            q_raw = key_el.get("qpos")
            if not q_raw:
                continue
            vals = q_raw.split()
            if len(vals) != int(m.nq):
                raise ValueError(
                    f"Keyframe {key_el.get('name')!r} qpos length {len(vals)} != m.nq {int(m.nq)}"
                )
            for idx in sorted(allowed_qpos_z_indices):
                vals[idx] = f"{float(vals[idx]) + dz:.6f}"
            key_el.set("qpos", " ".join(vals))
            n_keys_updated += 1

    xml_bytes = ET.tostring(root, encoding="utf-8", xml_declaration=False) + b"\n"
    manifest = {
        "expected_geom_attrs": expected_geom_attrs,
        "expected_body_attrs": expected_body_attrs,
        "allowed_qpos_z_indices": allowed_qpos_z_indices,
        "shifted_geom_names": shifted_geom_names,
        "shifted_static_body_names": shifted_static_body_names,
        "stretched_leg_names": stretched_leg_names,
        "shifted_free_names": shifted_free_names,
        "shifted_robot_names": shifted_robot_names,
        "n_keys_updated": n_keys_updated,
        "expected_nq": int(m.nq),
    }
    return xml_bytes, manifest


# ---------------------------------------------------------------------------
# Strict XML whitelist audit & independent 2.0s physics verification
# ---------------------------------------------------------------------------
def verify_xml_whitelist(
    orig_xml: Path,
    cand_xml: Path,
    expected_geom_attrs: dict[str, dict[str, str]],
    expected_body_attrs: dict[str, dict[str, str]],
    allowed_qpos_z_indices: set[int],
    dz: float,
    expected_nq: int | None = None,
) -> tuple[bool, list[str]]:
    """Audit that `cand_xml` differs from `orig_xml` ONLY in exact expected geometry edits (no deletions)."""
    orig_root = ET.parse(orig_xml).getroot()
    cand_root = ET.parse(cand_xml).getroot()
    errors: list[str] = []
    seen_geom: dict[str, set[str]] = {}
    seen_body: dict[str, set[str]] = {}

    def _walk(eo: ET.Element, ec: ET.Element, path: str) -> None:
        if len(errors) >= 20:
            return
        if eo.tag != ec.tag:
            errors.append(f"{path}: tag changed {eo.tag} -> {ec.tag}")
            return
        if (eo.text or "").strip() != (ec.text or "").strip():
            errors.append(f"{path}: text changed")
            return
        if (eo.tail or "").strip() != (ec.tail or "").strip():
            errors.append(f"{path}: tail changed")
            return

        nm = eo.get("name")
        if eo.tag == "geom" and nm in expected_geom_attrs:
            for ek, ev in expected_geom_attrs[nm].items():
                if ec.attrib.get(ek) != ev:
                    errors.append(f"{path}@{ek}: expected {ev!r}, got {ec.attrib.get(ek)!r}")
                else:
                    seen_geom.setdefault(nm, set()).add(ek)
        if eo.tag == "body" and nm in expected_body_attrs:
            for ek, ev in expected_body_attrs[nm].items():
                if ec.attrib.get(ek) != ev:
                    errors.append(f"{path}@{ek}: expected {ev!r}, got {ec.attrib.get(ek)!r}")
                else:
                    seen_body.setdefault(nm, set()).add(ek)

        for k in sorted(set(eo.attrib) | set(ec.attrib)):
            vo, vc = eo.attrib.get(k), ec.attrib.get(k)
            if vo == vc:
                continue
            ok = False
            if vc is not None and eo.tag == "geom" and nm in expected_geom_attrs and expected_geom_attrs[nm].get(k) == vc:
                if k in ("size", "fromto") and vo is None:
                    ok = False
                else:
                    ok = True
            elif vc is not None and eo.tag == "body" and nm in expected_body_attrs and expected_body_attrs[nm].get(k) == vc:
                ok = True
            elif eo.tag == "key" and k == "qpos" and vo is not None and vc is not None:
                to, tc = vo.split(), vc.split()
                if len(to) == len(tc) and (expected_nq is None or len(to) == expected_nq):
                    changed_idx: set[int] = set()
                    bad = False
                    for idx, (a, b) in enumerate(zip(to, tc)):
                        if a == b:
                            continue
                        changed_idx.add(idx)
                        if idx not in allowed_qpos_z_indices:
                            errors.append(f"{path}@qpos[{idx}]: disallowed index edit {a} -> {b}")
                            bad = True
                            break
                        if abs((float(b) - float(a)) - dz) > 2e-4:
                            errors.append(f"{path}@qpos[{idx}]: wrong shift {a} -> {b} (exp {dz:+.6f})")
                            bad = True
                            break
                    if not bad:
                        if abs(dz) >= 1e-4 and changed_idx != allowed_qpos_z_indices:
                            missing = sorted(allowed_qpos_z_indices - changed_idx)
                            errors.append(f"{path}@qpos: required slots unchanged {missing[:6]}")
                        else:
                            ok = True
            if not ok and len(errors) < 20:
                errors.append(f"{path}@{k}: disallowed edit {vo!r} -> {vc!r}")

        # Also catch keys where entire qpos stayed identical despite required shifts
        if eo.tag == "key" and abs(dz) >= 1e-4 and allowed_qpos_z_indices:
            if eo.attrib.get("qpos") is not None and eo.attrib.get("qpos") == ec.attrib.get("qpos"):
                errors.append(f"{path}@qpos: completely unchanged despite required shifts")

        co, cc = list(eo), list(ec)
        if len(co) != len(cc):
            errors.append(f"{path}: child count changed {len(co)} -> {len(cc)}")
            return
        for i, (a, b) in enumerate(zip(co, cc)):
            _walk(a, b, f"{path}/{a.tag}[{i}]")

    _walk(orig_root, cand_root, "/mujoco")
    for gn, attrs in expected_geom_attrs.items():
        if seen_geom.get(gn) != set(attrs.keys()):
            errors.append(f"geom:{gn}: missing expected attr verification {sorted(attrs.keys())}")
    for bn, attrs in expected_body_attrs.items():
        if seen_body.get(bn) != set(attrs.keys()):
            errors.append(f"body:{bn}: missing expected attr verification {sorted(attrs.keys())}")
    return (len(errors) == 0), errors


def _measure_settle(
    scene_xml: Path,
    keyframe: str | None,
    seconds: float,
    track_free_names: list[str],
    primary_geom_names: list[str],
    leg_geom_names: list[str],
    shifted_geom_names: list[str] | None = None,
    shifted_body_names: list[str] | None = None,
) -> dict[str, Any]:
    m = mj.MjModel.from_xml_path(str(scene_xml))
    d = mj.MjData(m)
    reset_to_keyframe(m, d, keyframe)
    cls = classify_scene_bodies(m)
    robot_gids = {gi for gi in range(m.ngeom) if int(m.geom_bodyid[gi]) in cls["robot_bodies"]}

    # Record t=0 tabletop & leg world Z bounds
    prim_zmax = []
    for gn in primary_geom_names:
        gid = mj.mj_name2id(m, mj.mjtObj.mjOBJ_GEOM, gn)
        if gid >= 0:
            _, hi = geom_world_aabb(m, d, gid)
            prim_zmax.append(float(hi[2]))
    leg_bounds: dict[str, list[float]] = {}
    for gn in leg_geom_names:
        gid = mj.mj_name2id(m, mj.mjtObj.mjOBJ_GEOM, gn)
        if gid >= 0:
            lo, hi = geom_world_aabb(m, d, gid)
            leg_bounds[gn] = [float(lo[2]), float(hi[2])]

    shifted_geom_z: dict[str, float] = {}
    for gn in (shifted_geom_names or ()):
        gid = mj.mj_name2id(m, mj.mjtObj.mjOBJ_GEOM, gn)
        if gid >= 0:
            shifted_geom_z[gn] = float(d.geom_xpos[gid, 2])
    shifted_body_z: dict[str, float] = {}
    for bn in (shifted_body_names or ()):
        bid = mj.mj_name2id(m, mj.mjtObj.mjOBJ_BODY, bn)
        if bid >= 0:
            shifted_body_z[bn] = float(d.xpos[bid, 2])

    # Record t=0 poses of tracked free bodies
    track_bids: list[tuple[str, int, np.ndarray, np.ndarray]] = []
    for bn in track_free_names:
        bid = mj.mj_name2id(m, mj.mjtObj.mjOBJ_BODY, bn)
        if bid >= 0:
            track_bids.append((bn, bid, d.xpos[bid].copy(), d.xquat[bid].copy()))

    steps = max(1, int(round(seconds / float(m.opt.timestep))))
    max_pen_all = 0.0
    max_pen_non_rself = 0.0
    worst_pair = ""
    for _ in range(steps):
        mj.mj_step(m, d)
        if not (np.all(np.isfinite(d.qpos)) and np.all(np.isfinite(d.qvel))):
            return {"ok": False, "reason": "nan"}
        for ci in range(d.ncon):
            con = d.contact[ci]
            dist = float(con.dist)
            if dist < -max_pen_all:
                max_pen_all = -dist
                g1 = mj.mj_id2name(m, mj.mjtObj.mjOBJ_GEOM, int(con.geom1)) or str(int(con.geom1))
                g2 = mj.mj_id2name(m, mj.mjtObj.mjOBJ_GEOM, int(con.geom2)) or str(int(con.geom2))
                worst_pair = f"{g1}<->{g2}"
            if not (int(con.geom1) in robot_gids and int(con.geom2) in robot_gids):
                if dist < -max_pen_non_rself:
                    max_pen_non_rself = -dist

    max_drift_mm = 0.0
    max_tilt_deg = 0.0
    worst_obj = ""
    for bn, bid, p0, q0 in track_bids:
        drift = float(np.linalg.norm(d.xpos[bid] - p0)) * 1000.0
        tilt = _quat_angle_deg(q0, d.xquat[bid])
        if drift > max_drift_mm:
            max_drift_mm = drift
            worst_obj = bn
        if tilt > max_tilt_deg:
            max_tilt_deg = tilt

    return {
        "ok": True,
        "steps": steps,
        "max_pen_all_mm": round(max_pen_all * 1000.0, 3),
        "max_pen_non_rself_mm": round(max_pen_non_rself * 1000.0, 3),
        "worst_contact": worst_pair,
        "max_obj_drift_mm": round(max_drift_mm, 3),
        "max_obj_tilt_deg": round(max_tilt_deg, 2),
        "worst_obj": worst_obj,
        "prim_zmax": max(prim_zmax) if prim_zmax else None,
        "leg_bounds": leg_bounds,
        "shifted_geom_z": shifted_geom_z,
        "shifted_body_z": shifted_body_z,
    }


# ---------------------------------------------------------------------------
# End-to-end single-scene calibration pipeline
# ---------------------------------------------------------------------------
def calibrate_scene(
    name: str,
    scene_xml: Path,
    out_dir: Path,
    video: Path | None = None,
    keyframe: str | None = None,
    depth_npy: Path | None = None,
    robot_mask_png: Path | None = None,
    mode: str = "metric_depth_cad",
    min_delta_z: float = 0.04,
    max_delta_z: float = 0.22,
    min_confidence: float = 0.60,
    respect_hand_clearance: bool = True,
    override_delta_z: float | None = None,
    settle_seconds: float = 2.0,
    max_pen_mm: float = 5.0,
    render_compare: bool = True,
    render_max_dim: int = 384,
) -> dict[str, Any]:
    os.environ["MUJOCO_GL"] = "osmesa"
    os.environ["PYOPENGL_PLATFORM"] = "osmesa"
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    cv2.setNumThreads(1)

    t0 = time.monotonic()
    out_dir_raw = Path(out_dir)
    scene_xml = Path(scene_xml).resolve()
    if not scene_xml.is_file():
        return {"name": name, "status": "error", "error": f"missing_xml:{scene_xml}"}
    forbidden: set[Path] = {scene_xml.parent}
    if video is not None:
        forbidden.add(Path(video).resolve(strict=False).parent)
    try:
        out_dir = _validate_safe_output_dir(out_dir_raw, forbidden, "out_dir")
    except ValueError as exc:
        tag = "symlink_out_dir_refused" if out_dir_raw.is_symlink() else "out_dir_equals_source_dir_refused"
        return {"name": name, "status": "error", "error": f"{tag}:{exc}"}

    cand_xml = out_dir / "calibrated_scene.xml"
    tmp_xml: Path | None = None
    try:
        m = mj.MjModel.from_xml_path(str(scene_xml))
        d = mj.MjData(m)
        kf_used = reset_to_keyframe(m, d, keyframe)
        cls = classify_scene_bodies(m)
        floor_z = detect_floor_z(m, d, cls["static_bodies"])
        robot_cad = measure_robot_cad(m, d, cls, floor_z)
        cid, main_cam_name = _select_main_cam(m)
        side_cam_name = _select_side_cam(m, main_cam_name)

        real_bgr = None
        if video is not None and Path(video).is_file():
            cap = cv2.VideoCapture(str(video))
            ok_v, fr = cap.read()
            cap.release()
            if ok_v and fr is not None:
                real_bgr = fr

        if real_bgr is not None:
            sc = min(1.0, float(render_max_dim) / float(max(real_bgr.shape[1], real_bgr.shape[0])))
            rw = max(64, int(round(real_bgr.shape[1] * sc)) // 2 * 2)
            rh = max(64, int(round(real_bgr.shape[0] * sc)) // 2 * 2)
        else:
            rw, rh = 320, 240

        seg_gids = seg_types = depth_sim = None
        cam_z = None
        if cid >= 0:
            cam_pos = d.cam_xpos[cid].copy()
            cam_R = d.cam_xmat[cid].reshape(3, 3).copy()
            cam_fovy = float(m.cam_fovy[cid])
            cam_z = float(cam_pos[2])
            m_fast = mj.MjModel.from_xml_path(str(scene_xml))
            d_fast = mj.MjData(m_fast)
            reset_to_keyframe(m_fast, d_fast, keyframe)
            m_fast.vis.quality.shadowsize = 0
            m_fast.vis.quality.offsamples = 0
            m_fast.vis.global_.offwidth = max(int(m_fast.vis.global_.offwidth), rw)
            m_fast.vis.global_.offheight = max(int(m_fast.vis.global_.offheight), rh)
            with mj.Renderer(m_fast, height=rh, width=rw) as r:
                r.enable_segmentation_rendering()
                r.update_scene(d_fast, camera=main_cam_name)
                seg = r.render().copy()
                r.disable_segmentation_rendering()
                seg_gids, seg_types = seg[:, :, 0], seg[:, :, 1]

                r.enable_depth_rendering()
                r.update_scene(d_fast, camera=main_cam_name)
                depth_sim = r.render().copy().astype(np.float64)
                r.disable_depth_rendering()

        support = detect_primary_support(m, d, cls, floor_z, seg_gids=seg_gids)
        robot_gids = {gi for gi in range(m.ngeom) if int(m.geom_bodyid[gi]) in cls["robot_bodies"]}
        floor_gids = {
            gi for gi in range(m.ngeom)
            if int(m.geom_bodyid[gi]) in cls["static_bodies"]
            and int(m.geom_type[gi]) == int(mj.mjtGeom.mjGEOM_PLANE)
            and abs(float(d.geom_xmat[gi].reshape(3, 3)[2, 2])) > 0.98
        }
        if not floor_gids:
            for gi in range(m.ngeom):
                if int(m.geom_bodyid[gi]) in cls["static_bodies"] and int(m.geom_type[gi]) == int(mj.mjtGeom.mjGEOM_BOX):
                    lo_f, hi_f = geom_world_aabb(m, d, gi)
                    if float((hi_f[0] - lo_f[0]) * (hi_f[1] - lo_f[1])) >= 6.0 and abs(float(hi_f[2]) - floor_z) <= 0.03:
                        floor_gids.add(gi)

        metric_est: dict[str, Any] = {"ok": False, "reason": "no_depth_map"}
        if depth_npy is not None and Path(depth_npy).is_file() and seg_gids is not None and cid >= 0:
            da2 = np.load(str(depth_npy))
            rmask = cv2.imread(str(robot_mask_png), cv2.IMREAD_GRAYSCALE) if (robot_mask_png and Path(robot_mask_png).is_file()) else None
            metric_est = estimate_metric_table_height(
                da2, depth_sim, seg_gids, seg_types, rmask, support, robot_cad,
                robot_gids, floor_gids, floor_z, cam_pos, cam_R, cam_fovy,
            )

        decision = compute_recommended_delta_z(
            support=support,
            robot_cad=robot_cad,
            metric_est=metric_est,
            floor_z=floor_z,
            cam_z=cam_z,
            mode=mode,
            min_delta_z=min_delta_z,
            max_delta_z=max_delta_z,
            min_confidence=min_confidence,
            respect_hand_clearance=respect_hand_clearance,
            override_delta_z=override_delta_z,
        )

        orig_table_z = float(support["table_z"]) if support.get("found") else None
        base_report: dict[str, Any] = {
            "name": name,
            "mode": mode,
            "scene_xml": str(scene_xml),
            "scene_sha256": sha256_file(scene_xml),
            "keyframe_used": kf_used,
            "family": robot_cad.get("family"),
            "floor_z": round(floor_z, 4),
            "orig_table_z": round(orig_table_z, 4) if orig_table_z is not None else None,
            "pelvis_z": robot_cad.get("pelvis_z"),
            "hand_min_z": robot_cad.get("hand_min_z"),
            "cam_z": round(cam_z, 4) if cam_z is not None else None,
            "main_cam": main_cam_name,
            "side_cam": side_cam_name,
            "est_da2_affine_z": metric_est.get("est_da2_affine_z") if metric_est.get("ok") else None,
            "est_cad_cam_z": metric_est.get("est_cad_cam_z") if metric_est.get("ok") else None,
            "cad_work_z_diag": metric_est.get("cad_work_z_diag") if metric_est.get("ok") else None,
            "decision": decision,
        }

        if not decision.get("trigger"):
            base_report["status"] = "skipped"
            base_report["elapsed_s"] = round(time.monotonic() - t0, 2)
            return base_report

        dz = float(decision["delta_z_m"])
        part = partition_table_geometry(m, d, cls, support, floor_z)
        prim_names = [mj.mj_id2name(m, mj.mjtObj.mjOBJ_GEOM, gi) or f"g{gi}" for gi in part["primary_gids"]]

        try:
            xml_bytes, xman = apply_height_transform_xml(scene_xml, m, d, part, dz)
        except Exception as exc:
            base_report["status"] = "skipped_transform_error"
            base_report["error"] = f"{type(exc).__name__}: {exc}"
            base_report["elapsed_s"] = round(time.monotonic() - t0, 2)
            return base_report

        _stage_out_dir_links(scene_xml, out_dir, reserved_names={cand_xml.name, "compare.jpg", "result.json"})
        fd_tmp, tmp_name = tempfile.mkstemp(dir=str(out_dir), prefix=".calibrated_scene.", suffix=".tmp.xml")
        os.close(fd_tmp)
        tmp_xml = Path(tmp_name)
        _atomic_write_bytes(tmp_xml, xml_bytes)

        # Gate 1: Strict XML whitelist audit (verifies exact expected edits against staged temp file)
        wl_ok, wl_errors = verify_xml_whitelist(
            scene_xml,
            tmp_xml,
            xman["expected_geom_attrs"],
            xman["expected_body_attrs"],
            xman["allowed_qpos_z_indices"],
            dz,
            expected_nq=xman["expected_nq"],
        )

        # Gate 2: Independent reload geometry + 2.0s gravity-settling comparison
        all_shifted_bodies = (
            xman["shifted_static_body_names"]
            + xman["shifted_free_names"]
            + xman["shifted_robot_names"]
        )
        settle_before = _measure_settle(
            scene_xml, keyframe, settle_seconds, xman["shifted_free_names"], prim_names,
            xman["stretched_leg_names"], xman["shifted_geom_names"], all_shifted_bodies,
        )
        settle_after = _measure_settle(
            tmp_xml, keyframe, settle_seconds, xman["shifted_free_names"], prim_names,
            xman["stretched_leg_names"], xman["shifted_geom_names"], all_shifted_bodies,
        )

        geom_errors: list[str] = []
        max_leg_bot_err_mm = 0.0
        max_leg_top_err_mm = 0.0
        table_z_err_mm = None
        if settle_before.get("ok") and settle_after.get("ok"):
            zb_p = settle_before["prim_zmax"]
            za_p = settle_after["prim_zmax"]
            if zb_p is not None and za_p is not None:
                table_z_err_mm = round(abs((za_p - zb_p) - dz) * 1000.0, 3)
                if table_z_err_mm > 2.0:
                    geom_errors.append(f"table_z_shift_err={table_z_err_mm}mm")
            for ln in xman["stretched_leg_names"]:
                if ln in settle_before["leg_bounds"] and ln in settle_after["leg_bounds"]:
                    b0, t0_l = settle_before["leg_bounds"][ln]
                    b1, t1_l = settle_after["leg_bounds"][ln]
                    be = abs(b1 - b0) * 1000.0
                    te = abs((t1_l - t0_l) - dz) * 1000.0
                    max_leg_bot_err_mm = max(max_leg_bot_err_mm, be)
                    max_leg_top_err_mm = max(max_leg_top_err_mm, te)
                    if be > 2.0:
                        geom_errors.append(f"leg_bot_err({ln})={be:.2f}mm")
                    if te > 2.0:
                        geom_errors.append(f"leg_top_err({ln})={te:.2f}mm")
            max_shift_err_mm = 0.0
            for gn, z0_g in settle_before["shifted_geom_z"].items():
                z1_g = settle_after["shifted_geom_z"].get(gn)
                if z1_g is None:
                    geom_errors.append(f"shifted_geom_missing({gn})")
                else:
                    se = abs((z1_g - z0_g) - dz) * 1000.0
                    max_shift_err_mm = max(max_shift_err_mm, se)
                    if se > 2.0 and len(geom_errors) < 12:
                        geom_errors.append(f"geom_shift_err({gn})={se:.2f}mm")
            for bn, z0_b in settle_before["shifted_body_z"].items():
                z1_b = settle_after["shifted_body_z"].get(bn)
                if z1_b is None:
                    geom_errors.append(f"shifted_body_missing({bn})")
                else:
                    se = abs((z1_b - z0_b) - dz) * 1000.0
                    max_shift_err_mm = max(max_shift_err_mm, se)
                    if se > 2.0 and len(geom_errors) < 12:
                        geom_errors.append(f"body_shift_err({bn})={se:.2f}mm")
        else:
            geom_errors.append("settle_failed_nan")
            max_shift_err_mm = None

        phys_errors: list[str] = []
        if not settle_after.get("ok"):
            phys_errors.append(f"after_nan:{settle_after.get('reason')}")
        else:
            pa = float(settle_after["max_pen_all_mm"])
            pb = float(settle_before.get("max_pen_all_mm", 0.0)) if settle_before.get("ok") else 0.0
            if pa > max_pen_mm:
                phys_errors.append(f"max_pen_all={pa:.3f}mm>{max_pen_mm:.1f}mm(before={pb:.3f}mm,{settle_after['worst_contact']})")
            da = float(settle_after["max_obj_drift_mm"])
            db = float(settle_before.get("max_obj_drift_mm", 0.0)) if settle_before.get("ok") else 0.0
            drift_lim = max(15.0, db + 5.0)
            if da > drift_lim:
                phys_errors.append(f"obj_drift={da:.2f}mm>{drift_lim:.2f}mm(before={db:.2f}mm,{settle_after['worst_obj']})")
            ta = float(settle_after["max_obj_tilt_deg"])
            tb = float(settle_before.get("max_obj_tilt_deg", 0.0)) if settle_before.get("ok") else 0.0
            tilt_lim = max(15.0, tb + 5.0)
            if ta > tilt_lim:
                phys_errors.append(f"obj_tilt={ta:.2f}deg>{tilt_lim:.2f}deg(before={tb:.2f}deg)")

        # Visual metrics & before/after comparison sheet (rendered before any rollback so failures are diagnosable)
        vis_before = vis_after = None
        compare_path = None
        if render_compare:
            cw, ch = 384, 288
            if real_bgr is not None:
                sc = min(1.0, 384.0 / float(max(real_bgr.shape[1], real_bgr.shape[0])))
                cw = max(128, int(round(real_bgr.shape[1] * sc)) // 2 * 2)
                ch = max(96, int(round(real_bgr.shape[0] * sc)) // 2 * 2)
            bbox = support["bbox"]
            lookat = [0.5 * (bbox[0] + bbox[3]), 0.5 * (bbox[1] + bbox[4]), 0.5 * (floor_z + float(support["table_z"]))]
            mb = _render_view(scene_xml, keyframe, main_cam_name, cw, ch, lookat)
            ma = _render_view(tmp_xml, keyframe, main_cam_name, cw, ch, lookat)
            sb = _render_view(scene_xml, keyframe, side_cam_name, cw, ch, lookat)
            sa = _render_view(tmp_xml, keyframe, side_cam_name, cw, ch, lookat)
            if real_bgr is not None:
                vis_before = _compute_visual_metrics(real_bgr, mb)
                vis_after = _compute_visual_metrics(real_bgr, ma)
                rr = cv2.resize(real_bgr, (cw, ch), interpolation=cv2.INTER_AREA)
                row1 = np.hstack([
                    _label_tile(rr, f"{name} | Real t=0"),
                    _label_tile(mb, f"Before tz={orig_table_z:.3f}m"),
                    _label_tile(ma, f"After tz={orig_table_z + dz:.3f}m ({dz:+.3f})"),
                ])
                blank = np.full_like(rr, 28)
                cv2.putText(blank, f"Mode: {mode}", (14, 52), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (220, 220, 220), 1, cv2.LINE_AA)
                cv2.putText(blank, f"Src: {decision['source']}", (14, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (190, 220, 255), 1, cv2.LINE_AA)
                cv2.putText(blank, f"dz={dz:+.3f}m (raw {decision['delta_z_raw_m']:+.3f})", (14, 108), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (180, 255, 180), 1, cv2.LINE_AA)
                if settle_after.get("ok"):
                    cv2.putText(blank, f"Pen2s: {settle_before.get('max_pen_all_mm')} -> {settle_after['max_pen_all_mm']} mm", (14, 136), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (230, 230, 230), 1, cv2.LINE_AA)
                    cv2.putText(blank, f"LegBotErr: {max_leg_bot_err_mm:.2f} mm", (14, 162), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (230, 230, 230), 1, cv2.LINE_AA)
                cv2.putText(blank, f"SSIM {vis_before['ssim']:.3f}->{vis_after['ssim']:.3f} EF1 {vis_before['edge_f1']:.3f}->{vis_after['edge_f1']:.3f}", (14, 192), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (240, 220, 170), 1, cv2.LINE_AA)
                cv2.putText(blank, f"Lab {vis_before['delta_e']:.1f}->{vis_after['delta_e']:.1f}", (14, 218), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (240, 220, 170), 1, cv2.LINE_AA)
                row2 = np.hstack([
                    blank,
                    _label_tile(sb, f"Before {side_cam_name or 'free_side'}"),
                    _label_tile(sa, f"After {side_cam_name or 'free_side'}"),
                ])
                grid = np.vstack([row1, row2])
            else:
                grid = np.vstack([
                    np.hstack([_label_tile(mb, f"Before main tz={orig_table_z:.3f}"), _label_tile(ma, f"After main tz={orig_table_z + dz:.3f}")]),
                    np.hstack([_label_tile(sb, f"Before {side_cam_name or 'free_side'}"), _label_tile(sa, f"After {side_cam_name or 'free_side'}")]),
                ])
            compare_path = out_dir / "compare.jpg"
            ok_enc, buf = cv2.imencode(".jpg", grid, [cv2.IMWRITE_JPEG_QUALITY, 92])
            if ok_enc:
                _atomic_write_bytes(compare_path, buf.tobytes())
            else:
                compare_path = None

        accepted = wl_ok and (len(geom_errors) == 0) and (len(phys_errors) == 0)
        cand_sha = None
        if accepted:
            if cand_xml.is_symlink():
                cand_xml.unlink()
            os.replace(tmp_xml, cand_xml)
            tmp_xml = None
            cand_sha = sha256_file(cand_xml)

        # Strip per-leg dicts from summary payload to keep JSON concise
        def _compact_settle(sr: dict[str, Any]) -> dict[str, Any]:
            return {k: v for k, v in sr.items() if k not in ("leg_bounds", "shifted_geom_z", "shifted_body_z")}

        base_report.update({
            "status": "accepted" if accepted else "rolled_back",
            "new_table_z": round((orig_table_z or 0.0) + dz, 4),
            "calibrated_xml": str(cand_xml) if accepted else None,
            "calibrated_sha256": cand_sha,
            "compare_image": str(compare_path) if compare_path else None,
            "edits": {
                "n_shifted_geoms": len(xman["shifted_geom_names"]),
                "n_stretched_legs": len(xman["stretched_leg_names"]),
                "n_shifted_free_objects": len(xman["shifted_free_names"]),
                "n_shifted_robot_roots": len(xman["shifted_robot_names"]),
                "n_keys_updated": xman["n_keys_updated"],
                "shifted_geom_names": xman["shifted_geom_names"],
                "shifted_static_body_names": xman["shifted_static_body_names"],
                "stretched_leg_names": xman["stretched_leg_names"],
                "shifted_free_names": xman["shifted_free_names"],
                "shifted_robot_names": xman["shifted_robot_names"],
            },
            "gates": {
                "xml_whitelist_ok": wl_ok,
                "xml_whitelist_errors": wl_errors,
                "table_z_err_mm": table_z_err_mm,
                "max_leg_bot_err_mm": round(max_leg_bot_err_mm, 3),
                "max_leg_top_err_mm": round(max_leg_top_err_mm, 3),
                "max_shift_err_mm": round(max_shift_err_mm, 3) if max_shift_err_mm is not None else None,
                "geom_errors": geom_errors,
                "phys_errors": phys_errors,
            },
            "settle_before": _compact_settle(settle_before),
            "settle_after": _compact_settle(settle_after),
            "visual_before": vis_before,
            "visual_after": vis_after,
            "elapsed_s": round(time.monotonic() - t0, 2),
        })
        return base_report
    except Exception as exc:
        import traceback
        return {
            "name": name,
            "status": "error",
            "error": f"{type(exc).__name__}: {exc}",
            "tb": traceback.format_exc(),
            "elapsed_s": round(time.monotonic() - t0, 2),
        }
    finally:
        if tmp_xml is not None:
            try:
                tmp_xml.unlink(missing_ok=True)
            except OSError:
                pass


def _video_cache_stem(video_path: str | None) -> str | None:
    if not video_path or not Path(video_path).is_file():
        return None
    import hashlib
    vp = Path(video_path).resolve()
    return hashlib.sha256(str(vp).encode("utf-8")).hexdigest()[:12] + "_" + vp.stem


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--scene-xml", type=Path, default=None, help="Single scene XML (read-only input).")
    ap.add_argument("--out-dir", type=Path, required=True, help="Output directory (must differ from input scene dir).")
    ap.add_argument("--name", default="scene")
    ap.add_argument("--video", type=Path, default=None)
    ap.add_argument("--keyframe", default=None)
    ap.add_argument("--depth-npy", type=Path, default=None)
    ap.add_argument("--robot-mask-png", type=Path, default=None)
    ap.add_argument("--manifest", type=Path, default=None, help="Batch manifest JSON (same format as audit_table_heights).")
    ap.add_argument("--scenes", default=None, help="Optional comma-separated subset of manifest scene names.")
    ap.add_argument("--depth-dir", type=Path, default=None, help="Cached DA2 .npy dir from audit_table_heights.")
    ap.add_argument("--robot-mask-dir", type=Path, default=None, help="Cached SAM3 robot mask .png dir.")
    ap.add_argument("--mode", choices=("metric_depth_cad", "metric_plus_ergonomic"), default="metric_depth_cad")
    ap.add_argument("--min-delta-z", type=float, default=0.04)
    ap.add_argument("--max-delta-z", type=float, default=0.22)
    ap.add_argument("--min-confidence", type=float, default=0.60)
    ap.add_argument("--no-hand-clearance-cap", action="store_true")
    ap.add_argument("--override-delta-z", type=float, default=None)
    ap.add_argument("--settle-seconds", type=float, default=2.0)
    ap.add_argument("--max-pen-mm", type=float, default=5.0)
    ap.add_argument("--no-render-compare", action="store_true")
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    respect_hcl = not args.no_hand_clearance_cap
    render_cmp = not args.no_render_compare

    if args.manifest is not None:
        rows = json.loads(args.manifest.read_text(encoding="utf-8"))
        if args.scenes:
            wanted = {s.strip() for s in args.scenes.split(",") if s.strip()}
            rows = [r for r in rows if r["name"] in wanted]
        forbidden_dirs: set[Path] = set()
        for r in rows:
            if r.get("scene_xml"):
                forbidden_dirs.add(Path(r["scene_xml"]).resolve(strict=False).parent)
            if r.get("video"):
                forbidden_dirs.add(Path(r["video"]).resolve(strict=False).parent)
        out_root = _validate_safe_output_dir(args.out_dir, forbidden_dirs, "--out-dir")
        seen_names: set[str] = set()
        scene_out_dirs: list[Path] = []
        for r in rows:
            nm = r.get("name")
            if not isinstance(nm, str) or nm in ("", ".", "..") or "/" in nm or "\\" in nm or Path(nm).name != nm:
                raise ValueError(f"Unsafe manifest scene name (must be a single safe path segment): {nm!r}")
            if nm in seen_names:
                raise ValueError(f"Duplicate manifest scene name: {nm!r}")
            seen_names.add(nm)
            sub_raw = out_root / nm
            sub_res = _validate_safe_output_dir(sub_raw, forbidden_dirs, f"out_dir[{nm}]")
            if sub_res.parent != out_root:
                raise ValueError(f"Scene output dir escapes --out-dir: {sub_res}")
            scene_out_dirs.append(sub_res)
        out_root.mkdir(parents=True, exist_ok=True)
        jobs = []
        for r, sub_dir in zip(rows, scene_out_dirs):
            stem = _video_cache_stem(r.get("video"))
            dn = (args.depth_dir / f"{stem}.npy") if (args.depth_dir and stem) else None
            mn = (args.robot_mask_dir / f"{stem}.png") if (args.robot_mask_dir and stem) else None
            jobs.append((
                r["name"],
                Path(r["scene_xml"]),
                sub_dir,
                Path(r["video"]) if r.get("video") else None,
                r.get("keyframe"),
                dn if (dn and dn.is_file()) else None,
                mn if (mn and mn.is_file()) else None,
                args.mode,
                args.min_delta_z,
                args.max_delta_z,
                args.min_confidence,
                respect_hcl,
                args.override_delta_z,
                args.settle_seconds,
                args.max_pen_mm,
                render_cmp,
            ))
        results: list[dict[str, Any]] = []
        with concurrent.futures.ProcessPoolExecutor(max_workers=max(1, args.workers)) as pool:
            futs = [pool.submit(calibrate_scene, *jb) for jb in jobs]
            for fut in futs:
                res = fut.result()
                results.append(res)
                dec = res.get("decision") or {}
                print(
                    f"[{res['status']:11s}] {res['name']:22s} tz={res.get('orig_table_z')} "
                    f"dz={dec.get('delta_z_m', 0.0):+.3f} src={dec.get('source','-')} "
                    f"reason={dec.get('reason', res.get('error','-'))}",
                    flush=True,
                )
        out_json = out_root / f"calib_results_{args.mode}.json"
        _atomic_write_bytes(out_json, (json.dumps(results, indent=2, ensure_ascii=False) + "\n").encode("utf-8"))
        print(f"CALIB_DONE ({len(results)} scenes, mode={args.mode}) -> {out_json}", flush=True)
    else:
        assert args.scene_xml is not None, "--scene-xml or --manifest is required"
        forbidden_dirs = {args.scene_xml.resolve(strict=False).parent}
        if args.video is not None:
            forbidden_dirs.add(args.video.resolve(strict=False).parent)
        safe_out = _validate_safe_output_dir(args.out_dir, forbidden_dirs, "--out-dir")
        res = calibrate_scene(
            name=args.name,
            scene_xml=args.scene_xml,
            out_dir=safe_out,
            video=args.video,
            keyframe=args.keyframe,
            depth_npy=args.depth_npy,
            robot_mask_png=args.robot_mask_png,
            mode=args.mode,
            min_delta_z=args.min_delta_z,
            max_delta_z=args.max_delta_z,
            min_confidence=args.min_confidence,
            respect_hand_clearance=respect_hcl,
            override_delta_z=args.override_delta_z,
            settle_seconds=args.settle_seconds,
            max_pen_mm=args.max_pen_mm,
            render_compare=render_cmp,
        )
        out_json = safe_out / "result.json"
        safe_out.mkdir(parents=True, exist_ok=True)
        _atomic_write_bytes(out_json, (json.dumps(res, indent=2, ensure_ascii=False) + "\n").encode("utf-8"))
        print(json.dumps(res, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
