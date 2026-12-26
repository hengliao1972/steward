"""Post-hoc 5-dimension fine-grained diagnostic probe (inspired by e^2RUA, arXiv:2612.10501).

STRICT BOUNDARY:
- Purely post-hoc offline referee reading `verify_report.json` and optional `vision_spec.json`.
  NEVER feeds ground truth to any controller.
- Fail-closed on NaN/non-finite numbers and missing critical fields (`PASS` / `FAIL` / `UNKNOWN`).
- Outputs 5 fine-grained diagnostic probes:
  1. `p_2d_to_3d_mm` (`p_2d_to_3d_ok`): XY offset between visual `source_xyz` and matched body `init_xyz` (< 20 mm).
  2. `p_penetration_ok`: finite `max_penetration_mm <= 5.0` and `nan_detected == False`.
  3. `p_balance_ok`: bipedal pelvis drop (`<= 30 mm` when present) and `balance_pass == True`.
  4. `p_move_direction_ok`: evaluated task check, net displacement, cosine, and lifted-vs-tipped check.
  5. `p_release_detachment_ok`: post-release detachment for rigid `free_bodies` and deformable `<flexcomp>`
     `flex_objects` (checks both COM `final_z` and optional `final_max_vertex_z` against `table_z + obj_h + 25 mm`).
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import numpy as np


def _load_json(path: Path | None) -> dict[str, Any]:
    if path is None or not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def _finite_float(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def _select_primary_vision_object(vision_spec: dict[str, Any]) -> dict[str, Any]:
    objs = list(vision_spec.get("objects") or [])
    if not objs:
        return {}
    return max(
        objs,
        key=lambda o: float(
            np.linalg.norm(
                np.asarray(o.get("destination_xyz", [0.0, 0.0, 0.0]), dtype=np.float64)[:2]
                - np.asarray(o.get("source_xyz", [0.0, 0.0, 0.0]), dtype=np.float64)[:2]
            )
        ),
    )


def probe_verify_report(
    verify_report: dict[str, Any],
    vision_spec: dict[str, Any] | None = None,
    *,
    pen_limit_mm: float = 5.0,
    align_limit_mm: float = 20.0,
    pelvis_drop_limit_mm: float = 30.0,
    detach_margin_mm: float = 25.0,
    require_vision: bool = False,
) -> dict[str, Any]:
    """Compute the fail-closed 5-dimension e2RUA post-hoc diagnostic probe."""
    vis = vision_spec or {}
    vobj = _select_primary_vision_object(vis)
    tc = dict(verify_report.get("task_check") or {})
    tc_evaluated = tc.get("evaluated") is True
    matched_body = tc.get("matched_body")

    free_bodies = dict(verify_report.get("free_bodies") or {})
    flex_objects = dict(verify_report.get("flex_objects") or {})
    is_flex = bool(matched_body and matched_body in flex_objects)
    body_stats: dict[str, Any] = {}
    if matched_body and matched_body in flex_objects:
        body_stats = dict(flex_objects[matched_body])
    elif matched_body and matched_body in free_bodies:
        body_stats = dict(free_bodies[matched_body])

    # ------------------------------------------------------------------
    # Probe 1: 2D -> 3D localization alignment
    # ------------------------------------------------------------------
    p_2d_to_3d_mm: float | None = None
    p_2d_to_3d_ok: bool | None = None
    p1_status = "UNKNOWN"
    src_xyz = vobj.get("source_xyz")
    init_xyz = body_stats.get("init_xyz")
    if isinstance(src_xyz, list) and len(src_xyz) >= 2 and isinstance(init_xyz, list) and len(init_xyz) >= 2:
        sx, sy = _finite_float(src_xyz[0]), _finite_float(src_xyz[1])
        ix, iy = _finite_float(init_xyz[0]), _finite_float(init_xyz[1])
        if sx is not None and sy is not None and ix is not None and iy is not None:
            p_2d_to_3d_mm = round(float(math.hypot(sx - ix, sy - iy) * 1000.0), 3)
            p_2d_to_3d_ok = bool(p_2d_to_3d_mm < align_limit_mm)
            p1_status = "PASS" if p_2d_to_3d_ok else "FAIL"
        else:
            p_2d_to_3d_ok = False
            p1_status = "FAIL"
    elif require_vision:
        p_2d_to_3d_ok = False
        p1_status = "FAIL"

    # ------------------------------------------------------------------
    # Probe 2: Contact penetration health (fail-closed on NaN / missing)
    # ------------------------------------------------------------------
    max_pen_mm = _finite_float(verify_report.get("max_penetration_mm"))
    nan_detected = bool(verify_report.get("nan_detected", False))
    if max_pen_mm is None or nan_detected:
        p_penetration_ok = False
        pen_margin_mm: float | None = None
        p2_status = "FAIL"
    else:
        p_penetration_ok = bool(max_pen_mm <= pen_limit_mm)
        pen_margin_mm = round(pen_limit_mm - max_pen_mm, 3)
        p2_status = "PASS" if p_penetration_ok else "FAIL"

    # ------------------------------------------------------------------
    # Probe 3: Bipedal balance / pelvis stability (fail-closed on NaN)
    # ------------------------------------------------------------------
    raw_pelvis_drop = verify_report.get("pelvis_drop_mm")
    pelvis_drop_mm = _finite_float(raw_pelvis_drop) if raw_pelvis_drop is not None else None
    pelvis_final_z_m = _finite_float(verify_report.get("pelvis_final_z_m"))
    pelvis_xy_travel_mm = _finite_float(verify_report.get("pelvis_xy_travel_mm"))
    raw_balance = verify_report.get("balance_pass", True)
    if raw_pelvis_drop is not None and pelvis_drop_mm is None:
        # Non-finite pelvis_drop_mm -> fail-closed
        p_balance_ok = False
        p3_status = "FAIL"
    elif raw_balance is not True:
        p_balance_ok = False
        p3_status = "FAIL"
    elif pelvis_drop_mm is not None and pelvis_drop_mm > pelvis_drop_limit_mm:
        p_balance_ok = False
        p3_status = "FAIL"
    else:
        p_balance_ok = True
        p3_status = "PASS"

    # ------------------------------------------------------------------
    # Probe 4: Motion direction + lifted-vs-tipped integrity (fail-closed if unevaluated)
    # ------------------------------------------------------------------
    actual_disp_mm = _finite_float(tc.get("actual_disp_mm", body_stats.get("disp_xy_mm")))
    expected_disp_mm = _finite_float(tc.get("expected_disp_mm"))
    cos_sim = _finite_float(tc.get("direction_cos_sim"))
    goal_xy_err_mm = _finite_float(tc.get("goal_xy_err_mm"))
    disp_z_mm = _finite_float(body_stats.get("disp_z_mm"))
    lifted_evidence = bool(vobj.get("lifted_evidence", False))
    ext = vobj.get("extent_xyz") or [0.04, 0.04, 0.04]
    obj_h_m = _finite_float(ext[2]) if (isinstance(ext, list) and len(ext) >= 3) else 0.04
    if obj_h_m is None:
        obj_h_m = 0.04
    init_z_fallback = _finite_float(init_xyz[2]) if (isinstance(init_xyz, list) and len(init_xyz) >= 3) else None
    table_z = _finite_float(vis.get("table_z"))
    if table_z is None:
        table_z = init_z_fallback
    dst_xyz = vobj.get("destination_xyz")
    final_xyz = body_stats.get("final_xyz")

    tipped_instead_of_lifted = False
    tipped_reason = ""
    if (not is_flex) and obj_h_m >= 0.12 and actual_disp_mm is not None and expected_disp_mm is not None and table_z is not None:
        dst_z_m = _finite_float(dst_xyz[2]) if (isinstance(dst_xyz, list) and len(dst_xyz) >= 3) else table_z
        final_z_m = _finite_float(final_xyz[2]) if (isinstance(final_xyz, list) and len(final_xyz) >= 3) else None
        if lifted_evidence and dst_z_m is not None and final_z_m is not None:
            if expected_disp_mm < 25.0 and actual_disp_mm >= max(35.0, 3.0 * max(1.0, expected_disp_mm)) and final_z_m < dst_z_m - 0.05:
                tipped_instead_of_lifted = True
                tipped_reason = (
                    f"tall_object_h={obj_h_m*1000:.1f}mm_lifted_target_overshot_xy="
                    f"{actual_disp_mm:.1f}mm_vs_exp={expected_disp_mm:.1f}mm_final_z={final_z_m:.3f}m_vs_dst_z={dst_z_m:.3f}m"
                )
        elif (not lifted_evidence) and disp_z_mm is not None and abs(disp_z_mm) >= 35.0 and actual_disp_mm >= 30.0:
            if dst_z_m is not None and abs(dst_z_m - table_z) <= 0.05:
                tipped_instead_of_lifted = True
                tipped_reason = f"tall_object_large_z_shift={disp_z_mm:+.1f}mm_during_planar_move"

    if (not tc_evaluated) or (not body_stats) or actual_disp_mm is None or expected_disp_mm is None or cos_sim is None:
        p_move_direction_ok = False
        p4_status = "FAIL" if tc_evaluated else "UNKNOWN"
    else:
        base_dir_ok = bool(
            (tc.get("task_goal_pass") is True)
            or (
                (goal_xy_err_mm is not None and goal_xy_err_mm <= 40.0)
                or (cos_sim >= 0.70 and expected_disp_mm > 1.0 and actual_disp_mm >= 0.55 * expected_disp_mm)
            )
        )
        p_move_direction_ok = bool(base_dir_ok and (not tipped_instead_of_lifted))
        p4_status = "PASS" if p_move_direction_ok else "FAIL"

    # ------------------------------------------------------------------
    # Probe 5: Post-release detachment (rigid & <flexcomp>, fail-closed on NaN/missing)
    # ------------------------------------------------------------------
    detachment_excess_mm: float | None = None
    final_z_m_val: float | None = None
    has_raw_max_vz = ("final_max_vertex_z" in body_stats) and (body_stats.get("final_max_vertex_z") is not None)
    final_max_vertex_z_m: float | None = _finite_float(body_stats.get("final_max_vertex_z"))
    allowed_max_z_m: float | None = None
    raw_drift = body_stats.get("settle_drift_3s_mm")
    settle_drift_3s_mm = _finite_float(raw_drift) if raw_drift is not None else None
    max_vertex_lift_mm = _finite_float(body_stats.get("max_vertex_lift_mm"))

    if (not isinstance(final_xyz, list)) or len(final_xyz) < 3 or table_z is None:
        p_release_detachment_ok = False
        p5_status = "UNKNOWN"
    else:
        final_z_m_val = _finite_float(final_xyz[2])
        if (
            final_z_m_val is None
            or (raw_drift is not None and settle_drift_3s_mm is None)
            or (has_raw_max_vz and final_max_vertex_z_m is None)
        ):
            p_release_detachment_ok = False
            p5_status = "FAIL"
        else:
            dst_z_m = _finite_float(dst_xyz[2]) if (isinstance(dst_xyz, list) and len(dst_xyz) >= 3) else table_z
            if dst_z_m is None:
                dst_z_m = table_z
            if (dst_z_m - table_z) > 0.08 and (not is_flex):
                base_rest_z = dst_z_m
            else:
                base_rest_z = table_z
            allowed_max_z_m = base_rest_z + obj_h_m + (detach_margin_mm / 1000.0)
            check_z = final_z_m_val
            if is_flex and final_max_vertex_z_m is not None:
                check_z = max(check_z, final_max_vertex_z_m)
            detachment_excess_mm = round((check_z - allowed_max_z_m) * 1000.0, 3)
            p_release_detachment_ok = bool(
                (check_z <= allowed_max_z_m)
                and (settle_drift_3s_mm is None or settle_drift_3s_mm <= 3.0)
            )
            p5_status = "PASS" if p_release_detachment_ok else "FAIL"

    # Strict fail-closed aggregate verdict
    checks = [p_penetration_ok, p_balance_ok, p_move_direction_ok, p_release_detachment_ok]
    if p_2d_to_3d_ok is not None:
        checks.append(p_2d_to_3d_ok)
    all_probes_pass = all(c is True for c in checks)

    return {
        "matched_body": matched_body,
        "is_flex_object": is_flex,
        "all_probes_pass": all_probes_pass,
        "probe_status": {
            "p_2d_to_3d": p1_status,
            "p_penetration": p2_status,
            "p_balance": p3_status,
            "p_move_direction": p4_status,
            "p_release_detachment": p5_status,
        },
        "probes": {
            "p_2d_to_3d_mm": p_2d_to_3d_mm,
            "p_2d_to_3d_ok": p_2d_to_3d_ok,
            "p_penetration_ok": p_penetration_ok,
            "p_balance_ok": p_balance_ok,
            "p_move_direction_ok": p_move_direction_ok,
            "p_release_detachment_ok": p_release_detachment_ok,
        },
        "metrics": {
            "max_penetration_mm": round(max_pen_mm, 3) if max_pen_mm is not None else None,
            "penetration_margin_mm": pen_margin_mm,
            "worst_contact_pair": verify_report.get("worst_contact_pair"),
            "nan_detected": nan_detected,
            "pelvis_drop_mm": pelvis_drop_mm,
            "pelvis_final_z_m": pelvis_final_z_m,
            "pelvis_xy_travel_mm": pelvis_xy_travel_mm,
            "actual_disp_mm": round(actual_disp_mm, 2) if actual_disp_mm is not None else None,
            "expected_disp_mm": round(expected_disp_mm, 2) if expected_disp_mm is not None else None,
            "direction_cos_sim": round(cos_sim, 4) if cos_sim is not None else None,
            "goal_xy_err_mm": goal_xy_err_mm,
            "disp_z_mm": round(disp_z_mm, 2) if disp_z_mm is not None else None,
            "lifted_evidence": lifted_evidence,
            "object_height_m": round(obj_h_m, 4),
            "table_z_m": round(table_z, 4) if table_z is not None else None,
            "final_z_m": round(final_z_m_val, 5) if final_z_m_val is not None else None,
            "final_max_vertex_z_m": round(final_max_vertex_z_m, 5) if final_max_vertex_z_m is not None else None,
            "allowed_max_z_m": round(allowed_max_z_m, 5) if allowed_max_z_m is not None else None,
            "detachment_excess_mm": detachment_excess_mm,
            "max_vertex_lift_mm": max_vertex_lift_mm,
            "settle_drift_3s_mm": settle_drift_3s_mm,
            "tipped_instead_of_lifted": tipped_instead_of_lifted,
            "tipped_reason": tipped_reason,
            "action_steps": verify_report.get("action_steps"),
            "settle_steps": verify_report.get("settle_steps"),
            "dt": verify_report.get("dt"),
        },
    }


def probe_from_files(verify_json: Path, vision_json: Path | None = None) -> dict[str, Any]:
    ver = _load_json(verify_json)
    vis = _load_json(vision_json)
    res = probe_verify_report(ver, vis)
    res["verify_report_path"] = str(verify_json)
    res["vision_spec_path"] = str(vision_json) if vision_json is not None else None
    return res


def main() -> None:
    ap = argparse.ArgumentParser(description="Run 5-dimension e2RUA post-hoc diagnostic probe.")
    ap.add_argument("verify_json", type=Path, help="Path to verify_report.json")
    ap.add_argument("--vision-json", type=Path, default=None, help="Optional path to vision_spec.json / stage4_auto_vision.json")
    ap.add_argument("--out-json", type=Path, default=None, help="Optional output JSON path")
    args = ap.parse_args()

    out = probe_from_files(args.verify_json, args.vision_json)
    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
