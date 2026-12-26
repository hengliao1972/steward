#!/usr/bin/env python3
"""v5_rescue P0-2 General Pre-Freeze Scene Calibrator:
1. Off-Edge Free-Object Support Guard: detects any free rigid object that falls >20mm in Z during
   initial 0.5s gravity settle (e.g., spawned overhanging a conveyor/table edge) and nudges it
   inward along the nearest support surface normal/XY direction until stable (<5mm drift).
2. Fixed-Tabletop Arm Workspace Reachability Calibrator: when a fixed tabletop arm (or dual-arm
   ALOHA rig) is placed beyond its kinematic reach (`dist > 0.82 * arm_span`) of the task source
   or destination, computes a clean collision-free translation of the robot base(s) onto the
   camera-facing working edge of the workspace, updating BOTH XML body `pos` AND `keyframe` qpos
   (if applicable), and verifies `t0_max_pen_mm <= 5.0` and `feasible_for_teacher == True`.
"""
from __future__ import annotations

import json
import math
import os
import shutil
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any, Sequence

import mujoco as mj
import numpy as np

V5_ROOT = Path(__file__).resolve().parents[1]
from real2sim.scene.embodiment_and_feasibility import (  # noqa: E402
    _body_subtree,
    _geom_tight_aabb,
    _reset_keyframe,
    discover_robot_spec,
    inspect_scene_feasibility,
)


def _estimate_arm_span_m(m: mj.MjModel, d: mj.MjData, arm_joint_ids: Sequence[int], root_bid: int) -> float:
    """Estimate conservative kinematic reach of an arm from root body to furthest link/joint."""
    root_p = d.xpos[root_bid]
    pts = [root_p]
    for j in arm_joint_ids:
        pts.append(d.xpos[int(m.jnt_bodyid[j])])
    # Sum consecutive segment lengths along the kinematic chain
    seg_sum = 0.0
    for j in arm_joint_ids:
        bid = int(m.jnt_bodyid[j])
        pid = int(m.body_parentid[bid])
        if pid > 0:
            seg_sum += float(np.linalg.norm(d.xpos[bid] - d.xpos[pid]))
    # Add distal gripper allowance (~0.15m)
    return max(0.55, min(1.05, seg_sum + 0.15))


def _update_body_pos_and_keyframe(
    root: ET.Element,
    m_ref: mj.MjModel,
    body_name: str,
    new_pos_xyz: np.ndarray,
) -> None:
    """Update `<body name=body_name pos=...>` (or its enclosing `<frame pos=...>` when MuJoCo wraps
    the root body inside a `<frame>` so offsets never double-stack!) AND any freejoint qpos in `<keyframe/key>`."""
    parent_map = {c: p for p in root.iter() for c in p}
    body_el = root.find(f'.//body[@name="{body_name}"]')
    if body_el is None:
        raise ValueError(f"Body {body_name!r} not found in XML")
    par = parent_map.get(body_el)
    if par is not None and par.tag == "frame":
        par.set("pos", " ".join(f"{float(x):.6g}" for x in new_pos_xyz))
        body_el.set("pos", "0 0 0")
    else:
        body_el.set("pos", " ".join(f"{float(x):.6g}" for x in new_pos_xyz))

    bid = mj.mj_name2id(m_ref, mj.mjtObj.mjOBJ_BODY, body_name)
    if bid >= 0 and int(m_ref.body_jntnum[bid]) == 1:
        jid = int(m_ref.body_jntadr[bid])
        if int(m_ref.jnt_type[jid]) == int(mj.mjtJoint.mjJNT_FREE):
            qadr = int(m_ref.jnt_qposadr[jid])
            for key in root.findall("keyframe/key"):
                qstr = key.get("qpos")
                if not qstr:
                    continue
                vals = qstr.split()
                if qadr + 3 <= len(vals):
                    vals[qadr] = f"{float(new_pos_xyz[0]):.6g}"
                    vals[qadr + 1] = f"{float(new_pos_xyz[1]):.6g}"
                    vals[qadr + 2] = f"{float(new_pos_xyz[2]):.6g}"
                    key.set("qpos", " ".join(vals))


def stabilize_overhanging_free_objects(
    scene_xml: Path,
    out_xml: Path,
    *,
    settle_s: float = 0.5,
    drop_thresh_mm: float = 20.0,
) -> dict[str, Any]:
    """Detect any free rigid body that drops >drop_thresh_mm in Z during initial settle
    (e.g., spawned overhanging a conveyor/table edge) and shift it gently along the opposite
    of its horizontal fall direction until stable with zero drop."""
    m = mj.MjModel.from_xml_path(str(scene_xml))
    d = mj.MjData(m)
    spec = discover_robot_spec(m, d)
    if spec.keyframe_used is not None:
        kid = mj.mj_name2id(m, mj.mjtObj.mjOBJ_KEY, spec.keyframe_used)
        if kid >= 0 and m.nu > 0:
            d.ctrl[:] = m.key_ctrl[kid]
    mj.mj_forward(m, d)

    p0 = {o["body_id"]: d.xpos[o["body_id"]].copy() for o in spec.free_object_bodies}
    bnames = {o["body_id"]: o["name"] for o in spec.free_object_bodies}
    n_steps = max(1, int(round(settle_s / max(1e-5, float(m.opt.timestep)))))
    for _ in range(n_steps):
        mj.mj_step(m, d)

    falling: list[tuple[str, np.ndarray, np.ndarray]] = []
    for bid, pos0 in p0.items():
        pos1 = d.xpos[bid].copy()
        z_drop_mm = (float(pos0[2]) - float(pos1[2])) * 1000.0
        if z_drop_mm > drop_thresh_mm:
            horiz = pos1[:2] - pos0[:2]
            hn = float(np.linalg.norm(horiz))
            inward = (-horiz / hn) if hn > 1e-4 else np.array([0.0, -1.0])
            falling.append((bnames[bid], pos0, inward))

    tree = ET.parse(scene_xml)
    root = tree.getroot()
    nudged: list[dict[str, Any]] = []
    if not falling:
        if out_xml.resolve() != scene_xml.resolve():
            shutil.copy2(scene_xml, out_xml)
        return {"nudged": [], "status": "NO_OVERHANG_DETECTED"}

    # Try small inward nudges (3cm..12cm) for each overhanging object while avoiding collisions with siblings
    for bname, pos0, inward in falling:
        best_pos = None
        for step_m in (0.04, 0.07, 0.10, 0.14):
            cand = pos0.copy()
            cand[0] += float(inward[0]) * step_m
            cand[1] += float(inward[1]) * step_m
            # Also check spacing vs other free objects on same plane so we don't collide with them
            too_close = False
            for obid, opos in p0.items():
                if bnames[obid] == bname:
                    continue
                if float(np.linalg.norm(cand[:2] - opos[:2])) < 0.055 and abs(cand[2] - opos[2]) < 0.05:
                    too_close = True
                    break
            if too_close:
                continue
            # Test candidate in temporary XML in-memory? Use out_xml!
            _update_body_pos_and_keyframe(root, m, bname, cand)
            tree.write(out_xml, encoding="utf-8", xml_declaration=True)
            mt = mj.MjModel.from_xml_path(str(out_xml))
            dt = mj.MjData(mt)
            _reset_keyframe(mt, dt, preferred=spec.keyframe_used)
            if spec.keyframe_used is not None:
                kid = mj.mj_name2id(mt, mj.mjtObj.mjOBJ_KEY, spec.keyframe_used)
                if kid >= 0 and mt.nu > 0:
                    dt.ctrl[:] = mt.key_ctrl[kid]
            mj.mj_forward(mt, dt)
            tbid = mj.mj_name2id(mt, mj.mjtObj.mjOBJ_BODY, bname)
            tp0 = dt.xpos[tbid].copy()
            for _ in range(n_steps):
                mj.mj_step(mt, dt)
            z_drop_after = (float(tp0[2]) - float(dt.xpos[tbid][2])) * 1000.0
            disp_after = float(np.linalg.norm(dt.xpos[tbid] - tp0) * 1000.0)
            if z_drop_after <= 5.0 and disp_after <= 12.0:
                best_pos = cand
                nudged.append({
                    "body": bname,
                    "old_pos": [round(float(x), 4) for x in pos0],
                    "new_pos": [round(float(x), 4) for x in cand],
                    "shift_mm": round(step_m * 1000.0, 1),
                    "after_disp_mm": round(disp_after, 2),
                })
                break
        if best_pos is None:
            # Restore original pos if no safe nudge worked
            _update_body_pos_and_keyframe(root, m, bname, pos0)

    tree.write(out_xml, encoding="utf-8", xml_declaration=True)
    rep = inspect_scene_feasibility(out_xml, settle_s=settle_s)
    return {
        "status": "STABILIZED" if nudged else "UNRESOLVED",
        "nudged": nudged,
        "after_feasible": rep.feasible_for_teacher,
        "after_disp_mm": rep.settle_max_obj_disp_mm,
        "after_pen_mm": rep.settle_max_pen_mm,
        "after_reasons": rep.block_reasons,
    }


def calibrate_fixed_arm_workspace(
    src_frozen_dir: Path,
    dst_frozen_dir: Path,
    target_xyz: Sequence[float],
    dst_xyz: Sequence[float],
    *,
    keyframe: str | None = None,
) -> dict[str, Any]:
    """Translate out-of-reach fixed tabletop arm(s) (single or dual-arm ALOHA) cleanly onto the
    camera-facing working edge of `[target_xyz, dst_xyz]`, verifying zero initial penetration."""
    src_frozen_dir = src_frozen_dir.resolve()
    dst_frozen_dir = dst_frozen_dir.resolve()
    if dst_frozen_dir == src_frozen_dir:
        raise ValueError("Refusing in-place calibration on frozen scene directory")
    if dst_frozen_dir.exists():
        for r, dirs, files in os.walk(dst_frozen_dir):
            rp = Path(r)
            try:
                rp.chmod(rp.stat().st_mode | 0o700)
            except OSError:
                pass
            for fn in files:
                try:
                    fp = rp / fn
                    fp.chmod(fp.stat().st_mode | 0o600)
                except OSError:
                    pass
        shutil.rmtree(dst_frozen_dir)
    shutil.copytree(src_frozen_dir, dst_frozen_dir, symlinks=False)
    for r, dirs, files in os.walk(dst_frozen_dir):
        rp = Path(r)
        try:
            rp.chmod(rp.stat().st_mode | 0o700)
        except OSError:
            pass
    scene_xml = dst_frozen_dir / "scene.xml"
    scene_xml.chmod(scene_xml.stat().st_mode | 0o600)
    m = mj.MjModel.from_xml_path(str(scene_xml))
    d = mj.MjData(m)
    spec = discover_robot_spec(m, d, keyframe=keyframe)
    if spec.base_mode != "fixed_tabletop" or spec.arm_count == 0:
        return {"status": "SKIP_NON_FIXED_TABLETOP", "embodiment": spec.embodiment}

    # Find each arm's top-level worldbody child body
    top_arm_bodies: list[tuple[str, int, float]] = []
    seen_top: set[int] = set()
    for arm_k, jlist in spec.arm_joint_ids.items():
        if not jlist:
            continue
        bid = int(m.jnt_bodyid[jlist[0]])
        while int(m.body_parentid[bid]) > 0:
            bid = int(m.body_parentid[bid])
        if bid not in seen_top:
            seen_top.add(bid)
            bn = mj.mj_id2name(m, mj.mjtObj.mjOBJ_BODY, bid) or f"b{bid}"
            span = _estimate_arm_span_m(m, d, jlist, bid)
            top_arm_bodies.append((bn, bid, span))

    tgt = np.asarray(target_xyz, dtype=np.float64)
    dst = np.asarray(dst_xyz, dtype=np.float64)
    mid = 0.5 * (tgt + dst)

    # Check if ALREADY within reach of at least one arm
    min_tgt_d = min(float(np.linalg.norm(d.xpos[bid][:2] - tgt[:2])) for _, bid, _ in top_arm_bodies)
    min_dst_d = min(float(np.linalg.norm(d.xpos[bid][:2] - dst[:2])) for _, bid, _ in top_arm_bodies)
    max_span = max(span for _, _, span in top_arm_bodies)
    if max(min_tgt_d, min_dst_d) <= 0.82 * max_span:
        rep = inspect_scene_feasibility(scene_xml, settle_s=0.5)
        return {
            "status": "ALREADY_REACHABLE",
            "min_tgt_d_m": round(min_tgt_d, 3),
            "min_dst_d_m": round(min_dst_d, 3),
            "feasible": rep.feasible_for_teacher,
        }

    # Determine camera-facing side direction in XY (unit vector from workspace midpoint toward main_cam)
    cid = mj.mj_name2id(m, mj.mjtObj.mjOBJ_CAMERA, "main_cam")
    if cid >= 0:
        cam_vec = d.cam_xpos[cid][:2] - mid[:2]
        cn = float(np.linalg.norm(cam_vec))
        front_dir = (cam_vec / cn) if cn > 1e-3 else np.array([0.0, -1.0])
    else:
        front_dir = np.array([0.0, -1.0])

    # Compute rigid centroid shift keeping dual-arm relative spacing & orientation intact!
    cur_centroid = np.mean([d.xpos[bid] for _, bid, _ in top_arm_bodies], axis=0)
    # Candidate standoff distances & heights along camera-facing edge (closer -> further)
    tree = ET.parse(scene_xml)
    root = tree.getroot()
    orig_positions = {bn: d.xpos[bid].copy() for bn, bid, _ in top_arm_bodies}
    # Target base z candidates: keep original, flush-on-tabletop (tgt_z - 0.025 + 0.005), or slightly below surface
    target_z_cands = [float(cur_centroid[2]), float(cur_centroid[2]) + 0.006, float(tgt[2]) - 0.02, float(tgt[2]) - 0.10]
    angle_degs = (0.0, 35.0, -35.0, 70.0, -70.0, 110.0, -110.0)

    best_cfg: dict[str, Any] | None = None
    for standoff in (0.42, 0.50, 0.58, 0.66, 0.36):
        for ang in angle_degs:
            rad = math.radians(ang)
            ca, sa = math.cos(rad), math.sin(rad)
            rdir = np.array([ca * front_dir[0] - sa * front_dir[1], sa * front_dir[0] + ca * front_dir[1]])
            for bz in target_z_cands:
                desired_xy = mid[:2] + rdir * standoff
                delta = np.array([desired_xy[0] - cur_centroid[0], desired_xy[1] - cur_centroid[1], bz - cur_centroid[2]])
                for bn, pos0 in orig_positions.items():
                    _update_body_pos_and_keyframe(root, m, bn, pos0 + delta)
                tree.write(scene_xml, encoding="utf-8", xml_declaration=True)
                rep = inspect_scene_feasibility(scene_xml, keyframe=keyframe, settle_s=0.5)
                if rep.compile_ok and rep.feasible_for_teacher and rep.t0_max_pen_mm <= 1.0:
                    mt = mj.MjModel.from_xml_path(str(scene_xml))
                    dt = mj.MjData(mt)
                    _reset_keyframe(mt, dt, preferred=keyframe)
                    new_min_tgt = min(float(np.linalg.norm(dt.xpos[mj.mj_name2id(mt, mj.mjtObj.mjOBJ_BODY, bn)][:2] - tgt[:2])) for bn in orig_positions)
                    new_min_dst = min(float(np.linalg.norm(dt.xpos[mj.mj_name2id(mt, mj.mjtObj.mjOBJ_BODY, bn)][:2] - dst[:2])) for bn in orig_positions)
                    if max(new_min_tgt, new_min_dst) <= 0.88 * max_span:
                        best_cfg = {
                            "status": "CALIBRATED",
                            "standoff_m": standoff,
                            "angle_deg": ang,
                            "delta_xyz": [round(float(x), 4) for x in delta],
                            "new_positions": {bn: [round(float(x), 4) for x in (pos0 + delta)] for bn, pos0 in orig_positions.items()},
                            "before_dist_m": [round(min_tgt_d, 3), round(min_dst_d, 3)],
                            "after_dist_m": [round(new_min_tgt, 3), round(new_min_dst, 3)],
                            "t0_pen_mm": rep.t0_max_pen_mm,
                            "settle_pen_mm": rep.settle_max_pen_mm,
                            "feasible": rep.feasible_for_teacher,
                        }
                        break
            if best_cfg is not None:
                break
        if best_cfg is not None:
            break

    if best_cfg is None:
        return {"status": "NO_COLLISION_FREE_BASE_FOUND", "before_dist_m": [round(min_tgt_d, 3), round(min_dst_d, 3)]}
    return best_cfg
