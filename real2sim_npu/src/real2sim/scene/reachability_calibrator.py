"""Generic Stage 1 <-> Stage 5 kinematic reachability calibrator for MuJoCo scenes.

Bridges the handshake gap between visual-only Stage 1 scene reconstruction and
Stage 5 closed-loop manipulation control without any clip/video/object hardcoding:
  1. Discovers the robot's actuated arm chain, base body, and distal end-effector
     directly from compiled MuJoCo kinematics. Safely skips free-base / humanoid
     models (e.g. Unitree G1) without mutating standing balance or XML bytes.
  2. Runs multi-start damped-least-squares (DLS) position IK within exact joint
     limits (`m.jnt_range`) against target workspace points (from `stage4_auto_vision.json`
     covering both `source_xyz` and `destination_xyz`, or movable `<freejoint>` bodies)
     PLUS explicit above-object hover waypoints (`z + 0.08 m`) to measure `max_ik_err_mm`
     and `reach_margin_mm`.
  3. Zero-regression fast path: if all targets + hover waypoints are already reachable
     (`max_ik_err_mm <= tol`, collision-free static IK poses), returns
     `status="already_reachable"` without modifying any bytes (same-directory export is
     byte-identical; cross-directory export performs path-rebased XML export).
  4. Otherwise searches minimum-perturbation base pose adjustments `(dx, dy, dyaw)`
     over an adaptive workspace-scaled XY disk (up to `260 mm` for compact tabletop arms
     with `fk_max_reach_xy_m <= 0.48 m`, `220 mm` for larger arms) constrained by:
       - verified full rotated base-footprint containment on a static support surface
         (zero overhang; unverified support is rejected),
       - zero robot-vs-object overlap and zero robot-vs-scene static collision
         (enforced via both 2D BFS screening and exact `mj_geomDistance` fixed-housing
         vs static-fixture verification),
       - strict absolute initial penetration cap (`<= 2.0 mm` total & robot,
         `<= 0.5 mm` non-support robot & static housing),
       - strict `znear <= 0.045 m` (clamped if needed in calibrated XML) and mandatory
         `main_cam` visual framing preservation (`mean_luma`, dark fraction, full
         robot-geom near-plane surface clearance, and arm segmentation visibility),
       - exact MuJoCo DLS IK reachability + static IK pose collision checks across raw
         `source_xyz`, raw `destination_xyz`, and `z + 0.08 m` hover waypoints, with a
         no-regression invariant preserving all previously reachable targets,
       - independent 2.0 s native-gravity settle verification (`max_penetration_mm <= 5.0 mm`,
         no NaN, free-body idle displacement <= 10.0 mm).
  5. Emits `reachability_report.json` with full backward-compatible schema and diagnostics.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import shutil
import tempfile
import time
import xml.etree.ElementTree as ET
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import mujoco as mj
import numpy as np

COMPACT_ARM_REACH_THRESHOLD_M = 0.48
COMPACT_ARM_DEFAULT_MAX_SHIFT_M = 0.26
STANDARD_ARM_DEFAULT_MAX_SHIFT_M = 0.22
DEFAULT_HOVER_Z_M = 0.03
ABOVE_OBJECT_HOVER_Z_M = 0.08
MAX_INIT_PEN_MM = 2.0
MAX_ROBOT_NON_SUPPORT_PEN_MM = 0.5
MAX_ZNEAR_M = 0.045
MAX_SUPPORT_AIRGAP_M = 0.010
MAX_SUPPORT_STEP_DOWN_M = 0.040
DEFAULT_MAX_TIME_S = 90.0
BROADPHASE_MARGIN_M = 0.025
SETTLE_DEADLINE_CHECK_STRIDE = 10


@dataclass
class ArmKinematics:
    root_bid: int
    root_name: str
    is_free_base: bool
    arm_jids: list[int]
    tip_bid: int
    tip_name: str
    shoulder_pos: np.ndarray
    base_pos: np.ndarray
    fk_max_reach_xy_m: float
    fk_max_reach_3d_m: float
    fk_min_reach_3d_m: float = 0.0


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _is_gripper_joint(name: str) -> bool:
    nl = name.lower()
    if any(k in nl for k in ("shoulder", "elbow", "wrist", "base", "pan", "lift", "flex", "roll")):
        return False
    return any(tok in nl for tok in ("gripper", "jaw", "finger", "claw", "pinch"))


def resolve_adaptive_max_shift_m(kin: ArmKinematics, max_shift_m: float | None) -> float:
    """Resolve safe base XY translation cap adaptively from arm workspace radius."""
    if max_shift_m is not None:
        val = float(max_shift_m)
        if not math.isfinite(val) or val < 0.0:
            raise ValueError(f"max_shift_m must be finite and non-negative, got {max_shift_m!r}")
        return val
    if (not kin.is_free_base) and kin.fk_max_reach_xy_m <= COMPACT_ARM_REACH_THRESHOLD_M:
        return COMPACT_ARM_DEFAULT_MAX_SHIFT_M
    return STANDARD_ARM_DEFAULT_MAX_SHIFT_M


def _wrap_pi(angle: float) -> float:
    return math.atan2(math.sin(angle), math.cos(angle))


def _subtree_contains_free_joint(m: mj.MjModel, root_bid: int) -> bool:
    for bi in _find_robot_subtree(m, root_bid):
        if int(m.body_jntnum[bi]) > 0 and int(m.jnt_type[int(m.body_jntadr[bi])]) == int(mj.mjtJoint.mjJNT_FREE):
            return True
    return False


def _body_direct_max_geom_extent(m: mj.MjModel, d: mj.MjData, bid: int) -> float:
    max_ext = 0.0
    for gi in range(m.ngeom):
        if int(m.geom_bodyid[gi]) != bid:
            continue
        if int(m.geom_type[gi]) == int(mj.mjtGeom.mjGEOM_PLANE):
            return float("inf")
        mn, mx = _geom_world_aabb(m, d, gi)
        ext = 0.5 * float(np.max(mx - mn))
        if ext > max_ext:
            max_ext = ext
    return max_ext


def _subtree_max_geom_extent(m: mj.MjModel, d: mj.MjData, bid: int) -> float:
    max_ext = 0.0
    for sub_bi in _find_robot_subtree(m, bid):
        e = _body_direct_max_geom_extent(m, d, sub_bi)
        if e > max_ext:
            max_ext = e
    return max_ext


def _is_body_strictly_static(m: mj.MjModel, bid: int) -> bool:
    """Return True iff body `bid` and every ancestor body up to worldbody (0) has zero joints."""
    cur = int(bid)
    while cur > 0:
        if int(m.body_jntnum[cur]) > 0:
            return False
        cur = int(m.body_parentid[cur])
    return True


def _get_free_ancestor_bid(m: mj.MjModel, bid: int) -> int:
    """Return the free-jointed ancestor body id (including `bid` itself), or -1 if none."""
    cur = int(bid)
    while cur > 0:
        jnum = int(m.body_jntnum[cur])
        if jnum > 0:
            jadr = int(m.body_jntadr[cur])
            for ji in range(jadr, jadr + jnum):
                if int(m.jnt_type[ji]) == int(mj.mjtJoint.mjJNT_FREE):
                    return cur
        cur = int(m.body_parentid[cur])
    return -1


def _collect_fixed_base_bodies(m: mj.MjModel, kin: ArmKinematics) -> set[int]:
    """Recursively collect kin.root_bid and ALL welded (jointless) descendant bodies at any depth."""
    base_bodies: set[int] = {kin.root_bid}
    q: deque[int] = deque([kin.root_bid])
    while q:
        parent = q.popleft()
        for bi in range(1, m.nbody):
            if int(m.body_parentid[bi]) != parent or bi in base_bodies:
                continue
            if int(m.body_jntnum[bi]) == 0:
                base_bodies.add(bi)
                q.append(bi)
    return base_bodies


def _check_robot_subtree_purity(m: mj.MjModel, d: mj.MjData, kin: ArmKinematics) -> tuple[bool, str]:
    """Verify moving kin.root_bid cannot move non-robotic free bodies or any static scene fixtures."""
    if (not kin.is_free_base) and int(m.body_jntnum[kin.root_bid]) > 0 and int(m.body_parentid[kin.root_bid]) > 0:
        return False, f"articulated_link_inside_shared_parent:{kin.root_name}"
    subtree = _find_robot_subtree(m, kin.root_bid)
    arm_link_bids: set[int] = set()
    for jid in kin.arm_jids:
        cur = int(m.jnt_bodyid[jid])
        while cur > 0:
            arm_link_bids.add(cur)
            if cur == kin.root_bid:
                break
            cur = int(m.body_parentid[cur])
    # Include gripper/distal descendants of last arm link
    last_bid = int(m.jnt_bodyid[kin.arm_jids[-1]])
    arm_link_bids.update(_find_robot_subtree(m, last_bid))

    for bi in subtree:
        if bi != kin.root_bid:
            jnum = int(m.body_jntnum[bi])
            if jnum > 0 and int(m.jnt_type[int(m.body_jntadr[bi])]) == int(mj.mjtJoint.mjJNT_FREE):
                bn = mj.mj_id2name(m, mj.mjtObj.mjOBJ_BODY, bi) or f"body_{bi}"
                return False, f"free_body_inside_robot_subtree:{bn}"
        # Reject large static fixture geoms embedded directly inside the root/non-arm body (e.g. merged tabletop)
        if bi == kin.root_bid or bi not in arm_link_bids:
            ext = _body_direct_max_geom_extent(m, d, bi)
            if ext > 0.35:
                bn = mj.mj_id2name(m, mj.mjtObj.mjOBJ_BODY, bi) or f"body_{bi}"
                return False, f"non_robot_fixture_geom_in_subtree:{bn} (half_ext={ext:.3f}m)"
    return True, "ok"


def discover_arm_kinematics(
    m: mj.MjModel,
    d: mj.MjData,
    *,
    deadline_monotonic: float | None = None,
) -> ArmKinematics | None:
    """Discover primary actuated manipulation arm kinematics strictly from MuJoCo model."""
    act_hinges: list[int] = []
    seen: set[int] = set()
    for ai in range(m.nu):
        trntype = int(m.actuator_trntype[ai])
        if trntype != int(mj.mjtTrn.mjTRN_JOINT):
            continue
        jid = int(m.actuator_trnid[ai, 0])
        if jid < 0 or jid in seen:
            continue
        if int(m.jnt_type[jid]) != int(mj.mjtJoint.mjJNT_HINGE):
            continue
        jname = mj.mj_id2name(m, mj.mjtObj.mjOBJ_JOINT, jid) or ""
        if _is_gripper_joint(jname):
            continue
        seen.add(jid)
        act_hinges.append(jid)

    if len(act_hinges) < 3:
        return None

    # Group actuated hinges by top-level body under worldbody to pick primary robot assembly
    by_top: dict[int, list[int]] = {}
    for jid in act_hinges:
        b = int(m.jnt_bodyid[jid])
        while int(m.body_parentid[b]) > 0:
            b = int(m.body_parentid[b])
        by_top.setdefault(b, []).append(jid)

    # Pick largest arm assembly deterministically (independent of XML actuator declaration order)
    top_bid, root_jids = max(by_top.items(), key=lambda kv: (len(kv[1]), -kv[0]))
    jnum_top = int(m.body_jntnum[top_bid])
    jadr_top = int(m.body_jntadr[top_bid])
    top_is_free = bool(jnum_top > 0 and int(m.jnt_type[jadr_top]) == int(mj.mjtJoint.mjJNT_FREE))

    # For humanoid free-base models, isolate right arm joints if present
    cand_jids = list(root_jids)
    if top_is_free and len(cand_jids) >= 12:
        r_arm = [
            jid for jid in cand_jids
            if any(tok in (mj.mj_id2name(m, mj.mjtObj.mjOBJ_JOINT, jid) or "").lower()
                   for tok in ("right_shoulder", "right_elbow", "right_wrist"))
        ]
        if len(r_arm) >= 4:
            cand_jids = r_arm

    # Extract the longest single serial kinematic chain under top_bid (never merge two sibling branches)
    body_to_jids: dict[int, list[int]] = {}
    for jid in cand_jids:
        body_to_jids.setdefault(int(m.jnt_bodyid[jid]), []).append(jid)
    for b_k in body_to_jids:
        body_to_jids[b_k].sort()

    best_chain: list[int] = []
    best_chain_key: tuple[int, int] = (-1, 0)
    for bi in range(1, m.nbody):
        if bi not in body_to_jids:
            continue
        path_bodies: list[int] = []
        cur = bi
        reached_root = False
        while cur > 0:
            path_bodies.append(cur)
            if cur == top_bid:
                reached_root = True
                break
            cur = int(m.body_parentid[cur])
        if not reached_root:
            continue
        path_bodies.reverse()  # root -> distal
        chain_jids: list[int] = []
        for pb in path_bodies:
            chain_jids.extend(body_to_jids.get(pb, ()))
        key = (len(chain_jids), -bi)
        if key > best_chain_key:
            best_chain_key = key
            best_chain = chain_jids

    arm_jids = best_chain
    if len(arm_jids) < 3:
        return None

    # Determine the true movable robot root body without absorbing ANY shared parent assembly
    # (zero size-based ownership heuristics: ANY sibling body under a parent stops upward climb).
    if top_is_free:
        root_bid = top_bid
    else:
        cur = int(m.jnt_bodyid[arm_jids[0]])
        while int(m.body_parentid[cur]) > 0:
            par = int(m.body_parentid[cur])
            # If parent has a free joint, climb to it so free-base guard triggers safely
            if int(m.body_jntnum[par]) > 0 and int(m.jnt_type[int(m.body_jntadr[par])]) == int(mj.mjtJoint.mjJNT_FREE):
                cur = par
                break
            # Stop before absorbing a parent body that directly holds large static fixtures (>0.30m)
            if _body_direct_max_geom_extent(m, d, par) > 0.30:
                break
            # Stop before absorbing ANY parent body with ANY sibling child body (of ANY size!)
            # so small or large static trays/fixtures/other arms under a shared workcell can NEVER move.
            has_any_sibling = any(
                int(m.body_parentid[sib]) == par and sib != cur
                for sib in range(1, m.nbody)
            )
            if has_any_sibling:
                break
            cur = par
        root_bid = cur

    root_name = mj.mj_id2name(m, mj.mjtObj.mjOBJ_BODY, root_bid) or f"body_{root_bid}"
    jnum = int(m.body_jntnum[root_bid])
    jadr = int(m.body_jntadr[root_bid])
    is_free_base = bool(jnum > 0 and int(m.jnt_type[jadr]) == int(mj.mjtJoint.mjJNT_FREE))

    # Find distal tip body (deepest descendant of last kinematic arm joint, preferring gripper/ee/hand)
    last_bid = int(m.jnt_bodyid[arm_jids[-1]])
    descendants: list[tuple[int, int, str]] = []
    for bi in range(1, m.nbody):
        cur = bi
        depth = 0
        while cur > 0:
            if cur == last_bid:
                bn = mj.mj_id2name(m, mj.mjtObj.mjOBJ_BODY, bi) or ""
                descendants.append((depth, bi, bn))
                break
            cur = int(m.body_parentid[cur])
            depth += 1
    tip_bid = last_bid
    for depth, bi, bn in sorted(descendants, key=lambda x: (-x[0], x[1])):
        if any(tok in bn.lower() for tok in ("gripper", "hand", "palm", "tcp", "ee", "wrist")):
            tip_bid = bi
            break
    if tip_bid == last_bid and descendants:
        tip_bid = max(descendants, key=lambda x: x[0])[1]
    tip_name = mj.mj_id2name(m, mj.mjtObj.mjOBJ_BODY, tip_bid) or f"body_{tip_bid}"

    base_pos = d.xpos[root_bid].copy()
    sh_jid = arm_jids[1] if len(arm_jids) > 1 else arm_jids[0]
    sh_pos = d.xanchor[sh_jid].copy()
    if not (np.all(np.isfinite(base_pos)) and np.all(np.isfinite(sh_pos))):
        return None

    # Measure true FK max & inner-deadzone min reach via deterministic random joint sampling within exact limits
    rng = np.random.default_rng(1217)
    q0 = d.qpos.copy()
    max_r3 = 0.0
    min_r3 = float("inf")
    max_rxy = 0.0
    for sample_i in range(1200):
        if deadline_monotonic is not None and (sample_i & 63) == 0 and time.monotonic() >= deadline_monotonic:
            break
        d.qpos[:] = q0
        for jid in arm_jids:
            qadr = int(m.jnt_qposadr[jid])
            lo, hi = float(m.jnt_range[jid, 0]), float(m.jnt_range[jid, 1])
            if hi <= lo:
                lo, hi = -math.pi, math.pi
            d.qpos[qadr] = rng.uniform(lo, hi)
        mj.mj_kinematics(m, d)
        tip = d.xpos[tip_bid]
        if not np.all(np.isfinite(tip)):
            continue
        r3 = float(np.linalg.norm(tip - sh_pos))
        rxy = float(np.linalg.norm(tip[:2] - base_pos[:2]))
        if r3 > max_r3:
            max_r3 = r3
        if r3 < min_r3:
            min_r3 = r3
        if rxy > max_rxy:
            max_rxy = rxy
    d.qpos[:] = q0
    mj.mj_forward(m, d)

    return ArmKinematics(
        root_bid=root_bid,
        root_name=root_name,
        is_free_base=is_free_base,
        arm_jids=arm_jids,
        tip_bid=tip_bid,
        tip_name=tip_name,
        shoulder_pos=sh_pos,
        base_pos=base_pos,
        fk_max_reach_xy_m=max_rxy,
        fk_max_reach_3d_m=max_r3,
        fk_min_reach_3d_m=float(min_r3 if math.isfinite(min_r3) else 0.0),
    )


def _rebind_arm_kinematics(
    mc: mj.MjModel,
    dc: mj.MjData,
    kin0: ArmKinematics,
    m0: mj.MjModel,
) -> ArmKinematics | None:
    """Fast rigid-transform rebinding of ArmKinematics after moving only the root body pose.

    Avoids repeating 1,200 random FK samples per Phase-B candidate when the compiled kinematic
    chain structure and joint limits are identical; falls back to full discovery on any mismatch.
    """
    if mc.nbody != m0.nbody or mc.njnt != m0.njnt:
        return discover_arm_kinematics(mc, dc)
    if kin0.root_bid >= mc.nbody or kin0.tip_bid >= mc.nbody:
        return discover_arm_kinematics(mc, dc)
    rname = mj.mj_id2name(mc, mj.mjtObj.mjOBJ_BODY, kin0.root_bid) or f"body_{kin0.root_bid}"
    tname = mj.mj_id2name(mc, mj.mjtObj.mjOBJ_BODY, kin0.tip_bid) or f"body_{kin0.tip_bid}"
    if rname != kin0.root_name or tname != kin0.tip_name:
        return discover_arm_kinematics(mc, dc)
    for jid in kin0.arm_jids:
        if jid >= mc.njnt:
            return discover_arm_kinematics(mc, dc)
        if int(mc.jnt_type[jid]) != int(m0.jnt_type[jid]) or int(mc.jnt_bodyid[jid]) != int(m0.jnt_bodyid[jid]):
            return discover_arm_kinematics(mc, dc)
        if not np.allclose(mc.jnt_range[jid], m0.jnt_range[jid], atol=1e-9, rtol=0.0):
            return discover_arm_kinematics(mc, dc)
    base_pos = dc.xpos[kin0.root_bid].copy()
    sh_jid = kin0.arm_jids[1] if len(kin0.arm_jids) > 1 else kin0.arm_jids[0]
    sh_pos = dc.xanchor[sh_jid].copy()
    if not (np.all(np.isfinite(base_pos)) and np.all(np.isfinite(sh_pos))):
        return None
    return ArmKinematics(
        root_bid=kin0.root_bid,
        root_name=kin0.root_name,
        is_free_base=kin0.is_free_base,
        arm_jids=list(kin0.arm_jids),
        tip_bid=kin0.tip_bid,
        tip_name=kin0.tip_name,
        shoulder_pos=sh_pos,
        base_pos=base_pos,
        fk_max_reach_xy_m=kin0.fk_max_reach_xy_m,
        fk_max_reach_3d_m=kin0.fk_max_reach_3d_m,
        fk_min_reach_3d_m=kin0.fk_min_reach_3d_m,
    )


def _append_target_with_hover(
    pts: list[dict[str, Any]],
    label: str,
    base_xyz: np.ndarray,
    *,
    hover_z_m: float,
    include_above_hover: bool,
    above_hover_z_m: float,
    target_bid: int = -1,
) -> None:
    p_main = np.array([base_xyz[0], base_xyz[1], base_xyz[2] + hover_z_m], dtype=np.float64)
    pts.append({"label": label, "xyz": p_main, "is_hover": False, "target_bid": int(target_bid)})
    if include_above_hover and above_hover_z_m > hover_z_m + 1e-6:
        p_hov = np.array([base_xyz[0], base_xyz[1], base_xyz[2] + above_hover_z_m], dtype=np.float64)
        pts.append({"label": f"{label}_hover80", "xyz": p_hov, "is_hover": True, "target_bid": int(target_bid)})


def extract_target_points(
    m: mj.MjModel,
    d: mj.MjData,
    kin: ArmKinematics,
    vision_json: Path | None = None,
    hover_z_m: float = DEFAULT_HOVER_Z_M,
    *,
    include_above_hover: bool = True,
    above_hover_z_m: float = ABOVE_OBJECT_HOVER_Z_M,
) -> list[dict[str, Any]]:
    """Collect target 3D workspace points from vision_json (exact raw src + dst) or free bodies, plus z+0.08m hover.

    Raises ValueError on missing/malformed vision_json or non-finite coordinates so callers fail closed without mutating XML.
    """
    pts: list[dict[str, Any]] = []
    if vision_json is not None:
        vp = Path(vision_json)
        if not vp.is_file():
            raise ValueError(f"vision_json not found: {vp}")
        try:
            vis = json.loads(vp.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ValueError(f"Invalid vision_json {vp}: {exc}") from exc
        if not isinstance(vis, dict):
            raise ValueError(f"Expected JSON object in {vp}")
        if "objects" in vis:
            objs_raw = vis.get("objects")
            if not isinstance(objs_raw, list) or not objs_raw:
                raise ValueError(f"Expected non-empty 'objects' list in {vp}")
            for idx, entry in enumerate(objs_raw):
                if not isinstance(entry, dict):
                    raise ValueError(f"Malformed objects[{idx}] in {vp}: expected dict, got {type(entry).__name__}")
            objs = objs_raw
        else:
            objs = [vis]

        for oi, obj in enumerate(objs):
            role_coords: dict[str, tuple[str, np.ndarray]] = {}
            # Resolve optional object body id for collision exclusion during grasp-contact IK check
            obj_bid = -1
            for name_key in ("body_name", "mujoco_body", "object_name", "name"):
                nm = obj.get(name_key)
                if isinstance(nm, str) and nm:
                    cand_bid = mj.mj_name2id(m, mj.mjtObj.mjOBJ_BODY, nm)
                    if cand_bid >= 0:
                        obj_bid = int(cand_bid)
                        break
            for key, role in (
                ("source_xyz", "src"), ("src_xyz", "src"), ("start_xyz", "src"),
                ("destination_xyz", "dst"), ("dst_xyz", "dst"), ("goal_xyz", "dst"),
            ):
                if key not in obj:
                    continue
                val = obj[key]
                if (
                    val is None
                    or (not isinstance(val, (list, tuple)))
                    or len(val) != 3
                    or any(isinstance(c, bool) for c in val)
                ):
                    raise ValueError(f"Malformed or null 3D coordinate for {key}: {val!r}")
                try:
                    raw_xyz = np.array([float(val[0]), float(val[1]), float(val[2])], dtype=np.float64)
                except (TypeError, ValueError, OverflowError) as exc:
                    raise ValueError(f"Non-numeric coordinate for {key}: {val!r}") from exc
                if not np.all(np.isfinite(raw_xyz)):
                    raise ValueError(f"Non-finite coordinate for {key}: {val!r}")
                if role in role_coords:
                    prev_key, prev_xyz = role_coords[role]
                    if float(np.linalg.norm(raw_xyz - prev_xyz)) > 1e-4:
                        raise ValueError(
                            f"Conflicting duplicate {role} coordinates ({prev_key}={prev_xyz.tolist()} vs {key}={raw_xyz.tolist()})"
                        )
                    continue
                role_coords[role] = (key, raw_xyz)
                # Test EXACT raw source_xyz / destination_xyz (hover_z_m=0.0) PLUS z + 0.08m above-object hover
                _append_target_with_hover(
                    pts,
                    f"vision_{oi}_{role}",
                    raw_xyz,
                    hover_z_m=0.0,
                    include_above_hover=include_above_hover,
                    above_hover_z_m=above_hover_z_m,
                    target_bid=obj_bid,
                )
            if not role_coords:
                raise ValueError(f"objects[{oi}] in {vp} contained no valid 3D target coordinates")
        if not pts:
            raise ValueError(f"vision_json {vp} contained no valid 3D target coordinates")
        return pts

    # Fallback (Stage 2f without vision_json): all movable non-robot free bodies
    for jid in range(m.njnt):
        if int(m.jnt_type[jid]) != int(mj.mjtJoint.mjJNT_FREE):
            continue
        bid = int(m.jnt_bodyid[jid])
        if bid == kin.root_bid:
            continue
        bn = mj.mj_id2name(m, mj.mjtObj.mjOBJ_BODY, bid) or f"free_{bid}"
        if "pelvis" in bn.lower():
            continue
        raw_p = d.xpos[bid].copy()
        if not np.all(np.isfinite(raw_p)):
            raise ValueError(f"Non-finite free body position for {bn}: {raw_p.tolist()}")
        _append_target_with_hover(
            pts,
            f"free_{bn}",
            raw_p,
            hover_z_m=hover_z_m,
            include_above_hover=include_above_hover,
            above_hover_z_m=above_hover_z_m,
            target_bid=bid,
        )
    return pts


@dataclass
class _GeomCheckCache:
    """Per-model precomputed geometry partitions and world AABBs for fast exact broad-phase culling."""
    robot_gids: list[int]
    robot_gids_arr: np.ndarray
    robot_body_ids: np.ndarray
    gripper_bids: set[int]
    base_bodies: set[int]
    free_bids: set[int]
    free_anc: dict[int, int]
    free_body_aabbs: dict[int, tuple[np.ndarray, np.ndarray]]
    self_i1: np.ndarray
    self_i2: np.ndarray
    self_g1: np.ndarray
    self_g2: np.ndarray
    static_fin_ids: np.ndarray
    static_fin_mn_pad: np.ndarray
    static_fin_mx_pad: np.ndarray
    static_planes: list[tuple[int, np.ndarray, np.ndarray, np.ndarray]]
    free_fin_ids: np.ndarray
    free_fin_anc: np.ndarray
    free_fin_mn_pad: np.ndarray
    free_fin_mx_pad: np.ndarray
    free_planes: list[tuple[int, int, np.ndarray, np.ndarray, np.ndarray]]
    support_fin_ids: np.ndarray
    support_fin_mn_pad: np.ndarray
    support_fin_mx_pad: np.ndarray
    support_planes: list[tuple[int, np.ndarray, np.ndarray, np.ndarray]]


def _select_robot_check_gids(m: mj.MjModel, robot_bodies: set[int]) -> list[int]:
    """Return ALL non-plane robot geoms (zero visual omission), ordered collidable-first.

    Never discards any visual-only geom (whether on the same body as a collision geom or on a
    welded child body), ensuring protruding visual geometry is always checked. Ordering active
    collision primitives/hulls ahead of high-poly decorative visual meshes allows sound
    branch-and-bound early exit to reject colliding poses cheaply without omitting any geom.
    """
    plane_t = int(mj.mjtGeom.mjGEOM_PLANE)
    mesh_t = int(mj.mjtGeom.mjGEOM_MESH)
    gids = [
        gi for gi in range(m.ngeom)
        if int(m.geom_bodyid[gi]) in robot_bodies
        and int(m.geom_type[gi]) != plane_t
    ]
    def _sort_key(gi: int) -> tuple[int, int, int]:
        is_vis_only = 1 if (int(m.geom_contype[gi]) == 0 and int(m.geom_conaffinity[gi]) == 0) else 0
        if int(m.geom_type[gi]) == mesh_t:
            mid = int(m.geom_dataid[gi])
            vnum = int(m.mesh_vertnum[mid]) if mid >= 0 else 0
        else:
            vnum = 0
        return (is_vis_only, vnum, gi)

    gids.sort(key=_sort_key)
    return gids


def _vec_geom_world_aabb(
    m: mj.MjModel,
    d: mj.MjData,
    gids_arr: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute conservative world AABBs (c_w, h_w, mn, mx) for finite geoms using m.geom_aabb.

    Any HFIELD or geom with non-finite/negative local AABB is marked uncullable (-inf..+inf).
    """
    n = int(gids_arr.shape[0])
    if n == 0:
        empty = np.zeros((0, 3), dtype=np.float64)
        return empty, empty, empty, empty
    aabb_all = np.asarray(m.geom_aabb, dtype=np.float64).reshape(m.ngeom, 6)
    aabb = aabb_all[gids_arr]
    pos = d.geom_xpos[gids_arr]
    R = d.geom_xmat[gids_arr].reshape(n, 3, 3)
    c_w = pos + np.einsum("nij,nj->ni", R, aabb[:, :3])
    h_w = np.einsum("nij,nj->ni", np.abs(R), aabb[:, 3:])
    mn = c_w - h_w
    mx = c_w + h_w
    # Conservative fail-safe for HFIELD, PLANE, or non-finite/invalid local AABBs: never cull
    gtypes = m.geom_type[gids_arr]
    bad = (
        (gtypes == int(mj.mjtGeom.mjGEOM_HFIELD))
        | (gtypes == int(mj.mjtGeom.mjGEOM_PLANE))
        | (~np.all(np.isfinite(aabb), axis=1))
        | (~np.all(np.isfinite(pos), axis=1))
        | np.any(aabb[:, 3:] < 0.0, axis=1)
    )
    if np.any(bad):
        h_w[bad] = float("inf")
        mn[bad] = float("-inf")
        mx[bad] = float("inf")
    return c_w, h_w, mn, mx


def _plane_aabb_clearly_separated(
    c_w: np.ndarray,
    h_w: np.ndarray,
    plane_pos: np.ndarray,
    plane_normal: np.ndarray,
    abs_plane_normal: np.ndarray,
    margin: float = BROADPHASE_MARGIN_M,
) -> bool:
    """Exact analytical half-space separation test: min_{x in AABB} n.(x - p_plane) > margin."""
    if not (np.all(np.isfinite(c_w)) and np.all(np.isfinite(h_w))):
        return False
    min_signed = float(np.dot(plane_normal, c_w - plane_pos) - np.dot(abs_plane_normal, h_w))
    return bool(math.isfinite(min_signed) and min_signed > margin)


def _build_self_collision_pair_arrays(
    m: mj.MjModel,
    robot_gids: list[int],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Pre-filter non-adjacent, non-welded, non-excluded robot self-collision geom pairs."""
    excluded_pairs: set[tuple[int, int]] = set()
    for ei in range(m.nexclude):
        sig = int(m.exclude_signature[ei])
        eb1 = sig >> 16
        eb2 = sig & 0xFFFF
        excluded_pairs.add((min(eb1, eb2), max(eb1, eb2)))

    i1_list: list[int] = []
    i2_list: list[int] = []
    g1_list: list[int] = []
    g2_list: list[int] = []
    n_rg = len(robot_gids)
    for i in range(n_rg):
        g1 = robot_gids[i]
        b1 = int(m.geom_bodyid[g1])
        w1 = int(m.body_weldid[b1])
        p1 = int(m.body_parentid[b1])
        for j in range(i + 1, n_rg):
            g2 = robot_gids[j]
            b2 = int(m.geom_bodyid[g2])
            if b1 == b2 or w1 == int(m.body_weldid[b2]):
                continue
            if p1 == b2 or int(m.body_parentid[b2]) == b1:
                continue
            if (min(b1, b2), max(b1, b2)) in excluded_pairs:
                continue
            i1_list.append(i)
            i2_list.append(j)
            g1_list.append(g1)
            g2_list.append(g2)
    return (
        np.asarray(i1_list, dtype=np.int32),
        np.asarray(i2_list, dtype=np.int32),
        np.asarray(g1_list, dtype=np.int32),
        np.asarray(g2_list, dtype=np.int32),
    )


def _build_geom_check_cache(
    m: mj.MjModel,
    d: mj.MjData,
    kin: ArmKinematics,
    robot_bodies: set[int],
    support_gids: set[int],
) -> _GeomCheckCache:
    """Build per-model broad-phase cache for _measure_t0_contacts and _is_ik_pose_collision_free."""
    plane_t = int(mj.mjtGeom.mjGEOM_PLANE)
    robot_gids = _select_robot_check_gids(m, robot_bodies)
    robot_gids_arr = np.asarray(robot_gids, dtype=np.int32)
    robot_body_ids = np.asarray([int(m.geom_bodyid[g]) for g in robot_gids], dtype=np.int32)

    last_bid = int(m.jnt_bodyid[kin.arm_jids[-1]])
    gripper_bids = _find_robot_subtree(m, last_bid)
    base_bodies = _collect_fixed_base_bodies(m, kin)
    free_bids = {
        int(m.jnt_bodyid[jid])
        for jid in range(m.njnt)
        if int(m.jnt_type[jid]) == int(mj.mjtJoint.mjJNT_FREE)
    }
    free_anc = {bi: _get_free_ancestor_bid(m, bi) for bi in range(m.nbody)}

    # Precompute per-free-body world AABB for O(1) target_bid lookup during IK pose checks
    free_body_aabbs: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    for fb in sorted(free_bids):
        if fb in robot_bodies:
            continue
        fgids = [g for g in range(m.ngeom) if free_anc.get(int(m.geom_bodyid[g]), -1) == fb]
        if not fgids:
            continue
        mns, mxs = zip(*(_geom_world_aabb(m, d, g) for g in fgids))
        free_body_aabbs[fb] = (np.min(mns, axis=0), np.max(mxs, axis=0))

    self_i1, self_i2, self_g1, self_g2 = _build_self_collision_pair_arrays(m, robot_gids)

    static_fin: list[int] = []
    static_planes: list[tuple[int, np.ndarray, np.ndarray, np.ndarray]] = []
    free_fin: list[int] = []
    free_fin_anc_list: list[int] = []
    free_planes: list[tuple[int, int, np.ndarray, np.ndarray, np.ndarray]] = []
    support_fin: list[int] = []
    support_planes: list[tuple[int, np.ndarray, np.ndarray, np.ndarray]] = []

    for gi in range(m.ngeom):
        bi = int(m.geom_bodyid[gi])
        is_plane = int(m.geom_type[gi]) == plane_t
        if gi in support_gids:
            if is_plane:
                n = d.geom_xmat[gi].reshape(3, 3)[:, 2].copy()
                support_planes.append((gi, d.geom_xpos[gi].copy(), n, np.abs(n)))
            else:
                support_fin.append(gi)
            continue
        if bi in robot_bodies:
            continue
        if int(m.geom_contype[gi]) == 0 and int(m.geom_conaffinity[gi]) == 0:
            continue
        fa = free_anc.get(bi, -1)
        if fa >= 0:
            if is_plane:
                n = d.geom_xmat[gi].reshape(3, 3)[:, 2].copy()
                free_planes.append((gi, fa, d.geom_xpos[gi].copy(), n, np.abs(n)))
            else:
                free_fin.append(gi)
                free_fin_anc_list.append(fa)
        else:
            if is_plane:
                n = d.geom_xmat[gi].reshape(3, 3)[:, 2].copy()
                static_planes.append((gi, d.geom_xpos[gi].copy(), n, np.abs(n)))
            else:
                static_fin.append(gi)

    static_fin_ids = np.asarray(static_fin, dtype=np.int32)
    _, _, s_mn, s_mx = _vec_geom_world_aabb(m, d, static_fin_ids)
    free_fin_ids = np.asarray(free_fin, dtype=np.int32)
    _, _, f_mn, f_mx = _vec_geom_world_aabb(m, d, free_fin_ids)
    support_fin_ids = np.asarray(support_fin, dtype=np.int32)
    _, _, sp_mn, sp_mx = _vec_geom_world_aabb(m, d, support_fin_ids)

    return _GeomCheckCache(
        robot_gids=robot_gids,
        robot_gids_arr=robot_gids_arr,
        robot_body_ids=robot_body_ids,
        gripper_bids=gripper_bids,
        base_bodies=base_bodies,
        free_bids=free_bids,
        free_anc=free_anc,
        free_body_aabbs=free_body_aabbs,
        self_i1=self_i1,
        self_i2=self_i2,
        self_g1=self_g1,
        self_g2=self_g2,
        static_fin_ids=static_fin_ids,
        static_fin_mn_pad=s_mn - BROADPHASE_MARGIN_M,
        static_fin_mx_pad=s_mx + BROADPHASE_MARGIN_M,
        static_planes=static_planes,
        free_fin_ids=free_fin_ids,
        free_fin_anc=np.asarray(free_fin_anc_list, dtype=np.int32),
        free_fin_mn_pad=f_mn - BROADPHASE_MARGIN_M,
        free_fin_mx_pad=f_mx + BROADPHASE_MARGIN_M,
        free_planes=free_planes,
        support_fin_ids=support_fin_ids,
        support_fin_mn_pad=sp_mn - BROADPHASE_MARGIN_M,
        support_fin_mx_pad=sp_mx + BROADPHASE_MARGIN_M,
        support_planes=support_planes,
    )


def _max_robot_self_geom_pen_mm(
    m: mj.MjModel,
    d: mj.MjData,
    robot_gids: list[int],
    *,
    cache: _GeomCheckCache | None = None,
    robot_mn: np.ndarray | None = None,
    robot_mx: np.ndarray | None = None,
    deadline_monotonic: float | None = None,
    early_exit_above_mm: float | None = None,
) -> float:
    """Exact mj_geomDistance self-collision check over all non-adjacent, non-excluded robot geom pairs.

    Uses exact world-AABB broad-phase culling before invoking mj_geomDistance, catching visual-only
    (contype=conaffinity=0) robot self-intersections omitted by active d.contact while respecting
    same-body, welded-body (body_weldid), adjacent parent-child joint bodies, and <contact><exclude>.
    Fails closed by returning `float('inf')` if `deadline_monotonic` expires during enumeration.
    """
    if deadline_monotonic is not None and time.monotonic() >= deadline_monotonic:
        return float("inf")
    if cache is not None:
        i1, i2 = cache.self_i1, cache.self_i2
        g1_arr, g2_arr = cache.self_g1, cache.self_g2
        gids_arr = cache.robot_gids_arr
    else:
        if len(robot_gids) < 2:
            return 0.0
        i1, i2, g1_arr, g2_arr = _build_self_collision_pair_arrays(m, robot_gids)
        gids_arr = np.asarray(robot_gids, dtype=np.int32)

    if i1.shape[0] == 0:
        return 0.0

    if robot_mn is None or robot_mx is None:
        _, _, robot_mn, robot_mx = _vec_geom_world_aabb(m, d, gids_arr)

    ov = np.all(
        (robot_mn[i1] <= robot_mx[i2] + BROADPHASE_MARGIN_M)
        & (robot_mx[i1] + BROADPHASE_MARGIN_M >= robot_mn[i2]),
        axis=1,
    )
    hits = np.flatnonzero(ov)
    if hits.shape[0] == 0:
        return 0.0

    max_self_pen_mm = 0.0
    fromto = np.zeros(6, dtype=np.float64)
    for hi, k in enumerate(hits):
        if deadline_monotonic is not None and (hi & 7) == 0 and time.monotonic() >= deadline_monotonic:
            return float("inf")
        dist = float(mj.mj_geomDistance(m, d, int(g1_arr[k]), int(g2_arr[k]), 0.02, fromto))
        if dist < 0.0:
            pen_mm = -dist * 1000.0
            if pen_mm > max_self_pen_mm:
                max_self_pen_mm = pen_mm
                if early_exit_above_mm is not None and max_self_pen_mm > early_exit_above_mm:
                    return float(max_self_pen_mm)
    if deadline_monotonic is not None and time.monotonic() >= deadline_monotonic:
        return float("inf")
    return max_self_pen_mm


def _is_ik_pose_collision_free(
    m: mj.MjModel,
    d: mj.MjData,
    kin: ArmKinematics,
    robot_bodies: set[int],
    support_gids: set[int],
    target_xyz: np.ndarray,
    *,
    is_hover: bool = False,
    target_bid: int = -1,
    max_pen_mm: float = MAX_INIT_PEN_MM,
    support_top_z: float | None = None,
    cache: _GeomCheckCache | None = None,
    early_exit_above_mm: float | None = None,
    deadline_monotonic: float | None = None,
) -> tuple[bool, float]:
    """Strictly check robot self-collision, robot-vs-scene/tabletop contacts, and exact mj_geomDistance
    against ALL non-support static fixtures AND ALL non-target free objects (even for visual-only arm geoms).

    When `early_exit_above_mm` is set, the effective cutoff is clamped to `>= max_pen_mm` so early
    exit can only fire on poses that are already strictly colliding (`> max_pen_mm`), returning a
    sound lower bound on penetration. If `deadline_monotonic` expires mid-check, fails closed with
    `(False, inf)`.
    """
    del support_top_z  # No unbounded near-tabletop penetration exemption!
    if deadline_monotonic is not None and time.monotonic() >= deadline_monotonic:
        return False, float("inf")
    # Kinematic + collision pass populates exact geom_xpos/geom_xmat and d.contact identically to
    # mj_forward while avoiding an expensive full constraint/LCP dynamics solve on every IK restart.
    mj.mj_kinematics(m, d)
    mj.mj_comPos(m, d)
    mj.mj_collision(m, d)

    c_obj = cache if cache is not None else _build_geom_check_cache(m, d, kin, robot_bodies, support_gids)
    gripper_bids = c_obj.gripper_bids
    free_bids = c_obj.free_bids
    free_anc = c_obj.free_anc
    exit_lim = max(float(max_pen_mm), float(early_exit_above_mm)) if early_exit_above_mm is not None else None

    # Identify at most ONE explicit target free body allowed to touch gripper_bids when grasping (not hovering)
    allowed_target_bid = -1
    if not is_hover:
        if target_bid >= 0 and target_bid in free_bids and target_bid not in robot_bodies:
            allowed_target_bid = int(target_bid)
        else:
            best_fb = -1
            best_fb_d = 0.02
            for fb, (mn, mx) in c_obj.free_body_aabbs.items():
                clamped = np.minimum(np.maximum(target_xyz, mn), mx)
                dist = float(np.linalg.norm(target_xyz - clamped))
                if dist < best_fb_d:
                    best_fb_d = dist
                    best_fb = fb
            allowed_target_bid = best_fb

    max_pose_pen_mm = 0.0
    # 1. Active MuJoCo contacts (robot self-collision + robot-vs-tabletop + robot-vs-walls + robot-vs-other-objects)
    for ci in range(d.ncon):
        c = d.contact[ci]
        if float(c.dist) >= 0.0:
            continue
        g1, g2 = int(c.geom1), int(c.geom2)
        b1, b2 = int(m.geom_bodyid[g1]), int(m.geom_bodyid[g2])
        r1, r2 = (b1 in robot_bodies), (b2 in robot_bodies)
        if not (r1 or r2):
            continue
        fa1, fa2 = free_anc.get(b1, -1), free_anc.get(b2, -1)
        if allowed_target_bid >= 0 and (
            (b1 in gripper_bids and fa2 == allowed_target_bid)
            or (b2 in gripper_bids and fa1 == allowed_target_bid)
        ):
            continue
        pen_mm = -float(c.dist) * 1000.0
        if pen_mm > max_pose_pen_mm:
            max_pose_pen_mm = pen_mm
            if exit_lim is not None and max_pose_pen_mm > exit_lim:
                return False, float(max_pose_pen_mm)

    # 2. Exact signed distance (mj_geomDistance) with conservative AABB/plane broad-phase culling
    rob_c, rob_h, rob_mn, rob_mx = _vec_geom_world_aabb(m, d, c_obj.robot_gids_arr)
    fromto = np.zeros(6, dtype=np.float64)
    has_static_fin = c_obj.static_fin_ids.shape[0] > 0
    has_free_fin = c_obj.free_fin_ids.shape[0] > 0
    has_sup_fin = c_obj.support_fin_ids.shape[0] > 0

    dist_calls = 0
    for ri, rg in enumerate(c_obj.robot_gids):
        if deadline_monotonic is not None and (ri & 7) == 0 and time.monotonic() >= deadline_monotonic:
            return False, float("inf")
        rb_i = int(c_obj.robot_body_ids[ri])
        rmn = rob_mn[ri]
        rmx = rob_mx[ri]
        rc_i = rob_c[ri]
        rh_i = rob_h[ri]

        if has_static_fin:
            mask = (
                (rmx[0] >= c_obj.static_fin_mn_pad[:, 0]) & (rmn[0] <= c_obj.static_fin_mx_pad[:, 0])
                & (rmx[1] >= c_obj.static_fin_mn_pad[:, 1]) & (rmn[1] <= c_obj.static_fin_mx_pad[:, 1])
                & (rmx[2] >= c_obj.static_fin_mn_pad[:, 2]) & (rmn[2] <= c_obj.static_fin_mx_pad[:, 2])
            )
            for sg in c_obj.static_fin_ids[mask]:
                if deadline_monotonic is not None and (dist_calls & 7) == 0 and time.monotonic() >= deadline_monotonic:
                    return False, float("inf")
                dist_calls += 1
                dist = float(mj.mj_geomDistance(m, d, rg, int(sg), 0.02, fromto))
                if dist < 0.0:
                    pen_mm = -dist * 1000.0
                    if pen_mm > max_pose_pen_mm:
                        max_pose_pen_mm = pen_mm
                        if exit_lim is not None and max_pose_pen_mm > exit_lim:
                            return False, float(max_pose_pen_mm)
        for sg, pp, pn, pan in c_obj.static_planes:
            if _plane_aabb_clearly_separated(rc_i, rh_i, pp, pn, pan):
                continue
            if deadline_monotonic is not None and (dist_calls & 7) == 0 and time.monotonic() >= deadline_monotonic:
                return False, float("inf")
            dist_calls += 1
            dist = float(mj.mj_geomDistance(m, d, rg, sg, 0.02, fromto))
            if dist < 0.0:
                pen_mm = -dist * 1000.0
                if pen_mm > max_pose_pen_mm:
                    max_pose_pen_mm = pen_mm
                    if exit_lim is not None and max_pose_pen_mm > exit_lim:
                        return False, float(max_pose_pen_mm)

        in_grip = rb_i in gripper_bids
        if has_free_fin:
            mask = (
                (rmx[0] >= c_obj.free_fin_mn_pad[:, 0]) & (rmn[0] <= c_obj.free_fin_mx_pad[:, 0])
                & (rmx[1] >= c_obj.free_fin_mn_pad[:, 1]) & (rmn[1] <= c_obj.free_fin_mx_pad[:, 1])
                & (rmx[2] >= c_obj.free_fin_mn_pad[:, 2]) & (rmn[2] <= c_obj.free_fin_mx_pad[:, 2])
            )
            for fi in np.flatnonzero(mask):
                if allowed_target_bid >= 0 and in_grip and int(c_obj.free_fin_anc[fi]) == allowed_target_bid:
                    continue
                if deadline_monotonic is not None and (dist_calls & 7) == 0 and time.monotonic() >= deadline_monotonic:
                    return False, float("inf")
                dist_calls += 1
                dist = float(mj.mj_geomDistance(m, d, rg, int(c_obj.free_fin_ids[fi]), 0.02, fromto))
                if dist < 0.0:
                    pen_mm = -dist * 1000.0
                    if pen_mm > max_pose_pen_mm:
                        max_pose_pen_mm = pen_mm
                        if exit_lim is not None and max_pose_pen_mm > exit_lim:
                            return False, float(max_pose_pen_mm)
        for fg, fa, pp, pn, pan in c_obj.free_planes:
            if allowed_target_bid >= 0 and in_grip and fa == allowed_target_bid:
                continue
            if _plane_aabb_clearly_separated(rc_i, rh_i, pp, pn, pan):
                continue
            if deadline_monotonic is not None and (dist_calls & 7) == 0 and time.monotonic() >= deadline_monotonic:
                return False, float("inf")
            dist_calls += 1
            dist = float(mj.mj_geomDistance(m, d, rg, fg, 0.02, fromto))
            if dist < 0.0:
                pen_mm = -dist * 1000.0
                if pen_mm > max_pose_pen_mm:
                    max_pose_pen_mm = pen_mm
                    if exit_lim is not None and max_pose_pen_mm > exit_lim:
                        return False, float(max_pose_pen_mm)

        if has_sup_fin:
            mask = (
                (rmx[0] >= c_obj.support_fin_mn_pad[:, 0]) & (rmn[0] <= c_obj.support_fin_mx_pad[:, 0])
                & (rmx[1] >= c_obj.support_fin_mn_pad[:, 1]) & (rmn[1] <= c_obj.support_fin_mx_pad[:, 1])
                & (rmx[2] >= c_obj.support_fin_mn_pad[:, 2]) & (rmn[2] <= c_obj.support_fin_mx_pad[:, 2])
            )
            for spg in c_obj.support_fin_ids[mask]:
                if deadline_monotonic is not None and (dist_calls & 7) == 0 and time.monotonic() >= deadline_monotonic:
                    return False, float("inf")
                dist_calls += 1
                dist = float(mj.mj_geomDistance(m, d, rg, int(spg), 0.02, fromto))
                if dist < 0.0:
                    pen_mm = -dist * 1000.0
                    if pen_mm > max_pose_pen_mm:
                        max_pose_pen_mm = pen_mm
                        if exit_lim is not None and max_pose_pen_mm > exit_lim:
                            return False, float(max_pose_pen_mm)
        for spg, pp, pn, pan in c_obj.support_planes:
            if _plane_aabb_clearly_separated(rc_i, rh_i, pp, pn, pan):
                continue
            if deadline_monotonic is not None and (dist_calls & 7) == 0 and time.monotonic() >= deadline_monotonic:
                return False, float("inf")
            dist_calls += 1
            dist = float(mj.mj_geomDistance(m, d, rg, spg, 0.02, fromto))
            if dist < 0.0:
                pen_mm = -dist * 1000.0
                if pen_mm > max_pose_pen_mm:
                    max_pose_pen_mm = pen_mm
                    if exit_lim is not None and max_pose_pen_mm > exit_lim:
                        return False, float(max_pose_pen_mm)

    # 3. Exact signed distance for non-adjacent, non-excluded robot self-collisions (incl. visual-only links)
    if deadline_monotonic is not None and time.monotonic() >= deadline_monotonic:
        return False, float("inf")
    self_pen_mm = _max_robot_self_geom_pen_mm(
        m, d, c_obj.robot_gids, cache=c_obj, robot_mn=rob_mn, robot_mx=rob_mx,
        deadline_monotonic=deadline_monotonic, early_exit_above_mm=exit_lim,
    )
    if (not math.isfinite(self_pen_mm)) or (deadline_monotonic is not None and time.monotonic() >= deadline_monotonic):
        return False, float("inf")
    if self_pen_mm > max_pose_pen_mm:
        max_pose_pen_mm = self_pen_mm

    return bool(max_pose_pen_mm <= max_pen_mm), float(max_pose_pen_mm)


def _solve_dls_position_ik_core(
    m: mj.MjModel,
    d: mj.MjData,
    kin: ArmKinematics,
    target_xyz: np.ndarray,
    *,
    max_iters: int = 50,
    damping: float = 0.03,
    check_collision: bool = False,
    robot_bodies: set[int] | None = None,
    support_gids: set[int] | None = None,
    support_top_z: float | None = None,
    reach_tol_m: float = 0.025,
    is_hover: bool = False,
    target_bid: int = -1,
    cache: _GeomCheckCache | None = None,
    deadline_monotonic: float | None = None,
) -> tuple[float, bool, float]:
    """Multi-start DLS position IK respecting m.jnt_range; optionally checks collision-free static IK poses."""
    target_arr = np.asarray(target_xyz, dtype=np.float64)
    if target_arr.shape != (3,) or not np.all(np.isfinite(target_arr)):
        return float("inf"), False, 0.0
    if deadline_monotonic is not None and time.monotonic() >= deadline_monotonic:
        return float("inf"), False, 0.0

    q0 = d.qpos.copy()
    dof_cols = [int(m.jnt_dofadr[jid]) for jid in kin.arm_jids]
    q_adrs = [int(m.jnt_qposadr[jid]) for jid in kin.arm_jids]
    los = np.array([float(m.jnt_range[jid, 0]) if m.jnt_range[jid, 1] > m.jnt_range[jid, 0] else -math.pi for jid in kin.arm_jids])
    his = np.array([float(m.jnt_range[jid, 1]) if m.jnt_range[jid, 1] > m.jnt_range[jid, 0] else math.pi for jid in kin.arm_jids])
    mids = 0.5 * (los + his)

    # Yaw-equivariant pan seed (relative to root body orientation so Phase A == Phase B)
    R_root = d.xmat[kin.root_bid].reshape(3, 3)
    base_yaw = math.atan2(float(R_root[1, 0]), float(R_root[0, 0]))
    pan_axis_z = float(m.jnt_axis[kin.arm_jids[0], 2])
    pan_sign = -1.0 if pan_axis_z < -0.5 else 1.0

    seeds = [
        np.clip(np.array([q0[qa] for qa in q_adrs], dtype=np.float64), los, his),
        mids.copy(),
    ]
    pan_seed = mids.copy()
    rel_xy = target_arr[:2] - kin.base_pos[:2]
    if np.linalg.norm(rel_xy) > 1e-4:
        rel_ang = _wrap_pi(math.atan2(float(rel_xy[1]), float(rel_xy[0])) - base_yaw) * pan_sign
        pan_seed[0] = float(np.clip(rel_ang, los[0], his[0]))
    seeds.append(pan_seed)

    if len(kin.arm_jids) >= 3:
        # Bent-elbow elbow-up / elbow-down seeds escape the straight-arm (elbow=0) singularity
        # identically in both Phase A and Phase B, and give collision-checked IK alternate branches.
        for lift_f, elbow_f in ((0.30, 0.72), (0.70, 0.28)):
            alt = pan_seed.copy()
            alt[1] = float(los[1] + lift_f * (his[1] - los[1]))
            alt[2] = float(los[2] + elbow_f * (his[2] - los[2]))
            seeds.append(alt)

    jacp = np.zeros((3, m.nv), dtype=np.float64)
    best_raw_err = float("inf")
    best_cf_err = float("inf")
    best_cf_pen = 0.0
    min_coll_pen = float("inf")
    rb = robot_bodies if robot_bodies is not None else (_find_robot_subtree(m, kin.root_bid) if check_collision else set())
    sg = support_gids if support_gids is not None else set()
    pose_cache = cache if (cache is not None or not check_collision) else _build_geom_check_cache(m, d, kin, rb, sg)

    damp2 = float(damping * damping)
    damp_eye = damp2 * np.eye(3, dtype=np.float64)
    tx, ty, tz = float(target_arr[0]), float(target_arr[1]), float(target_arr[2])
    los_list = los.tolist()
    his_list = his.tolist()
    tip_bid = kin.tip_bid
    early_stop_m = min(0.004, 0.5 * float(reach_tol_m)) if reach_tol_m > 0.0 else 0.004
    restart_stop_m = min(0.008, float(reach_tol_m)) if reach_tol_m > 0.0 else 0.008

    def _run_dls(seed_q: np.ndarray, active_k: int) -> tuple[float, np.ndarray | None]:
        d.qpos[:] = q0
        for k, qa in enumerate(q_adrs):
            v = float(seed_q[k])
            lo_k = los_list[k]
            hi_k = his_list[k]
            d.qpos[qa] = lo_k if v < lo_k else (hi_k if v > hi_k else v)
        s_best_err = float("inf")
        s_best_q: np.ndarray | None = None
        act_dofs = dof_cols[:active_k]
        act_qadrs = q_adrs[:active_k]
        for it in range(max_iters):
            if deadline_monotonic is not None and (it & 7) == 0 and time.monotonic() >= deadline_monotonic:
                break
            mj.mj_kinematics(m, d)
            mj.mj_comPos(m, d)
            tip = d.xpos[tip_bid]
            t0, t1, t2 = float(tip[0]), float(tip[1]), float(tip[2])
            if not (math.isfinite(t0) and math.isfinite(t1) and math.isfinite(t2)):
                break
            ex, ey, ez = tx - t0, ty - t1, tz - t2
            en = math.sqrt(ex * ex + ey * ey + ez * ez)
            if en < s_best_err:
                s_best_err = en
                if check_collision:
                    s_best_q = d.qpos.copy()
            if en < early_stop_m:
                break
            jacp.fill(0.0)
            mj.mj_jacBody(m, d, jacp, None, tip_bid)
            J = jacp[:, act_dofs]
            jjt = J @ J.T
            a00 = float(jjt[0, 0]) + damp2
            a01 = float(jjt[0, 1])
            a02 = float(jjt[0, 2])
            a11 = float(jjt[1, 1]) + damp2
            a12 = float(jjt[1, 2])
            a22 = float(jjt[2, 2]) + damp2
            # Scale-invariant 3x3 Cholesky SPD solve for (J J^T + damp^2 I) y = err,
            # falling back to np.linalg.solve if any pivot is non-positive or non-finite.
            solved = False
            y0 = y1 = y2 = 0.0
            if a00 > 0.0 and math.isfinite(a00):
                l00 = math.sqrt(a00)
                l10 = a01 / l00
                d1 = a11 - l10 * l10
                if d1 > 0.0 and math.isfinite(d1):
                    l11 = math.sqrt(d1)
                    l20 = a02 / l00
                    l21 = (a12 - l20 * l10) / l11
                    d2 = a22 - l20 * l20 - l21 * l21
                    if d2 > 0.0 and math.isfinite(d2):
                        l22 = math.sqrt(d2)
                        z0 = ex / l00
                        z1 = (ey - l10 * z0) / l11
                        z2 = (ez - l20 * z0 - l21 * z1) / l22
                        y2 = z2 / l22
                        y1 = (z1 - l21 * y2) / l11
                        y0 = (z0 - l10 * y1 - l20 * y2) / l00
                        if math.isfinite(y0) and math.isfinite(y1) and math.isfinite(y2):
                            solved = True
            if not solved:
                try:
                    y_vec = np.linalg.solve(jjt + damp_eye, np.array([ex, ey, ez], dtype=np.float64))
                except np.linalg.LinAlgError:
                    break
                y0, y1, y2 = float(y_vec[0]), float(y_vec[1]), float(y_vec[2])
                if not (math.isfinite(y0) and math.isfinite(y1) and math.isfinite(y2)):
                    break
            dq = J[0] * y0 + J[1] * y1 + J[2] * y2
            sq_norm = float(np.dot(dq, dq))
            if not math.isfinite(sq_norm):
                break
            if sq_norm > 0.1225:  # 0.35^2
                scale = 0.35 / math.sqrt(sq_norm)
                dq = dq * scale
            for k, qa in enumerate(act_qadrs):
                v = float(d.qpos[qa]) + float(dq[k])
                lo_k = los_list[k]
                hi_k = his_list[k]
                d.qpos[qa] = lo_k if v < lo_k else (hi_k if v > hi_k else v)
        return s_best_err, s_best_q

    for seed_q in seeds:
        if deadline_monotonic is not None and time.monotonic() >= deadline_monotonic:
            break
        seed_best_err, seed_best_q = _run_dls(seed_q, len(kin.arm_jids))
        if seed_best_err < best_raw_err:
            best_raw_err = seed_best_err
        if not check_collision:
            if best_raw_err < early_stop_m:
                break
            continue
        if seed_best_q is not None and seed_best_err <= reach_tol_m:
            d.qpos[:] = seed_best_q
            cf_ok, pose_pen_mm = _is_ik_pose_collision_free(
                m, d, kin, rb, sg, target_arr,
                is_hover=is_hover, target_bid=target_bid, support_top_z=support_top_z,
                cache=pose_cache,
                early_exit_above_mm=(max(MAX_INIT_PEN_MM, min_coll_pen) if math.isfinite(min_coll_pen) else None),
                deadline_monotonic=deadline_monotonic,
            )
            if cf_ok and seed_best_err < best_cf_err:
                best_cf_err = seed_best_err
                best_cf_pen = pose_pen_mm
                if best_cf_err < early_stop_m:
                    break
            elif not cf_ok and pose_pen_mm < min_coll_pen:
                min_coll_pen = pose_pen_mm

    # If the arm reached kinematically but initial seeds collided (e.g. unconstrained wrist/elbow posture),
    # run deterministic multi-start restarts (alternating fixed-wrist 3-DOF proximal solves & full-DOF solves)
    # to find a genuinely collision-free IK posture without any tabletop exemption.
    if (
        check_collision
        and (not math.isfinite(best_cf_err))
        and best_raw_err <= reach_tol_m
        and (deadline_monotonic is None or time.monotonic() < deadline_monotonic)
    ):
        restart_seeds: list[tuple[np.ndarray, int]] = []
        n_arm = len(kin.arm_jids)
        if n_arm >= 5:
            for wf_frac in (0.20, 0.50, 0.80):
                for wr_val in (0.0, 1.57, -1.57):
                    w_seed = pan_seed.copy()
                    w_seed[n_arm - 2] = float(los[n_arm - 2] + wf_frac * (his[n_arm - 2] - los[n_arm - 2]))
                    w_seed[n_arm - 1] = float(np.clip(wr_val, los[n_arm - 1], his[n_arm - 1]))
                    restart_seeds.append((w_seed, 3 if n_arm >= 6 else n_arm - 1))
        rng = np.random.default_rng(1217)
        for tr_i in range(24):
            sq = rng.uniform(los, his)
            if n_arm >= 6:
                act_k = 4 if tr_i % 3 == 0 else (3 if tr_i % 3 == 1 else n_arm)
            elif n_arm >= 5:
                act_k = 3 if tr_i % 2 == 0 else n_arm
            else:
                act_k = n_arm
            restart_seeds.append((sq, act_k))

        for r_seed, act_k in restart_seeds:
            if deadline_monotonic is not None and time.monotonic() >= deadline_monotonic:
                break
            s_err, s_q = _run_dls(r_seed, act_k)
            if s_err < best_raw_err:
                best_raw_err = s_err
            if s_q is not None and s_err <= reach_tol_m:
                d.qpos[:] = s_q
                cf_ok, pose_pen_mm = _is_ik_pose_collision_free(
                    m, d, kin, rb, sg, target_arr,
                    is_hover=is_hover, target_bid=target_bid, support_top_z=support_top_z,
                    cache=pose_cache,
                    early_exit_above_mm=(max(MAX_INIT_PEN_MM, min_coll_pen) if math.isfinite(min_coll_pen) else None),
                    deadline_monotonic=deadline_monotonic,
                )
                if cf_ok and s_err < best_cf_err:
                    best_cf_err = s_err
                    best_cf_pen = pose_pen_mm
                    if best_cf_err <= restart_stop_m:
                        break
                if (not cf_ok) and pose_pen_mm < min_coll_pen:
                    min_coll_pen = pose_pen_mm

    d.qpos[:] = q0
    mj.mj_kinematics(m, d)
    mj.mj_comPos(m, d)
    mj.mj_camlight(m, d)
    if check_collision:
        mj.mj_collision(m, d)

    if not check_collision:
        return float(best_raw_err), True, 0.0
    if math.isfinite(best_cf_err):
        return float(best_cf_err), True, float(best_cf_pen)
    if best_raw_err <= reach_tol_m:
        return float(best_raw_err), False, float(min_coll_pen if math.isfinite(min_coll_pen) else 0.0)
    return float(best_raw_err), False, 0.0


def solve_dls_position_ik(
    m: mj.MjModel,
    d: mj.MjData,
    kin: ArmKinematics,
    target_xyz: np.ndarray,
    *,
    max_iters: int = 50,
    damping: float = 0.03,
    deadline_monotonic: float | None = None,
) -> float:
    """Multi-start damped-least-squares position IK respecting exact m.jnt_range; returns best error (m)."""
    err_m, _, _ = _solve_dls_position_ik_core(
        m, d, kin, target_xyz,
        max_iters=max_iters, damping=damping, check_collision=False,
        deadline_monotonic=deadline_monotonic,
    )
    return float(err_m)


def measure_reachability(
    m: mj.MjModel,
    d: mj.MjData,
    kin: ArmKinematics,
    targets: list[dict[str, Any]],
    *,
    reach_tol_mm: float = 25.0,
    check_pose_collisions: bool = True,
    robot_bodies: set[int] | None = None,
    support_gids: set[int] | None = None,
    support_top_z: float | None = None,
    cache: _GeomCheckCache | None = None,
    deadline_monotonic: float | None = None,
    require_all_reachable: bool = False,
    must_reach_indices: tuple[int, ...] = (),
    must_kin_reach_indices: tuple[int, ...] = (),
    abort_if_partial_worse_than_mm: float | None = None,
    target_order: list[int] | None = None,
) -> dict[str, Any]:
    """Evaluate DLS IK reachability (and optional static IK pose collision clearance) across all targets."""
    rb = robot_bodies if robot_bodies is not None else _find_robot_subtree(m, kin.root_bid)
    sup_z = support_top_z
    if (support_gids is None or sup_z is None) and check_pose_collisions:
        br, bz_lo, _, _ = _compute_base_footprint(m, d, kin)
        sup_tmp = _find_support_surface(m, d, kin, rb, br, base_z_lo=bz_lo)
        sg = set(support_gids) if support_gids is not None else (set(sup_tmp["all_support_gids"]) if sup_tmp is not None else set())
        if sup_z is None and sup_tmp is not None:
            sup_z = float(sup_tmp["top_z"])
    else:
        sg = set(support_gids) if support_gids is not None else set()

    pose_cache = cache if (cache is not None or not check_pose_collisions) else _build_geom_check_cache(m, d, kin, rb, sg)

    n_tgt = len(targets)
    order = target_order if (target_order is not None and len(target_order) == n_tgt) else list(range(n_tgt))
    must_reach_set = set(must_reach_indices)
    must_kin_set = set(must_kin_reach_indices)

    slots: list[dict[str, Any] | None] = [None] * n_tgt
    max_err_mm = 0.0
    max_primary_err_mm = 0.0
    max_hover_err_mm = 0.0
    max_pose_pen_mm = 0.0
    budget_exhausted = False
    aborted_early = False

    for idx in order:
        if deadline_monotonic is not None and time.monotonic() >= deadline_monotonic:
            budget_exhausted = True
            break
        t = targets[idx]
        p = np.asarray(t["xyz"], dtype=np.float64)
        is_hov = bool(t.get("is_hover", False))
        tbid = int(t.get("target_bid", -1))
        err_m, cf_ok, pose_pen_mm = _solve_dls_position_ik_core(
            m, d, kin, p,
            check_collision=check_pose_collisions,
            robot_bodies=rb,
            support_gids=sg,
            support_top_z=sup_z,
            reach_tol_m=float(reach_tol_mm) * 1e-3,
            is_hover=is_hov,
            target_bid=tbid,
            cache=pose_cache,
            deadline_monotonic=deadline_monotonic,
        )
        if deadline_monotonic is not None and time.monotonic() >= deadline_monotonic:
            budget_exhausted = True
            break
        if not math.isfinite(err_m):
            err_mm = float("inf")
        else:
            err_mm = round(err_m * 1000.0, 2)
        dxy_mm = round(float(np.linalg.norm(p[:2] - kin.base_pos[:2])) * 1000.0, 2)
        max_err_mm = max(max_err_mm, err_mm)
        if pose_pen_mm > max_pose_pen_mm:
            max_pose_pen_mm = pose_pen_mm
        if is_hov:
            max_hover_err_mm = max(max_hover_err_mm, err_mm)
        else:
            max_primary_err_mm = max(max_primary_err_mm, err_mm)
        is_reach = bool(math.isfinite(err_mm) and err_mm <= reach_tol_mm and (cf_ok if check_pose_collisions else True))
        slots[idx] = {
            "label": t["label"],
            "xyz": [round(float(v), 4) for v in p],
            "base_xy_mm": dxy_mm,
            "ik_err_mm": err_mm,
            "is_hover": is_hov,
            "collision_free": bool(cf_ok),
            "ik_pose_pen_mm": round(float(pose_pen_mm), 3),
            "reachable": is_reach,
        }
        if require_all_reachable and not is_reach:
            aborted_early = True
            break
        if idx in must_reach_set and not is_reach:
            aborted_early = True
            break
        if idx in must_kin_set and ((not math.isfinite(err_mm)) or err_mm > reach_tol_mm):
            aborted_early = True
            break
        if (
            abort_if_partial_worse_than_mm is not None
            and ((not math.isfinite(err_mm)) or (err_mm > reach_tol_mm and err_mm > abort_if_partial_worse_than_mm))
        ):
            aborted_early = True
            break

    per_target = [x for x in slots if x is not None]
    complete = (not budget_exhausted) and (not aborted_early) and (len(per_target) == n_tgt)
    all_ok = bool(complete and n_tgt > 0 and all(x["reachable"] for x in per_target))
    has_any = len(per_target) > 0
    rep_max_err = (round(max_err_mm, 2) if math.isfinite(max_err_mm) else max_err_mm) if has_any else None
    rep_prim_err = (round(max_primary_err_mm, 2) if math.isfinite(max_primary_err_mm) else max_primary_err_mm) if has_any else None
    rep_hov_err = (round(max_hover_err_mm, 2) if math.isfinite(max_hover_err_mm) else max_hover_err_mm) if has_any else None
    rep_margin = (
        (round(float(reach_tol_mm) - max_err_mm, 2) if math.isfinite(max_err_mm) else float("-inf"))
        if has_any
        else None
    )
    out: dict[str, Any] = {
        "target_count": len(per_target),
        "total_targets": n_tgt,
        "complete": bool(complete),
        "all_reachable": all_ok,
        "pose_collision_checked": bool(check_pose_collisions),
        "max_ik_pose_pen_mm": round(max_pose_pen_mm, 3),
        "max_ik_err_mm": rep_max_err,
        "max_primary_ik_err_mm": rep_prim_err,
        "max_hover_ik_err_mm": rep_hov_err,
        "reach_tol_mm": float(reach_tol_mm),
        "reach_margin_mm": rep_margin,
        "fk_max_reach_xy_mm": round(kin.fk_max_reach_xy_m * 1000.0, 1),
        "fk_max_reach_3d_mm": round(kin.fk_max_reach_3d_m * 1000.0, 1),
        "per_target": per_target,
    }
    if budget_exhausted:
        out["budget_exhausted"] = True
    if aborted_early:
        out["aborted_early"] = True
    return out


def _get_main_cam_id(m: mj.MjModel) -> int:
    cid = mj.mj_name2id(m, mj.mjtObj.mjOBJ_CAMERA, "main_cam")
    if cid < 0:
        cid = 0 if m.ncam > 0 else -1
    return cid


def _camera_point_depth_and_ndc(m: mj.MjModel, d: mj.MjData, cid: int, pt: np.ndarray) -> tuple[float, float, float]:
    cpos = d.cam_xpos[cid]
    R = d.cam_xmat[cid].reshape(3, 3)
    right, up, fwd = R[:, 0], R[:, 1], -R[:, 2]
    rel = pt - cpos
    z = float(np.dot(rel, fwd))
    if z <= 1e-6:
        return z, float("inf"), float("inf")
    fovy = math.radians(float(m.cam_fovy[cid]) if float(m.cam_fovy[cid]) > 1.0 else 50.0)
    ty = math.tan(0.5 * fovy)
    tx = ty * (4.0 / 3.0)
    nx = float(np.dot(rel, right)) / (z * tx)
    ny = float(np.dot(rel, up)) / (z * ty)
    return z, nx, ny


def _point_in_main_cam_fov(m: mj.MjModel, d: mj.MjData, pt: np.ndarray, margin: float = 1.02) -> bool:
    cid = _get_main_cam_id(m)
    if cid < 0:
        return True
    z, nx, ny = _camera_point_depth_and_ndc(m, d, cid, pt)
    if z <= 0.05:
        return False
    return abs(nx) <= margin and abs(ny) <= margin


def _compute_znear_m(m: mj.MjModel) -> float:
    return float(m.vis.map.znear) * float(m.stat.extent)


def _find_robot_subtree(m: mj.MjModel, root_bid: int) -> set[int]:
    robot_bodies: set[int] = set()
    for bi in range(1, m.nbody):
        cur = bi
        while cur > 0:
            if cur == root_bid:
                robot_bodies.add(bi)
                break
            cur = int(m.body_parentid[cur])
    return robot_bodies


def _geom_world_aabb(m: mj.MjModel, d: mj.MjData, gi: int) -> tuple[np.ndarray, np.ndarray]:
    pos = d.geom_xpos[gi]
    R = d.geom_xmat[gi].reshape(3, 3)
    gt = int(m.geom_type[gi])
    sz = m.geom_size[gi]
    if gt == int(mj.mjtGeom.mjGEOM_BOX):
        ext = np.abs(R) @ sz
    elif gt == int(mj.mjtGeom.mjGEOM_CYLINDER):
        r, hz = float(sz[0]), float(sz[1])
        ax = np.abs(R[:, 2])
        ext = np.array([
            hz * ax[0] + r * math.sqrt(max(0.0, 1.0 - ax[0] * ax[0])),
            hz * ax[1] + r * math.sqrt(max(0.0, 1.0 - ax[1] * ax[1])),
            hz * ax[2] + r * math.sqrt(max(0.0, 1.0 - ax[2] * ax[2])),
        ], dtype=np.float64)
    elif gt == int(mj.mjtGeom.mjGEOM_CAPSULE):
        r, hz = float(sz[0]), float(sz[1])
        ax = np.abs(R[:, 2])
        ext = np.array([hz * ax[0] + r, hz * ax[1] + r, hz * ax[2] + r], dtype=np.float64)
    elif gt == int(mj.mjtGeom.mjGEOM_SPHERE):
        ext = np.array([float(sz[0])] * 3, dtype=np.float64)
    elif gt == int(mj.mjtGeom.mjGEOM_MESH):
        mid = int(m.geom_dataid[gi])
        if mid >= 0 and int(m.mesh_vertnum[mid]) > 0:
            vadr = int(m.mesh_vertadr[mid])
            vnum = int(m.mesh_vertnum[mid])
            verts = m.mesh_vert[vadr:vadr + vnum]
            wv = verts @ R.T + pos
            return wv.min(axis=0), wv.max(axis=0)
        r = float(m.geom_rbound[gi])
        ext = np.array([r, r, r], dtype=np.float64)
    else:
        r = float(m.geom_rbound[gi])
        ext = np.array([r, r, r], dtype=np.float64)
    return pos - ext, pos + ext


def _compute_base_footprint(
    m: mj.MjModel,
    d: mj.MjData,
    kin: ArmKinematics,
) -> tuple[float, float, float, np.ndarray]:
    """Compute complete welded robot base housing XY radius, Z span, and 4 local footprint corners at all depths."""
    base_bodies = _collect_fixed_base_bodies(m, kin)
    mins: list[np.ndarray] = []
    maxs: list[np.ndarray] = []
    for gi in range(m.ngeom):
        if int(m.geom_bodyid[gi]) in base_bodies:
            mn, mx = _geom_world_aabb(m, d, gi)
            mins.append(mn)
            maxs.append(mx)
    if mins:
        bmn = np.min(mins, axis=0)
        bmx = np.max(maxs, axis=0)
        dx_lo = float(bmn[0] - kin.base_pos[0])
        dx_hi = float(bmx[0] - kin.base_pos[0])
        dy_lo = float(bmn[1] - kin.base_pos[1])
        dy_hi = float(bmx[1] - kin.base_pos[1])
        rx = max(abs(dx_lo), abs(dx_hi))
        ry = max(abs(dy_lo), abs(dy_hi))
        base_r = max(0.04, min(0.20, max(rx, ry)))
        corners = np.array(
            [[dx_lo, dy_lo], [dx_hi, dy_lo], [dx_hi, dy_hi], [dx_lo, dy_hi]],
            dtype=np.float64,
        )
        return base_r, float(bmn[2]), float(bmx[2]), corners
    r_def = 0.055
    corners = np.array(
        [[-r_def, -r_def], [r_def, -r_def], [r_def, r_def], [-r_def, r_def]],
        dtype=np.float64,
    )
    return r_def, float(kin.base_pos[2]), float(kin.base_pos[2] + 0.08), corners


def _find_support_surface(
    m: mj.MjModel,
    d: mj.MjData,
    kin: ArmKinematics,
    robot_bodies: set[int],
    base_r: float,
    *,
    base_z_lo: float | None = None,
    max_airgap_m: float = MAX_SUPPORT_AIRGAP_M,
) -> dict[str, Any] | None:
    """Identify the primary strictly-static horizontal collidable surface directly supporting the robot base underside.

    Enforces a strict contact separation band `[-2.0 mm, +max_airgap_m]` (default 10.0 mm) so floating bases
    are rejected rather than falsely treated as supported.
    """
    z_ref = float(base_z_lo) if base_z_lo is not None else float(kin.base_pos[2])
    min_support_area = max(0.02, 4.0 * float(base_r) * float(base_r))
    candidates: list[tuple[float, float, dict[str, Any]]] = []
    for gi in range(m.ngeom):
        bid = int(m.geom_bodyid[gi])
        if bid in robot_bodies:
            continue
        # Strictly verify body AND all ancestors up to worldbody have zero joints
        # (rejects free-jointed carts, jointless child trays beneath carts, and hinge/slide surfaces!)
        if not _is_body_strictly_static(m, bid):
            continue
        if int(m.geom_contype[gi]) == 0 and int(m.geom_conaffinity[gi]) == 0:
            continue
        gt = int(m.geom_type[gi])
        pos = d.geom_xpos[gi].copy()
        R = d.geom_xmat[gi].reshape(3, 3).copy()
        sz = m.geom_size[gi].copy()
        if gt == int(mj.mjtGeom.mjGEOM_BOX):
            sx, sy, sz_h = float(sz[0]), float(sz[1]), float(sz[2])
            if abs(float(R[2, 2])) < 0.90:
                continue
            loc = R.T @ (np.array([kin.base_pos[0], kin.base_pos[1], z_ref], dtype=np.float64) - pos)
            up_s = 1.0 if float(R[2, 2]) >= 0.0 else -1.0
            gap = up_s * float(loc[2]) - sz_h
            top_z = float(pos[2] + abs(float(R[2, 2])) * sz_h)
            if abs(float(loc[0])) <= sx + 1e-4 and abs(float(loc[1])) <= sy + 1e-4 and (-0.002 <= gap <= float(max_airgap_m)):
                area = 4.0 * sx * sy
                candidates.append((round(abs(gap), 4), -area, {
                    "type": "box",
                    "gid": gi,
                    "pos": pos,
                    "R": R,
                    "sx": sx,
                    "sy": sy,
                    "sz_h": sz_h,
                    "top_z": top_z,
                    "area": area,
                }))
        elif gt == int(mj.mjtGeom.mjGEOM_CYLINDER):
            rad, hz = float(sz[0]), float(sz[1])
            if abs(float(R[2, 2])) < 0.90:
                continue
            loc = R.T @ (np.array([kin.base_pos[0], kin.base_pos[1], z_ref], dtype=np.float64) - pos)
            up_s = 1.0 if float(R[2, 2]) >= 0.0 else -1.0
            gap = up_s * float(loc[2]) - hz
            top_z = float(pos[2] + abs(float(R[2, 2])) * hz)
            r_loc = math.hypot(float(loc[0]), float(loc[1]))
            if r_loc <= rad + 1e-4 and (-0.002 <= gap <= float(max_airgap_m)):
                area = math.pi * rad * rad
                candidates.append((round(abs(gap), 4), -area, {
                    "type": "cylinder",
                    "gid": gi,
                    "pos": pos,
                    "R": R,
                    "rad": rad,
                    "hz": hz,
                    "top_z": top_z,
                    "area": area,
                }))
        elif gt == int(mj.mjtGeom.mjGEOM_PLANE):
            # Require upward-facing horizontal plane normal (rejects vertical wall planes at base height!)
            if float(R[2, 2]) < 0.95:
                continue
            normal = R[:, 2]
            signed_h = float(np.dot(np.array([kin.base_pos[0], kin.base_pos[1], z_ref], dtype=np.float64) - pos, normal))
            if -0.002 <= signed_h <= float(max_airgap_m):
                top_z = float(pos[2])
                candidates.append((round(abs(signed_h), 4), -1e-3, {
                    "type": "plane",
                    "gid": gi,
                    "pos": pos,
                    "R": R,
                    "top_z": top_z,
                    "area": float("inf"),
                }))
    if not candidates:
        return None
    # Prefer full-footprint supporting surfaces (>= min_support_area) over tiny pads underneath base,
    # then closest vertical contact surface, then largest area among equidistant surfaces.
    candidates.sort(key=lambda kv: (0 if float(kv[2]["area"]) >= min_support_area else 1, kv[0], kv[1]))
    best = candidates[0][2]
    # Only whitelist the selected primary support PLUS co-planar wide supporting layers directly beneath base
    # (never lower aprons or small nearby side fixtures!)
    support_gids: set[int] = {int(best["gid"])}
    best_top_z = float(best["top_z"])
    for _, _, rec in candidates[1:]:
        if abs(float(rec["top_z"]) - best_top_z) <= 0.005 and float(rec["area"]) >= min_support_area:
            support_gids.add(int(rec["gid"]))
    best["all_support_gids"] = support_gids
    return best


def _find_step_down_supports(
    m: mj.MjModel,
    d: mj.MjData,
    robot_bodies: set[int],
    support0: dict[str, Any],
    base_r: float,
    *,
    max_step_down_m: float = MAX_SUPPORT_STEP_DOWN_M,
) -> list[dict[str, Any]]:
    """Collect strictly-static horizontal surfaces cleanly below a raised riser support0 (e.g. desk under a mount board)."""
    min_support_area = max(0.02, 4.0 * float(base_r) * float(base_r))
    z0 = float(support0["top_z"])
    out: list[dict[str, Any]] = []
    for gi in range(m.ngeom):
        if gi in support0.get("all_support_gids", set()):
            continue
        bid = int(m.geom_bodyid[gi])
        if bid in robot_bodies or (not _is_body_strictly_static(m, bid)):
            continue
        if int(m.geom_contype[gi]) == 0 and int(m.geom_conaffinity[gi]) == 0:
            continue
        gt = int(m.geom_type[gi])
        pos = d.geom_xpos[gi].copy()
        R = d.geom_xmat[gi].reshape(3, 3).copy()
        sz = m.geom_size[gi].copy()
        if gt == int(mj.mjtGeom.mjGEOM_BOX):
            sx, sy, sz_h = float(sz[0]), float(sz[1]), float(sz[2])
            if abs(float(R[2, 2])) < 0.90:
                continue
            top_z = float(pos[2] + abs(float(R[2, 2])) * sz_h)
            area = 4.0 * sx * sy
            if area >= min_support_area and (z0 - float(max_step_down_m) <= top_z < z0 - 0.003):
                out.append({"type": "box", "gid": gi, "pos": pos, "R": R, "sx": sx, "sy": sy, "sz_h": sz_h, "top_z": top_z, "area": area})
        elif gt == int(mj.mjtGeom.mjGEOM_CYLINDER):
            rad, hz = float(sz[0]), float(sz[1])
            if abs(float(R[2, 2])) < 0.90:
                continue
            top_z = float(pos[2] + abs(float(R[2, 2])) * hz)
            area = math.pi * rad * rad
            if area >= min_support_area and (z0 - float(max_step_down_m) <= top_z < z0 - 0.003):
                out.append({"type": "cylinder", "gid": gi, "pos": pos, "R": R, "rad": rad, "hz": hz, "top_z": top_z, "area": area})
        elif gt == int(mj.mjtGeom.mjGEOM_PLANE):
            if float(R[2, 2]) < 0.95:
                continue
            top_z = float(pos[2])
            if z0 - float(max_step_down_m) <= top_z < z0 - 0.003:
                out.append({"type": "plane", "gid": gi, "pos": pos, "R": R, "top_z": top_z, "area": float("inf")})
    out.sort(key=lambda r: (z0 - float(r["top_z"]), -float(r["area"])))
    return out


def _is_footprint_supported(
    support: dict[str, Any] | None,
    orig_base: np.ndarray,
    dx: float,
    dy: float,
    dyaw_rad: float,
    local_corners_xy: np.ndarray,
    *,
    base_z_lo: float | None = None,
    dz: float = 0.0,
    max_airgap_m: float = MAX_SUPPORT_AIRGAP_M,
) -> bool:
    """Require verified support, 100% rotated footprint containment (zero overhang), AND tight underside separation."""
    if support is None:
        return False
    c, s = math.cos(dyaw_rad), math.sin(dyaw_rad)
    nb_x = float(orig_base[0]) + float(dx)
    nb_y = float(orig_base[1]) + float(dy)
    z_under = (float(base_z_lo) if base_z_lo is not None else float(orig_base[2])) + float(dz)
    R_sup = support["R"]
    p_sup = support["pos"]
    stype = support["type"]
    for corner in local_corners_xy:
        lx, ly = float(corner[0]), float(corner[1])
        wx = nb_x + c * lx - s * ly
        wy = nb_y + s * lx + c * ly
        pt = np.array([wx, wy, z_under], dtype=np.float64)
        if stype == "plane":
            if float(R_sup[2, 2]) < 0.95:
                return False
            gap = float(np.dot(pt - p_sup, R_sup[:, 2]))
            if gap < -0.002 or gap > float(max_airgap_m):
                return False
        elif stype == "box":
            loc = R_sup.T @ (pt - p_sup)
            if abs(float(loc[0])) > float(support["sx"]) + 1e-4 or abs(float(loc[1])) > float(support["sy"]) + 1e-4:
                return False
            up_s = 1.0 if float(R_sup[2, 2]) >= 0.0 else -1.0
            gap = up_s * float(loc[2]) - float(support["sz_h"])
            if gap < -0.002 or gap > float(max_airgap_m):
                return False
        elif stype == "cylinder":
            loc = R_sup.T @ (pt - p_sup)
            if math.hypot(float(loc[0]), float(loc[1])) > float(support["rad"]) + 1e-4:
                return False
            up_s = 1.0 if float(R_sup[2, 2]) >= 0.0 else -1.0
            gap = up_s * float(loc[2]) - float(support["hz"])
            if gap < -0.002 or gap > float(max_airgap_m):
                return False
        else:
            return False
    return True


def _footprint_overlaps_support_xy(
    support: dict[str, Any],
    orig_base: np.ndarray,
    dx: float,
    dy: float,
    dyaw_rad: float,
    local_corners_xy: np.ndarray,
    margin: float = 0.004,
) -> bool:
    """Return True if any corner or center of the rotated footprint overlaps `support` in XY (used to avoid colliding with a stepped-off riser)."""
    stype = support["type"]
    if stype == "plane":
        return True
    c, s = math.cos(dyaw_rad), math.sin(dyaw_rad)
    nb_x = float(orig_base[0]) + float(dx)
    nb_y = float(orig_base[1]) + float(dy)
    nb_z = float(support["pos"][2])
    R_sup = support["R"]
    p_sup = support["pos"]
    pts_xy = [(nb_x, nb_y)] + [
        (nb_x + c * float(cn[0]) - s * float(cn[1]), nb_y + s * float(cn[0]) + c * float(cn[1]))
        for cn in local_corners_xy
    ]
    for wx, wy in pts_xy:
        loc = R_sup.T @ (np.array([wx, wy, nb_z], dtype=np.float64) - p_sup)
        if stype == "box":
            if abs(float(loc[0])) <= float(support["sx"]) + margin and abs(float(loc[1])) <= float(support["sy"]) + margin:
                return True
        elif stype == "cylinder":
            if math.hypot(float(loc[0]), float(loc[1])) <= float(support["rad"]) + margin:
                return True
    return False


def _resolve_support_for_pose(
    support0: dict[str, Any] | None,
    step_down_supports: list[dict[str, Any]],
    orig_base: np.ndarray,
    dx: float,
    dy: float,
    dyaw_rad: float,
    local_corners_xy: np.ndarray,
    base_z_lo: float,
) -> tuple[dict[str, Any] | None, float]:
    """Return `(verified_support, dz_m)` keeping base flush on support0 (`dz=0`) or seated cleanly on a lower static tabletop."""
    if support0 is None:
        return None, 0.0
    if _is_footprint_supported(
        support0, orig_base, dx, dy, dyaw_rad, local_corners_xy, base_z_lo=base_z_lo, dz=0.0,
    ):
        return support0, 0.0
    for sup_alt in step_down_supports:
        dz = float(sup_alt["top_z"]) - float(support0["top_z"])
        if dz >= -0.003 or dz < -MAX_SUPPORT_STEP_DOWN_M - 1e-6:
            continue
        if _footprint_overlaps_support_xy(support0, orig_base, dx, dy, dyaw_rad, local_corners_xy, margin=0.004):
            continue
        if _is_footprint_supported(
            sup_alt, orig_base, dx, dy, dyaw_rad, local_corners_xy, base_z_lo=base_z_lo, dz=dz,
        ):
            return sup_alt, dz
    return None, 0.0


def _collect_base_obstacles(
    m: mj.MjModel,
    d: mj.MjData,
    kin: ArmKinematics,
    robot_bodies: set[int],
    support_gids: set[int],
    base_r: float,
    base_z_lo: float,
    base_z_hi: float,
    local_corners_xy: np.ndarray,
    *,
    deadline_monotonic: float | None = None,
) -> list[dict[str, Any]] | None:
    """Collect XY obstacle AABBs (all movable free objects + ALL non-supporting static walls/fixtures).

    Returns `None` (fail-closed timeout signal) if `deadline_monotonic` expires during collection.
    """
    if deadline_monotonic is not None and time.monotonic() >= deadline_monotonic:
        return None
    obstacles: list[dict[str, Any]] = []
    free_bids: set[int] = set()
    for jid in range(m.njnt):
        if int(m.jnt_type[jid]) == int(mj.mjtJoint.mjJNT_FREE):
            bid = int(m.jnt_bodyid[jid])
            if bid not in robot_bodies:
                free_bids.add(bid)

    base_bodies = _collect_fixed_base_bodies(m, kin)
    base_gids = [
        g for g in range(m.ngeom)
        if int(m.geom_bodyid[g]) in base_bodies
        and int(m.geom_type[g]) != int(mj.mjtGeom.mjGEOM_PLANE)
    ]
    base_gids_arr = np.asarray(base_gids, dtype=np.int32)
    base_c, base_h, base_mn, base_mx = _vec_geom_world_aabb(m, d, base_gids_arr)
    free_anc = {bi: _get_free_ancestor_bid(m, bi) for bi in range(m.nbody)}
    fromto = np.zeros(6, dtype=np.float64)

    # Exact rectangular footprint offsets relative to kin.base_pos[:2]
    fp_x_lo = float(np.min(local_corners_xy[:, 0]))
    fp_x_hi = float(np.max(local_corners_xy[:, 0]))
    fp_y_lo = float(np.min(local_corners_xy[:, 1]))
    fp_y_hi = float(np.max(local_corners_xy[:, 1]))

    # 1. Movable free bodies (exact union AABB over all geoms in the free body's subtree)
    for fi_idx, bid in enumerate(sorted(free_bids)):
        if deadline_monotonic is not None and (fi_idx & 7) == 0 and time.monotonic() >= deadline_monotonic:
            return None
        gids = [
            g for g in range(m.ngeom)
            if free_anc.get(int(m.geom_bodyid[g]), -1) == bid
            and int(m.geom_type[g]) != int(mj.mjtGeom.mjGEOM_PLANE)
        ]
        if not gids:
            continue
        mns, mxs = zip(*(_geom_world_aabb(m, d, g) for g in gids))
        mn = np.min(mns, axis=0)
        mx = np.max(mxs, axis=0)
        if float(mx[2]) < base_z_lo + 0.004 or float(mn[2]) > base_z_hi + 0.04:
            continue
        obstacles.append({
            "kind": "free_object",
            "mn": mn,
            "mx": mx,
            "margin": 0.015,
            "use_circle": True,
            "clearance": base_r + 0.015,
        })

    # 2. ALL non-support collidable fixtures (walls, stands, non-support planes, hinged/sliding fixtures).
    #    NEVER exclude separated nearby fixtures or non-support wall planes; only skip BFS screening on a
    #    fixture ALREADY physically penetrating base housing at t=0 (mj_geomDistance < -0.001 m), while
    #    Phase B still enforces strict <= 0.5 mm static-housing clearance against EVERY fixture & plane!
    dist_calls = 0
    obs_margin = 0.055  # Strictly > distmax=0.05 used below for conservative broad-phase culling
    for gi in range(m.ngeom):
        if deadline_monotonic is not None and (gi & 15) == 0 and time.monotonic() >= deadline_monotonic:
            return None
        bid = int(m.geom_bodyid[gi])
        if bid in robot_bodies or free_anc.get(bid, -1) >= 0 or gi in support_gids:
            continue
        if int(m.geom_contype[gi]) == 0 and int(m.geom_conaffinity[gi]) == 0:
            continue
        if int(m.geom_type[gi]) == int(mj.mjtGeom.mjGEOM_PLANE):
            p_pl = d.geom_xpos[gi].copy()
            n_pl = d.geom_xmat[gi].reshape(3, 3)[:, 2].copy()
            an_pl = np.abs(n_pl)
            if base_gids:
                fused_t0 = False
                for bi_g, bg in enumerate(base_gids):
                    if _plane_aabb_clearly_separated(base_c[bi_g], base_h[bi_g], p_pl, n_pl, an_pl, margin=obs_margin):
                        continue
                    if deadline_monotonic is not None and (dist_calls & 7) == 0 and time.monotonic() >= deadline_monotonic:
                        return None
                    dist_calls += 1
                    if float(mj.mj_geomDistance(m, d, bg, gi, 0.05, fromto)) < -0.001:
                        fused_t0 = True
                        break
                if fused_t0:
                    continue
            obstacles.append({
                "kind": "static_plane",
                "pos": p_pl,
                "normal": n_pl,
                "base_z_lo": base_z_lo,
                "base_z_hi": base_z_hi,
                "fp_x_lo": fp_x_lo,
                "fp_x_hi": fp_x_hi,
                "fp_y_lo": fp_y_lo,
                "fp_y_hi": fp_y_hi,
                "margin": 0.002,
            })
            continue
        mn, mx = _geom_world_aabb(m, d, gi)
        if float(mx[2]) < base_z_lo + 0.008 or float(mn[2]) > base_z_hi + 0.04:
            continue
        if base_gids:
            fused_t0 = False
            g_mn_pad = mn - obs_margin
            g_mx_pad = mx + obs_margin
            for bi_g, bg in enumerate(base_gids):
                if (
                    base_mx[bi_g, 0] < g_mn_pad[0] or base_mn[bi_g, 0] > g_mx_pad[0]
                    or base_mx[bi_g, 1] < g_mn_pad[1] or base_mn[bi_g, 1] > g_mx_pad[1]
                    or base_mx[bi_g, 2] < g_mn_pad[2] or base_mn[bi_g, 2] > g_mx_pad[2]
                ):
                    continue
                if deadline_monotonic is not None and (dist_calls & 7) == 0 and time.monotonic() >= deadline_monotonic:
                    return None
                dist_calls += 1
                if float(mj.mj_geomDistance(m, d, bg, gi, 0.05, fromto)) < -0.001:
                    fused_t0 = True
                    break
            if fused_t0:
                # Literally fused/penetrating at t=0 (e.g. desk bracket): allow BFS to escape it;
                # Phase B still strictly rejects any candidate still colliding with it!
                continue
        obstacles.append({
            "kind": "static_obstacle",
            "mn": mn,
            "mx": mx,
            "margin": 0.004,
            "use_circle": False,
            "fp_x_lo": fp_x_lo,
            "fp_x_hi": fp_x_hi,
            "fp_y_lo": fp_y_lo,
            "fp_y_hi": fp_y_hi,
        })
    if deadline_monotonic is not None and time.monotonic() >= deadline_monotonic:
        return None
    return obstacles


def _base_overlaps_obstacle(new_base_xy: np.ndarray, obstacles: list[dict[str, Any]]) -> bool:
    bx, by = float(new_base_xy[0]), float(new_base_xy[1])
    for ob in obstacles:
        if ob.get("kind") == "static_plane":
            n = ob["normal"]
            p0 = ob["pos"]
            nx, ny, nz = float(n[0]), float(n[1]), float(n[2])
            cx = bx + (float(ob["fp_x_lo"]) if nx >= 0.0 else float(ob["fp_x_hi"]))
            cy = by + (float(ob["fp_y_lo"]) if ny >= 0.0 else float(ob["fp_y_hi"]))
            cz = float(ob["base_z_lo"]) if nz >= 0.0 else float(ob["base_z_hi"])
            min_signed_d = nx * (cx - float(p0[0])) + ny * (cy - float(p0[1])) + nz * (cz - float(p0[2]))
            if min_signed_d < float(ob.get("margin", 0.002)):
                return True
            continue
        mn, mx = ob["mn"], ob["mx"]
        if ob.get("use_circle", True):
            cx = min(max(bx, float(mn[0])), float(mx[0]))
            cy = min(max(by, float(mn[1])), float(mx[1]))
            if math.hypot(bx - cx, by - cy) < float(ob["clearance"]):
                return True
        else:
            mg = float(ob.get("margin", 0.004))
            b_x0 = bx + float(ob["fp_x_lo"]) - mg
            b_x1 = bx + float(ob["fp_x_hi"]) + mg
            b_y0 = by + float(ob["fp_y_lo"]) - mg
            b_y1 = by + float(ob["fp_y_hi"]) + mg
            if b_x1 > float(mn[0]) and b_x0 < float(mx[0]) and b_y1 > float(mn[1]) and b_y0 < float(mx[1]):
                return True
    return False


def _segment_crosses_obstacle(
    p0_xy: np.ndarray,
    p1_xy: np.ndarray,
    obstacles: list[dict[str, Any]],
    *,
    allow_start_overhang_escape: bool = False,
) -> bool:
    """Check endpoints and sub-steps along a short segment so thin walls cannot be tunneled.

    When allow_start_overhang_escape=True (ONLY on the first step out of (0, 0)), if a fixture's
    2D XY-AABB already overlapped p0 (e.g. a hovering camera board separated in 3D Z), allow
    stepping away to a p1 that is strictly clear of that fixture and strictly farther from its AABB.
    Separated walls (where p0 does NOT overlap) and static planes can NEVER be crossed.
    """
    if _base_overlaps_obstacle(p1_xy, obstacles):
        return True
    delta = p1_xy - p0_xy
    dist = float(np.linalg.norm(delta))
    if dist <= 1e-4:
        return False

    escape_set: set[int] = set()
    if allow_start_overhang_escape:
        for idx, ob in enumerate(obstacles):
            if ob.get("kind") == "static_plane":
                continue
            if _base_overlaps_obstacle(p0_xy, [ob]) and (not _base_overlaps_obstacle(p1_xy, [ob])):
                # Require step direction to move strictly away from obstacle XY center
                ob_c = 0.5 * (ob["mn"][:2] + ob["mx"][:2])
                if float(np.linalg.norm(p1_xy - ob_c)) > float(np.linalg.norm(p0_xy - ob_c)) + 1e-4:
                    escape_set.add(idx)

    check_obs = [ob for idx, ob in enumerate(obstacles) if idx not in escape_set]
    n_samples = max(2, int(math.ceil(dist / 0.01)))
    for si in range(1, n_samples):
        pt = p0_xy + (float(si) / float(n_samples)) * delta
        if _base_overlaps_obstacle(pt, check_obs):
            return True
    return False


def _reachable_free_xy_grid(
    orig_base: np.ndarray,
    eff_max_shift_m: float,
    support: dict[str, Any] | None,
    obstacles: list[dict[str, Any]],
    local_corners_xy: np.ndarray,
    step_m: float = 0.02,
    *,
    base_z_lo: float | None = None,
    step_down_supports: list[dict[str, Any]] | None = None,
    deadline_monotonic: float | None = None,
) -> list[tuple[float, float, float]]:
    """2D BFS flood-fill on a step_m grid from (0, 0) within eff_max_shift_m.

    Guarantees every returned nonzero `(dx, dy, dz)` lies in the same connected, fully supported
    (zero-overhang, tight contact separation), collision-free component as orig_base — allowing clean
    step-down seating from a raised riser board onto an underlying static tabletop while forbidding
    chasm jumps, floating bases, or tunneling through enclosing walls.
    """
    if support is None:
        return []
    z_lo = float(base_z_lo) if base_z_lo is not None else float(orig_base[2])
    sd_list = list(step_down_supports or ())

    def _cell_traversable(dx_v: float, dy_v: float) -> bool:
        if _is_footprint_supported(support, orig_base, dx_v, dy_v, 0.0, local_corners_xy, base_z_lo=z_lo, dz=0.0):
            return True
        for s_alt in sd_list:
            dz_a = float(s_alt["top_z"]) - float(support["top_z"])
            if _is_footprint_supported(s_alt, orig_base, dx_v, dy_v, 0.0, local_corners_xy, base_z_lo=z_lo, dz=dz_a):
                return True
        return False

    if eff_max_shift_m <= 1e-6:
        sup_0, dz_0 = _resolve_support_for_pose(support, sd_list, orig_base, 0.0, 0.0, 0.0, local_corners_xy, z_lo)
        return [(0.0, 0.0, round(dz_0, 4))] if sup_0 is not None else []

    max_steps = int(math.ceil(eff_max_shift_m / step_m)) + 1
    visited: set[tuple[int, int]] = {(0, 0)}
    q: deque[tuple[int, int]] = deque([(0, 0)])
    sup_0, dz_0 = _resolve_support_for_pose(support, sd_list, orig_base, 0.0, 0.0, 0.0, local_corners_xy, z_lo)
    out: list[tuple[float, float, float]] = [(0.0, 0.0, round(dz_0, 4))] if sup_0 is not None else []
    nbrs = ((1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1))
    orig_xy = orig_base[:2]

    pops = 0
    while q:
        if deadline_monotonic is not None and (pops & 31) == 0 and time.monotonic() >= deadline_monotonic:
            break
        pops += 1
        ix, iy = q.popleft()
        p_cur = orig_xy + np.array([ix * step_m, iy * step_m], dtype=np.float64)
        is_start = (ix == 0 and iy == 0)
        for ox, oy in nbrs:
            nx, ny = ix + ox, iy + oy
            if (nx, ny) in visited or abs(nx) > max_steps or abs(ny) > max_steps:
                continue
            dx, dy = nx * step_m, ny * step_m
            if math.hypot(dx, dy) > eff_max_shift_m + 1e-6:
                continue
            if not _cell_traversable(dx, dy):
                continue
            nb_xy = orig_xy + np.array([dx, dy], dtype=np.float64)
            if _segment_crosses_obstacle(p_cur, nb_xy, obstacles, allow_start_overhang_escape=is_start):
                continue
            visited.add((nx, ny))
            q.append((nx, ny))
            sup_c, dz_c = _resolve_support_for_pose(support, sd_list, orig_base, dx, dy, 0.0, local_corners_xy, z_lo)
            if sup_c is not None:
                out.append((round(dx, 4), round(dy, 4), round(dz_c, 4)))
    return out


def _measure_t0_contacts(
    m: mj.MjModel,
    d: mj.MjData,
    kin: ArmKinematics,
    robot_bodies: set[int],
    support_gids: set[int],
    *,
    cache: _GeomCheckCache | None = None,
    deadline_monotonic: float | None = None,
) -> dict[str, Any]:
    """Measure active MuJoCo contacts PLUS exact mj_geomDistance fixed-housing vs static-fixture & support penetration.

    Stores unrounded `_raw_*` floats for strict acceptance gating alongside 3-decimal report fields.
    """
    def _t0_timeout_res() -> dict[str, Any]:
        return {
            "timed_out": True,
            "max_total_pen_mm": float("inf"),
            "max_robot_pen_mm": float("inf"),
            "max_robot_non_support_pen_mm": float("inf"),
            "max_robot_static_geom_pen_mm": float("inf"),
            "max_robot_self_geom_pen_mm": float("inf"),
            "max_housing_support_geom_pen_mm": float("inf"),
            "max_articulated_support_geom_pen_mm": float("inf"),
            "_raw_max_total_pen_mm": float("inf"),
            "_raw_max_robot_pen_mm": float("inf"),
            "_raw_max_robot_non_support_pen_mm": float("inf"),
        }

    if deadline_monotonic is not None and time.monotonic() >= deadline_monotonic:
        return _t0_timeout_res()
    max_total_pen_mm = 0.0
    max_robot_pen_mm = 0.0
    max_robot_non_support_pen_mm = 0.0
    for ci in range(d.ncon):
        c = d.contact[ci]
        if float(c.dist) >= 0.0:
            continue
        pen_mm = -float(c.dist) * 1000.0
        if pen_mm > max_total_pen_mm:
            max_total_pen_mm = pen_mm
        g1, g2 = int(c.geom1), int(c.geom2)
        b1, b2 = int(m.geom_bodyid[g1]), int(m.geom_bodyid[g2])
        r1, r2 = (b1 in robot_bodies), (b2 in robot_bodies)
        if r1 ^ r2:
            if pen_mm > max_robot_pen_mm:
                max_robot_pen_mm = pen_mm
            other_g = g2 if r1 else g1
            if other_g not in support_gids and pen_mm > max_robot_non_support_pen_mm:
                max_robot_non_support_pen_mm = pen_mm

    # Explicit static-vs-static & visual-link geometric penetration check via mj_geomDistance
    # with conservative AABB/plane broad-phase culling
    c_obj = cache if cache is not None else _build_geom_check_cache(m, d, kin, robot_bodies, support_gids)
    rob_c, rob_h, rob_mn, rob_mx = _vec_geom_world_aabb(m, d, c_obj.robot_gids_arr)
    base_bodies = c_obj.base_bodies

    max_robot_static_pen_mm = 0.0
    max_housing_support_pen_mm = 0.0
    max_articulated_support_pen_mm = 0.0
    fromto = np.zeros(6, dtype=np.float64)
    has_static_fin = c_obj.static_fin_ids.shape[0] > 0
    has_free_fin = c_obj.free_fin_ids.shape[0] > 0
    has_sup_fin = c_obj.support_fin_ids.shape[0] > 0

    dist_calls = 0
    for ri, rg in enumerate(c_obj.robot_gids):
        if deadline_monotonic is not None and (ri & 7) == 0 and time.monotonic() >= deadline_monotonic:
            return _t0_timeout_res()
        rb_i = int(c_obj.robot_body_ids[ri])
        rmn = rob_mn[ri]
        rmx = rob_mx[ri]
        rc_i = rob_c[ri]
        rh_i = rob_h[ri]

        # Non-support static collidable fixtures (finite + planes)
        if has_static_fin:
            mask = (
                (rmx[0] >= c_obj.static_fin_mn_pad[:, 0]) & (rmn[0] <= c_obj.static_fin_mx_pad[:, 0])
                & (rmx[1] >= c_obj.static_fin_mn_pad[:, 1]) & (rmn[1] <= c_obj.static_fin_mx_pad[:, 1])
                & (rmx[2] >= c_obj.static_fin_mn_pad[:, 2]) & (rmn[2] <= c_obj.static_fin_mx_pad[:, 2])
            )
            for sg in c_obj.static_fin_ids[mask]:
                if deadline_monotonic is not None and (dist_calls & 7) == 0 and time.monotonic() >= deadline_monotonic:
                    return _t0_timeout_res()
                dist_calls += 1
                dist = float(mj.mj_geomDistance(m, d, rg, int(sg), 0.02, fromto))
                if dist < 0.0:
                    pen_mm = -dist * 1000.0
                    if pen_mm > max_robot_static_pen_mm:
                        max_robot_static_pen_mm = pen_mm
        for sg, pp, pn, pan in c_obj.static_planes:
            if _plane_aabb_clearly_separated(rc_i, rh_i, pp, pn, pan):
                continue
            if deadline_monotonic is not None and (dist_calls & 7) == 0 and time.monotonic() >= deadline_monotonic:
                return _t0_timeout_res()
            dist_calls += 1
            dist = float(mj.mj_geomDistance(m, d, rg, sg, 0.02, fromto))
            if dist < 0.0:
                pen_mm = -dist * 1000.0
                if pen_mm > max_robot_static_pen_mm:
                    max_robot_static_pen_mm = pen_mm

        # Non-support free-body collidable geoms
        if has_free_fin:
            mask = (
                (rmx[0] >= c_obj.free_fin_mn_pad[:, 0]) & (rmn[0] <= c_obj.free_fin_mx_pad[:, 0])
                & (rmx[1] >= c_obj.free_fin_mn_pad[:, 1]) & (rmn[1] <= c_obj.free_fin_mx_pad[:, 1])
                & (rmx[2] >= c_obj.free_fin_mn_pad[:, 2]) & (rmn[2] <= c_obj.free_fin_mx_pad[:, 2])
            )
            for fg in c_obj.free_fin_ids[mask]:
                if deadline_monotonic is not None and (dist_calls & 7) == 0 and time.monotonic() >= deadline_monotonic:
                    return _t0_timeout_res()
                dist_calls += 1
                dist = float(mj.mj_geomDistance(m, d, rg, int(fg), 0.02, fromto))
                if dist < 0.0:
                    pen_mm = -dist * 1000.0
                    if pen_mm > max_robot_static_pen_mm:
                        max_robot_static_pen_mm = pen_mm
        for fg, _, pp, pn, pan in c_obj.free_planes:
            if _plane_aabb_clearly_separated(rc_i, rh_i, pp, pn, pan):
                continue
            if deadline_monotonic is not None and (dist_calls & 7) == 0 and time.monotonic() >= deadline_monotonic:
                return _t0_timeout_res()
            dist_calls += 1
            dist = float(mj.mj_geomDistance(m, d, rg, fg, 0.02, fromto))
            if dist < 0.0:
                pen_mm = -dist * 1000.0
                if pen_mm > max_robot_static_pen_mm:
                    max_robot_static_pen_mm = pen_mm

        # Support geoms (for BOTH fixed base housing AND articulated/visual-only links, never exempt!)
        if has_sup_fin:
            mask = (
                (rmx[0] >= c_obj.support_fin_mn_pad[:, 0]) & (rmn[0] <= c_obj.support_fin_mx_pad[:, 0])
                & (rmx[1] >= c_obj.support_fin_mn_pad[:, 1]) & (rmn[1] <= c_obj.support_fin_mx_pad[:, 1])
                & (rmx[2] >= c_obj.support_fin_mn_pad[:, 2]) & (rmn[2] <= c_obj.support_fin_mx_pad[:, 2])
            )
            for spg in c_obj.support_fin_ids[mask]:
                if deadline_monotonic is not None and (dist_calls & 7) == 0 and time.monotonic() >= deadline_monotonic:
                    return _t0_timeout_res()
                dist_calls += 1
                dist = float(mj.mj_geomDistance(m, d, rg, int(spg), 0.02, fromto))
                if dist < 0.0:
                    pen_mm = -dist * 1000.0
                    if rb_i in base_bodies:
                        if pen_mm > max_housing_support_pen_mm:
                            max_housing_support_pen_mm = pen_mm
                    else:
                        if pen_mm > max_articulated_support_pen_mm:
                            max_articulated_support_pen_mm = pen_mm
        for spg, pp, pn, pan in c_obj.support_planes:
            if _plane_aabb_clearly_separated(rc_i, rh_i, pp, pn, pan):
                continue
            if deadline_monotonic is not None and (dist_calls & 7) == 0 and time.monotonic() >= deadline_monotonic:
                return _t0_timeout_res()
            dist_calls += 1
            dist = float(mj.mj_geomDistance(m, d, rg, spg, 0.02, fromto))
            if dist < 0.0:
                pen_mm = -dist * 1000.0
                if rb_i in base_bodies:
                    if pen_mm > max_housing_support_pen_mm:
                        max_housing_support_pen_mm = pen_mm
                else:
                    if pen_mm > max_articulated_support_pen_mm:
                        max_articulated_support_pen_mm = pen_mm

    if deadline_monotonic is not None and time.monotonic() >= deadline_monotonic:
        return _t0_timeout_res()
    max_robot_self_pen_mm = _max_robot_self_geom_pen_mm(
        m, d, c_obj.robot_gids, cache=c_obj, robot_mn=rob_mn, robot_mx=rob_mx,
        deadline_monotonic=deadline_monotonic,
    )
    if (not math.isfinite(max_robot_self_pen_mm)) or (
        deadline_monotonic is not None and time.monotonic() >= deadline_monotonic
    ):
        return _t0_timeout_res()

    max_robot_non_support_pen_mm = max(max_robot_non_support_pen_mm, max_robot_static_pen_mm, max_robot_self_pen_mm)
    max_robot_pen_mm = max(
        max_robot_pen_mm,
        max_robot_static_pen_mm,
        max_robot_self_pen_mm,
        max_housing_support_pen_mm,
        max_articulated_support_pen_mm,
    )
    max_total_pen_mm = max(
        max_total_pen_mm,
        max_robot_static_pen_mm,
        max_robot_self_pen_mm,
        max_housing_support_pen_mm,
        max_articulated_support_pen_mm,
    )

    return {
        "max_total_pen_mm": round(max_total_pen_mm, 3),
        "max_robot_pen_mm": round(max_robot_pen_mm, 3),
        "max_robot_non_support_pen_mm": round(max_robot_non_support_pen_mm, 3),
        "max_robot_static_geom_pen_mm": round(max_robot_static_pen_mm, 3),
        "max_robot_self_geom_pen_mm": round(max_robot_self_pen_mm, 3),
        "max_housing_support_geom_pen_mm": round(max_housing_support_pen_mm, 3),
        "max_articulated_support_geom_pen_mm": round(max_articulated_support_pen_mm, 3),
        "_raw_max_total_pen_mm": float(max_total_pen_mm),
        "_raw_max_robot_pen_mm": float(max_robot_pen_mm),
        "_raw_max_robot_non_support_pen_mm": float(max_robot_non_support_pen_mm),
    }


def _strip_raw_keys(d: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in d.items() if not k.startswith("_raw_")}


def _probe_main_cam_visual(
    m: mj.MjModel,
    d: mj.MjData,
    kin: ArmKinematics,
    robot_bodies: set[int],
) -> dict[str, Any]:
    """Capture unrounded & rounded znear, full robot-geom near-plane surface clearance, and real main_cam render metrics."""
    cid = _get_main_cam_id(m)
    znear_m = _compute_znear_m(m)
    info: dict[str, Any] = {
        "cam_id": cid,
        "znear_m": round(znear_m, 5),
        "_raw_znear_m": float(znear_m),
        "base_in_fov": _point_in_main_cam_fov(m, d, kin.base_pos, margin=1.02),
        "shoulder_in_fov": _point_in_main_cam_fov(m, d, kin.shoulder_pos, margin=1.02),
        "tip_in_fov": _point_in_main_cam_fov(m, d, d.xpos[kin.tip_bid], margin=1.02),
        "min_arm_depth_m": None,
        "_raw_min_arm_depth_m": None,
        "min_robot_geom_surface_depth_m": None,
        "_raw_min_robot_geom_surface_depth_m": None,
        "render_checked": False,
        "gl_backend": os.environ.get("MUJOCO_GL", "default"),
        "mujoco_version": str(getattr(mj, "__version__", "unknown")),
        "mean_luma": None,
        "dark_frac": None,
        "arm_pixel_frac": None,
    }
    if cid >= 0:
        depths = []
        for pt in (kin.base_pos, kin.shoulder_pos, d.xpos[kin.tip_bid]):
            z_d, _, _ = _camera_point_depth_and_ndc(m, d, cid, pt)
            depths.append(z_d)
        raw_min_arm = float(min(depths))
        info["_raw_min_arm_depth_m"] = raw_min_arm
        info["min_arm_depth_m"] = round(raw_min_arm, 4)

        # Measure nearest surface of EVERY robot link/geom along camera optical axis
        cpos = d.cam_xpos[cid]
        fwd = -d.cam_xmat[cid].reshape(3, 3)[:, 2]
        surf_depths: list[float] = []
        for gi in range(m.ngeom):
            if int(m.geom_bodyid[gi]) not in robot_bodies:
                continue
            gd = float(np.dot(d.geom_xpos[gi] - cpos, fwd)) - float(m.geom_rbound[gi])
            surf_depths.append(gd)
        raw_min_surf = float(min(surf_depths)) if surf_depths else raw_min_arm
        info["_raw_min_robot_geom_surface_depth_m"] = raw_min_surf
        info["min_robot_geom_surface_depth_m"] = round(raw_min_surf, 4)

    if cid < 0:
        return info

    ren = None
    try:
        ren = mj.Renderer(m, height=240, width=320)
        ren.update_scene(d, camera=cid)
        rgb = ren.render()
        luma = 0.299 * rgb[:, :, 0].astype(np.float32) + 0.587 * rgb[:, :, 1].astype(np.float32) + 0.114 * rgb[:, :, 2].astype(np.float32)
        info["mean_luma"] = round(float(luma.mean()), 2)
        info["dark_frac"] = round(float((luma < 20.0).mean()), 4)

        ren.enable_segmentation_rendering()
        ren.update_scene(d, camera=cid)
        seg = ren.render()
        # seg[:, :, 0] is object id, seg[:, :, 1] is mjtObj (GEOM = 5)
        geom_ids = seg[:, :, 0]
        obj_types = seg[:, :, 1]
        is_geom = (obj_types == int(mj.mjtObj.mjOBJ_GEOM)) & (geom_ids >= 0) & (geom_ids < m.ngeom)
        if np.any(is_geom):
            arm_mask = np.zeros(m.ngeom, dtype=bool)
            for gi in range(m.ngeom):
                if int(m.geom_bodyid[gi]) in robot_bodies:
                    arm_mask[gi] = True
            arm_px = arm_mask[geom_ids[is_geom]].sum()
            info["arm_pixel_frac"] = round(float(arm_px) / float(seg.shape[0] * seg.shape[1]), 5)
        else:
            info["arm_pixel_frac"] = 0.0
        info["render_checked"] = True
    except (mj.FatalError, RuntimeError, OSError, ValueError):
        info["render_checked"] = False
    finally:
        if ren is not None:
            ren.close()
    return info


def _check_visual_preservation(
    base_vis: dict[str, Any],
    cand_vis: dict[str, Any],
    *,
    require_render_check: bool = True,
) -> tuple[bool, str]:
    """Strict visual guard comparing unrounded raw floats: znear <= 0.045m, full geom clearance, mandatory render."""
    zc = float(cand_vis.get("_raw_znear_m", cand_vis["znear_m"]))
    if zc > MAX_ZNEAR_M:
        return False, f"znear_exceeded_0.045m ({zc:.6f}m)"

    if int(base_vis["cam_id"]) < 0:
        return True, "no_camera"

    if bool(base_vis["base_in_fov"]) and not bool(cand_vis["base_in_fov"]):
        return False, "base_left_main_cam_fov"
    base_vis_pts = int(bool(base_vis["base_in_fov"])) + int(bool(base_vis["shoulder_in_fov"])) + int(bool(base_vis["tip_in_fov"]))
    cand_vis_pts = int(bool(cand_vis["base_in_fov"])) + int(bool(cand_vis["shoulder_in_fov"])) + int(bool(cand_vis["tip_in_fov"]))
    if base_vis_pts >= 2 and cand_vis_pts < 2:
        return False, "arm_links_left_main_cam_fov"

    min_d = cand_vis.get("_raw_min_arm_depth_m", cand_vis.get("min_arm_depth_m"))
    if min_d is not None and float(min_d) < max(MAX_ZNEAR_M, zc) + 0.04:
        return False, f"arm_clipped_near_plane ({float(min_d):.4f}m)"

    min_surf_d = cand_vis.get("_raw_min_robot_geom_surface_depth_m", cand_vis.get("min_robot_geom_surface_depth_m"))
    if min_surf_d is not None and float(min_surf_d) < max(zc, 0.015) + 0.01:
        return False, f"robot_geom_surface_clipped_near_plane ({float(min_surf_d):.4f}m)"

    both_rendered = bool(base_vis.get("render_checked")) and bool(cand_vis.get("render_checked"))
    if require_render_check and not both_rendered:
        return False, "render_check_unavailable"

    if both_rendered:
        l0 = float(base_vis["mean_luma"])
        lc = float(cand_vis["mean_luma"])
        d0 = float(base_vis["dark_frac"])
        dc = float(cand_vis["dark_frac"])
        a0 = float(base_vis["arm_pixel_frac"])
        ac = float(cand_vis["arm_pixel_frac"])
        if lc < max(15.0, l0 * 0.65 - 5.0) or lc > min(245.0, l0 * 1.35 + 15.0):
            return False, f"mean_luma_shifted ({l0:.1f} -> {lc:.1f})"
        if dc > min(0.85, max(0.35, d0 + 0.15)):
            return False, f"dark_frac_regressed ({d0:.3f} -> {dc:.3f})"
        if a0 >= 0.003 and ac < max(0.002, 0.30 * a0):
            return False, f"arm_visibility_dropped ({a0:.4f} -> {ac:.4f})"
    return True, "ok"


def _rebase_relative_paths(root: ET.Element, src_dir: Path, dst_dir: Path) -> None:
    """Rebase relative asset/include paths respecting MuJoCo <compiler assetdir/meshdir/texturedir/strippath> semantics."""
    src_r = src_dir.resolve()
    dst_r = dst_dir.resolve()
    if src_r == dst_r:
        return

    def _rel(raw: str) -> str:
        p = Path(raw)
        if p.is_absolute():
            return raw
        return os.path.relpath(str((src_r / p).resolve()), str(dst_r))

    compilers = root.findall(".//compiler")
    has_assetdir = False
    for comp in compilers:
        for attr in ("assetdir", "meshdir", "texturedir"):
            val = comp.get(attr)
            if val:
                if attr == "assetdir":
                    has_assetdir = True
                comp.set(attr, _rel(val))

    if not has_assetdir:
        if compilers:
            compilers[-1].set("assetdir", _rel("."))
        else:
            comp = ET.Element("compiler", {"assetdir": _rel(".")})
            root.insert(0, comp)

    for elem in root.iter("include"):
        val = elem.get("file")
        if val and not Path(val).is_absolute():
            elem.set("file", _rel(val))


def _export_unchanged_xml(src_xml: Path, dst_xml: Path) -> None:
    """Export an unmodified scene XML to dst_xml, rebasing relative paths and verifying reload if cross-directory."""
    if dst_xml.resolve() == src_xml.resolve():
        return
    dst_xml.parent.mkdir(parents=True, exist_ok=True)
    if dst_xml.parent.resolve() == src_xml.parent.resolve():
        shutil.copy2(src_xml, dst_xml)
    else:
        t_cp = ET.parse(src_xml)
        _rebase_relative_paths(t_cp.getroot(), src_xml.parent, dst_xml.parent)
        t_cp.write(dst_xml, encoding="utf-8", xml_declaration=False)
        mj.MjModel.from_xml_path(str(dst_xml))


def _apply_root_pose_delta_xml(
    src_xml: Path,
    dst_xml: Path,
    root_name: str,
    dx: float,
    dy: float,
    dyaw_rad: float,
    is_free_base: bool,
    m_ref: mj.MjModel,
    d_ref: mj.MjData,
    root_bid: int,
    *,
    dz: float = 0.0,
    enforce_max_znear_m: float | None = MAX_ZNEAR_M,
) -> None:
    """Write a copy of src_xml with robot root body translated by (dx, dy, dz) and rotated by dyaw_rad around Z.

    Also clamps <visual><map znear> when needed so calibrated output strictly obeys znear <= 0.045m,
    and expresses the rewritten pose in parent-body local frame if root_bid is nested inside a parent <body>.
    """
    tree = ET.parse(src_xml)
    root = tree.getroot()
    parent_map = {ch: par for par in root.iter() for ch in par}
    target_el = None
    for b_el in root.findall(".//body"):
        if (b_el.get("name") or "") == root_name:
            target_el = b_el
            break
    if target_el is None:
        raise RuntimeError(f"Root body '{root_name}' not found in {src_xml}")

    old_world_pos = d_ref.xpos[root_bid].copy()
    new_world_pos = old_world_pos + np.array([dx, dy, dz], dtype=np.float64)
    old_world_R = d_ref.xmat[root_bid].reshape(3, 3)
    c, s = math.cos(dyaw_rad), math.sin(dyaw_rad)
    Rz = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    new_world_R = Rz @ old_world_R

    # Express new pose in parent-body frame (world frame when parent_bid == 0)
    parent_bid = int(m_ref.body_parentid[root_bid])
    if parent_bid > 0:
        p_par = d_ref.xpos[parent_bid]
        R_par = d_ref.xmat[parent_bid].reshape(3, 3)
        new_pos = R_par.T @ (new_world_pos - p_par)
        new_R = R_par.T @ new_world_R
    else:
        new_pos = new_world_pos
        new_R = new_world_R

    new_quat = np.zeros(4, dtype=np.float64)
    mj.mju_mat2Quat(new_quat, np.ascontiguousarray(new_R.reshape(9), dtype=np.float64))
    qn = float(np.linalg.norm(new_quat))
    if qn > 1e-12:
        new_quat /= qn

    # Handle MuJoCo <frame pos="..." quat="..."> wrappers safely:
    # ONLY walk up enclosing single-child <frame> wrappers; refuse shared multi-child frames to prevent corrupting siblings.
    pose_el = target_el
    cur = parent_map.get(target_el)
    while cur is not None and cur.tag == "frame":
        if len(list(cur)) != 1:
            raise ValueError(f"Root body '{root_name}' resides inside a shared multi-child <frame>; refusing unsafe rewrite")
        for attr in ("pos", "quat", "euler", "axisangle", "xyaxes", "zaxis"):
            if attr in pose_el.attrib:
                del pose_el.attrib[attr]
        pose_el = cur
        cur = parent_map.get(cur)

    pose_el.set("pos", " ".join(f"{v:.6f}" for v in new_pos))
    pose_el.set("quat", " ".join(f"{v:.7f}" for v in new_quat))
    for alt in ("euler", "axisangle", "xyaxes", "zaxis"):
        if alt in pose_el.attrib:
            del pose_el.attrib[alt]

    if is_free_base:
        jadr = int(m_ref.body_jntadr[root_bid])
        qadr = int(m_ref.jnt_qposadr[jadr])
        q_rot = np.array([math.cos(0.5 * dyaw_rad), 0.0, 0.0, math.sin(0.5 * dyaw_rad)], dtype=np.float64)
        for k_el in root.findall(".//keyframe/key"):
            qtxt = k_el.get("qpos")
            if not qtxt:
                continue
            qvals = [float(x) for x in qtxt.split()]
            if len(qvals) == m_ref.nq:
                qvals[qadr] += dx
                qvals[qadr + 1] += dy
                qk = np.array(qvals[qadr + 3:qadr + 7], dtype=np.float64)
                qout = np.zeros(4, dtype=np.float64)
                mj.mju_mulQuat(qout, q_rot, qk)
                qon = float(np.linalg.norm(qout))
                if qon > 1e-12:
                    qout /= qon
                qvals[qadr + 3:qadr + 7] = qout.tolist()
                k_el.set("qpos", " ".join(f"{v:.8g}" for v in qvals))

    # Clamp <visual><map znear> on calibrated XML so actual near plane strictly satisfies <= 0.045m
    if enforce_max_znear_m is not None:
        cur_znear = _compute_znear_m(m_ref)
        if cur_znear > float(enforce_max_znear_m) - 0.002:
            extent = max(float(m_ref.stat.extent), 1e-3)
            target_znear_attr = min(0.04, max(0.0005, (0.78 * float(enforce_max_znear_m)) / extent))
            vis_el = root.find("visual")
            if vis_el is None:
                vis_el = ET.SubElement(root, "visual")
            map_el = vis_el.find("map")
            if map_el is None:
                map_el = ET.SubElement(vis_el, "map")
            map_el.set("znear", f"{target_znear_attr:.6f}")

    dst_xml.parent.mkdir(parents=True, exist_ok=True)
    _rebase_relative_paths(root, src_xml.parent, dst_xml.parent)
    tree.write(dst_xml, encoding="utf-8", xml_declaration=False)


def run_settle_check(
    scene_xml: Path,
    keyframe: str = "arm_home",
    settle_seconds: float = 2.0,
    *,
    model: mj.MjModel | None = None,
    deadline_monotonic: float | None = None,
) -> dict[str, Any]:
    """Independent native-gravity settle verification on candidate scene XML."""
    settle_val = float(settle_seconds)
    if not math.isfinite(settle_val) or settle_val < 0.0:
        raise ValueError(f"settle_seconds must be finite and non-negative, got {settle_seconds!r}")
    eff_settle_s = max(0.5, settle_val)
    if deadline_monotonic is not None and time.monotonic() >= deadline_monotonic:
        return {
            "ok": False,
            "timed_out": True,
            "settle_seconds": round(eff_settle_s, 3),
            "nan_detected": False,
            "max_penetration_mm": 0.0,
            "max_free_disp_mm": 0.0,
        }
    m = model if model is not None else mj.MjModel.from_xml_path(str(scene_xml))
    d = mj.MjData(m)
    kid = mj.mj_name2id(m, mj.mjtObj.mjOBJ_KEY, keyframe)
    if kid < 0:
        kid = mj.mj_name2id(m, mj.mjtObj.mjOBJ_KEY, "stand")
    if kid >= 0:
        mj.mj_resetDataKeyframe(m, d, kid)
    mj.mj_forward(m, d)

    free_init: dict[int, np.ndarray] = {}
    for jid in range(m.njnt):
        if int(m.jnt_type[jid]) == int(mj.mjtJoint.mjJNT_FREE):
            bid = int(m.jnt_bodyid[jid])
            free_init[bid] = d.xpos[bid].copy()

    u_hold = d.ctrl.copy()
    n_steps = max(1, int(round(eff_settle_s / float(m.opt.timestep))))
    max_pen_mm = 0.0
    nan_hit = False
    timed_out = False
    for step_i in range(n_steps):
        if (
            deadline_monotonic is not None
            and (step_i % SETTLE_DEADLINE_CHECK_STRIDE) == 0
            and time.monotonic() >= deadline_monotonic
        ):
            timed_out = True
            break
        if m.nu > 0:
            d.ctrl[:] = u_hold
        mj.mj_step(m, d)
        if not (np.all(np.isfinite(d.qpos)) and np.all(np.isfinite(d.qvel))):
            nan_hit = True
            break
        for ci in range(d.ncon):
            dist = float(d.contact[ci].dist)
            if dist < 0.0 and -dist * 1000.0 > max_pen_mm:
                max_pen_mm = -dist * 1000.0

    # Final post-loop deadline check so expiry during the trailing batch (< stride steps) still fails closed.
    if (not timed_out) and deadline_monotonic is not None and time.monotonic() >= deadline_monotonic:
        timed_out = True

    max_free_disp_mm = 0.0
    for bid, p0 in free_init.items():
        disp = float(np.linalg.norm(d.xpos[bid] - p0)) * 1000.0
        if disp > max_free_disp_mm:
            max_free_disp_mm = disp

    ok = bool((not timed_out) and (not nan_hit) and max_pen_mm <= 5.0 and max_free_disp_mm <= 10.0)
    res: dict[str, Any] = {
        "ok": ok,
        "settle_seconds": round(eff_settle_s, 3),
        "nan_detected": nan_hit,
        "max_penetration_mm": round(max_pen_mm, 3),
        "max_free_disp_mm": round(max_free_disp_mm, 3),
    }
    if timed_out:
        res["timed_out"] = True
    return res


def _eval_inverse_transform_ik(
    m0: mj.MjModel,
    d0: mj.MjData,
    kin0: ArmKinematics,
    tgt_pts: np.ndarray,
    dx: float,
    dy: float,
    dyaw_deg: float,
    *,
    dz: float = 0.0,
    max_iters: int = 28,
    abort_above_mm: float = float("inf"),
    must_reach_indices: tuple[int, ...] = (),
    reach_tol_mm: float = 25.0,
    deadline_monotonic: float | None = None,
) -> float:
    """Exact in-memory DLS IK for a rigid base pose delta (dx, dy, dz, dyaw) via inverse target transform."""
    new_base = kin0.base_pos + np.array([dx, dy, dz], dtype=np.float64)
    yr = math.radians(-dyaw_deg)
    cy, sy = math.cos(yr), math.sin(yr)
    Rinv = np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    # Check previously reachable targets first (no-regression fast abort), then farthest remaining targets
    dists = np.linalg.norm(tgt_pts - new_base, axis=1)
    must_set = set(must_reach_indices)
    must_order = sorted(must_reach_indices, key=lambda i: -float(dists[i]))
    rest_order = [int(i) for i in np.argsort(-dists) if int(i) not in must_set]
    max_err_mm = 0.0
    for idx in must_order + rest_order:
        if deadline_monotonic is not None and time.monotonic() >= deadline_monotonic:
            return float("inf")
        tp = tgt_pts[idx]
        tl = kin0.base_pos + Rinv @ (tp - new_base)
        err_m = solve_dls_position_ik(
            m0, d0, kin0, tl, max_iters=max_iters, deadline_monotonic=deadline_monotonic,
        )
        if not math.isfinite(err_m):
            return float("inf")
        err_mm = err_m * 1000.0
        if idx in must_set and err_mm > reach_tol_mm:
            return float("inf")
        if err_mm > max_err_mm:
            max_err_mm = err_mm
            if max_err_mm > abort_above_mm:
                return max_err_mm
    return max_err_mm


def _dedup_yaws(yaws_deg: list[float], tol_deg: float = 8.0) -> list[float]:
    out: list[float] = []
    for y in yaws_deg:
        yn = math.degrees(math.atan2(math.sin(math.radians(y)), math.cos(math.radians(y))))
        if all(abs(math.degrees(math.atan2(math.sin(math.radians(yn - prev)), math.cos(math.radians(yn - prev))))) >= tol_deg for prev in out):
            out.append(round(yn, 1))
    return out


def _generate_feasible_xy_candidates(
    m0: mj.MjModel,
    d0: mj.MjData,
    kin0: ArmKinematics,
    tgt_pts: np.ndarray,
    eff_max_shift_m: float,
    support: dict[str, Any] | None,
    obstacles: list[dict[str, Any]],
    local_corners_xy: np.ndarray,
    base_in_cam0: bool,
    *,
    base_z_lo: float | None = None,
    step_down_supports: list[dict[str, Any]] | None = None,
    deadline_monotonic: float | None = None,
) -> list[tuple[float, float, float, float, float, float]]:
    """Build BFS-feasible XY(+step-down Z) candidates within eff_max_shift_m, filtered by support, obstacles, and FOV.

    Returns list of `(est_err_m, snorm, dx, dy, dz, align_deg)`.
    """
    centroid_xy = tgt_pts[:, :2].mean(axis=0)
    sh_off = kin0.shoulder_pos - kin0.base_pos
    sh_xy_norm = float(np.linalg.norm(sh_off[:2]))
    cur_yaw = math.atan2(float(sh_off[1]), float(sh_off[0])) if sh_xy_norm > 1e-4 else 0.0

    # Connected-component BFS over full adaptive disk [0..eff_max_shift_m] (never tunnels through walls!)
    step_m = 0.015 if eff_max_shift_m <= 0.30 else max(0.02, eff_max_shift_m / 18.0)
    xy_nodes = _reachable_free_xy_grid(
        kin0.base_pos, eff_max_shift_m, support, obstacles, local_corners_xy,
        step_m=step_m, base_z_lo=base_z_lo, step_down_supports=step_down_supports,
        deadline_monotonic=deadline_monotonic,
    )

    feasible: list[tuple[float, float, float, float, float, float]] = []
    cid0 = _get_main_cam_id(m0)

    for ni, (dx, dy, dz) in enumerate(xy_nodes):
        if deadline_monotonic is not None and (ni & 31) == 0 and time.monotonic() >= deadline_monotonic:
            break
        snorm = math.hypot(dx, dy)
        if snorm > eff_max_shift_m + 1e-6:
            continue
        nb = kin0.base_pos + np.array([dx, dy, dz], dtype=np.float64)
        if base_in_cam0 and not _point_in_main_cam_fov(m0, d0, nb, margin=1.02):
            continue
        if cid0 >= 0:
            z_d, _, _ = _camera_point_depth_and_ndc(m0, d0, cid0, nb)
            if z_d < MAX_ZNEAR_M + 0.04:
                continue

        # Estimate optimal shoulder-aimed 3D reach excess (accounts for shoulder XY offset under yaw!)
        rel_c = centroid_xy - nb[:2]
        des_yaw = math.atan2(float(rel_c[1]), float(rel_c[0])) if float(np.linalg.norm(rel_c)) > 1e-4 else cur_yaw
        align_deg = math.degrees(math.atan2(math.sin(des_yaw - cur_yaw), math.cos(des_yaw - cur_yaw)))
        best_est = float("inf")
        for yaw_try in (0.0, align_deg):
            yr = math.radians(yaw_try)
            cy, sy = math.cos(yr), math.sin(yr)
            sh_rot = np.array([
                cy * sh_off[0] - sy * sh_off[1],
                sy * sh_off[0] + cy * sh_off[1],
                sh_off[2],
            ], dtype=np.float64)
            sh_cand = nb + sh_rot
            dists_3d = np.linalg.norm(tgt_pts - sh_cand, axis=1)
            max_d = float(np.max(dists_3d))
            min_d = float(np.min(dists_3d))
            inner_guard = max(0.35 * kin0.fk_max_reach_3d_m, kin0.fk_min_reach_3d_m + 0.025)
            inner_pen = max(0.0, inner_guard - min_d)
            est = (max_d - kin0.fk_max_reach_3d_m) + inner_pen
            if est < best_est:
                best_est = est
        feasible.append((best_est, snorm, float(dx), float(dy), float(dz), float(align_deg)))
    return feasible


def _build_report_envelope(
    *,
    status: str,
    calibrated: bool,
    root_body: str | None,
    before: dict[str, Any] | None,
    after: dict[str, Any] | None,
    source_sha256: str,
    output_sha256: str | None = None,
    dx_m: float = 0.0,
    dy_m: float = 0.0,
    dz_m: float = 0.0,
    dyaw_deg: float = 0.0,
    base_in_main_cam: bool | None = None,
    eff_max_shift_m: float | None = None,
    settle_check: dict[str, Any] | None = None,
    t0_contacts: dict[str, Any] | None = None,
    visual_check: dict[str, Any] | None = None,
    reason: str | None = None,
    candidates_tested: int | None = None,
    elapsed_s: float | None = None,
    max_time_s: float | None = None,
    budget_exhausted: bool = False,
) -> dict[str, Any]:
    shift_m = round(math.hypot(dx_m, dy_m), 4)
    rep: dict[str, Any] = {
        "status": status,
        "calibrated": bool(calibrated),
        "ik_err_before_mm": before["max_ik_err_mm"] if isinstance(before, dict) else None,
        "ik_err_after_mm": after["max_ik_err_mm"] if isinstance(after, dict) else None,
        "base_shift_m": shift_m,
        "base_yaw_delta_deg": round(float(dyaw_deg), 2),
    }
    if root_body is not None:
        rep["root_body"] = root_body
    if eff_max_shift_m is not None:
        rep["effective_max_shift_m"] = round(float(eff_max_shift_m), 4)
    if calibrated:
        rep["adjustment"] = {
            "dx_m": round(float(dx_m), 4),
            "dy_m": round(float(dy_m), 4),
            "dz_m": round(float(dz_m), 4),
            "shift_mm": round(math.hypot(dx_m, dy_m) * 1000.0, 2),
            "dyaw_deg": round(float(dyaw_deg), 2),
            "base_in_main_cam": bool(base_in_main_cam),
        }
    if before is not None:
        rep["before"] = before
    if after is not None:
        rep["after"] = after
    if settle_check is not None:
        rep["settle_check"] = settle_check
    if t0_contacts is not None:
        rep["t0_contacts"] = t0_contacts
    if visual_check is not None:
        rep["visual_check"] = visual_check
    if reason is not None:
        rep["reason"] = reason
    if candidates_tested is not None:
        rep["candidates_tested"] = int(candidates_tested)
    if elapsed_s is not None:
        rep["elapsed_s"] = round(float(elapsed_s), 3)
    if max_time_s is not None:
        rep["max_time_s"] = round(float(max_time_s), 3)
    rep["budget_exhausted"] = bool(budget_exhausted)
    rep["source_sha256"] = source_sha256
    if output_sha256 is not None:
        rep["output_sha256"] = output_sha256
    return rep


def calibrate_scene_reachability(
    src_xml: Path,
    dst_xml: Path,
    *,
    vision_json: Path | None = None,
    keyframe: str = "arm_home",
    reach_tol_mm: float = 25.0,
    max_shift_m: float | None = None,
    settle_seconds: float = 2.0,
    max_time_s: float = DEFAULT_MAX_TIME_S,
) -> dict[str, Any]:
    """Measure reachability and apply collision-checked, visual-preserving base calibration if unreachable.

    Zero-regression guarantee: if `before['all_reachable']` is True, `status == 'already_reachable'`
    and no robot pose is mutated (same-directory export is byte-identical; cross-directory export
    performs path-rebased XML export).

    Enforces a cooperative monotonic wall-clock budget (`max_time_s`, default 90.0 s) across arm
    discovery, baseline evaluation, Phase A search, Phase B verification, and native-gravity settle
    checks so Stage 2f exits cleanly with the best fully-verified feasible candidate found within
    budget (or the unchanged original scene if none qualified; blocking native MuJoCo compile/render
    calls complete before the next checkpoint).
    """
    t_start = time.monotonic()
    src_xml = Path(src_xml)
    dst_xml = Path(dst_xml)
    if not src_xml.is_file():
        return {
            "status": "failed_missing_scene",
            "calibrated": False,
            "ik_err_before_mm": None,
            "ik_err_after_mm": None,
            "base_shift_m": 0.0,
            "base_yaw_delta_deg": 0.0,
            "budget_exhausted": False,
            "elapsed_s": round(time.monotonic() - t_start, 3),
            "reason": f"Scene XML not found: {src_xml}",
        }
    src_sha_before = _sha256_file(src_xml)
    try:
        tol_f = float(reach_tol_mm)
        settle_f = float(settle_seconds)
        max_time_f = float(max_time_s)
    except (TypeError, ValueError, OverflowError) as exc:
        _export_unchanged_xml(src_xml, dst_xml)
        return _build_report_envelope(
            status="failed_invalid_parameter",
            calibrated=False,
            root_body=None,
            before=None,
            after=None,
            source_sha256=src_sha_before,
            output_sha256=_sha256_file(dst_xml),
            elapsed_s=time.monotonic() - t_start,
            reason=f"Invalid numeric parameter: {exc}",
        )
    if (not math.isfinite(tol_f)) or tol_f <= 0.0:
        _export_unchanged_xml(src_xml, dst_xml)
        return _build_report_envelope(
            status="failed_invalid_parameter",
            calibrated=False,
            root_body=None,
            before=None,
            after=None,
            source_sha256=src_sha_before,
            output_sha256=_sha256_file(dst_xml),
            elapsed_s=time.monotonic() - t_start,
            reason=f"Invalid reach_tol_mm: {reach_tol_mm!r}",
        )
    if (not math.isfinite(settle_f)) or settle_f < 0.0:
        _export_unchanged_xml(src_xml, dst_xml)
        return _build_report_envelope(
            status="failed_invalid_parameter",
            calibrated=False,
            root_body=None,
            before=None,
            after=None,
            source_sha256=src_sha_before,
            output_sha256=_sha256_file(dst_xml),
            elapsed_s=time.monotonic() - t_start,
            reason=f"Invalid settle_seconds: {settle_seconds!r}",
        )
    if (not math.isfinite(max_time_f)) or max_time_f <= 0.0:
        _export_unchanged_xml(src_xml, dst_xml)
        return _build_report_envelope(
            status="failed_invalid_parameter",
            calibrated=False,
            root_body=None,
            before=None,
            after=None,
            source_sha256=src_sha_before,
            output_sha256=_sha256_file(dst_xml),
            elapsed_s=time.monotonic() - t_start,
            reason=f"Invalid max_time_s: {max_time_s!r}",
        )

    finalize_margin_s = min(1.0, 0.05 * max_time_f)
    search_deadline = t_start + max(0.0, max_time_f - finalize_margin_s)
    phase_a_deadline = t_start + 0.45 * max(0.0, max_time_f - finalize_margin_s)

    try:
        m0 = mj.MjModel.from_xml_path(str(src_xml))
    except (mj.FatalError, ValueError, OSError) as exc:
        return _build_report_envelope(
            status="failed_xml_load",
            calibrated=False,
            root_body=None,
            before=None,
            after=None,
            source_sha256=src_sha_before,
            elapsed_s=time.monotonic() - t_start,
            max_time_s=max_time_f,
            reason=str(exc),
        )

    d0 = mj.MjData(m0)
    kid = mj.mj_name2id(m0, mj.mjtObj.mjOBJ_KEY, keyframe)
    if kid < 0:
        kid = mj.mj_name2id(m0, mj.mjtObj.mjOBJ_KEY, "stand")
    if kid >= 0:
        mj.mj_resetDataKeyframe(m0, d0, kid)
    mj.mj_forward(m0, d0)

    if not (np.all(np.isfinite(d0.qpos)) and np.all(np.isfinite(d0.qvel)) and np.all(np.isfinite(d0.xpos))):
        _export_unchanged_xml(src_xml, dst_xml)
        return _build_report_envelope(
            status="failed_non_finite_state",
            calibrated=False,
            root_body=None,
            before=None,
            after=None,
            source_sha256=src_sha_before,
            output_sha256=_sha256_file(dst_xml),
            elapsed_s=time.monotonic() - t_start,
            max_time_s=max_time_f,
            reason="Non-finite initial MuJoCo state detected",
        )

    kin0 = discover_arm_kinematics(m0, d0, deadline_monotonic=search_deadline)
    if time.monotonic() >= search_deadline:
        _export_unchanged_xml(src_xml, dst_xml)
        elapsed_now = time.monotonic() - t_start
        return _build_report_envelope(
            status="no_safe_calibration_found",
            calibrated=False,
            root_body=kin0.root_name if kin0 is not None else None,
            before=None,
            after=None,
            source_sha256=src_sha_before,
            output_sha256=_sha256_file(dst_xml),
            candidates_tested=0,
            elapsed_s=elapsed_now,
            max_time_s=max_time_f,
            budget_exhausted=True,
            reason=f"Wall-clock budget ({max_time_f:.1f}s) exhausted during kinematics discovery",
        )
    if kin0 is None:
        _export_unchanged_xml(src_xml, dst_xml)
        return _build_report_envelope(
            status="skipped_no_arm_found",
            calibrated=False,
            root_body=None,
            before=None,
            after=None,
            source_sha256=src_sha_before,
            output_sha256=_sha256_file(dst_xml),
            elapsed_s=time.monotonic() - t_start,
            max_time_s=max_time_f,
        )

    try:
        eff_max_shift_m = resolve_adaptive_max_shift_m(kin0, max_shift_m)
    except (TypeError, ValueError, OverflowError) as exc:
        _export_unchanged_xml(src_xml, dst_xml)
        return _build_report_envelope(
            status="failed_invalid_parameter",
            calibrated=False,
            root_body=kin0.root_name,
            before=None,
            after=None,
            source_sha256=src_sha_before,
            output_sha256=_sha256_file(dst_xml),
            elapsed_s=time.monotonic() - t_start,
            max_time_s=max_time_f,
            reason=str(exc),
        )

    try:
        targets = extract_target_points(m0, d0, kin0, vision_json=vision_json)
    except ValueError as exc:
        _export_unchanged_xml(src_xml, dst_xml)
        return _build_report_envelope(
            status="failed_non_finite_target",
            calibrated=False,
            root_body=kin0.root_name,
            before=None,
            after=None,
            source_sha256=src_sha_before,
            output_sha256=_sha256_file(dst_xml),
            eff_max_shift_m=eff_max_shift_m,
            elapsed_s=time.monotonic() - t_start,
            max_time_s=max_time_f,
            reason=str(exc),
        )

    if not targets:
        _export_unchanged_xml(src_xml, dst_xml)
        return _build_report_envelope(
            status="skipped_no_targets",
            calibrated=False,
            root_body=kin0.root_name,
            before=None,
            after=None,
            source_sha256=src_sha_before,
            output_sha256=_sha256_file(dst_xml),
            eff_max_shift_m=eff_max_shift_m,
            elapsed_s=time.monotonic() - t_start,
            max_time_s=max_time_f,
        )

    robot_bodies0 = _find_robot_subtree(m0, kin0.root_bid)
    base_r, base_z_lo, base_z_hi, local_corners0 = _compute_base_footprint(m0, d0, kin0)
    support0 = _find_support_surface(m0, d0, kin0, robot_bodies0, base_r, base_z_lo=base_z_lo)
    support_gids0 = set(support0["all_support_gids"]) if support0 is not None else set()
    cache0 = _build_geom_check_cache(m0, d0, kin0, robot_bodies0, support_gids0)

    before = measure_reachability(
        m0, d0, kin0, targets,
        reach_tol_mm=tol_f,
        check_pose_collisions=True,
        robot_bodies=robot_bodies0,
        support_gids=support_gids0,
        support_top_z=float(support0["top_z"]) if support0 is not None else None,
        cache=cache0,
        deadline_monotonic=search_deadline,
    )
    if before.get("budget_exhausted") or before.get("max_ik_err_mm") is None:
        _export_unchanged_xml(src_xml, dst_xml)
        return _build_report_envelope(
            status="no_safe_calibration_found",
            calibrated=False,
            root_body=kin0.root_name,
            before=before,
            after=before,
            source_sha256=src_sha_before,
            output_sha256=_sha256_file(dst_xml),
            eff_max_shift_m=eff_max_shift_m,
            candidates_tested=0,
            elapsed_s=time.monotonic() - t_start,
            max_time_s=max_time_f,
            budget_exhausted=bool(before.get("budget_exhausted")),
            reason=(
                f"Wall-clock budget ({max_time_f:.1f}s) exhausted during baseline reachability evaluation"
                if before.get("budget_exhausted")
                else "No targets evaluated during baseline reachability check"
            ),
        )
    if not math.isfinite(float(before["max_ik_err_mm"])):
        _export_unchanged_xml(src_xml, dst_xml)
        return _build_report_envelope(
            status="failed_non_finite_ik",
            calibrated=False,
            root_body=kin0.root_name,
            before=before,
            after=before,
            source_sha256=src_sha_before,
            output_sha256=_sha256_file(dst_xml),
            eff_max_shift_m=eff_max_shift_m,
            elapsed_s=time.monotonic() - t_start,
            max_time_s=max_time_f,
            reason="Non-finite IK residual on baseline scene",
        )

    # Safely skip free-base / humanoid models (e.g. Unitree G1) so standing balance is never disturbed
    if kin0.is_free_base:
        _export_unchanged_xml(src_xml, dst_xml)
        return _build_report_envelope(
            status="skipped_free_base_humanoid",
            calibrated=False,
            root_body=kin0.root_name,
            before=before,
            after=before,
            source_sha256=src_sha_before,
            output_sha256=_sha256_file(dst_xml),
            eff_max_shift_m=eff_max_shift_m,
            elapsed_s=time.monotonic() - t_start,
            max_time_s=max_time_f,
            reason="Free-base/humanoid robot safely skipped in Stage 2f reachability calibrator",
        )

    if before["all_reachable"]:
        _export_unchanged_xml(src_xml, dst_xml)
        return _build_report_envelope(
            status="already_reachable",
            calibrated=False,
            root_body=kin0.root_name,
            before=before,
            after=before,
            source_sha256=src_sha_before,
            output_sha256=_sha256_file(dst_xml),
            eff_max_shift_m=eff_max_shift_m,
            elapsed_s=time.monotonic() - t_start,
            max_time_s=max_time_f,
        )

    # Guarantee non-robotic subtree immutability before mutating XML
    pure_ok, pure_reason = _check_robot_subtree_purity(m0, d0, kin0)
    if not pure_ok:
        _export_unchanged_xml(src_xml, dst_xml)
        return _build_report_envelope(
            status="skipped_shared_body",
            calibrated=False,
            root_body=kin0.root_name,
            before=before,
            after=before,
            source_sha256=src_sha_before,
            output_sha256=_sha256_file(dst_xml),
            eff_max_shift_m=eff_max_shift_m,
            elapsed_s=time.monotonic() - t_start,
            max_time_s=max_time_f,
            reason=pure_reason,
        )

    # Reject unverified support (fixed base must rest on a verified static support surface)
    if support0 is None:
        _export_unchanged_xml(src_xml, dst_xml)
        return _build_report_envelope(
            status="no_safe_calibration_found",
            calibrated=False,
            root_body=kin0.root_name,
            before=before,
            after=before,
            source_sha256=src_sha_before,
            output_sha256=_sha256_file(dst_xml),
            eff_max_shift_m=eff_max_shift_m,
            candidates_tested=0,
            elapsed_s=time.monotonic() - t_start,
            max_time_s=max_time_f,
            reason="No verified static support surface found under robot base",
        )

    if time.monotonic() >= search_deadline:
        _export_unchanged_xml(src_xml, dst_xml)
        return _build_report_envelope(
            status="no_safe_calibration_found",
            calibrated=False,
            root_body=kin0.root_name,
            before=before,
            after=before,
            source_sha256=src_sha_before,
            output_sha256=_sha256_file(dst_xml),
            eff_max_shift_m=eff_max_shift_m,
            candidates_tested=0,
            elapsed_s=time.monotonic() - t_start,
            max_time_s=max_time_f,
            budget_exhausted=True,
            reason=f"Wall-clock budget ({max_time_f:.1f}s) exhausted before candidate search",
        )

    # Compute baseline obstacles, optional step-down static supports (for raised mount boards), and visual metrics
    step_down_supports0 = _find_step_down_supports(m0, d0, robot_bodies0, support0, base_r)
    obstacles0 = _collect_base_obstacles(
        m0, d0, kin0, robot_bodies0, support_gids0, base_r, base_z_lo, base_z_hi, local_corners0,
        deadline_monotonic=search_deadline,
    )
    if obstacles0 is None or time.monotonic() >= search_deadline:
        _export_unchanged_xml(src_xml, dst_xml)
        elapsed_obs = time.monotonic() - t_start
        return _build_report_envelope(
            status="no_safe_calibration_found",
            calibrated=False,
            root_body=kin0.root_name,
            before=before,
            after=before,
            source_sha256=src_sha_before,
            output_sha256=_sha256_file(dst_xml),
            eff_max_shift_m=eff_max_shift_m,
            candidates_tested=0,
            elapsed_s=elapsed_obs,
            max_time_s=max_time_f,
            budget_exhausted=True,
            reason=f"Wall-clock budget ({max_time_f:.1f}s) exhausted during obstacle collection",
        )
    base_vis = _probe_main_cam_visual(m0, d0, kin0, robot_bodies0)
    if time.monotonic() >= search_deadline:
        _export_unchanged_xml(src_xml, dst_xml)
        elapsed_vis = time.monotonic() - t_start
        return _build_report_envelope(
            status="no_safe_calibration_found",
            calibrated=False,
            root_body=kin0.root_name,
            before=before,
            after=before,
            source_sha256=src_sha_before,
            output_sha256=_sha256_file(dst_xml),
            eff_max_shift_m=eff_max_shift_m,
            candidates_tested=0,
            elapsed_s=elapsed_vis,
            max_time_s=max_time_f,
            budget_exhausted=True,
            reason=f"Wall-clock budget ({max_time_f:.1f}s) exhausted during baseline visual probe",
        )
    base_in_cam0 = bool(base_vis["base_in_fov"])

    tgt_pts = np.array([t["xyz"] for t in targets], dtype=np.float64)

    # Phase A: Fast in-memory connected-component BFS over full adaptive disk [0..eff_max_shift_m]
    now_a = time.monotonic()
    rem_a = max(0.0, search_deadline - now_a)
    phase_a_dl = min(search_deadline, max(phase_a_deadline, now_a + 0.45 * rem_a))
    xy_feasible = _generate_feasible_xy_candidates(
        m0, d0, kin0, tgt_pts, eff_max_shift_m, support0, obstacles0, local_corners0, base_in_cam0,
        base_z_lo=base_z_lo, step_down_supports=step_down_supports0,
        deadline_monotonic=phase_a_dl,
    )
    if not xy_feasible:
        timed_out_a = bool(time.monotonic() >= search_deadline)
        _export_unchanged_xml(src_xml, dst_xml)
        return _build_report_envelope(
            status="no_safe_calibration_found",
            calibrated=False,
            root_body=kin0.root_name,
            before=before,
            after=before,
            source_sha256=src_sha_before,
            output_sha256=_sha256_file(dst_xml),
            eff_max_shift_m=eff_max_shift_m,
            candidates_tested=0,
            elapsed_s=time.monotonic() - t_start,
            max_time_s=max_time_f,
            budget_exhausted=timed_out_a,
            reason=(
                f"Wall-clock budget ({max_time_f:.1f}s) exhausted during Phase A XY search"
                if timed_out_a
                else "No support-safe, collision-free, FOV-valid XY candidates within shift cap"
            ),
        )

    # Build spatially diversified XY shortlist (min 25mm separation prevents clumping on dense BFS grids)
    xy_by_reach = sorted(xy_feasible, key=lambda x: (round(x[0], 3), x[1]))
    xy_near = sorted([x for x in xy_feasible if x[0] <= 0.04], key=lambda x: (x[1], x[0]))
    shortlist_xy: list[tuple[float, float, float, float, float, float]] = []
    chosen_xy: list[tuple[float, float]] = []
    for pool, limit, min_sep in ((xy_near, 14, 0.025), (xy_by_reach, 22, 0.025)):
        cnt = 0
        for rec in pool:
            rx, ry = float(rec[2]), float(rec[3])
            if any(math.hypot(rx - cx, ry - cy) < min_sep for cx, cy in chosen_xy):
                continue
            chosen_xy.append((rx, ry))
            shortlist_xy.append(rec)
            cnt += 1
            if cnt >= limit:
                break
    # Always include the single best minimax reach point even if near an already-chosen minimum-shift point
    if xy_by_reach:
        top0 = xy_by_reach[0]
        if all(math.hypot(float(top0[2]) - cx, float(top0[3]) - cy) > 1e-4 for cx, cy in chosen_xy):
            shortlist_xy.insert(0, top0)

    # Evaluate exact in-memory inverse-transform DLS IK on shortlisted (dx, dy, dz, dyaw) tuples.
    # Guard EVERY target that was kinematically reachable before calibration (even if baseline had
    # a housing-fixture overlap), plus enforce collision-free preservation for previously cf-reachable targets.
    prev_kin_reachable_indices = tuple(
        i for i, t in enumerate(before["per_target"])
        if math.isfinite(float(t["ik_err_mm"])) and float(t["ik_err_mm"]) <= tol_f
    )
    prev_cf_reachable_indices = tuple(
        i for i, t in enumerate(before["per_target"]) if bool(t.get("reachable", False))
    )
    # In Phase B, test previously-unreachable targets FIRST so doomed candidates abort early without
    # wasting collision-checked IK restarts on remaining targets (accepted candidates still test all targets).
    phase_b_target_order = [
        i for i, t in enumerate(before["per_target"]) if not bool(t.get("reachable", False))
    ] + [
        i for i, t in enumerate(before["per_target"]) if bool(t.get("reachable", False))
    ]
    before_max_ik_mm = float(before["max_ik_err_mm"])
    require_all_in_phase_b = bool(before_max_ik_mm < 20.0)
    partial_abort_mm = None if require_all_in_phase_b else (before_max_ik_mm - 20.0)

    ik_scored: list[tuple[tuple[int, float, float], float, float, float, float, float]] = []
    abort_mm = max(tol_f, before_max_ik_mm - 15.0)
    comfort_tol_mm = min(12.5, 0.6 * tol_f)
    phase_a_exhausted = False
    for _, snorm, dx, dy, _dz_hint, align_deg in shortlist_xy:
        if time.monotonic() >= phase_a_dl:
            phase_a_exhausted = True
            break
        yaws = _dedup_yaws([0.0, align_deg, align_deg + 35.0, align_deg - 35.0, 90.0, -90.0, 180.0])
        for dyaw_deg in yaws:
            if time.monotonic() >= phase_a_dl:
                phase_a_exhausted = True
                break
            if snorm < 1e-6 and abs(dyaw_deg) < 1e-3:
                continue
            # Full rotated footprint containment + tight underside contact separation check under candidate yaw
            sup_y, dz = _resolve_support_for_pose(
                support0, step_down_supports0, kin0.base_pos, dx, dy, math.radians(dyaw_deg), local_corners0, base_z_lo,
            )
            if sup_y is None:
                continue
            est_ik_mm = _eval_inverse_transform_ik(
                m0, d0, kin0, tgt_pts, dx, dy, dyaw_deg,
                dz=dz,
                abort_above_mm=abort_mm,
                must_reach_indices=prev_kin_reachable_indices,
                reach_tol_mm=tol_f,
                deadline_monotonic=phase_a_dl,
            )
            if not math.isfinite(est_ik_mm):
                continue
            is_comfort = bool(est_ik_mm <= comfort_tol_mm)
            is_reach = bool(est_ik_mm <= tol_f)
            if (not is_reach) and (est_ik_mm > before_max_ik_mm - 15.0):
                continue
            prio = snorm + 0.04 * abs(math.radians(dyaw_deg))
            # Rank: Tier 0 comfortable interior reach (<=12.5mm, min shift), Tier 1 marginal reach (<=tol), Tier 2 min IK err
            if is_comfort:
                rank_key = (0, prio, est_ik_mm)
            elif is_reach:
                rank_key = (1, prio, est_ik_mm)
            else:
                rank_key = (2, round(est_ik_mm, 1), prio)
            ik_scored.append((rank_key, dx, dy, dz, dyaw_deg, est_ik_mm))
        if phase_a_exhausted:
            break
    ik_scored.sort(key=lambda x: x[0])

    # Phase B: Full MuJoCo XML reload + collision-checked IK + strict <=2.0mm t=0 + static geom dist + visual + 2.0s settle
    best_cand: dict[str, Any] | None = None
    budget_exhausted = bool(time.monotonic() >= search_deadline)
    tested = 0
    tmp_xml: Path | None = None
    try:
        if ik_scored and not budget_exhausted:
            with tempfile.NamedTemporaryFile(prefix=".rf_reach_cand_", suffix=".xml", dir=src_xml.parent, delete=False) as tf:
                tmp_xml = Path(tf.name)
            max_full_verify = 16
            for rank_key, dx, dy, dz, dyaw_deg, est_ik_mm in ik_scored:
                if time.monotonic() >= search_deadline:
                    budget_exhausted = True
                    break
                if tested >= max_full_verify:
                    break
                if (
                    best_cand is not None
                    and rank_key[0] == 2
                    and est_ik_mm >= float(best_cand["after"]["max_ik_err_mm"]) - 3.0
                ):
                    break
                tested += 1
                try:
                    _apply_root_pose_delta_xml(
                        src_xml, tmp_xml, kin0.root_name, dx, dy, math.radians(dyaw_deg),
                        kin0.is_free_base, m0, d0, kin0.root_bid,
                        dz=dz,
                        enforce_max_znear_m=MAX_ZNEAR_M,
                    )
                except ValueError as exc:
                    _export_unchanged_xml(src_xml, dst_xml)
                    return _build_report_envelope(
                        status="skipped_shared_frame",
                        calibrated=False,
                        root_body=kin0.root_name,
                        before=before,
                        after=before,
                        source_sha256=src_sha_before,
                        output_sha256=_sha256_file(dst_xml),
                        eff_max_shift_m=eff_max_shift_m,
                        elapsed_s=time.monotonic() - t_start,
                        max_time_s=max_time_f,
                        reason=str(exc),
                    )

                mc = mj.MjModel.from_xml_path(str(tmp_xml))
                dc = mj.MjData(mc)
                kc = mj.mj_name2id(mc, mj.mjtObj.mjOBJ_KEY, keyframe)
                if kc < 0:
                    kc = mj.mj_name2id(mc, mj.mjtObj.mjOBJ_KEY, "stand")
                if kc >= 0:
                    mj.mj_resetDataKeyframe(mc, dc, kc)
                mj.mj_forward(mc, dc)
                if not (np.all(np.isfinite(dc.qpos)) and np.all(np.isfinite(dc.qvel)) and np.all(np.isfinite(dc.xpos))):
                    continue

                kinc = _rebind_arm_kinematics(mc, dc, kin0, m0)
                if kinc is None:
                    continue

                # Re-verify complete transformed base footprint containment + tight underside contact gap on reloaded MuJoCo model
                robot_bodiesc = _find_robot_subtree(mc, kinc.root_bid)
                br_c, bz_lo_c, _, corners_c = _compute_base_footprint(mc, dc, kinc)
                sup_c = _find_support_surface(mc, dc, kinc, robot_bodiesc, br_c, base_z_lo=bz_lo_c)
                if not _is_footprint_supported(
                    sup_c, kinc.base_pos, 0.0, 0.0, 0.0, corners_c, base_z_lo=bz_lo_c, dz=0.0,
                ):
                    continue
                sup_gids_c = set(sup_c["all_support_gids"])
                cache_c = _build_geom_check_cache(mc, dc, kinc, robot_bodiesc, sup_gids_c)

                # Strict absolute unrounded t=0 contact + static-housing/support/self-collision mj_geomDistance gate
                t0_c = _measure_t0_contacts(
                    mc, dc, kinc, robot_bodiesc, sup_gids_c,
                    cache=cache_c, deadline_monotonic=search_deadline,
                )
                if t0_c.get("timed_out"):
                    budget_exhausted = True
                    break
                if t0_c["_raw_max_robot_non_support_pen_mm"] > MAX_ROBOT_NON_SUPPORT_PEN_MM:
                    continue
                if t0_c["_raw_max_robot_pen_mm"] > MAX_INIT_PEN_MM:
                    continue
                if t0_c["_raw_max_total_pen_mm"] > MAX_INIT_PEN_MM:
                    continue

                if time.monotonic() >= search_deadline:
                    budget_exhausted = True
                    break

                # Collision-checked static IK verification across all targets & hover waypoints
                after = measure_reachability(
                    mc, dc, kinc, targets,
                    reach_tol_mm=tol_f,
                    check_pose_collisions=True,
                    robot_bodies=robot_bodiesc,
                    support_gids=sup_gids_c,
                    support_top_z=float(sup_c["top_z"]),
                    cache=cache_c,
                    deadline_monotonic=search_deadline,
                    require_all_reachable=require_all_in_phase_b,
                    must_reach_indices=prev_cf_reachable_indices,
                    must_kin_reach_indices=prev_kin_reachable_indices,
                    abort_if_partial_worse_than_mm=partial_abort_mm,
                    target_order=phase_b_target_order,
                )
                if after.get("budget_exhausted"):
                    budget_exhausted = True
                    break
                if after.get("aborted_early") or (after.get("max_ik_err_mm") is None):
                    continue
                if not math.isfinite(float(after["max_ik_err_mm"])):
                    continue
                # Never regress any target that was already kinematically or collision-free reachable before calibration
                if any(
                    (not math.isfinite(float(after["per_target"][i]["ik_err_mm"])))
                    or float(after["per_target"][i]["ik_err_mm"]) > tol_f
                    for i in prev_kin_reachable_indices
                ):
                    continue
                if any(not after["per_target"][i]["reachable"] for i in prev_cf_reachable_indices):
                    continue
                if (not after["all_reachable"]) and (after["max_ik_err_mm"] > before_max_ik_mm - 20.0):
                    continue

                if time.monotonic() >= search_deadline:
                    budget_exhausted = True
                    break

                # Strict znear <= 0.045m & mandatory main_cam visual framing preservation gate
                cand_vis = _probe_main_cam_visual(mc, dc, kinc, robot_bodiesc)
                vis_ok, vis_reason = _check_visual_preservation(base_vis, cand_vis, require_render_check=True)
                if not vis_ok:
                    continue

                if time.monotonic() >= search_deadline:
                    budget_exhausted = True
                    break

                # Independent 2.0s native-gravity settle verification (reusing compiled mc & honoring wall-clock deadline)
                settle = run_settle_check(
                    tmp_xml, keyframe=keyframe, settle_seconds=settle_f,
                    model=mc, deadline_monotonic=search_deadline,
                )
                if settle.get("timed_out") or time.monotonic() >= search_deadline:
                    budget_exhausted = True
                    break
                if not settle["ok"]:
                    continue

                cand_rec = {
                    "dx_exact": dx,
                    "dy_exact": dy,
                    "dz_exact": dz,
                    "dyaw_deg_exact": dyaw_deg,
                    "after": after,
                    "settle_check": settle,
                    "t0_contacts": _strip_raw_keys(t0_c),
                    "visual_check": {
                        "ok": True,
                        "reason": vis_reason,
                        "znear_before_m": base_vis["znear_m"],
                        "znear_after_m": cand_vis["znear_m"],
                        "min_robot_geom_surface_depth_m": cand_vis["min_robot_geom_surface_depth_m"],
                        "mean_luma_before": base_vis["mean_luma"],
                        "mean_luma_after": cand_vis["mean_luma"],
                        "dark_frac_before": base_vis["dark_frac"],
                        "dark_frac_after": cand_vis["dark_frac"],
                        "arm_pixel_frac_before": base_vis["arm_pixel_frac"],
                        "arm_pixel_frac_after": cand_vis["arm_pixel_frac"],
                        "render_checked": bool(base_vis["render_checked"] and cand_vis["render_checked"]),
                        "gl_backend": cand_vis["gl_backend"],
                        "mujoco_version": cand_vis["mujoco_version"],
                    },
                    "base_in_main_cam": bool(cand_vis["base_in_fov"]),
                }
                if after["all_reachable"] and after["max_ik_err_mm"] <= comfort_tol_mm:
                    best_cand = cand_rec
                    break  # Phase A already ordered Tier-0 comfortable-reach candidates by minimum perturbation!
                if best_cand is None or (
                    (after["all_reachable"] and not best_cand["after"]["all_reachable"])
                    or (
                        after["all_reachable"] == best_cand["after"]["all_reachable"]
                        and after["max_ik_err_mm"] < best_cand["after"]["max_ik_err_mm"]
                    )
                ):
                    best_cand = cand_rec

        if best_cand is None:
            _export_unchanged_xml(src_xml, dst_xml)
            elapsed_final = time.monotonic() - t_start
            budget_final = bool(budget_exhausted or elapsed_final >= max_time_f)
            return _build_report_envelope(
                status="no_safe_calibration_found",
                calibrated=False,
                root_body=kin0.root_name,
                before=before,
                after=before,
                source_sha256=src_sha_before,
                output_sha256=_sha256_file(dst_xml),
                eff_max_shift_m=eff_max_shift_m,
                candidates_tested=tested,
                elapsed_s=elapsed_final,
                max_time_s=max_time_f,
                budget_exhausted=budget_final,
                reason=(
                    f"Wall-clock budget ({max_time_f:.1f}s) exhausted after testing {tested} candidates"
                    if budget_final
                    else None
                ),
            )

        # Write final winning calibrated XML using exact unrounded validated delta & verify reloadability
        _apply_root_pose_delta_xml(
            src_xml, dst_xml, kin0.root_name,
            best_cand["dx_exact"], best_cand["dy_exact"], math.radians(best_cand["dyaw_deg_exact"]),
            kin0.is_free_base, m0, d0, kin0.root_bid,
            dz=best_cand["dz_exact"],
            enforce_max_znear_m=MAX_ZNEAR_M,
        )
        mj.MjModel.from_xml_path(str(dst_xml))
        elapsed_final = time.monotonic() - t_start
        budget_final = bool(budget_exhausted or elapsed_final >= max_time_f)
        return _build_report_envelope(
            status="calibrated_reachable" if best_cand["after"]["all_reachable"] else "calibrated_improved",
            calibrated=True,
            root_body=kin0.root_name,
            before=before,
            after=best_cand["after"],
            source_sha256=src_sha_before,
            output_sha256=_sha256_file(dst_xml),
            dx_m=best_cand["dx_exact"],
            dy_m=best_cand["dy_exact"],
            dz_m=best_cand["dz_exact"],
            dyaw_deg=best_cand["dyaw_deg_exact"],
            base_in_main_cam=best_cand["base_in_main_cam"],
            eff_max_shift_m=eff_max_shift_m,
            settle_check=best_cand["settle_check"],
            t0_contacts=best_cand["t0_contacts"],
            visual_check=best_cand["visual_check"],
            candidates_tested=tested,
            elapsed_s=elapsed_final,
            max_time_s=max_time_f,
            budget_exhausted=budget_final,
        )
    finally:
        if tmp_xml is not None:
            tmp_xml.unlink(missing_ok=True)


def main() -> int:
    ap = argparse.ArgumentParser(description="Stage 1 <-> Stage 5 generic MuJoCo reachability calibrator.")
    ap.add_argument("scene_xml", type=Path)
    ap.add_argument("out_xml", type=Path)
    ap.add_argument("--vision-json", type=Path, default=None)
    ap.add_argument("--keyframe", default="arm_home")
    ap.add_argument("--reach-tol-mm", type=float, default=25.0)
    ap.add_argument("--max-shift-m", type=float, default=None, help="Override adaptive shift cap (default: 0.26m compact / 0.22m standard).")
    ap.add_argument("--settle-seconds", type=float, default=2.0)
    ap.add_argument(
        "--max-time-s", type=float, default=DEFAULT_MAX_TIME_S,
        help="Cooperative wall-clock budget in seconds across search/IK/collision/settle loops (default: 90.0).",
    )
    ap.add_argument("--report-json", type=Path, default=None)
    args = ap.parse_args()

    rep = calibrate_scene_reachability(
        args.scene_xml,
        args.out_xml,
        vision_json=args.vision_json,
        keyframe=args.keyframe,
        reach_tol_mm=args.reach_tol_mm,
        max_shift_m=args.max_shift_m,
        settle_seconds=args.settle_seconds,
        max_time_s=args.max_time_s,
    )
    if args.report_json is not None:
        args.report_json.parent.mkdir(parents=True, exist_ok=True)
        args.report_json.write_text(json.dumps(rep, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    else:
        print(json.dumps(rep, indent=2, ensure_ascii=False))
    ok_statuses = ("already_reachable", "calibrated_reachable", "calibrated_improved", "skipped_free_base_humanoid")
    return 0 if rep.get("status") in ok_statuses else 1


if __name__ == "__main__":
    raise SystemExit(main())
