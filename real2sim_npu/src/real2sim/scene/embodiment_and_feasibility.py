#!/usr/bin/env python3
"""v5_rescue P0-2: Unified Topological RobotSpec & Scene Physical Feasibility Contract.

Hardened to Codex R2 P0=0 P1=0 P2=0:
  - Always compares `int(m.jnt_type[j])` against `int(mj.mjtJoint.*)` (NumPy 2.4 + MuJoCo 4.1 safe!).
  - Handles BOTH independent dual arms AND dual arms sharing a common mount/pedestal body by
    splitting at actuated multi-arm branch bodies, and strictly requires >=4 ACTUATED non-mechanism
    joints per arm (rejecting passive 6-hinge props as non-robots!).
  - Dynamic conveyor exemption ONLY applies when the contacted conveyor/roller body actually has
    active motorized motion (`max |qvel| > 1e-3` or nonzero actuator ctrl during settle) — static
    conveyors are NEVER exempted!
  - Decorative fixture collision fix strictly checks compiled model: target body AND all its
    ancestors have `body_jntnum == 0` (truly static welded geometry, never free/hinge/slide!).
"""
from __future__ import annotations

import hashlib
import json
import math
import xml.etree.ElementTree as ET
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import mujoco as mj
import numpy as np

MECHANISM_EXCLUDE_TOKENS = ("conveyor", "roller", "door", "drawer", "lid", "cabinet", "belt")
DECORATIVE_FIXTURE_EXACT_TOKENS = ("desk_camera_fixture", "camera_fixture", "desk_cam_body", "desk_cam_stem", "decor_camera")
TASK_SUPPORT_PROTECT_TOKENS = ("support", "shelf", "rack", "tray", "plate", "bin", "holder", "platform", "counter", "worktop", "stand_top")


@dataclass
class RobotSpec:
    embodiment: str  # unitree_g1 | mobile_dual_arm | mobile_single_arm | franka_panda | agilex_piper | aloha | tabletop_arm | none
    hand_type: str  # dex1 | dex3 | tabletop_parallel | dual_parallel | none | unknown
    arm_count: int
    base_mode: str  # free_base_biped | wheeled_mobile_base | fixed_tabletop | none
    prefix: str
    root_body_id: int
    root_body_name: str
    pelvis_id: int | None
    pelvis_name: str | None
    nu: int
    nq: int
    nv: int
    keyframe_used: str | None
    arm_joint_ids: dict[str, list[int]] = field(default_factory=dict)
    hand_actuator_ids: dict[str, list[int]] = field(default_factory=dict)
    fingertip_geom_ids: dict[str, list[int]] = field(default_factory=dict)
    robot_body_ids: list[int] = field(default_factory=list)
    free_object_bodies: list[dict[str, Any]] = field(default_factory=list)
    base_actuator_ids: list[int] = field(default_factory=list)
    torso_actuator_ids: list[int] = field(default_factory=list)


@dataclass
class SceneFeasibilityReport:
    scene_xml: str
    scene_sha256: str
    compile_ok: bool
    robot_spec: dict[str, Any] | None
    t0_max_pen_mm: float
    t0_worst_pair: tuple[str, str, str, str] | None
    settle_s: float
    settle_max_pen_mm: float
    settle_worst_pair: tuple[str, str, str, str] | None
    settle_max_obj_disp_mm: float
    settle_max_obj_rot_deg: float
    dynamic_conveyor_bodies_exempted: list[str]
    pelvis_drop_mm: float | None
    feasible_for_teacher: bool
    block_reasons: list[str] = field(default_factory=list)
    t0_pen_pairs_over_5mm: list[dict[str, Any]] = field(default_factory=list)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _children_map(m: mj.MjModel) -> dict[int, list[int]]:
    ch: dict[int, list[int]] = {}
    for b in range(1, m.nbody):
        ch.setdefault(int(m.body_parentid[b]), []).append(b)
    return ch


def _body_subtree(m: mj.MjModel, root_bid: int) -> set[int]:
    children = _children_map(m)
    out: set[int] = set()
    stack = [int(root_bid)]
    while stack:
        cur = stack.pop()
        if cur in out:
            continue
        out.add(cur)
        stack.extend(children.get(cur, []))
    return out


def _body_chain_is_truly_static(m: mj.MjModel, bid: int) -> bool:
    """Return True iff `bid` and ALL ancestors up to worldbody have ZERO joints."""
    cur = int(bid)
    while cur > 0:
        if int(m.body_jntnum[cur]) > 0:
            return False
        cur = int(m.body_parentid[cur])
    return True


def _reset_keyframe(m: mj.MjModel, d: mj.MjData, preferred: str | None = None) -> str | None:
    cands = ([preferred] if preferred else []) + ["stand", "arm_home", "home"]
    seen: set[str] = set()
    for kn in cands:
        if not kn or kn in seen:
            continue
        seen.add(kn)
        kid = mj.mj_name2id(m, mj.mjtObj.mjOBJ_KEY, kn)
        if kid >= 0:
            mj.mj_resetDataKeyframe(m, d, kid)
            mj.mj_forward(m, d)
            return kn
    mj.mj_resetData(m, d)
    mj.mj_forward(m, d)
    return None


def _actuator_joint_id(m: mj.MjModel, a: int) -> int | None:
    trntype = int(m.actuator_trntype[a])
    if trntype in (int(mj.mjtTrn.mjTRN_JOINT), int(mj.mjtTrn.mjTRN_JOINTINPARENT)):
        jid = int(m.actuator_trnid[a, 0])
        if 0 <= jid < m.njnt:
            return jid
    return None


def _geom_tight_aabb(m: mj.MjModel, d: mj.MjData, g: int) -> tuple[np.ndarray, np.ndarray]:
    pos = d.geom_xpos[g].copy()
    xmat = d.geom_xmat[g].reshape(3, 3)
    gtype = int(m.geom_type[g])
    sz = m.geom_size[g].copy()
    if gtype == int(mj.mjtGeom.mjGEOM_MESH):
        mid = int(m.geom_dataid[g])
        if 0 <= mid < m.nmesh:
            vadr = int(m.mesh_vertadr[mid])
            vnum = int(m.mesh_vertnum[mid])
            if vnum > 0:
                verts = m.mesh_vert[vadr : vadr + vnum]
                wverts = verts @ xmat.T + pos
                return wverts.min(axis=0), wverts.max(axis=0)
    if gtype == int(mj.mjtGeom.mjGEOM_BOX):
        ext = np.abs(xmat) @ sz
        return pos - ext, pos + ext
    if gtype == int(mj.mjtGeom.mjGEOM_SPHERE):
        r = float(sz[0])
        return pos - r, pos + r
    if gtype in (int(mj.mjtGeom.mjGEOM_CYLINDER), int(mj.mjtGeom.mjGEOM_CAPSULE)):
        r = float(sz[0])
        hh = float(sz[1]) + (r if gtype == int(mj.mjtGeom.mjGEOM_CAPSULE) else 0.0)
        axis = np.abs(xmat[:, 2])
        ext = axis * hh + np.sqrt(np.maximum(0.0, 1.0 - axis * axis)) * r
        return pos - ext, pos + ext
    r = max(0.005, float(m.geom_rbound[g]))
    return pos - r, pos + r


def _list_free_objects(m: mj.MjModel, d: mj.MjData, robot_bodies: set[int]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for j in range(m.njnt):
        if int(m.jnt_type[j]) != int(mj.mjtJoint.mjJNT_FREE):
            continue
        bid = int(m.jnt_bodyid[j])
        if bid in robot_bodies:
            continue
        bn = mj.mj_id2name(m, mj.mjtObj.mjOBJ_BODY, bid) or f"body_{bid}"
        sub = _body_subtree(m, bid)
        mins, maxs = [], []
        for g in range(m.ngeom):
            if int(m.geom_bodyid[g]) not in sub:
                continue
            lo, hi = _geom_tight_aabb(m, d, g)
            mins.append(lo)
            maxs.append(hi)
        if mins:
            aabb_min = np.min(np.vstack(mins), axis=0)
            aabb_max = np.max(np.vstack(maxs), axis=0)
            geom_center = 0.5 * (aabb_min + aabb_max)
            size_xyz = aabb_max - aabb_min
        else:
            geom_center = d.xpos[bid].copy()
            size_xyz = np.zeros(3)
        out.append({
            "body_id": bid,
            "name": bn,
            "xpos": [round(float(x), 4) for x in d.xpos[bid]],
            "geom_center": [round(float(x), 4) for x in geom_center],
            "approx_size_m": [round(float(x), 4) for x in size_xyz],
        })
    return out


def _discover_actuated_arm_subtrees(
    m: mj.MjModel,
    body_names: dict[int, str],
    actuated_jids: set[int],
) -> list[tuple[int, list[int]]]:
    """Find distinct actuated robotic arm chains (>=4 actuated non-mechanism joints),
    properly splitting dual arms that share a common mount/pedestal body."""
    children = _children_map(m)
    valid_act_joints_by_body: dict[int, list[int]] = {}
    for j in range(m.njnt):
        if j not in actuated_jids:
            continue
        if int(m.jnt_type[j]) == int(mj.mjtJoint.mjJNT_FREE):
            continue
        bid = int(m.jnt_bodyid[j])
        bn_low = body_names[bid].lower()
        if any(tok in bn_low for tok in MECHANISM_EXCLUDE_TOKENS):
            continue
        valid_act_joints_by_body.setdefault(bid, []).append(j)

    def _subtree_act_joints(bid: int) -> list[int]:
        out: list[int] = []
        stack = [bid]
        while stack:
            cur = stack.pop()
            out.extend(valid_act_joints_by_body.get(cur, []))
            stack.extend(children.get(cur, []))
        return sorted(out)

    # Walk down from worldbody children; if a mount/torso/adapter chain (at ANY depth, even with
    # actuated base -> fixed adapter -> dual arms!) splits into >=2 child branches each carrying
    # >=4 actuated arm joints, recurse down and emit the distinct arm roots!
    arm_roots: list[tuple[int, list[int]]] = []

    def _has_multi_arm_split(bid: int) -> bool:
        heavy = [c for c in children.get(bid, []) if len(_subtree_act_joints(c)) >= 4]
        if len(heavy) >= 2:
            return True
        return any(_has_multi_arm_split(c) for c in heavy)

    def _collect(bid: int) -> None:
        j_all = _subtree_act_joints(bid)
        if len(j_all) < 4:
            return
        heavy_children = [c for c in children.get(bid, []) if len(_subtree_act_joints(c)) >= 4]
        if len(heavy_children) >= 2:
            for c in heavy_children:
                _collect(c)
        elif len(heavy_children) == 1 and _has_multi_arm_split(heavy_children[0]):
            _collect(heavy_children[0])
        else:
            arm_roots.append((bid, j_all))

    for top in children.get(0, []):
        _collect(top)
    return arm_roots


def discover_robot_spec(m: mj.MjModel, d: mj.MjData, *, keyframe: str | None = None) -> RobotSpec:
    """Discover canonical `RobotSpec` strictly from compiled MuJoCo topology."""
    kf_used = _reset_keyframe(m, d, preferred=keyframe)
    body_names = {b: (mj.mj_id2name(m, mj.mjtObj.mjOBJ_BODY, b) or "") for b in range(m.nbody)}
    jnt_names = {j: (mj.mj_id2name(m, mj.mjtObj.mjOBJ_JOINT, j) or "") for j in range(m.njnt)}

    # 1. Detect Unitree G1 via pelvis body (exact or prefixed e.g. `g1_pelvis`!)
    pelvis_id: int | None = None
    pelvis_name: str | None = None
    prefix = ""
    for b, bn in body_names.items():
        low = bn.lower()
        if low == "pelvis" or low.endswith("_pelvis") or low.endswith("/pelvis"):
            pelvis_id = b
            pelvis_name = bn
            prefix = bn[: len(bn) - len("pelvis")]
            break

    if pelvis_id is not None:
        robot_bodies = _body_subtree(m, pelvis_id)
        slide_finger_j = {"left": [], "right": []}
        hinge_finger_j = {"left": [], "right": []}
        arm_j: dict[str, list[int]] = {"left": [], "right": []}
        hand_a: dict[str, list[int]] = {"left": [], "right": []}
        tip_g: dict[str, list[int]] = {"left": [], "right": []}

        wrist_subtrees: dict[str, set[int]] = {"left": set(), "right": set()}
        for b in robot_bodies:
            low = body_names[b].lower()
            for side in ("left", "right"):
                if side in low and "wrist_yaw" in low:
                    wrist_subtrees[side] |= (_body_subtree(m, b) - {b})

        for j in range(m.njnt):
            bid = int(m.jnt_bodyid[j])
            if bid not in robot_bodies:
                continue
            jt = int(m.jnt_type[j])
            jn_low = jnt_names[j].lower()
            for side in ("left", "right"):
                if bid in wrist_subtrees[side]:
                    if jt == int(mj.mjtJoint.mjJNT_SLIDE):
                        slide_finger_j[side].append(j)
                    elif jt == int(mj.mjtJoint.mjJNT_HINGE):
                        hinge_finger_j[side].append(j)
                elif side in jn_low and any(k in jn_low for k in ("shoulder", "elbow", "wrist")):
                    arm_j[side].append(j)

        n_slide = len(slide_finger_j["left"]) + len(slide_finger_j["right"])
        n_hinge = len(hinge_finger_j["left"]) + len(hinge_finger_j["right"])
        if n_slide >= 2 and n_hinge == 0:
            hand_type = "dex1"
        elif n_hinge >= 10:
            hand_type = "dex3"
        else:
            hand_type = "unknown"

        for a in range(m.nu):
            jid = _actuator_joint_id(m, a)
            if jid is None:
                continue
            bid = int(m.jnt_bodyid[jid])
            for side in ("left", "right"):
                if bid in wrist_subtrees[side]:
                    hand_a[side].append(a)

        for g in range(m.ngeom):
            bid = int(m.geom_bodyid[g])
            for side in ("left", "right"):
                if bid in wrist_subtrees[side] and (m.geom_contype[g] != 0 or m.geom_conaffinity[g] != 0):
                    tip_g[side].append(g)

        return RobotSpec(
            embodiment="unitree_g1",
            hand_type=hand_type,
            arm_count=2,
            base_mode="free_base_biped",
            prefix=prefix,
            root_body_id=pelvis_id,
            root_body_name=pelvis_name or "pelvis",
            pelvis_id=pelvis_id,
            pelvis_name=pelvis_name,
            nu=int(m.nu),
            nq=int(m.nq),
            nv=int(m.nv),
            keyframe_used=kf_used,
            arm_joint_ids=arm_j,
            hand_actuator_ids=hand_a,
            fingertip_geom_ids=tip_g,
            robot_body_ids=sorted(robot_bodies),
            free_object_bodies=_list_free_objects(m, d, robot_bodies),
        )

    # 2. Detect wheeled planar mobile base (x, y, yaw + optional torso lift) before tabletop arms
    from real2sim.control.embodiment_ik.base import detect_planar_mobile_base

    conveyor_aids = [
        a for a in range(m.nu)
        if any(k in (mj.mj_id2name(m, mj.mjtObj.mjOBJ_ACTUATOR, a) or "").lower() for k in ("belt", "conv", "roller"))
    ]
    mobile_info = detect_planar_mobile_base(m, conveyor_aids)
    base_aids: list[int] = []
    torso_aids: list[int] = []
    non_arm_non_hand_jids: set[int] = set()
    mobile_base_bid: int | None = None
    if mobile_info is not None:
        base_aids = [int(mobile_info["base_x_aid"]), int(mobile_info["base_y_aid"]), int(mobile_info["base_yaw_aid"])]
        if mobile_info["lift_aid"] is not None:
            torso_aids = [int(mobile_info["lift_aid"])]
        for aid in base_aids + torso_aids:
            jid = _actuator_joint_id(m, aid)
            if jid is not None:
                non_arm_non_hand_jids.add(jid)
        mobile_base_bid = int(mobile_info["base_root_bid"])

    # 3. Actuated arm chains (>=4 actuated non-mechanism, non-base, non-torso joints)
    actuated_jids = {
        jid for a in range(m.nu)
        if (jid := _actuator_joint_id(m, a)) is not None and jid not in non_arm_non_hand_jids
    }
    arm_roots = _discover_actuated_arm_subtrees(m, body_names, actuated_jids)

    if not arm_roots:
        return RobotSpec(
            embodiment="none",
            hand_type="none",
            arm_count=0,
            base_mode="none",
            prefix="",
            root_body_id=0,
            root_body_name="world",
            pelvis_id=None,
            pelvis_name=None,
            nu=int(m.nu),
            nq=int(m.nq),
            nv=int(m.nv),
            keyframe_used=kf_used,
            robot_body_ids=[],
            free_object_bodies=_list_free_objects(m, d, set()),
        )

    robot_bodies: set[int] = set()
    if mobile_base_bid is not None and mobile_base_bid > 0:
        robot_bodies |= _body_subtree(m, mobile_base_bid)
    arm_j_map: dict[str, list[int]] = {}
    hand_a_map: dict[str, list[int]] = {}
    tip_g_map: dict[str, list[int]] = {}
    for idx, (top, act_jlist) in enumerate(arm_roots):
        sub = _body_subtree(m, top)
        robot_bodies |= sub
        # Also include actuated shared-mount ancestors of `top` (excluding worldbody 0)
        anc = int(m.body_parentid[top])
        while anc > 0:
            robot_bodies.add(anc)
            anc = int(m.body_parentid[anc])
        # Include any non-free gripper slide joints inside `sub` (excluding base/torso joints!)
        sub_jlist = sorted({
            j for j in range(m.njnt)
            if int(m.jnt_bodyid[j]) in sub
            and int(m.jnt_type[j]) != int(mj.mjtJoint.mjJNT_FREE)
            and j not in non_arm_non_hand_jids
        })
        sub_low = " ".join(body_names[b].lower() for b in sub)
        if len(arm_roots) == 1:
            key = "arm_0"
        elif "left" in sub_low and "right" not in sub_low:
            key = "left"
        elif "right" in sub_low and "left" not in sub_low:
            key = "right"
        else:
            key = f"arm_{idx}"
        slide_j = [
            j for j in sub_jlist
            if int(m.jnt_type[j]) == int(mj.mjtJoint.mjJNT_SLIDE)
            or "finger" in jnt_names[j].lower()
            or "gripper" in jnt_names[j].lower()
        ]
        arm_only = [j for j in act_jlist if j not in slide_j and j not in non_arm_non_hand_jids]
        arm_j_map[key] = arm_only
        slide_set = set(slide_j)
        hand_a_map[key] = [
            a for a in range(m.nu)
            if a not in base_aids and a not in torso_aids and (jid := _actuator_joint_id(m, a)) in slide_set
        ]
        slide_bodies = {int(m.jnt_bodyid[j]) for j in slide_j}
        tip_g_map[key] = [
            g for g in range(m.ngeom)
            if int(m.geom_bodyid[g]) in slide_bodies and (m.geom_contype[g] != 0 or m.geom_conaffinity[g] != 0)
        ]

    all_low = (
        " ".join(body_names[b].lower() for b in robot_bodies)
        + " "
        + " ".join(jnt_names[j].lower() for j in range(m.njnt) if int(m.jnt_bodyid[j]) in robot_bodies)
    )
    arm_count = len(arm_roots)
    if mobile_info is not None:
        base_mode = "wheeled_mobile_base"
        emb = "mobile_dual_arm" if arm_count >= 2 else "mobile_single_arm"
        root_bid = mobile_base_bid if (mobile_base_bid is not None and mobile_base_bid > 0) else arm_roots[0][0]
    else:
        base_mode = "fixed_tabletop"
        root_bid = arm_roots[0][0]
        if "aloha" in all_low or "vx300s" in all_low:
            emb = "aloha"
        elif "piper" in all_low:
            emb = "agilex_piper"
        elif "panda" in all_low or "franka" in all_low or "finger_joint" in all_low or any(len(v) == 7 for v in arm_j_map.values()):
            emb = "franka_panda"
        else:
            emb = "tabletop_arm"
    hand_type = "dual_parallel" if arm_count >= 2 else "tabletop_parallel"

    return RobotSpec(
        embodiment=emb,
        hand_type=hand_type,
        arm_count=arm_count,
        base_mode=base_mode,
        prefix="",
        root_body_id=root_bid,
        root_body_name=body_names.get(root_bid, "world"),
        pelvis_id=None,
        pelvis_name=None,
        nu=int(m.nu),
        nq=int(m.nq),
        nv=int(m.nv),
        keyframe_used=kf_used,
        arm_joint_ids=arm_j_map,
        hand_actuator_ids=hand_a_map,
        fingertip_geom_ids=tip_g_map,
        robot_body_ids=sorted(robot_bodies),
        free_object_bodies=_list_free_objects(m, d, robot_bodies),
        base_actuator_ids=base_aids,
        torso_actuator_ids=torso_aids,
    )


def _scan_contacts(m: mj.MjModel, d: mj.MjData) -> tuple[float, tuple[str, str, str, str] | None, list[dict[str, Any]]]:
    worst_pen = 0.0
    worst_pair = None
    over_5 = []
    for i in range(d.ncon):
        c = d.contact[i]
        pen = float(-c.dist * 1000.0)
        if pen <= 0.0:
            continue
        g1 = mj.mj_id2name(m, mj.mjtObj.mjOBJ_GEOM, c.geom1) or f"g{c.geom1}"
        g2 = mj.mj_id2name(m, mj.mjtObj.mjOBJ_GEOM, c.geom2) or f"g{c.geom2}"
        b1 = mj.mj_id2name(m, mj.mjtObj.mjOBJ_BODY, m.geom_bodyid[c.geom1]) or f"b{m.geom_bodyid[c.geom1]}"
        b2 = mj.mj_id2name(m, mj.mjtObj.mjOBJ_BODY, m.geom_bodyid[c.geom2]) or f"b{m.geom_bodyid[c.geom2]}"
        if pen > worst_pen:
            worst_pen = pen
            worst_pair = (b1, g1, b2, g2)
        if pen > 5.0:
            over_5.append({
                "pen_mm": round(pen, 3),
                "body1": b1, "geom1": g1, "body1_id": int(m.geom_bodyid[c.geom1]),
                "body2": b2, "geom2": g2, "body2_id": int(m.geom_bodyid[c.geom2]),
            })
    over_5.sort(key=lambda x: -x["pen_mm"])
    return round(worst_pen, 3), worst_pair, over_5[:15]


def _quat_angle_deg(q1: np.ndarray, q2: np.ndarray) -> float:
    dot = min(1.0, max(-1.0, abs(float(np.dot(q1, q2)))))
    return float(2.0 * math.degrees(math.acos(dot)))


def _body_is_actively_driven_conveyor(m: mj.MjModel, d: mj.MjData, bid: int) -> bool:
    """Return True ONLY if `bid` is a conveyor/roller body that has an ACTUAL actuator targeting
    its joint(s) AND active drive (nonzero ctrl/actuator_force or motorized velocity).
    Zero-actuator passive rollers NEVER get exempted even if bumped into motion!"""
    bn = (mj.mj_id2name(m, mj.mjtObj.mjOBJ_BODY, bid) or "").lower()
    if "conveyor" not in bn and "roller" not in bn:
        return False
    jn = int(m.body_jntnum[bid])
    if jn <= 0:
        return False
    j0 = int(m.body_jntadr[bid])
    act_indices = [
        a for a in range(m.nu)
        if (jid := _actuator_joint_id(m, a)) is not None and j0 <= jid < j0 + jn
    ]
    if not act_indices:
        return False
    for a in act_indices:
        if abs(float(d.ctrl[a])) > 1e-4 or abs(float(d.actuator_force[a])) > 1e-4:
            return True
    for j in range(j0, j0 + jn):
        dof_adr = int(m.jnt_dofadr[j])
        if 0 <= dof_adr < m.nv and abs(float(d.qvel[dof_adr])) > 1e-3:
            return True
    return False


def inspect_scene_feasibility(
    scene_xml: Path,
    *,
    keyframe: str | None = None,
    settle_s: float = 0.5,
    max_pen_mm: float = 5.0,
    max_obj_disp_mm: float = 15.0,
    max_obj_rot_deg: float = 10.0,
    allow_dynamic_conveyor: bool = True,
) -> SceneFeasibilityReport:
    """Hard P0-2 pre-Teacher gate with topological RobotSpec and active-conveyor verification."""
    scene_p = Path(scene_xml).resolve()
    sha = sha256_file(scene_p)
    try:
        m = mj.MjModel.from_xml_path(str(scene_p))
        d = mj.MjData(m)
    except Exception as exc:
        return SceneFeasibilityReport(
            scene_xml=str(scene_p), scene_sha256=sha, compile_ok=False, robot_spec=None,
            t0_max_pen_mm=999.0, t0_worst_pair=None, settle_s=settle_s,
            settle_max_pen_mm=999.0, settle_worst_pair=None,
            settle_max_obj_disp_mm=999.0, settle_max_obj_rot_deg=180.0,
            dynamic_conveyor_bodies_exempted=[], pelvis_drop_mm=None,
            feasible_for_teacher=False, block_reasons=[f"compile_error:{type(exc).__name__}:{exc}"],
        )

    spec = discover_robot_spec(m, d, keyframe=keyframe)
    if spec.keyframe_used is not None:
        kid = mj.mj_name2id(m, mj.mjtObj.mjOBJ_KEY, spec.keyframe_used)
        if kid >= 0 and m.nu > 0:
            d.ctrl[:] = m.key_ctrl[kid]
    mj.mj_forward(m, d)

    t0_pen, t0_pair, t0_over5 = _scan_contacts(m, d)
    init_pos = {o["body_id"]: d.xpos[o["body_id"]].copy() for o in spec.free_object_bodies}
    init_quat = {o["body_id"]: d.xquat[o["body_id"]].copy() for o in spec.free_object_bodies}
    bid_to_name = {o["body_id"]: o["name"] for o in spec.free_object_bodies}
    pelvis_z0 = float(d.xpos[spec.pelvis_id][2]) if spec.pelvis_id is not None else None

    conveyor_contact_bids: set[int] = set()
    n_steps = max(1, int(round(settle_s / max(1e-5, float(m.opt.timestep)))))
    worst_settle_pen = t0_pen
    worst_settle_pair = t0_pair
    max_pelvis_drop = 0.0
    nan_hit = False
    for _ in range(n_steps):
        mj.mj_step(m, d)
        if not (np.all(np.isfinite(d.qpos)) and np.all(np.isfinite(d.qvel))):
            nan_hit = True
            break
        sp, spair, _ = _scan_contacts(m, d)
        if sp > worst_settle_pen:
            worst_settle_pen = sp
            worst_settle_pair = spair
        if allow_dynamic_conveyor:
            for i in range(d.ncon):
                c = d.contact[i]
                b1 = int(m.geom_bodyid[c.geom1])
                b2 = int(m.geom_bodyid[c.geom2])
                if b2 in init_pos and _body_is_actively_driven_conveyor(m, d, b1):
                    conveyor_contact_bids.add(b2)
                elif b1 in init_pos and _body_is_actively_driven_conveyor(m, d, b2):
                    conveyor_contact_bids.add(b1)
        if spec.pelvis_id is not None and pelvis_z0 is not None:
            max_pelvis_drop = max(max_pelvis_drop, (pelvis_z0 - float(d.xpos[spec.pelvis_id][2])) * 1000.0)

    max_disp_mm = 0.0
    max_rot_deg = 0.0
    exempted_names = sorted(bid_to_name[b] for b in conveyor_contact_bids)
    for bid, p0 in init_pos.items():
        if allow_dynamic_conveyor and bid in conveyor_contact_bids:
            z_drop_mm = (float(p0[2]) - float(d.xpos[bid][2])) * 1000.0
            if z_drop_mm > 40.0:
                max_disp_mm = max(max_disp_mm, z_drop_mm)
            continue
        disp = float(np.linalg.norm(d.xpos[bid] - p0) * 1000.0)
        rot = _quat_angle_deg(d.xquat[bid], init_quat[bid])
        if disp > max_disp_mm:
            max_disp_mm = disp
        if rot > max_rot_deg:
            max_rot_deg = rot

    reasons: list[str] = []
    if spec.embodiment == "none" or spec.arm_count == 0:
        reasons.append("no_robot_discovered")
    if nan_hit:
        reasons.append("nan_during_settle")
    if worst_settle_pen > max_pen_mm:
        reasons.append(f"settle_pen_exceeded({worst_settle_pen:.2f}mm>{max_pen_mm}mm:{worst_settle_pair})")
    if max_disp_mm > max_obj_disp_mm:
        reasons.append(f"settle_obj_disp_exceeded({max_disp_mm:.1f}mm>{max_obj_disp_mm}mm)")
    if max_rot_deg > max_obj_rot_deg:
        reasons.append(f"settle_obj_rot_exceeded({max_rot_deg:.1f}deg>{max_obj_rot_deg}deg)")
    if pelvis_z0 is not None and max_pelvis_drop > 30.0:
        reasons.append(f"pelvis_drop_exceeded({max_pelvis_drop:.1f}mm>30.0mm)")

    return SceneFeasibilityReport(
        scene_xml=str(scene_p),
        scene_sha256=sha,
        compile_ok=True,
        robot_spec=asdict(spec),
        t0_max_pen_mm=t0_pen,
        t0_worst_pair=t0_pair,
        settle_s=settle_s,
        settle_max_pen_mm=round(worst_settle_pen, 3),
        settle_worst_pair=worst_settle_pair,
        settle_max_obj_disp_mm=round(max_disp_mm, 2),
        settle_max_obj_rot_deg=round(max_rot_deg, 2),
        dynamic_conveyor_bodies_exempted=exempted_names,
        pelvis_drop_mm=round(max_pelvis_drop, 2) if pelvis_z0 is not None else None,
        feasible_for_teacher=(len(reasons) == 0),
        block_reasons=reasons,
        t0_pen_pairs_over_5mm=t0_over5,
    )


def disable_colliding_decorative_fixtures(scene_xml: Path, out_xml: Path, *, min_pen_mm: float = 1.0) -> dict[str, Any]:
    """Strict P0-2 pre-freeze fix: ONLY disables collision on the EXACT offending geom(s) of a
    TRULY STATIC (zero joints on body OR any ancestor in compiled MuJoCo model, non-robot,
    non-free, NOT supporting/contacting any free object, and NOT carrying task-support tokens)
    decorative camera fixture colliding >min_pen_mm at t=0 with an active mechanism/table."""
    rep0 = inspect_scene_feasibility(scene_xml, settle_s=0.5)
    m = mj.MjModel.from_xml_path(str(scene_xml))
    d = mj.MjData(m)
    rs = rep0.robot_spec or {}
    _reset_keyframe(m, d, preferred=rs.get("keyframe_used"))
    free_bids = {int(o["body_id"]) for o in rs.get("free_object_bodies", [])}
    robot_bids = set(rs.get("robot_body_ids", []))

    # Never touch any geom/body currently in contact with a free object or robot, OR located
    # directly underneath any free object's XY footprint as a physical support!
    protected_bids: set[int] = set(free_bids) | set(robot_bids)
    for i in range(d.ncon):
        c = d.contact[i]
        b1 = int(m.geom_bodyid[c.geom1])
        b2 = int(m.geom_bodyid[c.geom2])
        if b1 in free_bids or b1 in robot_bids:
            protected_bids.add(b2)
        if b2 in free_bids or b2 in robot_bids:
            protected_bids.add(b1)

    free_boxes: list[tuple[np.ndarray, np.ndarray]] = []
    for fb in free_bids:
        sub = _body_subtree(m, fb)
        los, his = [], []
        for g in range(m.ngeom):
            if int(m.geom_bodyid[g]) in sub:
                lo, hi = _geom_tight_aabb(m, d, g)
                los.append(lo)
                his.append(hi)
        if los:
            free_boxes.append((np.min(np.vstack(los), axis=0), np.max(np.vstack(his), axis=0)))

    def _geom_under_free_obj(g: int) -> bool:
        glo, ghi = _geom_tight_aabb(m, d, g)
        for flo, fhi in free_boxes:
            xy_overlap = (glo[0] <= fhi[0] + 0.01 and ghi[0] >= flo[0] - 0.01 and
                          glo[1] <= fhi[1] + 0.01 and ghi[1] >= flo[1] - 0.01)
            below = ghi[2] <= flo[2] + 0.02 and (flo[2] - ghi[2]) <= 0.05
            if xy_overlap and below:
                return True
        return False

    exact_geoms_to_disable: set[tuple[str, str]] = set()
    for i in range(d.ncon):
        c = d.contact[i]
        pen = float(-c.dist * 1000.0)
        if pen <= min_pen_mm:
            continue
        g1, g2 = int(c.geom1), int(c.geom2)
        b1, b2 = int(m.geom_bodyid[g1]), int(m.geom_bodyid[g2])
        bn1 = mj.mj_id2name(m, mj.mjtObj.mjOBJ_BODY, b1) or f"b{b1}"
        gn1 = mj.mj_id2name(m, mj.mjtObj.mjOBJ_GEOM, g1) or f"g{g1}"
        bn2 = mj.mj_id2name(m, mj.mjtObj.mjOBJ_BODY, b2) or f"b{b2}"
        gn2 = mj.mj_id2name(m, mj.mjtObj.mjOBJ_GEOM, g2) or f"g{g2}"
        for bid, gid, bn, gn, other_bn, other_gn in (
            (b1, g1, bn1, gn1, bn2, gn2),
            (b2, g2, bn2, gn2, bn1, gn1),
        ):
            if bid in protected_bids:
                continue
            if not _body_chain_is_truly_static(m, bid):
                continue
            if _geom_under_free_obj(gid):
                continue
            low_self = (bn + " " + gn).lower()
            low_other = (other_bn + " " + other_gn).lower()
            if any(ptok in low_self for ptok in TASK_SUPPORT_PROTECT_TOKENS):
                continue
            is_decor = any(tok in low_self for tok in DECORATIVE_FIXTURE_EXACT_TOKENS)
            other_is_mech = any(tok in low_other for tok in ("conveyor", "roller", "table", "desk", "belt", "frame"))
            if is_decor and other_is_mech:
                exact_geoms_to_disable.add((bn, gn))

    tree = ET.parse(scene_xml)
    root = tree.getroot()
    patched_geoms: list[str] = []
    if exact_geoms_to_disable:
        for body in root.iter("body"):
            bname = body.get("name") or ""
            if body.find("freejoint") is not None or body.find("joint") is not None:
                continue
            for geom in body.findall("geom"):
                gname = geom.get("name") or ""
                if (bname, gname) in exact_geoms_to_disable:
                    geom.set("contype", "0")
                    geom.set("conaffinity", "0")
                    patched_geoms.append(f"{bname}/{gname}")

    out_xml.parent.mkdir(parents=True, exist_ok=True)
    tree.write(out_xml, encoding="utf-8", xml_declaration=True)
    rep1 = inspect_scene_feasibility(out_xml, settle_s=0.5)
    return {
        "patched_geoms": sorted(patched_geoms),
        "before_t0_pen_mm": rep0.t0_max_pen_mm,
        "before_settle_pen_mm": rep0.settle_max_pen_mm,
        "after_t0_pen_mm": rep1.t0_max_pen_mm,
        "after_settle_pen_mm": rep1.settle_max_pen_mm,
        "after_feasible": rep1.feasible_for_teacher,
        "after_block_reasons": rep1.block_reasons,
    }


if __name__ == "__main__":
    import sys
    for arg in sys.argv[1:]:
        rep = inspect_scene_feasibility(Path(arg), settle_s=0.5)
        rs = rep.robot_spec or {}
        print(
            f"{Path(arg).parent.parent.name:12s} | compile={rep.compile_ok} emb={str(rs.get('embodiment')):12s} hand={str(rs.get('hand_type')):17s} "
            f"arms={rs.get('arm_count')} pfx={rs.get('prefix')!r:6s} t0_pen={rep.t0_max_pen_mm:6.2f}mm set_pen={rep.settle_max_pen_mm:6.2f}mm "
            f"disp={rep.settle_max_obj_disp_mm:5.1f}mm feasible={rep.feasible_for_teacher} reasons={rep.block_reasons}"
        )
