"""General, zero-hardcoding Unitree G1 embodiment recovery for mismatched from-scratch scenes.

Triggered when `hardware.json` top-level `route == "unitree_g1"` while the upstream generator
fell back to desktop arm(s) (e.g., `Piper_dual`), preserving the high-fidelity reconstructed
room, tabletop, cameras, textures, and tabletop objects while replacing only the misbuilt robot
with the official Menagerie `unitree_g1` (`g1_with_hands.xml`).

Zero episode-specific parameters, zero hardcoded coordinates, zero oracle object truth:
  1. Detects actuated non-G1 arm subtrees purely from `<actuator>` -> `<joint>` -> `<worldbody>`
     ownership and captures exact frame-0 poses of all tabletop free bodies via MuJoCo `mj_forward`.
  2. Computes G1 standing `(x, y, yaw)` purely from the removed arm-base geometry and workspace
     center, then runs a MuJoCo contact-clearance search along `-forward` until G1 has clean
     clearance (>= 15 mm) from table/apron geometry with feet on the floor.
  3. Attaches Menagerie `unitree_g1` with collision-free prefixed classes/materials, self-contained
     mesh assets, `stand` keyframe (G1 `stand` qpos/ctrl + exact frame-0 tabletop free-body qpos).
  4. Runs pre-freeze `visual_refiner.py` (`--keyframe stand`), freezes `frozen_g1/` (`scene.xml`,
     `assets/`, `SHA256SUMS`), and verifies 2.0s independent gravity settling:
       - `max_penetration_mm <= 5.0`
       - G1 pelvis steady-state vertical sink `< 15.0 mm`
       - All tabletop free bodies zero tip-over (`tilt_deg <= 10.0`)
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import mujoco as mj
import numpy as np

HERE = Path(__file__).resolve().parent
V2_ROOT = HERE.parent
REG_ROOT = V2_ROOT.parent


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def resolve_g1_xml(launcher_dir: Path, override: Path | None) -> Path:
    if override is not None:
        return override.resolve(strict=True)
    cfg_path = launcher_dir / "ascend_npu.json"
    if cfg_path.is_file():
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        cand = Path(cfg["g1"]) / "g1_with_hands.xml"
        if cand.is_file():
            return cand.resolve(strict=True)
    raise FileNotFoundError("Cannot locate Menagerie g1_with_hands.xml; pass --g1-xml")


def _extract_scene_geometry(
    scene_xml: Path,
    keyframe: str | None,
) -> dict[str, Any]:
    """Use MuJoCo forward kinematics on the source scene to get arm bases & tabletop free bodies."""
    m = mj.MjModel.from_xml_path(str(scene_xml))
    d = mj.MjData(m)
    if keyframe:
        kid = mj.mj_name2id(m, mj.mjtObj.mjOBJ_KEY, keyframe)
        if kid >= 0:
            mj.mj_resetDataKeyframe(m, d, kid)
    mj.mj_forward(m, d)

    # Identify actuated joints and their root bodies under worldbody
    actuated_jnt_ids: set[int] = set()
    for a in range(m.nu):
        if m.actuator_trntype[a] == mj.mjtTrn.mjTRN_JOINT:
            actuated_jnt_ids.add(int(m.actuator_trnid[a, 0]))

    def top_body_id(bid: int) -> int:
        cur = bid
        while m.body_parentid[cur] != 0:
            cur = int(m.body_parentid[cur])
        return cur

    arm_root_ids: set[int] = set()
    for jid in actuated_jnt_ids:
        bid = int(m.jnt_bodyid[jid])
        arm_root_ids.add(top_body_id(bid))

    arm_bases: list[dict[str, Any]] = []
    for bid in sorted(arm_root_ids):
        name = mj.mj_id2name(m, mj.mjtObj.mjOBJ_BODY, bid) or f"body_{bid}"
        arm_bases.append({"name": name, "pos": d.xpos[bid].copy().tolist()})

    free_bodies: list[dict[str, Any]] = []
    for jid in range(m.njnt):
        if m.jnt_type[jid] == mj.mjtJoint.mjJNT_FREE:
            bid = int(m.jnt_bodyid[jid])
            if top_body_id(bid) in arm_root_ids:
                continue
            name = mj.mj_id2name(m, mj.mjtObj.mjOBJ_BODY, bid) or f"body_{bid}"
            qadr = int(m.jnt_qposadr[jid])
            free_bodies.append({
                "name": name,
                "pos": d.xpos[bid].copy().tolist(),
                "qpos7": d.qpos[qadr:qadr + 7].copy().tolist(),
            })

    # Also locate main_cam position/forward if needed as fallback workspace reference
    cam_pos = None
    cam_fwd = None
    cid = mj.mj_name2id(m, mj.mjtObj.mjOBJ_CAMERA, "main_cam")
    if cid >= 0:
        cam_pos = d.cam_xpos[cid].copy().tolist()
        # In MuJoCo camera frame, -Z is viewing forward
        R = d.cam_xmat[cid].reshape(3, 3)
        cam_fwd = (-R[:, 2]).tolist()

    return {
        "arm_bases": arm_bases,
        "free_bodies": free_bodies,
        "cam_pos": cam_pos,
        "cam_fwd": cam_fwd,
    }


def _compute_initial_g1_pose(geom_info: dict[str, Any]) -> tuple[np.ndarray, np.ndarray, float]:
    """Compute pure-geometry (base_xy, forward_xy, yaw_rad) from removed arm bases & tabletop objects."""
    arm_bases = geom_info["arm_bases"]
    free_bodies = geom_info["free_bodies"]

    if arm_bases:
        arm_xy = np.array([[b["pos"][0], b["pos"][1]] for b in arm_bases], dtype=np.float64)
        mid_xy = arm_xy.mean(axis=0)
    elif geom_info["cam_pos"] is not None:
        mid_xy = np.array(geom_info["cam_pos"][:2], dtype=np.float64)
        arm_xy = mid_xy.reshape(1, 2)
    else:
        mid_xy = np.array([0.0, -0.75], dtype=np.float64)
        arm_xy = mid_xy.reshape(1, 2)

    if free_bodies:
        ws_xy = np.mean([[b["pos"][0], b["pos"][1]] for b in free_bodies], axis=0)
    elif geom_info["cam_fwd"] is not None:
        ws_xy = mid_xy + np.array(geom_info["cam_fwd"][:2], dtype=np.float64)
    else:
        ws_xy = mid_xy + np.array([0.0, 1.0], dtype=np.float64)

    to_ws = ws_xy - mid_xy
    to_ws_norm = float(np.linalg.norm(to_ws))
    to_ws_dir = to_ws / to_ws_norm if to_ws_norm > 1e-4 else np.array([0.0, 1.0], dtype=np.float64)

    # If dual-arm bases exist, use perpendicular to baseline oriented toward workspace
    if len(arm_xy) >= 2:
        span = arm_xy[-1] - arm_xy[0]
        span_norm = float(np.linalg.norm(span))
        if span_norm > 0.10:
            perp = np.array([-span[1], span[0]], dtype=np.float64) / span_norm
            if float(np.dot(perp, to_ws_dir)) < 0.0:
                perp = -perp
            fwd_xy = perp
        else:
            fwd_xy = to_ws_dir
    else:
        fwd_xy = to_ws_dir

    yaw_rad = float(math.atan2(fwd_xy[1], fwd_xy[0]))
    return mid_xy, fwd_xy, yaw_rad


_FAKE_TORSO_RE = re.compile(
    r"(^|_)(torso|chest|pedestal|robot_stand|shoulder_beam|mount_plate|bracket)(_|$|[0-9])",
    re.IGNORECASE,
)
_PROTECTED_ARCH_RE = re.compile(
    r"(^|_)(floor|table|tabletop|desk|counter|wall|ceiling|grommet|cable|apron|leg|foot|mat)(_|$|[0-9])",
    re.IGNORECASE,
)


def _point_to_segment_dist_xy(pt: np.ndarray, a: np.ndarray, b: np.ndarray) -> float:
    ab = b - a
    denom = float(np.dot(ab, ab))
    if denom < 1e-9:
        return float(np.linalg.norm(pt - a))
    t = float(np.clip(np.dot(pt - a, ab) / denom, 0.0, 1.0))
    proj = a + t * ab
    return float(np.linalg.norm(pt - proj))


def _build_merged_g1_xml(
    src_xml: Path,
    g1_xml: Path,
    work_dir: Path,
    base_xy: np.ndarray,
    yaw_rad: float,
    free_qpos_by_name: dict[str, list[float]],
    arm_bases: list[dict[str, Any]] | None = None,
) -> tuple[Path, list[str]]:
    """Strip misbuilt arm subtrees (+ companion fake torso/mount geoms) and attach Menagerie unitree_g1."""
    tree = ET.parse(src_xml)
    root = tree.getroot()
    wb = root.find("worldbody")
    if wb is None:
        raise RuntimeError("Missing <worldbody> in source scene XML")

    # 1. Identify all actuated joint names in source scene
    act_jnts: set[str] = set()
    for act in root.findall("./actuator/*"):
        j = act.get("joint")
        if j:
            act_jnts.add(j)

    # 2. Remove direct <frame>/<body> children of <worldbody> that contain any actuated joint
    removed_body_names: set[str] = set()
    removed_joint_names: set[str] = set()
    removed_site_names: set[str] = set()
    to_remove: list[ET.Element] = []
    for child in list(wb):
        if child.tag not in ("body", "frame"):
            continue
        jnames = {j.get("name", "") for j in child.findall(".//joint") if j.get("name")}
        if jnames & act_jnts:
            to_remove.append(child)
            removed_joint_names.update(jnames)
            removed_body_names.update(b.get("name", "") for b in child.findall(".//body") if b.get("name"))
            if child.tag == "body" and child.get("name"):
                removed_body_names.add(child.get("name", ""))
            removed_site_names.update(s.get("name", "") for s in child.findall(".//site") if s.get("name"))

    for child in to_remove:
        wb.remove(child)

    # 2b. Generic removal of companion fake torso / pedestal / shoulder-mount static geoms
    # strictly when they lie between/near the removed dual-arm bases or overlap G1's standing footprint
    removed_companion_geoms: list[str] = []
    arm_xy_pts = [np.array(b["pos"][:2], dtype=np.float64) for b in (arm_bases or []) if len(b.get("pos", [])) >= 2]
    for child in list(wb):
        if child.tag != "geom":
            continue
        gname = child.get("name") or ""
        if not gname or _PROTECTED_ARCH_RE.search(gname) or not _FAKE_TORSO_RE.search(gname):
            continue
        pos_parts = [float(x) for x in (child.get("pos") or "0 0 0").split()]
        if len(pos_parts) < 2:
            continue
        gxy = np.array(pos_parts[:2], dtype=np.float64)
        near_arms = False
        if len(arm_xy_pts) >= 2:
            if _point_to_segment_dist_xy(gxy, arm_xy_pts[0], arm_xy_pts[-1]) <= 0.45:
                near_arms = True
        elif len(arm_xy_pts) == 1:
            if float(np.linalg.norm(gxy - arm_xy_pts[0])) <= 0.45:
                near_arms = True
        near_g1 = float(np.linalg.norm(gxy - base_xy)) <= 0.45
        if near_arms or near_g1:
            wb.remove(child)
            removed_companion_geoms.append(gname)

    # 3. Strip old actuators, keyframes, and any tendon/contact/equality/sensor referencing removed entities
    for tag in ("actuator", "keyframe"):
        for el in list(root.findall(tag)):
            root.remove(el)

    for contact in list(root.findall("contact")):
        for exc in list(contact.findall("exclude")):
            if exc.get("body1") in removed_body_names or exc.get("body2") in removed_body_names:
                contact.remove(exc)
        if len(contact) == 0:
            root.remove(contact)

    for eq in list(root.findall("equality")):
        for el in list(eq):
            if (
                el.get("body1") in removed_body_names
                or el.get("body2") in removed_body_names
                or el.get("joint1") in removed_joint_names
                or el.get("joint2") in removed_joint_names
            ):
                eq.remove(el)
        if len(eq) == 0:
            root.remove(eq)

    for tend in list(root.findall("tendon")):
        for el in list(tend):
            refs = {j.get("joint") for j in el.findall(".//joint")} | {s.get("site") for s in el.findall(".//site")}
            if refs & (removed_joint_names | removed_site_names):
                tend.remove(el)
        if len(tend) == 0:
            root.remove(tend)

    for sens in list(root.findall("sensor")):
        for el in list(sens):
            if (
                el.get("joint") in removed_joint_names
                or el.get("site") in removed_site_names
                or el.get("objname") in removed_body_names
            ):
                sens.remove(el)
        if len(sens) == 0:
            root.remove(sens)

    # 4. Parse Menagerie G1 XML and isolate classes/materials/meshes with unique prefix
    g1_root = ET.parse(g1_xml).getroot()
    g1_comp = g1_root.find("compiler")
    g1_meshdir = g1_comp.get("meshdir", "") if g1_comp is not None else ""
    g1_mesh_base = g1_xml.parent / g1_meshdir

    existing_classes = {d.get("class") for d in root.findall(".//default") if d.get("class")}
    existing_mat_names = {m.get("name") for m in root.findall("./asset/material") if m.get("name")}
    existing_mesh_names = {m.get("name") for m in root.findall("./asset/mesh") if m.get("name")}

    def _unique_name(base: str, taken: set[str], prefix: str = "g1rec_") -> str:
        cand = f"{prefix}{base}"
        idx = 1
        while cand in taken:
            cand = f"{prefix}{idx}_{base}"
            idx += 1
        taken.add(cand)
        return cand

    class_map: dict[str, str] = {}
    for d in g1_root.findall(".//default"):
        cname = d.get("class")
        if cname and cname not in class_map:
            class_map[cname] = _unique_name(cname, existing_classes)

    mat_map: dict[str, str] = {}
    for mat in g1_root.findall("./asset/material"):
        mname = mat.get("name")
        if mname and mname not in mat_map:
            mat_map[mname] = _unique_name(mname, existing_mat_names)

    mesh_map: dict[str, str] = {}
    for mesh in g1_root.findall("./asset/mesh"):
        rel_file = mesh.get("file", "")
        orig_name = mesh.get("name") or Path(rel_file).stem
        if orig_name not in mesh_map:
            mesh_map[orig_name] = _unique_name(orig_name, existing_mesh_names)

    def _remap_attrs(elem: ET.Element) -> None:
        for e in elem.iter():
            for attr in ("class", "childclass"):
                v = e.get(attr)
                if v in class_map:
                    e.set(attr, class_map[v])
            mv = e.get("material")
            if mv in mat_map:
                e.set("material", mat_map[mv])
            if e.tag == "geom" and e.get("mesh") in mesh_map:
                e.set("mesh", mesh_map[e.get("mesh", "")])

    # Merge <default> as a SIBLING top-level <default> (never nested inside source defaults)
    g1_def = g1_root.find("default")
    if g1_def is not None:
        def_cp = copy.deepcopy(g1_def)
        _remap_attrs(def_cp)
        insert_idx = 2
        for idx_c, ch in enumerate(list(root)):
            if ch.tag == "default":
                insert_idx = idx_c + 1
        root.insert(insert_idx, def_cp)

    # Merge <asset> (copy G1 STL meshes into work_dir/assets/ with unique names)
    assets_dir = work_dir / "assets"
    assets_dir.mkdir(parents=True, exist_ok=True)
    src_asset = root.find("asset")
    if src_asset is None:
        src_asset = ET.Element("asset")
        root.insert(3, src_asset)

    g1_asset = g1_root.find("asset")
    if g1_asset is not None:
        for mat in g1_asset.findall("material"):
            mat_cp = copy.deepcopy(mat)
            mname = mat_cp.get("name", "")
            if mname in mat_map:
                mat_cp.set("name", mat_map[mname])
            src_asset.append(mat_cp)
        for mesh in g1_asset.findall("mesh"):
            mesh_cp = copy.deepcopy(mesh)
            rel_file = mesh_cp.get("file", "")
            orig_name = mesh_cp.get("name") or Path(rel_file).stem
            src_mesh_path = (g1_mesh_base / rel_file).resolve(strict=True)
            h = sha256_file(src_mesh_path)
            dst_mesh = assets_dir / f"{h}{src_mesh_path.suffix.lower()}"
            if not dst_mesh.exists():
                shutil.copy2(src_mesh_path, dst_mesh)
            mesh_cp.set("name", mesh_map[orig_name])
            mesh_cp.set("file", f"assets/{dst_mesh.name}")
            src_asset.append(mesh_cp)

    # Ensure <compiler> has angle="radian" and no conflicting meshdir
    comp = root.find("compiler")
    if comp is None:
        comp = ET.Element("compiler", {"angle": "radian"})
        root.insert(0, comp)
    else:
        comp.set("angle", "radian")
        comp.attrib.pop("meshdir", None)
        comp.attrib.pop("assetdir", None)

    # Attach G1 <body name="pelvis"> as FIRST child of <worldbody>
    g1_pelvis = g1_root.find("./worldbody/body[@name='pelvis']")
    if g1_pelvis is None:
        raise RuntimeError("Missing <body name='pelvis'> in g1_with_hands.xml")
    pelvis_cp = copy.deepcopy(g1_pelvis)
    _remap_attrs(pelvis_cp)

    g1_key = g1_root.find("./keyframe/key[@name='stand']")
    if g1_key is None:
        raise RuntimeError("Missing 'stand' keyframe in g1_with_hands.xml")
    g1_qpos = [float(x) for x in g1_key.get("qpos", "").split()]
    g1_ctrl = [float(x) for x in g1_key.get("ctrl", "").split()]

    qw = math.cos(yaw_rad * 0.5)
    qz = math.sin(yaw_rad * 0.5)
    z0 = g1_qpos[2]
    pelvis_cp.set("pos", f"{base_xy[0]:.6f} {base_xy[1]:.6f} {z0:.6f}")
    pelvis_cp.set("quat", f"{qw:.8f} 0 0 {qz:.8f}")
    wb.insert(0, pelvis_cp)

    # Merge G1 <actuator>
    g1_act = g1_root.find("actuator")
    if g1_act is not None:
        act_cp = copy.deepcopy(g1_act)
        _remap_attrs(act_cp)
        root.append(act_cp)

    # Merge G1 <sensor>
    g1_sens = g1_root.find("sensor")
    if g1_sens is not None:
        src_sens = root.find("sensor")
        if src_sens is None:
            src_sens = ET.Element("sensor")
            root.append(src_sens)
        for s in list(g1_sens):
            src_sens.append(copy.deepcopy(s))

    # Write preliminary XML without keyframe, compile in MuJoCo to map exact joint qpos addresses
    out_xml = work_dir / "candidate_g1.xml"
    tree.write(out_xml, encoding="utf-8")

    m_tmp = mj.MjModel.from_xml_path(str(out_xml))
    full_qpos = m_tmp.qpos0.copy()
    if len(g1_qpos) > m_tmp.nq:
        raise RuntimeError(f"G1 stand qpos ({len(g1_qpos)}) exceeds merged model nq ({m_tmp.nq})")
    full_qpos[:len(g1_qpos)] = np.asarray(g1_qpos, dtype=np.float64)
    full_qpos[0] = float(base_xy[0])
    full_qpos[1] = float(base_xy[1])
    full_qpos[3] = float(qw)
    full_qpos[4] = 0.0
    full_qpos[5] = 0.0
    full_qpos[6] = float(qz)

    pelvis_id_tmp = mj.mj_name2id(m_tmp, mj.mjtObj.mjOBJ_BODY, "pelvis")
    for jid in range(m_tmp.njnt):
        if m_tmp.jnt_type[jid] != mj.mjtJoint.mjJNT_FREE:
            continue
        bid = int(m_tmp.jnt_bodyid[jid])
        if bid == pelvis_id_tmp:
            continue
        bname = mj.mj_id2name(m_tmp, mj.mjtObj.mjOBJ_BODY, bid) or ""
        if bname in free_qpos_by_name:
            qadr = int(m_tmp.jnt_qposadr[jid])
            full_qpos[qadr:qadr + 7] = np.asarray(free_qpos_by_name[bname], dtype=np.float64)

    kf_el = ET.Element("keyframe")
    ET.SubElement(
        kf_el,
        "key",
        {
            "name": "stand",
            "qpos": " ".join(f"{float(v):.6f}" for v in full_qpos),
            "ctrl": " ".join(f"{v:.6f}" for v in g1_ctrl),
        },
    )
    root.append(kf_el)
    tree.write(out_xml, encoding="utf-8")
    return out_xml, removed_companion_geoms


def _measure_g1_nonfloor_clearance(scene_xml: Path, min_clearance_m: float = 0.015) -> dict[str, Any]:
    """Compute true pairwise geom distance (mj_geomDistance) between G1 collision geoms and non-floor scene geoms."""
    m = mj.MjModel.from_xml_path(str(scene_xml))
    d = mj.MjData(m)
    kid = mj.mj_name2id(m, mj.mjtObj.mjOBJ_KEY, "stand")
    if kid >= 0:
        mj.mj_resetDataKeyframe(m, d, kid)
    mj.mj_forward(m, d)

    pelvis_id = mj.mj_name2id(m, mj.mjtObj.mjOBJ_BODY, "pelvis")
    g1_bodies: set[int] = set()
    for bid in range(1, m.nbody):
        cur = bid
        while cur != 0:
            if cur == pelvis_id:
                g1_bodies.add(bid)
                break
            cur = int(m.body_parentid[cur])

    def _is_floor_geom(gid: int) -> bool:
        if m.geom_type[gid] != mj.mjtGeom.mjGEOM_PLANE:
            return False
        normal_z = float(d.geom_xmat[gid].reshape(3, 3)[2, 2])
        pos_z = float(d.geom_xpos[gid][2])
        return normal_z > 0.9 and abs(pos_z) <= 0.05

    g1_col_geoms = [
        g for g in range(m.ngeom)
        if int(m.geom_bodyid[g]) in g1_bodies and (int(m.geom_contype[g]) != 0 or int(m.geom_conaffinity[g]) != 0)
    ]
    scene_nonfloor_geoms = [
        g for g in range(m.ngeom)
        if int(m.geom_bodyid[g]) not in g1_bodies
        and not _is_floor_geom(g)
        and (int(m.geom_contype[g]) != 0 or int(m.geom_conaffinity[g]) != 0)
    ]

    min_dist = 1e9
    closest_pair: dict[str, Any] | None = None
    fromto = np.zeros(6, dtype=np.float64)
    distmax = 0.25
    n_viol = 0
    for g1 in g1_col_geoms:
        for g2 in scene_nonfloor_geoms:
            dist = float(mj.mj_geomDistance(m, d, g1, g2, distmax, fromto))
            if dist < min_clearance_m:
                n_viol += 1
            if dist < min_dist:
                min_dist = dist
                closest_pair = {
                    "g1_geom": mj.mj_id2name(m, mj.mjtObj.mjOBJ_GEOM, g1) or str(g1),
                    "other_geom": mj.mj_id2name(m, mj.mjtObj.mjOBJ_GEOM, g2) or str(g2),
                    "dist_mm": round(dist * 1000.0, 3),
                }

    n_nonfloor_contacts = 0
    for ci in range(d.ncon):
        g1 = int(d.contact[ci].geom1)
        g2 = int(d.contact[ci].geom2)
        in1 = int(m.geom_bodyid[g1]) in g1_bodies
        in2 = int(m.geom_bodyid[g2]) in g1_bodies
        if in1 == in2:
            continue
        other_g = g2 if in1 else g1
        if not _is_floor_geom(other_g):
            n_nonfloor_contacts += 1

    return {
        "n_nonfloor_contacts": n_nonfloor_contacts,
        "n_clearance_violations": n_viol,
        "min_nonfloor_dist_m": None if min_dist > 1e8 else round(min_dist, 5),
        "closest_nonfloor_pair": closest_pair,
        "clearance_ok": bool(n_nonfloor_contacts == 0 and min_dist >= min_clearance_m),
    }


def verify_g1_settle_2s(scene_xml: Path, seconds: float = 2.0) -> dict[str, Any]:
    """Independent 2.0s gravity settle check (with stand position servos active)."""
    m = mj.MjModel.from_xml_path(str(scene_xml))
    d = mj.MjData(m)
    kid = mj.mj_name2id(m, mj.mjtObj.mjOBJ_KEY, "stand")
    if kid >= 0:
        mj.mj_resetDataKeyframe(m, d, kid)
    mj.mj_forward(m, d)

    pelvis_id = mj.mj_name2id(m, mj.mjtObj.mjOBJ_BODY, "pelvis")
    if pelvis_id < 0:
        return {"ok": False, "reason": "missing_pelvis"}

    gravity_z = float(m.opt.gravity[2])
    p_pelvis0 = d.xpos[pelvis_id].copy()
    free_init: list[tuple[int, int, str, np.ndarray, np.ndarray]] = []
    for jid in range(m.njnt):
        if m.jnt_type[jid] == mj.mjtJoint.mjJNT_FREE:
            bid = int(m.jnt_bodyid[jid])
            if bid == pelvis_id:
                continue
            name = mj.mj_id2name(m, mj.mjtObj.mjOBJ_BODY, bid) or f"body_{bid}"
            vadr = int(m.jnt_dofadr[jid])
            free_init.append((bid, vadr, name, d.xpos[bid].copy(), d.xmat[bid].reshape(3, 3).copy()))

    steps = int(round(seconds / float(m.opt.timestep)))
    max_pen = 0.0
    max_pelvis_drop = 0.0
    max_tilt_all_steps: dict[str, float] = {name: 0.0 for _, _, name, _, _ in free_init}
    max_disp_all_steps: dict[str, float] = {name: 0.0 for _, _, name, _, _ in free_init}

    for _ in range(steps):
        mj.mj_step(m, d)
        if not (np.all(np.isfinite(d.qpos)) and np.all(np.isfinite(d.qvel))):
            return {"ok": False, "reason": "nan"}
        drop = float(p_pelvis0[2] - d.xpos[pelvis_id][2])
        if drop > max_pelvis_drop:
            max_pelvis_drop = drop
        for ci in range(d.ncon):
            dist = float(d.contact[ci].dist)
            if dist < -max_pen:
                max_pen = -dist
        for bid, _, name, p0, R0 in free_init:
            disp_mm = float(np.linalg.norm(d.xpos[bid] - p0) * 1000.0)
            if disp_mm > max_disp_all_steps[name]:
                max_disp_all_steps[name] = disp_mm
            cos_ang = float(np.clip(np.dot(R0[:, 2], d.xmat[bid].reshape(3, 3)[:, 2]), -1.0, 1.0))
            tilt_deg = float(math.degrees(math.acos(cos_ang)))
            if tilt_deg > max_tilt_all_steps[name]:
                max_tilt_all_steps[name] = tilt_deg

    # Refresh derived kinematics after final step
    mj.mj_forward(m, d)
    p_pelvis1 = d.xpos[pelvis_id].copy()
    pelvis_sink_mm = round(float(p_pelvis0[2] - p_pelvis1[2]) * 1000.0, 3)
    pelvis_max_drop_mm = round(max_pelvis_drop * 1000.0, 3)
    pelvis_xy_drift_mm = round(float(np.linalg.norm(p_pelvis1[:2] - p_pelvis0[:2])) * 1000.0, 3)
    max_pen_mm = round(max_pen * 1000.0, 3)

    free_stats: list[dict[str, Any]] = []
    max_tilt_deg = 0.0
    max_disp_mm = 0.0
    max_final_speed_mps = 0.0
    for bid, vadr, name, p0, R0 in free_init:
        p1 = d.xpos[bid]
        R1 = d.xmat[bid].reshape(3, 3)
        disp_mm = float(np.linalg.norm(p1 - p0) * 1000.0)
        cos_ang = float(np.clip(np.dot(R0[:, 2], R1[:, 2]), -1.0, 1.0))
        tilt_deg = float(math.degrees(math.acos(cos_ang)))
        lin_speed = float(np.linalg.norm(d.qvel[vadr:vadr + 3]))
        peak_tilt = max(tilt_deg, max_tilt_all_steps[name])
        peak_disp = max(disp_mm, max_disp_all_steps[name])
        max_tilt_deg = max(max_tilt_deg, peak_tilt)
        max_disp_mm = max(max_disp_mm, peak_disp)
        max_final_speed_mps = max(max_final_speed_mps, lin_speed)
        free_stats.append({
            "name": name,
            "disp_mm": round(disp_mm, 3),
            "peak_disp_mm": round(peak_disp, 3),
            "tilt_deg": round(tilt_deg, 3),
            "peak_tilt_deg": round(peak_tilt, 3),
            "final_speed_mps": round(lin_speed, 4),
        })

    ok = bool(
        gravity_z < -9.0
        and max_pen_mm <= 5.0
        and abs(pelvis_sink_mm) < 15.0
        and pelvis_max_drop_mm < 15.0
        and pelvis_xy_drift_mm < 50.0
        and max_tilt_deg <= 10.0
        and max_disp_mm < 25.0
        and max_final_speed_mps < 0.05
    )
    return {
        "ok": ok,
        "mode": "stand_keyframe_position_servos_active",
        "gravity_z": round(gravity_z, 3),
        "sim_time_s": round(float(d.time), 4),
        "max_penetration_mm": max_pen_mm,
        "pelvis_sink_mm": pelvis_sink_mm,
        "pelvis_max_drop_mm": pelvis_max_drop_mm,
        "pelvis_xy_drift_mm": pelvis_xy_drift_mm,
        "max_free_body_disp_mm": round(max_disp_mm, 3),
        "max_free_body_tilt_deg": round(max_tilt_deg, 3),
        "max_free_body_final_speed_mps": round(max_final_speed_mps, 4),
        "free_bodies": free_stats,
    }


def freeze_g1_bundle(src_xml: Path, assets_src: Path, frozen_dir: Path) -> dict[str, Any]:
    if frozen_dir.exists():
        shutil.rmtree(frozen_dir)
    frozen_dir.mkdir(parents=True, exist_ok=True)
    dst_xml = frozen_dir / "scene.xml"
    shutil.copy2(src_xml, dst_xml)
    dst_assets = frozen_dir / "assets"
    shutil.copytree(assets_src, dst_assets, symlinks=False)

    lines: list[str] = []
    for p in sorted(frozen_dir.rglob("*")):
        if p.is_file() and p.name != "SHA256SUMS":
            rel = p.relative_to(frozen_dir).as_posix()
            lines.append(f"{sha256_file(p)}  {rel}")
    sums = frozen_dir / "SHA256SUMS"
    sums.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return {
        "frozen_dir": str(frozen_dir),
        "scene_xml": str(dst_xml),
        "scene_sha256": sha256_file(dst_xml),
        "sha256sums": str(sums),
        "manifest_sha256": sha256_file(sums),
        "file_count": len(lines),
    }


def recover_g1_for_run(
    run_dir: Path,
    *,
    launcher_dir: Path,
    g1_xml_override: Path | None = None,
    force: bool = False,
) -> dict[str, Any]:
    """Recover a Unitree G1 scene inside a `from_scratch_builder` run directory."""
    rep_path = run_dir / "build_report.json"
    if not rep_path.is_file():
        raise FileNotFoundError(f"Missing build_report.json in {run_dir}")
    build_rep = json.loads(rep_path.read_text(encoding="utf-8"))

    # Verify trigger condition: hardware.json route == unitree_g1 and probe != unitree_g1
    job_dir = Path(build_rep["generation"]["job_dir"])
    job_tag = str(build_rep["generation"]["job_tag"])
    hw_path = job_dir / "runs" / job_tag / "hardware.json"
    hw_obj = json.loads(hw_path.read_text(encoding="utf-8")) if hw_path.is_file() else {}
    hw_route = str(hw_obj.get("route", "")).lower()
    probe_family = str((build_rep.get("packaging") or {}).get("probe_family", "")).lower()

    if not force:
        if "g1" not in hw_route and "unitree" not in hw_route:
            raise RuntimeError(f"Recovery not applicable: hardware.json route is {hw_route!r}, not unitree_g1")
        if "g1" in probe_family:
            raise RuntimeError(f"Recovery not needed: probe_family is already {probe_family!r}")

    src_xml = Path(build_rep["frozen"]["scene_xml"])
    src_kf = build_rep.get("keyframe")
    real_video = Path(build_rep["input_video"])
    g1_xml = resolve_g1_xml(launcher_dir, g1_xml_override)

    work_dir = run_dir / "g1_recovery_work"
    if work_dir.exists():
        shutil.rmtree(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    shutil.copytree(src_xml.parent / "assets", work_dir / "assets", symlinks=False)

    # 1. Pure-geometry pose estimation from original scene
    geom_info = _extract_scene_geometry(src_xml, src_kf)
    mid_xy, fwd_xy, yaw_rad = _compute_initial_g1_pose(geom_info)
    free_qpos_by_name = {b["name"]: b["qpos7"] for b in geom_info["free_bodies"]}

    # 2. Pure-geometry MuJoCo contact-clearance search along -fwd_xy
    chosen_xml: Path | None = None
    chosen_xy = mid_xy.copy()
    chosen_backoff_m = 0.0
    chosen_clearance: dict[str, Any] = {}
    chosen_removed_companion: list[str] = []
    for step_idx in range(31):  # 0.00m .. 0.60m in 2cm increments
        backoff = step_idx * 0.02
        cand_xy = mid_xy - fwd_xy * backoff
        cand_xml, removed_comp = _build_merged_g1_xml(
            src_xml=src_xml,
            g1_xml=g1_xml,
            work_dir=work_dir,
            base_xy=cand_xy,
            yaw_rad=yaw_rad,
            free_qpos_by_name=free_qpos_by_name,
            arm_bases=geom_info["arm_bases"],
        )
        clr = _measure_g1_nonfloor_clearance(cand_xml, min_clearance_m=0.015)
        chosen_xml = cand_xml
        chosen_xy = cand_xy
        chosen_backoff_m = backoff
        chosen_clearance = clr
        chosen_removed_companion = removed_comp
        if clr["clearance_ok"]:
            break

    assert chosen_xml is not None
    # 3. Run pre-freeze visual_refiner.py (--keyframe stand)
    refine_dir = work_dir / "refine_work"
    env = dict(os.environ)
    env["MUJOCO_GL"] = "osmesa"
    env["PYOPENGL_PLATFORM"] = "osmesa"
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["OMP_NUM_THREADS"] = "1"
    proc = subprocess.run(
        [
            sys.executable,
            str(HERE / "visual_refiner.py"),
            str(chosen_xml),
            str(real_video),
            str(refine_dir),
            "--keyframe",
            "stand",
        ],
        env=env,
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"visual_refiner failed: {proc.stderr or proc.stdout}")
    refine_rep = json.loads((refine_dir / "refine_report.json").read_text(encoding="utf-8"))
    final_src_xml = Path(refine_rep["candidate_xml"]) if refine_rep.get("accepted") else chosen_xml

    # 4. Freeze clean self-contained frozen_g1/ + SHA256SUMS
    frozen_info = freeze_g1_bundle(final_src_xml, work_dir / "assets", run_dir / "frozen_g1")

    # 5. Independent 2.0s gravity settle check directly on frozen_g1/scene.xml
    settle_rep = verify_g1_settle_2s(Path(frozen_info["scene_xml"]), seconds=2.0)

    recovery_rep: dict[str, Any] = {
        "run_dir": str(run_dir),
        "input_video": str(real_video),
        "source_probe_family": (build_rep.get("packaging") or {}).get("probe_family"),
        "hardware_route": hw_obj.get("route"),
        "recovered_family": "unitree_g1",
        "keyframe": "stand",
        "g1_xml_source": str(g1_xml),
        "removed_arm_bases": geom_info["arm_bases"],
        "removed_companion_geoms": chosen_removed_companion,
        "g1_base_xy": [round(float(chosen_xy[0]), 5), round(float(chosen_xy[1]), 5)],
        "g1_yaw_deg": round(math.degrees(yaw_rad), 3),
        "clearance_backoff_m": round(chosen_backoff_m, 3),
        "initial_clearance": chosen_clearance,
        "visual_refiner": refine_rep,
        "selected_xml_source": "visual_refiner_candidate" if refine_rep.get("accepted") else "g1_merged_base",
        "frozen_g1": frozen_info,
        "settle_2s": settle_rep,
        "overall_passed": bool(chosen_clearance.get("clearance_ok", False) and settle_rep.get("ok", False)),
    }
    (run_dir / "recovery_report.json").write_text(
        json.dumps(recovery_rep, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return recovery_rep


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("run_dir", type=Path, help="from_scratch_builder output directory to recover")
    ap.add_argument("--launcher-dir", type=Path, default=REG_ROOT / "launcher32")
    ap.add_argument("--g1-xml", type=Path, default=None)
    ap.add_argument("--force", "--force-g1", dest="force", action="store_true",
                    help="Explicitly force recovery to Menagerie unitree_g1 (e.g. when humanoid was misclassified as dual desktop arms)")
    args = ap.parse_args()

    rep = recover_g1_for_run(
        args.run_dir,
        launcher_dir=args.launcher_dir,
        g1_xml_override=args.g1_xml,
        force=args.force,
    )
    print(json.dumps(rep, indent=2, ensure_ascii=False))
    return 0 if rep.get("overall_passed") else 2


if __name__ == "__main__":
    raise SystemExit(main())
