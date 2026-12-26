#!/usr/bin/env python3
"""v5_rescue P0-2 General Asset Tool: Official Unitree G1 Dex3/Rubber -> Dex1 Parallel Gripper Swapper.

100% general across ANY Unitree G1 MJCF scene:
  - Supports both unprefixed (`pelvis`, `left_wrist_yaw_link`) and prefixed (`g1_pelvis`, `g1_left_wrist_yaw_link`).
  - Preserves ALL extra scene bodies, free objects, AND extra scene actuators (e.g. motorized conveyor rollers!).
  - Localizes hardcoded external absolute file paths into portable relative paths when the files exist locally.
  - Preserves exact compiled derivative damping (`kv = -old.actuator(name).biasprm[2]`) on all non-hand
    position actuators so the hand mass change never silently retunes leg/arm damping via `dampratio`.
  - Remaps all existing keyframes (`qpos`, `qvel`, `ctrl`) seamlessly and verifies compiled `hand_type == "dex1"`.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import mujoco as mj
import numpy as np

V5_ROOT = Path(__file__).resolve().parents[1]
from real2sim.scene.embodiment_and_feasibility import discover_robot_spec, inspect_scene_feasibility  # noqa: E402

DEFAULT_DEX1_ORIGIN = Path(
    os.environ.get("REAL2SIM_DEX1_ORIGIN", str(Path(tempfile.gettempdir()) / "real2sim_dex1_origin"))
)
DEX1_URDF_NAME = "g1_29dof_mode_15_with_dex1_1.urdf"
SIDES = ("left", "right")


def _sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def _localize_portable_paths(root: ET.Element, scene_dir: Path) -> int:
    """Rewrite absolute `file="..."` attributes whose basename already exists in `scene_dir` or `scene_dir/assets`."""
    rewritten = 0
    for el in root.iter():
        f = el.get("file")
        if not f or not f.startswith("/"):
            continue
        bn = Path(f).name
        if (scene_dir / "assets" / bn).is_file():
            el.set("file", f"assets/{bn}")
            rewritten += 1
        elif (scene_dir / bn).is_file():
            el.set("file", bn)
            rewritten += 1
    return rewritten


def _urdf_link(urdf_root: ET.Element, name: str) -> ET.Element:
    el = urdf_root.find(f'link[@name="{name}"]')
    if el is None:
        raise ValueError(f"Missing URDF link: {name}")
    return el


def _urdf_pos(node: ET.Element) -> str:
    origin = node.find("origin")
    if origin is None:
        return "0 0 0"
    rpy = (origin.get("rpy") or "0 0 0").strip()
    if rpy != "0 0 0":
        raise ValueError(f"Unsupported non-zero URDF origin rpy={rpy!r}")
    return origin.get("xyz") or "0 0 0"


def _urdf_inertia(link_node: ET.Element) -> dict[str, str]:
    src = link_node.find("inertial")
    if src is None:
        raise ValueError(f"Missing inertial on URDF link {link_node.get('name')}")
    in_el = src.find("inertia")
    vals = " ".join(in_el.attrib[k] for k in ("ixx", "iyy", "izz", "ixy", "ixz", "iyz"))
    return {
        "pos": _urdf_pos(src),
        "mass": src.find("mass").attrib["value"],
        "fullinertia": vals,
    }


def _ensure_child(root: ET.Element, tag: str) -> ET.Element:
    el = root.find(tag)
    if el is None:
        el = ET.SubElement(root, tag)
    return el


def _remove_old_hand(root: ET.Element, urdf_root: ET.Element, side: str, prefix: str) -> tuple[ET.Element, set[str], set[str]]:
    wname_bare = f"{side}_wrist_yaw_link"
    wname = f"{prefix}{wname_bare}"
    wrist = root.find(f'.//body[@name="{wname}"]')
    if wrist is None:
        raise ValueError(f"Cannot find wrist body {wname!r} in scene XML")

    old_joints: set[str] = set()
    old_meshes: set[str] = set()
    for part in list(wrist):
        if part.tag == "body":
            # Remove child hand link subtrees (Dex3 fingers / palm / rubber hand children)
            bn = (part.get("name") or "").lower()
            if f"{side}_hand" in bn or f"{side}_dex" in bn or "finger" in bn or "thumb" in bn or "palm" in bn:
                old_joints.update(j.attrib["name"] for j in part.iter("joint") if "name" in j.attrib)
                old_meshes.update(g.attrib["mesh"] for g in part.iter("geom") if "mesh" in g.attrib)
                wrist.remove(part)
        elif part.tag == "geom":
            mesh = part.get("mesh") or ""
            m_low = mesh.lower()
            if mesh != wname and (f"{side}_hand" in m_low or f"{side}_rubber_hand" in m_low or f"{side}_dex" in m_low):
                old_meshes.add(mesh)
                wrist.remove(part)

    # Remove old hand actuators (leaving ALL other actuators e.g. legs/arms/conveyor untouched!)
    for actuators in root.findall("actuator"):
        for a in list(actuators):
            if a.get("joint") in old_joints:
                actuators.remove(a)

    # Remove unused old hand meshes from <asset> if no other geom references them
    still_used_meshes = {g.get("mesh") for g in root.iter("geom") if g.get("mesh")}
    for asset in root.findall("asset"):
        for mesh in list(asset.findall("mesh")):
            mname = mesh.get("name")
            if mname in old_meshes and mname not in still_used_meshes:
                asset.remove(mesh)

    # Restore bare wrist inertial from official URDF
    mass_el = wrist.find("inertial")
    if mass_el is not None:
        mass_el.attrib.clear()
        mass_el.attrib.update(_urdf_inertia(_urdf_link(urdf_root, wname_bare)))

    return wrist, old_joints, old_meshes


def _append_dex1_tree(
    root: ET.Element,
    parent_body: ET.Element,
    urdf_parent_name: str,
    urdf_root: ET.Element,
    out_scene_dir: Path,
    origin_dir: Path,
    prefix: str,
    added_finger_joints: list[str],
    added_finger_actuators: list[str],
) -> None:
    asset_el = _ensure_child(root, "asset")
    act_el = _ensure_child(root, "actuator")
    existing_meshes = {m.get("name") for m in asset_el.findall("mesh")}

    for joint in urdf_root.findall("joint"):
        if joint.find("parent").get("link") != urdf_parent_name:
            continue
        child_bare = joint.find("child").attrib["link"]
        if "_dex1_" not in child_bare:
            continue
        child_name = f"{prefix}{child_bare}"
        src_link = _urdf_link(urdf_root, child_bare)
        body = ET.SubElement(parent_body, "body", name=child_name, pos=_urdf_pos(joint), childclass="dex22")
        ET.SubElement(body, "inertial", **_urdf_inertia(src_link))
        is_base = joint.get("type") == "fixed"
        if not is_base:
            if joint.get("type") != "prismatic":
                raise ValueError(f"Expected prismatic Dex1 finger joint on {child_bare}, got {joint.get('type')}")
            jname = f"{prefix}{joint.attrib['name']}"
            limit = joint.find("limit")
            bounds = f"{limit.get('lower')} {limit.get('upper')}"
            force = limit.get("effort")
            ET.SubElement(
                body, "joint",
                name=jname, type="slide", axis=joint.find("axis").attrib["xyz"],
                range=bounds, limited="true", armature="0", frictionloss="0",
            )
            ET.SubElement(
                act_el, "position",
                name=jname, joint=jname, kp="3500", kv="35",
                ctrllimited="true", ctrlrange=bounds,
                forcelimited="true", forcerange=f"-{force} {force}",
            )
            added_finger_joints.append(jname)
            added_finger_actuators.append(jname)

        for tag in ("visual", "collision"):
            geom = src_link.find(tag)
            if geom is None:
                continue
            fname = Path(geom.find("geometry/mesh").attrib["filename"]).name
            src_stl = origin_dir / fname
            if not src_stl.is_file():
                raise FileNotFoundError(f"Missing official Dex1 STL: {src_stl}")
            raw_bytes = src_stl.read_bytes()
            rel = f"assets/{_sha256_bytes(raw_bytes)}.stl"
            dst_stl = out_scene_dir / rel
            dst_stl.parent.mkdir(parents=True, exist_ok=True)
            if not dst_stl.exists():
                dst_stl.write_bytes(raw_bytes)
            meshname = f"dex22_{Path(fname).stem}"
            if meshname not in existing_meshes:
                ET.SubElement(asset_el, "mesh", name=meshname, file=rel)
                existing_meshes.add(meshname)
            if tag == "visual":
                attrs = dict(
                    group="2", contype="0", conaffinity="0", density="0",
                    rgba="0.93 0.94 0.96 1" if is_base else "0.095 0.1 0.115 1",
                )
            else:
                # High-friction rubber finger pad contact matching real Dex1 parallel gripper
                attrs = dict(
                    group="3", contype="1", conaffinity="1", rgba="0.3 0.6 0.8 0",
                    friction="1.2 0.02 0.002", condim="4",
                )
            ET.SubElement(body, "geom", name=f"{child_name}_{tag}", type="mesh", mesh=meshname, pos=_urdf_pos(geom), **attrs)

        if is_base:
            _append_dex1_tree(
                root, body, child_bare, urdf_root, out_scene_dir, origin_dir,
                prefix, added_finger_joints, added_finger_actuators,
            )


def swap_g1_to_dex1(
    src_frozen_dir: Path,
    dst_frozen_dir: Path,
    *,
    origin_dir: Path | None = None,
) -> dict[str, Any]:
    """Copy `src_frozen_dir` -> `dst_frozen_dir`, localize portable paths, swap G1 hands to official Dex1,
    preserve explicit compiled `kv` damping & all non-hand joints/actuators/keyframes, and verify."""
    resolved_origin = (
        Path(origin_dir).expanduser().resolve()
        if origin_dir is not None
        else Path(os.environ.get("REAL2SIM_DEX1_ORIGIN", str(DEFAULT_DEX1_ORIGIN))).expanduser().resolve()
    )
    src_frozen_dir = src_frozen_dir.resolve()
    dst_frozen_dir = dst_frozen_dir.resolve()
    if dst_frozen_dir == src_frozen_dir or dst_frozen_dir in src_frozen_dir.parents or src_frozen_dir in dst_frozen_dir.parents:
        raise ValueError("Refusing overlapping or in-place swap on frozen scene directory")
    if dst_frozen_dir.exists():
        for r, ds, fs in os.walk(dst_frozen_dir):
            os.chmod(r, 0o755)
            for fn in fs:
                os.chmod(os.path.join(r, fn), 0o644)
        shutil.rmtree(dst_frozen_dir)
    shutil.copytree(src_frozen_dir, dst_frozen_dir, symlinks=False)
    for r, ds, fs in os.walk(dst_frozen_dir):
        os.chmod(r, 0o755)
        for fn in fs:
            os.chmod(os.path.join(r, fn), 0o644)

    scene_xml = dst_frozen_dir / "scene.xml"
    tree = ET.parse(scene_xml)
    root = tree.getroot()
    n_localized = _localize_portable_paths(root, dst_frozen_dir)
    tree.write(scene_xml, encoding="utf-8", xml_declaration=True)

    # Compile localized original model to extract exact compiled damping & keyframe state
    old_m = mj.MjModel.from_xml_path(str(scene_xml))
    old_d = mj.MjData(old_m)
    old_spec = discover_robot_spec(old_m, old_d)
    if old_spec.embodiment != "unitree_g1":
        raise ValueError(f"Expected unitree_g1, got {old_spec.embodiment}")
    if old_spec.hand_type == "dex1":
        rep = inspect_scene_feasibility(scene_xml, settle_s=0.5)
        return {"status": "ALREADY_DEX1", "localized_paths": n_localized, "feasibility": rep.__dict__}

    prefix = old_spec.prefix
    urdf_path = resolved_origin / DEX1_URDF_NAME
    if not urdf_path.is_file():
        raise FileNotFoundError(
            f"Official Dex1 URDF not found at {urdf_path}. Set --dex1-origin or REAL2SIM_DEX1_ORIGIN."
        )
    urdf_root = ET.parse(urdf_path).getroot()

    # Ensure <default class="dex22"/> exists
    def_el = _ensure_child(root, "default")
    if def_el.find('default[@class="dex22"]') is None:
        ET.SubElement(def_el, "default", {"class": "dex22"})

    removed_joints: set[str] = set()
    added_finger_joints: list[str] = []
    added_finger_actuators: list[str] = []
    for side in SIDES:
        wrist, rj, _ = _remove_old_hand(root, urdf_root, side, prefix)
        removed_joints |= rj
        _append_dex1_tree(
            root, wrist, f"{side}_wrist_yaw_link", urdf_root, dst_frozen_dir, resolved_origin,
            prefix, added_finger_joints, added_finger_actuators,
        )

    added_set = set(added_finger_joints)
    # Preserve exact compiled derivative damping (kv) on all surviving non-hand position actuators!
    for a in root.findall("actuator/position"):
        jname = a.get("joint")
        aname = a.get("name")
        if jname not in added_set and aname:
            try:
                old_act = old_m.actuator(aname)
                a.attrib.pop("dampratio", None)
                a.set("kv", str(-float(old_act.biasprm[2])))
            except KeyError:
                pass

    # Strip keyframes briefly to compile new model and compute exact joint/actuator address mappings
    kf_blocks = list(root.findall("keyframe"))
    for blk in kf_blocks:
        root.remove(blk)
    tree.write(scene_xml, encoding="utf-8", xml_declaration=True)
    new_m_nokey = mj.MjModel.from_xml_path(str(scene_xml))

    # Build exact qpos / qvel / ctrl remapping tables across ALL surviving joints & actuators
    old_j_idx = [j for j in range(old_m.njnt) if (mj.mj_id2name(old_m, mj.mjtObj.mjOBJ_JOINT, j) or "") not in removed_joints]
    new_j_idx = [j for j in range(new_m_nokey.njnt) if (mj.mj_id2name(new_m_nokey, mj.mjtObj.mjOBJ_JOINT, j) or "") not in added_set]
    if len(old_j_idx) != len(new_j_idx):
        raise ValueError(f"Surviving joint count mismatch: {len(old_j_idx)} vs {len(new_j_idx)}")

    old_qadr = np.r_[old_m.jnt_qposadr, old_m.nq]
    new_qadr = np.r_[new_m_nokey.jnt_qposadr, new_m_nokey.nq]
    old_vadr = np.r_[old_m.jnt_dofadr, old_m.nv]
    new_vadr = np.r_[new_m_nokey.jnt_dofadr, new_m_nokey.nv]
    qmap: list[tuple[int, int]] = []
    vmap: list[tuple[int, int]] = []
    for oi, ni in zip(old_j_idx, new_j_idx, strict=True):
        on = mj.mj_id2name(old_m, mj.mjtObj.mjOBJ_JOINT, oi)
        nn = mj.mj_id2name(new_m_nokey, mj.mjtObj.mjOBJ_JOINT, ni)
        if on != nn:
            raise ValueError(f"Joint alignment mismatch: {on} vs {nn}")
        qmap.extend(zip(range(int(old_qadr[oi]), int(old_qadr[oi + 1])), range(int(new_qadr[ni]), int(new_qadr[ni + 1])), strict=True))
        vmap.extend(zip(range(int(old_vadr[oi]), int(old_vadr[oi + 1])), range(int(new_vadr[ni]), int(new_vadr[ni + 1])), strict=True))

    old_act_by_name = {(mj.mj_id2name(old_m, mj.mjtObj.mjOBJ_ACTUATOR, a) or ""): a for a in range(old_m.nu)}
    umap: list[tuple[int, int]] = []
    for na in range(new_m_nokey.nu):
        nm = mj.mj_id2name(new_m_nokey, mj.mjtObj.mjOBJ_ACTUATOR, na) or ""
        if nm in added_set:
            continue
        if nm not in old_act_by_name:
            raise ValueError(f"New actuator {nm!r} missing from old model")
        umap.append((old_act_by_name[nm], na))

    # Re-attach remapped keyframes
    for blk in kf_blocks:
        root.append(blk)
    for ki, key in enumerate(root.findall("keyframe/key")):
        for attr, tbl, sz in (
            ("qpos", qmap, new_m_nokey.nq),
            ("qvel", vmap, new_m_nokey.nv),
            ("ctrl", umap, new_m_nokey.nu),
        ):
            if attr not in key.attrib:
                continue
            src_arr = getattr(old_m, f"key_{attr}")[ki]
            dst_arr = np.zeros(sz, dtype=np.float64)
            for u, v in tbl:
                dst_arr[v] = src_arr[u]
            key.set(attr, " ".join(f"{x:.8g}" for x in dst_arr.tolist()))

    tree.write(scene_xml, encoding="utf-8", xml_declaration=True)
    final_m = mj.MjModel.from_xml_path(str(scene_xml))
    final_d = mj.MjData(final_m)
    new_spec = discover_robot_spec(final_m, final_d)
    if new_spec.hand_type != "dex1":
        raise RuntimeError(f"Dex1 swap verification failed: discovered hand_type={new_spec.hand_type}")
    feas = inspect_scene_feasibility(scene_xml, settle_s=0.5)
    return {
        "status": "SWAPPED_TO_DEX1",
        "localized_paths": n_localized,
        "old_nu": int(old_m.nu),
        "new_nu": int(final_m.nu),
        "removed_joints": sorted(removed_joints),
        "added_finger_joints": added_finger_joints,
        "new_hand_type": new_spec.hand_type,
        "feasible_after_swap": feas.feasible_for_teacher,
        "t0_max_pen_mm": feas.t0_max_pen_mm,
        "settle_max_pen_mm": feas.settle_max_pen_mm,
        "block_reasons": feas.block_reasons,
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("src_frozen_dir", type=Path)
    ap.add_argument("dst_frozen_dir", type=Path)
    args = ap.parse_args()
    print(json.dumps(swap_g1_to_dex1(args.src_frozen_dir, args.dst_frozen_dir), indent=2))
