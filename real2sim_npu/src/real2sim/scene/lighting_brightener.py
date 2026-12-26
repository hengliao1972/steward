#!/usr/bin/env python3
"""Pure-visual MuJoCo lighting brightener for v5_rescue scenes.

Lifts overly-dark Stage-2 headlight/light ambient floors so third-person `action_cam`
and `main_cam` renders look crisp and bright (comparable to 1217) while guaranteeing
BIT-FOR-BIT IDENTICAL physics (`qpos`, `qvel`, contacts, forces).

NEVER modifies any body, geom, joint, inertia, actuator, contact, option, or keyframe.
"""
from __future__ import annotations

import argparse
import re
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import mujoco as mj
import numpy as np


def _parse_rgb(val: str | None, default: tuple[float, float, float]) -> list[float]:
    if not val:
        return list(default)
    parts = [float(x) for x in val.strip().split()]
    if len(parts) < 3:
        return list(default)
    return parts[:3]


def _fmt_rgb(vals: list[float]) -> str:
    return " ".join(f"{max(0.0, min(1.0, v)):.4f}" for v in vals[:3])


def brighten_scene_xml_inplace(
    scene_xml: Path,
    *,
    min_headlight_ambient: float = 0.28,
    min_headlight_diffuse: float = 0.22,
    min_key_diffuse: float = 0.34,
    lift_g1_metal_min: float = 0.78,
    add_soft_fill: bool = True,
) -> dict[str, Any]:
    """Purely visual lighting & ambient floor lift on an MJCF XML file.

    Guarantees ZERO edits to physics elements (body/geom/joint/actuator/option/keyframe/contact).
    """
    tree = ET.parse(scene_xml)
    root = tree.getroot()

    # 1. Ensure <visual><headlight .../> meets bright ambient/diffuse floor
    visual = root.find("visual")
    if visual is None:
        visual = ET.SubElement(root, "visual")
    hl = visual.find("headlight")
    if hl is None:
        hl = ET.SubElement(visual, "headlight")
    old_amb = _parse_rgb(hl.get("ambient"), (0.1, 0.1, 0.1))
    old_dif = _parse_rgb(hl.get("diffuse"), (0.2, 0.2, 0.2))
    new_amb = [max(v, min_headlight_ambient) for v in old_amb]
    new_dif = [max(v, min_headlight_diffuse) for v in old_dif]
    hl.set("ambient", _fmt_rgb(new_amb))
    hl.set("diffuse", _fmt_rgb(new_dif))

    # 2. Lift overly-dim scene lights gently (preserve hue ratios)
    wb = root.find("worldbody")
    lights_lifted = 0
    if wb is not None:
        lights = list(wb.findall("light"))
        for idx, lg in enumerate(lights):
            dif = _parse_rgb(lg.get("diffuse"), (0.3, 0.3, 0.3))
            if idx == 0 and max(dif) < min_key_diffuse and max(dif) > 1e-4:
                scale = min_key_diffuse / max(dif)
                dif = [min(0.75, v * scale) for v in dif]
                lg.set("diffuse", _fmt_rgb(dif))
                lights_lifted += 1
        # Add one shadowless overhead/front-3/4 soft fill light if not already present
        if add_soft_fill and not any(lg.get("name") == "v5_visual_soft_fill" for lg in lights):
            fill = ET.Element(
                "light",
                {
                    "name": "v5_visual_soft_fill",
                    "directional": "true",
                    "dir": "-0.25 0.35 -0.90",
                    "diffuse": "0.1400 0.1400 0.1400",
                    "ambient": "0.0400 0.0400 0.0400",
                    "specular": "0.0150 0.0150 0.0150",
                    "castshadow": "false",
                },
            )
            wb.insert(0, fill)

    # 3. Gently brighten G1 dark metallic shell material (strictly visual <material>, never touches physics!)
    asset = root.find("asset")
    materials_lifted = 0
    if asset is not None:
        for mat in asset.findall("material"):
            name = (mat.get("name") or "").lower()
            if name in ("metal", "g1_metal", "robot_metal", "silver"):
                rgba = mat.get("rgba")
                if rgba:
                    parts = [float(x) for x in rgba.strip().split()]
                    if len(parts) == 4 and max(parts[:3]) < lift_g1_metal_min:
                        mx = max(1e-4, max(parts[:3]))
                        scale = lift_g1_metal_min / mx
                        parts = [min(0.92, parts[0] * scale), min(0.92, parts[1] * scale), min(0.92, parts[2] * scale), parts[3]]
                        mat.set("rgba", " ".join(f"{v:.4f}" for v in parts))
                        materials_lifted += 1

    tree.write(scene_xml, encoding="utf-8", xml_declaration=False)
    return {
        "old_headlight_ambient": old_amb,
        "new_headlight_ambient": new_amb,
        "old_headlight_diffuse": old_dif,
        "new_headlight_diffuse": new_dif,
        "lights_lifted": lights_lifted,
        "materials_lifted": materials_lifted,
    }


def verify_zero_physics_diff(orig_xml: Path, bright_xml: Path, steps: int = 50) -> dict[str, Any]:
    """Assert BIT-FOR-BIT identical physics between original and brightened XML."""
    m0 = mj.MjModel.from_xml_path(str(orig_xml))
    m1 = mj.MjModel.from_xml_path(str(bright_xml))
    d0 = mj.MjData(m0)
    d1 = mj.MjData(m1)
    if m0.nkey > 0:
        mj.mj_resetDataKeyframe(m0, d0, 0)
        mj.mj_resetDataKeyframe(m1, d1, 0)
    mj.mj_forward(m0, d0)
    mj.mj_forward(m1, d1)
    max_qpos_diff = 0.0
    max_qvel_diff = 0.0
    for _ in range(steps):
        mj.mj_step(m0, d0)
        mj.mj_step(m1, d1)
        max_qpos_diff = max(max_qpos_diff, float(np.max(np.abs(d0.qpos - d1.qpos))))
        max_qvel_diff = max(max_qvel_diff, float(np.max(np.abs(d0.qvel - d1.qvel))))
    bit_exact = (max_qpos_diff == 0.0) and (max_qvel_diff == 0.0)
    return {
        "bit_exact": bit_exact,
        "max_qpos_diff": max_qpos_diff,
        "max_qvel_diff": max_qvel_diff,
        "steps_checked": steps,
    }


def reaim_action_cam_if_offtarget(
    scene_xml: Path,
    target_point: tuple[float, float, float],
    cam_pos: tuple[float, float, float],
    *,
    fovy: float = 48.0,
) -> bool:
    """Purely visual: re-aim `<camera name="action_cam">` cleanly at `target_point` from `cam_pos`."""
    tree = ET.parse(scene_xml)
    root = tree.getroot()
    wb = root.find("worldbody")
    if wb is None:
        return False
    p = np.array(cam_pos, dtype=float)
    t = np.array(target_point, dtype=float)
    fwd = t - p
    fwd = fwd / max(1e-9, float(np.linalg.norm(fwd)))
    world_up = np.array([0.0, 0.0, 1.0])
    right = np.cross(fwd, world_up)
    if float(np.linalg.norm(right)) < 1e-6:
        right = np.array([1.0, 0.0, 0.0])
    right = right / float(np.linalg.norm(right))
    up = np.cross(right, fwd)
    up = up / float(np.linalg.norm(up))
    xyaxes = f"{right[0]:.6f} {right[1]:.6f} {right[2]:.6f} {up[0]:.6f} {up[1]:.6f} {up[2]:.6f}"
    pos_str = f"{p[0]:.5f} {p[1]:.5f} {p[2]:.5f}"
    cam = None
    for c in wb.findall("camera"):
        if c.get("name") == "action_cam":
            cam = c
            break
    if cam is None:
        cam = ET.SubElement(wb, "camera", {"name": "action_cam"})
    cam.set("pos", pos_str)
    cam.set("xyaxes", xyaxes)
    cam.set("fovy", f"{fovy:.1f}")
    tree.write(scene_xml, encoding="utf-8", xml_declaration=False)
    return True


def create_brightened_copy(src_scene_xml: Path, dst_scene_xml: Path) -> dict[str, Any]:
    """Write a brightened XML copy (handling read-only source dirs) and verify bit-exact physics."""
    import os
    dst_scene_xml.parent.mkdir(parents=True, exist_ok=True)
    if dst_scene_xml.exists():
        os.chmod(dst_scene_xml, 0o644)
    shutil.copyfile(src_scene_xml, dst_scene_xml)
    os.chmod(dst_scene_xml, 0o644)
    info = brighten_scene_xml_inplace(dst_scene_xml)
    diff = verify_zero_physics_diff(src_scene_xml, dst_scene_xml, steps=50)
    if not diff["bit_exact"]:
        raise RuntimeError(f"Physics diff detected after lighting brighten: {diff}")
    return {"lighting": info, "physics_check": diff}


def create_brightened_scene_dir(src_scene_dir: Path, dst_scene_dir: Path) -> dict[str, Any]:
    """Create a lightweight symlinked scene dir with a brightened scene.xml and verify bit-exact physics."""
    import os
    if dst_scene_dir.exists():
        shutil.rmtree(dst_scene_dir)
    dst_scene_dir.mkdir(parents=True, exist_ok=True)
    for item in src_scene_dir.iterdir():
        if item.name == "scene.xml":
            continue
        os.symlink(item.resolve(), dst_scene_dir / item.name)
    return create_brightened_copy(src_scene_dir / "scene.xml", dst_scene_dir / "scene.xml")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("src_xml", type=Path)
    ap.add_argument("dst_xml", type=Path)
    args = ap.parse_args()
    import json
    print(json.dumps(create_brightened_copy(args.src_xml, args.dst_xml), indent=2))
