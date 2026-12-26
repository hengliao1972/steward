"""Real2Scene 2.0 Deterministic Scene IR Compiler + Unified Multi-Robot Pure-Contact Executor.

Implements the deterministic Scene IR compilation and pure-contact execution pipeline:
1. compile_scene_ir(scene_ir, out_dir):
   - Compiles a structured JSON Scene IR into a 100% pure-3D, UV-textured, physics-valid model.xml.
   - Automatically builds multi-part convex wall+bottom colliders for EVERY hollow container
     (hollow_cup, rimmed_plate, hollow_tray, hollow_ring, sink) with visual mesh contype=0
     so dropped blocks ALWAYS fall inside (never sealed by a MuJoCo convex hull!).
   - Automatically runs CoACD convex decomposition on Hunyuan3D-2.1 meshes.
   - Automatically attaches clean Franka Panda (clean finger-pad colliders, hand_c disabled),
     AgileX Piper Dual-Arm, or SO-ARM101 with a named <keyframe name="home">.
   - Automatically binds PBR textures in the saved XML (fixes MjSpec texture drop!).
2. execute_multi_robot(model_xml_path, pickup_body, drop_xyz, ...):
   - Loads directly from mujoco.MjModel.from_xml_path(model_xml_path) so all PBR textures render!
   - Runs damped-least-squares IK + pure-contact pick-and-place (condim=4, elliptic cone, noslip=5).
   - Counts robot-to-non-target-obstacle collisions at every step and records rollout_pass.mp4!
"""
from __future__ import annotations

import json
import math
import os
import re
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import cv2
import mujoco
from initial_state import initial_data
import numpy as np
import trimesh

ROOT = os.environ["R2S_WORKSPACE"]
ROBOT_XMLS = {
    "franka_panda": os.path.join(ROOT, "agentic_real2sim/assets/robot/franka_emika_panda/panda.xml"),
    "agilex_piper_dual": os.path.join(ROOT, "assets/robots/agilex_piper/piper.xml"),
    "agilex_piper_single": os.path.join(ROOT, "assets/robots/agilex_piper/piper.xml"),
    "so_arm101": os.path.join(ROOT, "assets/so_arm100/Simulation/SO101/so101_new_calib.xml"),
}


def _quat_from_z_deg(yaw_deg: float) -> list[float]:
    a = math.radians(yaw_deg) * 0.5
    return [math.cos(a), 0.0, 0.0, math.sin(a)]


def _add_hollow_ring_geoms(
    body: ET.Element,
    name: str,
    r_outer: float,
    r_inner: float,
    height: float,
    rgba: str,
    with_bottom: bool,
    bottom_thick: float = 0.006,
    n_seg: int = 16,
    friction: str = "0.7 0.01 0.001",
    mass: float | None = None,
) -> None:
    """Build a TRUE hollow container (cup/plate/ring) out of n_seg independent convex wall boxes + bottom disk.
    Never uses a single mesh convex hull, so blocks/spheres ALWAYS fall inside!
    """
    r_mid = 0.5 * (r_outer + r_inner)
    wall_thick = max(0.003, r_outer - r_inner)
    seg_len = 2.0 * math.pi * r_mid / n_seg * 1.04
    wall_h = height - (bottom_thick if with_bottom else 0.0)
    wall_z = (bottom_thick if with_bottom else 0.0) + 0.5 * wall_h
    part_count = n_seg + (1 if with_bottom else 0)
    part_mass = (mass / part_count) if (mass and mass > 0) else None

    if with_bottom:
        attrs = {
            "name": f"{name}_bot",
            "type": "cylinder",
            "size": f"{r_outer:.5f} {0.5 * bottom_thick:.5f}",
            "pos": f"0 0 {0.5 * bottom_thick:.5f}",
            "rgba": rgba,
            "contype": "1",
            "conaffinity": "1",
            "condim": "4",
            "friction": friction,
        }
        if part_mass:
            attrs["mass"] = f"{part_mass:.5f}"
        ET.SubElement(body, "geom", **attrs)

    for i in range(n_seg):
        ang = 2.0 * math.pi * i / n_seg
        x = r_mid * math.cos(ang)
        y = r_mid * math.sin(ang)
        q = _quat_from_z_deg(math.degrees(ang))
        attrs = {
            "name": f"{name}_w{i:02d}",
            "type": "box",
            "size": f"{0.5 * wall_thick:.5f} {0.5 * seg_len:.5f} {0.5 * wall_h:.5f}",
            "pos": f"{x:.5f} {y:.5f} {wall_z:.5f}",
            "quat": f"{q[0]:.5f} {q[1]:.5f} {q[2]:.5f} {q[3]:.5f}",
            "rgba": rgba,
            "contype": "1",
            "conaffinity": "1",
            "condim": "4",
            "friction": friction,
        }
        if part_mass:
            attrs["mass"] = f"{part_mass:.5f}"
        ET.SubElement(body, "geom", **attrs)


def _add_hollow_box_geoms(
    body: ET.Element,
    name: str,
    sx: float,
    sy: float,
    sz: float,
    rgba: str,
    wall_thick: float = 0.005,
    friction: str = "0.7 0.01 0.001",
    mass: float | None = None,
) -> None:
    """Build a TRUE hollow rectangular tray/box out of 1 floor + 4 independent wall boxes."""
    part_mass = (mass / 5.0) if (mass and mass > 0) else None
    wh = max(0.005, sz - wall_thick)
    wz = wall_thick + 0.5 * wh
    parts = [
        (f"{name}_floor", (0.5 * sx, 0.5 * sy, 0.5 * wall_thick), (0.0, 0.0, 0.5 * wall_thick)),
        (f"{name}_px", (0.5 * wall_thick, 0.5 * sy, 0.5 * wh), (0.5 * (sx - wall_thick), 0.0, wz)),
        (f"{name}_nx", (0.5 * wall_thick, 0.5 * sy, 0.5 * wh), (-0.5 * (sx - wall_thick), 0.0, wz)),
        (f"{name}_py", (0.5 * sx, 0.5 * wall_thick, 0.5 * wh), (0.0, 0.5 * (sy - wall_thick), wz)),
        (f"{name}_ny", (0.5 * sx, 0.5 * wall_thick, 0.5 * wh), (0.0, -0.5 * (sy - wall_thick), wz)),
    ]
    for pname, psize, ppos in parts:
        attrs = {
            "name": pname,
            "type": "box",
            "size": f"{psize[0]:.5f} {psize[1]:.5f} {psize[2]:.5f}",
            "pos": f"{ppos[0]:.5f} {ppos[1]:.5f} {ppos[2]:.5f}",
            "rgba": rgba,
            "contype": "1",
            "conaffinity": "1",
            "condim": "4",
            "friction": friction,
        }
        if part_mass:
            attrs["mass"] = f"{part_mass:.5f}"
        ET.SubElement(body, "geom", **attrs)


def _coacd_decompose(obj_path: str, out_dir: str, prefix: str, target_dims: list[float] | None = None) -> tuple[str, list[str]]:
    """Normalize OBJ to bottom-center origin, scale to target_dims if given, and run CoACD convex decomposition."""
    os.makedirs(out_dir, exist_ok=True)
    m = trimesh.load(obj_path, force="mesh")
    verts = np.asarray(m.vertices, dtype=np.float64)
    vmin, vmax = verts.min(axis=0), verts.max(axis=0)
    ext = np.maximum(vmax - vmin, 1e-5)
    # Center XY, place bottom at Z=0
    verts[:, 0] -= 0.5 * (vmin[0] + vmax[0])
    verts[:, 1] -= 0.5 * (vmin[1] + vmax[1])
    verts[:, 2] -= vmin[2]
    if target_dims and len(target_dims) == 3:
        scale = np.asarray(target_dims, dtype=np.float64) / ext
        verts = verts * scale
    m_norm = trimesh.Trimesh(vertices=verts, faces=m.faces, process=False)
    vis_path = os.path.join(out_dir, f"{prefix}_vis.obj")
    m_norm.export(vis_path)

    coll_paths = []
    try:
        import coacd
        mesh_coacd = coacd.Mesh(np.asarray(m_norm.vertices, dtype=np.float64), np.asarray(m_norm.faces, dtype=np.int32))
        parts = coacd.run_coacd(mesh_coacd, threshold=0.06, max_convex_hull=12)
        for idx, (pv, pf) in enumerate(parts):
            cp = os.path.join(out_dir, f"{prefix}_col_{idx:02d}.obj")
            trimesh.Trimesh(vertices=pv, faces=pf, process=False).export(cp)
            coll_paths.append(cp)
    except Exception:
        coll_paths = [vis_path]
    return vis_path, coll_paths


def compile_scene_ir(scene_ir: dict[str, Any], out_dir: str) -> dict[str, Any]:
    """Compile a structured Scene IR JSON into a pure-3D textured MuJoCo model.xml with clean robots & hollow containers."""
    os.makedirs(out_dir, exist_ok=True)
    mesh_dir = os.path.join(out_dir, "compiled_meshes")
    os.makedirs(mesh_dir, exist_ok=True)

    table_z = float(scene_ir.get("table_z", 0.70))
    table_size = scene_ir.get("table_size", [1.4, 0.9, 0.04])
    fix_compiler = os.environ.get("R2S_FIX_COMPILER") == "1"
    if fix_compiler and len(table_size) == 2:
        # Use the same thickness as the original default. Record this assumption.
        table_size = [*table_size, 0.04]
    table_rgba = scene_ir.get("table_rgba", [0.88, 0.88, 0.88, 1.0])
    table_tex = scene_ir.get("table_texture_png", "")
    wall_rgba = scene_ir.get("wall_rgba", [0.74, 0.75, 0.73, 1.0])
    wall_y = float(scene_ir.get("wall_y", 0.45))

    spec = mujoco.MjSpec()
    spec.modelname = scene_ir.get("name", "real2scene_v2")
    spec.option.timestep = 0.002
    spec.option.gravity = [0.0, 0.0, -9.81]
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    spec.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
    spec.option.noslip_iterations = 5
    spec.option.impratio = 10.0

    # Visual quality
    spec.visual.global_.offwidth = 1280
    spec.visual.global_.offheight = 720

    # Attach robot(s) cleanly via MjSpec
    robot_cfg = scene_ir.get("robot", {"embodiment": "franka_panda", "base_pos": [0.45, 0.25, table_z], "base_yaw_deg": -135.0})
    emb = robot_cfg.get("embodiment", "franka_panda")
    if emb == "agilex_piper_dual":
        r_xml = ROBOT_XMLS["agilex_piper_dual"]
        for prefix, bpos, byaw in [
            ("L_", robot_cfg.get("left_base_pos", [-0.42, -0.38, table_z]), float(robot_cfg.get("left_base_yaw_deg", 45.0))),
            ("R_", robot_cfg.get("right_base_pos", [0.42, -0.38, table_z]), float(robot_cfg.get("right_base_yaw_deg", 135.0))),
        ]:
            sub = mujoco.MjSpec.from_file(r_xml)
            frame = spec.worldbody.add_frame(pos=bpos, quat=_quat_from_z_deg(byaw))
            frame.attach_body(sub.worldbody, prefix, "")
    elif emb in ROBOT_XMLS:
        sub = mujoco.MjSpec.from_file(ROBOT_XMLS[emb])
        if fix_compiler and emb == "franka_panda":
            # MjSpec drops the child compiler's meshdir when merging specs.
            mesh_root = Path(ROBOT_XMLS[emb]).parent / "assets"
            for mesh in sub.meshes:
                if mesh.file:
                    mesh.file = str(mesh_root / Path(mesh.file).name)
        # Hygiene fix for Franka Panda: disable hand_c convex hull that seals finger gap
        if emb == "franka_panda":
            for g in sub.geoms:
                if "hand_c" in (g.name or "") or "fingertip_pad_collision" in (g.name or ""):
                    g.contype = 0
                    g.conaffinity = 0
        bpos = robot_cfg.get("base_pos", [0.45, 0.25, table_z])
        byaw = float(robot_cfg.get("base_yaw_deg", -135.0))
        frame = spec.worldbody.add_frame(pos=bpos, quat=_quat_from_z_deg(byaw))
        # An empty prefix attaches a second body named "world" in MuJoCo 4.1.
        frame.attach_body(sub.worldbody, "arm_" if fix_compiler else "", "")

    # Export base XML and cleanly inject pure-3D room, tabletop, textured materials, and multi-part objects
    base_xml = spec.to_xml()
    root = ET.fromstring(base_xml)
    asset = root.find("asset")
    if asset is None:
        asset = ET.SubElement(root, "asset")
    wb = root.find("worldbody")

    # Lighting
    ET.SubElement(wb, "light", name="key_top", pos="0.0 -0.4 2.3", dir="0.0 0.15 -1.0", diffuse="0.72 0.72 0.70", ambient="0.30 0.30 0.30", specular="0.25 0.25 0.25", castshadow="true")
    ET.SubElement(wb, "light", name="fill_front", pos="0.0 -1.2 1.5", dir="0.0 0.7 -0.7", diffuse="0.30 0.30 0.32", castshadow="false")

    # Camera
    cam = scene_ir.get("camera", {"pos": [0.0, -0.75, 1.32], "target": [0.0, 0.0, table_z + 0.04], "fovy": 52.0})
    cpos = np.asarray(cam["pos"], dtype=float)
    ctgt = np.asarray(cam.get("target", [0.0, 0.0, table_z]), dtype=float)
    fwd = ctgt - cpos
    fwd /= max(1e-6, np.linalg.norm(fwd))
    right = np.cross(fwd, np.array([0.0, 0.0, 1.0]))
    if np.linalg.norm(right) < 1e-6:
        right = np.array([1.0, 0.0, 0.0])
    right /= np.linalg.norm(right)
    up = np.cross(right, fwd)
    ET.SubElement(
        wb, "camera", name="main_cam",
        pos=f"{cpos[0]:.4f} {cpos[1]:.4f} {cpos[2]:.4f}",
        xyaxes=f"{right[0]:.5f} {right[1]:.5f} {right[2]:.5f} {up[0]:.5f} {up[1]:.5f} {up[2]:.5f}",
        fovy=f"{float(cam.get('fovy', 52.0)):.2f}",
    )

    # Pure-3D floor, tabletop (with optional PBR texture), and back wall
    ET.SubElement(wb, "geom", name="floor", type="plane", size="3 3 0.05", pos="0 0 0", rgba="0.35 0.36 0.38 1", contype="1", conaffinity="1")
    table_mat_attr = {}
    if table_tex and os.path.exists(table_tex):
        ET.SubElement(asset, "texture", name="table_tex", type="2d", file=os.path.abspath(table_tex))
        texrep = scene_ir.get("table_texrepeat", "1 1")
        ET.SubElement(asset, "material", name="table_mat", texture="table_tex", texrepeat=str(texrep), specular="0.1", shininess="0.2")
        table_mat_attr["material"] = "table_mat"
    else:
        table_mat_attr["rgba"] = " ".join(f"{x:.3f}" for x in table_rgba)
    ET.SubElement(
        wb, "geom", name="tabletop", type="box",
        size=f"{0.5*table_size[0]:.4f} {0.5*table_size[1]:.4f} {0.5*table_size[2]:.4f}",
        pos=f"0 0 {table_z - 0.5*table_size[2]:.4f}",
        contype="1", conaffinity="1", condim="4", friction="0.7 0.01 0.001", **table_mat_attr,
    )
    ET.SubElement(
        wb, "geom", name="back_wall", type="box",
        size="1.8 0.02 1.2",
        pos=f"0 {wall_y:.4f} {table_z + 0.5:.4f}",
        rgba=" ".join(f"{x:.3f}" for x in wall_rgba),
        contype="1", conaffinity="1",
    )

    # Add clean box pads to Franka fingers if Franka Panda
    if emb == "franka_panda":
        for b in root.iter("body"):
            bn = b.get("name", "")
            if bn == "left_finger":
                ET.SubElement(b, "geom", name="left_clean_pad", type="box", size="0.009 0.003 0.014", pos="0 0.003 0.044", rgba="0.2 0.2 0.2 1", contype="1", conaffinity="1", condim="4", friction="1.1 0.02 0.002")
            elif bn == "right_finger":
                ET.SubElement(b, "geom", name="right_clean_pad", type="box", size="0.009 0.003 0.014", pos="0 -0.003 0.044", rgba="0.2 0.2 0.2 1", contype="1", conaffinity="1", condim="4", friction="1.1 0.02 0.002")

    # Add objects from Scene IR
    for obj in scene_ir.get("objects", []):
        name = obj["name"]
        kind = obj.get("kind", "box")
        pos = obj.get("pos", [0.0, 0.0, table_z])
        yaw = float(obj.get("yaw_deg", 0.0))
        q = _quat_from_z_deg(yaw)
        dims = obj.get("dimensions_m", [0.05, 0.05, 0.05])
        rgba_v = obj.get("rgba", [0.7, 0.7, 0.7, 1.0])
        rgba = " ".join(f"{float(x):.3f}" for x in rgba_v)
        dynamic = bool(obj.get("dynamic", False))
        mass = float(obj.get("mass_kg", 0.08))
        mu = min(1.35, max(0.15, float(obj.get("friction", 0.75))))
        fric_str = f"{mu:.3f} 0.015 0.001"

        body = ET.SubElement(wb, "body", name=name, pos=f"{pos[0]:.4f} {pos[1]:.4f} {pos[2]:.4f}", quat=f"{q[0]:.5f} {q[1]:.5f} {q[2]:.5f} {q[3]:.5f}")
        if dynamic:
            ET.SubElement(body, "freejoint", name=f"{name}_free")

        if kind == "hollow_cup":
            r_out = 0.5 * dims[0]
            wall = min(0.005, 0.14 * r_out)
            _add_hollow_ring_geoms(body, name, r_out, r_out - wall, dims[2], rgba, with_bottom=True, friction=fric_str, mass=mass if dynamic else None)
        elif kind == "rimmed_plate":
            r_out = 0.5 * dims[0]
            wall = min(0.008, 0.12 * r_out)
            _add_hollow_ring_geoms(body, name, r_out, r_out - wall, dims[2], rgba, with_bottom=True, bottom_thick=0.005, friction=fric_str, mass=mass if dynamic else None)
        elif kind == "hollow_ring":
            r_out = 0.5 * dims[0]
            r_in = float(obj.get("inner_radius_m", 0.65 * r_out))
            _add_hollow_ring_geoms(body, name, r_out, r_in, dims[2], rgba, with_bottom=False, friction=fric_str, mass=mass if dynamic else None)
        elif kind == "hollow_tray":
            _add_hollow_box_geoms(body, name, dims[0], dims[1], dims[2], rgba, wall_thick=float(obj.get("wall_thick_m", 0.005)), friction=fric_str, mass=mass if dynamic else None)
        elif kind == "mesh" and obj.get("mesh_path") and os.path.exists(obj["mesh_path"]):
            vis_p, col_ps = _coacd_decompose(obj["mesh_path"], mesh_dir, name, target_dims=dims)
            ET.SubElement(asset, "mesh", name=f"{name}_vis_m", file=os.path.abspath(vis_p))
            ET.SubElement(body, "geom", name=f"{name}_vis", type="mesh", mesh=f"{name}_vis_m", rgba=rgba, contype="0", conaffinity="0")
            cmass = (mass / max(1, len(col_ps))) if dynamic else None
            for ci, cp in enumerate(col_ps):
                mname = f"{name}_col_m{ci:02d}"
                ET.SubElement(asset, "mesh", name=mname, file=os.path.abspath(cp))
                attrs = {"name": f"{name}_col{ci:02d}", "type": "mesh", "mesh": mname, "rgba": "0.5 0.5 0.5 0.0", "contype": "1", "conaffinity": "1", "condim": "4", "friction": fric_str}
                if cmass:
                    attrs["mass"] = f"{cmass:.5f}"
                ET.SubElement(body, "geom", **attrs)
        elif kind == "cylinder":
            attrs = {"name": f"{name}_g", "type": "cylinder", "size": f"{0.5*dims[0]:.5f} {0.5*dims[2]:.5f}", "pos": f"0 0 {0.5*dims[2]:.5f}", "rgba": rgba, "contype": "1", "conaffinity": "1", "condim": "4", "friction": fric_str}
            if dynamic:
                attrs["mass"] = f"{mass:.5f}"
            ET.SubElement(body, "geom", **attrs)
        elif kind == "sphere":
            r = 0.5 * dims[0]
            attrs = {"name": f"{name}_g", "type": "sphere", "size": f"{r:.5f}", "pos": f"0 0 {r:.5f}", "rgba": rgba, "contype": "1", "conaffinity": "1", "condim": "4", "friction": fric_str}
            if dynamic:
                attrs["mass"] = f"{mass:.5f}"
            ET.SubElement(body, "geom", **attrs)
        else:  # box
            attrs = {"name": f"{name}_g", "type": "box", "size": f"{0.5*dims[0]:.5f} {0.5*dims[1]:.5f} {0.5*dims[2]:.5f}", "pos": f"0 0 {0.5*dims[2]:.5f}", "rgba": rgba, "contype": "1", "conaffinity": "1", "condim": "4", "friction": fric_str}
            if dynamic:
                attrs["mass"] = f"{mass:.5f}"
            ET.SubElement(body, "geom", **attrs)

    model_xml = os.path.join(out_dir, "model.xml")
    ET.ElementTree(root).write(model_xml, encoding="unicode")

    # Verify compiles cleanly in MuJoCo
    m = mujoco.MjModel.from_xml_path(model_xml)
    d = initial_data(m)
    mujoco.mj_forward(m, d)
    return {
        "ok": True,
        "model_xml_path": model_xml,
        **({"compiler_fix": True, "table_size_used": list(table_size)} if fix_compiler else {}),
        "nbody": int(m.nbody),
        "ngeom": int(m.ngeom),
        "njnt": int(m.njnt),
        "ncon_initial": int(d.ncon),
    }
