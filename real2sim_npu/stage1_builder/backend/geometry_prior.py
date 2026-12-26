"""AR2S-style Geometry Prior module (NPU/CPU, zero CUDA).

Uses SAM3D MoGe 6-DoF layout (translation, rotation, scale) to:
1. Fit the support plane & camera-to-world frame automatically from 3D object positions.
2. Preserve exact relative metric scales across objects (no destructive flat-object stretching).
3. Perform AR2S mesh_axis_align (Rodrigues snap of body axis to world +Z).
4. Perform AR2S z_anchor (flush resting on support_z with zero floating/penetration).
"""
from __future__ import annotations

import math
import pathlib
from typing import Any

import numpy as np
import trimesh
from scipy.spatial.transform import Rotation


def _rodrigues_align(v_from: np.ndarray, v_to: np.ndarray) -> np.ndarray:
    a = v_from / (np.linalg.norm(v_from) + 1e-12)
    b = v_to / (np.linalg.norm(v_to) + 1e-12)
    dot = float(np.clip(np.dot(a, b), -1.0, 1.0))
    if dot > 1.0 - 1e-8:
        return np.eye(3)
    if dot < -1.0 + 1e-8:
        # 180 deg flip around an orthogonal axis
        orth = np.array([1.0, 0.0, 0.0]) if abs(a[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
        axis = np.cross(a, orth)
        axis /= np.linalg.norm(axis) + 1e-12
        return Rotation.from_rotvec(math.pi * axis).as_matrix()
    axis = np.cross(a, b)
    axis /= np.linalg.norm(axis) + 1e-12
    angle = math.acos(dot)
    return Rotation.from_rotvec(angle * axis).as_matrix()


def _quat_wxyz_to_matrix(q: list[float]) -> np.ndarray:
    # scipy uses [x, y, z, w]
    w, x, y, z = [float(v) for v in q]
    return Rotation.from_quat([x, y, z, w]).as_matrix()


def _matrix_to_quat_wxyz(R: np.ndarray) -> list[float]:
    xyzw = Rotation.from_matrix(R).as_quat()
    return [float(xyzw[3]), float(xyzw[0]), float(xyzw[1]), float(xyzw[2])]


def fit_camera_to_world(
    cam_translations: list[np.ndarray],
    *,
    default_pitch_deg: float = 35.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit orthonormal R_c2w (world +Z = upward support normal, +X = right, +Y = forward)
    and origin_cam in PyTorch3D camera convention (+X left, +Y up, +Z forward).
    """
    pts = np.asarray(cam_translations, dtype=np.float64)
    origin_cam = pts.mean(axis=0)

    if len(pts) >= 3:
        centered = pts - origin_cam
        _, _, vt = np.linalg.svd(centered, full_matrices=False)
        normal = vt[-1]
        # In PyTorch3D cam coords, +Y is up; ensure normal points upward (+Y > 0)
        if normal[1] < 0:
            normal = -normal
        # Sanity check: normal should not be nearly horizontal
        if abs(normal[1]) < 0.35:
            pitch = math.radians(default_pitch_deg)
            normal = np.array([0.0, math.cos(pitch), -math.sin(pitch)], dtype=np.float64)
    else:
        pitch = math.radians(default_pitch_deg)
        normal = np.array([0.0, math.cos(pitch), -math.sin(pitch)], dtype=np.float64)

    z_w = normal / (np.linalg.norm(normal) + 1e-12)
    # Camera right is -X in PyTorch3D convention
    cam_right = np.array([-1.0, 0.0, 0.0], dtype=np.float64)
    x_w = cam_right - np.dot(cam_right, z_w) * z_w
    x_w /= np.linalg.norm(x_w) + 1e-12
    y_w = np.cross(z_w, x_w)
    y_w /= np.linalg.norm(y_w) + 1e-12
    # Rows of R_c2w are world basis vectors expressed in camera coords
    R_c2w = np.vstack([x_w, y_w, z_w])
    return R_c2w, origin_cam


def apply_geometry_prior(
    objects: list[dict[str, Any]],
    *,
    support_z: float = 0.70,
    global_scale: float | None = None,
    reference_max_extent: tuple[str, float] | None = None,
) -> dict[str, Any]:
    """Align reconstructed objects from SAM3D MoGe camera frame into Steward world frame.

    Each item in `objects` needs:
      - name: str
      - raw_mesh_path: str (the SAM3D mesh.glb or .obj)
      - sam3d_layout: {translation: [x,y,z], rotation: [w,x,y,z], scale: [sx,sy,sz]}
      - optional: upright_hint: "flat" | "upright" | "auto"
    """
    cam_ts = [np.asarray(o["sam3d_layout"]["translation"], dtype=np.float64).reshape(3) for o in objects]
    R_c2w, origin_cam = fit_camera_to_world(cam_ts)

    # Determine unified global metric scale factor across all objects in this frame
    if global_scale is None:
        if reference_max_extent is not None:
            ref_name, ref_target_m = reference_max_extent
            ref_obj = next((o for o in objects if o["name"] == ref_name), objects[0])
            raw_m = trimesh.load(str(ref_obj["raw_mesh_path"]), force="mesh")
            if isinstance(raw_m, trimesh.Scene):
                raw_m = trimesh.util.concatenate([g for g in raw_m.geometry.values() if isinstance(g, trimesh.Trimesh)])
            s_vec = np.asarray(ref_obj["sam3d_layout"]["scale"], dtype=np.float64).reshape(3)
            raw_max_ext = float(np.max(raw_m.extents * s_vec))
            global_scale = float(ref_target_m) / max(raw_max_ext, 1e-6)
        else:
            # MoGe single-view scale prior for tabletop scenes
            global_scale = 0.62

    aligned_objs = []
    for o in objects:
        t_cam = np.asarray(o["sam3d_layout"]["translation"], dtype=np.float64).reshape(3)
        q_cam = np.asarray(o["sam3d_layout"]["rotation"], dtype=np.float64).reshape(4).tolist()
        s_cam = np.asarray(o["sam3d_layout"]["scale"], dtype=np.float64).reshape(3)

        # World XY position from MoGe 3D translation
        t_world = (R_c2w @ (t_cam - origin_cam)) * global_scale
        R_cam = _quat_wxyz_to_matrix(q_cam)
        R_world = R_c2w @ R_cam

        # Load raw mesh (GLB is Y-up -> rotate +90 deg X to Z-up local frame)
        raw_m = trimesh.load(str(o["raw_mesh_path"]), force="mesh")
        if isinstance(raw_m, trimesh.Scene):
            raw_m = trimesh.util.concatenate([g for g in raw_m.geometry.values() if isinstance(g, trimesh.Trimesh)])
        m = raw_m.copy()
        rot_y2z = trimesh.transformations.rotation_matrix(math.pi / 2.0, [1.0, 0.0, 0.0])
        m.apply_transform(rot_y2z)

        # Apply exact unified metric scale (preserves true aspect ratio!)
        eff_scale = s_cam * global_scale
        m.apply_scale(eff_scale)

        # AR2S mesh_axis_align: snap body axis to world +Z
        # Extract yaw around world +Z from R_world, and snap vertical axis cleanly
        ext = m.extents
        hint = o.get("upright_hint", "auto")
        if hint == "flat" or (hint == "auto" and float(np.min(ext)) / max(float(np.max(ext)), 1e-6) < 0.35):
            # Flat object (spoon, knife, plate): snap thinnest body axis to world +Z
            thin_axis = int(np.argmin(ext))
            v_body = np.zeros(3)
            v_body[thin_axis] = 1.0
            R_snap = _rodrigues_align(v_body, np.array([0.0, 0.0, 1.0]))
            m.apply_transform(np.vstack([np.hstack([R_snap, np.zeros((3, 1))]), [0, 0, 0, 1]]))
        else:
            # Upright object (cup, bottle): snap closest body axis of R_world to world +Z
            dots = [abs(float(R_world[2, i])) for i in range(3)]
            best_ax = int(np.argmax(dots))
            sign = 1.0 if R_world[2, best_ax] >= 0 else -1.0
            v_body = np.zeros(3)
            v_body[best_ax] = sign
            R_snap = _rodrigues_align(v_body, np.array([0.0, 0.0, 1.0]))
            m.apply_transform(np.vstack([np.hstack([R_snap, np.zeros((3, 1))]), [0, 0, 0, 1]]))

        # Center XY at local origin and rest bottom flush at z = 0 (z_anchor)
        b = m.bounds
        cx, cy = 0.5 * (b[0][0] + b[1][0]), 0.5 * (b[0][1] + b[1][1])
        m.apply_translation([-cx, -cy, -float(b[0][2])])

        # Extract yaw in world XY plane from R_world
        yaw = math.atan2(float(R_world[1, 0]), float(R_world[0, 0]))
        q_world = [math.cos(yaw / 2.0), 0.0, 0.0, math.sin(yaw / 2.0)]

        # Z-anchor onto support_z (+1mm clearance for clean contact init)
        pos_world = [round(float(t_world[0]), 4), round(float(t_world[1]), 4), round(float(support_z + 0.001), 4)]
        aligned_objs.append({
            "name": o["name"],
            "mesh": m,
            "pos_world": pos_world,
            "quat_world": [round(v, 6) for v in q_world],
            "yaw_deg": round(math.degrees(yaw), 2),
            "extents_m": [round(float(x), 4) for x in m.extents],
            "effective_scale": [round(float(x), 4) for x in eff_scale],
        })

    return {
        "global_scale": round(float(global_scale), 5),
        "support_z": round(float(support_z), 4),
        "R_cam_to_world": [[round(float(v), 5) for v in row] for row in R_c2w],
        "origin_cam": [round(float(v), 5) for v in origin_cam],
        "objects": aligned_objs,
    }
