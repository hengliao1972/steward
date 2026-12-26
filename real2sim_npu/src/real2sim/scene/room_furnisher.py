"""Procedural photorealistic 3D room furnishing & architectural staging engine for MuJoCo.

Given any frozen MuJoCo scene XML (typically a tabletop robot workspace surrounded by a
bare gray box or black void), this module:
  1. Infers the indoor room archetype among 6 generic themes (``factory_lab``, ``kitchen``,
     ``warehouse_logistics``, ``bedroom``, ``laundry``, ``office``) plus a cohesive color
     palette, optionally via the local ``intent23``/DeepSeek VLM gateway or an
     OpenAI-compatible endpoint, with a 100% offline fallback (XML semantics + frame tone).
  2. Computes the union 2D/3D AABB of all non-shell scene geometry (robot, tabletops, side
     desks, fixtures, free objects), expands it by ``clearance_m`` (default ``0.65 m``),
     and sizes a seamless 6-sided room enclosing the workspace, all cameras, and orbit paths.
  3. Visually replaces only the bare static enclosure shell (floor/walls/ceiling/baseboard/
     partition on ``worldbody``) by moving those geoms to ``group="4"`` without altering any
     collision, pose, size, friction, or solver attribute.
  4. Synthesizes rich, multi-part architectural framing and peripheral furniture/props
     (using cached CC0 PBR diffuse textures when available, plus instant seamless
     procedural Pillow/NumPy textures so the module runs completely offline). Every added
     geom is strictly visual-only (``contype="0" conaffinity="0" group="2" mass="0"``),
     uses angle-unit-invariant quaternions, lives under a single static ``worldbody`` node,
     stays strictly outside the expanded workspace keepout box, avoids overlapping other
     furniture/openings, and passes an explicit 3D ray-AABB occlusion check against every
     scene camera (plus ``+/-45 deg`` inspection orbit cameras) looking at the workspace.
  5. Guarantees bit-exact zero physics interference (``max |dqpos| == 0.0``,
     ``max |dqvel| == 0.0``, identical ``max_penetration_mm``) across full trajectory replay.

Zero hardcoding of scene IDs or filenames; 100% standalone (no external agent runtime).
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import http.client
import json
import math
import os
import re
import shutil
import socket
import stat
import sys
import tempfile
import time
import urllib.request
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw, ImageFilter

try:
    import cv2  # type: ignore
except Exception:  # pragma: no cover - optional fallback
    cv2 = None


ARCHETYPES: tuple[str, ...] = (
    "factory_lab",
    "kitchen",
    "warehouse_logistics",
    "bedroom",
    "laundry",
    "office",
)

PREFIX = "rf_"
MANIFEST_MARKER = "RF_OWNED_MANIFEST:"

# Generic domain-level semantic keyword weights (no scene IDs or case names).
ARCHETYPE_KEYWORDS: dict[str, dict[str, float]] = {
    "factory_lab": {
        "stator": 5.0,
        "rotor": 4.5,
        "gear": 3.5,
        "spoked": 2.0,
        "wheel": 1.6,
        "bearing": 4.0,
        "motor": 2.5,
        "coil": 3.5,
        "winding": 3.5,
        "copper": 2.8,
        "pcb": 4.5,
        "circuit": 4.0,
        "solder": 4.5,
        "oscilloscope": 5.0,
        "multimeter": 4.5,
        "wrench": 4.0,
        "screwdriver": 4.0,
        "pliers": 4.0,
        "plier": 3.5,
        "caliper": 4.5,
        "drill": 3.5,
        "bolt": 1.0,
        "nut": 2.5,
        "washer": 1.8,
        "screw": 1.0,
        "bracket": 1.0,
        "fixture": 3.2,
        "jig": 4.0,
        "clamp": 1.4,
        "canister": 1.6,
        "valve": 3.5,
        "pipe": 2.2,
        "flange": 3.5,
        "shaft": 3.0,
        "piston": 4.0,
        "assembly": 3.5,
        "hub": 1.8,
        "steel": 1.8,
        "brushed": 1.2,
        "cast": 1.2,
        "alloy": 2.2,
        "machined": 3.0,
        "sensor": 2.0,
        "beaker": 4.0,
        "flask": 4.0,
        "pipette": 4.5,
        "testtube": 4.5,
        "microscope": 4.5,
        "lab": 3.0,
        "factory": 3.5,
        "workbench": 3.0,
        "tool": 2.5,
        "toolbox": 3.5,
    },
    "kitchen": {
        "kitchen": 4.0,
        "fruit": 3.5,
        "apple": 3.5,
        "cherry": 3.5,
        "banana": 3.5,
        "orange": 1.4,
        "lemon": 3.5,
        "strawberry": 3.5,
        "grape": 3.5,
        "peach": 3.5,
        "pear": 3.5,
        "tomato": 3.5,
        "carrot": 3.5,
        "onion": 3.5,
        "potato": 3.5,
        "pepper": 3.0,
        "cucumber": 3.5,
        "broccoli": 3.5,
        "vegetable": 3.5,
        "bread": 3.5,
        "toast": 3.5,
        "egg": 3.5,
        "cheese": 3.5,
        "dish": 4.5,
        "dishrack": 4.5,
        "bowl": 3.5,
        "plate": 3.2,
        "mug": 2.8,
        "cup": 2.4,
        "glass": 1.8,
        "spoon": 4.0,
        "fork": 4.0,
        "knife": 3.5,
        "spatula": 4.5,
        "ladle": 4.5,
        "pan": 3.8,
        "skillet": 4.5,
        "pot": 3.0,
        "kettle": 4.2,
        "teapot": 4.2,
        "stove": 4.5,
        "oven": 4.5,
        "sink": 3.5,
        "fridge": 4.5,
        "microwave": 4.5,
        "toaster": 4.5,
        "cutting": 2.0,
        "colander": 4.0,
        "basket": 2.4,
        "tray": 1.8,
        "container": 1.6,
        "bottle": 1.8,
        "jar": 2.8,
        "can": 1.4,
        "sauce": 3.5,
        "mustard": 3.5,
        "ketchup": 3.5,
        "milk": 3.5,
        "juice": 3.5,
        "cereal": 3.5,
        "snack": 2.5,
        "cookie": 3.0,
        "food": 3.5,
        "counter": 1.4,
        "utensil": 4.0,
        "chopstick": 4.0,
        "pitcher": 3.8,
    },
    "warehouse_logistics": {
        "warehouse": 4.5,
        "logistics": 4.5,
        "conveyor": 5.5,
        "belt": 2.0,
        "crate": 4.5,
        "carton": 5.0,
        "cardboard": 4.5,
        "pallet": 5.0,
        "parcel": 4.5,
        "package": 4.0,
        "packet": 3.0,
        "shoebox": 4.0,
        "shipping": 4.5,
        "delivery": 3.5,
        "inventory": 4.0,
        "barcode": 4.0,
        "sorter": 4.5,
        "sorting": 3.5,
        "bin": 3.2,
        "tote": 3.8,
        "chest": 2.2,
        "storage": 2.5,
        "carriage": 3.0,
        "feeder": 3.5,
        "feed": 2.2,
        "ribbon": 1.5,
        "wedge": 1.5,
        "load": 2.0,
        "freight": 4.5,
        "dispatch": 4.0,
        "pack": 2.0,
        "tape": 1.4,
        "block": 1.4,
        "piece": 1.2,
        "pouch": 2.0,
        "bag": 1.6,
        "mailer": 4.0,
        "box": 1.2,
        "stock": 2.5,
        "rack": 1.8,
        "shelf": 1.5,
    },
    "bedroom": {
        "bedroom": 5.0,
        "bed": 4.0,
        "pillow": 5.0,
        "duvet": 5.0,
        "comforter": 5.0,
        "quilt": 5.0,
        "blanket": 4.5,
        "bedsheet": 5.0,
        "sheet": 2.5,
        "mattress": 5.0,
        "headboard": 5.0,
        "nightstand": 5.0,
        "plush": 3.8,
        "teddy": 4.2,
        "doll": 3.5,
        "toy": 2.2,
        "cushion": 3.5,
        "slipper": 3.5,
        "pajama": 4.0,
        "alarm": 3.0,
        "lamp": 2.0,
        "curtain": 2.0,
        "wardrobe": 3.5,
        "dresser": 4.0,
        "mirror": 2.2,
        "cosmetic": 3.0,
        "comb": 3.0,
        "brush": 2.0,
    },
    "laundry": {
        "laundry": 5.0,
        "towel": 4.2,
        "washcloth": 4.5,
        "cloth": 3.0,
        "shirt": 4.2,
        "tshirt": 4.5,
        "pants": 4.2,
        "trouser": 4.2,
        "jeans": 4.2,
        "sock": 4.5,
        "sweater": 4.2,
        "hoodie": 4.2,
        "jacket": 4.0,
        "dress": 3.8,
        "skirt": 4.0,
        "shorts": 4.0,
        "garment": 4.5,
        "clothes": 4.5,
        "clothing": 4.5,
        "scarf": 3.5,
        "apron": 3.5,
        "linen": 3.2,
        "fabric": 2.2,
        "detergent": 5.0,
        "softener": 4.5,
        "bleach": 4.5,
        "dryer": 4.5,
        "hanger": 4.2,
        "iron": 3.0,
        "clothespin": 4.5,
        "hamper": 4.5,
        "rag": 3.0,
        "napkin": 2.6,
        "handkerchief": 3.2,
        "fold": 2.5,
    },
    "office": {
        "office": 4.5,
        "keyboard": 2.8,
        "mouse": 2.8,
        "monitor": 3.0,
        "book": 4.0,
        "notebook": 4.2,
        "textbook": 4.2,
        "journal": 3.8,
        "pen": 3.8,
        "pencil": 3.8,
        "marker": 3.5,
        "highlighter": 3.8,
        "stapler": 4.5,
        "scissors": 3.0,
        "folder": 4.0,
        "binder": 4.2,
        "clipboard": 4.0,
        "printer": 4.5,
        "scanner": 4.0,
        "paper": 3.0,
        "document": 4.0,
        "envelope": 3.8,
        "sticky": 3.2,
        "calendar": 3.5,
        "calculator": 3.8,
        "whiteboard": 4.5,
        "eraser": 3.2,
        "ruler": 3.0,
        "desk": 1.6,
        "study": 3.5,
        "laptop": 0.9,
        "file": 2.5,
        "magazine": 3.5,
        "headphone": 3.0,
    },
}

ROBOT_OR_GENERIC_TOKENS = {
    "pelvis", "torso", "waist", "shoulder", "elbow", "wrist", "hip", "knee", "ankle",
    "foot", "hand", "finger", "thumb", "index", "middle", "ring", "pinky", "palm",
    "head", "neck", "jaw", "gripper", "link", "joint", "arm", "leg", "g1", "panda",
    "franka", "ur5", "robot", "world", "floor", "wall", "ceiling", "roof", "baseboard",
    "skirting", "table", "tabletop", "apron", "stretcher", "trim", "edge", "band",
    "corner", "brace", "seam", "vis", "col", "geom", "body", "mat", "tex", "sky",
    "left", "right", "front", "back", "top", "bot", "bottom", "upper", "lower",
    "inner", "outer", "center", "side", "base", "main", "white", "black", "gray",
    "grey", "red", "blue", "green", "yellow", "pink", "teal", "dark", "light",
    "clear", "silver", "gold", "brown", "plastic", "metal", "wood", "rubber",
    "laminate", "vinyl", "plaster", "paint", "cable", "power", "strip", "adapter",
    "brick", "plug", "socket", "slot", "tail", "loop", "controller", "ctrl",
    "mid360", "d435", "imu", "pelvic", "logo", "torso_link", "unitree", "pole",
    "panel", "partition", "undertable", "under", "bolster", "frame", "fill", "key",
    "screen", "display", "palmrest", "trackpad", "hinge", "lid", "shell", "cap",
    "rail", "end", "near", "far", "post", "adjacent", "room",
}

SHELL_NAME_RE = re.compile(
    r"(^|_)(floor|ground|wall|ceiling|roof|baseboard|skirting|partition|"
    r"backdrop|wall_seam|vertical_seam|room_box|plinth_wall|back_panel|"
    r"side_panel|ceiling_panel)(_|$|\d)"
)
NON_SHELL_GUARD_RE = re.compile(
    r"(table|desk|counter|basket|bin|crate|tray|bag|shelf|rack|cabinet|"
    r"robot|conveyor|leg|apron|cable|pole|laptop|box|carton|chest|"
    r"plate|bowl|cup|mug|fruit|shoe|skate|stator|gear|wheel|fixture|"
    r"chair|stool|towel|cloth|pillow|bed|fridge|washer|dryer|sink|"
    r"book|monitor|strip|brick|block|bottle|packet|piece|carriage)"
)


# ---------------------------------------------------------------------------
# Color / Math helpers
# ---------------------------------------------------------------------------

def _clamp01(x: float) -> float:
    return 0.0 if x < 0.0 else (1.0 if x > 1.0 else float(x))


def _rgb_str(rgb: tuple[float, float, float], alpha: float = 1.0) -> str:
    return f"{_clamp01(rgb[0]):.4f} {_clamp01(rgb[1]):.4f} {_clamp01(rgb[2]):.4f} {_clamp01(alpha):.4f}"


def _rgb3_str(rgb: tuple[float, float, float]) -> str:
    return f"{_clamp01(rgb[0]):.4f} {_clamp01(rgb[1]):.4f} {_clamp01(rgb[2]):.4f}"


def _blend_rgb(
    base: tuple[float, float, float],
    target: tuple[float, float, float],
    weight: float,
) -> tuple[float, float, float]:
    w = _clamp01(weight)
    return (
        _clamp01(base[0] * (1.0 - w) + target[0] * w),
        _clamp01(base[1] * (1.0 - w) + target[1] * w),
        _clamp01(base[2] * (1.0 - w) + target[2] * w),
    )


def _scale_rgb(rgb: tuple[float, float, float], factor: float) -> tuple[float, float, float]:
    return (_clamp01(rgb[0] * factor), _clamp01(rgb[1] * factor), _clamp01(rgb[2] * factor))


def _rgb_to_u8(rgb: tuple[float, float, float]) -> tuple[int, int, int]:
    return (int(round(_clamp01(rgb[0]) * 255)), int(round(_clamp01(rgb[1]) * 255)), int(round(_clamp01(rgb[2]) * 255)))


def _mat3_to_quat(r: np.ndarray) -> tuple[float, float, float, float]:
    """Convert a 3x3 proper rotation matrix to unit MuJoCo quaternion (w, x, y, z)."""
    q = np.zeros(4, dtype=np.float64)
    mj.mju_mat2Quat(q, np.ascontiguousarray(r.reshape(9), dtype=np.float64))
    n = float(np.linalg.norm(q))
    if n > 1e-12:
        q /= n
    else:
        q[:] = (1.0, 0.0, 0.0, 0.0)
    return (float(q[0]), float(q[1]), float(q[2]), float(q[3]))


def _quat_str(q: tuple[float, float, float, float]) -> str:
    return f"{q[0]:.7f} {q[1]:.7f} {q[2]:.7f} {q[3]:.7f}"


def _rot_z(yaw_rad: float) -> np.ndarray:
    c, s = math.cos(yaw_rad), math.sin(yaw_rad)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)


def _rot_x(ang_rad: float) -> np.ndarray:
    c, s = math.cos(ang_rad), math.sin(ang_rad)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]], dtype=np.float64)


def _rot_y(ang_rad: float) -> np.ndarray:
    c, s = math.cos(ang_rad), math.sin(ang_rad)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=np.float64)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _segment_intersects_aabb(
    p0: np.ndarray,
    p1: np.ndarray,
    bmin: np.ndarray,
    bmax: np.ndarray,
) -> bool:
    """Exact slab test: does closed segment p0 -> p1 intersect [bmin, bmax]?"""
    d = p1 - p0
    tmin = 0.0
    tmax = 1.0
    for axis in range(3):
        if abs(float(d[axis])) < 1e-12:
            if p0[axis] < bmin[axis] or p0[axis] > bmax[axis]:
                return False
        else:
            inv = 1.0 / float(d[axis])
            t1 = (float(bmin[axis]) - float(p0[axis])) * inv
            t2 = (float(bmax[axis]) - float(p0[axis])) * inv
            if t1 > t2:
                t1, t2 = t2, t1
            if t1 > tmin:
                tmin = t1
            if t2 < tmax:
                tmax = t2
            if tmin > tmax:
                return False
    return True


def _aabb_overlap_2d(
    a: tuple[float, float, float, float],
    b: tuple[float, float, float, float],
    pad: float = 0.0,
) -> bool:
    return not (
        a[1] + pad <= b[0]
        or b[1] + pad <= a[0]
        or a[3] + pad <= b[2]
        or b[3] + pad <= a[2]
    )


def _aabb_overlap_3d(
    a: tuple[float, float, float, float, float, float],
    b: tuple[float, float, float, float, float, float],
    pad_xy: float = 0.0,
    pad_z: float = 0.0,
) -> bool:
    return not (
        a[1] + pad_xy <= b[0]
        or b[1] + pad_xy <= a[0]
        or a[3] + pad_xy <= b[2]
        or b[3] + pad_xy <= a[2]
        or a[5] + pad_z <= b[4]
        or b[5] + pad_z <= a[4]
    )


def _point_to_aabb_dist(pt: np.ndarray, bmin: np.ndarray, bmax: np.ndarray) -> float:
    clamped = np.minimum(np.maximum(pt, bmin), bmax)
    return float(np.linalg.norm(pt - clamped))


@dataclass
class CameraFrustum:
    """Camera pose + FOV + workspace foreground depth for frustum/corridor occlusion checks."""
    name: str
    pos: np.ndarray
    right: np.ndarray
    up: np.ndarray
    fwd: np.ndarray
    fovy_rad: float
    aspect: float = 16.0 / 9.0
    ws_near_depth: float = 0.0
    ws_center_depth: float = 0.0
    ws_far_depth: float = 0.0
    check_foreground_frustum: bool = True


def _aabb_intersects_foreground_frustum(
    aabb: tuple[float, float, float, float, float, float],
    cam: CameraFrustum,
    fov_scale: float = 1.05,
    depth_margin: float = 0.10,
    aabb_pad_xy: float = 0.12,
    aabb_pad_z: float = 0.08,
) -> bool:
    """Conservative 6-plane frustum-face rejection test between a padded AABB and a camera's foreground frustum.

    Only blocks geometry in front of the workspace plane (`z_cam <= ws_center_depth + depth_margin`)
    so background walls/shelves/windows behind the workspace remain untouched.
    """
    if (not cam.check_foreground_frustum) or cam.ws_center_depth <= 0.20:
        return False
    z_near = 0.05
    z_far = max(0.30, cam.ws_center_depth + depth_margin)
    tan_y = math.tan(0.5 * cam.fovy_rad) * fov_scale
    tan_x = tan_y * cam.aspect

    # Outward-pointing plane inequalities: point p = x - cpos is inside iff n . p <= d
    planes = (
        (-cam.fwd, -z_near),
        (cam.fwd, z_far),
        (cam.right - tan_x * cam.fwd, 0.0),
        (-cam.right - tan_x * cam.fwd, 0.0),
        (cam.up - tan_y * cam.fwd, 0.0),
        (-cam.up - tan_y * cam.fwd, 0.0),
    )
    bmin = np.array([aabb[0] - aabb_pad_xy, aabb[2] - aabb_pad_xy, aabb[4] - aabb_pad_z], dtype=np.float64)
    bmax = np.array([aabb[1] + aabb_pad_xy, aabb[3] + aabb_pad_xy, aabb[5] + aabb_pad_z], dtype=np.float64)
    for n, d in planes:
        # Minimum of n . (x - cpos) over x in [bmin, bmax]
        vx = bmin[0] if n[0] >= 0.0 else bmax[0]
        vy = bmin[1] if n[1] >= 0.0 else bmax[1]
        vz = bmin[2] if n[2] >= 0.0 else bmax[2]
        min_val = float(n[0] * (vx - cam.pos[0]) + n[1] * (vy - cam.pos[1]) + n[2] * (vz - cam.pos[2]))
        if min_val > d:
            return False
    return True


def _make_camera_frustum_from_lookat(
    name: str,
    cpos: np.ndarray,
    lookat: np.ndarray,
    ws_targets: list[np.ndarray],
    fovy_deg: float = 48.0,
    aspect: float = 16.0 / 9.0,
    check_foreground_frustum: bool = True,
) -> CameraFrustum:
    fwd = np.asarray(lookat, dtype=np.float64) - np.asarray(cpos, dtype=np.float64)
    fn = float(np.linalg.norm(fwd))
    fwd = (fwd / fn) if fn > 1e-6 else np.array([0.0, 1.0, 0.0], dtype=np.float64)
    world_up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    if abs(float(np.dot(fwd, world_up))) > 0.98:
        world_up = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    right = np.cross(fwd, world_up)
    right /= max(1e-6, float(np.linalg.norm(right)))
    up = np.cross(right, fwd)
    up /= max(1e-6, float(np.linalg.norm(up)))
    depths = [float(np.dot(t - cpos, fwd)) for t in ws_targets] if ws_targets else [1.5]
    return CameraFrustum(
        name=name,
        pos=np.asarray(cpos, dtype=np.float64),
        right=right,
        up=up,
        fwd=fwd,
        fovy_rad=math.radians(float(fovy_deg)),
        aspect=aspect,
        ws_near_depth=min(depths),
        ws_center_depth=float(depths[0]),
        ws_far_depth=max(depths),
        check_foreground_frustum=check_foreground_frustum,
    )


# ---------------------------------------------------------------------------
# Frame loading & Archetype Inference
# ---------------------------------------------------------------------------

def _load_first_frame_rgb(
    frame_path: Path | None = None,
    video_path: Path | None = None,
) -> np.ndarray | None:
    if frame_path is not None and frame_path.is_file():
        try:
            with Image.open(frame_path) as im:
                return np.asarray(im.convert("RGB"), dtype=np.uint8)
        except Exception:
            pass
    if video_path is not None and video_path.is_file():
        if cv2 is not None:
            cap = cv2.VideoCapture(str(video_path))
            try:
                ok, bgr = cap.read()
                if ok and bgr is not None and bgr.size > 0:
                    return np.ascontiguousarray(bgr[:, :, ::-1], dtype=np.uint8)
            finally:
                cap.release()
        try:
            import imageio.v3 as iio  # type: ignore
            rgb = iio.imread(str(video_path), index=0, plugin="pyav")
            if rgb is not None and getattr(rgb, "ndim", 0) == 3 and rgb.shape[2] >= 3:
                return np.ascontiguousarray(rgb[:, :, :3], dtype=np.uint8)
        except Exception:
            pass
    return None


def _extract_frame_tone(rgb: np.ndarray) -> dict[str, Any]:
    """Extract muted wall/background dominant tone, brightness, and warmth from upper border."""
    h, w = rgb.shape[:2]
    im_small = np.asarray(Image.fromarray(rgb).resize((min(320, w), max(1, int(min(320, w) * h / max(1, w)))))).astype(np.float32) / 255.0
    sh, sw = im_small.shape[:2]
    mask = np.zeros((sh, sw), dtype=bool)
    mask[: max(1, int(sh * 0.35)), :] = True
    mask[:, : max(1, int(sw * 0.14))] = True
    mask[:, sw - max(1, int(sw * 0.14)) :] = True
    pix = im_small[mask]
    lum = 0.2126 * pix[:, 0] + 0.7152 * pix[:, 1] + 0.0722 * pix[:, 2]
    sat = pix.max(axis=1) - pix.min(axis=1)
    good = (lum > 0.18) & (lum < 0.94) & (sat < 0.38)
    if int(good.sum()) < 40:
        good = (lum > 0.10) & (lum < 0.96)
    sel = pix[good] if int(good.sum()) > 10 else pix
    med = np.median(sel, axis=0)
    # Keep desaturated, tasteful indoor range
    gray = float(med.mean())
    muted = (
        _clamp01(gray + (float(med[0]) - gray) * 0.55),
        _clamp01(gray + (float(med[1]) - gray) * 0.55),
        _clamp01(gray + (float(med[2]) - gray) * 0.55),
    )
    # Lower strip hint for floor brightness
    low = im_small[int(sh * 0.78) :, :].reshape(-1, 3)
    low_lum = float(np.median(0.2126 * low[:, 0] + 0.7152 * low[:, 1] + 0.0722 * low[:, 2]))
    warmth = float(muted[0] - muted[2])
    return {
        "wall_hint_rgb": [round(c, 4) for c in muted],
        "upper_luma": round(float(np.median(lum)), 4),
        "lower_luma": round(low_lum, 4),
        "warmth": round(warmth, 4),
        "sat_median": round(float(np.median(sat)), 4),
    }


def _try_vlm_archetype(
    frame_rgb: np.ndarray,
    vlm_socket: Path | None = None,
    vlm_token_fd: int | None = None,
    vlm_api_url: str | None = None,
    vlm_api_key_env: str = "DEEPSEEK_API_KEY",
) -> tuple[dict[str, Any] | None, str]:
    """Optional VLM scene-archetype classifier using intent23 Unix socket or OpenAI-compatible HTTP."""
    prompt = (
        "Classify the indoor room environment shown in this single RGB frame into exactly ONE of: "
        "factory_lab, kitchen, warehouse_logistics, bedroom, laundry, office. "
        "Ignore any robot arm/body and return ONLY valid JSON with keys: "
        '{"archetype": "<one of 6>", "wall_rgb": [r,g,b], "floor_rgb": [r,g,b], '
        '"accent_rgb": [r,g,b], "confidence": "high|medium|low", "reason": "brief"} '
        "where RGB channels are floats in [0,1]."
    )
    # Encode compact JPEG in memory
    im = Image.fromarray(frame_rgb)
    im.thumbnail((512, 384))
    import io
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=85)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    payload = {
        "model": os.environ.get("ROOM_FURNISHER_VLM_MODEL", "deepseek-flash"),
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
                ],
            }
        ],
        "temperature": 0,
        "max_tokens": 300,
    }
    body = json.dumps(payload, separators=(",", ":")).encode("utf-8")

    # Path 1: Local intent23 / uplink22 Unix-domain relay socket
    if vlm_socket is not None and vlm_token_fd is not None and vlm_socket.exists():
        try:
            ps = vlm_socket.parent.lstat()
            ss = vlm_socket.lstat()
            if (
                ps.st_uid == os.geteuid()
                and ss.st_uid == os.geteuid()
                and (ps.st_mode & 0o077) == 0
                and (ss.st_mode & 0o077) == 0
                and stat.S_ISSOCK(ss.st_mode)
            ):
                token = os.read(vlm_token_fd, 512).strip()
                os.close(vlm_token_fd)
                if len(token) >= 24 and b"\r" not in token and b"\n" not in token:
                    class _UnixHTTP(http.client.HTTPConnection):
                        def connect(self_inner) -> None:
                            self_inner.sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
                            self_inner.sock.settimeout(self_inner.timeout)
                            self_inner.sock.connect(str(vlm_socket))

                    conn = _UnixHTTP("localhost", timeout=45)
                    try:
                        conn.request(
                            "POST",
                            "/chat/completions",
                            body=body,
                            headers={"Authorization": b"Bearer " + token, "Content-Type": "application/json"},
                        )
                        resp = conn.getresponse()
                        raw = resp.read(100000)
                    finally:
                        conn.close()
                        del token
                    if resp.status == 200:
                        info = json.loads(raw)
                        text = info["choices"][0]["message"]["content"]
                        obj = json.JSONDecoder().raw_decode(text[text.index("{") :])[0]
                        if isinstance(obj, dict) and obj.get("archetype") in ARCHETYPES:
                            return obj, "ok_unix_socket"
                    return None, f"unix_socket_http_{resp.status}"
        except Exception as exc:
            return None, f"unix_socket_err:{type(exc).__name__}"

    # Path 2: Standard OpenAI-compatible endpoint (only when explicitly configured via env/arg; TLS/localhost only, no redirects)
    api_key = os.environ.get(vlm_api_key_env, "").strip()
    base_url = (vlm_api_url or os.environ.get("DEEPSEEK_BASE_URL", "")).strip()
    if api_key and base_url:
        try:
            import urllib.parse
            url = base_url.rstrip("/")
            if not url.endswith("/chat/completions"):
                url += "/chat/completions"
            parsed = urllib.parse.urlparse(url)
            if parsed.username is not None or parsed.password is not None or "@" in (parsed.netloc or ""):
                return None, "http_api_rejected_userinfo"
            host = (parsed.hostname or "").lower()
            is_https = parsed.scheme == "https" and bool(host)
            is_local_http = parsed.scheme == "http" and host in ("localhost", "127.0.0.1", "::1")
            if not (is_https or is_local_http):
                return None, "http_api_rejected_non_tls"

            class _NoRedirect(urllib.request.HTTPRedirectHandler):
                def redirect_request(self, req_in, fp, code, msg, headers, newurl):  # type: ignore[override]
                    raise RuntimeError(f"redirect_blocked_{code}")

            opener = urllib.request.build_opener(_NoRedirect())
            req = urllib.request.Request(
                url,
                data=body,
                headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
                method="POST",
            )
            with opener.open(req, timeout=45) as resp:
                raw = resp.read(100000)
            info = json.loads(raw)
            text = info["choices"][0]["message"]["content"]
            obj = json.JSONDecoder().raw_decode(text[text.index("{") :])[0]
            if isinstance(obj, dict) and obj.get("archetype") in ARCHETYPES:
                return obj, "ok_http_api"
            return None, "http_api_invalid_schema"
        except Exception as exc:
            return None, f"http_api_err:{type(exc).__name__}"

    return None, "unavailable_offline_fallback"


def _score_xml_archetypes(scene_xml: Path) -> tuple[dict[str, float], dict[str, list[str]]]:
    """Score the 6 archetypes purely from generic XML body/geom/material/texture tokens."""
    root = ET.parse(scene_xml).getroot()
    scores = {a: 0.0 for a in ARCHETYPES}
    matched_tokens: dict[str, list[str]] = {a: [] for a in ARCHETYPES}
    token_counts: dict[str, int] = {}

    def _collect(name: str | None, weight_mult: float = 1.0) -> None:
        if not name or name.startswith(PREFIX):
            return
        # Split camelCase and separators
        clean = re.sub(r"([a-z])([A-Z])", r"\1_\2", name).lower()
        parts = [p for p in re.split(r"[^a-z]+", clean) if len(p) >= 2]
        for tok in parts:
            if tok in ROBOT_OR_GENERIC_TOKENS:
                continue
            token_counts[tok] = token_counts.get(tok, 0) + 1
            # Cap repeated identical instances (e.g. 20 identical fruits) so one class doesn't swamp context
            if token_counts[tok] > 3:
                continue
            for arch, kw_map in ARCHETYPE_KEYWORDS.items():
                if tok in kw_map:
                    scores[arch] += kw_map[tok] * weight_mult
                    if tok not in matched_tokens[arch]:
                        matched_tokens[arch].append(tok)

    for el in root.iter():
        tag = el.tag
        if tag == "body":
            _collect(el.get("name"), 1.25)
        elif tag in ("geom", "material", "texture", "flexcomp"):
            _collect(el.get("name"), 0.85)
    return scores, matched_tokens


def infer_room_archetype(
    scene_xml: str | Path,
    frame_path: str | Path | None = None,
    video_path: str | Path | None = None,
    use_vlm: bool = True,
    vlm_socket: str | Path | None = None,
    vlm_token_fd: int | None = None,
    vlm_api_url: str | None = None,
    vlm_api_key_env: str = "DEEPSEEK_API_KEY",
    override_archetype: str | None = None,
) -> dict[str, Any]:
    """Infer room archetype + optional color hints. Never inspects scene filenames/IDs."""
    scene_path = Path(scene_xml)
    f_path = Path(frame_path) if frame_path else None
    v_path = Path(video_path) if video_path else None
    frame_rgb = _load_first_frame_rgb(f_path, v_path)
    tone = _extract_frame_tone(frame_rgb) if frame_rgb is not None else None

    if override_archetype and override_archetype != "auto":
        if override_archetype not in ARCHETYPES:
            raise ValueError(f"Unknown archetype {override_archetype!r}; choose from {ARCHETYPES}")
        return {
            "archetype": override_archetype,
            "source": "override",
            "vlm_status": "skipped_override",
            "frame_tone": tone,
            "xml_scores": {},
            "matched_tokens": [],
        }

    vlm_status = "disabled"
    if use_vlm and frame_rgb is not None:
        sock = Path(vlm_socket) if vlm_socket else (Path(__file__).resolve().parents[2] / "uplink22" / "api.sock")
        vlm_obj, vlm_status = _try_vlm_archetype(
            frame_rgb,
            vlm_socket=sock,
            vlm_token_fd=vlm_token_fd,
            vlm_api_url=vlm_api_url,
            vlm_api_key_env=vlm_api_key_env,
        )
        if vlm_obj is not None:
            return {
                "archetype": vlm_obj["archetype"],
                "source": f"vlm:{vlm_status}",
                "vlm_status": vlm_status,
                "vlm_response": vlm_obj,
                "frame_tone": tone,
                "xml_scores": {},
                "matched_tokens": [],
            }

    scores, matched = _score_xml_archetypes(scene_path)
    # Mild visual-tone tie-breaker when no/weak XML keywords exist
    if tone is not None and max(scores.values()) < 2.5:
        warmth = float(tone["warmth"])
        luma = float(tone["upper_luma"])
        if warmth > 0.045 and luma > 0.55:
            scores["kitchen"] += 1.2
            scores["bedroom"] += 0.8
        elif warmth < -0.02:
            scores["factory_lab"] += 1.0
            scores["warehouse_logistics"] += 0.8
        else:
            scores["office"] += 0.8

    best_arch = max(ARCHETYPES, key=lambda a: scores[a])
    if scores[best_arch] <= 0.0:
        best_arch = "office"
    return {
        "archetype": best_arch,
        "source": "offline_xml_and_tone",
        "vlm_status": vlm_status,
        "frame_tone": tone,
        "xml_scores": {k: round(v, 3) for k, v in sorted(scores.items(), key=lambda kv: -kv[1])},
        "matched_tokens": matched.get(best_arch, [])[:20],
    }


# ---------------------------------------------------------------------------
# Curated Palettes & PBR + Procedural Texture Synthesis
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class RoomPalette:
    wall_upper: tuple[float, float, float]
    wall_lower: tuple[float, float, float]
    accent_stripe: tuple[float, float, float] | None
    ceiling: tuple[float, float, float]
    trim: tuple[float, float, float]
    pilaster: tuple[float, float, float]
    floor_tint: tuple[float, float, float]
    floor_pbr: str
    floor_fallback: str
    floor_repeat: tuple[float, float]
    wall_pbr: str
    wall_repeat: tuple[float, float]
    wood_primary: tuple[float, float, float]
    wood_dark: tuple[float, float, float]
    metal_dark: tuple[float, float, float]
    metal_light: tuple[float, float, float]
    accent_a: tuple[float, float, float]
    accent_b: tuple[float, float, float]
    accent_c: tuple[float, float, float]
    fabric: tuple[float, float, float]
    sky_top: tuple[float, float, float]
    sky_bot: tuple[float, float, float]
    light_tint_a: tuple[float, float, float]
    light_tint_b: tuple[float, float, float]
    dado_height: float
    window_mood: str


BASE_PALETTES: dict[str, RoomPalette] = {
    "factory_lab": RoomPalette(
        wall_upper=(0.91, 0.92, 0.94),
        wall_lower=(0.72, 0.76, 0.80),
        accent_stripe=(0.36, 0.52, 0.68),
        ceiling=(0.94, 0.95, 0.96),
        trim=(0.34, 0.37, 0.41),
        pilaster=(0.82, 0.85, 0.88),
        floor_tint=(0.80, 0.82, 0.84),
        floor_pbr="concrete_floor_02",
        floor_fallback="epoxy_tile",
        floor_repeat=(0.55, 0.55),
        wall_pbr="painted_plaster_wall",
        wall_repeat=(0.5, 0.5),
        wood_primary=(0.74, 0.65, 0.54),
        wood_dark=(0.46, 0.40, 0.34),
        metal_dark=(0.30, 0.34, 0.39),
        metal_light=(0.74, 0.77, 0.80),
        accent_a=(0.34, 0.54, 0.72),
        accent_b=(0.78, 0.60, 0.40),
        accent_c=(0.34, 0.62, 0.54),
        fabric=(0.46, 0.52, 0.58),
        sky_top=(0.68, 0.82, 0.95),
        sky_bot=(0.91, 0.94, 0.96),
        light_tint_a=(0.97, 0.98, 1.00),
        light_tint_b=(0.99, 0.97, 0.94),
        dado_height=1.15,
        window_mood="crisp_day",
    ),
    "kitchen": RoomPalette(
        wall_upper=(0.94, 0.91, 0.86),
        wall_lower=(0.90, 0.87, 0.81),
        accent_stripe=None,
        ceiling=(0.96, 0.95, 0.93),
        trim=(0.97, 0.96, 0.94),
        pilaster=(0.90, 0.87, 0.82),
        floor_tint=(0.86, 0.76, 0.64),
        floor_pbr="laminate_floor_02",
        floor_fallback="wood_plank",
        floor_repeat=(0.65, 0.65),
        wall_pbr="white_plaster_02",
        wall_repeat=(0.55, 0.55),
        wood_primary=(0.76, 0.60, 0.43),
        wood_dark=(0.42, 0.30, 0.20),
        metal_dark=(0.22, 0.22, 0.23),
        metal_light=(0.76, 0.77, 0.79),
        accent_a=(0.50, 0.62, 0.55),  # soft sage cabinets
        accent_b=(0.80, 0.63, 0.36),  # warm brass / terracotta
        accent_c=(0.78, 0.45, 0.32),  # terracotta pot
        fabric=(0.90, 0.88, 0.82),
        sky_top=(0.62, 0.82, 0.96),
        sky_bot=(0.97, 0.95, 0.89),
        light_tint_a=(1.00, 0.96, 0.89),
        light_tint_b=(0.92, 0.96, 1.00),
        dado_height=0.0,
        window_mood="sunny_garden",
    ),
    "warehouse_logistics": RoomPalette(
        wall_upper=(0.93, 0.94, 0.94),
        wall_lower=(0.81, 0.83, 0.84),
        accent_stripe=(0.76, 0.72, 0.58),
        ceiling=(0.94, 0.95, 0.96),
        trim=(0.42, 0.44, 0.46),
        pilaster=(0.83, 0.85, 0.86),
        floor_tint=(0.84, 0.85, 0.86),
        floor_pbr="concrete_floor_02",
        floor_fallback="concrete",
        floor_repeat=(0.48, 0.48),
        wall_pbr="plastered_wall",
        wall_repeat=(0.45, 0.45),
        wood_primary=(0.78, 0.72, 0.63),
        wood_dark=(0.58, 0.53, 0.46),
        metal_dark=(0.36, 0.44, 0.53),  # muted slate-blue rack upright
        metal_light=(0.76, 0.78, 0.80),
        accent_a=(0.76, 0.62, 0.48),  # muted warm-ochre beam (avoids orange oversaturation)
        accent_b=(0.46, 0.56, 0.66),  # muted slate-blue tote
        accent_c=(0.80, 0.75, 0.56),  # muted pale safety ochre
        fabric=(0.52, 0.55, 0.58),
        sky_top=(0.70, 0.82, 0.92),
        sky_bot=(0.92, 0.94, 0.96),
        light_tint_a=(0.98, 0.99, 1.00),
        light_tint_b=(0.97, 0.98, 0.99),
        dado_height=1.22,
        window_mood="crisp_day",
    ),
    "bedroom": RoomPalette(
        wall_upper=(0.92, 0.89, 0.84),
        wall_lower=(0.84, 0.80, 0.74),
        accent_stripe=None,
        ceiling=(0.96, 0.95, 0.92),
        trim=(0.95, 0.94, 0.91),
        pilaster=(0.88, 0.84, 0.78),
        floor_tint=(0.82, 0.71, 0.58),
        floor_pbr="laminate_floor_02",
        floor_fallback="wood_plank",
        floor_repeat=(0.65, 0.65),
        wall_pbr="white_plaster_02",
        wall_repeat=(0.55, 0.55),
        wood_primary=(0.74, 0.59, 0.44),
        wood_dark=(0.42, 0.31, 0.22),
        metal_dark=(0.24, 0.22, 0.20),
        metal_light=(0.80, 0.74, 0.58),
        accent_a=(0.55, 0.63, 0.72),  # muted slate-blue duvet
        accent_b=(0.82, 0.69, 0.56),  # warm sand throw
        accent_c=(0.76, 0.56, 0.50),  # dusty rose cushion
        fabric=(0.88, 0.85, 0.80),
        sky_top=(0.66, 0.80, 0.95),
        sky_bot=(0.98, 0.91, 0.82),
        light_tint_a=(1.00, 0.93, 0.84),
        light_tint_b=(0.90, 0.94, 0.99),
        dado_height=0.0,
        window_mood="sunny_garden",
    ),
    "laundry": RoomPalette(
        wall_upper=(0.92, 0.94, 0.95),
        wall_lower=(0.83, 0.87, 0.89),
        accent_stripe=None,
        ceiling=(0.96, 0.97, 0.98),
        trim=(0.96, 0.96, 0.96),
        pilaster=(0.88, 0.91, 0.92),
        floor_tint=(0.86, 0.88, 0.90),
        floor_pbr="floor_tiles_06",
        floor_fallback="ceramic_tile",
        floor_repeat=(0.85, 0.85),
        wall_pbr="white_plaster_02",
        wall_repeat=(0.55, 0.55),
        wood_primary=(0.78, 0.66, 0.50),
        wood_dark=(0.48, 0.38, 0.28),
        metal_dark=(0.28, 0.30, 0.33),
        metal_light=(0.78, 0.80, 0.82),
        accent_a=(0.46, 0.66, 0.76),  # soft sky blue
        accent_b=(0.78, 0.66, 0.48),  # woven wicker
        accent_c=(0.50, 0.70, 0.60),  # eucalyptus green
        fabric=(0.92, 0.93, 0.94),
        sky_top=(0.64, 0.84, 0.97),
        sky_bot=(0.95, 0.97, 0.99),
        light_tint_a=(0.96, 0.98, 1.00),
        light_tint_b=(0.99, 0.97, 0.93),
        dado_height=0.0,
        window_mood="crisp_day",
    ),
    "office": RoomPalette(
        wall_upper=(0.91, 0.91, 0.89),
        wall_lower=(0.81, 0.82, 0.80),
        accent_stripe=None,
        ceiling=(0.95, 0.95, 0.94),
        trim=(0.30, 0.31, 0.33),
        pilaster=(0.85, 0.85, 0.83),
        floor_tint=(0.80, 0.70, 0.58),
        floor_pbr="oak_veneer_01",
        floor_fallback="wood_plank",
        floor_repeat=(0.60, 0.60),
        wall_pbr="painted_plaster_wall",
        wall_repeat=(0.50, 0.50),
        wood_primary=(0.70, 0.54, 0.38),
        wood_dark=(0.36, 0.28, 0.21),
        metal_dark=(0.20, 0.21, 0.23),
        metal_light=(0.70, 0.72, 0.74),
        accent_a=(0.28, 0.44, 0.60),  # steel blue
        accent_b=(0.74, 0.50, 0.30),  # cognac/amber
        accent_c=(0.34, 0.54, 0.44),  # muted forest green
        fabric=(0.80, 0.81, 0.79),
        sky_top=(0.64, 0.81, 0.95),
        sky_bot=(0.94, 0.95, 0.96),
        light_tint_a=(0.99, 0.97, 0.93),
        light_tint_b=(0.92, 0.96, 1.00),
        dado_height=0.0,
        window_mood="sunny_garden",
    ),
}


def _adapt_palette(archetype: str, inference: dict[str, Any]) -> RoomPalette:
    base = BASE_PALETTES[archetype]
    hint_rgb: tuple[float, float, float] | None = None
    vlm_resp = inference.get("vlm_response") or {}
    raw_wall_rgb = vlm_resp.get("wall_rgb") if isinstance(vlm_resp, dict) else None
    if isinstance(raw_wall_rgb, list) and len(raw_wall_rgb) == 3:
        try:
            vals = [float(c) for c in raw_wall_rgb]
            if all(math.isfinite(c) for c in vals):
                hint_rgb = (_clamp01(vals[0]), _clamp01(vals[1]), _clamp01(vals[2]))
        except (TypeError, ValueError):
            hint_rgb = None
    if hint_rgb is None and inference.get("frame_tone") and inference["frame_tone"].get("wall_hint_rgb"):
        try:
            vals = [float(c) for c in inference["frame_tone"]["wall_hint_rgb"]]
            if len(vals) == 3 and all(math.isfinite(c) for c in vals):
                hint_rgb = (_clamp01(vals[0]), _clamp01(vals[1]), _clamp01(vals[2]))
        except (TypeError, ValueError):
            hint_rgb = None

    if hint_rgb is None:
        return base
    # Keep hint bright & soft so rooms never turn muddy/dark
    lum = 0.2126 * hint_rgb[0] + 0.7152 * hint_rgb[1] + 0.0722 * hint_rgb[2]
    if lum < 0.62:
        boost = 0.62 / max(0.20, lum)
        hint_rgb = _scale_rgb(hint_rgb, min(1.8, boost))
    new_upper = _blend_rgb(base.wall_upper, hint_rgb, 0.22)
    new_lower = _blend_rgb(base.wall_lower, _scale_rgb(hint_rgb, 0.82), 0.18) if base.dado_height > 0 else _blend_rgb(base.wall_lower, hint_rgb, 0.20)
    return RoomPalette(**{**base.__dict__, "wall_upper": new_upper, "wall_lower": new_lower})


def _find_pbr_diffuse(name: str, pbr_dirs: list[Path]) -> Path | None:
    for d in pbr_dirs:
        if not d.is_dir():
            continue
        sub = d / name
        if sub.is_dir():
            for cand in ("diff_1k.png", "diff_1k.jpg", "diff_2k.png", "diff_2k.jpg", "diffuse.png", "diffuse.jpg"):
                p = sub / cand
                if p.is_file():
                    return p
            for p in sorted(sub.iterdir()):
                if p.suffix.lower() in (".png", ".jpg", ".jpeg") and "diff" in p.stem.lower():
                    return p
        for ext in (".png", ".jpg", ".jpeg"):
            p = d / f"{name}{ext}"
            if p.is_file():
                return p
    return None


def _tileable_noise(rng: np.random.Generator, size: int = 512, octaves: int = 4) -> np.ndarray:
    """Fast seamless periodic value noise in [0, 1]."""
    acc = np.zeros((size, size), dtype=np.float32)
    amp = 0.5
    total = 0.0
    for oi in range(octaves):
        grid = max(4, 8 * (2**oi))
        base = rng.random((grid, grid), dtype=np.float32)
        up = np.asarray(Image.fromarray((base * 255).astype(np.uint8)).resize((size, size), Image.Resampling.BICUBIC), dtype=np.float32) / 255.0
        acc += up * amp
        total += amp
        amp *= 0.5
    return acc / max(1e-6, total)


def _tint_and_save_pbr(
    src: Path,
    dst: Path,
    target_rgb: tuple[float, float, float],
    size: int = 512,
    contrast: float = 0.85,
    color_preserve: float = 0.55,
    blur_radius: float = 0.0,
    grid_overlay: int = 0,
    grid_shade: float = 0.86,
) -> None:
    """Load a CC0 diffuse texture, resize, normalize luminance gently toward target_rgb, save PNG."""
    with Image.open(src) as im:
        im = im.convert("RGB").resize((size, size), Image.Resampling.LANCZOS)
        if blur_radius > 0.0:
            im = im.filter(ImageFilter.GaussianBlur(radius=blur_radius))
        arr = np.asarray(im, dtype=np.float32) / 255.0
    gray = (0.2126 * arr[:, :, 0] + 0.7152 * arr[:, :, 1] + 0.0722 * arr[:, :, 2])[:, :, None]
    mean_g = float(np.maximum(0.15, gray.mean()))
    detail = 1.0 + (gray / mean_g - 1.0) * contrast
    tgt = np.asarray(target_rgb, dtype=np.float32)[None, None, :]
    tinted = np.clip(tgt * detail, 0.0, 1.0)
    mean_rgb = np.maximum(0.12, arr.mean(axis=(0, 1), keepdims=True))
    orig_matched = np.clip(arr * (tgt / mean_rgb), 0.0, 1.0)
    out = np.clip(orig_matched * color_preserve + tinted * (1.0 - color_preserve), 0.0, 1.0)
    if grid_overlay >= 2:
        step = size // grid_overlay
        for k in range(grid_overlay):
            p = k * step
            out[p : p + 2, :, :] *= grid_shade
            out[:, p : p + 2, :] *= grid_shade
    elif grid_overlay == 1:
        out[0:2, :, :] *= 0.90
        out[:, 0:2, :] *= 0.90
    Image.fromarray((out * 255.0).astype(np.uint8)).save(dst, format="PNG", optimize=True)


def _gen_plaster_png(dst: Path, rgb: tuple[float, float, float], rng: np.random.Generator, size: int = 512) -> None:
    n = _tileable_noise(rng, size, 4)
    detail = 0.94 + 0.12 * n
    arr = np.clip(np.asarray(rgb, dtype=np.float32)[None, None, :] * detail[:, :, None], 0.0, 1.0)
    Image.fromarray((arr * 255).astype(np.uint8)).save(dst, format="PNG", optimize=True)


def _gen_wood_plank_png(dst: Path, rgb: tuple[float, float, float], rng: np.random.Generator, size: int = 512, planks: int = 6) -> None:
    n = _tileable_noise(rng, size, 3)
    grain_y = np.linspace(0, 1, size, dtype=np.float32)[:, None]
    grain_x = np.linspace(0, 1, size, dtype=np.float32)[None, :]
    grain = 0.5 + 0.5 * np.sin((grain_y * 65.0 + n * 6.0 + grain_x * 2.0) * math.pi)
    arr = np.ones((size, size, 3), dtype=np.float32) * np.asarray(rgb, dtype=np.float32)[None, None, :]
    ph = size // planks
    for pi in range(planks):
        y0, y1 = pi * ph, (pi + 1) * ph if pi < planks - 1 else size
        shift = float(rng.uniform(-0.06, 0.06))
        warm = float(rng.uniform(-0.02, 0.02))
        tone = np.array([1.0 + shift + warm, 1.0 + shift, 1.0 + shift - warm], dtype=np.float32)
        g_slice = 0.88 + 0.18 * grain[y0:y1, :]
        arr[y0:y1, :, :] *= tone[None, None, :] * g_slice[:, :, None]
        # Horizontal seam
        arr[y0 : y0 + 2, :, :] *= 0.52
        # Staggered vertical butt joint
        vx = int(((pi * 173 + 64) % (size - 40)) + 20)
        arr[y0:y1, vx : vx + 2, :] *= 0.55
    Image.fromarray((np.clip(arr, 0, 1) * 255).astype(np.uint8)).save(dst, format="PNG", optimize=True)


def _gen_tile_png(dst: Path, rgb: tuple[float, float, float], rng: np.random.Generator, size: int = 512, cols: int = 4, rows: int = 4, stagger: bool = False, grout: float = 0.68, grout_px: int = 3) -> None:
    n = _tileable_noise(rng, size, 3)
    arr = np.ones((size, size, 3), dtype=np.float32) * np.asarray(rgb, dtype=np.float32)[None, None, :]
    arr *= (0.95 + 0.08 * n)[:, :, None]
    rw, rh = size // cols, size // rows
    g_col = np.asarray(rgb, dtype=np.float32) * grout
    for r in range(rows):
        y0, y1 = r * rh, (r + 1) * rh if r < rows - 1 else size
        off = (rw // 2) if (stagger and r % 2 == 1) else 0
        for c in range(cols + 1):
            x0 = (c * rw + off) % size
            shade = float(rng.uniform(0.955, 1.04))
            xs = (np.arange(x0, x0 + rw)) % size
            arr[y0:y1, xs, :] *= shade
        arr[y0 : y0 + grout_px, :, :] = g_col
        for c in range(cols + 1):
            vx = (c * rw + off) % size
            for dx in range(grout_px):
                arr[y0:y1, (vx + dx) % size, :] = g_col
    Image.fromarray((np.clip(arr, 0, 1) * 255).astype(np.uint8)).save(dst, format="PNG", optimize=True)


def _gen_cardboard_png(dst: Path, rng: np.random.Generator, variant: int = 0, size: int = 512) -> None:
    bases = (
        np.array([0.84, 0.79, 0.72], dtype=np.float32),
        np.array([0.80, 0.77, 0.73], dtype=np.float32),
        np.array([0.86, 0.82, 0.76], dtype=np.float32),
    )
    base = bases[variant % 3]
    n = _tileable_noise(rng, size, 4)
    arr = np.ones((size, size, 3), dtype=np.float32) * base[None, None, :] * (0.90 + 0.18 * n)[:, :, None]
    # Subtle flute lines
    yy = np.arange(size, dtype=np.float32)[:, None]
    arr *= (0.985 + 0.015 * np.sin(yy * 1.4))[:, :, None]
    im = Image.fromarray((np.clip(arr, 0, 1) * 255).astype(np.uint8))
    dr = ImageDraw.Draw(im)
    # Packing tape strip across top seam & center
    tape_col = (212, 188, 146) if variant % 2 == 0 else (196, 168, 124)
    dr.rectangle([0, 0, size, 28], fill=tape_col)
    dr.rectangle([size // 2 - 14, 0, size // 2 + 14, size // 5], fill=tape_col)
    # White shipping label with barcode bars
    lx, ly, lw, lh = 46 + (variant % 2) * 240, 110, 175, 115
    dr.rectangle([lx, ly, lx + lw, ly + lh], fill=(244, 243, 238), outline=(140, 130, 115), width=2)
    dr.rectangle([lx + 12, ly + 12, lx + lw - 12, ly + 30], fill=(45, 48, 54))
    for i in range(3):
        dr.rectangle([lx + 12, ly + 40 + i * 11, lx + lw - 35 - i * 18, ly + 45 + i * 11], fill=(95, 98, 104))
    bx = lx + 14
    while bx < lx + lw - 16:
        bw = int(rng.integers(2, 6))
        dr.rectangle([bx, ly + 76, bx + bw, ly + lh - 12], fill=(28, 28, 30))
        bx += bw + int(rng.integers(2, 5))
    # Subtle handling arrows icon on bottom corner
    ix = size - 110 if variant % 2 == 0 else 46
    iy = size - 105
    dr.rectangle([ix, iy, ix + 68, iy + 68], outline=(58, 44, 30), width=4)
    for ax in (ix + 22, ix + 46):
        dr.line([(ax, iy + 52), (ax, iy + 18)], fill=(58, 44, 30), width=5)
        dr.polygon([(ax, iy + 12), (ax - 8, iy + 26), (ax + 8, iy + 26)], fill=(58, 44, 30))
    dr.line([(ix + 12, iy + 58), (ix + 56, iy + 58)], fill=(58, 44, 30), width=4)
    im.save(dst, format="PNG", optimize=True)


def _gen_pegboard_png(dst: Path, bg_rgb: tuple[float, float, float] = (0.28, 0.32, 0.37), size: int = 512) -> None:
    im = Image.new("RGB", (size, size), _rgb_to_u8(bg_rgb))
    dr = ImageDraw.Draw(im)
    step = 20
    hole = _rgb_to_u8(_scale_rgb(bg_rgb, 0.32))
    rim = _rgb_to_u8(_scale_rgb(bg_rgb, 1.18))
    for y in range(step // 2, size, step):
        for x in range(step // 2, size, step):
            dr.ellipse([x - 4, y - 3, x + 4, y + 5], fill=rim)
            dr.ellipse([x - 3, y - 3, x + 3, y + 3], fill=hole)
    im.save(dst, format="PNG", optimize=True)


def _gen_window_sky_png(dst: Path, pal: RoomPalette, rng: np.random.Generator, w: int = 512, h: int = 384) -> None:
    yy = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None]
    top = np.asarray(pal.sky_top, dtype=np.float32)[None, None, :]
    bot = np.asarray(pal.sky_bot, dtype=np.float32)[None, None, :]
    sky = top * (1.0 - yy[:, :, None] ** 0.75) + bot * (yy[:, :, None] ** 0.75)
    # Soft clouds
    n = _tileable_noise(rng, 512, 4)[:h, :w]
    cloud = np.clip((n - 0.56) * 2.8, 0.0, 1.0) * np.clip((0.72 - yy) * 3.0, 0.0, 1.0)
    sky = sky * (1.0 - cloud[:, :, None] * 0.55) + cloud[:, :, None] * 0.55
    # Warm sun bloom on upper corner
    xx = np.linspace(0.0, 1.0, w, dtype=np.float32)[None, :]
    sun_d = np.sqrt((xx - 0.76) ** 2 + (yy - 0.24) ** 2)
    bloom = np.exp(-(sun_d ** 2) / 0.045)[:, :, None] * 0.28
    sky = np.clip(sky + bloom * np.array([1.0, 0.96, 0.85], dtype=np.float32), 0.0, 1.0)
    im = Image.fromarray((sky * 255).astype(np.uint8))
    dr = ImageDraw.Draw(im)
    # Distant soft silhouette hills/trees/buildings along bottom 22%
    if pal.window_mood == "sunny_garden":
        for i in range(14):
            cx = int(i * (w / 11.0) - 20)
            rad = int(rng.integers(42, 78))
            cy = h - int(rng.integers(10, 42))
            col = (146 + int(rng.integers(-12, 16)), 184 + int(rng.integers(-12, 16)), 142 + int(rng.integers(-10, 14)))
            dr.ellipse([cx - rad, cy - rad, cx + rad, cy + rad], fill=col)
    else:
        for i in range(9):
            bx = int(i * 64 - 10)
            bw = int(rng.integers(38, 62))
            bh = int(rng.integers(48, 98))
            col = (196 + int(rng.integers(-8, 8)), 206 + int(rng.integers(-8, 8)), 218 + int(rng.integers(-8, 8)))
            dr.rectangle([bx, h - bh, bx + bw, h], fill=col)
    im = im.filter(ImageFilter.GaussianBlur(radius=4.5))
    im.save(dst, format="PNG", optimize=True)


def _gen_wall_art_png(dst: Path, pal: RoomPalette, style: int, size: int = 384) -> None:
    """Minimalist tasteful geometric/botanical framed print."""
    bg = (244, 240, 232) if style % 2 == 0 else (238, 242, 238)
    im = Image.new("RGB", (size, size), bg)
    dr = ImageDraw.Draw(im)
    c1 = _rgb_to_u8(pal.accent_a)
    c2 = _rgb_to_u8(pal.accent_b)
    c3 = _rgb_to_u8(pal.wood_dark)
    c4 = _rgb_to_u8(_blend_rgb(pal.accent_c, (0.9, 0.9, 0.9), 0.25))
    if style % 3 == 0:
        # Warm arch + sun + terracotta curve
        dr.ellipse([86, 56, 298, 268], fill=c2)
        dr.rectangle([86, 162, 298, 332], fill=c1)
        dr.ellipse([136, 98, 248, 210], fill=(246, 224, 178))
        dr.arc([105, 190, 279, 340], 180, 360, fill=bg, width=10)
    elif style % 3 == 1:
        # Botanical stem + soft leaves
        dr.ellipse([60, 88, 324, 344], fill=c4)
        dr.line([(192, 334), (192, 84)], fill=c3, width=6)
        for ly, side in ((130, -1), (172, 1), (214, -1), (252, 1), (288, -1)):
            pts = [(192, ly), (192 + side * 66, ly - 24), (192 + side * 44, ly + 18)]
            dr.polygon(pts, fill=c1 if side < 0 else _rgb_to_u8(_scale_rgb(pal.accent_a, 0.78)))
    else:
        # Layered abstract horizon hills
        dr.ellipse([230, 62, 310, 142], fill=c2)
        dr.polygon([(0, 240), (110, 170), (245, 225), (384, 165), (384, 384), (0, 384)], fill=c1)
        dr.polygon([(0, 290), (145, 235), (285, 285), (384, 248), (384, 384), (0, 384)], fill=c3)
    im.save(dst, format="PNG", optimize=True)


def _gen_whiteboard_png(dst: Path, w: int = 512, h: int = 320) -> None:
    im = Image.new("RGB", (w, h), (248, 250, 252))
    dr = ImageDraw.Draw(im)
    # Soft faint grid
    for x in range(0, w, 32):
        dr.line([(x, 0), (x, h)], fill=(236, 240, 244), width=1)
    for y in range(0, h, 32):
        dr.line([(0, y), (w, y)], fill=(236, 240, 244), width=1)
    # Diagram boxes & arrows
    for bx, by, col in ((48, 66, (44, 108, 176)), (204, 66, (42, 138, 102)), (360, 66, (196, 98, 42))):
        dr.rounded_rectangle([bx, by, bx + 106, by + 64], radius=10, outline=col, width=4, fill=(252, 253, 255))
        dr.line([(bx + 18, by + 24), (bx + 86, by + 24)], fill=col, width=4)
        dr.line([(bx + 18, by + 40), (bx + 68, by + 40)], fill=(120, 130, 142), width=3)
    dr.line([(154, 98), (200, 98)], fill=(65, 72, 82), width=4)
    dr.line([(310, 98), (356, 98)], fill=(65, 72, 82), width=4)
    # Trend chart bottom left
    dr.line([(54, 260), (248, 260)], fill=(80, 88, 96), width=3)
    dr.line([(54, 260), (54, 175)], fill=(80, 88, 96), width=3)
    dr.line([(62, 244), (105, 228), (150, 232), (195, 198), (238, 186)], fill=(44, 108, 176), width=4)
    # Checklist bottom right
    for i in range(4):
        yy = 182 + i * 22
        dr.rectangle([296, yy, 310, yy + 14], outline=(42, 138, 102), width=2)
        dr.line([(322, yy + 7), (438 - (i % 2) * 32, yy + 7)], fill=(96, 104, 114), width=3)
    im.save(dst, format="PNG", optimize=True)


def _gen_sign_png(dst: Path, mode: str = "safety", w: int = 384, h: int = 256) -> None:
    if mode == "safety":
        im = Image.new("RGB", (w, h), (246, 200, 38))
        dr = ImageDraw.Draw(im)
        dr.rectangle([10, 10, w - 10, h - 10], outline=(32, 34, 38), width=10)
        dr.rectangle([24, 24, w - 24, 86], fill=(32, 34, 38))
        dr.rectangle([72, 46, w - 72, 64], fill=(246, 200, 38))
        dr.polygon([(w // 2, 108), (w // 2 - 58, 218), (w // 2 + 58, 218)], outline=(32, 34, 38), width=10)
        dr.rectangle([w // 2 - 7, 140, w // 2 + 7, 186], fill=(32, 34, 38))
        dr.ellipse([w // 2 - 8, 196, w // 2 + 8, 212], fill=(32, 34, 38))
    elif mode == "zone":
        im = Image.new("RGB", (w, h), (28, 72, 128))
        dr = ImageDraw.Draw(im)
        dr.rectangle([10, 10, w - 10, h - 10], outline=(244, 246, 248), width=8)
        dr.rectangle([26, 26, w - 26, 92], fill=(242, 146, 30))
        dr.rectangle([66, 52, w - 66, 68], fill=(28, 34, 42))
        # Crisp "A1" geometric glyphs
        dr.polygon([(115, 214), (150, 118), (168, 118), (203, 214), (183, 214), (174, 188), (144, 188), (135, 214)], fill=(248, 248, 250))
        dr.polygon([(150, 172), (168, 172), (159, 142)], fill=(28, 72, 128))
        dr.rectangle([238, 118, 258, 214], fill=(248, 248, 250))
        dr.polygon([(220, 136), (242, 118), (242, 140), (220, 152)], fill=(248, 248, 250))
    else:  # electrical
        im = Image.new("RGB", (w, h), (228, 232, 236))
        dr = ImageDraw.Draw(im)
        dr.rectangle([8, 8, w - 8, h - 8], outline=(68, 74, 82), width=6)
        dr.polygon([(w // 2, 42), (w // 2 - 68, 194), (w // 2 + 68, 194)], fill=(242, 194, 34), outline=(34, 36, 40), width=8)
        dr.polygon([(w // 2 + 6, 78), (w // 2 - 20, 136), (w // 2 + 2, 136), (w // 2 - 12, 180), (w // 2 + 24, 122), (w // 2 + 2, 122)], fill=(34, 36, 40))
    im.save(dst, format="PNG", optimize=True)


def _gen_hazard_stripe_png(dst: Path, size: int = 256) -> None:
    yy, xx = np.mgrid[0:size, 0:size]
    stripe = ((xx + yy) // 32) % 2 == 0
    arr = np.zeros((size, size, 3), dtype=np.uint8)
    arr[stripe] = (224, 174, 36)
    arr[~stripe] = (46, 48, 52)
    Image.fromarray(arr).save(dst, format="PNG", optimize=True)


def _gen_fabric_png(dst: Path, rgb: tuple[float, float, float], rng: np.random.Generator, size: int = 256) -> None:
    yy, xx = np.mgrid[0:size, 0:size]
    weave = 0.94 + 0.04 * np.sin(xx * 0.9) + 0.04 * np.sin(yy * 0.9)
    pleat = 0.92 + 0.14 * np.sin(xx * 2.0 * math.pi / 42.0)
    arr = np.ones((size, size, 3), dtype=np.float32) * np.asarray(rgb, dtype=np.float32)[None, None, :]
    arr *= (weave * pleat)[:, :, None]
    Image.fromarray((np.clip(arr, 0, 1) * 255).astype(np.uint8)).save(dst, format="PNG", optimize=True)


def _prepare_textures_and_materials(
    asset_el: ET.Element,
    assets_dir: Path,
    rel_prefix: str,
    pal: RoomPalette,
    pbr_dirs: list[Path],
    rng: np.random.Generator,
) -> list[str]:
    """Generate/copy all room textures as PNG and emit matching <texture>/<material> tags."""
    assets_dir.mkdir(parents=True, exist_ok=True)
    used_pbr: list[str] = []

    def _add_tex_mat(
        key: str,
        filename: str,
        texuniform: bool,
        repeat: tuple[float, float] = (1.0, 1.0),
        specular: float = 0.08,
        shininess: float = 0.18,
        emission: float = 0.0,
        reflectance: float = 0.0,
    ) -> None:
        tname = f"{PREFIX}tex_{key}"
        mname = f"{PREFIX}mat_{key}"
        rel_file = f"{rel_prefix}/{filename}" if rel_prefix else filename
        ET.SubElement(asset_el, "texture", {"name": tname, "type": "2d", "file": rel_file})
        attrs = {
            "name": mname,
            "texture": tname,
            "texuniform": "true" if texuniform else "false",
            "texrepeat": f"{repeat[0]:.3f} {repeat[1]:.3f}",
            "rgba": "1 1 1 1",
            "specular": f"{specular:.3f}",
            "shininess": f"{shininess:.3f}",
        }
        if emission > 0.0:
            attrs["emission"] = f"{emission:.3f}"
        if reflectance > 0.0:
            attrs["reflectance"] = f"{reflectance:.3f}"
        ET.SubElement(asset_el, "material", attrs)

    def _add_solid_mat(
        key: str,
        rgb: tuple[float, float, float],
        specular: float = 0.12,
        shininess: float = 0.25,
        emission: float = 0.0,
        reflectance: float = 0.0,
        alpha: float = 1.0,
    ) -> None:
        attrs = {
            "name": f"{PREFIX}mat_{key}",
            "rgba": _rgb_str(rgb, alpha),
            "specular": f"{specular:.3f}",
            "shininess": f"{shininess:.3f}",
        }
        if emission > 0.0:
            attrs["emission"] = f"{emission:.3f}"
        if reflectance > 0.0:
            attrs["reflectance"] = f"{reflectance:.3f}"
        ET.SubElement(asset_el, "material", attrs)

    # 1. Wall upper (prefer CC0 PBR plaster; low contrast + gentle blur avoids directional trowel banding)
    wall_src = _find_pbr_diffuse(pal.wall_pbr, pbr_dirs) or _find_pbr_diffuse("plastered_wall", pbr_dirs)
    if wall_src is not None:
        _tint_and_save_pbr(wall_src, assets_dir / "wall_upper.png", pal.wall_upper, size=512, contrast=0.20, color_preserve=0.10, blur_radius=1.1)
        used_pbr.append(f"{pal.wall_pbr}:{wall_src.name}")
    else:
        _gen_plaster_png(assets_dir / "wall_upper.png", pal.wall_upper, rng)
    _add_tex_mat("wall_upper", "wall_upper.png", True, pal.wall_repeat, specular=0.04, shininess=0.08)

    # 2. Wall lower / dado
    if wall_src is not None:
        _tint_and_save_pbr(wall_src, assets_dir / "wall_lower.png", pal.wall_lower, size=512, contrast=0.24, color_preserve=0.12, blur_radius=0.9)
    else:
        _gen_plaster_png(assets_dir / "wall_lower.png", pal.wall_lower, rng)
    _add_tex_mat("wall_lower", "wall_lower.png", True, pal.wall_repeat, specular=0.06, shininess=0.14)

    # 3. Floor (prefer CC0 PBR laminate/concrete/tile; restrain concrete contrast for clean industrial realism)
    floor_src = _find_pbr_diffuse(pal.floor_pbr, pbr_dirs)
    if floor_src is not None:
        if pal.floor_fallback == "epoxy_tile":
            _tint_and_save_pbr(floor_src, assets_dir / "floor.png", pal.floor_tint, size=512, contrast=0.22, color_preserve=0.18, blur_radius=0.8, grid_overlay=2, grid_shade=0.82)
        elif pal.floor_fallback == "concrete":
            _tint_and_save_pbr(floor_src, assets_dir / "floor.png", pal.floor_tint, size=512, contrast=0.22, color_preserve=0.14, blur_radius=0.6, grid_overlay=1)
        else:
            _tint_and_save_pbr(floor_src, assets_dir / "floor.png", pal.floor_tint, size=512, contrast=0.88, color_preserve=0.62)
        used_pbr.append(f"{pal.floor_pbr}:{floor_src.name}")
    elif pal.floor_fallback == "wood_plank":
        _gen_wood_plank_png(assets_dir / "floor.png", pal.floor_tint, rng, planks=6)
    elif pal.floor_fallback == "ceramic_tile":
        _gen_tile_png(assets_dir / "floor.png", pal.floor_tint, rng, cols=4, rows=4, grout=0.76, grout_px=4)
    elif pal.floor_fallback == "epoxy_tile":
        _gen_tile_png(assets_dir / "floor.png", pal.floor_tint, rng, cols=2, rows=2, grout=0.80, grout_px=3)
    else:
        _gen_plaster_png(assets_dir / "floor.png", pal.floor_tint, rng)
    _add_tex_mat("floor", "floor.png", True, pal.floor_repeat, specular=0.10, shininess=0.22)

    # 4. Wood primary & dark (prefer oak_veneer_01 CC0)
    oak_src = _find_pbr_diffuse("oak_veneer_01", pbr_dirs)
    if oak_src is not None:
        _tint_and_save_pbr(oak_src, assets_dir / "wood_primary.png", pal.wood_primary, size=512, contrast=0.90, color_preserve=0.55)
        _tint_and_save_pbr(oak_src, assets_dir / "wood_dark.png", pal.wood_dark, size=512, contrast=0.90, color_preserve=0.55)
        used_pbr.append(f"oak_veneer_01:{oak_src.name}")
    else:
        _gen_wood_plank_png(assets_dir / "wood_primary.png", pal.wood_primary, rng, planks=5)
        _gen_wood_plank_png(assets_dir / "wood_dark.png", pal.wood_dark, rng, planks=5)
    _add_tex_mat("wood_primary", "wood_primary.png", True, (0.9, 0.9), specular=0.14, shininess=0.28)
    _add_tex_mat("wood_dark", "wood_dark.png", True, (0.9, 0.9), specular=0.14, shininess=0.28)

    # 5. Subway tile backsplash
    _gen_tile_png(assets_dir / "subway_tile.png", (0.95, 0.94, 0.92), rng, cols=4, rows=8, stagger=True, grout=0.72, grout_px=3)
    _add_tex_mat("subway_tile", "subway_tile.png", True, (1.4, 1.4), specular=0.28, shininess=0.55)

    # 6. Procedural specialty textures (single-panel UV, texuniform=false)
    for vi in range(3):
        _gen_cardboard_png(assets_dir / f"cardboard_{vi}.png", rng, variant=vi)
        _add_tex_mat(f"cardboard_{vi}", f"cardboard_{vi}.png", False, (1.0, 1.0), specular=0.04, shininess=0.08)

    _gen_pegboard_png(assets_dir / "pegboard.png", bg_rgb=(0.28, 0.32, 0.37))
    _add_tex_mat("pegboard", "pegboard.png", True, (1.5, 1.5), specular=0.18, shininess=0.35)

    _gen_window_sky_png(assets_dir / "window_sky.png", pal, rng)
    _add_tex_mat("window_sky", "window_sky.png", False, (1.0, 1.0), specular=0.05, shininess=0.1, emission=0.78)

    for si in range(3):
        _gen_wall_art_png(assets_dir / f"art_{si}.png", pal, si)
        _add_tex_mat(f"art_{si}", f"art_{si}.png", False, (1.0, 1.0), specular=0.06, shininess=0.12)

    _gen_whiteboard_png(assets_dir / "whiteboard.png")
    _add_tex_mat("whiteboard", "whiteboard.png", False, (1.0, 1.0), specular=0.25, shininess=0.50)

    _gen_sign_png(assets_dir / "sign_safety.png", "safety")
    _add_tex_mat("sign_safety", "sign_safety.png", False, (1.0, 1.0), specular=0.08, shininess=0.18)
    _gen_sign_png(assets_dir / "sign_zone.png", "zone")
    _add_tex_mat("sign_zone", "sign_zone.png", False, (1.0, 1.0), specular=0.08, shininess=0.18)
    _gen_sign_png(assets_dir / "sign_elec.png", "electrical")
    _add_tex_mat("sign_elec", "sign_elec.png", False, (1.0, 1.0), specular=0.08, shininess=0.18)

    _gen_hazard_stripe_png(assets_dir / "hazard.png")
    _add_tex_mat("hazard", "hazard.png", True, (2.2, 2.2), specular=0.08, shininess=0.16)

    _gen_fabric_png(assets_dir / "fabric_curtain.png", pal.fabric, rng)
    _add_tex_mat("fabric_curtain", "fabric_curtain.png", True, (1.0, 1.0), specular=0.02, shininess=0.05)

    # 7. Solid architectural & prop materials
    _add_solid_mat("ceiling", pal.ceiling, specular=0.02, shininess=0.05)
    _add_solid_mat("trim", pal.trim, specular=0.10, shininess=0.22)
    _add_solid_mat("pilaster", pal.pilaster, specular=0.05, shininess=0.10)
    if pal.accent_stripe is not None:
        _add_solid_mat("stripe", pal.accent_stripe, specular=0.08, shininess=0.18)
    _add_solid_mat("metal_dark", pal.metal_dark, specular=0.45, shininess=0.50)
    _add_solid_mat("metal_light", pal.metal_light, specular=0.60, shininess=0.62)
    _add_solid_mat("brass", (0.80, 0.66, 0.34), specular=0.70, shininess=0.68)
    _add_solid_mat("chrome", (0.84, 0.86, 0.88), specular=0.78, shininess=0.75)
    _add_solid_mat("white_matte", (0.94, 0.94, 0.93), specular=0.08, shininess=0.18)
    _add_solid_mat("cream", (0.93, 0.90, 0.84), specular=0.10, shininess=0.22)
    _add_solid_mat("dark_glass", (0.12, 0.15, 0.18), specular=0.75, shininess=0.80)
    _add_solid_mat("quartz", (0.92, 0.91, 0.89), specular=0.22, shininess=0.45)
    _add_solid_mat("accent_a", pal.accent_a, specular=0.14, shininess=0.26)
    _add_solid_mat("accent_a_dark", _scale_rgb(pal.accent_a, 0.82), specular=0.14, shininess=0.26)
    _add_solid_mat("accent_b", pal.accent_b, specular=0.14, shininess=0.26)
    _add_solid_mat("accent_c", pal.accent_c, specular=0.14, shininess=0.26)
    _add_solid_mat("leaf_a", (0.24, 0.48, 0.25), specular=0.08, shininess=0.16)
    _add_solid_mat("leaf_b", (0.34, 0.58, 0.30), specular=0.08, shininess=0.16)
    _add_solid_mat("soil", (0.22, 0.16, 0.12), specular=0.02, shininess=0.04)
    _add_solid_mat("terracotta", (0.74, 0.42, 0.29), specular=0.08, shininess=0.16)
    _add_solid_mat("led_panel", (1.0, 0.99, 0.96), specular=0.05, shininess=0.10, emission=0.88)
    _add_solid_mat("led_warm", (1.0, 0.91, 0.72), specular=0.05, shininess=0.10, emission=0.86)
    _add_solid_mat("lamp_shade", (0.99, 0.93, 0.80), specular=0.04, shininess=0.08, emission=0.68)
    _add_solid_mat("safety_yellow", (0.86, 0.68, 0.14), specular=0.10, shininess=0.20)
    _add_solid_mat("bin_blue", (0.18, 0.44, 0.72), specular=0.18, shininess=0.30)
    _add_solid_mat("bin_teal", (0.16, 0.54, 0.52), specular=0.18, shininess=0.30)
    _add_solid_mat("bin_amber", (0.86, 0.54, 0.14), specular=0.18, shininess=0.30)
    _add_solid_mat("bin_red", (0.74, 0.22, 0.20), specular=0.18, shininess=0.30)
    _add_solid_mat("bin_gray", (0.48, 0.51, 0.55), specular=0.16, shininess=0.28)
    _add_solid_mat("green_led", (0.20, 0.90, 0.34), emission=0.90)
    _add_solid_mat("amber_led", (0.96, 0.68, 0.14), emission=0.90)
    _add_solid_mat("book_navy", (0.18, 0.28, 0.44), specular=0.08, shininess=0.14)
    _add_solid_mat("book_olive", (0.34, 0.44, 0.28), specular=0.08, shininess=0.14)
    _add_solid_mat("book_rust", (0.64, 0.30, 0.22), specular=0.08, shininess=0.14)
    _add_solid_mat("book_ochre", (0.78, 0.62, 0.28), specular=0.08, shininess=0.14)
    _add_solid_mat("book_cream", (0.86, 0.82, 0.74), specular=0.06, shininess=0.12)
    _add_solid_mat("wicker", (0.74, 0.61, 0.42), specular=0.05, shininess=0.10)
    _add_solid_mat("linen_white", (0.95, 0.94, 0.91), specular=0.02, shininess=0.05)

    # Fallback gradient skybox only if scene has none
    has_sky = any(t.tag == "texture" and t.get("type") == "skybox" for t in asset_el)
    if not has_sky:
        ET.SubElement(
            asset_el,
            "texture",
            {
                "name": f"{PREFIX}skybox",
                "type": "skybox",
                "builtin": "gradient",
                "rgb1": _rgb3_str(pal.sky_top),
                "rgb2": _rgb3_str(pal.sky_bot),
                "width": "256",
                "height": "1536",
            },
        )
    return used_pbr


# ---------------------------------------------------------------------------
# Wall-Frame Geometry Builder & Spatial Safety Planner
# ---------------------------------------------------------------------------

@dataclass
class WallSpec:
    """Right-handed wall frame: origin at inner center-bottom, u along wall right (when facing wall from inside),
    v inward normal into room, z up (+Z). Span along u is [-half_u, +half_u]."""
    role: str  # "back", "front", "left", "right"
    origin: np.ndarray  # (3,)
    u_axis: np.ndarray  # (3,) horizontal right when standing inside looking AT the wall
    v_axis: np.ndarray  # (3,) horizontal inward normal into room
    half_u: float
    height: float

    def to_world(self, u: float, v: float, z: float) -> np.ndarray:
        return self.origin + u * self.u_axis + v * self.v_axis + np.array([0.0, 0.0, z], dtype=np.float64)

    def frame_rot(self, yaw_rad: float = 0.0) -> np.ndarray:
        """Proper right-handed rotation (det=+1): local +X=u (right along wall),
        local +Y=-v (into wall, so +X x +Y = +Z), local +Z=world +Z (up)."""
        base = np.column_stack([self.u_axis, -self.v_axis, np.array([0.0, 0.0, 1.0], dtype=np.float64)])
        return base @ _rot_z(yaw_rad) if abs(yaw_rad) > 1e-9 else base

    def aabb_world(self, u0: float, u1: float, v0: float, v1: float, z0: float, z1: float) -> tuple[float, float, float, float, float, float]:
        corners = [
            self.to_world(u, v, z)
            for u in (u0, u1)
            for v in (v0, v1)
            for z in (z0, z1)
        ]
        arr = np.asarray(corners, dtype=np.float64)
        return (
            float(arr[:, 0].min()), float(arr[:, 0].max()),
            float(arr[:, 1].min()), float(arr[:, 1].max()),
            float(arr[:, 2].min()), float(arr[:, 2].max()),
        )


def _fix_panel_rot(wall: WallSpec) -> np.ndarray:
    """Right-handed rotation for PIL-upright wall panels facing +v (inward).
    For wall +Y (normal v=(0,-1,0), u=(1,0,0)):
      +X_loc = u = (1,0,0) (right)
      +Y_loc = z = (0,0,1) (up)
      +Z_loc = u x z = (0,-1,0) = +v (toward viewer)!
    Matches rot_x(+90 deg) verified upright in MuJoCo 4.1.0!"""
    r = np.column_stack([wall.u_axis, np.array([0.0, 0.0, 1.0], dtype=np.float64), np.cross(wall.u_axis, np.array([0.0, 0.0, 1.0], dtype=np.float64))])
    return r


@dataclass
class SceneContext:
    root_el: ET.Element
    room_body: ET.Element
    pal: RoomPalette
    rng: np.random.Generator
    walls: dict[str, WallSpec]
    rx_min: float
    rx_max: float
    ry_min: float
    ry_max: float
    floor_z: float
    room_h: float
    ws_xy: tuple[float, float, float, float]
    keepout_xy: tuple[float, float, float, float]
    ws_targets: list[np.ndarray]
    cameras: list[tuple[str, np.ndarray]]
    camera_frustums: list[CameraFrustum] = field(default_factory=list)
    corridor_pad_xy: float = 0.30
    corridor_pad_z: float = 0.26
    placed_3d: list[tuple[str, tuple[float, float, float, float, float, float]]] = field(default_factory=list)
    placed_wall_rects: dict[str, list[tuple[str, float, float, float, float]]] = field(default_factory=lambda: {"back": [], "front": [], "left": [], "right": []})
    placed_log: list[dict[str, Any]] = field(default_factory=list)
    skipped_log: list[dict[str, Any]] = field(default_factory=list)
    placed_item_geoms: list[tuple[str, tuple[float, float, float, float, float, float], list[str]]] = field(default_factory=list)
    emitted_geom_names: list[str] = field(default_factory=list)
    geom_counter: int = 0
    item_counter: int = 0

    def _next_gname(self, tag: str) -> str:
        self.geom_counter += 1
        gname = f"{PREFIX}{tag}_{self.geom_counter:04d}"
        self.emitted_geom_names.append(gname)
        return gname

    def add_world_geom(
        self,
        tag: str,
        gtype: str,
        pos: tuple[float, float, float],
        size: tuple[float, ...],
        mat: str,
        quat: tuple[float, float, float, float] | None = None,
        parent: ET.Element | None = None,
    ) -> ET.Element:
        attrs = {
            "name": self._next_gname(tag),
            "type": gtype,
            "pos": f"{pos[0]:.5f} {pos[1]:.5f} {pos[2]:.5f}",
            "size": " ".join(f"{max(1e-4, float(s)):.5f}" for s in size),
            "material": f"{PREFIX}mat_{mat}",
            "contype": "0",
            "conaffinity": "0",
            "group": "2",
            "mass": "0",
        }
        if quat is not None:
            attrs["quat"] = _quat_str(quat)
        # Always attach directly to room_body (which is <worldbody>) so zero child bodies are created
        # (immune to compiler settotalmass / boundmass / inherited default geom mass).
        return ET.SubElement(self.room_body, "geom", attrs)

    def add_wall_box(
        self,
        wall: WallSpec,
        tag: str,
        u: float,
        v: float,
        z: float,
        hu: float,
        hv: float,
        hz: float,
        mat: str,
        yaw_rad: float = 0.0,
        parent: ET.Element | None = None,
    ) -> None:
        pos = wall.to_world(u, v, z)
        q = _mat3_to_quat(wall.frame_rot(yaw_rad))
        self.add_world_geom(tag, "box", (float(pos[0]), float(pos[1]), float(pos[2])), (hu, hv, hz), mat, q, parent)

    def add_wall_cyl(
        self,
        wall: WallSpec,
        tag: str,
        u: float,
        v: float,
        z: float,
        radius: float,
        half_len: float,
        mat: str,
        rot_local: np.ndarray | None = None,
        parent: ET.Element | None = None,
    ) -> None:
        pos = wall.to_world(u, v, z)
        r = wall.frame_rot() @ (rot_local if rot_local is not None else np.eye(3))
        q = _mat3_to_quat(r)
        self.add_world_geom(tag, "cylinder", (float(pos[0]), float(pos[1]), float(pos[2])), (radius, half_len), mat, q, parent)

    def add_wall_panel(
        self,
        wall: WallSpec,
        tag: str,
        u: float,
        v: float,
        z: float,
        hu: float,
        hz: float,
        thickness: float,
        mat: str,
        parent: ET.Element | None = None,
    ) -> None:
        """Thin upright textured panel facing inward (+v) with 1:1 non-mirrored PIL UV."""
        pos = wall.to_world(u, v, z)
        q = _mat3_to_quat(_fix_panel_rot(wall))
        self.add_world_geom(tag, "box", (float(pos[0]), float(pos[1]), float(pos[2])), (hu, hz, max(0.001, thickness * 0.5)), mat, q, parent)

    def add_wall_ellipsoid(
        self,
        wall: WallSpec,
        tag: str,
        u: float,
        v: float,
        z: float,
        rx: float,
        ry: float,
        rz: float,
        mat: str,
        rot_local: np.ndarray | None = None,
        parent: ET.Element | None = None,
    ) -> None:
        pos = wall.to_world(u, v, z)
        r = wall.frame_rot() @ (rot_local if rot_local is not None else np.eye(3))
        q = _mat3_to_quat(r)
        self.add_world_geom(tag, "ellipsoid", (float(pos[0]), float(pos[1]), float(pos[2])), (rx, ry, rz), mat, q, parent)

    def check_wall_slot(
        self,
        wall_role: str,
        u_center: float,
        width: float,
        depth: float,
        z0: float,
        z1: float,
        v_start: float = 0.012,
        check_sightline: bool = True,
        pad_wall_u: float = 0.08,
        pad_wall_z: float = 0.06,
        edge_margin: float = 0.22,
    ) -> tuple[bool, str, tuple[float, float, float, float, float, float]]:
        wall = self.walls[wall_role]
        u0, u1 = u_center - width * 0.5, u_center + width * 0.5
        v0, v1 = 0.0, v_start + depth
        aabb = wall.aabb_world(u0, u1, v0, v1, z0, z1)
        if u0 < -wall.half_u + edge_margin or u1 > wall.half_u - edge_margin:
            return False, "out_of_wall_span", aabb
        if z1 > self.room_h - 0.08 or z0 < 0.0:
            return False, "out_of_height", aabb
        # Check 2D keepout (expanded workspace) with +0.09m pad for handles/sills/curtain rods/overhangs
        if _aabb_overlap_2d((aabb[0], aabb[1], aabb[2], aabb[3]), self.keepout_xy, pad=0.09):
            return False, "keepout_overlap", aabb
        # Check 2D wall elevation rect overlap (windows, doors, art, furniture on same wall)
        for _nm, ru0, ru1, rz0, rz1 in self.placed_wall_rects[wall_role]:
            if not (u1 + pad_wall_u <= ru0 or ru1 + pad_wall_u <= u0 or z1 + pad_wall_z <= rz0 or rz1 + pad_wall_z <= z0):
                return False, f"wall_overlap:{_nm}", aabb
        # Check 3D overlap with already-placed furniture (catches corner collisions!)
        for _nm, pb in self.placed_3d:
            if _aabb_overlap_3d(aabb, pb, pad_xy=0.08, pad_z=0.03):
                return False, f"furniture_overlap:{_nm}", aabb
        # Check camera proximity, protected sightline corridor (>=0.30m), and foreground frustum intrusion
        if check_sightline:
            bmin = np.array(
                [aabb[0] - self.corridor_pad_xy, aabb[2] - self.corridor_pad_xy, aabb[4] - self.corridor_pad_z],
                dtype=np.float64,
            )
            bmax = np.array(
                [aabb[1] + self.corridor_pad_xy, aabb[3] + self.corridor_pad_xy, aabb[5] + self.corridor_pad_z],
                dtype=np.float64,
            )
            for cname, cpos in self.cameras:
                if _point_to_aabb_dist(cpos, bmin, bmax) < 0.45:
                    return False, f"cam_proximity:{cname}", aabb
                for tgt in self.ws_targets:
                    if _segment_intersects_aabb(cpos, tgt, bmin, bmax):
                        return False, f"blocked_sightline:{cname}", aabb
            for fr in self.camera_frustums:
                if _aabb_intersects_foreground_frustum(aabb, fr):
                    return False, f"blocked_frustum:{fr.name}", aabb
        return True, "ok", aabb

    def try_place_on_wall(
        self,
        name: str,
        candidates: list[tuple[str, float]],
        width: float,
        depth: float,
        z0: float,
        z1: float,
        builder_fn: Any,
        v_start: float = 0.012,
        check_sightline: bool = True,
        pad_wall_u: float = 0.08,
        pad_wall_z: float = 0.06,
        edge_margin: float = 0.22,
        register_3d: bool = True,
    ) -> tuple[str, float] | None:
        reasons: list[str] = []
        # Expand candidates with automatic outward-push offsets along the same wall when occluded by camera corridor/frustum
        probe_queue: list[tuple[str, float, bool]] = [(w, u, False) for w, u in candidates]
        seen: set[tuple[str, int]] = {(w, int(round(u * 100))) for w, u in candidates}
        idx = 0
        while idx < len(probe_queue):
            wall_role, u_center, was_pushed = probe_queue[idx]
            idx += 1
            ok, reason, aabb = self.check_wall_slot(
                wall_role, u_center, width, depth, z0, z1,
                v_start=v_start, check_sightline=check_sightline,
                pad_wall_u=pad_wall_u, pad_wall_z=pad_wall_z, edge_margin=edge_margin,
            )
            if ok:
                self.item_counter += 1
                wall = self.walls[wall_role]
                g_start = len(self.emitted_geom_names)
                builder_fn(self, wall, u_center, v_start, z0, width, depth, z1 - z0, self.room_body)
                item_gnames = self.emitted_geom_names[g_start:]
                self.placed_item_geoms.append((name, aabb, item_gnames))
                self.placed_wall_rects[wall_role].append((name, u_center - width * 0.5, u_center + width * 0.5, z0, z1))
                if register_3d:
                    self.placed_3d.append((name, aabb))
                self.placed_log.append({
                    "name": name,
                    "wall": wall_role,
                    "u": round(u_center, 3),
                    "w_d_h": [round(width, 3), round(depth, 3), round(z1 - z0, 3)],
                    "z_range": [round(z0, 3), round(z1, 3)],
                    "aabb_xyz": [round(v, 3) for v in aabb],
                    "frustum_pushed": bool(was_pushed),
                })
                return (wall_role, u_center)
            reasons.append(f"{wall_role}@{u_center:.2f}:{reason}")
            if (not was_pushed) and reason.startswith(("blocked_sightline:", "blocked_frustum:", "cam_proximity:")):
                for du in (-0.40, 0.40, -0.80, 0.80, -1.20, 1.20):
                    u_shift = float(u_center + du)
                    key = (wall_role, int(round(u_shift * 100)))
                    if key not in seen:
                        seen.add(key)
                        probe_queue.append((wall_role, u_shift, True))
        self.skipped_log.append({"name": name, "reasons": reasons[:8]})
        return None


# ---------------------------------------------------------------------------
# Reusable Multi-Part Architectural & Furniture Builders
# ---------------------------------------------------------------------------

def _build_architectural_shell(ctx: SceneContext) -> None:
    pal = ctx.pal
    wt = 0.08
    fz = ctx.floor_z
    rh = ctx.room_h
    cx = 0.5 * (ctx.rx_min + ctx.rx_max)
    cy = 0.5 * (ctx.ry_min + ctx.ry_max)
    hx = 0.5 * (ctx.rx_max - ctx.rx_min)
    hy = 0.5 * (ctx.ry_max - ctx.ry_min)
    shell = ctx.room_body

    # Floor (top at floor_z exactly, extends under walls)
    ctx.add_world_geom("floor", "box", (cx, cy, fz - 0.025), (hx + wt + 0.1, hy + wt + 0.1, 0.025), "floor", parent=shell)
    # Ceiling (bottom at floor_z + room_h)
    ctx.add_world_geom("ceiling", "box", (cx, cy, fz + rh + 0.025), (hx + wt + 0.1, hy + wt + 0.1, 0.025), "ceiling", parent=shell)

    # 4 outer walls (overlapping at corners to prevent hairline gaps)
    for role, wall in ctx.walls.items():
        hu = wall.half_u + wt + 0.05
        ctx.add_wall_box(wall, f"wall_{role}", 0.0, -wt * 0.5, rh * 0.5, hu, wt * 0.5, rh * 0.5 + 0.02, "wall_upper", parent=shell)
        # Optional industrial dado lower band + accent stripe
        if pal.dado_height > 0.05:
            dh = pal.dado_height
            ctx.add_wall_box(wall, f"dado_{role}", 0.0, 0.002, dh * 0.5, wall.half_u, 0.002, dh * 0.5, "wall_lower", parent=shell)
            if pal.accent_stripe is not None:
                ctx.add_wall_box(wall, f"stripe_{role}", 0.0, 0.005, dh + 0.018, wall.half_u, 0.004, 0.018, "stripe", parent=shell)
        # Baseboard & crown molding
        ctx.add_wall_box(wall, f"baseboard_{role}", 0.0, 0.008, 0.055, wall.half_u, 0.008, 0.055, "trim", parent=shell)
        ctx.add_wall_box(wall, f"crown_{role}", 0.0, 0.012, rh - 0.032, wall.half_u, 0.012, 0.032, "trim", parent=shell)

    # 4 corner vertical pilasters (seamless architectural framing)
    pil_h = 0.08
    for sx in (ctx.rx_min + pil_h, ctx.rx_max - pil_h):
        for sy in (ctx.ry_min + pil_h, ctx.ry_max - pil_h):
            ctx.add_world_geom("pilaster", "box", (sx, sy, fz + rh * 0.5), (pil_h, pil_h, rh * 0.5), "pilaster", parent=shell)
            ctx.add_world_geom("pil_base", "box", (sx, sy, fz + 0.06), (pil_h + 0.01, pil_h + 0.01, 0.06), "trim", parent=shell)

    # Ceiling architectural ribs & recessed LED panel fixtures
    n_ribs = 3
    for i in range(n_ribs):
        t = (i + 1) / (n_ribs + 1)
        ry = ctx.ry_min + t * (2.0 * hy)
        ctx.add_world_geom("ceil_beam", "box", (cx, ry, fz + rh - 0.025), (hx - 0.14, 0.045, 0.025), "pilaster", parent=shell)
    led_mat = "led_warm" if pal.window_mood == "sunny_garden" else "led_panel"
    for fx in (-0.30, 0.30):
        for fy in (-0.28, 0.28):
            lx = cx + fx * (2.0 * hx)
            ly = cy + fy * (2.0 * hy)
            ctx.add_world_geom("led_frame", "box", (lx, ly, fz + rh - 0.018), (0.58, 0.16, 0.018), "metal_light", parent=shell)
            ctx.add_world_geom("led_glow", "box", (lx, ly, fz + rh - 0.032), (0.53, 0.12, 0.008), led_mat, parent=shell)


def _b_window(ctx: SceneContext, wall: WallSpec, u: float, v0: float, z0: float, w: float, d: float, h: float, grp: ET.Element, curtains: bool = False, blinds: bool = False) -> None:
    """Build window (plus optional blinds or pleated curtains) strictly inside its registered (w, v0+d, h) box."""
    v_max = v0 + d
    ft = 0.055  # frame rail width
    if curtains:
        rod_pad_u = 0.22
        top_pad = 0.10
        bot_pad = min(0.76, max(0.04, h - 1.18))
        gw = max(0.45, w - 2.0 * rod_pad_u)
        gz0 = z0 + bot_pad
        gh = max(0.45, h - top_pad - bot_pad)
    else:
        sill_pad_u = 0.06
        sill_pad_z = 0.032
        gw = max(0.45, w - 2.0 * sill_pad_u)
        gz0 = z0 + sill_pad_z
        gh = max(0.35, h - sill_pad_z)
    gzc = gz0 + gh * 0.5
    # Glowing sky/horizon view panel
    ctx.add_wall_panel(wall, "win_sky", u, 0.010, gzc, gw * 0.5 - ft * 0.7, gh * 0.5 - ft * 0.7, 0.008, "window_sky", grp)
    # Outer frame casing
    frame_mat = "metal_dark" if blinds else "trim"
    ctx.add_wall_box(wall, "win_top", u, 0.026, gz0 + gh - ft * 0.5, gw * 0.5, 0.024, ft * 0.5, frame_mat, parent=grp)
    ctx.add_wall_box(wall, "win_bot", u, 0.026, gz0 + ft * 0.5, gw * 0.5, 0.024, ft * 0.5, frame_mat, parent=grp)
    ctx.add_wall_box(wall, "win_l", u - gw * 0.5 + ft * 0.5, 0.026, gzc, ft * 0.5, 0.024, gh * 0.5, frame_mat, parent=grp)
    ctx.add_wall_box(wall, "win_r", u + gw * 0.5 - ft * 0.5, 0.026, gzc, ft * 0.5, 0.024, gh * 0.5, frame_mat, parent=grp)
    # Protruding windowsill (strictly inside [u-w/2, u+w/2], [0, v_max], [z0, z0+h])
    sill_mat = "wood_primary" if curtains else "trim"
    sill_hu = min(w * 0.5 - 0.004, gw * 0.5 + 0.052)
    sill_hv = min(0.054, max(0.020, (v_max - 0.004) * 0.5))
    ctx.add_wall_box(wall, "win_sill", u, sill_hv + 0.002, max(z0 + 0.018, gz0 - 0.012), sill_hu, sill_hv, 0.016, sill_mat, parent=grp)
    # Mullions (3 cols x 2 rows)
    for frac in (-1.0 / 6.0, 1.0 / 6.0):
        ctx.add_wall_box(wall, "win_mv", u + frac * gw, 0.024, gzc, 0.014, 0.016, gh * 0.5 - ft * 0.5, frame_mat, parent=grp)
    ctx.add_wall_box(wall, "win_mh", u, 0.024, gz0 + gh * 0.58, gw * 0.5 - ft * 0.5, 0.014, 0.014, frame_mat, parent=grp)
    if blinds:
        n_slats = 7
        for i in range(n_slats):
            sz = gz0 + gh - ft - 0.025 - i * 0.042
            ctx.add_wall_box(wall, "blind", u, 0.036, sz, gw * 0.5 - ft, 0.010, 0.008, "white_matte", parent=grp)
    if curtains:
        # Curtain rod + pleated side panels strictly inside registered (w, v_max, h) box
        rod_z = z0 + h - 0.024
        rod_hl = w * 0.5 - 0.006
        rod_v = min(v_max - 0.016, 0.092)
        ctx.add_wall_cyl(wall, "curt_rod", u, rod_v, rod_z, 0.011, rod_hl, "metal_dark", rot_local=_rot_y(math.pi * 0.5), parent=grp)
        curt_bot = z0 + 0.010
        curt_top = rod_z - 0.012
        curt_h = max(0.30, curt_top - curt_bot)
        curt_zc = curt_bot + curt_h * 0.5
        pleat_r = 0.023
        for side in (-1.0, 1.0):
            base_u = u + side * (gw * 0.5 + 0.068)
            for pi in range(5):
                pu = base_u + (pi - 2) * 0.030
                pv = min(v_max - pleat_r - 0.004, 0.086 + (pi % 2) * 0.018)
                ctx.add_wall_cyl(wall, "curt_p", pu, pv, curt_zc, pleat_r, curt_h * 0.5, "fabric_curtain", parent=grp)


def _b_door(ctx: SceneContext, wall: WallSpec, u: float, v0: float, z0: float, w: float, d: float, h: float, grp: ET.Element) -> None:
    zc = z0 + h * 0.5
    jt = 0.06
    ctx.add_wall_box(wall, "door_slab", u, 0.018, zc, w * 0.5 - jt * 0.5, 0.016, h * 0.5 - jt * 0.3, "wood_primary", parent=grp)
    # Casing
    ctx.add_wall_box(wall, "door_top", u, 0.026, z0 + h - jt * 0.5, w * 0.5, 0.024, jt * 0.5, "trim", parent=grp)
    ctx.add_wall_box(wall, "door_l", u - w * 0.5 + jt * 0.5, 0.026, zc, jt * 0.5, 0.024, h * 0.5, "trim", parent=grp)
    ctx.add_wall_box(wall, "door_r", u + w * 0.5 - jt * 0.5, 0.026, zc, jt * 0.5, 0.024, h * 0.5, "trim", parent=grp)
    # Recessed style molding panels
    for pz, ph in ((0.46, 0.54), (1.38, 0.88)):
        ctx.add_wall_box(wall, "door_pan", u, 0.036, z0 + pz, w * 0.31, 0.004, ph * 0.5, "wood_dark", parent=grp)
    # Lever handle
    hu = u + w * 0.34
    ctx.add_wall_cyl(wall, "door_rose", hu, 0.040, z0 + 0.98, 0.028, 0.008, "chrome", rot_local=_rot_x(math.pi * 0.5), parent=grp)
    ctx.add_wall_box(wall, "door_lever", hu - 0.045, 0.068, z0 + 0.98, 0.055, 0.010, 0.010, "chrome", parent=grp)


def _b_framed_art(ctx: SceneContext, wall: WallSpec, u: float, v0: float, z0: float, w: float, d: float, h: float, grp: ET.Element, style: int = 0) -> None:
    zc = z0 + h * 0.5
    ft = 0.028
    ctx.add_wall_box(wall, "art_back", u, 0.012, zc, w * 0.5 - ft * 0.5, 0.005, h * 0.5 - ft * 0.5, "white_matte", parent=grp)
    ctx.add_wall_panel(wall, "art_img", u, 0.019, zc, w * 0.5 - ft - 0.032, h * 0.5 - ft - 0.032, 0.004, f"art_{style % 3}", grp)
    ctx.add_wall_box(wall, "art_t", u, 0.016, z0 + h - ft * 0.5, w * 0.5, 0.014, ft * 0.5, "wood_dark", parent=grp)
    ctx.add_wall_box(wall, "art_b", u, 0.016, z0 + ft * 0.5, w * 0.5, 0.014, ft * 0.5, "wood_dark", parent=grp)
    ctx.add_wall_box(wall, "art_l", u - w * 0.5 + ft * 0.5, 0.016, zc, ft * 0.5, 0.014, h * 0.5, "wood_dark", parent=grp)
    ctx.add_wall_box(wall, "art_r", u + w * 0.5 - ft * 0.5, 0.016, zc, ft * 0.5, 0.014, h * 0.5, "wood_dark", parent=grp)


def _add_potted_plant_at(ctx: SceneContext, wall: WallSpec, u: float, v: float, z0: float, scale: float, grp: ET.Element, pot_mat: str = "terracotta") -> None:
    pot_h = 0.28 * scale
    pot_r = 0.14 * scale
    ctx.add_wall_cyl(wall, "pot", u, v, z0 + pot_h * 0.5, pot_r, pot_h * 0.5, pot_mat, parent=grp)
    ctx.add_wall_cyl(wall, "pot_rim", u, v, z0 + pot_h - 0.018 * scale, pot_r * 1.12, 0.020 * scale, pot_mat, parent=grp)
    ctx.add_wall_cyl(wall, "soil", u, v, z0 + pot_h - 0.008 * scale, pot_r * 0.94, 0.008 * scale, "soil", parent=grp)
    # Main stem & layered angled leaf fronds
    stem_h = 0.52 * scale
    ctx.add_wall_cyl(wall, "stem", u, v, z0 + pot_h + stem_h * 0.45, 0.016 * scale, stem_h * 0.45, "wood_dark", parent=grp)
    for tier in range(3):
        n_leaves = 5 + tier
        tz = z0 + pot_h + (0.18 + tier * 0.18) * scale
        rad_out = (0.14 - tier * 0.025) * scale
        l_len = (0.16 - tier * 0.022) * scale
        for li in range(n_leaves):
            ang = li * (2.0 * math.pi / n_leaves) + tier * 0.55
            lu = u + math.cos(ang) * rad_out
            lv = v + math.sin(ang) * rad_out
            rot = _rot_z(ang) @ _rot_y(0.55 - tier * 0.12)
            lmat = "leaf_a" if (li + tier) % 2 == 0 else "leaf_b"
            ctx.add_wall_ellipsoid(wall, "leaf", lu, lv, tz, l_len, 0.068 * scale, 0.022 * scale, lmat, rot_local=rot, parent=grp)
    ctx.add_wall_ellipsoid(wall, "leaf_top", u, v, z0 + pot_h + 0.66 * scale, 0.10 * scale, 0.10 * scale, 0.08 * scale, "leaf_b", parent=grp)


def _b_floor_plant(ctx: SceneContext, wall: WallSpec, u: float, v0: float, z0: float, w: float, d: float, h: float, grp: ET.Element) -> None:
    scale = min(h / 1.06, min(w, d) / 0.64)
    _add_potted_plant_at(ctx, wall, u, v0 + d * 0.5, z0, scale=max(0.35, scale), grp=grp, pot_mat="terracotta" if ctx.rng.random() < 0.65 else "cream")


def _b_sign_panel(ctx: SceneContext, wall: WallSpec, u: float, v0: float, z0: float, w: float, d: float, h: float, grp: ET.Element, mat: str = "sign_safety") -> None:
    ctx.add_wall_panel(wall, "sign", u, 0.014, z0 + h * 0.5, w * 0.5, h * 0.5, 0.010, mat, grp)


def _b_industrial_shelf(ctx: SceneContext, wall: WallSpec, u: float, v0: float, z0: float, w: float, d: float, h: float, grp: ET.Element) -> None:
    vc = v0 + d * 0.5
    pr = 0.020
    for su in (-w * 0.5 + pr, w * 0.5 - pr):
        for sv in (-d * 0.5 + pr, d * 0.5 - pr):
            ctx.add_wall_box(wall, "sh_post", u + su, vc + sv, z0 + h * 0.5, pr, pr, h * 0.5, "metal_dark", parent=grp)
            ctx.add_wall_box(wall, "sh_foot", u + su, vc + sv, z0 + 0.008, pr, pr, 0.008, "metal_light", parent=grp)
    # Side crossbars
    for su in (-w * 0.5 + pr, w * 0.5 - pr):
        for sz in (0.45, 1.15, 1.65):
            if sz < h - 0.15:
                ctx.add_wall_box(wall, "sh_brace", u + su, vc, z0 + sz, 0.006, d * 0.46, 0.012, "metal_dark", parent=grp)
    levels = [0.12, 0.50, 0.88, 1.26, max(1.48, h - 0.26)]
    bin_mats = ("bin_blue", "bin_teal", "bin_amber", "bin_gray")
    for li, lz in enumerate(levels):
        ctx.add_wall_box(wall, "sh_deck", u, vc, z0 + lz, w * 0.49, d * 0.48, 0.016, "metal_light", parent=grp)
        if li < len(levels) - 1:
            gap = levels[li + 1] - lz - 0.06
            # Populate shelf with varied labeled bins & parts boxes
            cur_u = u - w * 0.42
            while cur_u < u + w * 0.30:
                bw = float(ctx.rng.uniform(0.18, 0.28))
                if cur_u + bw > u + w * 0.44:
                    break
                bh = min(gap, float(ctx.rng.uniform(0.14, 0.24)))
                bd = d * float(ctx.rng.uniform(0.66, 0.78))
                bu = cur_u + bw * 0.5
                bv = vc + float(ctx.rng.uniform(-0.02, 0.01))
                bz = z0 + lz + 0.016 + bh * 0.5
                if ctx.rng.random() < 0.35:
                    ctx.add_wall_panel(wall, "sh_box_f", bu, bv + bd * 0.5 + 0.001, bz, bw * 0.46, bh * 0.46, 0.004, f"cardboard_{int(ctx.rng.integers(0,3))}", grp)
                    ctx.add_wall_box(wall, "sh_box", bu, bv, bz, bw * 0.48, bd * 0.5, bh * 0.5, "cardboard_0", parent=grp)
                else:
                    bm = bin_mats[int(ctx.rng.integers(0, len(bin_mats)))]
                    ctx.add_wall_box(wall, "sh_bin", bu, bv, bz, bw * 0.48, bd * 0.5, bh * 0.5, bm, parent=grp)
                    # Lip & front label card
                    ctx.add_wall_box(wall, "sh_lip", bu, bv + bd * 0.5, z0 + lz + 0.016 + bh - 0.012, bw * 0.49, 0.012, 0.012, bm, parent=grp)
                    ctx.add_wall_box(wall, "sh_lbl", bu, bv + bd * 0.5 + 0.004, bz, bw * 0.24, 0.003, bh * 0.18, "white_matte", parent=grp)
                cur_u += bw + float(ctx.rng.uniform(0.04, 0.09))
    # Keep top instrument box strictly within registered height h
    top_deck = z0 + levels[-1] + 0.016
    if top_deck + 0.22 <= z0 + h:
        ctx.add_wall_box(wall, "sh_inst", u - w * 0.18, vc, top_deck + 0.09, 0.18, 0.14, 0.09, "cream", parent=grp)
        ctx.add_wall_box(wall, "sh_inst_s", u - w * 0.22, vc + 0.142, top_deck + 0.10, 0.085, 0.004, 0.055, "dark_glass", parent=grp)
        ctx.add_wall_box(wall, "sh_top_box", u + w * 0.20, vc, top_deck + 0.10, 0.20, 0.15, 0.10, "bin_blue", parent=grp)


def _b_pegboard(ctx: SceneContext, wall: WallSpec, u: float, v0: float, z0: float, w: float, d: float, h: float, grp: ET.Element) -> None:
    zc = z0 + h * 0.5
    ctx.add_wall_panel(wall, "peg_bg", u, 0.018, zc, w * 0.48, h * 0.48, 0.010, "pegboard", grp)
    # Aluminum perimeter frame
    ft = 0.024
    ctx.add_wall_box(wall, "peg_t", u, 0.022, z0 + h - ft * 0.5, w * 0.5, 0.018, ft * 0.5, "metal_light", parent=grp)
    ctx.add_wall_box(wall, "peg_b", u, 0.022, z0 + ft * 0.5, w * 0.5, 0.018, ft * 0.5, "metal_light", parent=grp)
    ctx.add_wall_box(wall, "peg_l", u - w * 0.5 + ft * 0.5, 0.022, zc, ft * 0.5, 0.018, h * 0.5, "metal_light", parent=grp)
    ctx.add_wall_box(wall, "peg_r", u + w * 0.5 - ft * 0.5, 0.022, zc, ft * 0.5, 0.018, h * 0.5, "metal_light", parent=grp)
    # Hanging screwdrivers row (left side)
    handle_mats = ("bin_red", "bin_amber", "bin_blue", "bin_red", "bin_amber")
    for i, hm in enumerate(handle_mats):
        tu = u - w * 0.36 + i * 0.055
        ctx.add_wall_cyl(wall, "sd_h", tu, 0.038, zc + 0.14, 0.012, 0.045, hm, parent=grp)
        ctx.add_wall_cyl(wall, "sd_s", tu, 0.038, zc + 0.03, 0.004, 0.065, "chrome", parent=grp)
    # Wrenches row (center)
    for i in range(4):
        wu = u - 0.03 + i * 0.058
        wl = 0.095 + i * 0.018
        ctx.add_wall_box(wall, "wr", wu, 0.034, zc + 0.09, 0.009, 0.006, wl, "chrome", parent=grp)
        ctx.add_wall_cyl(wall, "wr_e", wu, 0.034, zc + 0.09 + wl, 0.019, 0.006, "chrome", rot_local=_rot_x(math.pi * 0.5), parent=grp)
    # Lower row of small hang bins
    for i in range(4):
        bu = u - w * 0.30 + i * (w * 0.20)
        ctx.add_wall_box(wall, "peg_bin", bu, 0.062, z0 + 0.12, 0.065, 0.045, 0.045, handle_mats[i % len(handle_mats)], parent=grp)


def _b_elec_panel(ctx: SceneContext, wall: WallSpec, u: float, v0: float, z0: float, w: float, d: float, h: float, grp: ET.Element) -> None:
    box_h = min(0.78, h)
    box_d = max(0.08, d - 0.036)
    zc = z0 + box_h * 0.5
    ctx.add_wall_box(wall, "ep_box", u, box_d * 0.5 + 0.008, zc, w * 0.5, box_d * 0.5, box_h * 0.5, "metal_light", parent=grp)
    ctx.add_wall_box(wall, "ep_door", u, box_d + 0.014, zc, w * 0.45, 0.008, box_h * 0.46, "bin_gray", parent=grp)
    ctx.add_wall_panel(wall, "ep_sign", u, box_d + 0.025, zc + 0.04, 0.10, 0.075, 0.004, "sign_elec", grp)
    ctx.add_wall_box(wall, "ep_latch", u + w * 0.36, box_d + 0.028, zc, 0.016, 0.012, 0.055, "metal_dark", parent=grp)
    ctx.add_wall_cyl(wall, "ep_led1", u - w * 0.26, box_d + 0.026, z0 + box_h - 0.09, 0.012, 0.006, "green_led", rot_local=_rot_x(math.pi * 0.5), parent=grp)
    ctx.add_wall_cyl(wall, "ep_led2", u - w * 0.18, box_d + 0.026, z0 + box_h - 0.09, 0.012, 0.006, "amber_led", rot_local=_rot_x(math.pi * 0.5), parent=grp)
    # Vertical steel conduit pipes strictly inside registered height h
    top_z = z0 + box_h
    rem = h - box_h
    if rem > 0.05:
        for cu in (-0.09, 0.0, 0.09):
            ctx.add_wall_cyl(wall, "cond", u + cu, box_d * 0.42, top_z + rem * 0.5, 0.014, rem * 0.5, "metal_dark", parent=grp)


def _b_utility_cart(ctx: SceneContext, wall: WallSpec, u: float, v0: float, z0: float, w: float, d: float, h: float, grp: ET.Element) -> None:
    vc = v0 + d * 0.5
    deck_top = h - 0.22
    # 4 caster wheels
    for su in (-w * 0.40, w * 0.40):
        for sv in (-d * 0.36, d * 0.36):
            ctx.add_wall_cyl(wall, "wc", u + su, vc + sv, z0 + 0.038, 0.038, 0.016, "metal_dark", rot_local=_rot_x(math.pi * 0.5), parent=grp)
            ctx.add_wall_cyl(wall, "wp", u + su, vc + sv, z0 + deck_top * 0.52 + 0.02, 0.014, deck_top * 0.48, "chrome", parent=grp)
    for tz in (0.14, 0.40, deck_top):
        ctx.add_wall_box(wall, "wt", u, vc, z0 + tz, w * 0.46, d * 0.42, 0.014, "accent_a", parent=grp)
    # Push handle (strictly inside h)
    ctx.add_wall_cyl(wall, "wh", u + w * 0.46, vc, z0 + deck_top + 0.08, 0.014, d * 0.40, "metal_dark", rot_local=_rot_x(math.pi * 0.5), parent=grp)
    # Red toolbox & small parts tray on top (strictly inside h)
    ctx.add_wall_box(wall, "tb", u - 0.14, vc, z0 + deck_top + 0.09, 0.19, 0.11, 0.075, "bin_red", parent=grp)
    ctx.add_wall_box(wall, "tb_h", u - 0.14, vc, z0 + deck_top + 0.18, 0.08, 0.012, 0.012, "metal_dark", parent=grp)
    ctx.add_wall_box(wall, "tb2", u + 0.18, vc, z0 + deck_top + 0.075, 0.13, 0.12, 0.060, "bin_gray", parent=grp)


def _b_kitchen_cabinet_run(ctx: SceneContext, wall: WallSpec, u: float, v0: float, z0: float, w: float, d: float, h: float, grp: ET.Element, with_uppers: bool = True, prop_variant: int = 0) -> None:
    d = max(0.30, d - 0.042)
    vc = v0 + d * 0.5
    base_h = 0.86
    # Recessed toe-kick
    ctx.add_wall_box(wall, "kc_kick", u, v0 + d * 0.44, z0 + 0.045, w * 0.495, d * 0.43, 0.045, "wood_dark", parent=grp)
    # Carcass
    ctx.add_wall_box(wall, "kc_body", u, vc, z0 + 0.09 + (base_h - 0.13) * 0.5, w * 0.495, d * 0.48, (base_h - 0.13) * 0.5, "accent_a_dark", parent=grp)
    # Overhanging quartz/oak countertop (flush with registered w, handle-recessed d)
    ctx.add_wall_box(wall, "kc_top", u, vc + 0.014, z0 + base_h - 0.02, w * 0.498, d * 0.515, 0.020, "quartz", parent=grp)
    # Shaker-style doors & drawers
    n_bays = max(2, int(round(w / 0.52)))
    bw = w / n_bays
    for bi in range(n_bays):
        bu = u - w * 0.5 + (bi + 0.5) * bw
        # Top drawer
        ctx.add_wall_box(wall, "kc_dr", bu, v0 + d + 0.008, z0 + base_h - 0.12, bw * 0.46, 0.010, 0.068, "accent_a", parent=grp)
        ctx.add_wall_box(wall, "kc_dr_h", bu, v0 + d + 0.026, z0 + base_h - 0.12, 0.065, 0.009, 0.008, "brass", parent=grp)
        # Lower door with subtle raised border feel
        ctx.add_wall_box(wall, "kc_do", bu, v0 + d + 0.008, z0 + 0.375, bw * 0.46, 0.010, 0.27, "accent_a", parent=grp)
        ctx.add_wall_box(wall, "kc_do_i", bu, v0 + d + 0.016, z0 + 0.375, bw * 0.35, 0.004, 0.20, "accent_a_dark", parent=grp)
        hu = bu + (bw * 0.34 if bi % 2 == 0 else -bw * 0.34)
        ctx.add_wall_box(wall, "kc_do_h", hu, v0 + d + 0.028, z0 + 0.54, 0.008, 0.010, 0.075, "brass", parent=grp)
    # Subway tile backsplash (full height under upper cabinets; short upstand when open/under window)
    bs_h = 0.62 if with_uppers else 0.14
    ctx.add_wall_box(wall, "kc_bs", u, 0.006, z0 + base_h + bs_h * 0.5, w * 0.50, 0.006, bs_h * 0.5, "subway_tile", parent=grp)
    # Countertop props (3 distinct variants so adjacent cabinet runs never look cloned)
    cz = z0 + base_h
    if w >= 1.05:
        pv = prop_variant % 3
        if pv == 0:
            # Espresso coffee station + canisters + leaning cutting board
            cmu = u - w * 0.30
            ctx.add_wall_box(wall, "cm_b", cmu, vc - 0.02, cz + 0.02, 0.11, 0.12, 0.02, "metal_dark", parent=grp)
            ctx.add_wall_box(wall, "cm_t", cmu, vc - 0.07, cz + 0.16, 0.10, 0.065, 0.14, "metal_light", parent=grp)
            ctx.add_wall_box(wall, "cm_h", cmu, vc - 0.01, cz + 0.27, 0.105, 0.11, 0.04, "metal_dark", parent=grp)
            ctx.add_wall_cyl(wall, "cm_p", cmu, vc + 0.03, cz + 0.11, 0.055, 0.07, "dark_glass", parent=grp)
            ctx.add_wall_box(wall, "cboard", u + 0.02, v0 + 0.045, cz + 0.16, 0.14, 0.010, 0.17, "wood_primary", parent=grp)
            for cu_off, ch, cm in ((0.26, 0.16, "cream"), (0.40, 0.13, "white_matte"), (0.52, 0.11, "terracotta")):
                if cu_off < w * 0.44:
                    ctx.add_wall_cyl(wall, "can", u + cu_off, vc - 0.04, cz + ch * 0.5, 0.052, ch * 0.5, cm, parent=grp)
                    ctx.add_wall_cyl(wall, "can_l", u + cu_off, vc - 0.04, cz + ch + 0.008, 0.049, 0.010, "wood_primary", parent=grp)
        elif pv == 1:
            # Stainless under-window sink basin + gooseneck chrome faucet (shifted forward of sill) + soap + herb pot
            ctx.add_wall_box(wall, "snk_rim", u, vc + 0.04, cz + 0.004, 0.34, 0.18, 0.004, "chrome", parent=grp)
            ctx.add_wall_box(wall, "snk_in", u, vc + 0.04, cz + 0.006, 0.30, 0.14, 0.003, "bin_gray", parent=grp)
            ctx.add_wall_cyl(wall, "fau_b", u, vc - 0.10, cz + 0.012, 0.026, 0.012, "chrome", parent=grp)
            ctx.add_wall_cyl(wall, "fau_v", u, vc - 0.10, cz + 0.135, 0.011, 0.125, "chrome", parent=grp)
            ctx.add_wall_cyl(wall, "fau_h", u, vc - 0.03, cz + 0.255, 0.011, 0.075, "chrome", rot_local=_rot_x(math.pi * 0.5), parent=grp)
            ctx.add_wall_cyl(wall, "fau_n", u, vc + 0.04, cz + 0.23, 0.010, 0.028, "chrome", parent=grp)
            ctx.add_wall_cyl(wall, "soap", u + 0.15, vc - 0.10, cz + 0.07, 0.028, 0.065, "accent_b", parent=grp)
            _add_potted_plant_at(ctx, wall, u - w * 0.36, vc - 0.02, cz, scale=0.29, grp=grp, pot_mat="terracotta")
            ctx.add_wall_box(wall, "kt_twl", u + w * 0.35, vc + 0.02, cz + 0.010, 0.14, 0.16, 0.010, "linen_white", parent=grp)
        else:
            # Ceramic kettle + toaster + fruit bowl + stacked plates
            ctx.add_wall_cyl(wall, "ket", u - w * 0.30, vc - 0.02, cz + 0.095, 0.085, 0.095, "cream", parent=grp)
            ctx.add_wall_cyl(wall, "ket_l", u - w * 0.30, vc - 0.02, cz + 0.195, 0.072, 0.012, "wood_dark", parent=grp)
            ctx.add_wall_box(wall, "tst", u - 0.04, vc - 0.04, cz + 0.085, 0.12, 0.085, 0.085, "metal_light", parent=grp)
            ctx.add_wall_box(wall, "tst_s", u - 0.04, vc - 0.04, cz + 0.172, 0.085, 0.018, 0.004, "metal_dark", parent=grp)
            for pi in range(3):
                ctx.add_wall_cyl(wall, "plt", u + w * 0.32, vc, cz + 0.012 + pi * 0.018, 0.115, 0.008, "white_matte", parent=grp)
            ctx.add_wall_cyl(wall, "bowl", u + w * 0.14, vc + 0.08, cz + 0.036, 0.095, 0.036, "cream", parent=grp)
            for fo_u, fo_v, fm in ((-0.03, 0.0, "bin_red"), (0.03, 0.02, "bin_amber"), (0.0, -0.03, "leaf_b")):
                ctx.add_wall_ellipsoid(wall, "fr", u + w * 0.14 + fo_u, vc + 0.08 + fo_v, cz + 0.072, 0.030, 0.030, 0.026, fm, parent=grp)
    # Upper wall cabinets
    if with_uppers and h >= 2.1:
        ud = 0.34
        uvc = v0 + ud * 0.5
        uz0 = z0 + base_h + bs_h
        uh = min(0.72, max(0.32, h - base_h - bs_h))
        ctx.add_wall_box(wall, "ku_body", u, uvc, uz0 + uh * 0.5, w * 0.495, ud * 0.48, uh * 0.5, "cream", parent=grp)
        # Under-cabinet warm LED strip
        ctx.add_wall_box(wall, "ku_led", u, v0 + ud * 0.35, uz0 - 0.006, w * 0.44, 0.018, 0.006, "led_warm", parent=grp)
        for bi in range(n_bays):
            bu = u - w * 0.5 + (bi + 0.5) * bw
            ctx.add_wall_box(wall, "ku_do", bu, v0 + ud + 0.008, uz0 + uh * 0.5, bw * 0.46, 0.010, uh * 0.47, "white_matte", parent=grp)
            hu = bu + (bw * 0.34 if bi % 2 == 0 else -bw * 0.34)
            ctx.add_wall_box(wall, "ku_do_h", hu, v0 + ud + 0.024, uz0 + 0.14, 0.008, 0.009, 0.070, "brass", parent=grp)


def _b_fridge(ctx: SceneContext, wall: WallSpec, u: float, v0: float, z0: float, w: float, d: float, h: float, grp: ET.Element) -> None:
    d = max(0.34, d - 0.040)
    vc = v0 + d * 0.5
    ctx.add_wall_box(wall, "fr_body", u, vc, z0 + h * 0.5, w * 0.48, d * 0.46, h * 0.49, "metal_light", parent=grp)
    # Bottom freezer drawer
    ctx.add_wall_box(wall, "fr_fz", u, v0 + d - 0.012, z0 + 0.30, w * 0.47, 0.022, 0.27, "chrome", parent=grp)
    ctx.add_wall_cyl(wall, "fr_fzh", u, v0 + d + 0.026, z0 + 0.49, 0.010, w * 0.32, "metal_dark", rot_local=_rot_y(math.pi * 0.5), parent=grp)
    # French upper double doors
    for side in (-1.0, 1.0):
        du = u + side * (w * 0.24)
        ctx.add_wall_box(wall, "fr_dr", du, v0 + d - 0.012, z0 + 1.24, w * 0.23, 0.022, 0.62, "chrome", parent=grp)
        ctx.add_wall_cyl(wall, "fr_drh", u + side * 0.055, v0 + d + 0.026, z0 + 1.16, 0.010, 0.26, "metal_dark", parent=grp)
    # Water dispenser recess
    ctx.add_wall_box(wall, "fr_disp", u - w * 0.24, v0 + d + 0.012, z0 + 1.20, 0.09, 0.008, 0.14, "dark_glass", parent=grp)


def _b_pallet_rack(ctx: SceneContext, wall: WallSpec, u: float, v0: float, z0: float, w: float, d: float, h: float, grp: ET.Element) -> None:
    """Signature steel-blue & safety-orange warehouse pallet racking with Euro-pallets & cartons."""
    vc = v0 + d * 0.5
    pr = 0.032
    # Blue upright columns
    for su in (-w * 0.5 + pr, w * 0.5 - pr):
        for sv in (-d * 0.5 + pr, d * 0.5 - pr):
            ctx.add_wall_box(wall, "pr_up", u + su, vc + sv, z0 + h * 0.5, pr, pr, h * 0.5, "metal_dark", parent=grp)
        # Side truss bracing
        for sz in (0.35, 0.85, 1.35, 1.85):
            if sz < h - 0.20:
                ctx.add_wall_box(wall, "pr_br", u + su, vc, z0 + sz, 0.010, d * 0.44, 0.014, "metal_dark", parent=grp)
    levels = [lz for lz in (0.10, 0.78, 1.46, 2.02) if lz <= h - 0.36]
    if not levels:
        levels = [0.10]
    for li, lz in enumerate(levels):
        # Front & back safety-orange load beams
        for sv in (-d * 0.5 + pr, d * 0.5 - pr):
            ctx.add_wall_box(wall, "pr_bm", u, vc + sv, z0 + lz, w * 0.49, 0.022, 0.042, "accent_a", parent=grp)
        # Wooden pallet slats & stringers
        pz = z0 + lz + 0.042
        for su in (-w * 0.36, 0.0, w * 0.36):
            ctx.add_wall_box(wall, "pal_s", u + su, vc, pz + 0.028, 0.035, d * 0.44, 0.028, "wood_dark", parent=grp)
        for sv in np.linspace(-d * 0.40, d * 0.40, 4):
            ctx.add_wall_box(wall, "pal_t", u, vc + float(sv), pz + 0.064, w * 0.44, 0.045, 0.010, "wood_primary", parent=grp)
        # Stacked corrugated cardboard cartons (and occasional blue logistics totes)
        cz0 = pz + 0.074
        if li < len(levels) - 1:
            n_cols = 2 if w < 1.5 else 3
            slot_w = (w * 0.82) / n_cols
            for ci in range(n_cols):
                bu = u - w * 0.41 + (ci + 0.5) * slot_w
                cw = slot_w * float(ctx.rng.uniform(0.76, 0.90))
                cd = d * float(ctx.rng.uniform(0.70, 0.86))
                ch = float(ctx.rng.uniform(0.28, 0.46))
                yaw = float(ctx.rng.uniform(-0.04, 0.04))
                if li == 0 and ci == n_cols - 1 and ctx.rng.random() < 0.7:
                    # Stacked blue plastic logistics totes
                    for ti in range(2):
                        tz = cz0 + 0.11 + ti * 0.22
                        ctx.add_wall_box(wall, "tote", bu, vc + 0.01, tz, cw * 0.46, cd * 0.46, 0.105, "accent_b", yaw_rad=yaw, parent=grp)
                        ctx.add_wall_box(wall, "tote_l", bu, vc + 0.01, tz + 0.10, cw * 0.48, cd * 0.48, 0.012, "metal_light", yaw_rad=yaw, parent=grp)
                else:
                    cmat = f"cardboard_{(li + ci) % 3}"
                    ctx.add_wall_box(wall, "ctn", bu, vc + 0.01, cz0 + ch * 0.5, cw * 0.5, cd * 0.5, ch * 0.5, cmat, yaw_rad=yaw, parent=grp)
                    # Occasional smaller carton stacked on top
                    if ch < 0.34 and ctx.rng.random() < 0.55:
                        ch2 = 0.19
                        ctx.add_wall_box(wall, "ctn2", bu + 0.02, vc + 0.01, cz0 + ch + ch2 * 0.5, cw * 0.38, cd * 0.40, ch2 * 0.5, f"cardboard_{(li + ci + 1) % 3}", yaw_rad=-yaw, parent=grp)
        else:
            # Top bay cartons (strictly clamped below z0 + h)
            avail = max(0.08, (z0 + h) - cz0 - 0.02)
            ch_top = min(0.32, avail)
            for ci in range(2):
                bu = u + (-0.28 if ci == 0 else 0.28) * w
                ctx.add_wall_box(wall, "ctn_top", bu, vc, cz0 + ch_top * 0.5, w * 0.20, d * 0.38, ch_top * 0.5, f"cardboard_{ci}", parent=grp)


def _b_steel_locker(ctx: SceneContext, wall: WallSpec, u: float, v0: float, z0: float, w: float, d: float, h: float, grp: ET.Element) -> None:
    d = max(0.28, d - 0.034)
    vc = v0 + d * 0.5
    ctx.add_wall_box(wall, "lk_body", u, vc, z0 + h * 0.5, w * 0.49, d * 0.48, h * 0.5, "bin_gray", parent=grp)
    for side in (-1.0, 1.0):
        du = u + side * (w * 0.24)
        ctx.add_wall_box(wall, "lk_dr", du, v0 + d + 0.006, z0 + h * 0.5, w * 0.23, 0.008, h * 0.47, "metal_light", parent=grp)
        ctx.add_wall_box(wall, "lk_h", u + side * 0.045, v0 + d + 0.020, z0 + h * 0.52, 0.008, 0.010, 0.075, "metal_dark", parent=grp)
        # Ventilation louvers
        for lv in range(4):
            ctx.add_wall_box(wall, "lk_lv", du, v0 + d + 0.015, z0 + h - 0.16 - lv * 0.032, w * 0.14, 0.003, 0.006, "metal_dark", parent=grp)


def _b_wardrobe(ctx: SceneContext, wall: WallSpec, u: float, v0: float, z0: float, w: float, d: float, h: float, grp: ET.Element) -> None:
    d = max(0.34, d - 0.036)
    vc = v0 + d * 0.5
    ctx.add_wall_box(wall, "wd_body", u, vc, z0 + h * 0.5, w * 0.49, d * 0.48, h * 0.5, "wood_primary", parent=grp)
    ctx.add_wall_box(wall, "wd_crn", u, vc + 0.01, z0 + h - 0.025, w * 0.498, d * 0.50, 0.025, "wood_dark", parent=grp)
    n_doors = 2 if w < 1.25 else 3
    dw = w / n_doors
    for i in range(n_doors):
        du = u - w * 0.5 + (i + 0.5) * dw
        ctx.add_wall_box(wall, "wd_dr", du, v0 + d + 0.006, z0 + h * 0.49, dw * 0.46, 0.008, h * 0.45, "cream", parent=grp)
        hu = du + (dw * 0.34 if i % 2 == 0 else -dw * 0.34)
        ctx.add_wall_box(wall, "wd_h", hu, v0 + d + 0.022, z0 + h * 0.50, 0.008, 0.010, 0.11, "brass", parent=grp)


def _b_bed_side(ctx: SceneContext, wall: WallSpec, u: float, v0: float, z0: float, w: float, d: float, h: float, grp: ET.Element) -> None:
    """Compact daybed/bed profile placed lengthwise along the wall (depth ~0.78m) so it stays peripheral."""
    vc = v0 + d * 0.5
    ctx.add_wall_box(wall, "bed_hb", u - w * 0.47, vc, z0 + 0.52, 0.045, d * 0.48, 0.52, "wood_dark", parent=grp)
    ctx.add_wall_box(wall, "bed_fr", u, vc, z0 + 0.16, w * 0.48, d * 0.47, 0.10, "wood_primary", parent=grp)
    ctx.add_wall_box(wall, "bed_mat", u, vc, z0 + 0.34, w * 0.46, d * 0.45, 0.11, "linen_white", parent=grp)
    ctx.add_wall_box(wall, "bed_duv", u + w * 0.14, vc, z0 + 0.42, w * 0.34, d * 0.46, 0.065, "accent_a", parent=grp)
    for pv in (-d * 0.18, d * 0.18):
        ctx.add_wall_ellipsoid(wall, "bed_pil", u - w * 0.32, vc + pv, z0 + 0.50, 0.16, 0.18, 0.075, "linen_white", parent=grp)


def _b_nightstand_lamp(ctx: SceneContext, wall: WallSpec, u: float, v0: float, z0: float, w: float, d: float, h: float, grp: ET.Element) -> None:
    vc = v0 + d * 0.5
    nh = 0.56
    ctx.add_wall_box(wall, "ns_body", u, vc, z0 + nh * 0.55, w * 0.46, d * 0.46, nh * 0.38, "wood_primary", parent=grp)
    for su in (-w * 0.38, w * 0.38):
        for sv in (-d * 0.36, d * 0.36):
            ctx.add_wall_cyl(wall, "ns_leg", u + su, vc + sv, z0 + 0.06, 0.016, 0.06, "wood_dark", parent=grp)
    ctx.add_wall_box(wall, "ns_dr", u, v0 + d - 0.004, z0 + nh * 0.72, w * 0.40, 0.008, 0.07, "cream", parent=grp)
    ctx.add_wall_box(wall, "ns_dr2", u, v0 + d - 0.004, z0 + nh * 0.38, w * 0.40, 0.008, 0.07, "cream", parent=grp)
    # Warm bedside lamp
    ctx.add_wall_cyl(wall, "lp_base", u, vc, z0 + nh + 0.08, 0.065, 0.08, "terracotta", parent=grp)
    ctx.add_wall_cyl(wall, "lp_stem", u, vc, z0 + nh + 0.18, 0.012, 0.04, "brass", parent=grp)
    ctx.add_wall_cyl(wall, "lp_shade", u, vc, z0 + nh + 0.30, 0.14, 0.11, "lamp_shade", parent=grp)


def _b_washer_dryer(ctx: SceneContext, wall: WallSpec, u: float, v0: float, z0: float, w: float, d: float, h: float, grp: ET.Element) -> None:
    d = max(0.36, d - 0.034)
    vc = v0 + d * 0.5
    mh = 0.85
    for side in (-1.0, 1.0):
        mu = u + side * (w * 0.255)
        mw = w * 0.47
        ctx.add_wall_box(wall, "wd_m", mu, vc, z0 + mh * 0.5, mw * 0.5, d * 0.48, mh * 0.5, "white_matte", parent=grp)
        ctx.add_wall_box(wall, "wd_pnl", mu, v0 + d - 0.004, z0 + mh - 0.085, mw * 0.47, 0.008, 0.065, "metal_light", parent=grp)
        ctx.add_wall_cyl(wall, "wd_dial", mu, v0 + d + 0.012, z0 + mh - 0.085, 0.026, 0.012, "metal_dark", rot_local=_rot_x(math.pi * 0.5), parent=grp)
        # Front drum glass bezel
        ctx.add_wall_cyl(wall, "wd_bez", mu, v0 + d + 0.008, z0 + 0.42, 0.19, 0.018, "chrome", rot_local=_rot_x(math.pi * 0.5), parent=grp)
        ctx.add_wall_cyl(wall, "wd_gls", mu, v0 + d + 0.020, z0 + 0.42, 0.15, 0.010, "dark_glass", rot_local=_rot_x(math.pi * 0.5), parent=grp)
    # Wooden folding top
    ctx.add_wall_box(wall, "wd_top", u, vc + 0.01, z0 + mh + 0.018, w * 0.498, d * 0.50, 0.018, "wood_primary", parent=grp)
    # Detergent bottles + folded towels + wicker basket
    cz = z0 + mh + 0.036
    ctx.add_wall_box(wall, "det1", u - 0.36, vc - 0.05, cz + 0.12, 0.055, 0.04, 0.12, "bin_blue", parent=grp)
    ctx.add_wall_box(wall, "det2", u - 0.22, vc - 0.05, cz + 0.10, 0.045, 0.035, 0.10, "bin_teal", parent=grp)
    for ti, tm in enumerate(("linen_white", "accent_a", "linen_white")):
        ctx.add_wall_box(wall, "twl", u + 0.28, vc, cz + 0.022 + ti * 0.044, 0.18, 0.14, 0.020, tm, parent=grp)
    # Upper shelf with towels
    ctx.add_wall_box(wall, "l_sh", u, v0 + 0.14, z0 + 1.56, w * 0.48, 0.14, 0.016, "wood_primary", parent=grp)
    ctx.add_wall_cyl(wall, "l_bsk", u - 0.30, v0 + 0.15, z0 + 1.69, 0.12, 0.11, "wicker", parent=grp)
    ctx.add_wall_cyl(wall, "l_bsk2", u + 0.05, v0 + 0.15, z0 + 1.69, 0.12, 0.11, "wicker", parent=grp)


def _b_bookcase(ctx: SceneContext, wall: WallSpec, u: float, v0: float, z0: float, w: float, d: float, h: float, grp: ET.Element) -> None:
    vc = v0 + d * 0.5
    ctx.add_wall_box(wall, "bk_back", u, v0 + 0.010, z0 + h * 0.5, w * 0.48, 0.010, h * 0.49, "wood_dark", parent=grp)
    for side in (-1.0, 1.0):
        ctx.add_wall_box(wall, "bk_side", u + side * (w * 0.48), vc, z0 + h * 0.5, 0.018, d * 0.48, h * 0.5, "wood_primary", parent=grp)
    levels = [0.08, 0.44, 0.80, 1.16, 1.52, h - 0.02]
    book_mats = ("book_navy", "book_olive", "book_rust", "book_ochre", "book_cream", "accent_a")
    for li, lz in enumerate(levels):
        ctx.add_wall_box(wall, "bk_sh", u, vc, z0 + lz, w * 0.47, d * 0.47, 0.014, "wood_primary", parent=grp)
        if li < len(levels) - 1:
            cu = u - w * 0.42
            while cu < u + w * 0.34:
                if ctx.rng.random() < 0.14:
                    cu += 0.09
                    continue
                bw = float(ctx.rng.uniform(0.028, 0.048))
                bh = float(ctx.rng.uniform(0.20, 0.29))
                bd = d * float(ctx.rng.uniform(0.62, 0.78))
                bm = book_mats[int(ctx.rng.integers(0, len(book_mats)))]
                ctx.add_wall_box(wall, "bk", cu + bw * 0.5, vc + 0.02, z0 + lz + 0.014 + bh * 0.5, bw * 0.46, bd * 0.5, bh * 0.5, bm, parent=grp)
                cu += bw + 0.005


def _b_whiteboard(ctx: SceneContext, wall: WallSpec, u: float, v0: float, z0: float, w: float, d: float, h: float, grp: ET.Element) -> None:
    zc = z0 + h * 0.5
    ctx.add_wall_panel(wall, "wb_face", u, 0.016, zc, w * 0.48, h * 0.48, 0.008, "whiteboard", grp)
    ft = 0.024
    ctx.add_wall_box(wall, "wb_t", u, 0.018, z0 + h - ft * 0.5, w * 0.5, 0.014, ft * 0.5, "metal_light", parent=grp)
    ctx.add_wall_box(wall, "wb_b", u, 0.036, z0 + ft * 0.5, w * 0.5, 0.032, ft * 0.5, "metal_light", parent=grp)
    ctx.add_wall_box(wall, "wb_l", u - w * 0.5 + ft * 0.5, 0.018, zc, ft * 0.5, 0.014, h * 0.5, "metal_light", parent=grp)
    ctx.add_wall_box(wall, "wb_r", u + w * 0.5 - ft * 0.5, 0.018, zc, ft * 0.5, 0.014, h * 0.5, "metal_light", parent=grp)


def _b_credenza(ctx: SceneContext, wall: WallSpec, u: float, v0: float, z0: float, w: float, d: float, h: float, grp: ET.Element) -> None:
    d = max(0.28, d - 0.030)
    vc = v0 + d * 0.5
    ch = 0.72
    ctx.add_wall_box(wall, "cr_body", u, vc, z0 + 0.14 + (ch - 0.14) * 0.5, w * 0.49, d * 0.47, (ch - 0.14) * 0.5, "wood_primary", parent=grp)
    ctx.add_wall_box(wall, "cr_top", u, vc + 0.005, z0 + ch, w * 0.498, d * 0.49, 0.016, "wood_dark", parent=grp)
    for su in (-w * 0.42, w * 0.42):
        for sv in (-d * 0.36, d * 0.36):
            ctx.add_wall_cyl(wall, "cr_leg", u + su, vc + sv, z0 + 0.07, 0.016, 0.07, "metal_dark", parent=grp)
    for i in range(3):
        du = u - w * 0.32 + i * (w * 0.32)
        ctx.add_wall_box(wall, "cr_dr", du, v0 + d + 0.004, z0 + 0.14 + (ch - 0.16) * 0.5, w * 0.15, 0.008, (ch - 0.22) * 0.5, "cream", parent=grp)
        ctx.add_wall_box(wall, "cr_h", du, v0 + d + 0.018, z0 + ch - 0.14, 0.055, 0.008, 0.008, "metal_dark", parent=grp)
    p_scale = min(0.32, max(0.16, (h - ch - 0.025) / 1.06), d / 0.64)
    _add_potted_plant_at(ctx, wall, u + w * 0.30, vc, z0 + ch + 0.016, scale=p_scale, grp=grp, pot_mat="terracotta")


def _b_drying_rack(ctx: SceneContext, wall: WallSpec, u: float, v0: float, z0: float, w: float, d: float, h: float, grp: ET.Element) -> None:
    vc = v0 + d * 0.5
    for side in (-1.0, 1.0):
        su = u + side * (w * 0.44)
        ctx.add_wall_cyl(wall, "dr_up", su, vc, z0 + h * 0.5, 0.014, h * 0.5, "chrome", parent=grp)
        ctx.add_wall_box(wall, "dr_ft", su, vc, z0 + 0.015, 0.025, d * 0.42, 0.015, "metal_dark", parent=grp)
    ctx.add_wall_cyl(wall, "dr_bar", u, vc, z0 + h - 0.04, 0.014, w * 0.46, "chrome", rot_local=_rot_y(math.pi * 0.5), parent=grp)
    for i, gm in enumerate(("accent_a", "linen_white", "accent_c", "cream")):
        gu = u - w * 0.28 + i * (w * 0.185)
        ctx.add_wall_box(wall, "garm", gu, vc, z0 + h - 0.44, 0.035, 0.14, 0.34, gm, parent=grp)
    ctx.add_wall_cyl(wall, "hamp", u - w * 0.22, vc, z0 + 0.26, 0.17, 0.26, "wicker", parent=grp)


def _add_warehouse_floor_markings(ctx: SceneContext) -> None:
    """Thin perimeter aisle safety lines strictly outside keepout_xy."""
    kx0, kx1, ky0, ky1 = ctx.keepout_xy
    fz = ctx.floor_z + 0.0012
    grp = ctx.room_body
    lw = 0.032
    # Place dashed/solid aisle lines 0.12m outside keepout_xy (clamped inside room walls)
    mx0 = max(ctx.rx_min + 0.65, kx0 - 0.10)
    mx1 = min(ctx.rx_max - 0.65, kx1 + 0.10)
    my0 = max(ctx.ry_min + 0.65, ky0 - 0.10)
    my1 = min(ctx.ry_max - 0.65, ky1 + 0.10)
    if mx1 - mx0 > 1.2 and my1 - my0 > 1.2:
        cx, cy = 0.5 * (mx0 + mx1), 0.5 * (my0 + my1)
        hx, hy = 0.5 * (mx1 - mx0), 0.5 * (my1 - my0)
        ctx.add_world_geom("fm_n", "box", (cx, my1, fz), (hx, lw, 0.0008), "safety_yellow", parent=grp)
        ctx.add_world_geom("fm_s", "box", (cx, my0, fz), (hx, lw, 0.0008), "safety_yellow", parent=grp)
        ctx.add_world_geom("fm_e", "box", (mx1, cy, fz), (lw, hy, 0.0008), "safety_yellow", parent=grp)
        ctx.add_world_geom("fm_w", "box", (mx0, cy, fz), (lw, hy, 0.0008), "safety_yellow", parent=grp)


# ---------------------------------------------------------------------------
# 6 Archetype Furnishing Programs
# ---------------------------------------------------------------------------

def _populate_archetype(ctx: SceneContext, archetype: str) -> None:
    p = ctx.try_place_on_wall

    # Helper to propose symmetric/fallback u slots along a wall
    def _slots(wall_role: str, preferred_u: list[float]) -> list[tuple[str, float]]:
        return [(wall_role, u) for u in preferred_u]

    if archetype == "factory_lab":
        # Hero back wall: industrial shelves flanking a central pegboard/tool wall + safety sign
        p("win_main", _slots("left", [0.4, 0.0, -0.5]) + _slots("right", [-0.4, 0.0]), 1.76, 0.13, 1.05, 2.30, lambda *a: _b_window(*a, blinds=True), pad_wall_u=0.14)
        p("win_side2", _slots("right", [0.3, -0.3]) + _slots("front", [0.9, -0.9]), 1.46, 0.13, 1.12, 2.30, lambda *a: _b_window(*a, blinds=True), pad_wall_u=0.14)
        p("door_entry", _slots("front", [-1.6, 1.6, 0.0]) + _slots("right", [-1.5, 1.5]), 0.90, 0.08, 0.0, 2.12, _b_door, pad_wall_u=0.16)
        p("shelf_back_l", _slots("back", [-1.85, -1.65, -1.95]) + _slots("left", [-1.3, 1.4]), 1.18, 0.44, 0.0, 2.02, _b_industrial_shelf)
        p("shelf_back_r", _slots("back", [1.85, 1.65, 1.95]) + _slots("right", [1.3, -1.4]), 1.18, 0.44, 0.0, 2.02, _b_industrial_shelf)
        p("pegboard_hero", _slots("back", [-0.42, -0.25, 0.0]) + _slots("right", [0.2]), 1.08, 0.10, 1.12, 1.90, _b_pegboard)
        p("elec_panel", _slots("back", [0.64, 0.78, -0.82]) + _slots("left", [-1.4, 1.5]), 0.50, 0.18, 1.16, 2.75, _b_elec_panel)
        p("cart_back", _slots("back", [-0.15, 0.10, -0.45]) + _slots("left", [0.4, -0.4]) + _slots("right", [-0.4]), 0.78, 0.44, 0.0, 0.90, _b_utility_cart)
        p("shelf_side_l", _slots("left", [-1.55, 1.55, -1.1]) + _slots("front", [1.4, -1.4]), 1.18, 0.44, 0.0, 1.98, _b_industrial_shelf)
        p("locker_right", _slots("right", [1.45, -1.45, 0.9]) + _slots("front", [0.2, 1.5]), 0.88, 0.44, 0.0, 1.92, _b_steel_locker)
        p("sign_safety", _slots("back", [-0.42, 0.15]) + _slots("left", [1.45]) + _slots("front", [0.0]), 0.48, 0.03, 2.04, 2.34, lambda *a: _b_sign_panel(*a, mat="sign_safety"))
        p("whiteboard_lab", _slots("front", [0.5, -0.4]) + _slots("right", [0.0]), 1.25, 0.06, 1.12, 1.92, _b_whiteboard)
        p("plant_corner", _slots("right", [-1.75, 1.85]) + _slots("left", [1.75]) + _slots("front", [-0.7]), 0.48, 0.48, 0.0, 1.05, _b_floor_plant)

    elif archetype == "kitchen":
        # Hero back wall: long sage shaker cabinet run + backsplash + upper cabinets + fridge
        p("win_garden", _slots("left", [0.15, 0.0, -0.4]) + _slots("right", [-0.45, 0.0]), 1.96, 0.14, 0.26, 2.36, lambda *a: _b_window(*a, curtains=True), pad_wall_u=0.14)
        p("win_back", _slots("back", [0.0, -0.4]) + _slots("right", [0.4]), 1.40, 0.13, 1.22, 2.32, lambda *a: _b_window(*a, curtains=False), pad_wall_u=0.12)
        p("door_kitchen", _slots("front", [-1.65, 1.65, 0.0]) + _slots("right", [-1.5]), 0.88, 0.08, 0.0, 2.12, _b_door, pad_wall_u=0.18)
        p("fridge", _slots("back", [1.92, -1.92]) + _slots("right", [1.55, -1.55]) + _slots("left", [-1.55]), 0.84, 0.60, 0.0, 1.94, _b_fridge)
        # Base cabinet under back window with stainless sink & gooseneck faucet (z1=1.18 covers faucet & herb pot cleanly)
        p("cab_center", _slots("back", [0.0]) + _slots("left", [0.45]), 1.56, 0.56, 0.0, 1.18, lambda *a: _b_kitchen_cabinet_run(*a, with_uppers=False, prop_variant=1), pad_wall_z=0.01)
        # Flanking full cabinet runs with distinct countertop props
        p("cab_left", _slots("back", [-1.62, -1.55]) + _slots("left", [-1.4, 1.55]), 1.38, 0.56, 0.0, 2.22, lambda *a: _b_kitchen_cabinet_run(*a, with_uppers=True, prop_variant=0))
        p("cab_right", _slots("right", [0.45, -0.45, 1.1]) + _slots("front", [1.1]), 1.44, 0.56, 0.0, 2.22, lambda *a: _b_kitchen_cabinet_run(*a, with_uppers=True, prop_variant=2))
        p("cab_side", _slots("front", [1.1, 0.6]) + _slots("right", [-1.15]), 1.24, 0.56, 0.0, 2.22, lambda *a: _b_kitchen_cabinet_run(*a, with_uppers=True, prop_variant=0))
        p("plant_1", _slots("left", [1.56, 1.72, -1.65]) + _slots("back", [-2.45, 2.45]), 0.52, 0.52, 0.0, 1.18, _b_floor_plant)
        p("plant_2", _slots("back", [1.14, 2.42]) + _slots("right", [-1.45, 1.65]), 0.48, 0.48, 0.0, 1.04, _b_floor_plant)
        p("art_1", _slots("back", [1.12]) + _slots("left", [-1.45, 1.55]), 0.48, 0.04, 1.30, 1.94, lambda *a: _b_framed_art(*a, style=1))
        p("art_2", _slots("left", [-1.45, -1.25]) + _slots("front", [0.0]), 0.62, 0.04, 1.30, 2.02, lambda *a: _b_framed_art(*a, style=0))
        p("art_3", _slots("right", [-1.25, 1.55]) + _slots("front", [-0.45]), 0.56, 0.04, 1.30, 1.96, lambda *a: _b_framed_art(*a, style=2))

    elif archetype == "warehouse_logistics":
        p("win_hi_l", _slots("left", [0.0, 0.8, -0.8]) + _slots("right", [0.0]), 1.92, 0.13, 1.70, 2.54, lambda *a: _b_window(*a, blinds=False), pad_wall_u=0.12)
        p("win_hi_r", _slots("right", [0.0, -0.8, 0.8]) + _slots("front", [0.9]), 1.72, 0.13, 1.70, 2.54, lambda *a: _b_window(*a, blinds=False), pad_wall_u=0.12)
        p("door_wh", _slots("front", [-1.65, 1.65, 0.0]) + _slots("right", [-1.55]), 0.96, 0.08, 0.0, 2.18, _b_door, pad_wall_u=0.18)
        # Signature blue/orange pallet racks spanning hero back wall & sides
        p("rack_back_l", _slots("back", [-1.55, -1.80, -1.25]) + _slots("left", [-1.2]), 1.65, 0.52, 0.0, 2.42, _b_pallet_rack)
        p("rack_back_c", _slots("back", [0.22, 0.0, 0.45]) + _slots("right", [0.0]), 1.55, 0.52, 0.0, 2.42, _b_pallet_rack)
        p("rack_back_r", _slots("back", [1.88, 1.60]) + _slots("right", [1.35, -1.35]), 1.38, 0.52, 0.0, 2.42, _b_pallet_rack)
        p("rack_side_l", _slots("left", [-1.35, 1.35, 0.0]) + _slots("front", [1.25]), 1.48, 0.52, 0.0, 1.60, _b_pallet_rack)
        p("rack_side_r", _slots("right", [1.35, -1.35, 0.0]) + _slots("front", [-0.15]), 1.48, 0.52, 0.0, 1.60, _b_pallet_rack)
        p("locker_wh", _slots("left", [1.55, -1.55]) + _slots("front", [0.15, 1.55]), 0.88, 0.44, 0.0, 1.88, _b_steel_locker)
        p("cart_wh", _slots("right", [-0.15, 0.55]) + _slots("left", [0.15]) + _slots("front", [1.1]), 0.78, 0.44, 0.0, 0.88, _b_utility_cart)
        p("sign_zone", _slots("left", [0.0, 0.45]) + _slots("right", [-0.15]) + _slots("back", [0.22]), 0.58, 0.03, 1.18, 1.54, lambda *a: _b_sign_panel(*a, mat="sign_zone"), pad_wall_z=0.04)
        p("sign_safe", _slots("right", [-0.15, 0.45]) + _slots("front", [-0.65, 0.75]), 0.50, 0.03, 1.18, 1.52, lambda *a: _b_sign_panel(*a, mat="sign_safety"))
        _add_warehouse_floor_markings(ctx)

    elif archetype == "bedroom":
        p("win_bed", _slots("back", [0.0, -0.5]) + _slots("left", [0.2]), 1.92, 0.14, 0.22, 2.38, lambda *a: _b_window(*a, curtains=True), pad_wall_u=0.14)
        p("door_bed", _slots("front", [-1.6, 1.6]) + _slots("right", [-1.5]), 0.88, 0.08, 0.0, 2.12, _b_door, pad_wall_u=0.18)
        p("wardrobe", _slots("back", [-1.82, 1.82]) + _slots("left", [-1.3]), 1.38, 0.54, 0.0, 2.22, _b_wardrobe)
        p("bookcase_bed", _slots("back", [1.78, -1.78]) + _slots("right", [1.4]), 0.96, 0.36, 0.0, 1.98, _b_bookcase)
        p("bed_side", _slots("left", [0.0, 0.6, -0.6]) + _slots("right", [0.0]), 1.92, 0.68, 0.0, 1.08, _b_bed_side)
        p("nightstand", _slots("left", [-1.32, 1.32]) + _slots("back", [1.02]), 0.50, 0.42, 0.0, 0.98, _b_nightstand_lamp)
        p("credenza_bed", _slots("right", [0.0, 0.6, -0.6]) + _slots("front", [0.8]), 1.32, 0.42, 0.0, 1.05, _b_credenza)
        p("art_b1", _slots("left", [0.0]) + _slots("right", [0.0]), 0.72, 0.04, 1.28, 2.02, lambda *a: _b_framed_art(*a, style=0))
        p("art_b2", _slots("right", [0.0, 0.5]) + _slots("front", [0.3]), 0.64, 0.04, 1.28, 1.96, lambda *a: _b_framed_art(*a, style=2))
        p("plant_bed", _slots("right", [-1.5, 1.5]) + _slots("back", [2.25]), 0.44, 0.44, 0.0, 1.22, _b_floor_plant)

    elif archetype == "laundry":
        p("win_lnd", _slots("left", [0.3, 0.0]) + _slots("right", [-0.3]), 1.78, 0.14, 0.32, 2.36, lambda *a: _b_window(*a, curtains=True), pad_wall_u=0.12)
        p("door_lnd", _slots("front", [-1.6, 1.6]) + _slots("right", [-1.5]), 0.88, 0.08, 0.0, 2.12, _b_door, pad_wall_u=0.18)
        p("washer_dryer", _slots("back", [-0.35, 0.0, 0.35]) + _slots("left", [-1.0]), 1.32, 0.56, 0.0, 1.88, _b_washer_dryer)
        p("cabinet_lnd", _slots("back", [-1.75, 1.75]) + _slots("right", [1.3]), 1.12, 0.46, 0.0, 2.18, lambda *a: _b_kitchen_cabinet_run(*a, with_uppers=True))
        p("drying_rack", _slots("back", [1.45, -1.55]) + _slots("right", [0.0, -0.5]), 1.15, 0.42, 0.0, 1.62, _b_drying_rack)
        p("locker_lnd", _slots("left", [-1.45, 1.45]) + _slots("front", [1.1]), 0.84, 0.42, 0.0, 1.90, _b_steel_locker)
        p("art_l1", _slots("right", [0.2, -0.2]) + _slots("front", [0.0]), 0.58, 0.04, 1.32, 1.96, lambda *a: _b_framed_art(*a, style=1))
        p("plant_lnd", _slots("right", [-1.55, 1.65]) + _slots("left", [1.65]), 0.40, 0.40, 0.0, 1.05, _b_floor_plant)

    else:  # office
        p("win_off", _slots("left", [0.3, 0.0]) + _slots("right", [-0.3]), 1.80, 0.13, 0.95, 2.28, lambda *a: _b_window(*a, blinds=True), pad_wall_u=0.12)
        p("door_off", _slots("front", [-1.6, 1.6]) + _slots("right", [-1.5]), 0.88, 0.08, 0.0, 2.12, _b_door, pad_wall_u=0.18)
        p("bookcase_l", _slots("back", [-1.62, -1.85]) + _slots("left", [-1.35]), 1.08, 0.36, 0.0, 2.02, _b_bookcase)
        p("bookcase_r", _slots("back", [1.62, 1.85]) + _slots("right", [1.35]), 1.08, 0.36, 0.0, 2.02, _b_bookcase)
        p("whiteboard", _slots("back", [0.0, -0.2, 0.2]) + _slots("right", [0.0]), 1.48, 0.06, 1.08, 1.98, _b_whiteboard)
        p("credenza", _slots("back", [0.0]) + _slots("right", [0.0]), 1.42, 0.42, 0.0, 0.98, _b_credenza, pad_wall_z=0.04)
        p("locker_off", _slots("right", [-0.1, 0.6, -0.8]) + _slots("front", [1.15]), 0.88, 0.42, 0.0, 1.42, _b_steel_locker)
        p("art_o1", _slots("right", [-0.1, 0.8]) + _slots("front", [0.25]), 0.64, 0.04, 1.56, 2.22, lambda *a: _b_framed_art(*a, style=2))
        p("art_o2", _slots("left", [-1.55, 1.55]) + _slots("front", [1.15]), 0.60, 0.04, 1.32, 1.98, lambda *a: _b_framed_art(*a, style=0))
        p("plant_o1", _slots("left", [1.65, -1.65]) + _slots("right", [1.65]), 0.44, 0.44, 0.0, 1.24, _b_floor_plant)
        p("plant_o2", _slots("right", [-1.65]) + _slots("front", [-0.75]), 0.38, 0.38, 0.0, 0.96, _b_floor_plant)


# ---------------------------------------------------------------------------
# Scene Inspection, Shell Detection, & XML Injection
# ---------------------------------------------------------------------------

def _is_shell_geom(name: str, gtype: int, pos: np.ndarray, size: np.ndarray) -> bool:
    """Identify bare static room enclosure geoms on worldbody (never tables/objects/robot)."""
    low = (name or "").lower()
    if low and NON_SHELL_GUARD_RE.search(low):
        # Exception: explicit wall/floor/ceiling compound names like back_wall_left_panel
        if not any(k in low for k in ("back_wall", "front_wall", "left_wall", "right_wall", "room_floor", "room_ceiling", "baseboard", "skirting")):
            return False
    if gtype == int(mj.mjtGeom.mjGEOM_PLANE) and abs(float(pos[2])) < 0.08:
        return True
    if not low or not SHELL_NAME_RE.search(low):
        return False
    if gtype == int(mj.mjtGeom.mjGEOM_BOX):
        dims = sorted(float(x) for x in size[:3])
        if "seam" in low or "baseboard" in low or "skirting" in low:
            return dims[2] >= 0.4
        return dims[2] >= 0.45 and dims[0] <= 0.14
    return False


def _geom_world_aabb(m: mj.MjModel, d: mj.MjData, gi: int) -> tuple[float, float, float, float, float, float] | None:
    gtype = int(m.geom_type[gi])
    if gtype == int(mj.mjtGeom.mjGEOM_PLANE):
        return None
    pos = d.geom_xpos[gi]
    mat = d.geom_xmat[gi].reshape(3, 3)
    sz = m.geom_size[gi]
    if gtype == int(mj.mjtGeom.mjGEOM_BOX):
        ext = np.abs(mat) @ sz[:3]
    elif gtype == int(mj.mjtGeom.mjGEOM_SPHERE):
        ext = np.array([sz[0], sz[0], sz[0]], dtype=np.float64)
    elif gtype in (int(mj.mjtGeom.mjGEOM_CYLINDER), int(mj.mjtGeom.mjGEOM_CAPSULE)):
        r = float(sz[0])
        hl = float(sz[1]) + (r if gtype == int(mj.mjtGeom.mjGEOM_CAPSULE) else 0.0)
        ext = np.abs(mat) @ np.array([r, r, hl], dtype=np.float64)
    elif gtype == int(mj.mjtGeom.mjGEOM_ELLIPSOID):
        ext = np.abs(mat) @ sz[:3]
    else:
        rb = float(m.geom_rbound[gi])
        if rb <= 0.0 or not math.isfinite(rb):
            rb = float(np.linalg.norm(sz))
        # Tight conservative mesh bound using rbound
        ext = np.array([rb, rb, rb], dtype=np.float64)
    return (
        float(pos[0] - ext[0]), float(pos[0] + ext[0]),
        float(pos[1] - ext[1]), float(pos[1] + ext[1]),
        float(pos[2] - ext[2]), float(pos[2] + ext[2]),
    )


def _parse_xml_with_comments(xml_path: Path) -> ET.ElementTree:
    return ET.parse(xml_path, parser=ET.XMLParser(target=ET.TreeBuilder(insert_comments=True)))


def _read_owned_manifest(root: ET.Element) -> tuple[dict[str, set[str]], list[ET.Element]]:
    """Read explicit RF_OWNED_MANIFEST comment(s) attached to <mujoco>. Empty when none present."""
    manifest: dict[str, set[str]] = {k: set() for k in ("textures", "materials", "geoms", "lights", "bodies")}
    comment_els: list[ET.Element] = []
    for child in list(root):
        if callable(child.tag):
            txt = (child.text or "").strip()
            if txt.startswith(MANIFEST_MARKER):
                raw = txt[len(MANIFEST_MARKER):].strip()
                try:
                    obj = json.loads(raw)
                except json.JSONDecodeError:
                    continue
                if isinstance(obj, dict) and obj.get("version") == 1:
                    comment_els.append(child)
                    for k in manifest:
                        vals = obj.get(k)
                        if isinstance(vals, list):
                            manifest[k].update(str(v) for v in vals if isinstance(v, str))
    return manifest, comment_els


def _strip_existing_rf(root: ET.Element) -> dict[str, int]:
    """Remove ONLY nodes explicitly listed in RF_OWNED_MANIFEST for idempotent re-runs.
    If no manifest is present, removes nothing (never deletes unowned original rf_* nodes)."""
    manifest, comment_els = _read_owned_manifest(root)
    removed = {k: 0 for k in ("textures", "materials", "geoms", "lights", "bodies")}
    if not comment_els:
        return removed
    asset = root.find("asset")
    if asset is not None:
        for child in list(asset):
            if callable(child.tag):
                continue
            nm = child.get("name") or ""
            if child.tag == "texture" and nm in manifest["textures"]:
                asset.remove(child)
                removed["textures"] += 1
            elif child.tag == "material" and nm in manifest["materials"]:
                asset.remove(child)
                removed["materials"] += 1
    wb = root.find("worldbody")
    if wb is not None:
        for child in list(wb):
            if callable(child.tag):
                continue
            nm = child.get("name") or ""
            if child.tag == "light" and nm in manifest["lights"]:
                wb.remove(child)
                removed["lights"] += 1
            elif child.tag == "body" and nm in manifest["bodies"]:
                wb.remove(child)
                removed["bodies"] += 1
            elif child.tag == "geom" and nm in manifest["geoms"]:
                # Belt-and-suspenders: never strip a collidable geom even if listed
                if child.get("contype") == "0" and child.get("conaffinity") == "0" and child.get("group") == "2":
                    wb.remove(child)
                    removed["geoms"] += 1
    for ce in comment_els:
        root.remove(ce)
    return removed


def _compute_orbit_cam_pos(lookat: np.ndarray, dist: float, az_deg: float, el_deg: float) -> np.ndarray:
    az = math.radians(az_deg)
    el = math.radians(el_deg)
    fwd = np.array([math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)], dtype=np.float64)
    return lookat - dist * fwd


def _build_walls(rx_min: float, rx_max: float, ry_min: float, ry_max: float, floor_z: float, room_h: float, hero_dir_xy: np.ndarray) -> dict[str, WallSpec]:
    """Map cardinal walls to semantic roles (back/front/left/right) based on main_cam forward direction."""
    cx = 0.5 * (rx_min + rx_max)
    cy = 0.5 * (ry_min + ry_max)
    hx = 0.5 * (rx_max - rx_min)
    hy = 0.5 * (ry_max - ry_min)
    # 4 cardinal outward-facing walls (outward = direction viewer looks to see the wall, so inward v = -outward)
    cardinals = [
        ("py", np.array([0.0, 1.0, 0.0]), np.array([cx, ry_max, floor_z]), np.array([1.0, 0.0, 0.0]), hx),
        ("ny", np.array([0.0, -1.0, 0.0]), np.array([cx, ry_min, floor_z]), np.array([-1.0, 0.0, 0.0]), hx),
        ("px", np.array([1.0, 0.0, 0.0]), np.array([rx_max, cy, floor_z]), np.array([0.0, -1.0, 0.0]), hy),
        ("nx", np.array([-1.0, 0.0, 0.0]), np.array([rx_min, cy, floor_z]), np.array([0.0, 1.0, 0.0]), hy),
    ]
    hd = np.array([float(hero_dir_xy[0]), float(hero_dir_xy[1]), 0.0], dtype=np.float64)
    n = float(np.linalg.norm(hd))
    hd = hd / n if n > 1e-6 else np.array([0.0, 1.0, 0.0])
    # Best-aligned cardinal = back (hero wall)
    back_idx = max(range(4), key=lambda i: float(np.dot(cardinals[i][1], hd)))
    out_back = cardinals[back_idx][1]
    out_front = -out_back
    z_up = np.array([0.0, 0.0, 1.0])
    out_right = np.cross(out_back, z_up)
    out_left = -out_right
    role_dirs = {"back": out_back, "front": out_front, "left": out_left, "right": out_right}
    walls: dict[str, WallSpec] = {}
    for role, rdir in role_dirs.items():
        ci = max(range(4), key=lambda i: float(np.dot(cardinals[i][1], rdir)))
        _, outward, origin, u_axis, half_u = cardinals[ci]
        v_axis = -outward
        walls[role] = WallSpec(role=role, origin=origin, u_axis=u_axis, v_axis=v_axis, half_u=half_u, height=room_h)
    return walls


def _mute_lights_above_hidden_ceilings(
    wb: ET.Element,
    m: mj.MjModel,
    d: mj.MjData,
    hidden_ceil_boxes: list[tuple[float, float, float, float, float, float]],
) -> tuple[float, list[str]]:
    """Zero diffuse/specular (render-only, keeping ambient) of direct <worldbody> shadow-casting
    local lights whose pos sat strictly above a newly hidden ceiling geom's XY footprint, preventing
    previously occluded lights from blasting the tabletop after the ceiling is moved to group=4."""
    if not hidden_ceil_boxes:
        return 0.0, []
    muted_diff = 0.0
    muted_names: list[str] = []
    for lel in [c for c in wb.findall("light") if not callable(c.tag)]:
        lname = lel.get("name") or ""
        mid = mj.mj_name2id(m, mj.mjtObj.mjOBJ_LIGHT, lname) if lname else -1
        if mid < 0:
            continue
        if int(m.light_type[mid]) == int(mj.mjtLightType.mjLIGHT_DIRECTIONAL):
            continue
        if not bool(m.light_castshadow[mid]):
            continue
        lpos = d.light_xpos[mid]
        for bx0, bx1, by0, by1, _bz0, bz1 in hidden_ceil_boxes:
            if (bx0 <= lpos[0] <= bx1) and (by0 <= lpos[1] <= by1) and (lpos[2] > bz1 + 0.005):
                muted_diff += float(np.mean(m.light_diffuse[mid, :3]))
                lel.set("diffuse", "0.0000 0.0000 0.0000")
                lel.set("specular", "0.0000 0.0000 0.0000")
                muted_names.append(lname)
                break
    return muted_diff, muted_names


def _ensure_min_headlight_floor(
    root: ET.Element,
    m: mj.MjModel,
    frame_tone: dict[str, Any] | None = None,
) -> dict[str, Any] | None:
    """Ensure furnished rooms never suffer a near-zero headlight cave when nlight >= 7 or spotlights are narrow.

    Strictly raise-only on under-lit `ambient` and `diffuse` channels toward a conservative,
    frame-tone-adaptive floor (NEVER lowers an existing brighter headlight, NEVER alters
    `specular`, and NEVER touches physics or `<map>`).
    """
    if int(m.vis.headlight.active) == 0:
        return None
    ref_luma = float(frame_tone.get("upper_luma", 0.50)) if isinstance(frame_tone, dict) else 0.50
    ref_warmth = float(frame_tone.get("warmth", 0.0)) if isinstance(frame_tone, dict) else 0.0
    luma_k = float(np.clip(0.78 + 0.44 * ref_luma, 0.82, 1.22))
    # Subtle warm/cool white-balance tint around unit mean
    w_shift = float(np.clip(ref_warmth * 0.30, -0.05, 0.05))
    tint = np.array([1.0 + w_shift, 1.0, 1.0 - w_shift], dtype=np.float64)
    tint /= float(tint.mean())

    min_amb = float(np.clip(0.14 * luma_k, 0.10, 0.20))
    min_dif = float(np.clip(0.18 * luma_k, 0.14, 0.26))
    cur_ha = np.asarray(m.vis.headlight.ambient, dtype=np.float64)
    cur_hd = np.asarray(m.vis.headlight.diffuse, dtype=np.float64)

    new_ha = np.maximum(cur_ha, np.clip(min_amb * tint, 0.0, 0.30))
    new_hd = np.maximum(cur_hd, np.clip(min_dif * tint, 0.0, 0.36))
    changed_ha = float(np.max(np.abs(new_ha - cur_ha))) > 2e-3
    changed_hd = float(np.max(np.abs(new_hd - cur_hd))) > 2e-3
    if not (changed_ha or changed_hd):
        return None
    children = list(root)
    last_vis_idx = max((i for i, c in enumerate(children) if c.tag == "visual"), default=-1)
    last_inc_idx = max((i for i, c in enumerate(children) if c.tag == "include"), default=-1)
    if last_vis_idx >= 0 and last_vis_idx > last_inc_idx:
        vis = children[last_vis_idx]
    else:
        vis = ET.SubElement(root, "visual")
    hl = vis.find("headlight")
    if hl is None:
        hl = ET.SubElement(vis, "headlight")
    if changed_ha:
        hl.set("ambient", _rgb3_str((float(new_ha[0]), float(new_ha[1]), float(new_ha[2]))))
    if changed_hd:
        hl.set("diffuse", _rgb3_str((float(new_hd[0]), float(new_hd[1]), float(new_hd[2]))))
    return {
        "ambient": [round(float(x), 4) for x in new_ha],
        "diffuse": [round(float(x), 4) for x in new_hd],
    }


def _add_balanced_lights(
    wb: ET.Element,
    m: mj.MjModel,
    pal: RoomPalette,
    rx_min: float,
    rx_max: float,
    ry_min: float,
    ry_max: float,
    floor_z: float,
    room_h: float,
    orig_had_ceiling: bool = False,
    muted_diff: float = 0.0,
    frame_tone: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Add up to 2 soft, castshadow=false interior point lights without exceeding OpenGL's 8-light budget."""
    existing_n = int(m.nlight)
    budget = max(0, min(2, 7 - existing_n))  # slot 0 reserved for headlight
    if budget == 0:
        return []
    # Narrow tabletop spotlights (cutoff < 65 deg) do NOT provide room-wide ambient illumination
    # outside their cone; exclude them when summing global ambient so furnished walls/corners stay lit.
    wide_amb_sum = 0.0
    wide_diff_sum = 0.0
    for i in range(existing_n):
        ltype = int(m.light_type[i])
        is_narrow_spot = (
            ltype == int(mj.mjtLightType.mjLIGHT_SPOT)
            and float(m.light_cutoff[i]) < 65.0
        )
        if not is_narrow_spot:
            wide_amb_sum += float(np.mean(m.light_ambient[i, :3]))
            wide_diff_sum += float(np.mean(m.light_diffuse[i, :3]))
        else:
            wide_diff_sum += 0.35 * float(np.mean(m.light_diffuse[i, :3]))
    sum_amb = wide_amb_sum
    sum_diff = max(0.0, wide_diff_sum - muted_diff)
    dir_cast = sum(
        1 for i in range(existing_n)
        if int(m.light_type[i]) == int(mj.mjtLightType.mjLIGHT_DIRECTIONAL) and bool(m.light_castshadow[i])
    )
    area = max(1.0, (rx_max - rx_min) * (ry_max - ry_min))
    area_scale = max(0.95, min(1.45, math.sqrt(area / 28.0)))
    # Gently adapt target room fill to reference frame luminance & warmth (safe neutral default when absent)
    ref_luma = float(frame_tone.get("upper_luma", 0.50)) if isinstance(frame_tone, dict) else 0.50
    ref_warmth = float(frame_tone.get("warmth", 0.0)) if isinstance(frame_tone, dict) else 0.0
    luma_scale = float(np.clip(0.82 + 0.36 * ref_luma, 0.85, 1.18))
    w_shift = float(np.clip(ref_warmth * 0.25, -0.05, 0.05))
    warm_tint = (1.0 + w_shift, 1.0, 1.0 - w_shift)

    # Target balanced interior illumination (L ~ 115-155) without blowing out already-bright scenes
    target_diff = (1.72 + (0.20 if (dir_cast > 0 and not orig_had_ceiling) else 0.0)) * area_scale * luma_scale
    rem_diff = max(0.14, min(1.12, target_diff - sum_diff * 0.70))
    per_diff = rem_diff / budget
    per_amb = max(0.05, min(0.15, (0.68 * luma_scale - sum_amb) / max(1, budget)))

    cx, cy = 0.5 * (rx_min + rx_max), 0.5 * (ry_min + ry_max)
    hx, hy = 0.5 * (rx_max - rx_min), 0.5 * (ry_max - ry_min)
    lz = floor_z + min(room_h - 0.16, 3.10)
    tint_a = tuple(_clamp01(pal.light_tint_a[c] * warm_tint[c]) for c in range(3))
    tint_b = tuple(_clamp01(pal.light_tint_b[c] * warm_tint[c]) for c in range(3))
    specs = [
        (f"{PREFIX}fill_a", (cx - hx * 0.54, cy - hy * 0.28, lz), tint_a, per_diff * 1.04, per_amb),
        (f"{PREFIX}fill_b", (cx + hx * 0.54, cy + hy * 0.38, lz), tint_b, per_diff * 0.96, per_amb * 0.82),
    ]
    added: list[dict[str, Any]] = []
    for lname, pos, tint, diff_s, amb_s in specs[:budget]:
        ET.SubElement(
            wb,
            "light",
            {
                "name": lname,
                "type": "point",
                "pos": f"{pos[0]:.4f} {pos[1]:.4f} {pos[2]:.4f}",
                "diffuse": _rgb3_str(_scale_rgb(tint, diff_s)),
                "specular": "0.0400 0.0400 0.0400",
                "ambient": _rgb3_str(_scale_rgb(tint, amb_s)),
                "attenuation": "1.0 0.035 0.008",
                "castshadow": "false",
            },
        )
        added.append({"name": lname, "pos": [round(x, 3) for x in pos], "diffuse_scale": round(diff_s, 3), "ambient_scale": round(amb_s, 3)})
    return added


def _ensure_single_visual_block(
    root: ET.Element,
    min_offw: int = 1280,
    min_offh: int = 720,
    min_shadowsize: int = 3072,
    min_offsamples: int = 4,
    m: mj.MjModel | None = None,
) -> None:
    """Ensure offscreen/quality minimums without discarding preserved visual settings or breaking <include> precedence."""
    children = list(root)
    all_visuals = [c for c in children if c.tag == "visual"]
    last_inc_idx = max((i for i, c in enumerate(children) if c.tag == "include"), default=-1)

    cur_w = int(m.vis.global_.offwidth) if m is not None else 640
    cur_h = int(m.vis.global_.offheight) if m is not None else 480
    cur_ss = int(m.vis.quality.shadowsize) if m is not None else 4096
    cur_os = int(m.vis.quality.offsamples) if m is not None else 4
    for v in all_visuals:
        g = v.find("global")
        if g is not None:
            if g.get("offwidth") is not None:
                cur_w = max(cur_w, int(float(g.get("offwidth"))))
            if g.get("offheight") is not None:
                cur_h = max(cur_h, int(float(g.get("offheight"))))
        q = v.find("quality")
        if q is not None:
            if q.get("shadowsize") is not None:
                cur_ss = max(cur_ss, int(float(q.get("shadowsize"))))
            if q.get("offsamples") is not None:
                cur_os = max(cur_os, int(float(q.get("offsamples"))))

    def _merge_visual_into(older_list: list[ET.Element], target: ET.Element) -> None:
        """Preserve child tags/attributes from earlier <visual> blocks without overriding newer values."""
        for old in reversed(older_list):
            for ch in list(old):
                existing = target.find(ch.tag)
                if existing is None:
                    target.append(ET.fromstring(ET.tostring(ch, encoding="utf-8")))
                else:
                    for ak, av in ch.attrib.items():
                        if ak not in existing.attrib:
                            existing.set(ak, av)
            root.remove(old)

    if last_inc_idx < 0:
        if all_visuals:
            vis = all_visuals[-1]
            _merge_visual_into(all_visuals[:-1], vis)
        else:
            vis = ET.Element("visual")
            idx = 0
            for i, ch in enumerate(children):
                if ch.tag in ("compiler", "option", "size"):
                    idx = i + 1
            root.insert(idx, vis)
    else:
        # Keep any <visual> blocks preceding <include> untouched so MuJoCo's document-order
        # precedence (`pre-<visual>` -> `<include>` -> trailing `<visual>`) is preserved across repeat runs.
        trailing_visuals = [c for i, c in enumerate(children) if i > last_inc_idx and c.tag == "visual"]
        if trailing_visuals:
            vis = trailing_visuals[-1]
            _merge_visual_into(trailing_visuals[:-1], vis)
        else:
            vis = ET.SubElement(root, "visual")

    glob = vis.find("global")
    if glob is None:
        glob = ET.SubElement(vis, "global")
    glob.set("offwidth", str(max(cur_w, min_offw)))
    glob.set("offheight", str(max(cur_h, min_offh)))
    qual = vis.find("quality")
    if qual is None:
        qual = ET.SubElement(vis, "quality")
    qual.set("shadowsize", str(max(cur_ss, min_shadowsize)))
    qual.set("offsamples", str(max(cur_os, min_offsamples)))


def _compute_orbit_params(m: mj.MjModel, d: mj.MjData, ws_xy: tuple[float, float, float, float] | None = None, floor_z: float = 0.0) -> tuple[np.ndarray, float, float, float]:
    """Shared orbit camera spec (lookat, distance, main_az_deg, elev_deg) used by both planning and rendering."""
    main_az = 90.0
    main_id = mj.mj_name2id(m, mj.mjtObj.mjOBJ_CAMERA, "main_cam")
    if main_id < 0 and m.ncam > 0:
        main_id = 0
    if main_id >= 0:
        fwd = -d.cam_xmat[main_id].reshape(3, 3)[:, 2]
        if np.linalg.norm(fwd[:2]) > 1e-4:
            main_az = math.degrees(math.atan2(float(fwd[1]), float(fwd[0])))
    tid = mj.mj_name2id(m, mj.mjtObj.mjOBJ_GEOM, "tabletop")
    if tid >= 0:
        lookat = d.geom_xpos[tid].copy()
        lookat[2] += 0.14
    elif ws_xy is not None:
        lookat = np.array([0.5 * (ws_xy[0] + ws_xy[1]), 0.5 * (ws_xy[2] + ws_xy[3]), floor_z + 0.85], dtype=np.float64)
    else:
        lookat = np.array([0.0, -0.05, floor_z + 0.85], dtype=np.float64)
    if ws_xy is not None:
        span = max(ws_xy[1] - ws_xy[0], ws_xy[3] - ws_xy[2])
        dist = max(2.25, 0.45 * span + 1.45)
    else:
        dist = 2.30
    return lookat, dist, main_az, -18.0


def _rebase_relative_paths_if_needed(root: ET.Element, src_dir: Path, dst_dir: Path) -> int:
    """When writing XML to a different directory, rebase missing or differing relative asset/include paths to src_dir."""
    if src_dir.resolve() == dst_dir.resolve():
        return 0
    comp = root.find("compiler")
    assetdir = (comp.get("assetdir") or "") if comp is not None else ""
    meshdir = (comp.get("meshdir") or assetdir) if comp is not None else ""
    texturedir = (comp.get("texturedir") or assetdir) if comp is not None else ""
    rebased = 0
    for el in root.iter():
        if el.tag not in ("mesh", "texture", "hfield", "skin", "include"):
            continue
        fval = (el.get("file") or "").strip()
        if not fval or os.path.isabs(fval):
            continue
        sub = meshdir if el.tag == "mesh" else (texturedir if el.tag == "texture" else (assetdir if el.tag != "include" else ""))
        base_dst = (dst_dir / sub) if sub else dst_dir
        base_src = (src_dir / sub) if sub else src_dir
        src_file = base_src / fval
        dst_file = base_dst / fval
        if src_file.is_file():
            same_content = False
            if dst_file.is_file():
                try:
                    same_content = (dst_file.resolve() == src_file.resolve()) or (_sha256_file(dst_file) == _sha256_file(src_file))
                except OSError:
                    same_content = False
            if not same_content:
                el.set("file", str(src_file.resolve()))
                rebased += 1
    return rebased


def furnish_room(
    scene_xml: str | Path,
    out_xml: str | Path,
    archetype: str = "auto",
    frame_path: str | Path | None = None,
    video_path: str | Path | None = None,
    pbr_dirs: list[str | Path] | None = None,
    assets_dirname: str | None = None,
    clearance_m: float = 0.65,
    min_room_w: float = 5.6,
    min_room_d: float = 5.0,
    room_h: float = 2.85,
    seed: int = 42,
    hide_existing_shell: bool = True,
    use_vlm: bool = True,
    vlm_socket: str | Path | None = None,
    vlm_token_fd: int | None = None,
    keyframe: str = "stand",
) -> dict[str, Any]:
    """Furnish a MuJoCo scene with a 6-sided procedural architectural room and zero physics impact."""
    src_xml = Path(scene_xml).resolve()
    dst_xml = Path(out_xml).resolve()
    if src_xml == dst_xml:
        raise ValueError("out_xml must differ from scene_xml (never mutate frozen originals in place)")
    dst_xml.parent.mkdir(parents=True, exist_ok=True)

    t0 = time.monotonic()
    # 1. Infer archetype & palette
    inf = infer_room_archetype(
        src_xml,
        frame_path=frame_path,
        video_path=video_path,
        use_vlm=use_vlm,
        vlm_socket=vlm_socket,
        vlm_token_fd=vlm_token_fd,
        override_archetype=archetype,
    )
    chosen_arch = inf["archetype"]
    pal = _adapt_palette(chosen_arch, inf)

    # 2. Parse XML (preserving comments/manifest) and load MuJoCo model for exact kinematic bounds
    tree = _parse_xml_with_comments(src_xml)
    root = tree.getroot()
    prior_manifest, _ = _read_owned_manifest(root)
    prior_owned_geoms = prior_manifest["geoms"]

    m = mj.MjModel.from_xml_path(str(src_xml))
    d = mj.MjData(m)
    kid = mj.mj_name2id(m, mj.mjtObj.mjOBJ_KEY, keyframe)
    if kid >= 0:
        mj.mj_resetDataKeyframe(m, d, kid)
    mj.mj_forward(m, d)

    shell_geom_names: set[str] = set()
    shell_geom_ids: set[int] = set()
    unnamed_shell_wb_indices: set[int] = set()
    unnamed_shell_info: list[tuple[int, int, str]] = []
    floor_z = 0.0
    floor_found = False
    wb_geom_idx = 0
    for gi in range(m.ngeom):
        if int(m.geom_bodyid[gi]) != 0:
            continue
        gname = mj.mj_id2name(m, mj.mjtObj.mjOBJ_GEOM, gi) or ""
        if gname and gname in prior_owned_geoms:
            wb_geom_idx += 1
            continue
        gtype = int(m.geom_type[gi])
        if _is_shell_geom(gname, gtype, d.geom_xpos[gi], m.geom_size[gi]):
            shell_geom_ids.add(gi)
            if gname:
                shell_geom_names.add(gname)
            else:
                unnamed_shell_wb_indices.add(wb_geom_idx)
                gt_name = mj.mjtGeom(gtype).name.replace("mjGEOM_", "").lower()
                unnamed_shell_info.append((wb_geom_idx, gi, gt_name))
            if gtype == int(mj.mjtGeom.mjGEOM_PLANE):
                floor_z = float(d.geom_xpos[gi, 2])
                floor_found = True
            elif not floor_found and gtype == int(mj.mjtGeom.mjGEOM_BOX) and any(k in gname.lower() for k in ("floor", "ground")):
                mat = d.geom_xmat[gi].reshape(3, 3)
                hz = float(np.sum(np.abs(mat[2, :]) * m.geom_size[gi, :3]))
                floor_z = float(d.geom_xpos[gi, 2] + hz)
                floor_found = True
        wb_geom_idx += 1
    total_compiled_wb_geoms = wb_geom_idx

    ws_xmin = ws_ymin = ws_zmin = 1e9
    ws_xmax = ws_ymax = ws_zmax = -1e9
    for gi in range(m.ngeom):
        if gi in shell_geom_ids:
            continue
        gname = mj.mj_id2name(m, mj.mjtObj.mjOBJ_GEOM, gi) or ""
        if gname and gname in prior_owned_geoms:
            continue
        bb = _geom_world_aabb(m, d, gi)
        if bb is None:
            continue
        ws_xmin = min(ws_xmin, bb[0]); ws_xmax = max(ws_xmax, bb[1])
        ws_ymin = min(ws_ymin, bb[2]); ws_ymax = max(ws_ymax, bb[3])
        ws_zmin = min(ws_zmin, bb[4]); ws_zmax = max(ws_zmax, bb[5])
    if ws_xmin > ws_xmax:
        ws_xmin, ws_xmax, ws_ymin, ws_ymax, ws_zmin, ws_zmax = -0.5, 0.5, -0.5, 0.5, 0.0, 1.4

    ws_xy = (ws_xmin, ws_xmax, ws_ymin, ws_ymax)
    keepout_xy = (ws_xmin - clearance_m, ws_xmax + clearance_m, ws_ymin - clearance_m, ws_ymax + clearance_m)
    ws_center = np.array([0.5 * (ws_xmin + ws_xmax), 0.5 * (ws_ymin + ws_ymax), max(floor_z + 0.55, 0.55 * (ws_zmin + ws_zmax))], dtype=np.float64)

    # Cameras
    cameras: list[tuple[str, np.ndarray]] = []
    hero_dir_xy = np.array([0.0, 1.0], dtype=np.float64)
    main_az_deg = 90.0
    for ci in range(m.ncam):
        cname = mj.mj_id2name(m, mj.mjtObj.mjOBJ_CAMERA, ci) or f"cam_{ci}"
        cpos = d.cam_xpos[ci].copy()
        cameras.append((cname, cpos))
        if cname == "main_cam" or (ci == 0 and "main_cam" not in [mj.mj_id2name(m, mj.mjtObj.mjOBJ_CAMERA, k) for k in range(m.ncam)]):
            fwd = -d.cam_xmat[ci].reshape(3, 3)[:, 2]
            if np.linalg.norm(fwd[:2]) > 1e-4:
                hero_dir_xy = fwd[:2] / np.linalg.norm(fwd[:2])
                main_az_deg = math.degrees(math.atan2(float(hero_dir_xy[1]), float(hero_dir_xy[0])))

    # Add synthetic +/-45 deg orbit cameras using the exact same shared spec as render_comparison_sheet
    orbit_lookat, orbit_dist, orbit_main_az, orbit_elev = _compute_orbit_params(m, d, ws_xy=ws_xy, floor_z=floor_z)
    for da in (-45.0, 45.0):
        opos = _compute_orbit_cam_pos(orbit_lookat, orbit_dist, orbit_main_az + da, orbit_elev)
        cameras.append((f"_orbit_{int(da):+d}", opos))
    # Also register moving-forehead ego camera at t=0 if torso_link exists (matches isolated_verify.py)
    for bi in range(m.nbody):
        bname = mj.mj_id2name(m, mj.mjtObj.mjOBJ_BODY, bi) or ""
        if bname == "torso_link" or bname.endswith("torso_link"):
            r_t = d.xmat[bi].reshape(3, 3)
            eye_t0 = d.xpos[bi] + r_t @ np.array([0.11, 0.0, 0.44], dtype=np.float64)
            cameras.append(("_head_cam_t0", eye_t0))
            break

    # Room bounds enclosing keepout + furniture band + all cameras + margin
    furn_band = 0.72
    cam_margin = 0.78
    rx_min = keepout_xy[0] - furn_band
    rx_max = keepout_xy[1] + furn_band
    ry_min = keepout_xy[2] - furn_band
    ry_max = keepout_xy[3] + furn_band
    max_cam_z = floor_z + 1.4
    for _cn, cp in cameras:
        rx_min = min(rx_min, float(cp[0]) - cam_margin)
        rx_max = max(rx_max, float(cp[0]) + cam_margin)
        ry_min = min(ry_min, float(cp[1]) - cam_margin)
        ry_max = max(ry_max, float(cp[1]) + cam_margin)
        max_cam_z = max(max_cam_z, float(cp[2]))
    # Enforce minimum comfortable room width/depth symmetrically
    if rx_max - rx_min < min_room_w:
        pad = 0.5 * (min_room_w - (rx_max - rx_min))
        rx_min -= pad; rx_max += pad
    if ry_max - ry_min < min_room_d:
        pad = 0.5 * (min_room_d - (ry_max - ry_min))
        ry_min -= pad; ry_max += pad
    # Clear indoor local shadow-casting lights within [floor_z, floor_z + 6.0 m] so the generated
    # ceiling slab does not occlude studio/high-bay fixtures; distant positional sun/sky lights above
    # floor_z + 6.0 m are explicitly outside the indoor ceiling clearance bound and reported below.
    _INDOOR_SHADOW_LIGHT_MAX_Z_OFFSET = 6.0
    max_shadow_light_z = floor_z
    high_shadow_lights_above_ceiling: list[dict[str, Any]] = []
    for li in range(int(m.nlight)):
        if int(m.light_type[li]) != int(mj.mjtLightType.mjLIGHT_DIRECTIONAL) and bool(m.light_castshadow[li]):
            lz_i = float(d.light_xpos[li, 2])
            if math.isfinite(lz_i):
                if lz_i <= floor_z + _INDOOR_SHADOW_LIGHT_MAX_Z_OFFSET:
                    max_shadow_light_z = max(max_shadow_light_z, lz_i)
                else:
                    lname_hi = mj.mj_id2name(m, mj.mjtObj.mjOBJ_LIGHT, li) or f"light_{li}"
                    high_shadow_lights_above_ceiling.append({"name": lname_hi, "z_m": round(lz_i, 4)})
    eff_room_h = max(
        room_h,
        (ws_zmax - floor_z) + 1.15,
        (max_cam_z - floor_z) + 0.72,
        min(_INDOOR_SHADOW_LIGHT_MAX_Z_OFFSET + 0.20, (max_shadow_light_z - floor_z) + 0.18),
    )

    # 3. Strip only previously owned manifest entries & preserve every original physics attribute verbatim
    _strip_existing_rf(root)
    _ensure_single_visual_block(root, min_offw=1280, min_offh=720, m=m)

    asset_el = root.find("asset")
    if asset_el is None:
        asset_el = ET.SubElement(root, "asset")
    wb = root.find("worldbody")
    if wb is None:
        wb = ET.SubElement(root, "worldbody")

    hidden_shells: list[str] = []
    unhidden_included_shells: list[str] = []
    has_any_include = root.find(".//include") is not None
    direct_wb_geoms = [ch for ch in wb.findall("geom") if not callable(ch.tag)]
    if hide_existing_shell:
        hidden_named: set[str] = set()
        hidden_unnamed_idx: set[int] = set()
        can_match_unnamed = (not has_any_include) and (len(direct_wb_geoms) + len(prior_owned_geoms) == total_compiled_wb_geoms) and (len(prior_owned_geoms) == 0)
        for idx_wb, ch in enumerate(direct_wb_geoms):
            gn = ch.get("name") or ""
            if gn and gn in shell_geom_names:
                ch.set("group", "4")
                hidden_shells.append(gn)
                hidden_named.add(gn)
            elif (not gn) and can_match_unnamed and (idx_wb in unnamed_shell_wb_indices):
                ch.set("group", "4")
                hidden_shells.append(f"<unnamed_wb_geom_{idx_wb}>")
                hidden_unnamed_idx.add(idx_wb)
        for gn in sorted(shell_geom_names - hidden_named):
            unhidden_included_shells.append(gn)
        for idx_wb, gi, gt_name in unnamed_shell_info:
            if idx_wb not in hidden_unnamed_idx:
                unhidden_included_shells.append(f"<unnamed_shell_wb{idx_wb}_gid{gi}_{gt_name}>")

    rebased_assets = _rebase_relative_paths_if_needed(root, src_xml.parent, dst_xml.parent)

    # Resolve texturedir / assetdir if compiler sets one; scope default folder by output stem to avoid collisions
    eff_assets_dirname = assets_dirname if assets_dirname else f"_room_furnish_{dst_xml.stem}"
    comp = root.find("compiler")
    tex_dir_attr = ""
    if comp is not None:
        tex_dir_attr = (comp.get("texturedir") or comp.get("assetdir") or "").strip()
    assets_dir = dst_xml.parent / eff_assets_dirname
    rel_prefix = str(assets_dir.resolve()) if tex_dir_attr else eff_assets_dirname

    # Snapshot ALL unowned names globally across the XML (MuJoCo namespaces are global per element type)
    existing_asset_keys = {(c.tag, c.get("name")) for c in root.iter() if (not callable(c.tag)) and c.tag in ("texture", "material") and c.get("name")}
    existing_wb_keys = {(c.tag, c.get("name")) for c in root.iter() if (not callable(c.tag)) and c.tag in ("geom", "light", "body") and c.get("name")}
    pre_asset_len = len(asset_el)
    pre_wb_len = len(wb)

    # Deterministic per-archetype/seed RNG
    rng = np.random.default_rng(int(seed) + sum(ord(c) for c in chosen_arch) * 97)
    resolved_pbr = [Path(p) for p in (pbr_dirs or [])]
    used_pbr = _prepare_textures_and_materials(asset_el, assets_dir, rel_prefix, pal, resolved_pbr, rng)

    # Build target sample points on workspace AABB (center + 8 corners + all free-body centers/corners)
    ws_targets = [ws_center]
    for tx in (ws_xmin, ws_xmax):
        for ty in (ws_ymin, ws_ymax):
            for tz in (max(floor_z + 0.08, ws_zmin), min(ws_zmax, floor_z + 1.55)):
                ws_targets.append(np.array([tx, ty, tz], dtype=np.float64))
    for jid in range(m.njnt):
        if int(m.jnt_type[jid]) == int(mj.mjtJoint.mjJNT_FREE):
            bid = int(m.jnt_bodyid[jid])
            ws_targets.append(d.xpos[bid].copy())
            for gi in range(m.ngeom):
                if int(m.geom_bodyid[gi]) == bid:
                    bb = _geom_world_aabb(m, d, gi)
                    if bb is not None:
                        ws_targets.append(np.array([bb[0], bb[2], bb[4]], dtype=np.float64))
                        ws_targets.append(np.array([bb[1], bb[3], bb[5]], dtype=np.float64))

    # Build exact CameraFrustum records for every scene camera (and synthetic default action_cam if absent)
    camera_frustums: list[CameraFrustum] = []
    cam_names_present: set[str] = set()
    for ci in range(m.ncam):
        cname = mj.mj_id2name(m, mj.mjtObj.mjOBJ_CAMERA, ci) or f"cam_{ci}"
        cam_names_present.add(cname)
        cpos = d.cam_xpos[ci].copy()
        R = d.cam_xmat[ci].reshape(3, 3)
        right_v, up_v, fwd_v = R[:, 0].copy(), R[:, 1].copy(), (-R[:, 2]).copy()
        fovy_rad = math.radians(float(m.cam_fovy[ci]) if float(m.cam_fovy[ci]) > 1.0 else 48.0)
        depths = [float(np.dot(t - cpos, fwd_v)) for t in ws_targets]
        is_wrist = "wrist" in cname.lower() or "hand" in cname.lower()
        camera_frustums.append(CameraFrustum(
            name=cname,
            pos=cpos,
            right=right_v,
            up=up_v,
            fwd=fwd_v,
            fovy_rad=fovy_rad,
            aspect=16.0 / 9.0,
            ws_near_depth=min(depths),
            ws_center_depth=float(depths[0]),
            ws_far_depth=max(depths),
            check_foreground_frustum=(not is_wrist),
        ))
    if not ({"side_cam", "action_cam", "overview_cam"} & cam_names_present):
        # Protect the default 3/4 action_cam corridor even when action_cam is injected downstream in Stage 6
        span_xy = max(0.8, ws_xmax - ws_xmin, ws_ymax - ws_ymin)
        dist_ac = max(1.5, min(2.8, span_xy * 1.45))
        def_ac_pos = np.array([ws_center[0] + dist_ac * 0.72, ws_center[1] - dist_ac * 0.68, ws_center[2] + max(0.55, 0.42 * dist_ac)], dtype=np.float64)
        cameras.append(("_default_action_cam", def_ac_pos))
        camera_frustums.append(_make_camera_frustum_from_lookat("_default_action_cam", def_ac_pos, ws_center, ws_targets, fovy_deg=48.0))
    for da in (-45.0, 45.0):
        opos = _compute_orbit_cam_pos(orbit_lookat, orbit_dist, orbit_main_az + da, orbit_elev)
        camera_frustums.append(_make_camera_frustum_from_lookat(f"_orbit_{int(da):+d}", opos, orbit_lookat, ws_targets, fovy_deg=45.0, check_foreground_frustum=False))

    walls = _build_walls(rx_min, rx_max, ry_min, ry_max, floor_z, eff_room_h, hero_dir_xy)
    # Attach all rf_* geoms directly to <worldbody> (no child <body> nodes -> zero settotalmass/boundmass impact)
    ctx = SceneContext(
        root_el=root,
        room_body=wb,
        pal=pal,
        rng=rng,
        walls=walls,
        rx_min=rx_min,
        rx_max=rx_max,
        ry_min=ry_min,
        ry_max=ry_max,
        floor_z=floor_z,
        room_h=eff_room_h,
        ws_xy=ws_xy,
        keepout_xy=keepout_xy,
        ws_targets=ws_targets,
        cameras=cameras,
        camera_frustums=camera_frustums,
    )
    orig_had_ceiling = any(
        (
            ((gn := mj.mj_id2name(m, mj.mjtObj.mjOBJ_GEOM, gi) or "") not in prior_owned_geoms)
            and (
                any(k in gn.lower() for k in ("ceiling", "roof"))
                or (
                    (not gn)
                    and (gi in shell_geom_ids)
                    and float(d.geom_xpos[gi, 2]) >= floor_z + 1.8
                )
            )
        )
        for gi in range(m.ngeom)
    )
    hidden_ceil_boxes: list[tuple[float, float, float, float, float, float]] = []
    for gn in hidden_shells:
        if any(k in gn.lower() for k in ("ceiling", "roof")):
            gi = mj.mj_name2id(m, mj.mjtObj.mjOBJ_GEOM, gn)
            if gi >= 0:
                bb = _geom_world_aabb(m, d, gi)
                if bb is not None:
                    hidden_ceil_boxes.append(bb)
    muted_diff, muted_ceiling_lights = _mute_lights_above_hidden_ceilings(wb, m, d, hidden_ceil_boxes)
    _build_architectural_shell(ctx)
    _populate_archetype(ctx, chosen_arch)
    frame_tone = inf.get("frame_tone") if isinstance(inf, dict) else None
    added_lights = _add_balanced_lights(
        wb, m, pal, rx_min, rx_max, ry_min, ry_max, floor_z, eff_room_h,
        orig_had_ceiling=orig_had_ceiling,
        muted_diff=muted_diff,
        frame_tone=frame_tone,
    )
    headlight_floor = _ensure_min_headlight_floor(root, m, frame_tone=frame_tone)

    # Collect exact ownership manifest for newly appended nodes & reject collisions with unowned original names
    new_assets = list(asset_el)[pre_asset_len:]
    new_wb = list(wb)[pre_wb_len:]
    conflicts: list[str] = []
    owned_manifest: dict[str, Any] = {"version": 1, "textures": [], "materials": [], "geoms": [], "lights": [], "bodies": []}
    for el in new_assets:
        nm = el.get("name") or ""
        if (el.tag, nm) in existing_asset_keys:
            conflicts.append(f"asset/{el.tag}:{nm}")
        if el.tag == "texture" and nm:
            owned_manifest["textures"].append(nm)
        elif el.tag == "material" and nm:
            owned_manifest["materials"].append(nm)
    for el in new_wb:
        nm = el.get("name") or ""
        if (el.tag, nm) in existing_wb_keys:
            conflicts.append(f"worldbody/{el.tag}:{nm}")
        if el.tag == "geom" and nm:
            owned_manifest["geoms"].append(nm)
        elif el.tag == "light" and nm:
            owned_manifest["lights"].append(nm)
        elif el.tag == "body" and nm:
            owned_manifest["bodies"].append(nm)
    if conflicts:
        raise ValueError(f"Name collision with unowned original XML element(s): {conflicts[:10]}")
    root.append(ET.Comment(f"{MANIFEST_MARKER}{json.dumps(owned_manifest, separators=(',', ':'))}"))
    owned_geoms_set = set(owned_manifest["geoms"])

    # Write formatted XML
    ET.indent(tree, space="  ")
    tree.write(dst_xml, encoding="utf-8", xml_declaration=False)

    # Post-check: verify furnished XML compiles cleanly & clamp <visual><map znear> so the
    # inflated room stat.extent never pushes the actual near clip plane past 0.045 m
    # (prevents clipping close-up robot upper arms in head_cam/main_cam; render-only).
    m_new = mj.MjModel.from_xml_path(str(dst_xml))
    extent_new = max(1e-3, float(m_new.stat.extent))
    cur_znear = float(m_new.vis.map.znear)
    # Use 0.0445 m target + downward float32 nextafter with scientific-precision serialization
    # so float32 rounding never exceeds 0.045 m even at large explicit stat.extent (e.g. 1e4-1e6).
    max_near_m = 0.0445
    if cur_znear * extent_new > 0.0449:
        raw_znear = max_near_m / extent_new
        safe_znear = float(np.nextafter(np.float32(raw_znear), np.float32(0.0)))
        if (not math.isfinite(safe_znear)) or safe_znear <= 0.0:
            raise ValueError(
                f"Unsupported stat.extent={extent_new} cannot satisfy compiled znear * extent <= 0.045 m"
            )
        children_z = list(root)
        last_vis_z = max((i for i, c in enumerate(children_z) if c.tag == "visual"), default=-1)
        last_inc_z = max((i for i, c in enumerate(children_z) if c.tag == "include"), default=-1)
        vis_el = children_z[last_vis_z] if (last_vis_z >= 0 and last_vis_z > last_inc_z) else ET.SubElement(root, "visual")
        map_el = vis_el.find("map")
        if map_el is None:
            map_el = ET.SubElement(vis_el, "map")
        map_el.set("znear", f"{safe_znear:.7g}")
        ET.indent(tree, space="  ")
        tree.write(dst_xml, encoding="utf-8", xml_declaration=False)
        m_new = mj.MjModel.from_xml_path(str(dst_xml))
    compiled_near_m = float(m_new.vis.map.znear) * float(m_new.stat.extent)
    if compiled_near_m > 0.045:
        raise ValueError(
            f"Compiled near clip plane {compiled_near_m:.6f} m exceeds 0.045 m "
            f"(znear={float(m_new.vis.map.znear):.8g}, extent={float(m_new.stat.extent):.4f})"
        )
    d_new = mj.MjData(m_new)
    kid_new = mj.mj_name2id(m_new, mj.mjtObj.mjOBJ_KEY, keyframe)
    if kid_new >= 0:
        mj.mj_resetDataKeyframe(m_new, d_new, kid_new)
    mj.mj_forward(m_new, d_new)

    # Assert every owned rf_* geom is strictly contype=0, conaffinity=0, group=2
    rf_geom_count = 0
    bad_rf_geoms: list[str] = []
    geom_name_to_id: dict[str, int] = {}
    for gi in range(m_new.ngeom):
        gn = mj.mj_id2name(m_new, mj.mjtObj.mjOBJ_GEOM, gi) or ""
        if gn in owned_geoms_set:
            rf_geom_count += 1
            geom_name_to_id[gn] = gi
            if int(m_new.geom_contype[gi]) != 0 or int(m_new.geom_conaffinity[gi]) != 0 or int(m_new.geom_group[gi]) != 2:
                bad_rf_geoms.append(gn)

    # Explicit sightline check using ACTUAL compiled owned non-shell geom AABBs (catches any protrusion)
    shell_tag_prefixes = (f"{PREFIX}floor_", f"{PREFIX}ceiling_", f"{PREFIX}wall_", f"{PREFIX}dado_", f"{PREFIX}stripe_", f"{PREFIX}baseboard_", f"{PREFIX}crown_", f"{PREFIX}pilaster_", f"{PREFIX}pil_base_", f"{PREFIX}ceil_beam_", f"{PREFIX}led_", f"{PREFIX}fm_")
    compiled_furn_aabbs: list[tuple[str, tuple[float, float, float, float, float, float]]] = []
    for gn, gi in geom_name_to_id.items():
        if gn.startswith(shell_tag_prefixes):
            continue
        bb = _geom_world_aabb(m_new, d_new, gi)
        if bb is not None:
            compiled_furn_aabbs.append((gn, bb))

    # Per-item compiled union AABB: check nominal-bound containment & pairwise furniture/opening overlaps (> 5 mm)
    compiled_item_aabbs: list[tuple[str, tuple[float, float, float, float, float, float]]] = []
    nominal_bound_overshoots: list[dict[str, Any]] = []
    for item_name, nom_aabb, item_gnames in ctx.placed_item_geoms:
        bbs = [bb for gn in item_gnames if gn in geom_name_to_id and (bb := _geom_world_aabb(m_new, d_new, geom_name_to_id[gn])) is not None]
        if not bbs:
            continue
        act = (
            min(b[0] for b in bbs), max(b[1] for b in bbs),
            min(b[2] for b in bbs), max(b[3] for b in bbs),
            min(b[4] for b in bbs), max(b[5] for b in bbs),
        )
        compiled_item_aabbs.append((item_name, act))
        overs = (
            nom_aabb[0] - act[0], act[1] - nom_aabb[1],
            nom_aabb[2] - act[2], act[3] - nom_aabb[3],
            nom_aabb[4] - act[4], act[5] - nom_aabb[5],
        )
        max_over = max(overs)
        if max_over > 0.005:
            nominal_bound_overshoots.append({
                "name": item_name,
                "max_overshoot_m": round(float(max_over), 4),
                "nominal_aabb": [round(v, 4) for v in nom_aabb],
                "actual_aabb": [round(v, 4) for v in act],
            })
    pairwise_furniture_overlaps: list[dict[str, Any]] = []
    for i in range(len(compiled_item_aabbs)):
        ni, ai = compiled_item_aabbs[i]
        for j in range(i + 1, len(compiled_item_aabbs)):
            nj, aj = compiled_item_aabbs[j]
            if _aabb_overlap_3d(ai, aj, pad_xy=-0.005, pad_z=-0.005):
                ox = min(ai[1], aj[1]) - max(ai[0], aj[0])
                oy = min(ai[3], aj[3]) - max(ai[2], aj[2])
                oz = min(ai[5], aj[5]) - max(ai[4], aj[4])
                pairwise_furniture_overlaps.append({
                    "pair": [ni, nj],
                    "overlap_m": [round(float(ox), 4), round(float(oy), 4), round(float(oz), 4)],
                })

    sightline_audit: dict[str, Any] = {}
    frustum_by_name = {fr.name: fr for fr in camera_frustums}
    all_audit_cams: list[tuple[str, np.ndarray]] = [
        (mj.mj_id2name(m, mj.mjtObj.mjOBJ_CAMERA, ci) or f"cam_{ci}", d_new.cam_xpos[ci].copy())
        for ci in range(m.ncam)
    ] + [(cn, cp) for cn, cp in cameras if cn.startswith(("_orbit_", "_head_cam_", "_default_action_"))]
    for cname, cpos in all_audit_cams:
        blocked_by: list[str] = []
        frustum_blocked_by: list[str] = []
        too_close_by: list[str] = []
        fr_cam = frustum_by_name.get(cname)
        for gname_f, pb in compiled_furn_aabbs:
            bmin = np.array([pb[0], pb[2], pb[4]], dtype=np.float64)
            bmax = np.array([pb[1], pb[3], pb[5]], dtype=np.float64)
            if _point_to_aabb_dist(cpos, bmin, bmax) < 0.30:
                too_close_by.append(gname_f)
            if any(_segment_intersects_aabb(cpos, tgt, bmin, bmax) for tgt in ws_targets):
                blocked_by.append(gname_f)
            if fr_cam is not None and _aabb_intersects_foreground_frustum(pb, fr_cam, aabb_pad_xy=0.0, aabb_pad_z=0.0, depth_margin=0.0):
                frustum_blocked_by.append(gname_f)
        inside_room = (rx_min < cpos[0] < rx_max) and (ry_min < cpos[1] < ry_max) and (floor_z < cpos[2] < floor_z + eff_room_h)
        sightline_audit[cname] = {
            "inside_room": bool(inside_room),
            "blocked_by": blocked_by,
            "frustum_blocked_by": frustum_blocked_by,
            "too_close_by": too_close_by,
        }

    rangefinders = [
        mj.mj_id2name(m, mj.mjtObj.mjOBJ_SENSOR, si) or f"sensor_{si}"
        for si in range(m.nsensor)
        if int(m.sensor_type[si]) == int(mj.mjtSensor.mjSENS_RANGEFINDER)
    ]

    # Check minimum 2D clearance between ws_xy and every compiled rf_* furniture geom AABB
    min_clearance = 1e9
    for _gn, pb in compiled_furn_aabbs:
        dx = max(0.0, pb[0] - ws_xy[1], ws_xy[0] - pb[1])
        dy = max(0.0, pb[2] - ws_xy[3], ws_xy[2] - pb[3])
        min_clearance = min(min_clearance, max(dx, dy))

    return {
        "code_sha256": _sha256_file(Path(__file__).resolve()),
        "seed": int(seed),
        "source_xml": str(src_xml),
        "output_xml": str(dst_xml),
        "source_sha256": _sha256_file(src_xml),
        "output_sha256": _sha256_file(dst_xml),
        "archetype_inference": inf,
        "room_bounds": {
            "rx": [round(rx_min, 4), round(rx_max, 4)],
            "ry": [round(ry_min, 4), round(ry_max, 4)],
            "rz": [round(floor_z, 4), round(floor_z + eff_room_h, 4)],
            "size_m": [round(rx_max - rx_min, 3), round(ry_max - ry_min, 3), round(eff_room_h, 3)],
        },
        "ws_xy": [round(v, 4) for v in ws_xy],
        "keepout_xy": [round(v, 4) for v in keepout_xy],
        "requested_clearance_m": clearance_m,
        "achieved_min_chebyshev_clearance_m": round(min_clearance, 4) if compiled_furn_aabbs else None,
        "hero_wall_dir_xy": [round(float(hero_dir_xy[0]), 4), round(float(hero_dir_xy[1]), 4)],
        "hidden_shell_geoms": hidden_shells,
        "unhidden_included_shells": unhidden_included_shells,
        "shell_hide_complete": bool((not hide_existing_shell) or (len(unhidden_included_shells) == 0)),
        "rebased_relative_assets": rebased_assets,
        "rangefinder_sensors_detected": rangefinders,
        "orbit_params": {
            "lookat": [round(float(x), 4) for x in orbit_lookat],
            "distance": round(float(orbit_dist), 4),
            "main_az_deg": round(float(orbit_main_az), 3),
            "elev_deg": round(float(orbit_elev), 3),
        },
        "used_pbr_textures": sorted(set(used_pbr)),
        "assets_dir": str(assets_dir),
        "rf_geom_count": rf_geom_count,
        "bad_rf_geoms": bad_rf_geoms,
        "owned_manifest_counts": {k: len(v) for k, v in owned_manifest.items() if isinstance(v, list)},
        "nominal_bound_overshoots": nominal_bound_overshoots,
        "pairwise_furniture_overlaps": pairwise_furniture_overlaps,
        "added_lights": added_lights,
        "headlight_floor": headlight_floor,
        "muted_ceiling_lights": muted_ceiling_lights,
        "high_shadow_lights_above_ceiling": high_shadow_lights_above_ceiling,
        "stat_extent_m": round(float(m_new.stat.extent), 4),
        "map_znear": round(float(m_new.vis.map.znear), 9),
        "near_clip_m": round(float(m_new.vis.map.znear) * float(m_new.stat.extent), 5),
        "placed_count": len(ctx.placed_log),
        "skipped_count": len(ctx.skipped_log),
        "placed_items": ctx.placed_log,
        "skipped_items": ctx.skipped_log,
        "sightline_audit": sightline_audit,
        "dof_invariant": (int(m.nbody) == int(m_new.nbody) and int(m.nq) == int(m_new.nq) and int(m.nv) == int(m_new.nv) and int(m.nu) == int(m_new.nu)),
        "elapsed_s": round(time.monotonic() - t0, 3),
    }


# ---------------------------------------------------------------------------
# Verification & Multi-View Comparison Rendering
# ---------------------------------------------------------------------------

def verify_zero_physics_delta(
    orig_xml: str | Path,
    furnished_xml: str | Path,
    ctrl_npz: str | Path | None = None,
    settle_seconds: float = 2.0,
    keyframe: str = "stand",
) -> dict[str, Any]:
    """Replay settle + optional full ctrl.npz and assert bit-exact zero physics divergence."""
    t0 = time.monotonic()
    m1 = mj.MjModel.from_xml_path(str(orig_xml))
    m2 = mj.MjModel.from_xml_path(str(furnished_xml))
    d1 = mj.MjData(m1)
    d2 = mj.MjData(m2)
    assert m1.nq == m2.nq and m1.nv == m2.nv and m1.nu == m2.nu, "Model dimensions diverged"

    k1 = mj.mj_name2id(m1, mj.mjtObj.mjOBJ_KEY, keyframe)
    k2 = mj.mj_name2id(m2, mj.mjtObj.mjOBJ_KEY, keyframe)
    if k1 >= 0:
        mj.mj_resetDataKeyframe(m1, d1, k1)
    if k2 >= 0:
        mj.mj_resetDataKeyframe(m2, d2, k2)
    mj.mj_forward(m1, d1)
    mj.mj_forward(m2, d2)

    dt = float(m1.opt.timestep)
    settle_steps = int(round(settle_seconds / dt))
    ctrl_seq: np.ndarray | None = None
    ctrl_steps = 0
    ctrl_sha = None
    if ctrl_npz is not None:
        cp = Path(ctrl_npz)
        if not cp.is_file():
            raise FileNotFoundError(f"ctrl_npz not found: {cp}")
        npz = np.load(str(cp))
        ctrl_seq = np.asarray(npz["ctrl"], dtype=np.float64)
        if ctrl_seq.ndim != 2 or len(ctrl_seq) == 0 or ctrl_seq.shape[1] != m1.nu:
            raise ValueError(f"ctrl shape {ctrl_seq.shape} incompatible with nu={m1.nu} (or empty)")
        if not np.all(np.isfinite(ctrl_seq)):
            raise ValueError("ctrl_npz contains non-finite values")
        ctrl_steps = len(ctrl_seq)
        ctrl_sha = _sha256_file(cp)

    max_dq = 0.0
    max_dv = 0.0
    max_dsens = 0.0
    pen1 = 0.0
    pen2 = 0.0
    ncon_mismatch = 0
    non_finite_detected = False
    warning_mismatch_steps = 0

    def _cmp_state() -> None:
        nonlocal max_dq, max_dv, max_dsens, pen1, pen2, ncon_mismatch, non_finite_detected, warning_mismatch_steps
        if m1.nq > 0:
            if not (np.all(np.isfinite(d1.qpos)) and np.all(np.isfinite(d2.qpos))):
                non_finite_detected = True
            else:
                dq = float(np.max(np.abs(d1.qpos - d2.qpos)))
                if not math.isfinite(dq):
                    non_finite_detected = True
                elif dq > max_dq:
                    max_dq = dq
        if m1.nv > 0:
            if not (np.all(np.isfinite(d1.qvel)) and np.all(np.isfinite(d2.qvel))):
                non_finite_detected = True
            else:
                dv = float(np.max(np.abs(d1.qvel - d2.qvel)))
                if not math.isfinite(dv):
                    non_finite_detected = True
                elif dv > max_dv:
                    max_dv = dv
        if m1.nsensordata > 0:
            if not (np.all(np.isfinite(d1.sensordata)) and np.all(np.isfinite(d2.sensordata))):
                non_finite_detected = True
            else:
                ds = float(np.max(np.abs(d1.sensordata - d2.sensordata)))
                if not math.isfinite(ds):
                    non_finite_detected = True
                elif ds > max_dsens:
                    max_dsens = ds
        if d1.ncon != d2.ncon:
            ncon_mismatch += 1
        for ci in range(d1.ncon):
            dist = float(d1.contact[ci].dist)
            if not math.isfinite(dist):
                non_finite_detected = True
            elif -dist > pen1:
                pen1 = -dist
        for ci in range(d2.ncon):
            dist = float(d2.contact[ci].dist)
            if not math.isfinite(dist):
                non_finite_detected = True
            elif -dist > pen2:
                pen2 = -dist
        if any(int(d1.warning[wi].number) != int(d2.warning[wi].number) for wi in range(len(d1.warning))):
            warning_mismatch_steps += 1

    def _step_and_cmp() -> None:
        mj.mj_step(m1, d1)
        mj.mj_step(m2, d2)
        _cmp_state()

    _cmp_state()

    if ctrl_seq is not None:
        for i in range(ctrl_steps):
            u = ctrl_seq[i]
            d1.ctrl[:] = u
            d2.ctrl[:] = u
            _step_and_cmp()
        last_u = ctrl_seq[-1]
        for _ in range(settle_steps):
            d1.ctrl[:] = last_u
            d2.ctrl[:] = last_u
            _step_and_cmp()
    else:
        for _ in range(settle_steps):
            _step_and_cmp()

    return {
        "dt": dt,
        "ctrl_npz": str(ctrl_npz) if ctrl_npz else None,
        "ctrl_sha256": ctrl_sha,
        "action_steps": ctrl_steps,
        "settle_steps": settle_steps,
        "total_steps": ctrl_steps + settle_steps,
        "max_abs_dqpos": max_dq,
        "max_abs_dqvel": max_dv,
        "max_abs_dsensordata": max_dsens,
        "ncon_mismatch_steps": ncon_mismatch,
        "warning_mismatch_steps": warning_mismatch_steps,
        "non_finite_detected": non_finite_detected,
        "orig_max_penetration_mm": pen1 * 1000.0,
        "furn_max_penetration_mm": pen2 * 1000.0,
        "penetration_bit_exact": bool((not non_finite_detected) and pen1 == pen2),
        "bit_exact_pass": bool(
            (not non_finite_detected)
            and max_dq == 0.0
            and max_dv == 0.0
            and max_dsens == 0.0
            and pen1 == pen2
            and ncon_mismatch == 0
            and warning_mismatch_steps == 0
        ),
        "elapsed_s": round(time.monotonic() - t0, 3),
    }


def _render_views(
    xml_path: Path,
    keyframe: str,
    width: int,
    height: int,
    orbit_deg: float,
    orbit_params: dict[str, Any] | None = None,
) -> list[tuple[str, np.ndarray]]:
    m = mj.MjModel.from_xml_path(str(xml_path))
    d = mj.MjData(m)
    kid = mj.mj_name2id(m, mj.mjtObj.mjOBJ_KEY, keyframe)
    if kid >= 0:
        mj.mj_resetDataKeyframe(m, d, kid)
    mj.mj_forward(m, d)
    w = min(width, int(m.vis.global_.offwidth))
    h = min(height, int(m.vis.global_.offheight))
    cam_entries = [(i, mj.mj_id2name(m, mj.mjtObj.mjOBJ_CAMERA, i) or f"cam_{i}") for i in range(m.ncam)]
    name_to_id = {nm: cid for cid, nm in cam_entries}
    main_id = name_to_id.get("main_cam", cam_entries[0][0] if cam_entries else None)
    main_label = dict(cam_entries)[main_id] if main_id is not None else None
    action_id = None
    action_label = None
    for cand in ("action_cam", "side_cam", "overview_cam", "oblique_cam"):
        if cand in name_to_id:
            action_id = name_to_id[cand]
            action_label = cand
            break
    if orbit_params is not None:
        lookat = np.asarray(orbit_params["lookat"], dtype=np.float64)
        dist = float(orbit_params["distance"])
        main_az = float(orbit_params["main_az_deg"])
        elev = float(orbit_params["elev_deg"])
    else:
        lookat, dist, main_az, elev = _compute_orbit_params(m, d)

    out: list[tuple[str, np.ndarray]] = []
    with mj.Renderer(m, height=h, width=w) as r:
        if action_id is not None and action_label is not None:
            r.update_scene(d, camera=action_id)
            out.append((f"action ({action_label})", r.render().copy()))
        if main_id is not None and main_label is not None:
            r.update_scene(d, camera=main_id)
            out.append((f"main ({main_label})", r.render().copy()))
        for da in (-orbit_deg, orbit_deg):
            cam = mj.MjvCamera()
            cam.type = mj.mjtCamera.mjCAMERA_FREE
            cam.lookat[:] = lookat
            cam.distance = dist
            cam.azimuth = main_az + da
            cam.elevation = elev
            r.update_scene(d, camera=cam)
            out.append((f"orbit {da:+.0f} deg", r.render().copy()))
    return out


def render_comparison_sheet(
    orig_xml: str | Path,
    furnished_xml: str | Path,
    out_image: str | Path,
    keyframe: str = "stand",
    width: int = 640,
    height: int = 480,
    orbit_deg: float = 45.0,
    title: str = "",
    orbit_params: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Render 2-row comparison grid: Top = BEFORE, Bottom = AFTER across action/main/orbit views."""
    before = _render_views(Path(orig_xml), keyframe, width, height, orbit_deg, orbit_params=orbit_params)
    after = _render_views(Path(furnished_xml), keyframe, width, height, orbit_deg, orbit_params=orbit_params)
    n = min(len(before), len(after))
    assert n > 0, "No cameras rendered"
    tw, th = width, height
    banner_h = 38 if title else 0
    pad = 8
    label_h = 26
    canvas_w = pad + n * (tw + pad)
    canvas_h = banner_h + pad + 2 * (th + label_h + pad)
    canvas = Image.new("RGB", (canvas_w, canvas_h), (24, 26, 30))
    dr = ImageDraw.Draw(canvas)
    if title:
        dr.rectangle([0, 0, canvas_w, banner_h], fill=(34, 38, 46))
        dr.text((14, 12), title, fill=(242, 244, 248))

    for row_idx, (tag, views, tag_col) in enumerate((("BEFORE", before, (235, 118, 96)), ("AFTER", after, (98, 214, 146)))):
        ry = banner_h + pad + row_idx * (th + label_h + pad)
        for ci in range(n):
            rx = pad + ci * (tw + pad)
            vname, arr = views[ci]
            im = Image.fromarray(arr)
            if im.size != (tw, th):
                im = im.resize((tw, th), Image.Resampling.LANCZOS)
            dr.rectangle([rx, ry, rx + tw, ry + label_h], fill=(40, 44, 52))
            dr.text((rx + 8, ry + 7), f"[{tag}] {vname}", fill=tag_col)
            canvas.paste(im, (rx, ry + label_h))

    out_path = Path(out_image)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path, quality=91, optimize=True)
    return {"path": str(out_path), "size_px": [canvas_w, canvas_h], "bytes": out_path.stat().st_size}


def _self_test() -> int:
    """Offline smoke test across all 6 archetypes: builds, compiles, and verifies bit-exact zero delta."""
    print(f"Running room_furnisher self-test across {len(ARCHETYPES)} archetypes...")
    base_xml = """<mujoco model="self_test">
  <compiler angle="radian"/>
  <option timestep="0.002" integrator="implicitfast"/>
  <worldbody>
    <light name="k" pos="0 -0.5 2.4" dir="0 0.2 -1" diffuse="0.5 0.5 0.5" ambient="0.3 0.3 0.3"/>
    <geom name="floor" type="plane" size="3 3 0.1" rgba="0.3 0.3 0.3 1"/>
    <geom name="back_wall" type="box" pos="0 0.5 1.2" size="3 0.02 1.2" rgba="0.5 0.5 0.5 1"/>
    <geom name="tabletop" type="box" pos="0 0 0.72" size="0.4 0.3 0.02" rgba="0.7 0.65 0.6 1"/>
    <body name="cube" pos="0 0 0.80"><freejoint/><geom name="cube_g" type="box" size="0.04 0.04 0.04" rgba="0.9 0.2 0.2 1"/></body>
    <camera name="main_cam" pos="0 -0.7 1.3" xyaxes="1 0 0 0 0.6 0.8" fovy="55"/>
    <camera name="side_cam" pos="1.3 -1.2 1.4" xyaxes="0.7 0.7 0 -0.3 0.3 0.9" fovy="48"/>
  </worldbody>
</mujoco>"""
    # Verify all wall frames are proper right-handed rotations (det=+1)
    test_walls = _build_walls(-2.5, 2.5, -2.5, 2.5, 0.0, 2.8, np.array([0.0, 1.0]))
    for role, wspec in test_walls.items():
        det_f = float(np.linalg.det(wspec.frame_rot()))
        det_p = float(np.linalg.det(_fix_panel_rot(wspec)))
        assert abs(det_f - 1.0) < 1e-9, f"{role} frame_rot det={det_f}"
        assert abs(det_p - 1.0) < 1e-9, f"{role} panel_rot det={det_p}"
    # Also verify settotalmass + boundmass immunity and idempotent re-run
    st_xml = base_xml.replace('<compiler angle="radian"/>', '<compiler angle="radian" settotalmass="2.5" boundmass="0.01"/>')
    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        st_src = td_p / "st.xml"
        st_src.write_text(st_xml, encoding="utf-8")
        st_dst = td_p / "st_furn.xml"
        furnish_room(st_src, st_dst, archetype="office", use_vlm=False)
        st_ver = verify_zero_physics_delta(st_src, st_dst, settle_seconds=0.5)
        assert st_ver["bit_exact_pass"], f"settotalmass/boundmass drift: {st_ver}"
        src = td_p / "base.xml"
        src.write_text(base_xml, encoding="utf-8")
        for arch in ARCHETYPES:
            out_dir = td_p / arch
            dst = out_dir / "scene.xml"
            rep = furnish_room(src, dst, archetype=arch, use_vlm=False)
            ver = verify_zero_physics_delta(src, dst, settle_seconds=1.0)
            ok_sight = all(len(v["blocked_by"]) == 0 and len(v.get("too_close_by", [])) == 0 and v["inside_room"] for v in rep["sightline_audit"].values())
            print(
                f"  [{arch:20s}] geoms={rep['rf_geom_count']:4d} placed={rep['placed_count']:2d} "
                f"skip={rep['skipped_count']:2d} clr={rep['achieved_min_chebyshev_clearance_m']}m "
                f"over={len(rep['nominal_bound_overshoots'])} pair={len(rep['pairwise_furniture_overlaps'])} "
                f"bad_rf={len(rep['bad_rf_geoms'])} sight_ok={ok_sight} bit_exact={ver['bit_exact_pass']}"
            )
            assert rep["bad_rf_geoms"] == [], f"Bad rf geoms in {arch}: {rep['bad_rf_geoms']}"
            assert rep["nominal_bound_overshoots"] == [], f"Overshoots in {arch}: {rep['nominal_bound_overshoots']}"
            assert rep["pairwise_furniture_overlaps"] == [], f"Pairwise overlaps in {arch}: {rep['pairwise_furniture_overlaps']}"
            assert rep["shell_hide_complete"], f"Unhidden shells in {arch}: {rep['unhidden_included_shells']}"
            assert ok_sight, f"Sightline issue in {arch}: {rep['sightline_audit']}"
            assert ver["bit_exact_pass"], f"Physics delta in {arch}: {ver}"

        # Regression 1: Unowned rf_* body/material/collidable geom are preserved (no manifest -> zero deletions)
        own_xml = base_xml.replace(
            "<worldbody>",
            "<asset><material name=\"rf_custom_user\" rgba=\"0.2 0.8 0.2 1\"/></asset>\n  <worldbody>\n"
            "    <body name=\"rf_room_root\" pos=\"0 0 0\"><geom name=\"rf_keep_collider\" type=\"box\" pos=\"0 0 0.78\" size=\"0.01 0.01 0.01\" contype=\"1\" conaffinity=\"1\" group=\"0\" material=\"rf_custom_user\"/></body>",
        )
        own_src = td_p / "own.xml"
        own_src.write_text(own_xml, encoding="utf-8")
        own_dst = td_p / "own_furn.xml"
        own_rep = furnish_room(own_src, own_dst, archetype="office", use_vlm=False)
        own_tree = _parse_xml_with_comments(own_dst).getroot()
        assert own_tree.find("./worldbody/body[@name='rf_room_root']") is not None
        assert own_tree.find(".//geom[@name='rf_keep_collider']") is not None
        assert own_tree.find("./asset/material[@name='rf_custom_user']") is not None
        assert own_rep["bad_rf_geoms"] == []
        # Idempotent re-run strips only manifest-owned nodes and keeps unowned nodes intact
        own_dst2 = td_p / "own_furn2.xml"
        own_rep2 = furnish_room(own_dst, own_dst2, archetype="office", use_vlm=False)
        assert own_rep2["rf_geom_count"] == own_rep["rf_geom_count"]
        assert _parse_xml_with_comments(own_dst2).getroot().find("./worldbody/body[@name='rf_room_root']") is not None
        assert verify_zero_physics_delta(own_src, own_dst2, settle_seconds=0.2)["bit_exact_pass"]

        # Regression 2: Direct name collision with unowned material raises ValueError instead of overwriting
        conf_xml = base_xml.replace("<worldbody>", "<asset><material name=\"rf_mat_floor\" rgba=\"1 0 0 1\"/></asset>\n  <worldbody>")
        conf_src = td_p / "conf.xml"
        conf_src.write_text(conf_xml, encoding="utf-8")
        try:
            furnish_room(conf_src, td_p / "conf_out.xml", archetype="office", use_vlm=False)
            raise AssertionError("Expected ValueError on unowned rf_mat_floor collision")
        except ValueError as exc:
            assert "rf_mat_floor" in str(exc)

        # Regression 3: Root-level <include> + unnamed floor records anonymous shell in unhidden_included_shells
        inc_extra = td_p / "extra.xml"
        inc_extra.write_text("<mujoco><worldbody><body name=\"extra_b\" pos=\"0 0 0.75\"/></worldbody></mujoco>", encoding="utf-8")
        inc_xml = base_xml.replace('<geom name="floor" type="plane" size="3 3 0.1" rgba="0.3 0.3 0.3 1"/>', '<geom type="plane" size="3 3 0.1" rgba="0.3 0.3 0.3 1"/>').replace("<worldbody>", '<include file="extra.xml"/>\n  <worldbody>')
        inc_src = td_p / "inc.xml"
        inc_src.write_text(inc_xml, encoding="utf-8")
        inc_rep = furnish_room(inc_src, td_p / "inc_out" / "scene.xml", archetype="office", use_vlm=False)
        assert not inc_rep["shell_hide_complete"]
        assert any("unnamed_shell" in s for s in inc_rep["unhidden_included_shells"]), inc_rep["unhidden_included_shells"]

        # Regression 4: URL authority validation rejects userinfo bypass and non-TLS
        prev_k = os.environ.get("TEST_RF_KEY")
        os.environ["TEST_RF_KEY"] = "dummy-not-sent"
        try:
            _, st_u = _try_vlm_archetype(np.zeros((16, 16, 3), dtype=np.uint8), vlm_api_url="http://localhost:80@external.invalid/v1", vlm_api_key_env="TEST_RF_KEY")
            _, st_h = _try_vlm_archetype(np.zeros((16, 16, 3), dtype=np.uint8), vlm_api_url="http://external.invalid/v1", vlm_api_key_env="TEST_RF_KEY")
            assert st_u == "http_api_rejected_userinfo", st_u
            assert st_h == "http_api_rejected_non_tls", st_h
        finally:
            if prev_k is None:
                os.environ.pop("TEST_RF_KEY", None)
            else:
                os.environ["TEST_RF_KEY"] = prev_k

        # Regression 5: NaN injection during replay cannot pass verify_zero_physics_delta
        orig_step = mj.mj_step
        call_n = {"k": 0}
        def _nan_step(mod: mj.MjModel, dat: mj.MjData) -> None:
            orig_step(mod, dat)
            call_n["k"] += 1
            if call_n["k"] == 6 and mod.nq > 0:
                dat.qpos[0] = float("nan")
        mj.mj_step = _nan_step  # type: ignore[assignment]
        try:
            nan_ver = verify_zero_physics_delta(src, td_p / "office" / "scene.xml", settle_seconds=0.05)
            assert nan_ver["non_finite_detected"] and (not nan_ver["bit_exact_pass"]), nan_ver
        finally:
            mj.mj_step = orig_step  # type: ignore[assignment]
        # Regression 6: Preserved unowned rf_* relative asset is rebased across directories (missing & differing SHA-256)
        reb_src_dir = td_p / "reb_src"
        reb_dst_dir = td_p / "reb_dst"
        reb_src_dir.mkdir(parents=True, exist_ok=True)
        reb_dst_dir.mkdir(parents=True, exist_ok=True)
        src_tex = reb_src_dir / "user_tex.png"
        Image.new("RGB", (8, 8), (20, 120, 200)).save(src_tex)
        Image.new("RGB", (8, 8), (200, 20, 20)).save(reb_dst_dir / "user_tex.png")
        reb_xml = base_xml.replace(
            "<worldbody>",
            "<asset><texture name=\"rf_user_tex\" type=\"2d\" file=\"user_tex.png\"/></asset>\n  <worldbody>",
        )
        reb_src = reb_src_dir / "scene.xml"
        reb_src.write_text(reb_xml, encoding="utf-8")
        reb_dst = reb_dst_dir / "scene_furn.xml"
        reb_rep = furnish_room(reb_src, reb_dst, archetype="office", use_vlm=False)
        assert reb_rep["rebased_relative_assets"] == 1, reb_rep["rebased_relative_assets"]
        reb_tex_el = _parse_xml_with_comments(reb_dst).getroot().find("./asset/texture[@name='rf_user_tex']")
        assert reb_tex_el is not None and reb_tex_el.get("file") == str(src_tex.resolve())
        reb_dst_miss = td_p / "reb_dst_miss" / "scene_furn.xml"
        reb_dst_miss.parent.mkdir(parents=True, exist_ok=True)
        reb_rep_m = furnish_room(reb_src, reb_dst_miss, archetype="office", use_vlm=False)
        assert reb_rep_m["rebased_relative_assets"] == 1, reb_rep_m["rebased_relative_assets"]
        reb_tex_m = _parse_xml_with_comments(reb_dst_miss).getroot().find("./asset/texture[@name='rf_user_tex']")
        assert reb_tex_m is not None and reb_tex_m.get("file") == str(src_tex.resolve())
        # Regression 7: znear guard keeps actual near clip plane (znear * stat.extent) <= 0.045 m
        m_z = mj.MjModel.from_xml_path(str(td_p / "office" / "scene.xml"))
        assert float(m_z.vis.map.znear) * float(m_z.stat.extent) <= 0.045 + 1e-6, (
            float(m_z.vis.map.znear), float(m_z.stat.extent)
        )
        print("REGRESSION_TESTS_OK: manifest_preserve idempotent conflict_reject include_unnamed_shell url_guard nan_reject rebase_unowned_rf znear_guard")
    print("SELF-TEST PASSED.")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Procedural photorealistic 3D room furnisher for MuJoCo scenes.")
    ap.add_argument("--scene_xml", type=Path, help="Input frozen MuJoCo scene XML")
    ap.add_argument("--out_xml", type=Path, help="Output furnished MuJoCo scene XML (must differ from scene_xml)")
    ap.add_argument("--archetype", default="auto", choices=("auto",) + ARCHETYPES, help="Room archetype or 'auto'")
    ap.add_argument("--frame", type=Path, default=None, help="Optional first-frame RGB image for VLM/tone inference")
    ap.add_argument("--video", type=Path, default=None, help="Optional input video for first-frame extraction")
    ap.add_argument("--pbr_dir", action="append", default=[], help="Directory of CC0 PBR diffuse textures (repeatable)")
    ap.add_argument("--clearance", type=float, default=0.65, help="Minimum horizontal clearance around workspace AABB (m)")
    ap.add_argument("--min_room_w", type=float, default=5.6, help="Minimum room width (m)")
    ap.add_argument("--min_room_d", type=float, default=5.0, help="Minimum room depth (m)")
    ap.add_argument("--room_h", type=float, default=2.85, help="Room ceiling height (m)")
    ap.add_argument("--seed", type=int, default=42, help="Deterministic layout/texture seed")
    ap.add_argument("--keyframe", default="stand", help="Keyframe name used for workspace bounds / replay / render")
    ap.add_argument("--no_vlm", action="store_true", help="Disable VLM call and force offline inference")
    ap.add_argument("--vlm_socket", type=Path, default=None, help="Optional intent23/uplink22 Unix socket path")
    ap.add_argument("--vlm_token_fd", type=int, default=None, help="Optional open file descriptor holding relay bearer token")
    ap.add_argument("--keep_existing_shell", action="store_true", help="Keep original floor/wall geoms visible")
    ap.add_argument("--report_json", type=Path, default=None, help="Optional path to save JSON report")
    ap.add_argument("--verify_ctrl", type=Path, default=None, help="Optional ctrl.npz for full bit-exact replay verification")
    ap.add_argument("--verify_settle_s", type=float, default=2.0, help="Post-action/static settle window in seconds")
    ap.add_argument("--verify_only_settle", action="store_true", help="Run zero-delta settle verification without ctrl.npz")
    ap.add_argument("--compare_out", type=Path, default=None, help="Optional path for BEFORE/AFTER comparison JPEG")
    ap.add_argument("--compare_width", type=int, default=640)
    ap.add_argument("--compare_height", type=int, default=480)
    ap.add_argument("--self_test", action="store_true", help="Run offline smoke test across all 6 archetypes")
    args = ap.parse_args(argv)

    if args.self_test:
        return _self_test()
    if not args.scene_xml or not args.out_xml:
        ap.error("--scene_xml and --out_xml are required unless --self_test is set")

    rep = furnish_room(
        scene_xml=args.scene_xml,
        out_xml=args.out_xml,
        archetype=args.archetype,
        frame_path=args.frame,
        video_path=args.video,
        pbr_dirs=args.pbr_dir,
        clearance_m=args.clearance,
        min_room_w=args.min_room_w,
        min_room_d=args.min_room_d,
        room_h=args.room_h,
        seed=args.seed,
        hide_existing_shell=not args.keep_existing_shell,
        use_vlm=not args.no_vlm,
        vlm_socket=args.vlm_socket,
        vlm_token_fd=args.vlm_token_fd,
        keyframe=args.keyframe,
    )
    if args.verify_ctrl is not None or args.verify_only_settle:
        rep["physics_verify"] = verify_zero_physics_delta(
            args.scene_xml,
            args.out_xml,
            ctrl_npz=args.verify_ctrl,
            settle_seconds=args.verify_settle_s,
            keyframe=args.keyframe,
        )
    if args.compare_out is not None:
        arch = rep["archetype_inference"]["archetype"]
        sz = rep["room_bounds"]["size_m"]
        title = f"archetype={arch} | room={sz[0]}x{sz[1]}x{sz[2]}m | placed={rep['placed_count']} | rf_geoms={rep['rf_geom_count']}"
        rep["comparison_sheet"] = render_comparison_sheet(
            args.scene_xml,
            args.out_xml,
            args.compare_out,
            keyframe=args.keyframe,
            width=args.compare_width,
            height=args.compare_height,
            title=title,
            orbit_params=rep.get("orbit_params"),
        )
    if args.report_json is not None:
        args.report_json.parent.mkdir(parents=True, exist_ok=True)
        args.report_json.write_text(json.dumps(rep, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    else:
        print(json.dumps({k: v for k, v in rep.items() if k not in ("placed_items", "skipped_items")}, indent=2, ensure_ascii=False))
    sight_ok = all(
        len(v["blocked_by"]) == 0
        and len(v.get("frustum_blocked_by", [])) == 0
        and len(v.get("too_close_by", [])) == 0
        and v["inside_room"]
        for v in rep["sightline_audit"].values()
    )
    clr = rep.get("achieved_min_chebyshev_clearance_m")
    clr_ok = (clr is None) or (float(clr) >= float(args.clearance) - 1e-4)
    phys_ok = True if "physics_verify" not in rep else bool(rep["physics_verify"]["bit_exact_pass"])
    bounds_ok = (len(rep.get("nominal_bound_overshoots", [])) == 0) and (len(rep.get("pairwise_furniture_overlaps", [])) == 0)
    shell_ok = bool(rep.get("shell_hide_complete", True))
    all_ok = (len(rep["bad_rf_geoms"]) == 0) and bool(rep["dof_invariant"]) and sight_ok and clr_ok and phys_ok and bounds_ok and shell_ok
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
