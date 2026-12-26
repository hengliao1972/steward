"""Pre-freeze general PBR lighting, segmented surface albedo, and bounded camera refiner.

Runs STRICTLY BEFORE scene freezing (never during control). Every candidate refinement
is verified fail-closed by a 3-layer hard physics lock (v2.5):
  1. Canonical Physics XML Fingerprint (SHA-256 over normalized `<compiler>`, `<option>`,
     `<size>`, `<default>` physics items, `<asset>` meshes/hfields/skins, all `<body>`
     mass/inertia/pose, `<joint>`, `<freejoint>`, `<actuator>`, `<tendon>`, `<contact>`,
     `<equality>`, `<sensor>`, `<keyframe>`, `<flexcomp>`/`<deformable>`, `<include>`,
     and all collision/geometry physics attributes).
  2. Compiled MuJoCo `MjModel` core physics array zero-drift verification (`opt.*`,
     `body_mass`, `body_inertia`, `geom_friction`, `geom_solref`, `geom_solimp`,
     `geom_contype`, `geom_conaffinity`, `geom_size`, `geom_pos`, `dof_damping`,
     `actuator_*`, `pair_*`, `eq_*`, `key_qpos`, `flex_*`, etc.).
  3. Strict pure-visual XML whitelist audit: visual channel may ONLY edit `<material>`,
     `<texture>`, `<light>`, `<headlight>`, bounded `<camera>`, and pure-visual `<geom>`
     (`contype == 0 and conaffinity == 0`); collision geoms and all physics parameters
     are strictly immutable (`physics_unchanged=True` enforced unconditionally).
  4. Independent full-quality reload & official 256x192 CIE Lab / SSIM / Edge F1 gate
     plus 2.0s gravity-settling reload check (penetration <= 5.0 mm, finite state),
     with automatic rollback to exact original XML on any failure.

Zero dataset priors, zero per-video hardcoding, zero image-plane background pasting.
All accepted visual edits live strictly inside `refined_candidate.xml` (no new external
texture PNG files written to source asset directories).
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
import re
import sys
import tempfile
import warnings
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

os.environ.setdefault("MUJOCO_GL", "osmesa")
os.environ.setdefault("PYOPENGL_PLATFORM", "osmesa")

import cv2
import mujoco as mj
import numpy as np
from scipy.optimize import minimize

# Official visual-evaluation metric geometry (matches evaluation1217/release21/score.py)
_EVAL_W = 256
_EVAL_H = 192

# Strict camera micro-alignment bounds
MAX_CAM_FOVY_DEG = 3.0
MAX_CAM_POS_M = 0.02
MAX_CAM_ROT_DEG = 1.5

# Strict pure-visual XML attribute whitelists
_LIGHT_VISUAL_ATTRS = frozenset({"diffuse", "ambient", "specular"})
_LIGHT_STANDALONE_VISUAL_ATTRS = frozenset({
    "diffuse", "ambient", "specular", "active", "castshadow", "attenuation",
    "cutoff", "exponent", "pos", "dir", "mode", "type", "bulbradius",
    "intensity", "range", "texture",
})
_HEADLIGHT_VISUAL_ATTRS = frozenset({"ambient", "diffuse", "specular", "active"})
_MATERIAL_VISUAL_ATTRS = frozenset({"rgba", "specular", "shininess", "reflectance"})
_MATERIAL_STANDALONE_VISUAL_ATTRS = frozenset({
    "rgba", "specular", "shininess", "reflectance", "emission",
    "metallic", "roughness", "texture", "texrepeat", "texuniform",
})
_GEOM_VISUAL_ATTRS = frozenset({"rgba"})
_GEOM_STANDALONE_VISUAL_ATTRS = frozenset({"rgba", "material"})
_SKYBOX_VISUAL_ATTRS = frozenset({"rgb1", "rgb2"})
_TEXTURE_STANDALONE_VISUAL_ATTRS = frozenset({
    "type", "builtin", "mark", "rgb1", "rgb2", "markrgb", "random",
    "width", "height", "file", "gridsize", "gridlayout",
    "fileright", "fileleft", "fileup", "filedown", "filefront", "fileback",
    "hflip", "vflip", "nchannel", "colorspace",
})
_CAMERA_VISUAL_ATTRS = frozenset({"fovy", "pos", "xyaxes"})
_CAMERA_ORIENT_ATTRS = frozenset({"quat", "euler", "axisangle", "xyaxes", "zaxis"})
_SIBLING_ASSET_EXTS = frozenset({".png", ".jpg", ".jpeg", ".stl", ".obj", ".msh", ".xml"})

# Canonical Physics XML Fingerprint classification sets
_GEOM_NON_PHYSICS_ATTRS = frozenset({"rgba", "material"})
_SITE_NON_PHYSICS_ATTRS = frozenset({"rgba", "material"})
_FLEXCOMP_NON_PHYSICS_ATTRS = frozenset({"rgba", "material"})
_DEFAULT_VISUAL_ONLY_TAGS = frozenset({"material", "light", "camera"})
_ASSET_VISUAL_ONLY_TAGS = frozenset({"texture", "material"})
_WORLDBODY_VISUAL_ONLY_TAGS = frozenset({"light", "camera"})
_TOPLEVEL_VISUAL_ONLY_TAGS = frozenset({"visual"})
_NUMERIC_TOKEN_RE = re.compile(r"^[+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?$")
_NON_NUMERIC_STRING_ATTRS = frozenset({
    "name", "file", "class", "childclass", "mesh", "hfield", "skin", "material",
    "texture", "joint", "joint1", "joint2", "body", "body1", "body2",
    "geom", "geom1", "geom2", "site", "sidesite", "tendon", "target",
    "plugin", "instance", "content_type", "meshdir", "assetdir", "texturedir",
    "model", "objname", "refname",
})

# Compiled MuJoCo MjModel zero-drift physics lock specifications
_MJMODEL_PHYSICS_SCALARS = (
    "nq", "nv", "nu", "na", "nbody", "njnt", "ngeom", "nsite", "ncam",
    "nmesh", "nskin", "nflex", "nhfield", "npair", "nexclude", "neq",
    "ntendon", "nwrap", "nsensor", "nkey", "ntree",
)
_MJMODEL_REQUIRED_OPT_FIELDS = (
    "timestep", "gravity", "density", "viscosity", "impratio",
    "o_margin", "o_solref", "o_solimp", "o_friction",
    "integrator", "cone", "jacobian", "solver",
    "iterations", "ls_iterations", "noslip_iterations",
    "tolerance", "disableflags", "enableflags",
)
_MJMODEL_REQUIRED_ARRAY_FIELDS = (
    "body_mass", "body_inertia", "body_pos", "body_quat",
    "geom_type", "geom_contype", "geom_conaffinity", "geom_condim",
    "geom_size", "geom_pos", "geom_quat",
    "geom_friction", "geom_solref", "geom_solimp",
    "dof_damping", "dof_armature", "jnt_range", "key_qpos",
)
_MJMODEL_PHYSICS_ARRAY_PREFIXES = (
    "body_", "jnt_", "dof_", "geom_", "actuator_", "pair_", "exclude_",
    "eq_", "tendon_", "wrap_", "sensor_", "key_", "site_", "mesh_",
    "hfield_", "skin_",
)
_MJMODEL_PHYSICS_EXTRA_ARRAYS = ("qpos0", "qpos_spring")
_MJMODEL_DYNAMIC_EXCLUDE_FIELDS = frozenset({
    # Pure-visual geom fields (locked separately for all collision geoms in check #5)
    "geom_rgba", "geom_matid",
    # Material-table indices that shift if visual materials are inserted (resolved names checked separately)
    "site_matid", "tendon_matid", "skin_matid",
    # String-table path offsets shared with <texture file="..."> entries (actual mesh/hfield/skin payloads are hashed)
    "mesh_pathadr", "hfield_pathadr", "skin_pathadr",
})
_MJMODEL_FLEX_VISUAL_ONLY_FIELDS = frozenset({
    "flex_rgba", "flex_matid", "flex_texcoord", "flex_texcoordadr",
    "flex_elemtexcoord", "flex_flatskin",
})


def _atomic_write_bytes(path: Path, data: bytes) -> None:
    """Atomically write bytes via a fresh unique sibling temp file + os.replace (never follows symlinks)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.is_symlink():
        path.unlink()
    fd, tmp_name = tempfile.mkstemp(dir=str(path.parent), prefix=f".{path.name}.", suffix=".tmp")
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
            fh.flush()
        os.replace(tmp_path, path)
    except Exception:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise
def _fmt_vec(vals: np.ndarray | list[float] | tuple[float, ...], ndigits: int = 5) -> str:
    fmt = f"{{:.{ndigits}f}}"
    return " ".join(fmt.format(float(v)) for v in vals)


def _select_main_camera_name(m: mj.MjModel) -> str | None:
    cam_names = [mj.mj_id2name(m, mj.mjtObj.mjOBJ_CAMERA, i) for i in range(m.ncam)]
    if "main_cam" in cam_names:
        return "main_cam"
    for name in cam_names:
        if name:
            return name
    return None


def _select_secondary_overview_camera_name(m: mj.MjModel, main_cam: str | None) -> str | None:
    """Select the primary 3rd-person overview/action camera distinct from `main_cam` (if present)."""
    cam_names = [mj.mj_id2name(m, mj.mjtObj.mjOBJ_CAMERA, i) for i in range(m.ncam)]
    for cand in ("action_cam", "side_cam", "overview_cam", "oblique_cam", "front_cam", "top_oblique_cam"):
        if cand in cam_names and cand != main_cam:
            return cand
    return None


def _decode_first_frame_bgr(path: Path) -> np.ndarray:
    """Decode frame 0 from an image or video path (with AV1/HEVC PyAV fallback when OpenCV fails)."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"Reference image/video not found: {p}")
    if p.suffix.lower() in (".png", ".jpg", ".jpeg", ".bmp", ".webp", ".tif", ".tiff"):
        img = cv2.imread(str(p), cv2.IMREAD_COLOR)
        if img is not None and img.size > 0:
            return img
        raise RuntimeError(f"Cannot decode image from {p}")
    cap = cv2.VideoCapture(str(p))
    try:
        ok, frame = cap.read()
    finally:
        cap.release()
    if ok and frame is not None and frame.size > 0:
        return frame
    # Fallback for AV1/HEVC streams without OpenCV hardware codec support
    try:
        import imageio.v3 as iio  # type: ignore
        for plugin in ("pyav", None):
            try:
                rgb = iio.imread(str(p), index=0, plugin=plugin) if plugin else iio.imread(str(p), index=0)
                if rgb is not None and getattr(rgb, "ndim", 0) == 3 and rgb.shape[2] >= 3:
                    return cv2.cvtColor(np.ascontiguousarray(rgb[:, :, :3], dtype=np.uint8), cv2.COLOR_RGB2BGR)
            except Exception:
                continue
    except ImportError:
        pass
    raise RuntimeError(f"Cannot decode frame 0 from {p}")


def _is_accent_colored_light(rgb: np.ndarray) -> bool:
    """Identify strongly saturated decorative/indicator lights (e.g. blue LEDs) to preserve untouched."""
    pk = float(np.max(rgb))
    mn = float(np.min(rgb))
    return bool(pk > 0.05 and ((pk - mn) / max(pk, 1e-6)) > 0.35)


def _is_narrow_spot_light(m: mj.MjModel, li: int) -> bool:
    """True if light `li` is a narrow spotlight (cutoff < 65 deg) illuminating only a local cone."""
    return bool(
        int(m.light_type[li]) == int(mj.mjtLightType.mjLIGHT_SPOT)
        and float(m.light_cutoff[li]) < 65.0
    )


def _validate_bgr_uint8(ref_bgr: np.ndarray) -> np.ndarray:
    """Validate that `ref_bgr` is a finite 3/4-channel 8-bit [0, 255] BGR/BGRA image array (all channels checked)."""
    arr = np.asarray(ref_bgr)
    if arr.dtype == np.bool_ or not (np.issubdtype(arr.dtype, np.integer) or np.issubdtype(arr.dtype, np.floating)):
        raise ValueError(f"Reference BGR frame must be a numeric array, got dtype={arr.dtype}")
    if arr.ndim != 3 or arr.shape[2] not in (3, 4) or arr.shape[0] < 4 or arr.shape[1] < 4:
        raise ValueError(f"Invalid reference BGR frame shape: {arr.shape}")
    if arr.dtype == np.uint8:
        return np.ascontiguousarray(arr[:, :, :3], dtype=np.uint8)
    if np.issubdtype(arr.dtype, np.integer):
        mn = int(arr.min())
        mx = int(arr.max())
        if mn < 0 or mx > 255:
            raise ValueError(f"Reference BGR/BGRA integer values out of [0, 255] range: [{mn}, {mx}]")
        return np.ascontiguousarray(arr[:, :, :3], dtype=np.uint8)
    if not bool(np.all(np.isfinite(arr))):
        raise ValueError("Reference BGR/BGRA frame contains non-finite (NaN/Inf) values")
    mn_f = float(arr.min())
    mx_f = float(arr.max())
    if mn_f < 0.0 or mx_f > 255.0:
        raise ValueError(f"Reference BGR/BGRA float values out of [0, 255] range: [{mn_f}, {mx_f}]")
    return np.ascontiguousarray(np.rint(arr[:, :, :3]), dtype=np.uint8)


def estimate_reference_exposure_profile(ref_bgr: np.ndarray | None) -> dict[str, Any]:
    """Estimate monotonic target luminance and subtle neutral color-temperature tint from a reference frame.

    100% general, zero hardcoding; falls back to a balanced indoor daylight default when `ref_bgr is None`.
    Expects a finite 8-bit `[0, 255]` 3/4-channel BGR image array (rejects NaN/Inf, out-of-range, or non-numeric inputs).
    """
    if ref_bgr is None:
        return {
            "has_reference": False,
            "ref_L_mean": None,
            "ref_L_median": None,
            "ref_L_p90": None,
            "ref_gray_std": 0.0,
            "target_L_main": 55.0,
            "target_L_action": 48.0,
            "tint_rgb": [1.0, 1.0, 1.0],
        }
    bgr = _validate_bgr_uint8(ref_bgr)
    h, w = bgr.shape[:2]
    scale = min(1.0, 320.0 / float(max(h, w, 1)))
    if scale < 1.0:
        bgr_s = cv2.resize(bgr, (max(4, int(round(w * scale))), max(4, int(round(h * scale)))), interpolation=cv2.INTER_AREA)
    else:
        bgr_s = bgr
    rgb01 = cv2.cvtColor(bgr_s, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    lab = cv2.cvtColor(rgb01, cv2.COLOR_RGB2LAB)
    l_ch = lab[:, :, 0]
    a_ch = lab[:, :, 1]
    b_ch = lab[:, :, 2]
    l_mean = float(l_ch.mean())
    l_med = float(np.median(l_ch))
    l_p90 = float(np.percentile(l_ch, 90))
    gray_std = float(cv2.cvtColor(bgr_s, cv2.COLOR_BGR2GRAY).astype(np.float32).std())

    # Strictly monotonic target luminance in [26, 76] for main_cam, balanced room target for action_cam
    # Match L_mean directly to ref_L_mean (never blend ref_L_median into L_mean target, which overshoots bimodal scenes)
    target_l_main = float(np.clip(l_mean, 26.0, 76.0))
    target_l_action = float(np.clip(0.68 * target_l_main + 10.0, 32.0, 54.0))

    # Subtle neutral-pixel color-temperature estimate: zero-mean proportional scaling guarantees
    # BOTH unit mean (mean == 1.0) AND every channel strictly within [0.93, 1.07].
    chroma = np.hypot(a_ch, b_ch)
    mid_mask = (l_ch >= 22.0) & (l_ch <= 88.0) & (chroma <= 18.0)
    if int(mid_mask.sum()) < max(20, int(0.05 * l_ch.size)):
        mid_mask = (l_ch >= 14.0) & (l_ch <= 92.0)
    pix = rgb01[mid_mask] if int(mid_mask.sum()) >= 10 else rgb01.reshape(-1, 3)
    rgb_med = np.median(pix, axis=0).astype(np.float64)
    mu = float(rgb_med.mean())
    if math.isfinite(mu) and mu > 0.03:
        raw_ratio = rgb_med / mu
        delta = 0.45 * (raw_ratio - 1.0)
        max_dev = float(np.max(np.abs(delta)))
        if max_dev > 0.07:
            delta = delta * (0.07 / max_dev)
        tint = np.clip(1.0 + delta, 0.93, 1.07)
    else:
        tint = np.ones(3, dtype=np.float64)

    # Exact unit-mean 4-decimal quantization (sum == 3.0000, every channel in [0.93, 1.07])
    scaled_t = np.clip(tint, 0.93, 1.07) * 10000.0
    q_t = np.clip(np.rint(scaled_t).astype(int), 9300, 10700)
    diff_q = 30000 - int(q_t.sum())
    if diff_q != 0:
        step = 1 if diff_q > 0 else -1
        order = np.argsort(-(scaled_t - q_t) if diff_q > 0 else (scaled_t - q_t))
        for _ in range(abs(diff_q)):
            for ci in order:
                if 9300 <= int(q_t[ci]) + step <= 10700:
                    q_t[ci] += step
                    break
    tint_out = [round(int(v) / 10000.0, 4) for v in q_t]

    return {
        "has_reference": True,
        "ref_L_mean": round(l_mean, 3),
        "ref_L_median": round(l_med, 3),
        "ref_L_p90": round(l_p90, 3),
        "ref_gray_std": round(gray_std, 3),
        "target_L_main": round(target_l_main, 3),
        "target_L_action": round(target_l_action, 3),
        "tint_rgb": tint_out,
    }


def _reset_to_keyframe(m: mj.MjModel, d: mj.MjData, keyframe: str) -> None:
    kid = mj.mj_name2id(m, mj.mjtObj.mjOBJ_KEY, keyframe)
    if kid >= 0:
        mj.mj_resetDataKeyframe(m, d, kid)
    else:
        mj.mj_resetData(m, d)
    mj.mj_forward(m, d)


def _matched_render_size(real_bgr: np.ndarray, max_dim: int = 640) -> tuple[int, int]:
    rh, rw = real_bgr.shape[:2]
    scale = min(1.0, float(max_dim) / float(max(rw, rh, 1)))
    w = max(64, int(round(rw * scale)) // 2 * 2)
    h = max(64, int(round(rh * scale)) // 2 * 2)
    return w, h


def _ensure_offscreen(m: mj.MjModel, width: int, height: int) -> None:
    m.vis.global_.offwidth = max(int(m.vis.global_.offwidth), int(width))
    m.vis.global_.offheight = max(int(m.vis.global_.offheight), int(height))


def render_main(scene_xml: Path, keyframe: str = "stand", width: int = 640, height: int = 480) -> np.ndarray:
    """Render the scene's primary camera to a BGR uint8 image (full model quality)."""
    m = mj.MjModel.from_xml_path(str(scene_xml))
    d = mj.MjData(m)
    _reset_to_keyframe(m, d, keyframe)
    _ensure_offscreen(m, width, height)
    cam = _select_main_camera_name(m)
    with mj.Renderer(m, height=height, width=width) as r:
        if cam is not None:
            r.update_scene(d, camera=cam)
        else:
            r.update_scene(d)
        rgb = r.render().copy()
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


def _compute_official_metrics_raw(real_bgr: np.ndarray, sim_bgr: np.ndarray) -> dict[str, Any]:
    """Exact unrounded official metric formula from evaluation1217/release21/score.py."""
    a = cv2.resize(real_bgr, (_EVAL_W, _EVAL_H), interpolation=cv2.INTER_AREA)
    b = cv2.resize(sim_bgr, (_EVAL_W, _EVAL_H), interpolation=cv2.INTER_AREA)

    lab_r = cv2.cvtColor(a.astype(np.float32) / 255.0, cv2.COLOR_BGR2LAB)
    lab_s = cv2.cvtColor(b.astype(np.float32) / 255.0, cv2.COLOR_BGR2LAB)
    diff_lab = lab_r - lab_s
    delta_e = float(np.linalg.norm(diff_lab, axis=2).mean())
    lum_diff = float(diff_lab[:, :, 0].mean())
    da_diff = float(diff_lab[:, :, 1].mean())
    db_diff = float(diff_lab[:, :, 2].mean())

    gray_r = cv2.cvtColor(a, cv2.COLOR_BGR2GRAY)
    gray_s = cv2.cvtColor(b, cv2.COLOR_BGR2GRAY)
    edge_r = cv2.Canny(gray_r, 50, 120) > 0
    edge_s = cv2.Canny(gray_s, 50, 120) > 0
    dist_r = cv2.distanceTransform((~edge_r).astype(np.uint8), cv2.DIST_L2, 5)
    dist_s = cv2.distanceTransform((~edge_s).astype(np.uint8), cv2.DIST_L2, 5)
    precision = float(np.mean(dist_r[edge_s] <= 3.0)) if edge_s.any() else 0.0
    recall = float(np.mean(dist_s[edge_r] <= 3.0)) if edge_r.any() else 0.0
    edge_f1 = 2.0 * precision * recall / max(precision + recall, 1e-10)

    u = gray_r.astype(np.float64)
    v = gray_s.astype(np.float64)
    mu = cv2.GaussianBlur(u, (11, 11), 1.5)
    mv = cv2.GaussianBlur(v, (11, 11), 1.5)
    su = cv2.GaussianBlur(u * u, (11, 11), 1.5) - mu * mu
    sv = cv2.GaussianBlur(v * v, (11, 11), 1.5) - mv * mv
    suv = cv2.GaussianBlur(u * v, (11, 11), 1.5) - mu * mv
    c1, c2 = (0.01 * 255.0) ** 2, (0.03 * 255.0) ** 2
    ssim_map = ((2.0 * mu * mv + c1) * (2.0 * suv + c2)) / ((mu * mu + mv * mv + c1) * (su + sv + c2))
    ssim = float(ssim_map[5:-5, 5:-5].mean())

    marg_r = np.sort(lab_r.reshape(-1, 3), axis=0)
    marg_s = np.sort(lab_s.reshape(-1, 3), axis=0)
    w1 = np.abs(marg_r - marg_s).mean(axis=0, dtype=np.float64)

    rh, rw = real_bgr.shape[:2]
    sh, sw = sim_bgr.shape[:2]
    aspect_change = bool(abs((rw * sh) / max(float(sw * rh), 1e-9) - 1.0) > 0.02)

    return {
        "ssim": ssim,
        "edge_f1": edge_f1,
        "edge_precision": precision,
        "edge_recall": recall,
        "delta_e": delta_e,
        "lum_diff": lum_diff,
        "da_diff": da_diff,
        "db_diff": db_diff,
        "tone_distance": float(w1[0]),
        "chromatic_distance": float(w1[1:].mean()),
        "aspect_change": aspect_change,
    }


def _round_metrics(raw: dict[str, Any]) -> dict[str, Any]:
    return {
        "ssim": round(float(raw["ssim"]), 4),
        "edge_f1": round(float(raw["edge_f1"]), 4),
        "edge_precision": round(float(raw["edge_precision"]), 4),
        "edge_recall": round(float(raw["edge_recall"]), 4),
        "delta_e": round(float(raw["delta_e"]), 2),
        "lab_dist": round(float(raw["delta_e"]), 3),
        "lum_diff": round(float(raw["lum_diff"]), 3),
        "da_diff": round(float(raw["da_diff"]), 3),
        "db_diff": round(float(raw["db_diff"]), 3),
        "tone_distance": round(float(raw["tone_distance"]), 3),
        "chromatic_distance": round(float(raw["chromatic_distance"]), 3),
        "aspect_change": bool(raw["aspect_change"]),
    }


def measure_visual_gap(real_bgr: np.ndarray, sim_bgr: np.ndarray) -> dict[str, Any]:
    """Compute official CIE Lab delta_e, SSIM, and Edge F1 (plus Wasserstein tone/chroma)."""
    return _round_metrics(_compute_official_metrics_raw(real_bgr, sim_bgr))


def synthesize_seamless_patch_texture(real_bgr: np.ndarray, out_png: Path, patch_size: int = 96) -> Path:
    """Extract lowest-gradient clean material patch from lower-mid region and mirror-tile seamlessly."""
    h, w = real_bgr.shape[:2]
    gray = cv2.cvtColor(real_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    grad = np.hypot(gx, gy)

    best_score = 1e18
    best_patch = None
    step = max(16, patch_size // 3)
    y0_min, y0_max = int(h * 0.45), max(int(h * 0.45) + 1, h - patch_size - 8)
    x0_min, x0_max = int(w * 0.10), max(int(w * 0.10) + 1, w - patch_size - int(w * 0.10))
    for y in range(y0_min, y0_max, step):
        for x in range(x0_min, x0_max, step):
            g_mean = float(grad[y:y + patch_size, x:x + patch_size].mean())
            if g_mean < best_score:
                best_score = g_mean
                best_patch = real_bgr[y:y + patch_size, x:x + patch_size]
    if best_patch is None:
        best_patch = real_bgr[h // 2:h // 2 + patch_size, w // 2:w // 2 + patch_size]

    top = np.hstack([best_patch, cv2.flip(best_patch, 1)])
    tile = np.vstack([top, cv2.flip(top, 0)])
    tile = cv2.resize(tile, (256, 256), interpolation=cv2.INTER_AREA)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_png), tile)
    return out_png


def apply_lighting_and_rolling_physics(
    scene_xml: Path,
    out_xml: Path,
    lum_scale: float = 1.0,
    rgb_tint: tuple[float, float, float] = (1.0, 1.0, 1.0),
    enable_rolling_friction: bool = False,
) -> None:
    """Legacy helper: refine global lighting/tint only (physics edits strictly prohibited in v2.5)."""
    if enable_rolling_friction:
        raise ValueError(
            "enable_rolling_friction=True is prohibited in visual_refiner (v2.5 hard physics lock); "
            "physics/contact/solver parameters must never be mutated in the visual refinement channel."
        )
    scene_xml = Path(scene_xml)
    out_xml = Path(out_xml)
    same_target = out_xml.resolve(strict=False) == scene_xml.resolve(strict=True)
    orig_bytes = scene_xml.read_bytes()
    fp_orig = compute_canonical_physics_fingerprint(scene_xml)
    orig_inc_hashes = snapshot_include_hashes(scene_xml)
    m_orig = mj.MjModel.from_xml_path(str(scene_xml))
    tree = ET.parse(scene_xml)
    root = tree.getroot()

    for light in root.findall(".//light"):
        for attr in ("diffuse", "ambient"):
            val = light.get(attr)
            if not val:
                continue
            parts = [float(x) for x in val.split()]
            if len(parts) == 3:
                scaled = [
                    float(np.clip(parts[i] * lum_scale * rgb_tint[i], 0.0, 0.98)) if parts[i] > 1e-4 else 0.0
                    for i in range(3)
                ]
                light.set(attr, " ".join(f"{v:.4f}" for v in scaled))

    xml_bytes = ET.tostring(root, encoding="utf-8")
    had_existing_out = out_xml.is_file()
    prev_out_bytes = out_xml.read_bytes() if (had_existing_out and not same_target) else None
    _atomic_write_bytes(out_xml, xml_bytes)
    tmp_orig: Path | None = None
    try:
        if same_target:
            fd, tname = tempfile.mkstemp(dir=str(scene_xml.parent), prefix=".orig_lock_", suffix=".xml")
            os.close(fd)
            tmp_orig = Path(tname)
            tmp_orig.write_bytes(orig_bytes)
            ref_xml = tmp_orig
        else:
            ref_xml = scene_xml
        lock = verify_physics_lock(
            ref_xml,
            out_xml,
            strict_refiner_whitelist=False,
            m_orig=m_orig,
            fp_orig=fp_orig,
            orig_include_hashes=orig_inc_hashes,
        )
        if not lock["passed"]:
            raise RuntimeError(
                f"Physics lock failed in apply_lighting_and_rolling_physics: {lock['errors']}"
            )
    except Exception:
        if same_target:
            _atomic_write_bytes(out_xml, orig_bytes)
        elif prev_out_bytes is not None:
            _atomic_write_bytes(out_xml, prev_out_bytes)
        else:
            out_xml.unlink(missing_ok=True)
        raise
    finally:
        if tmp_orig is not None:
            tmp_orig.unlink(missing_ok=True)


def _apply_rolling_friction_to_root(root: ET.Element) -> None:
    """Removed in v2.5: rolling friction / solver edits are strictly forbidden in visual_refiner."""
    raise RuntimeError(
        "_apply_rolling_friction_to_root is disabled by the v2.5 hard physics lock; "
        "solver/contact/friction mutations are forbidden in visual_refiner."
    )


def idle_gravity_check(scene_xml: Path, keyframe: str = "stand", seconds: float = 2.0) -> dict[str, Any]:
    """Verify independent reload + 2.0s gravity stability (penetration <= 5.0 mm, finite state)."""
    m = mj.MjModel.from_xml_path(str(scene_xml))
    d = mj.MjData(m)
    _reset_to_keyframe(m, d, keyframe)
    steps = int(round(seconds / float(m.opt.timestep)))
    max_pen = 0.0
    for _ in range(steps):
        mj.mj_step(m, d)
        if not (np.all(np.isfinite(d.qpos)) and np.all(np.isfinite(d.qvel))):
            return {"ok": False, "reason": "nan"}
        for ci in range(d.ncon):
            dist = float(d.contact[ci].dist)
            if dist < -max_pen:
                max_pen = -dist
    return {"ok": bool(max_pen * 1000.0 <= 5.0), "max_penetration_mm": round(max_pen * 1000.0, 3)}


def _safe_symlink(src: Path, dst: Path) -> None:
    src_r = src.resolve()
    if os.path.lexists(dst):
        if dst.is_symlink():
            if dst.resolve(strict=False) == src_r and dst.exists():
                return
            dst.unlink()
        else:
            if dst.resolve() == src_r:
                return
            raise FileExistsError(
                f"Refusing to stage over non-symlink destination {dst} (expected {src_r}); "
                "use a clean out_dir to avoid shadowing scene assets or includes."
            )
    if dst.parent.resolve() == src_r.parent and dst.name == src_r.name:
        return
    dst.symlink_to(src_r)


def _collect_referenced_top_entries(scene_xml_lex: Path) -> tuple[list[str], list[str]]:
    """Return `(top_subdirs, top_files)` directly under `scene_xml_lex.parent` referenced by XML dependencies."""
    root_lex = Path(os.path.abspath(str(scene_xml_lex)))
    src_lex_dir = root_lex.parent
    src_res_dir = src_lex_dir.resolve(strict=False)
    root_res = root_lex.resolve(strict=False)
    found_dirs: list[str] = []
    seen_dirs: set[str] = set()
    found_files: list[str] = []
    seen_files: set[str] = set()
    visited_xmls: set[tuple[Path, Path]] = set()
    visited_models: set[tuple[Path, Path]] = set()
    _asset_attrs = ("file", "fileright", "fileleft", "fileup", "filedown", "filefront", "fileback")

    def _mj_basename(p_str: str) -> str:
        idx = max(p_str.rfind("/"), p_str.rfind("\\"))
        return p_str[idx + 1:] if idx >= 0 else p_str

    def _record_entry(cand_lex: Path) -> None:
        cand_abs = Path(os.path.abspath(str(cand_lex)))
        for base in dict.fromkeys([src_lex_dir, src_res_dir]):
            try:
                rel = cand_abs.relative_to(base)
            except ValueError:
                continue
            if not rel.parts:
                continue
            top = rel.parts[0]
            if not top or top in (".", ".."):
                continue
            top_p = src_lex_dir / top
            if len(rel.parts) >= 2:
                if top not in seen_dirs and top_p.is_dir():
                    seen_dirs.add(top)
                    found_dirs.append(top)
            elif top_p.is_dir():
                if top not in seen_dirs:
                    seen_dirs.add(top)
                    found_dirs.append(top)
            elif top_p.is_file():
                try:
                    if top_p.resolve(strict=False) == root_res:
                        continue
                except OSError:
                    pass
                if top not in seen_files:
                    seen_files.add(top)
                    found_files.append(top)

    def _walk_model(model_lex: Path) -> None:
        m_lex = Path(os.path.abspath(str(model_lex)))
        m_res = m_lex.resolve(strict=False)
        if not m_res.is_file():
            return
        m_key = (m_lex.parent, m_res)
        if m_key in visited_models:
            return
        visited_models.add(m_key)
        _record_entry(m_lex)

        unit_xmls: list[tuple[Path, Path]] = []

        def _walk_inc(cur_lex: Path) -> None:
            c_lex = Path(os.path.abspath(str(cur_lex)))
            c_res = c_lex.resolve(strict=False)
            if not c_res.is_file():
                return
            x_key = (c_lex.parent, c_res)
            if x_key in visited_xmls:
                return
            visited_xmls.add(x_key)
            unit_xmls.append((c_lex, c_res))
            _record_entry(c_lex)
            try:
                xr = ET.parse(c_res).getroot()
            except Exception:
                return
            for inc_el in xr.iter("include"):
                inc_raw = inc_el.get("file")
                if not inc_raw:
                    continue
                inc_lex, inc_res = _resolve_include_pair(c_lex.parent, inc_raw)
                if inc_res.is_file():
                    _walk_inc(inc_lex)

        _walk_inc(m_lex)

        comp_dirs: list[Path] = []
        unit_strippath = False
        parsed: list[tuple[Path, ET.Element]] = []
        for xf_lex, xf_res in unit_xmls:
            try:
                xr = ET.parse(xf_res).getroot()
            except Exception:
                continue
            parsed.append((xf_lex, xr))
            for xc in xr.findall(".//compiler"):
                if (xc.get("strippath") or "").strip().lower() == "true":
                    unit_strippath = True
                for dk in ("assetdir", "meshdir", "texturedir"):
                    dv_raw = xc.get(dk)
                    if not dv_raw:
                        continue
                    dv_cands = [dv_raw]
                    if dv_raw.strip() and dv_raw.strip() != dv_raw:
                        dv_cands.append(dv_raw.strip())
                    if "\\" in dv_raw and dv_raw.replace("\\", "/") not in dv_cands:
                        dv_cands.append(dv_raw.replace("\\", "/"))
                    for dv in dv_cands:
                        for bd in dict.fromkeys([m_lex.parent, xf_lex.parent]):
                            dp = Path(os.path.abspath(str(Path(dv) if Path(dv).is_absolute() else (bd / dv))))
                            if dp.is_dir():
                                _record_entry(dp)
                                if dp not in comp_dirs:
                                    comp_dirs.append(dp)

        nested_models: list[Path] = []
        for xf_lex, xr in parsed:
            bases = list(dict.fromkeys([*comp_dirs, m_lex.parent, xf_lex.parent]))
            for el in xr.iter():
                tag = el.tag if isinstance(el.tag, str) else ""
                if not tag or tag == "include":
                    continue
                for ak in _asset_attrs:
                    raw = el.get(ak)
                    if not raw:
                        continue
                    rn_cands = [raw]
                    if raw.strip() and raw.strip() != raw:
                        rn_cands.append(raw.strip())
                    for r0 in list(rn_cands):
                        if "\\" in r0:
                            sl = r0.replace("\\", "/")
                            if sl and sl not in rn_cands:
                                rn_cands.append(sl)
                    if unit_strippath:
                        for r0 in list(rn_cands):
                            bn = _mj_basename(r0)
                            if bn and bn not in rn_cands:
                                rn_cands.append(bn)
                    for rn in rn_cands:
                        for bd in bases:
                            fp = Path(os.path.abspath(str(Path(rn) if Path(rn).is_absolute() else (bd / rn))))
                            if fp.exists():
                                _record_entry(fp)
                                if tag == "model" and fp.is_file():
                                    nested_models.append(fp)

        for nm in nested_models:
            _walk_model(nm)

    _walk_model(root_lex)
    return found_dirs, found_files


def _stage_out_dir_links(scene_xml: Path, out_dir: Path, reserved_names: set[str]) -> None:
    """Symlink assets/, menagerie/, referenced dependency subdirs, and sibling assets/includes into out_dir."""
    scene_lex = Path(os.path.abspath(str(scene_xml)))
    src_dir = scene_lex.parent
    src_dir_r = src_dir.resolve()
    dst_dir = out_dir.resolve()
    if src_dir_r == dst_dir:
        return
    scene_r = scene_lex.resolve(strict=False)
    ref_dirs, ref_files = _collect_referenced_top_entries(scene_lex)
    subdirs_to_stage = list(dict.fromkeys(["assets", "menagerie", "textures", "meshes", *ref_dirs]))
    for sub in subdirs_to_stage:
        if sub in reserved_names:
            continue
        cand = src_dir / sub
        if cand.is_dir():
            cand_r = cand.resolve()
            if cand_r != dst_dir and cand_r not in dst_dir.parents:
                _safe_symlink(cand, out_dir / sub)
    ref_file_set = set(ref_files)
    staged_subdirs = set(subdirs_to_stage)
    for sib in src_dir.iterdir():
        if sib.name in reserved_names or sib.name in staged_subdirs:
            continue
        try:
            if sib.resolve(strict=False) == scene_r:
                continue
        except OSError:
            pass
        if sib.is_dir() and sib.name.startswith("_room_furnish_"):
            sib_r = sib.resolve()
            if sib_r != dst_dir and sib_r not in dst_dir.parents:
                _safe_symlink(sib, out_dir / sib.name)
        elif sib.is_file() and (sib.suffix.lower() in _SIBLING_ASSET_EXTS or sib.name in ref_file_set):
            _safe_symlink(sib, out_dir / sib.name)


def _classify_non_static_bodies(m: mj.MjModel) -> tuple[set[int], set[int]]:
    """Identify articulated robot bodies and free-joint movable object bodies purely from kinematics."""
    children: dict[int, list[int]] = {bi: [] for bi in range(m.nbody)}
    for bi in range(1, m.nbody):
        children[int(m.body_parentid[bi])].append(bi)

    def _subtree(root_b: int) -> set[int]:
        out: set[int] = set()
        stack = [root_b]
        while stack:
            cur = stack.pop()
            if cur in out:
                continue
            out.add(cur)
            stack.extend(children.get(cur, ()))
        return out

    actuated_jnts: set[int] = set()
    for ai in range(m.nu):
        trntype = int(m.actuator_trntype[ai])
        if trntype in (int(mj.mjtTrn.mjTRN_JOINT), int(mj.mjtTrn.mjTRN_JOINTINPARENT)):
            jid = int(m.actuator_trnid[ai, 0])
            if 0 <= jid < m.njnt:
                actuated_jnts.add(jid)

    articulated_roots: set[int] = set()
    mount_ancestors: set[int] = set()
    free_roots: set[int] = set()
    for ji in range(m.njnt):
        jtype = int(m.jnt_type[ji])
        bi = int(m.jnt_bodyid[ji])
        if bi <= 0:
            continue
        if jtype == int(mj.mjtJoint.mjJNT_FREE):
            free_roots.add(bi)
        elif jtype in (int(mj.mjtJoint.mjJNT_HINGE), int(mj.mjtJoint.mjJNT_SLIDE), int(mj.mjtJoint.mjJNT_BALL)):
            articulated_roots.add(bi)
            if ji in actuated_jnts:
                # Add fixed mount link(s) individually without sweeping unrelated sibling furniture
                parent = int(m.body_parentid[bi])
                if parent > 0:
                    mount_ancestors.add(parent)

    robot_bodies: set[int] = set(mount_ancestors)
    for rb in articulated_roots:
        robot_bodies.update(_subtree(rb))
    # Promote any free-joint ancestor of an articulated body (e.g., humanoid pelvis)
    for fb in list(free_roots):
        if _subtree(fb) & robot_bodies:
            robot_bodies.update(_subtree(fb))

    free_bodies: set[int] = set()
    for fb in free_roots:
        if fb not in robot_bodies:
            free_bodies.update(_subtree(fb))

    return robot_bodies, free_bodies


def _index_xml_elements(root: ET.Element) -> dict[str, Any]:
    """Map unique-named lights, materials, geoms, cameras, and skybox textures directly in `root`."""
    has_include = root.find(".//include") is not None

    def _unique_by_name(elems: list[ET.Element]) -> dict[str, ET.Element]:
        counts: dict[str, int] = {}
        for el in elems:
            nm = el.get("name")
            if nm:
                counts[nm] = counts.get(nm, 0) + 1
        return {el.get("name", ""): el for el in elems if el.get("name") and counts.get(el.get("name", ""), 0) == 1}

    # Skip default-block dummy elements (and replicated lights whose compiled multiplicity > 1)
    default_elems = {el for d in root.findall(".//default") for el in d.iter()}
    replicate_elems = {el for rep in root.findall(".//replicate") for el in rep.iter()}
    lights = [el for el in root.findall(".//light") if el not in default_elems and el not in replicate_elems]
    mats = [el for el in root.findall(".//material") if el not in default_elems]
    geoms = [el for el in root.findall(".//geom") if el not in default_elems]
    cams = [el for el in root.findall(".//camera") if el not in default_elems]
    skyboxes = [
        el for el in root.findall(".//texture")
        if el not in default_elems
        and el.get("type") == "skybox"
        and el.get("builtin") in ("gradient", "flat")
    ]
    return {
        "has_include": has_include,
        "lights_list": lights,
        "lights": _unique_by_name(lights),
        "materials": _unique_by_name(mats),
        "geoms": _unique_by_name(geoms),
        "cameras": _unique_by_name(cams),
        "skybox": skyboxes[-1] if skyboxes else None,
    }


def _euler_xyz_to_mat(pitch_deg: float, yaw_deg: float, roll_deg: float) -> np.ndarray:
    rx = math.radians(pitch_deg)
    ry = math.radians(yaw_deg)
    rz = math.radians(roll_deg)
    cx, sx = math.cos(rx), math.sin(rx)
    cy, sy = math.cos(ry), math.sin(ry)
    cz, sz = math.cos(rz), math.sin(rz)
    mx = np.array([[1.0, 0.0, 0.0], [0.0, cx, -sx], [0.0, sx, cx]], dtype=np.float64)
    my = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]], dtype=np.float64)
    mz = np.array([[cz, -sz, 0.0], [sz, cz, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    return mz @ my @ mx


def _clamp_camera_delta(vec: np.ndarray) -> np.ndarray:
    """Enforce strict L2 and per-axis bounds on [dfovy, dx, dy, dz, dpitch, dyaw, droll]."""
    out = np.asarray(vec, dtype=np.float64).copy()
    out[0] = float(np.clip(out[0], -MAX_CAM_FOVY_DEG, MAX_CAM_FOVY_DEG))
    t = out[1:4]
    tn = float(np.linalg.norm(t))
    if tn > MAX_CAM_POS_M:
        out[1:4] = t * (MAX_CAM_POS_M / tn)
    r = out[4:7]
    rn = float(np.linalg.norm(r))
    if rn > MAX_CAM_ROT_DEG:
        out[4:7] = r * (MAX_CAM_ROT_DEG / rn)
    return out


def _apply_cam_delta_to_model(
    m: mj.MjModel,
    cid: int,
    orig_pos: np.ndarray,
    orig_R: np.ndarray,
    orig_fovy: float,
    delta: np.ndarray,
) -> tuple[float, np.ndarray, np.ndarray]:
    d_clamped = _clamp_camera_delta(delta)
    dfovy, dx, dy, dz, dpitch, dyaw, droll = d_clamped
    r_delta = _euler_xyz_to_mat(dpitch, dyaw, droll)
    tr = float(np.clip((np.trace(r_delta) - 1.0) * 0.5, -1.0, 1.0))
    angle_deg = math.degrees(math.acos(tr))
    if angle_deg > MAX_CAM_ROT_DEG and angle_deg > 1e-9:
        scale_r = MAX_CAM_ROT_DEG / angle_deg
        r_delta = _euler_xyz_to_mat(dpitch * scale_r, dyaw * scale_r, droll * scale_r)
    if 15.0 <= orig_fovy <= 120.0:
        new_fovy = float(np.clip(orig_fovy + dfovy, max(15.0, orig_fovy - MAX_CAM_FOVY_DEG), min(120.0, orig_fovy + MAX_CAM_FOVY_DEG)))
    else:
        new_fovy = float(orig_fovy)
    t_cam = np.array([dx, dy, dz], dtype=np.float64)
    new_pos = orig_pos + orig_R @ t_cam
    new_R = orig_R @ r_delta
    new_quat = np.zeros(4, dtype=np.float64)
    mj.mju_mat2Quat(new_quat, new_R.reshape(-1))
    m.cam_fovy[cid] = new_fovy
    m.cam_pos[cid] = new_pos
    m.cam_quat[cid] = new_quat
    return new_fovy, new_pos, new_R


def _optimize_camera_pose(
    scene_xml: Path,
    keyframe: str,
    cam_name: str,
    real_bgr: np.ndarray,
    opt_w: int,
    opt_h: int,
    robot_bodies: set[int],
    cam_el: ET.Element | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Stage A: depth-reprojection surrogate + real-MuJoCo verification for main_cam micro-alignment."""
    zero = np.zeros(7, dtype=np.float64)
    if cam_el is not None:
        if any(cam_el.get(a) is not None for a in ("focal", "focalpixel", "principal", "principalpixel", "sensorsize")):
            return zero, {"skipped": True, "reason": "explicit_intrinsic_xml_camera"}
        if cam_el.get("orthographic", "").lower() == "true" or cam_el.get("projection", "").lower() == "orthographic":
            return zero, {"skipped": True, "reason": "orthographic_xml_camera"}
    m = mj.MjModel.from_xml_path(str(scene_xml))
    d = mj.MjData(m)
    _reset_to_keyframe(m, d, keyframe)
    cid = mj.mj_name2id(m, mj.mjtObj.mjOBJ_CAMERA, cam_name)
    if cid < 0:
        return zero, {"skipped": True, "reason": "missing_camera"}
    if hasattr(m, "cam_targetbodyid") and int(m.cam_targetbodyid[cid]) >= 0:
        return zero, {"skipped": True, "reason": "targeted_camera"}
    if hasattr(m, "cam_distortion") and np.any(np.asarray(m.cam_distortion[cid]) != 0):
        return zero, {"skipped": True, "reason": "distorted_camera"}
    if int(m.cam_mode[cid]) != int(mj.mjtCamLight.mjCAMLIGHT_FIXED):
        return zero, {"skipped": True, "reason": "non_fixed_camera_mode"}
    if hasattr(m, "cam_orthographic") and bool(m.cam_orthographic[cid]):
        return zero, {"skipped": True, "reason": "orthographic_camera"}
    if hasattr(m, "cam_projection") and int(m.cam_projection[cid]) != 0:
        return zero, {"skipped": True, "reason": "non_perspective_camera"}
    if hasattr(m, "cam_sensorsize") and np.any(np.asarray(m.cam_sensorsize[cid]) > 0):
        return zero, {"skipped": True, "reason": "explicit_sensorsize_camera"}

    orig_pos = m.cam_pos[cid].copy()
    orig_mat = np.zeros(9, dtype=np.float64)
    mj.mju_quat2Mat(orig_mat, m.cam_quat[cid])
    orig_R = orig_mat.reshape(3, 3).copy()
    orig_fovy = float(m.cam_fovy[cid])

    # Disable shadows/MSAA solely inside the fast camera-search renderer
    m.vis.quality.shadowsize = 0
    m.vis.quality.offsamples = 0
    _ensure_offscreen(m, opt_w, opt_h)

    real_eval = cv2.resize(real_bgr, (_EVAL_W, _EVAL_H), interpolation=cv2.INTER_AREA)
    real_gray = cv2.cvtColor(real_eval, cv2.COLOR_BGR2GRAY)
    real_edge = cv2.Canny(real_gray, 50, 120) > 0
    dist_real = cv2.distanceTransform((~real_edge).astype(np.uint8), cv2.DIST_L2, 5).astype(np.float32)

    with mj.Renderer(m, height=opt_h, width=opt_w) as r:
        def _grab_bgr() -> np.ndarray:
            mj.mj_camlight(m, d)
            r.update_scene(d, camera=cam_name)
            return cv2.cvtColor(r.render().copy(), cv2.COLOR_RGB2BGR)

        sim0 = _grab_bgr()
        met0 = _compute_official_metrics_raw(real_bgr, sim0)

        r.enable_depth_rendering()
        r.update_scene(d, camera=cam_name)
        depth0 = r.render().copy().astype(np.float64)
        r.disable_depth_rendering()

        r.enable_segmentation_rendering()
        r.update_scene(d, camera=cam_name)
        seg0 = r.render().copy()
        r.disable_segmentation_rendering()

        # Build static+object 3D edge point cloud from depth0 (exclude sky & articulated robot)
        sim_gray = cv2.cvtColor(sim0, cv2.COLOR_BGR2GRAY)
        sim_edge = cv2.Canny(sim_gray, 50, 120) > 0
        gids = seg0[:, :, 0]
        is_geom = seg0[:, :, 1] == int(mj.mjtObj.mjOBJ_GEOM)
        valid = is_geom & (gids >= 0) & (depth0 > 0.02) & (depth0 < 25.0)
        if robot_bodies:
            robot_lut = np.zeros(m.ngeom, dtype=bool)
            for gi in range(m.ngeom):
                if int(m.geom_bodyid[gi]) in robot_bodies:
                    robot_lut[gi] = True
            safe_gids = np.clip(gids, 0, max(m.ngeom - 1, 0))
            valid &= ~robot_lut[safe_gids]

        edge_mask = sim_edge & valid
        ys, xs = np.nonzero(edge_mask)
        if len(xs) < 40:
            return zero, {"skipped": True, "reason": "too_few_static_edges", "n_edges": int(len(xs))}

        # Subsample deterministically if dense
        if len(xs) > 2500:
            idx = np.linspace(0, len(xs) - 1, 2500, dtype=int)
            xs, ys = xs[idx], ys[idx]

        cx = (opt_w - 1) * 0.5
        cy = (opt_h - 1) * 0.5
        f0 = (opt_h * 0.5) / math.tan(math.radians(orig_fovy) * 0.5)
        zs = depth0[ys, xs]
        pc_edge = np.stack([(xs - cx) * zs / f0, (cy - ys) * zs / f0, -zs], axis=1)  # (N, 3)

        # Also sample static photometric pixels (zero-mean normalized gray) for SSIM alignment
        vys, vxs = np.nonzero(valid)
        n_samp = min(3000, len(vxs))
        if n_samp > 0:
            sidx = np.linspace(0, len(vxs) - 1, n_samp, dtype=int)
            vxs, vys = vxs[sidx], vys[sidx]
            vzs = depth0[vys, vxs]
            pc_gray = np.stack([(vxs - cx) * vzs / f0, (cy - vys) * vzs / f0, -vzs], axis=1)
            g_sim_s = sim_gray[vys, vxs].astype(np.float32)
            g_sim_n = (g_sim_s - g_sim_s.mean()) / max(float(g_sim_s.std()), 1.0)
        else:
            pc_gray = np.zeros((0, 3), dtype=np.float64)
            g_sim_n = np.zeros((0,), dtype=np.float32)

        real_gray_f = real_gray.astype(np.float32)
        sx_eval = (_EVAL_W - 1.0) / max(opt_w - 1.0, 1.0)
        sy_eval = (_EVAL_H - 1.0) / max(opt_h - 1.0, 1.0)

        def _project_eval(pts: np.ndarray, dv: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
            dc = _clamp_camera_delta(dv)
            fovy = float(np.clip(orig_fovy + dc[0], 15.0, 120.0))
            f = (opt_h * 0.5) / math.tan(math.radians(fovy) * 0.5)
            rmat = _euler_xyz_to_mat(dc[4], dc[5], dc[6])
            q = (pts - dc[1:4]) @ rmat  # R^T @ (p - t)
            depth = -q[:, 2]
            ok = depth > 0.02
            inv_z = np.where(ok, f / np.maximum(depth, 0.02), 0.0)
            u = (cx + q[:, 0] * inv_z) * sx_eval
            v = (cy - q[:, 1] * inv_z) * sy_eval
            inb = ok & (u >= 0.0) & (u <= _EVAL_W - 1.0) & (v >= 0.0) & (v <= _EVAL_H - 1.0)
            return u, v, inb

        # Smooth blurred real edge field for fast bidirectional soft recall proxy
        real_edge_blur = cv2.GaussianBlur(real_edge.astype(np.float32), (9, 9), 2.0)

        def _surrogate(dv: np.ndarray, w_edge: float = 1.0, w_gray: float = 0.35) -> float:
            dc = _clamp_camera_delta(dv)
            u, v, inb = _project_eval(pc_edge, dc)
            if inb.sum() < 20:
                return 1e6
            ui = np.rint(u[inb]).astype(np.int32)
            vi = np.rint(v[inb]).astype(np.int32)
            ds = dist_real[vi, ui]
            soft_prec = float(np.mean(np.exp(-0.5 * (ds / 2.5) ** 2)))
            oob_frac = 1.0 - float(inb.mean())
            edge_cost = (1.0 - soft_prec) + 0.5 * oob_frac

            # Also reward covering distinct real-edge locations
            cov = float(np.mean(np.minimum(ds, 10.0))) / 10.0
            edge_cost += 0.25 * cov

            # Fast soft recall approximation on 64x48 grid
            hit_val = float(real_edge_blur[vi, ui].mean())
            edge_cost -= 0.4 * hit_val

            gray_cost = 0.0
            if w_gray > 0.0 and len(pc_gray) > 0:
                ug, vg, inbg = _project_eval(pc_gray, dc)
                if inbg.sum() > 100:
                    gr = real_gray_f[np.rint(vg[inbg]).astype(np.int32), np.rint(ug[inbg]).astype(np.int32)]
                    gs = g_sim_n[inbg]
                    gr_n = (gr - gr.mean()) / max(float(gr.std()), 1.0)
                    corr = float(np.mean(gr_n * gs))
                    gray_cost = 1.0 - corr

            reg = 0.01 * (
                (dc[0] / MAX_CAM_FOVY_DEG) ** 2
                + float(np.sum((dc[1:4] / MAX_CAM_POS_M) ** 2))
                + float(np.sum((dc[4:7] / MAX_CAM_ROT_DEG) ** 2))
            )
            return w_edge * edge_cost + w_gray * gray_cost + reg

        # Normalize optimization coordinates to [-1, 1]^7
        scales = np.array([
            MAX_CAM_FOVY_DEG,
            MAX_CAM_POS_M, MAX_CAM_POS_M, MAX_CAM_POS_M,
            MAX_CAM_ROT_DEG, MAX_CAM_ROT_DEG, MAX_CAM_ROT_DEG,
        ], dtype=np.float64)
        bounds = [(-1.0, 1.0)] * 7

        def _solve(w_edge: float, w_gray: float) -> np.ndarray:
            res = minimize(
                lambda z: _surrogate(z * scales, w_edge=w_edge, w_gray=w_gray),
                x0=np.zeros(7, dtype=np.float64),
                method="Powell",
                bounds=bounds,
                options={"maxiter": 4, "maxfev": 450, "ftol": 1e-4, "xtol": 5e-3},
            )
            return _clamp_camera_delta(res.x * scales)

        cand_joint = _solve(1.0, 0.35)
        cand_edge = _solve(1.0, 0.05)

        # Deduplicate real MuJoCo verification candidates (at most 4 extra renders)
        candidates = [cand_joint, 0.5 * cand_joint, cand_edge]
        best_delta = zero
        best_score = 0.0
        best_met = met0
        tried: list[dict[str, Any]] = []

        for cand in candidates:
            if np.linalg.norm(cand / scales) < 0.05:
                continue
            _apply_cam_delta_to_model(m, cid, orig_pos, orig_R, orig_fovy, cand)
            sim_c = _grab_bgr()
            met_c = _compute_official_metrics_raw(real_bgr, sim_c)
            d_ef1 = met_c["edge_f1"] - met0["edge_f1"]
            d_ssim = met_c["ssim"] - met0["ssim"]
            d_de = met_c["delta_e"] - met0["delta_e"]
            score = d_ef1 * 100.0 + d_ssim * 100.0 - d_de * 1.5
            tried.append({
                "delta": [round(float(x), 5) for x in cand],
                "d_ssim": round(d_ssim, 4),
                "d_edge_f1": round(d_ef1, 4),
                "d_delta_e": round(d_de, 3),
                "score": round(score, 3),
            })
            if d_ef1 >= -0.002 and d_ssim >= -0.001 and d_de <= 0.35 and score > best_score + 0.25:
                best_score = score
                best_delta = cand
                best_met = met_c

    info = {
        "skipped": False,
        "accepted": bool(best_score > 0.25),
        "n_edges": int(len(pc_edge)),
        "best_delta": [round(float(x), 5) for x in best_delta],
        "best_score": round(float(best_score), 3),
        "fast_d_ssim": round(float(best_met["ssim"] - met0["ssim"]), 4),
        "fast_d_edge_f1": round(float(best_met["edge_f1"] - met0["edge_f1"]), 4),
        "fast_d_delta_e": round(float(best_met["delta_e"] - met0["delta_e"]), 3),
        "candidates_tried": tried,
    }
    return best_delta, info


def _fast_ssim_rgb01(real_gray_f64: np.ndarray, mu_r: np.ndarray, sr: np.ndarray, pred_rgb01: np.ndarray) -> float:
    # BT.601 luma in float64 matching cv2.COLOR_RGB2GRAY and release21/score.py
    rgb64 = pred_rgb01.astype(np.float64)
    v = (0.299 * rgb64[:, :, 0] + 0.587 * rgb64[:, :, 1] + 0.114 * rgb64[:, :, 2]) * 255.0
    mv = cv2.GaussianBlur(v, (11, 11), 1.5)
    sv = cv2.GaussianBlur(v * v, (11, 11), 1.5) - mv * mv
    suv = cv2.GaussianBlur(real_gray_f64 * v, (11, 11), 1.5) - mu_r * mv
    c1, c2 = (0.01 * 255.0) ** 2, (0.03 * 255.0) ** 2
    smap = ((2.0 * mu_r * mv + c1) * (2.0 * suv + c2)) / ((mu_r * mu_r + mv * mv + c1) * (sr + sv + c2))
    return float(smap[5:-5, 5:-5].mean())


def _optimize_lighting_and_surfaces(
    scene_xml: Path,
    keyframe: str,
    cam_name: str | None,
    cam_delta: np.ndarray,
    real_bgr: np.ndarray,
    opt_w: int,
    opt_h: int,
    robot_bodies: set[int],
    free_bodies: set[int],
    xml_idx: dict[str, Any],
    min_surface_frac: float = 0.015,
    max_surfaces: int = 12,
) -> dict[str, Any]:
    """Stages B+C: exact linear-basis 3-channel lighting + segmented surface albedo optimization."""
    m = mj.MjModel.from_xml_path(str(scene_xml))
    d = mj.MjData(m)
    _reset_to_keyframe(m, d, keyframe)

    cid = mj.mj_name2id(m, mj.mjtObj.mjOBJ_CAMERA, cam_name) if cam_name else -1
    if cid >= 0 and np.any(cam_delta != 0.0):
        orig_pos = m.cam_pos[cid].copy()
        orig_mat = np.zeros(9, dtype=np.float64)
        mj.mju_quat2Mat(orig_mat, m.cam_quat[cid])
        _apply_cam_delta_to_model(m, cid, orig_pos, orig_mat.reshape(3, 3), float(m.cam_fovy[cid]), cam_delta)
        mj.mj_camlight(m, d)

    # Use shadowsize=512 (or 0 if original was 0) for accurate fast basis capture
    orig_ss = int(m.vis.quality.shadowsize)
    m.vis.quality.shadowsize = min(orig_ss, 512) if orig_ss > 0 else 0
    m.vis.quality.offsamples = min(int(m.vis.quality.offsamples), 1)
    _ensure_offscreen(m, opt_w, opt_h)

    # Map model light indices to XML elements safely
    light_elems: dict[int, ET.Element] = {}
    for li in range(m.nlight):
        lname = mj.mj_id2name(m, mj.mjtObj.mjOBJ_LIGHT, li)
        if lname and lname in xml_idx["lights"]:
            light_elems[li] = xml_idx["lights"][lname]
        elif (not lname) and (not xml_idx["has_include"]) and len(xml_idx["lights_list"]) == m.nlight:
            light_elems[li] = xml_idx["lights_list"][li]

    orig_ld = m.light_diffuse.copy()
    orig_la = m.light_ambient.copy()
    orig_ls = m.light_specular.copy()
    orig_active = m.light_active.copy() if hasattr(m, "light_active") else np.ones(m.nlight, dtype=bool)
    hl_active = int(m.vis.headlight.active) != 0
    orig_ha = m.vis.headlight.ambient.copy().astype(np.float64)
    orig_hd = m.vis.headlight.diffuse.copy().astype(np.float64)
    orig_hs = m.vis.headlight.specular.copy().astype(np.float64)

    # Partition tunable active lights into physical illumination zones
    # Preserve strongly saturated accent lights (e.g. blue indicator LEDs) inside fixed_lights
    tunable_active = [
        li for li in light_elems
        if bool(orig_active[li]) and not _is_accent_colored_light(orig_ld[li])
    ]
    fixed_lights = [
        li for li in range(m.nlight)
        if bool(orig_active[li]) and li not in tunable_active
    ]

    key_lights = [li for li in tunable_active if bool(m.light_castshadow[li]) and float(orig_ld[li].max()) > 1e-4]
    if not key_lights:
        diff_lights = [li for li in tunable_active if float(orig_ld[li].max()) > 1e-4]
        if diff_lights:
            brightest = max(diff_lights, key=lambda i: float(orig_ld[i].mean()))
            key_lights = [brightest]
    key_set = set(key_lights)
    rem_diff = [li for li in tunable_active if li not in key_set and float(orig_ld[li].max()) > 1e-4]

    fill_vert: list[int] = []
    fill_horiz: list[int] = []
    for li in rem_diff:
        ldir = d.light_xdir[li]
        nrm = float(np.linalg.norm(ldir))
        uz = abs(float(ldir[2])) / max(nrm, 1e-6)
        if uz >= 0.5:
            fill_vert.append(li)
        else:
            fill_horiz.append(li)

    amb_lights = [li for li in tunable_active if float(orig_la[li].max()) > 1e-4]
    spec_lights = [li for li in tunable_active if float(orig_ls[li].max()) > 1e-4]

    def _to_eval_rgb(rgb: np.ndarray) -> np.ndarray:
        if rgb.shape[1] == _EVAL_W and rgb.shape[0] == _EVAL_H:
            return rgb.astype(np.float32) / 255.0
        return cv2.resize(rgb, (_EVAL_W, _EVAL_H), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0

    def _zero_all_lights() -> None:
        m.light_diffuse[:] = 0.0
        m.light_ambient[:] = 0.0
        m.light_specular[:] = 0.0
        m.vis.headlight.ambient[:] = 0.0
        m.vis.headlight.diffuse[:] = 0.0
        m.vis.headlight.specular[:] = 0.0

    with mj.Renderer(m, height=opt_h, width=opt_w) as r:
        def _grab_rgb() -> np.ndarray:
            mj.mj_camlight(m, d)
            if cam_name is not None:
                r.update_scene(d, camera=cam_name)
            else:
                r.update_scene(d)
            return r.render().copy()

        # Segmentation pass (nearest-neighbor resize to eval grid to keep exact integer IDs)
        r.enable_segmentation_rendering()
        if cam_name is not None:
            r.update_scene(d, camera=cam_name)
        else:
            r.update_scene(d)
        seg_opt = r.render().copy()
        r.disable_segmentation_rendering()
        if seg_opt.shape[1] != _EVAL_W or seg_opt.shape[0] != _EVAL_H:
            seg = cv2.resize(seg_opt, (_EVAL_W, _EVAL_H), interpolation=cv2.INTER_NEAREST)
        else:
            seg = seg_opt

        # 1. Base emission + skybox
        _zero_all_lights()
        b_zero = _to_eval_rgb(_grab_rgb())

        # Fixed (non-tunable include) lights: split diffuse+ambient vs specular
        b_fixed_diff = np.zeros_like(b_zero)
        b_fixed_spec = np.zeros_like(b_zero)
        if fixed_lights:
            _zero_all_lights()
            peak_fd = sum(float(orig_ld[li].max() + orig_la[li].max()) for li in fixed_lights)
            if peak_fd > 1e-4:
                s_fd = min(1.0, 0.45 / peak_fd)
                for li in fixed_lights:
                    m.light_diffuse[li] = orig_ld[li] * s_fd
                    m.light_ambient[li] = orig_la[li] * s_fd
                b_fixed_diff = np.maximum(_to_eval_rgb(_grab_rgb()) - b_zero, 0.0) / s_fd
            _zero_all_lights()
            peak_fs = sum(float(orig_ls[li].max()) for li in fixed_lights)
            if peak_fs > 1e-4:
                s_fs = min(1.0, 0.5 / peak_fs)
                for li in fixed_lights:
                    m.light_specular[li] = orig_ls[li] * s_fs
                b_fixed_spec = np.maximum(_to_eval_rgb(_grab_rgb()) - b_zero, 0.0) / s_fs

        # Helper to measure an unclipped basis image (scale down by probe_s if peak > 0.45)
        def _probe_group(setter) -> np.ndarray:
            _zero_all_lights()
            probe_s = float(setter())
            if probe_s <= 0.0:
                return np.zeros_like(b_zero)
            im = _to_eval_rgb(_grab_rgb())
            return np.maximum(im - b_zero, 0.0) / probe_s

        # 2. Ambient (headlight ambient + non-zero scene light ambients)
        amb_probe_ha = orig_ha.copy() if hl_active else np.zeros(3)
        use_synthetic_hl_amb = False
        if not amb_lights and float(amb_probe_ha.max()) <= 1e-4 and hl_active:
            amb_probe_ha[:] = 0.2
            use_synthetic_hl_amb = True

        def _set_amb() -> float:
            peak = float(amb_probe_ha.max()) + sum(float(orig_la[li].max()) for li in amb_lights)
            if peak <= 1e-4:
                return 0.0
            s = min(1.0, 0.45 / peak)
            m.vis.headlight.ambient[:] = amb_probe_ha * s
            for li in amb_lights:
                m.light_ambient[li] = orig_la[li] * s
            return s

        b_amb = _probe_group(_set_amb)

        # 3. Key diffuse
        def _make_diff_setter(indices: list[int]):
            def _setter() -> float:
                if not indices:
                    return 0.0
                peak = sum(float(orig_ld[li].max()) for li in indices)
                if peak <= 1e-4:
                    return 0.0
                s = min(1.0, 0.45 / peak)
                for li in indices:
                    m.light_diffuse[li] = orig_ld[li] * s
                return s
            return _setter

        b_key = _probe_group(_make_diff_setter(key_lights))
        b_fv = _probe_group(_make_diff_setter(fill_vert))
        b_fh = _probe_group(_make_diff_setter(fill_horiz))

        # 4. Headlight diffuse (allow gentle synthetic lift when originally zeroed)
        hd_probe = orig_hd.copy() if hl_active else np.zeros(3)
        use_synthetic_hl_diff = False
        if hl_active and float(hd_probe.max()) <= 1e-4:
            hd_probe[:] = 0.25
            use_synthetic_hl_diff = True

        def _set_hd() -> float:
            if not hl_active or float(hd_probe.max()) <= 1e-4:
                return 0.0
            s = min(1.0, 0.45 / float(hd_probe.max()))
            m.vis.headlight.diffuse[:] = hd_probe * s
            return s

        b_hd = _probe_group(_set_hd)

        # 5. Specular (all lights + headlight specular)
        def _set_spec() -> float:
            peak = float(orig_hs.max()) if hl_active else 0.0
            for li in spec_lights:
                peak += float(orig_ls[li].max())
            if peak <= 1e-4:
                return 0.0
            s = min(1.0, 0.5 / peak)
            if hl_active:
                m.vis.headlight.specular[:] = orig_hs * s
            for li in spec_lights:
                m.light_specular[li] = orig_ls[li] * s
            return s

        b_spec = _probe_group(_set_spec)

    # Identify tunable non-robot, non-freejoint static background surfaces.
    # In MuJoCo, an explicit `rgba` attribute on a <geom> overrides `material.rgba`
    # (even when `rgba="1 1 1 1"`), so route such geoms to ("geom", gi) directly.
    excluded_bodies = robot_bodies | free_bodies
    excluded_mats: set[int] = set()
    for gi in range(m.ngeom):
        if int(m.geom_bodyid[gi]) in excluded_bodies:
            mid = int(m.geom_matid[gi])
            if mid >= 0:
                excluded_mats.add(mid)

    gids = seg[:, :, 0]
    is_geom = seg[:, :, 1] == int(mj.mjtObj.mjOBJ_GEOM)
    tot_px = float(_EVAL_W * _EVAL_H)

    group_masks: dict[tuple[str, int], np.ndarray] = {}
    group_counts: dict[tuple[str, int], int] = {}
    uniq_gids, cnts = np.unique(gids[is_geom & (gids >= 0)], return_counts=True)
    for gi_raw, cnt_raw in zip(uniq_gids, cnts):
        gi = int(gi_raw)
        if gi >= m.ngeom:
            continue
        if int(m.geom_bodyid[gi]) in excluded_bodies:
            continue
        gname = mj.mj_id2name(m, mj.mjtObj.mjOBJ_GEOM, gi)
        gel = xml_idx["geoms"].get(gname) if gname else None
        has_explicit_geom_rgba = bool(gel is not None and gel.get("rgba") is not None)
        mid = int(m.geom_matid[gi])
        if mid >= 0 and not has_explicit_geom_rgba:
            if mid in excluded_mats:
                continue
            mname = mj.mj_id2name(m, mj.mjtObj.mjOBJ_MATERIAL, mid)
            if not mname or mname not in xml_idx["materials"]:
                continue
            key = ("mat", mid)
        else:
            # v2.5 hard physics lock: direct <geom> visual edits are strictly restricted
            # to pure-visual geoms (contype == 0 and conaffinity == 0). Collision geoms
            # remain completely untouched in the visual channel.
            if gel is None:
                continue
            if int(m.geom_contype[gi]) != 0 or int(m.geom_conaffinity[gi]) != 0:
                continue
            key = ("geom", gi)
        pmask = is_geom & (gids == gi)
        if key in group_masks:
            group_masks[key] |= pmask
            group_counts[key] += int(cnt_raw)
        else:
            group_masks[key] = pmask
            group_counts[key] = int(cnt_raw)

    sorted_keys = sorted(group_counts.keys(), key=lambda k: -group_counts[k])
    surfaces: list[dict[str, Any]] = []
    for key in sorted_keys:
        if len(surfaces) >= max_surfaces:
            break
        frac = group_counts[key] / tot_px
        if frac < min_surface_frac:
            break
        kind, obj_id = key
        if kind == "mat":
            name = mj.mj_id2name(m, mj.mjtObj.mjOBJ_MATERIAL, obj_id) or f"mat_{obj_id}"
            orig_rgba = m.mat_rgba[obj_id].copy().astype(np.float64)
            orig_spec = float(m.mat_specular[obj_id])
        else:
            name = mj.mj_id2name(m, mj.mjtObj.mjOBJ_GEOM, obj_id) or f"geom_{obj_id}"
            orig_rgba = m.geom_rgba[obj_id].copy().astype(np.float64)
            orig_spec = 0.0
        # Skip near-invisible or transparent surfaces
        if orig_rgba[3] < 0.85 or float(orig_rgba[:3].max()) < 0.02:
            continue
        surfaces.append({
            "kind": kind,
            "id": obj_id,
            "name": name,
            "frac": round(frac, 4),
            "mask": group_masks[key],
            "orig_rgba": orig_rgba,
            "orig_spec": orig_spec,
        })

    # Optional skybox tuning
    sky_mask = gids < 0
    sky_frac = float(sky_mask.sum()) / tot_px
    tune_sky = bool(xml_idx["skybox"] is not None and sky_frac >= min_surface_frac and float(b_zero[sky_mask].max()) > 1e-3)

    # Precompute target CIE Lab and gray SSIM stats at 256x192
    real_eval_bgr = cv2.resize(real_bgr, (_EVAL_W, _EVAL_H), interpolation=cv2.INTER_AREA)
    real_eval_rgb01 = cv2.cvtColor(real_eval_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    real_lab = cv2.cvtColor(real_eval_rgb01, cv2.COLOR_RGB2LAB).astype(np.float32)
    real_gray_f = cv2.cvtColor(real_eval_bgr, cv2.COLOR_BGR2GRAY).astype(np.float64)
    mu_r = cv2.GaussianBlur(real_gray_f, (11, 11), 1.5)
    sr = cv2.GaussianBlur(real_gray_f * real_gray_f, (11, 11), 1.5) - mu_r * mu_r

    def _zone_hi(vals: list[float], cap: float) -> float:
        pk = max(vals) if vals else 0.0
        if pk <= 1e-4:
            return cap
        return float(np.clip(0.98 / pk, 1.0, cap))

    amb_peaks = [float(amb_probe_ha.max())] + [float(orig_la[li].max()) for li in amb_lights]
    key_peaks = [float(orig_ld[li].max()) for li in key_lights]
    fv_peaks = [float(orig_ld[li].max()) for li in fill_vert]
    fh_peaks = [float(orig_ld[li].max()) for li in fill_horiz]
    hd_peaks = [float(hd_probe.max())] if hl_active else []
    zone_peaks_map = {
        "amb": max(amb_peaks) if amb_peaks else 0.0,
        "key": max(key_peaks) if key_peaks else 0.0,
        "fv": max(fv_peaks) if fv_peaks else 0.0,
        "fh": max(fh_peaks) if fh_peaks else 0.0,
        "hd": max(hd_peaks) if hd_peaks else 0.0,
    }

    # Build diffuse basis tensor and active-group descriptors
    zone_defs = [
        ("amb", b_amb, 0.0 if use_synthetic_hl_amb else 1.0, (0.0 if use_synthetic_hl_amb else 0.30, _zone_hi(amb_peaks, 2.20))),
        ("key", b_key, 1.0, (0.35, _zone_hi(key_peaks, 2.00))),
        ("fv", b_fv, 1.0, (0.20, _zone_hi(fv_peaks, 2.20))),
        ("fh", b_fh, 1.0, (0.20, _zone_hi(fh_peaks, 2.20))),
        ("hd", b_hd, 0.0 if use_synthetic_hl_diff else 1.0, (0.0 if use_synthetic_hl_diff else 0.20, min(1.40, _zone_hi(hd_peaks, 2.00)) if use_synthetic_hl_diff else _zone_hi(hd_peaks, 2.00))),
    ]
    active_zones = [(nm, bas, init_g, bnd) for nm, bas, init_g, bnd in zone_defs if float(bas.max()) > 1e-4]
    has_spec = float(b_spec.max()) > 1e-4

    # Surface ID map (-1 = untouched) for vectorized albedo scaling
    surf_id_map = np.full((_EVAL_H, _EVAL_W), -1, dtype=np.int32)
    for si, sf in enumerate(surfaces):
        surf_id_map[sf["mask"]] = si
    n_surf = len(surfaces)
    n_zones = len(active_zones)

    # Parameter vector:
    #   [0:3]           global white-balance RGB gain (log-space around 0 -> [0.75, 1.32])
    #   [3:3+n_zones]   per-zone scalar intensity gain
    #   [3+n_zones]     global specular scalar gain (if has_spec)
    #   [rest]          per-surface RGB multiplier (in [0.45, min(1.85, 1.0 / max(orig_rgb, 0.02))])
    idx_z0 = 3
    idx_sp = idx_z0 + n_zones
    idx_sf0 = idx_sp + (1 if has_spec else 0)
    idx_sky = idx_sf0 + 3 * n_surf
    n_params = idx_sky + (3 if tune_sky else 0)

    x0 = np.zeros(n_params, dtype=np.float64)
    bounds: list[tuple[float, float]] = [(0.75, 1.32)] * 3
    x0[0:3] = 1.0
    for zi, (_, _, init_g, bnd) in enumerate(active_zones):
        x0[idx_z0 + zi] = init_g
        bounds.append(bnd)
    if has_spec:
        x0[idx_sp] = 1.0
        bounds.append((0.0, 1.50))
    for si, sf in enumerate(surfaces):
        orig_rgb = sf["orig_rgba"][:3]
        for c in range(3):
            x0[idx_sf0 + 3 * si + c] = 1.0
            if orig_rgb[c] <= 1e-4:
                bounds.append((1.0, 1.0))
            else:
                hi = min(1.85, 1.0 / float(orig_rgb[c]))
                lo = max(0.45, 0.02 / float(orig_rgb[c]))
                if lo > hi:
                    lo = hi = 1.0
                bounds.append((lo, hi))
    if tune_sky:
        for c in range(3):
            x0[idx_sky + c] = 1.0
            bounds.append((0.55, 1.50))

    zone_bases = [bas for _, bas, _, _ in active_zones]
    zone_peaks = [zone_peaks_map[nm] for nm, _, _, _ in active_zones]
    fixed_diff_f32 = b_fixed_diff.astype(np.float32)
    fixed_unlit_f32 = (b_zero + b_fixed_spec).astype(np.float32)

    def _unpack(x: np.ndarray) -> tuple[np.ndarray, np.ndarray, float, np.ndarray, np.ndarray]:
        wb = x[0:3]
        zg = x[idx_z0:idx_z0 + n_zones]
        sp = float(x[idx_sp]) if has_spec else 1.0
        sf_m = x[idx_sf0:idx_sf0 + 3 * n_surf].reshape(n_surf, 3) if n_surf > 0 else np.zeros((0, 3))
        sky_m = x[idx_sky:idx_sky + 3] if tune_sky else np.ones(3)
        return wb, zg, sp, sf_m, sky_m

    def _predict_rgb01(x: np.ndarray) -> np.ndarray:
        wb, zg, sp, sf_m, sky_m = _unpack(x)
        diff = np.zeros((_EVAL_H, _EVAL_W, 3), dtype=np.float32)
        for zi, bas in enumerate(zone_bases):
            diff += bas * float(zg[zi])
        diff *= wb.astype(np.float32)[None, None, :]
        diff += fixed_diff_f32
        if n_surf > 0:
            lut = np.ones((n_surf + 1, 3), dtype=np.float32)
            lut[:n_surf] = sf_m.astype(np.float32)
            diff *= lut[np.where(surf_id_map >= 0, surf_id_map, n_surf)]
        base_img = fixed_unlit_f32
        if tune_sky:
            base_img = fixed_unlit_f32.copy()
            base_img[sky_mask] *= sky_m.astype(np.float32)[None, :]
        pred = base_img + diff
        if has_spec:
            pred += b_spec * float(sp)
        return np.clip(pred, 0.0, 1.0)

    def _loss(x: np.ndarray) -> float:
        wb, zg, sp, sf_m, sky_m = _unpack(x)
        pred = _predict_rgb01(x)
        pred_lab = cv2.cvtColor(pred, cv2.COLOR_RGB2LAB)
        dl = real_lab - pred_lab
        de = float(np.sqrt(dl[:, :, 0] ** 2 + dl[:, :, 1] ** 2 + dl[:, :, 2] ** 2 + 0.04).mean())
        ssim = _fast_ssim_rgb01(real_gray_f, mu_r, sr, pred)

        # Gentle regularization keeping white-balance, light zones, and surface chroma natural
        wb_mean = float(wb.mean())
        reg = 0.35 * float(np.sum((wb / max(wb_mean, 1e-3) - 1.0) ** 2))
        reg += 0.15 * float(np.sum((wb - 1.0) ** 2))
        for zi, (_, _, init_g, _) in enumerate(active_zones):
            ref = 1.0 if init_g > 0 else 0.0
            reg += 0.08 * float((zg[zi] - ref) ** 2)
            over = zone_peaks[zi] * float(zg[zi]) * float(wb.max()) - 0.98
            if over > 0.0:
                reg += 8.0 * float(over * over)
        if has_spec:
            reg += 0.10 * float((sp - 1.0) ** 2)
        if n_surf > 0:
            sf_mean = sf_m.mean(axis=1, keepdims=True)
            chroma_dev = sf_m / np.maximum(sf_mean, 1e-3) - 1.0
            reg += 0.12 * float(np.sum((sf_m - 1.0) ** 2)) / max(n_surf, 1)
            reg += 0.45 * float(np.sum(chroma_dev ** 2)) / max(n_surf, 1)
        if tune_sky:
            reg += 0.15 * float(np.sum((sky_m - 1.0) ** 2))

        return de - 25.0 * ssim + reg

    # 2-stage + lifted-ambient restart optimization:
    #   (1) lighting only
    #   (2) joint lighting + surface albedos from (1)
    #   (3) lifted-ambient restart so dark surfaces with orig_rgba=1 can brighten while bright ones scale down
    x_opt = x0.copy()
    best_loss = float(_loss(x_opt))
    if n_zones > 0:
        b_light = list(bounds)
        for k in range(idx_sf0, n_params):
            b_light[k] = (x_opt[k], x_opt[k])
        res1 = minimize(
            _loss, x_opt, method="L-BFGS-B", bounds=b_light,
            options={"maxiter": 50, "maxfun": 1600, "ftol": 1e-8, "eps": 1e-2},
        )
        if float(res1.fun) < best_loss:
            x_opt = res1.x.copy()
            best_loss = float(res1.fun)

    if n_params > 0:
        res2 = minimize(
            _loss, x_opt, method="L-BFGS-B", bounds=bounds,
            options={"maxiter": 80, "maxfun": 4000, "ftol": 1e-8, "eps": 1e-2},
        )
        if float(res2.fun) < best_loss:
            x_opt = res2.x.copy()
            best_loss = float(res2.fun)

        if n_surf > 0 and n_zones > 0:
            x_lift = x0.copy()
            for zi, (nm, _, _, (lo, hi)) in enumerate(active_zones):
                if nm in ("amb", "fv", "fh", "hd"):
                    x_lift[idx_z0 + zi] = float(np.clip(x_lift[idx_z0 + zi] * 1.30 if x_lift[idx_z0 + zi] > 0 else 0.5, lo, hi))
            for si in range(n_surf):
                for c in range(3):
                    lo, hi = bounds[idx_sf0 + 3 * si + c]
                    x_lift[idx_sf0 + 3 * si + c] = float(np.clip(0.82, lo, hi))
            res3 = minimize(
                _loss, x_lift, method="L-BFGS-B", bounds=bounds,
                options={"maxiter": 80, "maxfun": 4000, "ftol": 1e-8, "eps": 1e-2},
            )
            if float(res3.fun) < best_loss:
                x_opt = res3.x.copy()
                best_loss = float(res3.fun)

    # Clamp per-surface chroma ratio strictly inside [0.78, 1.28] to avoid unnatural tint shifts
    if n_surf > 0:
        for si in range(n_surf):
            seg_v = x_opt[idx_sf0 + 3 * si:idx_sf0 + 3 * si + 3]
            mu = float(seg_v.mean())
            if mu > 1e-4:
                seg_v[:] = np.clip(seg_v, 0.78 * mu, 1.28 * mu)
                for c in range(3):
                    lo, hi = bounds[idx_sf0 + 3 * si + c]
                    seg_v[c] = float(np.clip(seg_v[c], lo, hi))

    # Optional per-surface glare (specular) damping for glossy synthetic matte surfaces
    spec_damp: dict[int, float] = {}
    pred_opt = _predict_rgb01(x_opt)
    pred_gray = 0.299 * pred_opt[:, :, 0] + 0.587 * pred_opt[:, :, 1] + 0.114 * pred_opt[:, :, 2]
    real_gray01 = real_gray_f / 255.0
    for sf in surfaces:
        if sf["kind"] != "mat" or sf["orig_spec"] <= 0.08:
            continue
        mk = sf["mask"]
        if int(mk.sum()) < 200:
            continue
        r_tail = float(np.percentile(real_gray01[mk], 95) - np.percentile(real_gray01[mk], 50))
        s_tail = float(np.percentile(pred_gray[mk], 95) - np.percentile(pred_gray[mk], 50))
        if s_tail > 0.06 and r_tail < 0.78 * s_tail:
            spec_damp[sf["id"]] = float(np.clip(r_tail / max(s_tail, 1e-4), 0.35, 0.90))

    zone_names = [nm for nm, _, _, _ in active_zones]
    return {
        "x0": x0,
        "x_opt": x_opt,
        "zone_names": zone_names,
        "has_spec": has_spec,
        "tune_sky": tune_sky,
        "surfaces": surfaces,
        "spec_damp": spec_damp,
        "light_elems": light_elems,
        "amb_lights": amb_lights,
        "key_lights": key_lights,
        "fill_vert": fill_vert,
        "fill_horiz": fill_horiz,
        "spec_lights": spec_lights,
        "orig_ld": orig_ld,
        "orig_la": orig_la,
        "orig_ls": orig_ls,
        "hl_active": hl_active,
        "orig_ha": orig_ha,
        "orig_hd": orig_hd,
        "orig_hs": orig_hs,
        "amb_probe_ha": amb_probe_ha,
        "use_synthetic_hl_amb": use_synthetic_hl_amb,
        "hd_probe": hd_probe,
        "use_synthetic_hl_diff": use_synthetic_hl_diff,
        "loss_before": round(float(_loss(x0)), 4),
        "loss_after": round(float(_loss(x_opt)), 4),
    }


def _write_candidate_xml(
    scene_xml: Path,
    out_xml: Path,
    cam_name: str | None,
    cam_delta: np.ndarray,
    fit: dict[str, Any],
    damp: float = 1.0,
    enable_rolling_friction: bool = False,
) -> dict[str, Any]:
    """Serialize strictly whitelisted visual edits (and optional Recipe A) into `out_xml`."""
    tree = ET.parse(scene_xml)
    root = tree.getroot()
    xml_idx = _index_xml_elements(root)
    changes = {
        "lights_modified": 0,
        "headlight_modified": False,
        "materials_modified": [],
        "geoms_modified": [],
        "skybox_modified": False,
        "camera_modified": False,
    }

    # 1. Camera micro-alignment (if non-zero)
    if cam_name and np.any(cam_delta != 0.0) and cam_name in xml_idx["cameras"]:
        cam_el = xml_idx["cameras"][cam_name]
        if cam_el.get("target") is None:
            m_tmp = mj.MjModel.from_xml_path(str(scene_xml))
            cid = mj.mj_name2id(m_tmp, mj.mjtObj.mjOBJ_CAMERA, cam_name)
            if cid >= 0:
                orig_pos = m_tmp.cam_pos[cid].copy()
                orig_mat = np.zeros(9, dtype=np.float64)
                mj.mju_quat2Mat(orig_mat, m_tmp.cam_quat[cid])
                new_fovy, new_pos, new_R = _apply_cam_delta_to_model(
                    m_tmp, cid, orig_pos, orig_mat.reshape(3, 3), float(m_tmp.cam_fovy[cid]), cam_delta,
                )
                for attr in _CAMERA_ORIENT_ATTRS:
                    if attr in cam_el.attrib:
                        del cam_el.attrib[attr]
                xyaxes = np.concatenate([new_R[:, 0], new_R[:, 1]])
                cam_el.set("pos", _fmt_vec(new_pos, 6))
                cam_el.set("xyaxes", _fmt_vec(xyaxes, 6))
                cam_el.set("fovy", f"{new_fovy:.4f}")
                changes["camera_modified"] = True

    # Interpolate photometric parameters between x0 and x_opt by `damp`
    x = fit["x0"] + float(damp) * (fit["x_opt"] - fit["x0"])
    zone_names: list[str] = fit["zone_names"]
    n_zones = len(zone_names)
    has_spec: bool = fit["has_spec"]
    tune_sky: bool = fit["tune_sky"]
    surfaces: list[dict[str, Any]] = fit["surfaces"]
    n_surf = len(surfaces)

    wb = x[0:3]
    zg_map = {zone_names[i]: float(x[3 + i]) for i in range(n_zones)}
    idx_sp = 3 + n_zones
    sp_gain = float(x[idx_sp]) if has_spec else 1.0
    idx_sf0 = idx_sp + (1 if has_spec else 0)
    idx_sky = idx_sf0 + 3 * n_surf

    def _clip_rgb(v: np.ndarray, lo: float = 0.0, hi: float = 0.98) -> np.ndarray:
        return np.clip(v, lo, hi)

    # 2. Scene lights
    light_elems_new: dict[int, ET.Element] = {}
    for li in fit["light_elems"]:
        orig_el = fit["light_elems"][li]
        nm = orig_el.get("name")
        if nm and nm in xml_idx["lights"]:
            light_elems_new[li] = xml_idx["lights"][nm]
        elif (not nm) and li < len(xml_idx["lights_list"]):
            light_elems_new[li] = xml_idx["lights_list"][li]

    zone_of_light: dict[int, str] = {}
    for li in fit["key_lights"]:
        zone_of_light[li] = "key"
    for li in fit["fill_vert"]:
        zone_of_light[li] = "fv"
    for li in fit["fill_horiz"]:
        zone_of_light[li] = "fh"

    amb_set = set(fit["amb_lights"])
    spec_set = set(fit["spec_lights"])
    for li, el in light_elems_new.items():
        touched = False
        if li in zone_of_light and zone_of_light[li] in zg_map:
            g = zg_map[zone_of_light[li]]
            nv = _clip_rgb(fit["orig_ld"][li] * g * wb)
            el.set("diffuse", _fmt_vec(nv, 4))
            touched = True
        if li in amb_set and "amb" in zg_map:
            g = zg_map["amb"]
            nv = _clip_rgb(fit["orig_la"][li] * g * wb)
            el.set("ambient", _fmt_vec(nv, 4))
            touched = True
        if li in spec_set and has_spec:
            nv = _clip_rgb(fit["orig_ls"][li] * sp_gain)
            el.set("specular", _fmt_vec(nv, 4))
            touched = True
        if touched:
            changes["lights_modified"] += 1

    # 3. Headlight inside the single active (last) <visual> block
    if fit["hl_active"] and ("amb" in zg_map or "hd" in zg_map or has_spec):
        g_amb = zg_map.get("amb", 0.0 if fit["use_synthetic_hl_amb"] else 1.0)
        g_hd = zg_map.get("hd", 0.0 if fit.get("use_synthetic_hl_diff", False) else 1.0)
        hd_base = fit.get("hd_probe", fit["orig_hd"])
        new_ha = _clip_rgb(fit["amb_probe_ha"] * g_amb * wb) if (float(fit["amb_probe_ha"].max()) > 1e-4) else fit["orig_ha"]
        new_hd = _clip_rgb(hd_base * g_hd * wb) if (float(hd_base.max()) > 1e-4) else fit["orig_hd"]
        new_hs = _clip_rgb(fit["orig_hs"] * sp_gain) if (has_spec and float(fit["orig_hs"].max()) > 1e-4) else fit["orig_hs"]

        changed_hl = (
            np.max(np.abs(new_ha - fit["orig_ha"])) > 1e-3
            or np.max(np.abs(new_hd - fit["orig_hd"])) > 1e-3
            or np.max(np.abs(new_hs - fit["orig_hs"])) > 1e-3
        )
        if changed_hl:
            visuals = root.findall("visual")
            if visuals:
                vis = visuals[-1]
            else:
                vis = ET.Element("visual")
                root.insert(0, vis)
            hl = vis.find("headlight")
            if hl is None:
                hl = ET.SubElement(vis, "headlight")
            hl.set("ambient", _fmt_vec(new_ha, 4))
            hl.set("diffuse", _fmt_vec(new_hd, 4))
            hl.set("specular", _fmt_vec(new_hs, 4))
            changes["headlight_modified"] = True

    # 4. Segmented static background surfaces (material rgba/specular or geom rgba ONLY)
    for si, sf in enumerate(surfaces):
        mult = x[idx_sf0 + 3 * si:idx_sf0 + 3 * si + 3]
        orig_rgba = sf["orig_rgba"]
        new_rgb = np.clip(orig_rgba[:3] * mult, 0.02, 1.0)
        # Preserve exact zero channels
        new_rgb = np.where(orig_rgba[:3] <= 1e-4, 0.0, new_rgb)
        rgba_changed = bool(np.max(np.abs(new_rgb - orig_rgba[:3])) > 1e-3)
        if sf["kind"] == "mat":
            mat_el = xml_idx["materials"].get(sf["name"])
            if mat_el is None:
                continue
            touched = False
            if rgba_changed:
                mat_el.set("rgba", _fmt_vec([new_rgb[0], new_rgb[1], new_rgb[2], orig_rgba[3]], 4))
                touched = True
            if sf["id"] in fit["spec_damp"]:
                sd = 1.0 + float(damp) * (fit["spec_damp"][sf["id"]] - 1.0)
                new_spec = float(np.clip(sf["orig_spec"] * sd, 0.0, 1.0))
                if abs(new_spec - sf["orig_spec"]) > 2e-3:
                    mat_el.set("specular", f"{new_spec:.4f}")
                    touched = True
            if touched:
                changes["materials_modified"].append(sf["name"])
        else:
            geom_el = xml_idx["geoms"].get(sf["name"])
            if geom_el is None or not rgba_changed:
                continue
            geom_el.set("rgba", _fmt_vec([new_rgb[0], new_rgb[1], new_rgb[2], orig_rgba[3]], 4))
            changes["geoms_modified"].append(sf["name"])

    # 5. Skybox gradient (if visible)
    if tune_sky and xml_idx["skybox"] is not None:
        sky_m = x[idx_sky:idx_sky + 3]
        if np.max(np.abs(sky_m - 1.0)) > 1e-3:
            sky_el = xml_idx["skybox"]
            for attr in ("rgb1", "rgb2"):
                val = sky_el.get(attr)
                if not val:
                    continue
                parts = np.array([float(p) for p in val.split()], dtype=np.float64)
                if len(parts) == 3:
                    sky_el.set(attr, _fmt_vec(np.clip(parts * sky_m, 0.0, 1.0), 4))
                    changes["skybox_modified"] = True

    if enable_rolling_friction:
        raise ValueError(
            "enable_rolling_friction=True is prohibited in _write_candidate_xml (v2.5 hard physics lock)."
        )

    xml_bytes = ET.tostring(root, encoding="utf-8")
    _atomic_write_bytes(out_xml, xml_bytes)
    return changes


def _canonicalize_attr_value(val: str, attr_name: str = "") -> str:
    """Canonicalize whitespace-separated XML attribute values with lossless IEEE-754 numeric normalization."""
    if attr_name in _NON_NUMERIC_STRING_ATTRS:
        return val.strip()
    tokens = val.strip().split()
    if not tokens:
        return ""
    out: list[str] = []
    for tok in tokens:
        if _NUMERIC_TOKEN_RE.match(tok):
            if ("." not in tok) and ("e" not in tok.lower()):
                try:
                    out.append(str(int(tok)))
                    continue
                except ValueError:
                    pass
            try:
                v = float(tok)
                if math.isfinite(v):
                    if v == 0.0:
                        out.append("0")
                    elif v.is_integer() and abs(v) < 1e15:
                        out.append(str(int(v)))
                    else:
                        out.append(repr(v))
                    continue
            except (ValueError, OverflowError):
                pass
        out.append(tok)
    return " ".join(out)


def _parse_int_mask(val: str | None, default: int) -> int:
    """Parse integer collision bitmask fail-closed (unparseable values treated as non-zero collision=1)."""
    if val is None:
        return default
    s = val.strip()
    if not s:
        return default
    try:
        return int(s)
    except ValueError:
        try:
            f = float(s)
            if math.isfinite(f) and f.is_integer():
                return int(f)
        except ValueError:
            pass
    return 1


def _resolve_include_pair(cur_dir: Path, inc_file: str, fallback_dir: Path | None = None) -> tuple[Path, Path]:
    """Resolve MuJoCo `<include file="..."/>`, returning `(lexical_path, resolved_path)`."""
    cands = [inc_file]
    if "\\" in inc_file:
        cands.append(inc_file.replace("\\", "/"))
    dirs = [Path(os.path.abspath(str(cur_dir)))]
    if fallback_dir is not None:
        fb = Path(os.path.abspath(str(fallback_dir)))
        if fb not in dirs:
            dirs.append(fb)
    for d in dirs:
        for rel in cands:
            p_lex = Path(os.path.abspath(str(Path(rel) if Path(rel).is_absolute() else (d / rel))))
            p_res = p_lex.resolve(strict=False)
            if p_res.is_file():
                return p_lex, p_res
    p_lex = Path(os.path.abspath(str(Path(inc_file) if Path(inc_file).is_absolute() else (dirs[0] / inc_file))))
    return p_lex, p_lex.resolve(strict=False)


def _resolve_include_path(cur_dir: Path, inc_file: str, fallback_dir: Path | None = None) -> Path:
    """Resolve MuJoCo `<include file="..."/>`, supporting backslash-separated relative paths on POSIX."""
    return _resolve_include_pair(cur_dir, inc_file, fallback_dir=fallback_dir)[1]


def _collect_default_geom_masks(
    root: ET.Element,
    base_dir: Path,
    *,
    visited: set[Path] | None = None,
) -> dict[str, tuple[int, int]]:
    """Resolve effective `(contype, conaffinity)` defaults per MJCF `<default>` class (including `<include>`)."""
    if visited is None:
        visited = set()
    masks: dict[str, tuple[int, int]] = {"": (1, 1)}

    def _walk_default(def_el: ET.Element, parent_mask: tuple[int, int], cur_dir: Path, branch_visited: set[Path]) -> None:
        ct, ca = parent_mask
        cls = def_el.get("class")

        def _store_mask(c_ct: int, c_ca: int) -> None:
            if not cls or cls == "main":
                masks[""] = (c_ct, c_ca)
                if cls == "main":
                    masks["main"] = (c_ct, c_ca)
            else:
                masks[cls] = (c_ct, c_ca)

        # Process direct <geom> and included <geom> first so nested <default> inherits updated masks
        def _apply_geom_children(container: ET.Element, c_dir: Path, b_vis: set[Path]) -> None:
            nonlocal ct, ca
            for child in container:
                if child.tag == "geom":
                    ct = _parse_int_mask(child.get("contype"), ct)
                    ca = _parse_int_mask(child.get("conaffinity"), ca)
                elif child.tag == "include":
                    inc_file = child.get("file")
                    if not inc_file:
                        raise ValueError(f"<include> missing file attribute under {c_dir}")
                    inc_lex, inc_path = _resolve_include_pair(c_dir, inc_file)
                    if not inc_path.is_file():
                        raise FileNotFoundError(f"Unresolvable <include file={inc_file!r}> from {c_dir}")
                    if inc_path in b_vis:
                        raise ValueError(f"Cyclic <include> detected while resolving default masks: {inc_path}")
                    _apply_geom_children(ET.parse(inc_path).getroot(), inc_lex.parent, b_vis | {inc_path})

        _apply_geom_children(def_el, cur_dir, branch_visited)
        _store_mask(ct, ca)

        def _walk_nested(container: ET.Element, c_dir: Path, b_vis: set[Path]) -> None:
            for child in container:
                if child.tag == "default":
                    _walk_default(child, (ct, ca), c_dir, b_vis)
                elif child.tag == "include":
                    inc_file = child.get("file")
                    if not inc_file:
                        raise ValueError(f"<include> missing file attribute under {c_dir}")
                    inc_lex, inc_path = _resolve_include_pair(c_dir, inc_file)
                    if not inc_path.is_file():
                        raise FileNotFoundError(f"Unresolvable <include file={inc_file!r}> from {c_dir}")
                    if inc_path in b_vis:
                        raise ValueError(f"Cyclic <include> detected while resolving default masks: {inc_path}")
                    _walk_nested(ET.parse(inc_path).getroot(), inc_lex.parent, b_vis | {inc_path})

        _walk_nested(def_el, cur_dir, branch_visited)

    def _scan_root(el: ET.Element, cur_dir: Path, branch_visited: set[Path]) -> None:
        for child in el:
            if child.tag == "default":
                _walk_default(child, masks[""], cur_dir, branch_visited)
            elif child.tag == "include":
                inc_file = child.get("file")
                if not inc_file:
                    raise ValueError(f"<include> missing file attribute under {cur_dir}")
                inc_lex, inc_path = _resolve_include_pair(cur_dir, inc_file)
                if not inc_path.is_file():
                    raise FileNotFoundError(f"Unresolvable <include file={inc_file!r}> from {cur_dir}")
                if inc_path in branch_visited:
                    raise ValueError(f"Cyclic <include> detected while resolving default masks: {inc_path}")
                _scan_root(ET.parse(inc_path).getroot(), inc_lex.parent, branch_visited | {inc_path})

    _scan_root(root, Path(os.path.abspath(str(base_dir))), set(visited))
    return masks


def _resolve_geom_mask(
    geom_el: ET.Element,
    inherited_class: str,
    default_masks: dict[str, tuple[int, int]],
) -> tuple[int, int]:
    """Resolve effective `(contype, conaffinity)` for a `<geom>` element (fail-closed to collision=(1,1))."""
    eff_class = geom_el.get("class") or inherited_class
    if eff_class and eff_class in default_masks:
        def_ct, def_ca = default_masks[eff_class]
    elif not eff_class:
        def_ct, def_ca = default_masks.get("", (1, 1))
    else:
        # Unknown class name (fail-closed: assume collision)
        def_ct, def_ca = (1, 1)
    ct = _parse_int_mask(geom_el.get("contype"), def_ct)
    ca = _parse_int_mask(geom_el.get("conaffinity"), def_ca)
    return ct, ca


def _canonical_attrs(el: ET.Element, exclude: frozenset[str] = frozenset()) -> dict[str, str]:
    return {
        k: _canonicalize_attr_value(v, k)
        for k, v in sorted(el.attrib.items())
        if k not in exclude
    }


def _extract_canonical_physics_ast(
    xml_path: Path,
    *,
    _visited: set[Path] | None = None,
    _default_masks: dict[str, tuple[int, int]] | None = None,
    _context: str = "root",
    _inherited_class: str = "",
) -> dict[str, Any]:
    """Build a deterministic canonical JSON-serializable AST of ALL physics-bearing XML elements."""
    xml_path = Path(xml_path)
    xml_lex = Path(os.path.abspath(str(xml_path)))
    resolved = xml_lex.resolve(strict=True)
    if _visited is None:
        _visited = set()
    if resolved in _visited:
        raise ValueError(f"Cyclic <include> detected while hashing physics XML: {resolved}")
    visited = set(_visited)
    visited.add(resolved)

    root = ET.parse(resolved).getroot()
    base_dir = xml_lex.parent
    masks = _default_masks if _default_masks is not None else _collect_default_geom_masks(root, base_dir)

    def _node_generic(el: ET.Element, cur_dir: Path, exclude_attrs: frozenset[str] = frozenset()) -> dict[str, Any]:
        children: list[dict[str, Any]] = []
        for ch in el:
            if ch.tag == "include":
                children.append(_node_include(ch, cur_dir, context="generic", inherited_class=""))
            else:
                children.append(_node_generic(ch, cur_dir))
        node: dict[str, Any] = {"tag": el.tag, "attrs": _canonical_attrs(el, exclude_attrs)}
        txt = (el.text or "").strip()
        if txt:
            node["text"] = _canonicalize_attr_value(txt)
        if children:
            node["children"] = children
        return node

    def _node_include(el: ET.Element, cur_dir: Path, *, context: str, inherited_class: str) -> dict[str, Any]:
        inc_file = el.get("file")
        if not inc_file:
            raise ValueError(f"<include> missing file attribute in {resolved}")
        inc_lex, inc_path = _resolve_include_pair(cur_dir, inc_file)
        if not inc_path.is_file():
            raise FileNotFoundError(f"Missing <include file={inc_file!r}> referenced by {resolved}")
        return {
            "tag": "include",
            "file": inc_file,
            "included_ast": _extract_canonical_physics_ast(
                inc_lex,
                _visited=visited,
                _default_masks=masks,
                _context=context,
                _inherited_class=inherited_class,
            ),
        }

    def _node_default(el: ET.Element, cur_dir: Path) -> dict[str, Any]:
        children: list[dict[str, Any]] = []
        for ch in el:
            if ch.tag in _DEFAULT_VISUAL_ONLY_TAGS:
                continue
            if ch.tag == "default":
                children.append(_node_default(ch, cur_dir))
            elif ch.tag == "geom":
                children.append({
                    "tag": "geom",
                    "attrs": _canonical_attrs(ch, _GEOM_NON_PHYSICS_ATTRS),
                })
            elif ch.tag == "site":
                children.append({
                    "tag": "site",
                    "attrs": _canonical_attrs(ch, _SITE_NON_PHYSICS_ATTRS),
                })
            elif ch.tag == "include":
                children.append(_node_include(ch, cur_dir, context="default", inherited_class=""))
            else:
                children.append(_node_generic(ch, cur_dir))
        return {"tag": "default", "attrs": _canonical_attrs(el), "children": children}

    def _node_asset(el: ET.Element, cur_dir: Path) -> dict[str, Any]:
        children: list[dict[str, Any]] = []
        for ch in el:
            if ch.tag in _ASSET_VISUAL_ONLY_TAGS:
                continue
            if ch.tag == "include":
                children.append(_node_include(ch, cur_dir, context="asset", inherited_class=""))
            else:
                children.append(_node_generic(ch, cur_dir))
        return {"tag": "asset", "attrs": _canonical_attrs(el), "children": children}

    def _node_worldbody_item(el: ET.Element, cur_dir: Path, inherited_class: str) -> dict[str, Any] | None:
        tag = el.tag
        if tag in _WORLDBODY_VISUAL_ONLY_TAGS:
            return None
        if tag == "include":
            return _node_include(el, cur_dir, context="worldbody", inherited_class=inherited_class)
        if tag == "geom":
            ct, ca = _resolve_geom_mask(el, inherited_class, masks)
            return {
                "tag": "geom",
                "effective_contype": ct,
                "effective_conaffinity": ca,
                "is_collision": bool(ct != 0 or ca != 0),
                "attrs": _canonical_attrs(el, _GEOM_NON_PHYSICS_ATTRS),
            }
        if tag == "site":
            return {"tag": "site", "attrs": _canonical_attrs(el, _SITE_NON_PHYSICS_ATTRS)}
        if tag == "flexcomp":
            return _node_generic(el, cur_dir, exclude_attrs=_FLEXCOMP_NON_PHYSICS_ATTRS)
        if tag in ("body", "frame", "replicate", "worldbody"):
            next_cls = el.get("childclass") or inherited_class
            children = []
            for ch in el:
                sub = _node_worldbody_item(ch, cur_dir, next_cls)
                if sub is not None:
                    children.append(sub)
            return {"tag": tag, "attrs": _canonical_attrs(el), "children": children}
        return _node_generic(el, cur_dir)

    if _context == "worldbody":
        items = []
        for ch in root:
            sub = _node_worldbody_item(ch, base_dir, _inherited_class)
            if sub is not None:
                items.append(sub)
        return {"tag": root.tag, "context": "worldbody", "children": items}
    if _context == "default":
        items = []
        for ch in root:
            if ch.tag in _DEFAULT_VISUAL_ONLY_TAGS:
                continue
            if ch.tag == "default":
                items.append(_node_default(ch, base_dir))
            elif ch.tag == "geom":
                items.append({"tag": "geom", "attrs": _canonical_attrs(ch, _GEOM_NON_PHYSICS_ATTRS)})
            else:
                items.append(_node_generic(ch, base_dir))
        return {"tag": root.tag, "context": "default", "children": items}
    if _context == "asset":
        items = []
        for ch in root:
            if ch.tag in _ASSET_VISUAL_ONLY_TAGS:
                continue
            items.append(_node_generic(ch, base_dir))
        return {"tag": root.tag, "context": "asset", "children": items}
    if _context == "generic":
        return _node_generic(root, base_dir)

    # Top-level <mujoco>
    sections: list[dict[str, Any]] = []
    for ch in root:
        if ch.tag in _TOPLEVEL_VISUAL_ONLY_TAGS:
            continue
        if ch.tag == "default":
            sections.append(_node_default(ch, base_dir))
        elif ch.tag == "asset":
            sections.append(_node_asset(ch, base_dir))
        elif ch.tag == "worldbody":
            wb = _node_worldbody_item(ch, base_dir, "")
            if wb is not None:
                sections.append(wb)
        elif ch.tag == "include":
            sections.append(_node_include(ch, base_dir, context="root", inherited_class=""))
        elif ch.tag == "deformable":
            def_children = []
            for dch in ch:
                if dch.tag == "flexcomp":
                    def_children.append(_node_generic(dch, base_dir, exclude_attrs=_FLEXCOMP_NON_PHYSICS_ATTRS))
                elif dch.tag == "include":
                    def_children.append(_node_include(dch, base_dir, context="generic", inherited_class=""))
                else:
                    def_children.append(_node_generic(dch, base_dir))
            sections.append({"tag": "deformable", "attrs": _canonical_attrs(ch), "children": def_children})
        else:
            # Fail-closed: hash <compiler>, <option>, <size>, <contact>, <equality>,
            # <tendon>, <actuator>, <sensor>, <keyframe>, <custom>, <extension>, <statistic>, etc.
            sections.append(_node_generic(ch, base_dir))
    return {"tag": root.tag, "attrs": _canonical_attrs(root), "sections": sections}


def compute_canonical_physics_fingerprint(xml_path: Path) -> str:
    """Compute a deterministic SHA-256 Canonical Physics XML Fingerprint for `xml_path`."""
    ast = _extract_canonical_physics_ast(Path(xml_path))
    payload = json.dumps(ast, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def snapshot_include_hashes(xml_path: Path) -> dict[str, str]:
    """Snapshot exact raw-byte SHA-256 of every `<include>` dependency reachable from `xml_path`.

    Provides an immutable baseline so in-place mutations to shared `<include>` files
    (including visual/default blocks) cannot escape the strict whitelist audit.
    """
    xml_path = Path(xml_path)
    root_resolved = xml_path.resolve(strict=True)
    hashes: dict[str, str] = {}

    def _walk_inc(cur_path: Path, cur_lex_dir: Path, branch_visited: set[Path]) -> None:
        root = ET.parse(cur_path).getroot()
        for el in root.iter("include"):
            inc_file = el.get("file")
            if not inc_file:
                raise ValueError(f"<include> missing file attribute in {cur_path}")
            inc_lex, inc_path = _resolve_include_pair(cur_lex_dir, inc_file)
            if not inc_path.is_file():
                raise FileNotFoundError(f"Missing <include file={inc_file!r}> referenced by {cur_path}")
            if inc_path in branch_visited:
                raise ValueError(f"Cyclic <include> detected while snapshotting includes: {inc_path}")
            key = str(inc_path)
            if key not in hashes:
                hashes[key] = hashlib.sha256(inc_path.read_bytes()).hexdigest()
            _walk_inc(inc_path, inc_lex.parent, branch_visited | {inc_path})

    root_lex_dir = Path(os.path.abspath(str(xml_path))).parent
    _walk_inc(root_resolved, root_lex_dir, {root_resolved})
    return hashes


def _hash_mjmodel_array(hasher: "hashlib._Hash", name: str, arr: np.ndarray) -> None:
    a = np.ascontiguousarray(arr)
    if np.issubdtype(a.dtype, np.floating):
        a = a.copy()
        a[a == 0.0] = 0.0
    hasher.update(name.encode("ascii"))
    hasher.update(b":")
    hasher.update(str(a.dtype).encode("ascii"))
    hasher.update(str(a.shape).encode("ascii"))
    hasher.update(a.tobytes())


def verify_mjmodel_physics_invariance(
    orig_xml: Path,
    cand_xml: Path,
    *,
    allowed_cam_name: str | None = None,
    m_orig: mj.MjModel | None = None,
    m_cand: mj.MjModel | None = None,
) -> dict[str, Any]:
    """Verify 100% zero-drift invariance of compiled MuJoCo MjModel core physics scalars, options, and arrays."""
    mismatches: list[str] = []
    checked = 0
    h0 = hashlib.sha256()
    h1 = hashlib.sha256()
    try:
        m0 = m_orig if m_orig is not None else mj.MjModel.from_xml_path(str(orig_xml))
        m1 = m_cand if m_cand is not None else mj.MjModel.from_xml_path(str(cand_xml))
    except Exception as exc:
        return {
            "ok": False,
            "checked_fields_count": 0,
            "mismatches": [f"mjmodel_compile_error: {type(exc).__name__}: {exc}"],
            "physics_sha256_before": None,
            "physics_sha256_after": None,
        }

    # 1. Core physics model dimensions
    for fld in _MJMODEL_PHYSICS_SCALARS:
        if not (hasattr(m0, fld) and hasattr(m1, fld)):
            mismatches.append(f"missing_scalar:{fld}")
            continue
        v0 = int(getattr(m0, fld))
        v1 = int(getattr(m1, fld))
        checked += 1
        _hash_mjmodel_array(h0, f"scalar.{fld}", np.asarray(v0, dtype=np.int64))
        _hash_mjmodel_array(h1, f"scalar.{fld}", np.asarray(v1, dtype=np.int64))
        if v0 != v1:
            mismatches.append(f"scalar.{fld}: {v0} -> {v1}")

    if mismatches:
        return {
            "ok": False,
            "checked_fields_count": checked,
            "mismatches": mismatches[:30],
            "physics_sha256_before": h0.hexdigest(),
            "physics_sha256_after": h1.hexdigest(),
        }

    # 2. All MjOption physics fields (dynamic + required core assertion)
    opt_names = sorted(
        a for a in dir(m0.opt)
        if not a.startswith("_") and not callable(getattr(m0.opt, a, None))
    )
    for req in _MJMODEL_REQUIRED_OPT_FIELDS:
        if req not in opt_names:
            mismatches.append(f"missing_required_opt:{req}")
    for oname in opt_names:
        v0 = getattr(m0.opt, oname)
        v1 = getattr(m1.opt, oname)
        a0 = np.asarray(v0)
        a1 = np.asarray(v1)
        if a0.dtype == object or a1.dtype == object:
            continue
        checked += 1
        _hash_mjmodel_array(h0, f"opt.{oname}", a0)
        _hash_mjmodel_array(h1, f"opt.{oname}", a1)
        if a0.shape != a1.shape or not np.array_equal(a0, a1):
            mismatches.append(f"opt.{oname}: {a0.tolist()} -> {a1.tolist()}")

    # 3. Dynamic MjModel physics arrays across all physics prefixes + required core assertions
    dyn_array_fields = sorted(
        a for a in dir(m0)
        if not a.startswith("_")
        and not callable(getattr(m0, a, None))
        and a not in _MJMODEL_DYNAMIC_EXCLUDE_FIELDS
        and (a.startswith(_MJMODEL_PHYSICS_ARRAY_PREFIXES) or a in _MJMODEL_PHYSICS_EXTRA_ARRAYS)
    )
    for req in _MJMODEL_REQUIRED_ARRAY_FIELDS:
        if req not in dyn_array_fields or not hasattr(m1, req):
            mismatches.append(f"missing_required_array:{req}")
    for fld in dyn_array_fields:
        if not hasattr(m1, fld):
            mismatches.append(f"missing_array_in_cand:{fld}")
            continue
        a0 = np.asarray(getattr(m0, fld))
        a1 = np.asarray(getattr(m1, fld))
        if a0.dtype == object or a1.dtype == object:
            continue
        checked += 1
        _hash_mjmodel_array(h0, f"arr.{fld}", a0)
        _hash_mjmodel_array(h1, f"arr.{fld}", a1)
        if a0.shape != a1.shape or not np.array_equal(a0, a1):
            if a0.shape == a1.shape and a0.size > 0 and np.issubdtype(a0.dtype, np.number):
                if np.all(np.isfinite(a0)) and np.all(np.isfinite(a1)):
                    mdiff = float(np.max(np.abs(a1.astype(np.float64) - a0.astype(np.float64))))
                    mismatches.append(f"arr.{fld}: max_abs_diff={mdiff:.6g}")
                else:
                    mismatches.append(f"arr.{fld}: non_finite_mismatch")
            else:
                mismatches.append(f"arr.{fld}: shape_or_value_mismatch {a0.shape}->{a1.shape}")

    # 4. Deformable / flex physics arrays (when present)
    if int(m0.nflex) > 0:
        flex_fields = sorted(
            a for a in dir(m0)
            if (a.startswith("flex_") or a.startswith("flexedge_"))
            and a not in _MJMODEL_FLEX_VISUAL_ONLY_FIELDS
            and not callable(getattr(m0, a, None))
        )
        for fld in flex_fields:
            if not hasattr(m1, fld):
                mismatches.append(f"missing_flex_field:{fld}")
                continue
            a0 = np.asarray(getattr(m0, fld))
            a1 = np.asarray(getattr(m1, fld))
            if a0.dtype == object or a1.dtype == object:
                continue
            checked += 1
            _hash_mjmodel_array(h0, f"flex.{fld}", a0)
            _hash_mjmodel_array(h1, f"flex.{fld}", a1)
            if a0.shape != a1.shape or not np.array_equal(a0, a1):
                mismatches.append(f"flex.{fld}: mismatch")

    # 5. Collision-geom visual-immutability cross-check (contype != 0 or conaffinity != 0):
    #    collision geoms may NEVER have direct geom_rgba or geom material assignment mutated
    #    (editing a shared <material rgba=.../> changes mat_rgba, NOT geom_rgba or material name).
    for gi in range(int(m0.ngeom)):
        is_coll = (int(m0.geom_contype[gi]) != 0) or (int(m0.geom_conaffinity[gi]) != 0)
        if not is_coll:
            continue
        gname = mj.mj_id2name(m0, mj.mjtObj.mjOBJ_GEOM, gi) or f"geom[{gi}]"
        if not np.array_equal(m0.geom_rgba[gi], m1.geom_rgba[gi]):
            mismatches.append(f"collision_geom_rgba:{gname}: {m0.geom_rgba[gi].tolist()} -> {m1.geom_rgba[gi].tolist()}")
        mid0 = int(m0.geom_matid[gi])
        mid1 = int(m1.geom_matid[gi])
        mn0 = mj.mj_id2name(m0, mj.mjtObj.mjOBJ_MATERIAL, mid0) if mid0 >= 0 else None
        mn1 = mj.mj_id2name(m1, mj.mjtObj.mjOBJ_MATERIAL, mid1) if mid1 >= 0 else None
        if mn0 != mn1:
            mismatches.append(f"collision_geom_material:{gname}: {mn0!r} -> {mn1!r}")

    # 5b. Resolved material-name immutability for sites, tendons, and skins
    for count_fld, mat_fld, obj_label in (
        ("nsite", "site_matid", "site"),
        ("ntendon", "tendon_matid", "tendon"),
        ("nskin", "skin_matid", "skin"),
    ):
        if hasattr(m0, count_fld) and hasattr(m0, mat_fld) and hasattr(m1, mat_fld):
            arr0 = getattr(m0, mat_fld)
            arr1 = getattr(m1, mat_fld)
            for idx in range(int(getattr(m0, count_fld))):
                id0, id1 = int(arr0[idx]), int(arr1[idx])
                nm0 = mj.mj_id2name(m0, mj.mjtObj.mjOBJ_MATERIAL, id0) if id0 >= 0 else None
                nm1 = mj.mj_id2name(m1, mj.mjtObj.mjOBJ_MATERIAL, id1) if id1 >= 0 else None
                if nm0 != nm1:
                    mismatches.append(f"{obj_label}_material[{idx}]: {nm0!r} -> {nm1!r}")

    # 6. Camera lock: non-allowed cameras must remain completely unchanged (including intrinsics);
    #    allowed camera (if any) must preserve mode, body, target, projection, and non-fovy intrinsics.
    allowed_cid = (
        mj.mj_name2id(m0, mj.mjtObj.mjOBJ_CAMERA, allowed_cam_name)
        if allowed_cam_name else -1
    )
    all_cam_fields = (
        "cam_mode", "cam_bodyid", "cam_targetbodyid", "cam_pos", "cam_quat", "cam_fovy",
        "cam_ipd", "cam_intrinsic", "cam_sensorsize", "cam_resolution",
        "cam_projection", "cam_orthographic", "cam_distortion",
    )
    allowed_cam_locked_fields = (
        "cam_mode", "cam_bodyid", "cam_targetbodyid",
        "cam_ipd", "cam_intrinsic", "cam_sensorsize", "cam_resolution",
        "cam_projection", "cam_orthographic", "cam_distortion",
    )
    for ci in range(int(m0.ncam)):
        cname = mj.mj_id2name(m0, mj.mjtObj.mjOBJ_CAMERA, ci) or f"cam[{ci}]"
        check_fields = allowed_cam_locked_fields if ci == allowed_cid else all_cam_fields
        for cfld in check_fields:
            if hasattr(m0, cfld) and hasattr(m1, cfld):
                v0 = np.asarray(getattr(m0, cfld)[ci])
                v1 = np.asarray(getattr(m1, cfld)[ci])
                if not np.array_equal(v0, v1):
                    prefix = "allowed_cam_locked" if ci == allowed_cid else "non_allowed_cam"
                    mismatches.append(f"{prefix}.{cname}.{cfld}")

    sha0 = h0.hexdigest()
    sha1 = h1.hexdigest()
    if sha0 != sha1 and not mismatches:
        mismatches.append(f"mjmodel_physics_sha256_mismatch: {sha0} != {sha1}")

    return {
        "ok": len(mismatches) == 0,
        "checked_fields_count": checked,
        "mismatches": mismatches[:30],
        "physics_sha256_before": sha0,
        "physics_sha256_after": sha1,
    }


def _verify_physics_xml_unchanged(
    orig_xml: Path,
    cand_xml: Path,
    allowed_cam_name: str | None,
    allowed_mat_names: set[str] | None,
    allowed_geom_names: set[str] | None,
    *,
    strict_refiner_whitelist: bool = True,
    m_orig: mj.MjModel | None = None,
    m_cand: mj.MjModel | None = None,
) -> tuple[bool, list[str]]:
    """Audit that `cand_xml` differs from `orig_xml` ONLY in strictly whitelisted pure-visual edits.

    Enforces that direct `<geom>` visual edits are ONLY permitted on pure-visual geoms
    (`contype == 0 and conaffinity == 0` verified by BOTH XML `<default>` inheritance and
    compiled `MjModel`), and NEVER inside `<default>` blocks.
    """
    orig_xml = Path(orig_xml)
    cand_xml = Path(cand_xml)
    orig_lex = Path(os.path.abspath(str(orig_xml)))
    cand_lex = Path(os.path.abspath(str(cand_xml)))
    orig_r = orig_lex.resolve(strict=True)
    cand_r = cand_lex.resolve(strict=True)
    orig_root = ET.parse(orig_r).getroot()
    cand_root = ET.parse(cand_r).getroot()
    orig_masks = _collect_default_geom_masks(orig_root, orig_lex.parent)
    cand_masks = _collect_default_geom_masks(cand_root, cand_lex.parent)
    errors: list[str] = []

    light_attrs = _LIGHT_VISUAL_ATTRS if strict_refiner_whitelist else _LIGHT_STANDALONE_VISUAL_ATTRS
    mat_attrs = _MATERIAL_VISUAL_ATTRS if strict_refiner_whitelist else _MATERIAL_STANDALONE_VISUAL_ATTRS
    geom_attrs = _GEOM_VISUAL_ATTRS if strict_refiner_whitelist else _GEOM_STANDALONE_VISUAL_ATTRS

    def _is_pure_visual_geom(eo: ET.Element, ec: ET.Element, inherited_cls: str) -> bool:
        ct0, ca0 = _resolve_geom_mask(eo, inherited_cls, orig_masks)
        ct1, ca1 = _resolve_geom_mask(ec, inherited_cls, cand_masks)
        if ct0 != 0 or ca0 != 0 or ct1 != 0 or ca1 != 0:
            return False
        gname = eo.get("name")
        if gname and m_orig is not None and m_cand is not None:
            gi0 = mj.mj_name2id(m_orig, mj.mjtObj.mjOBJ_GEOM, gname)
            gi1 = mj.mj_name2id(m_cand, mj.mjtObj.mjOBJ_GEOM, gname)
            if gi0 < 0 or gi1 < 0:
                return False
            if (
                int(m_orig.geom_contype[gi0]) != 0
                or int(m_orig.geom_conaffinity[gi0]) != 0
                or int(m_cand.geom_contype[gi1]) != 0
                or int(m_cand.geom_conaffinity[gi1]) != 0
            ):
                return False
        return True

    def _strip_added_visual(
        parent_o: ET.Element,
        parent_c: ET.Element,
        in_default: bool,
    ) -> tuple[list[ET.Element], list[ET.Element]]:
        co = list(parent_o)
        cc = list(parent_c)
        if in_default:
            return co, cc
        if parent_o.tag == "mujoco" and len(cc) == len(co) + 1:
            def _is_pure_headlight_visual(el: ET.Element) -> bool:
                v_ch = list(el)
                return (
                    el.tag == "visual"
                    and not el.attrib
                    and len(v_ch) == 1
                    and v_ch[0].tag == "headlight"
                    and len(list(v_ch[0])) == 0
                    and set(v_ch[0].attrib) <= _HEADLIGHT_VISUAL_ATTRS
                )

            if not any(e.tag == "visual" for e in co) and _is_pure_headlight_visual(cc[0]):
                return co, cc[1:]
            if _is_pure_headlight_visual(cc[-1]):
                return co, cc[:-1]
        if parent_o.tag == "visual" and len(cc) == len(co) + 1:
            if not any(e.tag == "headlight" for e in co) and cc[-1].tag == "headlight":
                if set(cc[-1].attrib) <= _HEADLIGHT_VISUAL_ATTRS and len(list(cc[-1])) == 0:
                    return co, cc[:-1]
        if not strict_refiner_whitelist:
            if parent_o.tag == "asset":
                for el in cc:
                    if el.tag == "texture":
                        if len(list(el)) != 0 or not (set(el.attrib) <= (_TEXTURE_STANDALONE_VISUAL_ATTRS | {"name"})):
                            return co, cc
                    elif el.tag == "material":
                        if len(list(el)) != 0 or not (set(el.attrib) <= (_MATERIAL_STANDALONE_VISUAL_ATTRS | {"name"})):
                            return co, cc
                return (
                    [e for e in co if e.tag not in ("texture", "material")],
                    [e for e in cc if e.tag not in ("texture", "material")],
                )
            if parent_o.tag == "worldbody":
                for el in cc:
                    if el.tag == "light":
                        if len(list(el)) != 0 or not (set(el.attrib) <= (_LIGHT_STANDALONE_VISUAL_ATTRS | {"name"})):
                            return co, cc
                return (
                    [e for e in co if e.tag != "light"],
                    [e for e in cc if e.tag != "light"],
                )
        return co, cc

    def _walk(
        eo: ET.Element,
        ec: ET.Element,
        path: str,
        in_default: bool,
        inherited_cls: str,
        dir_o: Path,
        dir_c: Path,
        vis_pairs: set[tuple[Path, Path, Path, Path]],
    ) -> None:
        if eo.tag != ec.tag:
            errors.append(f"{path}: tag changed {eo.tag} -> {ec.tag}")
            return
        if (eo.text or "").strip() != (ec.text or "").strip():
            errors.append(f"{path}: text changed")
            return
        if (eo.tail or "").strip() != (ec.tail or "").strip():
            errors.append(f"{path}: tail changed")
            return
        cur_in_default = in_default or (eo.tag == "default")
        keys = set(eo.attrib.keys()) | set(ec.attrib.keys())
        for k in sorted(keys):
            vo = eo.attrib.get(k)
            vc = ec.attrib.get(k)
            if vo == vc:
                continue
            ok = False
            if not cur_in_default:
                if eo.tag == "light" and k in light_attrs:
                    ok = True
                elif eo.tag == "headlight" and k in _HEADLIGHT_VISUAL_ATTRS:
                    ok = True
                elif eo.tag == "material" and k in mat_attrs:
                    if (not strict_refiner_whitelist) or (allowed_mat_names is not None and eo.get("name") in allowed_mat_names):
                        ok = True
                elif eo.tag == "geom" and k in geom_attrs:
                    name_ok = (not strict_refiner_whitelist) or (allowed_geom_names is not None and eo.get("name") in allowed_geom_names)
                    if name_ok and _is_pure_visual_geom(eo, ec, inherited_cls):
                        ok = True
                elif eo.tag == "texture":
                    if strict_refiner_whitelist:
                        if eo.get("type") == "skybox" and k in _SKYBOX_VISUAL_ATTRS:
                            ok = True
                    else:
                        if k in _TEXTURE_STANDALONE_VISUAL_ATTRS:
                            ok = True
                elif eo.tag == "camera" and allowed_cam_name and eo.get("name") == allowed_cam_name:
                    if k in _CAMERA_VISUAL_ATTRS or (k in _CAMERA_ORIENT_ATTRS and vc is None):
                        ok = True
            if not ok:
                extra = ""
                if eo.tag == "geom" and k in geom_attrs and not cur_in_default and not _is_pure_visual_geom(eo, ec, inherited_cls):
                    extra = " (collision_geom_immutable)"
                errors.append(f"{path}@{k}: disallowed edit {vo!r} -> {vc!r}{extra}")
                if len(errors) >= 20:
                    return
        # Recursively audit <include> targets when orig & cand resolve to distinct files on disk
        if eo.tag == "include":
            inc_file = eo.get("file")
            if not inc_file:
                errors.append(f"{path}: <include> missing file attribute")
                return
            if inc_file == ec.get("file"):
                inc_o_lex, inc_o = _resolve_include_pair(dir_o, inc_file)
                inc_c_lex, inc_c = _resolve_include_pair(dir_c, inc_file)
                if not inc_o.is_file() or not inc_c.is_file():
                    errors.append(f"{path}: unresolvable <include file={inc_file!r}>")
                    return
                dir_o_next_r = inc_o_lex.parent.resolve(strict=False)
                dir_c_next_r = inc_c_lex.parent.resolve(strict=False)
                if inc_o != inc_c or dir_o_next_r != dir_c_next_r:
                    pair = (inc_o, dir_o_next_r, inc_c, dir_c_next_r)
                    if pair in vis_pairs:
                        errors.append(f"{path}: cyclic <include file={inc_file!r}>")
                        return
                    _walk(
                        ET.parse(inc_o).getroot(),
                        ET.parse(inc_c).getroot(),
                        f"{path}<{inc_file}>",
                        cur_in_default,
                        inherited_cls,
                        inc_o_lex.parent,
                        inc_c_lex.parent,
                        vis_pairs | {pair},
                    )
                    return
        next_cls = (eo.get("childclass") or inherited_cls) if eo.tag in ("body", "frame", "replicate") else inherited_cls
        co, cc = _strip_added_visual(eo, ec, cur_in_default)
        if len(co) != len(cc):
            errors.append(f"{path}: child count changed {len(co)} -> {len(cc)}")
            return
        for i, (a, b) in enumerate(zip(co, cc)):
            _walk(a, b, f"{path}/{a.tag}[{i}]", cur_in_default, next_cls, dir_o, dir_c, vis_pairs)
            if len(errors) >= 20:
                return

    _walk(
        orig_root,
        cand_root,
        "/mujoco",
        False,
        "",
        orig_lex.parent,
        cand_lex.parent,
        {(orig_r, orig_lex.parent.resolve(strict=False), cand_r, cand_lex.parent.resolve(strict=False))},
    )
    return (len(errors) == 0), errors


def verify_physics_lock(
    orig_xml: Path,
    cand_xml: Path,
    *,
    allowed_cam_name: str | None = None,
    allowed_mat_names: set[str] | None = None,
    allowed_geom_names: set[str] | None = None,
    strict_refiner_whitelist: bool = False,
    m_orig: mj.MjModel | None = None,
    fp_orig: str | None = None,
    orig_include_hashes: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Fail-closed 3-layer physics lock verifying ZERO physics drift between `orig_xml` and `cand_xml`.

    Layers (ALL MUST pass):
      1. Canonical Physics XML Fingerprint (SHA-256 exact match).
      2. Compiled MuJoCo `MjModel` dynamic core physics arrays/options zero-drift check.
      3. Strict pure-visual XML whitelist (materials, textures, lights, headlight, bounded
         camera, and pure-visual geoms `contype==0 and conaffinity==0` only), plus shared
         `<include>` byte-immutability check when `orig_include_hashes` baseline is provided.
      4. Strict camera micro-alignment bounds when `allowed_cam_name` is specified.
    """
    orig_xml = Path(orig_xml)
    cand_xml = Path(cand_xml)
    errors: list[str] = []

    # Shared-include immutable baseline verification (catches in-place edits to symlinked/shared includes)
    include_integrity_ok = True
    if orig_include_hashes is not None:
        try:
            cand_inc_hashes = snapshot_include_hashes(cand_xml)
            for inc_path_s, orig_h in sorted(orig_include_hashes.items()):
                cand_h = cand_inc_hashes.get(inc_path_s)
                if cand_h is None:
                    # Only flag missing if cand didn't move to a distinct copy audited by Layer 3;
                    # verify whether the original file itself was tampered in-place.
                    p_orig = Path(inc_path_s)
                    if (not p_orig.is_file()) or (hashlib.sha256(p_orig.read_bytes()).hexdigest() != orig_h):
                        include_integrity_ok = False
                        errors.append(f"shared_include_modified_in_place:{inc_path_s}")
                elif cand_h != orig_h:
                    include_integrity_ok = False
                    errors.append(f"shared_include_modified_in_place:{inc_path_s}")
        except Exception as exc:
            include_integrity_ok = False
            errors.append(f"shared_include_snapshot_error: {type(exc).__name__}: {exc}")

    # Layer 1: Canonical Physics XML Fingerprint
    fp_before: str | None = fp_orig
    fp_after: str | None = None
    fp_match = False
    try:
        if fp_before is None:
            fp_before = compute_canonical_physics_fingerprint(orig_xml)
        fp_after = compute_canonical_physics_fingerprint(cand_xml)
        fp_match = bool(fp_before == fp_after)
        if not fp_match:
            errors.append(f"canonical_physics_fingerprint_mismatch: {fp_before[:16]} != {fp_after[:16]}")
    except Exception as exc:
        errors.append(f"canonical_physics_fingerprint_error: {type(exc).__name__}: {exc}")

    # Layer 2: Compiled MuJoCo MjModel core physics zero-drift lock
    m0: mj.MjModel | None = m_orig
    m1: mj.MjModel | None = None
    mj_res: dict[str, Any]
    try:
        if m0 is None:
            m0 = mj.MjModel.from_xml_path(str(orig_xml))
        m1 = mj.MjModel.from_xml_path(str(cand_xml))
        mj_res = verify_mjmodel_physics_invariance(
            orig_xml, cand_xml, allowed_cam_name=allowed_cam_name, m_orig=m0, m_cand=m1,
        )
    except Exception as exc:
        mj_res = {
            "ok": False,
            "checked_fields_count": 0,
            "mismatches": [f"mjmodel_compile_error: {type(exc).__name__}: {exc}"],
            "physics_sha256_before": None,
            "physics_sha256_after": None,
        }
    mj_ok = bool(mj_res.get("ok", False))
    if not mj_ok:
        for mm in (mj_res.get("mismatches") or []):
            errors.append(f"mjmodel:{mm}")

    # Layer 3: Strict pure-visual XML whitelist (with compiled MjModel geom mask cross-check)
    wl_ok = False
    wl_errs: list[str] = []
    try:
        wl_ok, wl_errs = _verify_physics_xml_unchanged(
            orig_xml,
            cand_xml,
            allowed_cam_name=allowed_cam_name,
            allowed_mat_names=allowed_mat_names,
            allowed_geom_names=allowed_geom_names,
            strict_refiner_whitelist=strict_refiner_whitelist,
            m_orig=m0,
            m_cand=m1,
        )
        if not wl_ok:
            errors.extend(wl_errs)
    except Exception as exc:
        wl_errs = [f"xml_whitelist_error: {type(exc).__name__}: {exc}"]
        errors.extend(wl_errs)

    # Layer 4 (when allowed_cam_name is specified): enforce strict micro-alignment bounds
    cam_bounds_ok = True
    cam_bounds_delta: dict[str, float] = {"dfovy_deg": 0.0, "dpos_m": 0.0, "drot_deg": 0.0}
    if allowed_cam_name:
        try:
            cam_bounds_ok, cam_bounds_delta = _verify_camera_bounds_reloaded(
                orig_xml, cand_xml, allowed_cam_name, m_orig=m0, m_cand=m1
            )
            if not cam_bounds_ok:
                errors.append(f"camera_bounds_exceeded:{allowed_cam_name}:{cam_bounds_delta}")
        except Exception as exc:
            cam_bounds_ok = False
            errors.append(f"camera_bounds_error: {type(exc).__name__}: {exc}")

    passed = bool(fp_match and mj_ok and wl_ok and cam_bounds_ok and include_integrity_ok and len(errors) == 0)
    return {
        "passed": passed,
        "physics_unchanged": passed,
        "canonical_physics_fingerprint_before": fp_before,
        "canonical_physics_fingerprint_after": fp_after,
        "canonical_fingerprint_match": fp_match,
        "mjmodel_invariance_ok": mj_ok,
        "mjmodel_physics_sha256_before": mj_res.get("physics_sha256_before"),
        "mjmodel_physics_sha256_after": mj_res.get("physics_sha256_after"),
        "mjmodel_checked_fields_count": int(mj_res.get("checked_fields_count", 0)),
        "mjmodel_mismatches": list(mj_res.get("mismatches") or []),
        "xml_whitelist_ok": wl_ok,
        "xml_whitelist_errors": wl_errs,
        "include_integrity_ok": include_integrity_ok,
        "cam_bounds_ok": cam_bounds_ok,
        "cam_bounds_delta": cam_bounds_delta,
        "errors": errors[:30],
    }


def _verify_camera_bounds_reloaded(
    orig_xml: Path,
    cand_xml: Path,
    cam_name: str | None,
    *,
    m_orig: mj.MjModel | None = None,
    m_cand: mj.MjModel | None = None,
) -> tuple[bool, dict[str, float]]:
    if not cam_name:
        return True, {"dfovy_deg": 0.0, "dpos_m": 0.0, "drot_deg": 0.0}
    m0 = m_orig if m_orig is not None else mj.MjModel.from_xml_path(str(orig_xml))
    m1 = m_cand if m_cand is not None else mj.MjModel.from_xml_path(str(cand_xml))
    c0 = mj.mj_name2id(m0, mj.mjtObj.mjOBJ_CAMERA, cam_name)
    c1 = mj.mj_name2id(m1, mj.mjtObj.mjOBJ_CAMERA, cam_name)
    if c0 < 0 or c1 < 0:
        return False, {"dfovy_deg": 999.0, "dpos_m": 999.0, "drot_deg": 999.0}
    dfovy = abs(float(m1.cam_fovy[c1] - m0.cam_fovy[c0]))
    dpos = float(np.linalg.norm(m1.cam_pos[c1] - m0.cam_pos[c0]))
    r0 = np.zeros(9, dtype=np.float64)
    r1 = np.zeros(9, dtype=np.float64)
    mj.mju_quat2Mat(r0, m0.cam_quat[c0])
    mj.mju_quat2Mat(r1, m1.cam_quat[c1])
    tr = float(np.clip((np.trace(r0.reshape(3, 3).T @ r1.reshape(3, 3)) - 1.0) * 0.5, -1.0, 1.0))
    drot = math.degrees(math.acos(tr))
    ok = bool(dfovy <= MAX_CAM_FOVY_DEG + 1e-3 and dpos <= MAX_CAM_POS_M + 1e-5 and drot <= MAX_CAM_ROT_DEG + 1e-3)
    return ok, {"dfovy_deg": round(dfovy, 4), "dpos_m": round(dpos, 6), "drot_deg": round(drot, 4)}


def _check_acceptance_gate(
    before_raw: dict[str, Any],
    after_raw: dict[str, Any],
    phys: dict[str, Any],
    physics_unchanged: bool,
    enable_rolling_friction: bool = False,
    cam_bounds_ok: bool = True,
) -> tuple[bool, list[str]]:
    del enable_rolling_friction  # v2.5 hard lock: NO bypass of physics invariance is ever permitted
    reasons: list[str] = []
    if not phys.get("ok", False):
        reasons.append(f"idle_gravity_failed({phys})")
    if not physics_unchanged:
        reasons.append("physics_lock_failed")
    if not cam_bounds_ok:
        reasons.append("camera_bounds_exceeded")

    d_de = float(after_raw["delta_e"] - before_raw["delta_e"])
    d_ssim = float(after_raw["ssim"] - before_raw["ssim"])
    d_ef1 = float(after_raw["edge_f1"] - before_raw["edge_f1"])

    lab_improved = (d_de < -0.005) or (d_de <= 1e-9 and (d_ssim >= 0.002 or d_ef1 >= 0.005))
    if not lab_improved:
        reasons.append(f"lab_not_improved(d_delta_e={d_de:+.4f})")
    if d_ef1 < -0.005:
        reasons.append(f"edge_f1_regressed(d_edge_f1={d_ef1:+.4f} < -0.005)")
    if d_ssim < -1e-5:
        reasons.append(f"ssim_regressed(d_ssim={d_ssim:+.5f} < 0)")

    return (len(reasons) == 0), reasons


def refine_scene(
    scene_xml: Path,
    real_video: Path,
    out_dir: Path,
    keyframe: str = "stand",
    tune_camera: bool = True,
    enable_rolling_friction: bool = False,
    render_width: int | None = None,
    render_height: int | None = None,
) -> dict[str, Any]:
    """Run pre-freeze visual refinement with strict 3-layer fail-closed physics lock & metric rollback gate."""
    rolling_friction_requested = bool(enable_rolling_friction)
    if rolling_friction_requested:
        msg = (
            "[visual_refiner] WARNING: enable_rolling_friction / --enable-rolling-friction is deprecated "
            "and blocked by the v2.5 hard physics lock. Visual refinement is strictly pure-visual "
            "(physics_unchanged=True enforced unconditionally)."
        )
        warnings.warn(msg, DeprecationWarning, stacklevel=2)
        print(msg, file=sys.stderr, flush=True)

    scene_xml = Path(scene_xml)
    real_video = Path(real_video)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    real_t0 = _decode_first_frame_bgr(real_video)

    if render_width is not None and render_height is not None:
        eval_w, eval_h = int(render_width), int(render_height)
    else:
        eval_w, eval_h = _matched_render_size(real_t0, max_dim=640)

    opt_w, opt_h = _matched_render_size(real_t0, max_dim=256)

    scene_xml_r = scene_xml.resolve()
    cand_xml = out_dir / "refined_candidate.xml"
    if cand_xml.is_symlink():
        cand_xml.unlink()
    if cand_xml.resolve(strict=False) == scene_xml_r:
        raise ValueError(f"Refusing to overwrite input scene_xml: {cand_xml} resolves to {scene_xml_r}")
    orig_xml_bytes = scene_xml_r.read_bytes()
    _stage_out_dir_links(scene_xml, out_dir, {"refined_candidate.xml", "refined_candidate.xml.tmp", "refine_report.json"})

    # Baseline full-quality render, physics model, and Canonical Physics XML Fingerprint
    sim_before = render_main(scene_xml, keyframe=keyframe, width=eval_w, height=eval_h)
    raw_before = _compute_official_metrics_raw(real_t0, sim_before)
    gap_before = _round_metrics(raw_before)

    fp_before = compute_canonical_physics_fingerprint(scene_xml)
    orig_include_hashes = snapshot_include_hashes(scene_xml)
    m_base = mj.MjModel.from_xml_path(str(scene_xml))
    cam_name = _select_main_camera_name(m_base)
    robot_bodies, free_bodies = _classify_non_static_bodies(m_base)
    xml_root = ET.parse(scene_xml).getroot()
    xml_idx = _index_xml_elements(xml_root)

    # Stage A: optional bounded camera micro-alignment
    cam_delta = np.zeros(7, dtype=np.float64)
    cam_info: dict[str, Any] = {"skipped": not tune_camera}
    if tune_camera and cam_name and cam_name in xml_idx["cameras"]:
        cam_delta, cam_info = _optimize_camera_pose(
            scene_xml, keyframe, cam_name, real_t0, opt_w, opt_h, robot_bodies,
            cam_el=xml_idx["cameras"][cam_name],
        )

    # Stages B+C: linear-basis 3-channel lighting + segmented non-robot static surface albedo
    fit = _optimize_lighting_and_surfaces(
        scene_xml, keyframe, cam_name, cam_delta, real_t0, opt_w, opt_h,
        robot_bodies, free_bodies, xml_idx,
    )

    allowed_mats = {sf["name"] for sf in fit["surfaces"] if sf["kind"] == "mat"}
    allowed_geoms = {sf["name"] for sf in fit["surfaces"] if sf["kind"] == "geom"}

    # Fallback ladder: full -> camera + damped photo -> camera-only -> photo-only -> damped photo
    trials: list[tuple[str, np.ndarray, float]] = [("full", cam_delta, 1.0)]
    if np.any(cam_delta != 0.0):
        trials.append(("cam_damped_0.6", cam_delta, 0.6))
        trials.append(("cam_damped_0.3", cam_delta, 0.3))
        trials.append(("cam_only", cam_delta, 0.0))
        trials.append(("photo_only_no_cam", np.zeros(7, dtype=np.float64), 1.0))
    trials.append(("photo_damped_0.6", np.zeros(7, dtype=np.float64), 0.6))
    trials.append(("photo_damped_0.3", np.zeros(7, dtype=np.float64), 0.3))

    accepted = False
    chosen_trial = "rollback"
    chosen_changes: dict[str, Any] = {}
    chosen_raw_after = copy.deepcopy(raw_before)
    chosen_phys: dict[str, Any] = {"ok": True, "skipped": True}
    chosen_phys_unchanged = True
    chosen_audit_errs: list[str] = []
    chosen_lock_report: dict[str, Any] = {}
    trial_logs: list[dict[str, Any]] = []
    last_reasons: list[str] = []
    cached_phys_locked: dict[str, Any] | None = None

    try:
        for label, c_delta, damp in trials:
            changes = _write_candidate_xml(
                scene_xml, cand_xml, cam_name, c_delta, fit,
                damp=damp, enable_rolling_friction=False,
            )
            eff_cam_name = cam_name if (tune_camera and np.any(c_delta != 0.0)) else None
            lock_res = verify_physics_lock(
                scene_xml,
                cand_xml,
                allowed_cam_name=eff_cam_name,
                allowed_mat_names=allowed_mats,
                allowed_geom_names=allowed_geoms,
                strict_refiner_whitelist=True,
                m_orig=m_base,
                fp_orig=fp_before,
                orig_include_hashes=orig_include_hashes,
            )
            phys_ok_lock = bool(lock_res["passed"])
            audit_errs = list(lock_res["errors"])
            cam_ok = bool(lock_res.get("cam_bounds_ok", True))

            if not phys_ok_lock:
                # Fail-closed immediately before rendering/accepting any physics-mutated candidate
                raw_after = copy.deepcopy(raw_before)
                phys = {"ok": False, "skipped_due_to_physics_lock": True}
                gate_ok, reasons = False, ["physics_lock_failed"]
            else:
                sim_after = render_main(cand_xml, keyframe=keyframe, width=eval_w, height=eval_h)
                raw_after = _compute_official_metrics_raw(real_t0, sim_after)

                # Quick check visual metrics before spending time on 2.0s physics rollout (always run before accepting)
                vis_ok, vis_reasons = _check_acceptance_gate(
                    raw_before, raw_after, {"ok": True}, phys_ok_lock, False, cam_bounds_ok=cam_ok,
                )
                if vis_ok:
                    if cached_phys_locked is not None:
                        phys = cached_phys_locked
                    else:
                        phys = idle_gravity_check(cand_xml, keyframe=keyframe, seconds=2.0)
                        cached_phys_locked = phys
                    gate_ok, reasons = _check_acceptance_gate(
                        raw_before, raw_after, phys, phys_ok_lock, False, cam_bounds_ok=cam_ok,
                    )
                else:
                    phys = {"ok": False, "skipped_due_to_visual_gate": True}
                    gate_ok, reasons = False, vis_reasons

            trial_logs.append({
                "label": label,
                "damp": damp,
                "cam_delta": [round(float(v), 5) for v in c_delta],
                "metrics": _round_metrics(raw_after),
                "physics_unchanged": phys_ok_lock,
                "canonical_fingerprint_match": bool(lock_res["canonical_fingerprint_match"]),
                "mjmodel_invariance_ok": bool(lock_res["mjmodel_invariance_ok"]),
                "xml_whitelist_ok": bool(lock_res["xml_whitelist_ok"]),
                "physics_audit_errors": audit_errs[:10],
                "gate_ok": gate_ok,
                "reasons": reasons,
            })
            last_reasons = reasons

            if gate_ok:
                accepted = True
                chosen_trial = label
                chosen_changes = changes
                chosen_raw_after = raw_after
                chosen_phys = phys
                chosen_phys_unchanged = phys_ok_lock
                chosen_audit_errs = audit_errs
                chosen_lock_report = lock_res
                break
    except Exception:
        _atomic_write_bytes(cand_xml, orig_xml_bytes)
        raise

    rolled_back = False
    if not accepted:
        _atomic_write_bytes(cand_xml, orig_xml_bytes)
        rolled_back = True
        chosen_raw_after = raw_before
        chosen_phys = idle_gravity_check(cand_xml, keyframe=keyframe, seconds=2.0)
        chosen_lock_report = verify_physics_lock(
            scene_xml,
            cand_xml,
            allowed_cam_name=None,
            allowed_mat_names=set(),
            allowed_geom_names=set(),
            strict_refiner_whitelist=True,
            m_orig=m_base,
            fp_orig=fp_before,
            orig_include_hashes=orig_include_hashes,
        )
        chosen_phys_unchanged = bool(chosen_lock_report["passed"])
        chosen_audit_errs = list(chosen_lock_report["errors"])

    wb_opt = fit["x_opt"][0:3]
    report = {
        "render_wh": [eval_w, eval_h],
        "opt_wh": [opt_w, opt_h],
        "camera": cam_name,
        "before": gap_before,
        "after": _round_metrics(chosen_raw_after),
        "delta": {
            "ssim": round(float(chosen_raw_after["ssim"] - raw_before["ssim"]), 4),
            "edge_f1": round(float(chosen_raw_after["edge_f1"] - raw_before["edge_f1"]), 4),
            "delta_e": round(float(chosen_raw_after["delta_e"] - raw_before["delta_e"]), 3),
            "tone_distance": round(float(chosen_raw_after["tone_distance"] - raw_before["tone_distance"]), 3),
            "chromatic_distance": round(float(chosen_raw_after["chromatic_distance"] - raw_before["chromatic_distance"]), 3),
        },
        "lum_scale": round(float(wb_opt.mean()), 4),
        "white_balance_rgb": [round(float(v), 4) for v in wb_opt],
        "camera_alignment": cam_info,
        "tunable_surfaces": [
            {"kind": sf["kind"], "name": sf["name"], "area_frac": sf["frac"]}
            for sf in fit["surfaces"]
        ],
        "surrogate_loss": {"before": fit["loss_before"], "after": fit["loss_after"]},
        "chosen_trial": chosen_trial,
        "xml_changes": chosen_changes,
        "physics_unchanged": chosen_phys_unchanged,
        "physics_audit_errors": chosen_audit_errs,
        "physics_lock": chosen_lock_report,
        "canonical_physics_fingerprint_before": chosen_lock_report.get("canonical_physics_fingerprint_before", fp_before),
        "canonical_physics_fingerprint_after": chosen_lock_report.get("canonical_physics_fingerprint_after"),
        "enable_rolling_friction": False,
        "rolling_friction_requested": rolling_friction_requested,
        "rolling_friction_blocked_by_physics_lock": rolling_friction_requested,
        "idle_check": chosen_phys,
        "accepted": accepted,
        "rolled_back": rolled_back,
        "reject_reasons": [] if accepted else last_reasons,
        "trials": trial_logs,
        "candidate_xml": str(cand_xml),
    }
    try:
        _atomic_write_bytes(out_dir / "refine_report.json", (json.dumps(report, indent=2) + "\n").encode("utf-8"))
    except Exception:
        _atomic_write_bytes(cand_xml, orig_xml_bytes)
        raise
    return report


def _measure_view_exposure_stats(bgr: np.ndarray) -> dict[str, float]:
    """Compute concise perceptual brightness, contrast, shadow, and overexposure metrics for a BGR render."""
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float64)
    lab = cv2.cvtColor(rgb.astype(np.float32) / 255.0, cv2.COLOR_RGB2LAB)
    l_ch = lab[:, :, 0]
    mx = rgb.max(axis=2)
    h, w = gray.shape
    y0, y1 = int(h * 0.20), max(int(h * 0.20) + 1, int(h * 0.80))
    x0, x1 = int(w * 0.20), max(int(w * 0.20) + 1, int(w * 0.80))
    roi_l = l_ch[y0:y1, x0:x1]
    return {
        "L_mean": round(float(l_ch.mean()), 3),
        "L_median": round(float(np.median(l_ch)), 3),
        "L_std": round(float(l_ch.std()), 3),
        "roi_L_mean": round(float(roi_l.mean()), 3),
        "roi_L_std": round(float(roi_l.std()), 3),
        "gray_mean": round(float(gray.mean()), 2),
        "p05_gray": round(float(np.percentile(gray, 5)), 1),
        "p50_gray": round(float(np.percentile(gray, 50)), 1),
        "p95_gray": round(float(np.percentile(gray, 95)), 1),
        "dark_lt40_pct": round(float((gray < 40.0).mean() * 100.0), 2),
        "overexp_ge250_pct": round(float((mx >= 250).mean() * 100.0), 2),
    }


def _plan_material_pbr_polish(
    m: mj.MjModel,
    xml_idx: dict[str, Any],
    robot_bodies: set[int],
    free_bodies: set[int],
) -> dict[str, dict[str, str]]:
    """Plan pure-visual `<material>` specular/shininess/reflectance micro-polish (NEVER modifies rgba/textures).

    Categorizes materials strictly from MuJoCo kinematics (articulated robot links, free-joint
    manipulated objects, static tabletop/room surfaces) without any scene or object-name hardcoding.
    """
    mat_uses: dict[int, set[str]] = {}
    for gi in range(int(m.ngeom)):
        mid = int(m.geom_matid[gi])
        if mid < 0:
            continue
        bid = int(m.geom_bodyid[gi])
        cat = "robot" if bid in robot_bodies else ("free" if bid in free_bodies else "static")
        mat_uses.setdefault(mid, set()).add(cat)

    edits: dict[str, dict[str, str]] = {}
    for mname, mel in xml_idx["materials"].items():
        mid = mj.mj_name2id(m, mj.mjtObj.mjOBJ_MATERIAL, mname)
        if mid < 0:
            continue
        uses = mat_uses.get(mid)
        if not uses:
            continue
        rgba = np.asarray(m.mat_rgba[mid], dtype=np.float64)
        # Skip ALL transparent/translucent (alpha < 1.0) and emissive (emission > 0.0) materials
        if float(rgba[3]) < 1.0 - 1e-4:
            continue
        if float(m.mat_emission[mid]) > 1e-4:
            continue

        orig_spec = float(m.mat_specular[mid])
        orig_shin = float(m.mat_shininess[mid])
        orig_refl = float(m.mat_reflectance[mid])
        has_tex = bool(np.any(np.asarray(m.mat_texid[mid]) >= 0)) if hasattr(m, "mat_texid") else False
        luma = float(0.2126 * rgba[0] + 0.7152 * rgba[1] + 0.0722 * rgba[2])

        new_spec, new_shin, new_refl = orig_spec, orig_shin, orig_refl
        if uses == {"robot"}:
            # Preserve dark matte rubber/glove finishes; give satin-metal crispness to articulated links
            if luma < 0.08 and orig_spec <= 0.14:
                new_spec = float(np.clip(orig_spec, 0.06, 0.14))
                new_shin = float(np.clip(orig_shin, 0.14, 0.28))
                new_refl = min(orig_refl, 0.02)
            else:
                new_spec = float(np.clip(orig_spec, 0.30, 0.52))
                new_shin = float(np.clip(orig_shin, 0.36, 0.62))
                new_refl = min(orig_refl, 0.06)
        elif "free" in uses:
            # Manipulated objects: preserve natural matte cloth/cardboard while giving opaque
            # rigid/ceramic/colored objects crisp 3D highlights without harsh plastic blowout
            if has_tex and orig_spec <= 0.06 and orig_shin <= 0.12:
                new_spec = max(orig_spec, 0.08)
                new_shin = max(orig_shin, 0.14)
                new_refl = min(orig_refl, 0.02)
            else:
                new_spec = float(np.clip(orig_spec, 0.22, 0.55))
                new_shin = float(np.clip(orig_shin, 0.28, 0.65))
                new_refl = min(orig_refl, 0.06)
        else:
            # Static tabletop/wall/room surfaces: eliminate distracting glare/mirror washout
            if has_tex and orig_spec <= 0.10:
                new_spec = min(orig_spec, 0.08)
                new_shin = min(orig_shin, 0.16)
                new_refl = min(orig_refl, 0.01)
            else:
                new_spec = min(orig_spec, 0.20)
                new_shin = min(orig_shin, 0.32)
                new_refl = min(orig_refl, 0.02)

        attr_upd: dict[str, str] = {}
        if abs(new_spec - orig_spec) > 0.015:
            attr_upd["specular"] = f"{new_spec:.4f}"
        if abs(new_shin - orig_shin) > 0.015:
            attr_upd["shininess"] = f"{new_shin:.4f}"
        if abs(new_refl - orig_refl) > 0.005:
            attr_upd["reflectance"] = f"{new_refl:.4f}"
        if attr_upd:
            edits[mname] = attr_upd
    return edits


def _render_camera_bgr(m: mj.MjModel, d: mj.MjData, cam_name: str | None, width: int, height: int) -> np.ndarray:
    _ensure_offscreen(m, width, height)
    with mj.Renderer(m, height=height, width=width) as r:
        mj.mj_camlight(m, d)
        if cam_name is not None:
            r.update_scene(d, camera=cam_name)
        else:
            r.update_scene(d)
        rgb = r.render().copy()
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


def _path_identities(path: Path) -> set[Path]:
    """Return lexical, parent-resolved, and fully-resolved Path identities without mutating the filesystem."""
    p = Path(path)
    out: set[Path] = {Path(os.path.abspath(str(p)))}
    try:
        out.add(p.parent.resolve(strict=False) / p.name)
    except OSError:
        pass
    try:
        out.add(p.resolve(strict=False))
    except OSError:
        pass
    return out


def _assert_safe_output_path(
    target: Path,
    *,
    label: str,
    protected: list[tuple[str, Path]],
    protected_dirs: list[tuple[str, Path]] = (),
) -> None:
    """Fail-closed validation ensuring `target` cannot overwrite/delete any protected input, include, asset, or asset dir descendant."""
    target = Path(target)
    if target.exists() and target.is_dir():
        raise ValueError(f"{label} must be a file path, not a directory: {target}")
    target_ids = _path_identities(target)
    for prot_label, prot_path in protected:
        prot_p = Path(prot_path)
        if target_ids & _path_identities(prot_p):
            raise ValueError(f"Refusing to write {label} ({target}) over {prot_label} ({prot_p})")
        if target.exists() and prot_p.exists():
            try:
                if os.path.samefile(target, prot_p):
                    raise ValueError(f"Refusing to write {label} ({target}) over {prot_label} ({prot_p})")
            except OSError:
                pass
    for dir_label, dir_path in protected_dirs:
        dir_ids = _path_identities(dir_path)
        for tid in target_ids:
            if tid in dir_ids or any(did in tid.parents for did in dir_ids):
                raise ValueError(f"Refusing to write {label} ({target}) inside {dir_label} ({dir_path})")


def _collect_protected_sibling_assets(
    scene_xml_r: Path,
    out_dir: Path,
    orig_inc_hashes: dict[str, str] | None = None,
    *,
    scene_xml_lex: Path | None = None,
) -> tuple[list[tuple[str, Path]], list[tuple[str, Path]]]:
    """Collect BOTH source and staged asset files and asset directories that must never be overwritten."""
    src_dir = scene_xml_r.parent
    src_lex_dir = Path(os.path.abspath(str(scene_xml_lex))).parent if scene_xml_lex is not None else src_dir
    out_dir_r = out_dir.resolve(strict=False)
    prot_files: list[tuple[str, Path]] = []
    prot_dirs: list[tuple[str, Path]] = []
    non_xml_exts = _SIBLING_ASSET_EXTS - {".xml"}

    def _add_asset_dir(tag_lbl: str, d_src: Path, d_out: Path | None = None) -> None:
        prot_dirs.append((f"source {tag_lbl}", d_src))
        if d_out is not None and d_out != d_src:
            prot_dirs.append((f"staged {tag_lbl}", d_out))

    for base_sib_dir in dict.fromkeys([src_dir, src_lex_dir]):
        if not base_sib_dir.is_dir():
            continue
        for sub in ("assets", "menagerie", "textures", "meshes"):
            if (base_sib_dir / sub).is_dir():
                _add_asset_dir(f"asset dir '{sub}'", base_sib_dir / sub, out_dir / sub if base_sib_dir != out_dir_r else None)
        for sib in base_sib_dir.iterdir():
            if sib.resolve(strict=False) == scene_xml_r:
                continue
            if sib.is_dir() and sib.name.startswith("_room_furnish_"):
                _add_asset_dir(f"asset dir '{sib.name}'", sib, out_dir / sib.name if base_sib_dir != out_dir_r else None)
            elif sib.is_file() and sib.suffix.lower() in non_xml_exts:
                prot_files.append((f"source sibling asset '{sib.name}'", sib))
                if base_sib_dir != out_dir_r:
                    prot_files.append((f"staged sibling asset '{sib.name}'", out_dir / sib.name))
    ref_top_dirs, ref_top_files = _collect_referenced_top_entries(scene_xml_lex if scene_xml_lex is not None else scene_xml_r)
    src_lex_r = src_lex_dir.resolve(strict=False)
    for rsub in ref_top_dirs:
        if (src_lex_dir / rsub).is_dir():
            _add_asset_dir(f"referenced dir '{rsub}'", src_lex_dir / rsub, out_dir / rsub if src_lex_r != out_dir_r else None)
    for rfn in ref_top_files:
        if (src_lex_dir / rfn).is_file():
            prot_files.append((f"source referenced file '{rfn}'", src_lex_dir / rfn))
            if src_lex_r != out_dir_r:
                prot_files.append((f"staged referenced file '{rfn}'", out_dir / rfn))
    if orig_inc_hashes:
        for inc_str in orig_inc_hashes:
            inc_p = Path(inc_str)
            for base_s in dict.fromkeys([src_dir, src_lex_dir, src_lex_r]):
                if base_s == out_dir_r:
                    continue
                try:
                    rel = inc_p.relative_to(base_s)
                    prot_files.append((f"staged include '{rel}'", out_dir / rel))
                except ValueError:
                    pass

    # Recursively traverse `scene_xml`, every reachable <include>, and every attached <model file="...">
    # sub-model preserving LEXICAL parent directories (matching MuJoCo's lexical path base for symlinks)
    # while using resolved identities for alias/cycle detection, global <compiler>, and strippath ('/' & '\').
    _ASSET_FILE_ATTRS = ("file", "fileright", "fileleft", "fileup", "filedown", "filefront", "fileback")

    def _mujoco_basename(p_str: str) -> str:
        idx = max(p_str.rfind("/"), p_str.rfind("\\"))
        return p_str[idx + 1:] if idx >= 0 else p_str

    def _protect_file_and_staged(lbl: str, fp: Path) -> None:
        prot_files.append((lbl, fp))
        if src_dir != out_dir_r:
            for base_src, cand_fp in ((src_dir, fp.resolve(strict=False)), (src_lex_dir, Path(os.path.abspath(str(fp))))):
                try:
                    rel_f = cand_fp.relative_to(base_src)
                    prot_files.append((f"staged {lbl}", out_dir / rel_f))
                except ValueError:
                    pass

    visited_models: set[tuple[Path, Path]] = set()

    def _collect_model_unit(model_xml_lex: Path, is_root: bool = False) -> None:
        m_lex = Path(os.path.abspath(str(model_xml_lex)))
        m_r = model_xml_lex.resolve(strict=False)
        if not m_r.is_file():
            return
        m_key = (m_lex.parent, m_r)
        if m_key in visited_models:
            return
        visited_models.add(m_key)
        if not is_root:
            _protect_file_and_staged(f"attached model '{m_lex.name}'", m_lex)
            if m_r != m_lex:
                _protect_file_and_staged(f"attached model '{m_r.name}'", m_r)
        model_dirs = list(dict.fromkeys([m_lex.parent, m_r.parent]))

        # Gather model XML + all transitively reachable <include> XML files (preserving lexical base dir!)
        unit_xmls: list[tuple[Path, Path]] = []
        seen_unit_xmls: set[tuple[Path, Path]] = set()

        def _walk_unit_includes(cur_xf_lex: Path) -> None:
            xf_lex = Path(os.path.abspath(str(cur_xf_lex)))
            xf_r = cur_xf_lex.resolve(strict=False)
            if not xf_r.is_file():
                return
            x_key = (xf_lex.parent, xf_r)
            if x_key in seen_unit_xmls:
                return
            seen_unit_xmls.add(x_key)
            unit_xmls.append((xf_lex, xf_r))
            if xf_r != scene_xml_r:
                _protect_file_and_staged(f"included XML '{xf_lex.name}'", xf_lex)
                if xf_r != xf_lex:
                    _protect_file_and_staged(f"included XML '{xf_r.name}'", xf_r)
            try:
                xr_i = ET.parse(xf_r).getroot()
            except Exception:
                return
            for inc_el in xr_i.iter("include"):
                inc_raw = inc_el.get("file")
                if not inc_raw:
                    continue
                inc_cands = [inc_raw]
                if "\\" in inc_raw:
                    inc_cands.append(inc_raw.replace("\\", "/"))
                for base_inc in dict.fromkeys([xf_lex.parent, xf_r.parent]):
                    for ic in inc_cands:
                        inc_lex = Path(os.path.abspath(str(Path(ic) if Path(ic).is_absolute() else (base_inc / ic))))
                        if inc_lex.is_file():
                            _walk_unit_includes(inc_lex)

        _walk_unit_includes(m_lex)
        if is_root and orig_inc_hashes:
            for inc_str in orig_inc_hashes:
                _walk_unit_includes(Path(inc_str))

        # Pass 1: collect ALL <compiler assetdir/meshdir/texturedir/strippath> globally within this model unit
        parsed_xmls: list[tuple[Path, Path, ET.Element]] = []
        unit_comp_dirs: dict[str, list[Path]] = {"assetdir": [], "meshdir": [], "texturedir": []}
        seen_comp_dirs: dict[str, set[Path]] = {"assetdir": set(), "meshdir": set(), "texturedir": set()}
        unit_strippath = False

        for xf_lex, xf_r in unit_xmls:
            try:
                xr = ET.parse(xf_r).getroot()
            except Exception:
                continue
            parsed_xmls.append((xf_lex, xf_r, xr))
            anchor_dirs = list(dict.fromkeys([*model_dirs, xf_lex.parent, xf_r.parent, src_dir, src_lex_dir]))
            for xc in xr.findall(".//compiler"):
                if (xc.get("strippath") or "").strip().lower() == "true":
                    unit_strippath = True
                for dk in ("assetdir", "meshdir", "texturedir"):
                    dv_raw = xc.get(dk)
                    if not dv_raw:
                        continue
                    dv_cands = [dv_raw]
                    if dv_raw.strip() and dv_raw.strip() != dv_raw:
                        dv_cands.append(dv_raw.strip())
                    if "\\" in dv_raw and dv_raw.replace("\\", "/") not in dv_cands:
                        dv_cands.append(dv_raw.replace("\\", "/"))
                    for dv in dv_cands:
                        for base_d in anchor_dirs:
                            dp_lex = Path(os.path.abspath(str(Path(dv) if Path(dv).is_absolute() else (base_d / dv))))
                            dp_r = dp_lex.resolve(strict=False)
                            for dp_cand in dict.fromkeys([dp_lex, dp_r]):
                                if dp_cand not in seen_comp_dirs[dk]:
                                    seen_comp_dirs[dk].add(dp_cand)
                                    unit_comp_dirs[dk].append(dp_cand)
                            if dp_lex.is_dir():
                                is_ancestor_or_eq = any(
                                    (dp_c == anc) or (dp_c in anc.parents)
                                    for dp_c in (dp_lex, dp_r)
                                    for anc in anchor_dirs
                                )
                                if not is_ancestor_or_eq:
                                    staged_dp: Path | None = None
                                    if src_dir != out_dir_r:
                                        for base_s, cand_d in ((src_dir, dp_r), (src_lex_dir, dp_lex)):
                                            try:
                                                staged_dp = out_dir / cand_d.relative_to(base_s)
                                                break
                                            except ValueError:
                                                pass
                                    _add_asset_dir(f"compiler {dk} '{dv}'", dp_lex, staged_dp)
                                    if dp_r != dp_lex:
                                        _add_asset_dir(f"compiler {dk} '{dv}'", dp_r)

        # Pass 2: protect every XML-referenced file across ALL parsed XMLs in this model unit
        all_unit_dirs: list[Path] = []
        seen_all_dirs: set[Path] = set()
        for dk in ("texturedir", "meshdir", "assetdir"):
            for dp in unit_comp_dirs[dk]:
                if dp not in seen_all_dirs:
                    seen_all_dirs.add(dp)
                    all_unit_dirs.append(dp)

        nested_models: list[Path] = []
        seen_nested_keys: set[tuple[Path, Path]] = set()
        for xf_lex, xf_r, xr in parsed_xmls:
            cand_bases: list[Path] = list(all_unit_dirs)
            for bd in (*model_dirs, xf_lex.parent, xf_r.parent, src_dir, src_lex_dir):
                if bd not in seen_all_dirs and bd not in cand_bases:
                    cand_bases.append(bd)
            for el in xr.iter():
                tag = el.tag if isinstance(el.tag, str) else ""
                if not tag or tag == "include":
                    continue
                for ak in _ASSET_FILE_ATTRS:
                    raw = el.get(ak)
                    if not raw:
                        continue
                    rel_names = [raw]
                    if raw.strip() and raw.strip() != raw:
                        rel_names.append(raw.strip())
                    for rn0 in list(rel_names):
                        if "\\" in rn0:
                            sl = rn0.replace("\\", "/")
                            if sl and sl not in rel_names:
                                rel_names.append(sl)
                    if unit_strippath:
                        for rn0 in list(rel_names):
                            bn = _mujoco_basename(rn0)
                            if bn and bn not in rel_names:
                                rel_names.append(bn)
                    for rn in rel_names:
                        for bd in cand_bases:
                            fp_lex = Path(os.path.abspath(str(Path(rn) if Path(rn).is_absolute() else (bd / rn))))
                            _protect_file_and_staged(f"referenced {tag} asset '{raw}'", fp_lex)
                            if tag == "model" and fp_lex.is_file():
                                try:
                                    fp_r = fp_lex.resolve(strict=True)
                                    n_key = (fp_lex.parent, fp_r)
                                    if n_key not in visited_models and n_key not in seen_nested_keys:
                                        seen_nested_keys.add(n_key)
                                        nested_models.append(fp_lex)
                                except OSError:
                                    pass

        for nm_lex in nested_models:
            _collect_model_unit(nm_lex, is_root=False)

    _collect_model_unit(scene_xml_lex if scene_xml_lex is not None else scene_xml_r, is_root=True)
    return prot_files, prot_dirs


def polish_scene_lighting_and_materials(
    scene_xml: Path,
    out_xml: Path,
    *,
    ref_frame_bgr: np.ndarray | None = None,
    ref_video: Path | None = None,
    ref_image: Path | None = None,
    keyframe: str = "stand",
    polish_materials: bool = True,
    add_soft_fill_lights: bool = True,
    render_width: int = 640,
    render_height: int = 480,
) -> dict[str, Any]:
    """Adaptive multi-view exposure, color-temperature dual-fill lighting & PBR material micro-polish.

    Strictly pure-visual: NEVER modifies collision geoms, poses, sizes, mass/inertia, friction,
    solref/solimp, joints, actuators, cameras, `<default>`, `<option>`, or `<include>` files.
    Light budget policy: soft directional fill lights are ONLY added when `m_orig.nlight < 7` and
    strictly verified post-compilation so `m_out.nlight <= 7` whenever any light is added; scenes
    arriving with `m_orig.nlight >= 7` (e.g. 7 room lights + 1 included robot light) never have
    lights added or deleted (`lights_added == []`, compiled `m_out.nlight == m_orig.nlight` verified,
    and `input_exceeds_7_light_additive_cap=True` reported). Enforces strict flat headlight ambient
    cap (`<= 0.24`) and the full 3-layer fail-closed `verify_physics_lock` before returning, rolling
    back atomically to the exact original XML bytes on any physics, budget, or overexposure violation.
    """
    scene_xml = Path(scene_xml)
    out_xml = Path(out_xml)
    scene_xml_lex = Path(os.path.abspath(str(scene_xml)))
    scene_xml_r = scene_xml_lex.resolve(strict=True)
    orig_inc_hashes = snapshot_include_hashes(scene_xml_lex)

    # Validate output path against input XML, includes, and reference paths BEFORE any filesystem mutation
    protected_out: list[tuple[str, Path]] = [
        ("input scene_xml", scene_xml_lex),
        ("input scene_xml", scene_xml_r),
    ]
    for inc_p in orig_inc_hashes:
        protected_out.append(("included XML dependency", Path(inc_p)))
    if ref_image is not None:
        protected_out.append(("ref_image", Path(ref_image)))
    if ref_video is not None:
        protected_out.append(("ref_video", Path(ref_video)))
    sib_files, sib_dirs = _collect_protected_sibling_assets(scene_xml_r, out_xml.parent, orig_inc_hashes, scene_xml_lex=scene_xml_lex)
    protected_out.extend(sib_files)
    _assert_safe_output_path(out_xml, label="out_xml", protected=protected_out, protected_dirs=sib_dirs)

    # 1. Load & validate optional reference frame BEFORE touching out_xml.parent or staging symlinks
    ref_bgr: np.ndarray | None = None
    ref_source = "neutral_default"
    if ref_frame_bgr is not None:
        ref_bgr = _validate_bgr_uint8(ref_frame_bgr)
        ref_source = "array"
    elif ref_image is not None:
        ref_bgr = _decode_first_frame_bgr(Path(ref_image))
        ref_source = str(ref_image)
    elif ref_video is not None:
        ref_bgr = _decode_first_frame_bgr(Path(ref_video))
        ref_source = str(ref_video)

    profile = estimate_reference_exposure_profile(ref_bgr)

    orig_bytes = scene_xml_r.read_bytes()
    fp_orig = compute_canonical_physics_fingerprint(scene_xml_lex)
    m_orig = mj.MjModel.from_xml_path(str(scene_xml_lex))
    d_orig = mj.MjData(m_orig)
    _reset_to_keyframe(m_orig, d_orig, keyframe)

    out_xml.parent.mkdir(parents=True, exist_ok=True)
    _stage_out_dir_links(scene_xml_lex, out_xml.parent, {out_xml.name, f"{out_xml.name}.tmp"})

    tint_target = np.asarray(profile["tint_rgb"], dtype=np.float64)
    target_l_main = float(profile["target_L_main"])
    target_l_act = float(profile["target_L_action"])
    has_ref = bool(profile["has_reference"])
    ref_has_structure = bool(has_ref and float(profile["ref_gray_std"]) > 8.0)

    main_cam = _select_main_camera_name(m_orig)
    act_cam = _select_secondary_overview_camera_name(m_orig, main_cam)
    robot_bodies, free_bodies = _classify_non_static_bodies(m_orig)

    # Baseline full-res renders & stats
    bgr_main_before = _render_camera_bgr(m_orig, d_orig, main_cam, render_width, render_height)
    stats_main_before = _measure_view_exposure_stats(bgr_main_before)
    stats_act_before: dict[str, float] | None = None
    if act_cam is not None:
        bgr_act_before = _render_camera_bgr(m_orig, d_orig, act_cam, render_width, render_height)
        stats_act_before = _measure_view_exposure_stats(bgr_act_before)
    official_before = (
        _round_metrics(_compute_official_metrics_raw(ref_bgr, bgr_main_before))
        if (ref_bgr is not None and ref_has_structure)
        else None
    )

    xml_root = ET.parse(scene_xml_r).getroot()
    xml_idx = _index_xml_elements(xml_root)
    mat_edits = _plan_material_pbr_polish(m_orig, xml_idx, robot_bodies, free_bodies) if polish_materials else {}

    # 2. Prepare temporary probe XML (with material polish + candidate soft dual-fill lights if budget allows)
    existing_light_names = {
        (el.get("name") or "") for el in xml_root.findall(".//light") if el.get("name")
    }
    for li in range(int(m_orig.nlight)):
        ln = mj.mj_id2name(m_orig, mj.mjtObj.mjOBJ_LIGHT, li)
        if ln:
            existing_light_names.add(ln)

    has_local_worldbody = xml_root.find("worldbody") is not None
    add_budget = max(0, min(2, 7 - int(m_orig.nlight))) if (add_soft_fill_lights and has_local_worldbody) else 0
    candidate_add_specs = [
        ("vr_polish_overhead_fill", "0.14 0.22 -0.965", np.array([0.36, 0.36, 0.36]), np.array([0.04, 0.04, 0.04]), np.array([0.05, 0.05, 0.05])),
        ("vr_polish_oblique_fill", "-0.48 0.54 -0.691", np.array([0.28, 0.28, 0.28]), np.array([0.03, 0.03, 0.03]), np.array([0.04, 0.04, 0.04])),
    ]
    add_specs_active: list[tuple[str, str, np.ndarray, np.ndarray, np.ndarray]] = []
    for base_nm, ldir, ldiff, lamb, lspec in candidate_add_specs[:add_budget]:
        nm = base_nm
        suf = 1
        while nm in existing_light_names:
            nm = f"{base_nm}_{suf}"
            suf += 1
        existing_light_names.add(nm)
        add_specs_active.append((nm, ldir, ldiff, lamb, lspec))

    probe_tree = ET.parse(scene_xml_r)
    probe_root = probe_tree.getroot()
    probe_idx = _index_xml_elements(probe_root)
    # Assign probe-only unique names to unnamed lights so compiled `m_p` indices map 1-to-1
    # regardless of worldbody fill insertions shifting body-mounted light indices.
    probe_light_descriptors: list[tuple[str, tuple[str, str | int]]] = []
    for k_l, lel_p in enumerate(probe_idx["lights_list"]):
        ln_p = lel_p.get("name")
        if ln_p and ln_p in probe_idx["lights"]:
            probe_light_descriptors.append((ln_p, ("name", ln_p)))
        elif not ln_p:
            tmp_nm = f"__vr_tmp_light_{k_l}"
            suf = 1
            while tmp_nm in existing_light_names:
                tmp_nm = f"__vr_tmp_light_{k_l}_{suf}"
                suf += 1
            existing_light_names.add(tmp_nm)
            lel_p.set("name", tmp_nm)
            probe_light_descriptors.append((tmp_nm, ("idx", k_l)))

    for mname, attrs in mat_edits.items():
        mel = probe_idx["materials"].get(mname)
        if mel is not None:
            for ak, av in attrs.items():
                mel.set(ak, av)
    if add_specs_active:
        probe_wb = probe_root.find("worldbody")
        if probe_wb is None:
            probe_wb = ET.SubElement(probe_root, "worldbody")
        for nm, ldir, ldiff, lamb, lspec in add_specs_active:
            ET.SubElement(
                probe_wb,
                "light",
                {
                    "name": nm,
                    "type": "directional",
                    "dir": ldir,
                    "diffuse": _fmt_vec(ldiff, 4),
                    "ambient": _fmt_vec(lamb, 4),
                    "specular": _fmt_vec(lspec, 4),
                    "castshadow": "false",
                },
            )

    fd_p, probe_tmp_name = tempfile.mkstemp(dir=str(out_xml.parent), prefix=".vr_polish_probe_", suffix=".xml")
    os.close(fd_p)
    probe_xml = Path(probe_tmp_name)
    try:
        probe_xml.write_bytes(ET.tostring(probe_root, encoding="utf-8"))
        m_p = mj.MjModel.from_xml_path(str(probe_xml))
    finally:
        probe_xml.unlink(missing_ok=True)

    d_p = mj.MjData(m_p)
    _reset_to_keyframe(m_p, d_p, keyframe)
    orig_ss = int(m_p.vis.quality.shadowsize)
    m_p.vis.quality.shadowsize = min(orig_ss, 512) if orig_ss > 0 else 0
    m_p.vis.quality.offsamples = min(int(m_p.vis.quality.offsamples), 1)
    opt_w, opt_h = _EVAL_W, _EVAL_H
    _ensure_offscreen(m_p, opt_w, opt_h)

    added_light_ids: list[int] = []
    for nm, *_ in add_specs_active:
        lid = mj.mj_name2id(m_p, mj.mjtObj.mjOBJ_LIGHT, nm)
        if lid >= 0:
            added_light_ids.append(lid)
    added_id_set = set(added_light_ids)

    # Remap every editable original XML light by exact identity/name in compiled `m_p`
    editable_lights_p: dict[int, tuple[str, str | int]] = {}
    for probe_nm, desc in probe_light_descriptors:
        lid_p = mj.mj_name2id(m_p, mj.mjtObj.mjOBJ_LIGHT, probe_nm)
        if lid_p >= 0 and lid_p not in added_id_set:
            editable_lights_p[lid_p] = desc

    orig_ld = m_p.light_diffuse.copy().astype(np.float64)
    orig_la = m_p.light_ambient.copy().astype(np.float64)
    orig_ls = m_p.light_specular.copy().astype(np.float64)
    orig_act_l = m_p.light_active.copy() if hasattr(m_p, "light_active") else np.ones(m_p.nlight, dtype=bool)
    hl_active = int(m_p.vis.headlight.active) != 0
    orig_ha = m_p.vis.headlight.ambient.copy().astype(np.float64)
    orig_hd = m_p.vis.headlight.diffuse.copy().astype(np.float64)
    orig_hs = m_p.vis.headlight.specular.copy().astype(np.float64)

    tunable_exist = [
        li for li in sorted(editable_lights_p)
        if bool(orig_act_l[li]) and not _is_accent_colored_light(orig_ld[li])
    ]
    tunable_set = set(tunable_exist)
    fixed_exist = [
        li for li in range(int(m_p.nlight))
        if (li not in added_id_set) and (li not in tunable_set) and bool(orig_act_l[li])
    ]

    key_wide = [
        li for li in tunable_exist
        if (not _is_narrow_spot_light(m_p, li)) and bool(m_p.light_castshadow[li]) and float(orig_ld[li].max()) > 1e-4
    ]
    fill_wide = [
        li for li in tunable_exist
        if (not _is_narrow_spot_light(m_p, li)) and (li not in key_wide) and float(orig_ld[li].max()) > 1e-4
    ]
    spot_narrow = [
        li for li in tunable_exist
        if _is_narrow_spot_light(m_p, li) and float(orig_ld[li].max()) > 1e-4
    ]
    wide_amb_lights = [li for li in tunable_exist if not _is_narrow_spot_light(m_p, li)]
    spot_amb_lights = [li for li in tunable_exist if _is_narrow_spot_light(m_p, li) and float(orig_la[li].max()) > 1e-4]
    spec_lights = [li for li in tunable_exist if float(orig_ls[li].max()) > 1e-4]

    # Normalize dim neutral light zones so low-diffuse lights (e.g. 0.04-0.08) can lift smoothly
    # while reconstructing exact original intensities at x0 (`init_g * probe == orig`).
    def _zone_probe_scale(indices: list[int], max_channel_cap: float) -> tuple[float, float, float]:
        if not indices:
            return 1.0, 1.0, 1.0
        z_max = max(float(orig_ld[li].max()) for li in indices)
        if z_max <= 1e-4:
            return 1.0, 1.0, 1.0
        if z_max < 0.25:
            p_scale = 0.25 / z_max
            init_g = z_max / 0.25
            hi_g = max(init_g, max_channel_cap / 0.25)
            return p_scale, init_g, hi_g
        return 1.0, 1.0, max(1.0, max_channel_cap / z_max)

    kw_ps, kw_init, kw_hi = _zone_probe_scale(key_wide, 0.85)
    fw_ps, fw_init, fw_hi = _zone_probe_scale(fill_wide, 0.65)
    sp_ps, sp_init, sp_hi = _zone_probe_scale(spot_narrow, 0.90)

    # Wide room ambient: if existing wide lights have near-zero ambient (e.g. rf_fill_a/b ambient=0),
    # construct a gentle synthetic wide-ambient probe so room walls can be smoothly illuminated.
    wide_amb_peak = max((float(orig_la[li].max()) for li in wide_amb_lights), default=0.0)
    use_synth_wide_amb = bool(wide_amb_lights and wide_amb_peak < 0.03)
    if use_synth_wide_amb:
        wa_base_each = min(0.12, 0.24 / max(1, len(wide_amb_lights)))
        wide_amb_probe = {li: np.full(3, wa_base_each, dtype=np.float64) for li in wide_amb_lights}
        wa_init = float(wide_amb_peak / max(wa_base_each, 1e-4))
        wa_lo, wa_hi = 0.0, 1.35
    else:
        wide_amb_probe = {li: orig_la[li].copy() for li in wide_amb_lights if float(orig_la[li].max()) > 1e-4}
        wa_pk = max((float(v.max()) for v in wide_amb_probe.values()), default=0.0)
        wa_init = 1.0
        wa_lo = 0.25
        wa_hi = max(1.0, min(2.4, 0.26 / max(wa_pk, 1e-4))) if wa_pk > 1e-4 else 1.0

    sa_pk = max((float(orig_la[li].max()) for li in spot_amb_lights), default=0.0)
    sa_hi = max(1.0, min(1.5, 0.45 / max(sa_pk, 1e-4))) if sa_pk > 1e-4 else 1.0

    # Headlight ambient & diffuse probes: strictly cap flat ambient <= 0.24 so 3D shadow depth
    # and small-object edges stay crisp instead of washing out, while allowing soft directional
    # headlight diffuse (<= 0.38) to illuminate both main_cam and 3rd-person action_cam.
    ha_abs_cap = 0.24
    ha_max = float(orig_ha.max()) if hl_active else 0.0
    if hl_active and ha_max < 0.10:
        ha_probe = np.full(3, 0.18, dtype=np.float64)
        ha_init = float(orig_ha.mean() / 0.18)
        ha_lo, ha_hi = 0.15, ha_abs_cap / 0.18  # [0.027, 0.24]
    elif hl_active:
        ha_probe = orig_ha.copy()
        ha_hi = ha_abs_cap / max(ha_max, 1e-4)
        ha_lo = min(ha_hi, 0.04 / max(ha_max, 1e-4))
        ha_init = min(1.0, ha_hi)
    else:
        ha_probe = np.zeros(3, dtype=np.float64)
        ha_init, ha_lo, ha_hi = 0.0, 0.0, 0.0

    hd_max = float(orig_hd.max()) if hl_active else 0.0
    if hl_active and hd_max < 0.10:
        hd_probe = np.full(3, 0.24, dtype=np.float64)
        hd_init = float(orig_hd.mean() / 0.24)
        hd_lo, hd_hi = 0.15, 1.50  # [0.036, 0.36]
    elif hl_active:
        hd_probe = orig_hd.copy()
        hd_init = 1.0
        hd_lo = min(1.0, 0.04 / max(hd_max, 1e-4))
        hd_hi = max(1.0, 0.38 / max(hd_max, 1e-4))
    else:
        hd_probe = np.zeros(3, dtype=np.float64)
        hd_init, hd_lo, hd_hi = 0.0, 0.0, 0.0

    hs_cap = np.minimum(orig_hs, 0.06) if hl_active else np.zeros(3, dtype=np.float64)

    # 3. Capture exact unclipped linear basis across main_cam AND act_cam (when present)
    def _zero_all_p() -> None:
        m_p.light_diffuse[:] = 0.0
        m_p.light_ambient[:] = 0.0
        m_p.light_specular[:] = 0.0
        m_p.vis.headlight.ambient[:] = 0.0
        m_p.vis.headlight.diffuse[:] = 0.0
        m_p.vis.headlight.specular[:] = 0.0

    cams_to_probe: list[tuple[str, str | None]] = [("main", main_cam)]
    if act_cam is not None:
        cams_to_probe.append(("act", act_cam))

    bases: dict[str, dict[str, np.ndarray]] = {ck: {} for ck, _ in cams_to_probe}
    with mj.Renderer(m_p, height=opt_h, width=opt_w) as r:
        def _grab_both() -> dict[str, np.ndarray]:
            mj.mj_camlight(m_p, d_p)
            out_im: dict[str, np.ndarray] = {}
            for ck, cn in cams_to_probe:
                if cn is not None:
                    r.update_scene(d_p, camera=cn)
                else:
                    r.update_scene(d_p)
                out_im[ck] = r.render().copy().astype(np.float32) / 255.0
            return out_im

        _zero_all_p()
        b_zero_map = _grab_both()
        for ck in b_zero_map:
            bases[ck]["zero"] = b_zero_map[ck]

        def _probe_both(key: str, setter) -> None:
            _zero_all_p()
            s = float(setter())
            if s <= 0.0:
                for ck in b_zero_map:
                    bases[ck][key] = np.zeros_like(b_zero_map[ck])
                return
            ims = _grab_both()
            for ck, im in ims.items():
                bases[ck][key] = np.maximum(im - b_zero_map[ck], 0.0) / s

        def _set_fixed() -> float:
            if not fixed_exist:
                return 0.0
            peak = sum(float(orig_ld[li].max() + orig_la[li].max() + orig_ls[li].max()) for li in fixed_exist)
            if peak <= 1e-4:
                return 0.0
            s = min(1.0, 0.45 / peak)
            for li in fixed_exist:
                m_p.light_diffuse[li] = orig_ld[li] * s
                m_p.light_ambient[li] = orig_la[li] * s
                m_p.light_specular[li] = orig_ls[li] * s
            return s

        _probe_both("fixed", _set_fixed)

        def _make_diff_p(indices: list[int], p_scale: float):
            def _s() -> float:
                if not indices:
                    return 0.0
                peak = sum(float(orig_ld[li].max()) * p_scale for li in indices)
                if peak <= 1e-4:
                    return 0.0
                s = min(1.0, 0.45 / peak)
                for li in indices:
                    m_p.light_diffuse[li] = orig_ld[li] * (p_scale * s)
                return s
            return _s

        _probe_both("key_wide", _make_diff_p(key_wide, kw_ps))
        _probe_both("fill_wide", _make_diff_p(fill_wide, fw_ps))
        _probe_both("spot_narrow", _make_diff_p(spot_narrow, sp_ps))

        def _set_wide_amb() -> float:
            if not wide_amb_probe:
                return 0.0
            peak = sum(float(v.max()) for v in wide_amb_probe.values())
            if peak <= 1e-4:
                return 0.0
            s = min(1.0, 0.40 / peak)
            for li, av in wide_amb_probe.items():
                m_p.light_ambient[li] = av * s
            return s

        _probe_both("wide_amb", _set_wide_amb)

        def _set_spot_amb() -> float:
            if not spot_amb_lights:
                return 0.0
            peak = sum(float(orig_la[li].max()) for li in spot_amb_lights)
            if peak <= 1e-4:
                return 0.0
            s = min(1.0, 0.40 / peak)
            for li in spot_amb_lights:
                m_p.light_ambient[li] = orig_la[li] * s
            return s

        _probe_both("spot_amb", _set_spot_amb)

        def _set_ha_p() -> float:
            if not hl_active or float(ha_probe.max()) <= 1e-4:
                return 0.0
            s = min(1.0, 0.40 / float(ha_probe.max()))
            m_p.vis.headlight.ambient[:] = ha_probe * s
            return s

        _probe_both("hl_amb", _set_ha_p)

        def _set_hd_p() -> float:
            if not hl_active or float(hd_probe.max()) <= 1e-4:
                return 0.0
            s = min(1.0, 0.40 / float(hd_probe.max()))
            m_p.vis.headlight.diffuse[:] = hd_probe * s
            return s

        _probe_both("hl_dif", _set_hd_p)

        def _set_spec_p() -> float:
            peak = float(hs_cap.max()) if hl_active else 0.0
            for li in spec_lights:
                peak += float(orig_ls[li].max())
            if peak <= 1e-4:
                return 0.0
            s = min(1.0, 0.45 / peak)
            if hl_active:
                m_p.vis.headlight.specular[:] = hs_cap * s
            for li in spec_lights:
                m_p.light_specular[li] = orig_ls[li] * s
            return s

        _probe_both("spec", _set_spec_p)

        for ai, lid in enumerate(added_light_ids):
            _, _, ldiff, lamb, lspec = add_specs_active[ai]
            def _make_add(lid_c: int, d_c: np.ndarray, a_c: np.ndarray, sp_c: np.ndarray):
                def _s() -> float:
                    pk = float(d_c.max() + a_c.max() + sp_c.max())
                    if pk <= 1e-4:
                        return 0.0
                    s = min(1.0, 0.45 / pk)
                    m_p.light_diffuse[lid_c] = d_c * s
                    m_p.light_ambient[lid_c] = a_c * s
                    m_p.light_specular[lid_c] = sp_c * s
                    return s
                return _s
            _probe_both(f"add_{ai}", _make_add(lid, ldiff, lamb, lspec))

    # 4. Build optimization parameter vector over active lighting channels
    zone_specs: list[tuple[str, float, tuple[float, float]]] = []
    def _maybe_add_zone(k: str, init_v: float, bnd: tuple[float, float]) -> None:
        mx_m = float(bases["main"][k].max())
        mx_a = float(bases["act"][k].max()) if "act" in bases else 0.0
        if max(mx_m, mx_a) > 1e-4 and bnd[1] > bnd[0] + 1e-6:
            zone_specs.append((k, float(np.clip(init_v, bnd[0], bnd[1])), bnd))

    _maybe_add_zone("key_wide", kw_init, (min(0.45, kw_init), kw_hi))
    _maybe_add_zone("fill_wide", fw_init, (min(0.35, fw_init), fw_hi))
    _maybe_add_zone("spot_narrow", sp_init, (min(0.35, sp_init), sp_hi))
    _maybe_add_zone("wide_amb", wa_init, (wa_lo, wa_hi))
    _maybe_add_zone("spot_amb", 1.0, (0.25, sa_hi))
    _maybe_add_zone("hl_amb", ha_init, (ha_lo, ha_hi))
    _maybe_add_zone("hl_dif", hd_init, (hd_lo, hd_hi))
    for ai in range(len(added_light_ids)):
        _maybe_add_zone(f"add_{ai}", 0.0, (0.0, 1.35 if ai == 0 else 1.25))

    has_spec_z = max(
        float(bases["main"]["spec"].max()),
        float(bases["act"]["spec"].max()) if "act" in bases else 0.0,
    ) > 1e-4

    # Parameter vector: [wb_r, wb_g, wb_b, zone_0, ..., zone_{K-1}, (spec)]
    n_z = len(zone_specs)
    n_p = 3 + n_z + (1 if has_spec_z else 0)
    x0 = np.zeros(n_p, dtype=np.float64)
    bounds: list[tuple[float, float]] = [(0.94, 1.06)] * 3
    x0[0:3] = 1.0
    for zi, (_, init_v, bnd) in enumerate(zone_specs):
        x0[3 + zi] = init_v
        bounds.append(bnd)
    if has_spec_z:
        x0[3 + n_z] = 1.0
        bounds.append((0.45, 1.15))

    # Optional structured reference target for gentle pixel-level preservation
    real_lab_eval: np.ndarray | None = None
    real_gray_f: np.ndarray | None = None
    mu_r: np.ndarray | None = None
    sr_r: np.ndarray | None = None
    if ref_bgr is not None and ref_has_structure:
        real_ev = cv2.resize(ref_bgr, (_EVAL_W, _EVAL_H), interpolation=cv2.INTER_AREA)
        real_lab_eval = cv2.cvtColor(cv2.cvtColor(real_ev, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0, cv2.COLOR_RGB2LAB)
        real_gray_f = cv2.cvtColor(real_ev, cv2.COLOR_BGR2GRAY).astype(np.float64)
        mu_r = cv2.GaussianBlur(real_gray_f, (11, 11), 1.5)
        sr_r = cv2.GaussianBlur(real_gray_f * real_gray_f, (11, 11), 1.5) - mu_r * mu_r

    zone_keys = [k for k, _, _ in zone_specs]
    base_fixed_m = (bases["main"]["zero"] + bases["main"]["fixed"]).astype(np.float32)
    z_mats_m = [bases["main"][k].astype(np.float32) for k in zone_keys]
    sp_mat_m = bases["main"]["spec"].astype(np.float32)
    has_act = "act" in bases
    if has_act:
        base_fixed_a = (bases["act"]["zero"] + bases["act"]["fixed"]).astype(np.float32)
        z_mats_a = [bases["act"][k].astype(np.float32) for k in zone_keys]
        sp_mat_a = bases["act"]["spec"].astype(np.float32)
    else:
        base_fixed_a = np.zeros((1, 1, 3), dtype=np.float32)
        z_mats_a = []
        sp_mat_a = np.zeros((1, 1, 3), dtype=np.float32)

    def _pred_view(x: np.ndarray, is_act: bool) -> np.ndarray:
        wb = x[0:3].astype(np.float32)
        bf = base_fixed_a if is_act else base_fixed_m
        zm = z_mats_a if is_act else z_mats_m
        sm = sp_mat_a if is_act else sp_mat_m
        diff = np.zeros_like(bf)
        for zi, mat in enumerate(zm):
            diff += mat * float(x[3 + zi])
        pred = bf + diff * wb[None, None, :]
        if has_spec_z:
            pred = pred + sm * float(x[3 + n_z])
        return np.clip(pred, 0.0, 1.0)

    def _loss(x: np.ndarray) -> float:
        wb = x[0:3]
        pm = _pred_view(x, False)
        lab_m = cv2.cvtColor(pm, cv2.COLOR_RGB2LAB)
        lm = lab_m[:, :, 0]
        lm_mean = float(lm.mean())
        lm_med = float(np.median(lm))
        mx_m = pm.max(axis=2)
        ov_m = float((mx_m >= 0.97).mean())
        p98_m = float(np.percentile(mx_m, 98))

        loss = 0.85 * (lm_mean - target_l_main) ** 2
        if has_ref and profile["ref_L_median"] is not None:
            t_med = float(np.clip(float(profile["ref_L_median"]), 24.0, 82.0))
            loss += 0.20 * (lm_med - t_med) ** 2
        if real_lab_eval is not None and real_gray_f is not None and mu_r is not None and sr_r is not None:
            dl = real_lab_eval - lab_m
            de = float(np.sqrt(dl[:, :, 0] ** 2 + dl[:, :, 1] ** 2 + dl[:, :, 2] ** 2 + 0.04).mean())
            ssim_v = _fast_ssim_rgb01(real_gray_f, mu_r, sr_r, pm)
            loss += 0.75 * de - 20.0 * ssim_v

        loss += 3500.0 * max(0.0, ov_m - 0.032) ** 2 + 120.0 * max(0.0, p98_m - 0.96) ** 2

        if has_act:
            pa = _pred_view(x, True)
            lab_a = cv2.cvtColor(pa, cv2.COLOR_RGB2LAB)
            la = lab_a[:, :, 0]
            la_mean = float(la.mean())
            dark_a = float((la < 18.0).mean())
            mx_a = pa.max(axis=2)
            ov_a = float((mx_a >= 0.97).mean())
            p98_a = float(np.percentile(mx_a, 98))
            loss += 0.35 * max(0.0, target_l_act - la_mean) ** 2
            loss += 0.12 * max(0.0, la_mean - (target_l_act + 10.0)) ** 2
            loss += 45.0 * max(0.0, dark_a - 0.14) ** 2
            loss += 3500.0 * max(0.0, ov_a - 0.032) ** 2 + 120.0 * max(0.0, p98_a - 0.96) ** 2

        # Natural white balance (tight around reference color temperature & unit mean) + crisp directional fill
        wb_norm = wb / max(float(wb.mean()), 1e-3)
        loss += 140.0 * float(np.sum((wb_norm - tint_target) ** 2))
        loss += 40.0 * float((float(wb.mean()) - 1.0) ** 2)
        for zi, (zk, init_v, _) in enumerate(zone_specs):
            gv = float(x[3 + zi])
            if zk == "hl_amb":
                eff_ha = float(ha_probe.mean()) * gv
                loss += 220.0 * max(0.0, eff_ha - 0.18) ** 2 + 18.0 * (eff_ha - 0.13) ** 2
            elif zk == "hl_dif":
                eff_hd = float(hd_probe.mean()) * gv
                loss += 60.0 * max(0.0, eff_hd - 0.30) ** 2 + 8.0 * (eff_hd - 0.20) ** 2
            elif zk.startswith("add_"):
                loss += 0.12 * (gv ** 2)
            else:
                loss += 0.18 * ((gv - init_v) ** 2)
        if has_spec_z:
            loss += 0.50 * (float(x[3 + n_z]) - 0.92) ** 2
        return float(loss)

    x_opt = x0.copy()
    best_loss = _loss(x_opt)
    starts = [x0.copy()]
    # Second balanced studio-lift start to avoid local minima on dark/narrow-spot scenes
    x_lift = x0.copy()
    x_lift[0:3] = tint_target
    for zi, (zk, init_v, (lo, hi)) in enumerate(zone_specs):
        if zk == "hl_amb" and float(ha_probe.mean()) > 1e-4:
            x_lift[3 + zi] = float(np.clip(0.16 / float(ha_probe.mean()), lo, hi))
        elif zk == "hl_dif" and float(hd_probe.mean()) > 1e-4:
            x_lift[3 + zi] = float(np.clip(0.24 / float(hd_probe.mean()), lo, hi))
        elif zk == "wide_amb":
            x_lift[3 + zi] = float(np.clip(max(init_v, 0.65), lo, hi))
        elif zk.startswith("add_"):
            x_lift[3 + zi] = float(np.clip(0.45, lo, hi))
        elif zk in ("key_wide", "fill_wide"):
            x_lift[3 + zi] = float(np.clip(max(init_v, 1.15), lo, hi))
    starts.append(x_lift)

    for xs in starts:
        res = minimize(
            _loss, xs, method="L-BFGS-B", bounds=bounds,
            options={"maxiter": 90, "maxfun": 2500, "ftol": 1e-8, "eps": 1e-2},
        )
        if float(res.fun) < best_loss:
            best_loss = float(res.fun)
            x_opt = res.x.copy()

    def _serialize_polished(damp: float) -> dict[str, Any]:
        x = x0 + float(damp) * (x_opt - x0)
        wb = x[0:3]
        z_map = {zone_keys[i]: float(x[3 + i]) for i in range(n_z)}
        sp_g = float(x[3 + n_z]) if has_spec_z else 1.0

        tree = ET.parse(scene_xml_r)
        root = tree.getroot()
        idx_out = _index_xml_elements(root)
        wb_el = root.find("worldbody")

        ch_info: dict[str, Any] = {
            "materials_polished": [],
            "lights_modified": 0,
            "lights_added": [],
            "headlight_modified": False,
        }

        # 1. Pure-visual material specular/shininess/reflectance micro-polish
        if damp > 0.0:
            for mname, attrs in mat_edits.items():
                mel = idx_out["materials"].get(mname)
                if mel is None:
                    continue
                for ak, av in attrs.items():
                    mel.set(ak, av)
                ch_info["materials_polished"].append(mname)

        # 2. Existing tunable neutral lights (mapped by exact identity BEFORE appending new fills)
        light_out_map: dict[int, ET.Element] = {}
        for li in tunable_exist:
            kind, key = editable_lights_p[li]
            if kind == "name" and isinstance(key, str) and key in idx_out["lights"]:
                light_out_map[li] = idx_out["lights"][key]
            elif kind == "idx" and isinstance(key, int) and 0 <= key < len(idx_out["lights_list"]):
                light_out_map[li] = idx_out["lights_list"][key]

        kw_set, fw_set, sp_set = set(key_wide), set(fill_wide), set(spot_narrow)
        sa_set, spec_set = set(spot_amb_lights), set(spec_lights)
        for li, lel in light_out_map.items():
            touched = False
            if li in kw_set and "key_wide" in z_map:
                nv = np.clip(orig_ld[li] * (kw_ps * z_map["key_wide"]) * wb, 0.0, 0.95)
                lel.set("diffuse", _fmt_vec(nv, 4))
                touched = True
            elif li in fw_set and "fill_wide" in z_map:
                nv = np.clip(orig_ld[li] * (fw_ps * z_map["fill_wide"]) * wb, 0.0, 0.90)
                lel.set("diffuse", _fmt_vec(nv, 4))
                touched = True
            elif li in sp_set and "spot_narrow" in z_map:
                nv = np.clip(orig_ld[li] * (sp_ps * z_map["spot_narrow"]) * wb, 0.0, 0.95)
                lel.set("diffuse", _fmt_vec(nv, 4))
                touched = True

            if li in wide_amb_probe and "wide_amb" in z_map:
                nv = np.clip(wide_amb_probe[li] * z_map["wide_amb"] * wb, 0.0, 0.30)
                lel.set("ambient", _fmt_vec(nv, 4))
                touched = True
            elif li in sa_set and "spot_amb" in z_map:
                nv = np.clip(orig_la[li] * z_map["spot_amb"] * wb, 0.0, 0.50)
                lel.set("ambient", _fmt_vec(nv, 4))
                touched = True

            if li in spec_set and has_spec_z:
                nv = np.clip(orig_ls[li] * sp_g, 0.0, 0.95)
                lel.set("specular", _fmt_vec(nv, 4))
                touched = True

            if touched:
                ch_info["lights_modified"] += 1

        # 3. Added soft directional studio fill lights (only when local <worldbody> exists, gain is meaningful & nlight <= 7)
        if wb_el is not None:
            for ai, (nm, ldir, ldiff, lamb, lspec) in enumerate(add_specs_active):
                g_a = z_map.get(f"add_{ai}", 0.0)
                nd = np.clip(ldiff * g_a * wb, 0.0, 0.85)
                na = np.clip(lamb * g_a * wb, 0.0, 0.16)
                ns = np.clip(lspec * g_a * sp_g, 0.0, 0.12)
                if float(max(nd.max(), na.max())) >= 0.015:
                    ET.SubElement(
                        wb_el,
                        "light",
                        {
                            "name": nm,
                            "type": "directional",
                            "dir": ldir,
                            "diffuse": _fmt_vec(nd, 4),
                            "ambient": _fmt_vec(na, 4),
                            "specular": _fmt_vec(ns, 4),
                            "castshadow": "false",
                        },
                    )
                    ch_info["lights_added"].append(nm)

        # 4. Headlight inside trailing <visual> block (strict absolute ambient cap <= 0.24, active or inactive,
        #    ordered AFTER all <include> blocks so included headlights never override our clamp).
        def _target_headlight_visual() -> ET.Element:
            children = list(root)
            last_vis_idx = max((i for i, c in enumerate(children) if c.tag == "visual"), default=-1)
            last_inc_idx = max((i for i, c in enumerate(children) if c.tag == "include"), default=-1)
            if last_vis_idx >= 0 and last_vis_idx > last_inc_idx:
                return children[last_vis_idx]
            return ET.SubElement(root, "visual")

        if hl_active and ("hl_amb" in z_map or "hl_dif" in z_map or has_spec_z or float(orig_ha.max()) > ha_abs_cap):
            if "hl_amb" in z_map and float(ha_probe.max()) > 1e-4:
                new_ha = np.clip(ha_probe * z_map["hl_amb"] * wb, 0.0, ha_abs_cap)
            else:
                new_ha = np.clip(orig_ha, 0.0, ha_abs_cap)
            new_hd = np.clip(hd_probe * z_map.get("hl_dif", hd_init) * wb, 0.0, 0.38) if float(hd_probe.max()) > 1e-4 else orig_hd
            new_hs = np.clip(hs_cap * sp_g, 0.0, 0.06) if (has_spec_z and float(hs_cap.max()) > 1e-4) else hs_cap
            needs_amb_clamp = float(orig_ha.max()) > ha_abs_cap
            if (
                needs_amb_clamp
                or float(np.max(np.abs(new_ha - orig_ha))) > 1e-3
                or float(np.max(np.abs(new_hd - orig_hd))) > 1e-3
                or float(np.max(np.abs(new_hs - orig_hs))) > 1e-3
            ):
                vis = _target_headlight_visual()
                hl = vis.find("headlight")
                if hl is None:
                    hl = ET.SubElement(vis, "headlight")
                hl.set("ambient", _fmt_vec(new_ha, 4))
                hl.set("diffuse", _fmt_vec(new_hd, 4))
                hl.set("specular", _fmt_vec(new_hs, 4))
                ch_info["headlight_modified"] = True
                ch_info["headlight"] = {
                    "ambient": [round(float(v), 4) for v in new_ha],
                    "diffuse": [round(float(v), 4) for v in new_hd],
                    "specular": [round(float(v), 4) for v in new_hs],
                }
        elif (not hl_active) and float(orig_ha.max()) > ha_abs_cap:
            new_ha = np.clip(orig_ha, 0.0, ha_abs_cap)
            vis = _target_headlight_visual()
            hl = vis.find("headlight")
            if hl is None:
                hl = ET.SubElement(vis, "headlight", {"active": "0"})
            elif hl.get("active") is None:
                hl.set("active", "0")
            hl.set("ambient", _fmt_vec(new_ha, 4))
            ch_info["headlight_modified"] = True
            ch_info["headlight"] = {
                "active": False,
                "ambient": [round(float(v), 4) for v in new_ha],
            }

        _atomic_write_bytes(out_xml, ET.tostring(root, encoding="utf-8"))
        return ch_info

    # 5. Damping verification ladder with strict 3-layer physics lock + anti-overexposure gate
    ov_lim_main = max(5.0, float(stats_main_before["overexp_ge250_pct"]) + 0.5)
    ov_lim_act = max(5.0, float(stats_act_before["overexp_ge250_pct"]) + 0.5) if stats_act_before is not None else 5.0

    accepted = False
    chosen_damp = 0.0
    chosen_changes: dict[str, Any] = {}
    chosen_lock: dict[str, Any] = {}
    stats_main_after = dict(stats_main_before)
    stats_act_after = dict(stats_act_before) if stats_act_before is not None else None
    official_after = copy.deepcopy(official_before)
    reject_reasons: list[str] = []

    try:
        for damp in (1.0, 0.75, 0.50, 0.30):
            ch = _serialize_polished(damp)
            lock = verify_physics_lock(
                scene_xml_lex,
                out_xml,
                allowed_cam_name=None,
                strict_refiner_whitelist=False,
                m_orig=m_orig,
                fp_orig=fp_orig,
                orig_include_hashes=orig_inc_hashes,
            )
            if not lock["passed"]:
                reject_reasons = [f"physics_lock_failed(damp={damp}):{lock['errors'][:3]}"]
                continue
            m_c = mj.MjModel.from_xml_path(str(out_xml))
            n_added = len(ch["lights_added"])
            max_allowed_nlight = max(7, int(m_orig.nlight))
            if (
                int(m_c.nlight) != int(m_orig.nlight) + n_added
                or int(m_c.nlight) > max_allowed_nlight
                or (n_added > 0 and int(m_c.nlight) > 7)
            ):
                reject_reasons = [
                    f"compiled_nlight_budget_violation(damp={damp}, orig={int(m_orig.nlight)}, cand={int(m_c.nlight)}, added={n_added})"
                ]
                continue
            if float(np.max(m_c.vis.headlight.ambient)) > ha_abs_cap:
                reject_reasons = [
                    f"headlight_ambient_exceeds_cap(damp={damp}, max={float(np.max(m_c.vis.headlight.ambient)):.6f} > {ha_abs_cap})"
                ]
                continue
            d_c = mj.MjData(m_c)
            _reset_to_keyframe(m_c, d_c, keyframe)
            bgr_m = _render_camera_bgr(m_c, d_c, main_cam, render_width, render_height)
            st_m = _measure_view_exposure_stats(bgr_m)
            st_a = None
            if act_cam is not None:
                bgr_a = _render_camera_bgr(m_c, d_c, act_cam, render_width, render_height)
                st_a = _measure_view_exposure_stats(bgr_a)
            ov_ok = (float(st_m["overexp_ge250_pct"]) <= ov_lim_main) and (
                st_a is None or float(st_a["overexp_ge250_pct"]) <= ov_lim_act
            )
            if not ov_ok:
                reject_reasons = [
                    f"overexposed(damp={damp}, main={st_m['overexp_ge250_pct']}%, act={st_a['overexp_ge250_pct'] if st_a else 0}%)"
                ]
                continue
            off_cur = (
                _round_metrics(_compute_official_metrics_raw(ref_bgr, bgr_m))
                if (ref_bgr is not None and ref_has_structure)
                else None
            )
            # Guard main_cam perceptual fidelity against washing out / overshooting real reference
            if off_cur is not None and official_before is not None:
                d_de = float(off_cur["delta_e"]) - float(official_before["delta_e"])
                d_ssim = float(off_cur["ssim"]) - float(official_before["ssim"])
                d_ef1 = float(off_cur["edge_f1"]) - float(official_before["edge_f1"])
                if d_de > 1.25 or d_ssim < -0.015 or d_ef1 < -0.030:
                    reject_reasons = [
                        f"main_fidelity_guard(damp={damp}, d_de={d_de:+.2f}, d_ssim={d_ssim:+.4f}, d_ef1={d_ef1:+.4f})"
                    ]
                    continue
            accepted = True
            chosen_damp = damp
            chosen_changes = ch
            chosen_lock = lock
            stats_main_after = st_m
            stats_act_after = st_a
            official_after = off_cur
            reject_reasons = []
            break
    except Exception:
        _atomic_write_bytes(out_xml, orig_bytes)
        raise

    rolled_back = False
    if not accepted:
        _atomic_write_bytes(out_xml, orig_bytes)
        rolled_back = True
        chosen_lock = verify_physics_lock(
            scene_xml_lex,
            out_xml,
            allowed_cam_name=None,
            strict_refiner_whitelist=False,
            m_orig=m_orig,
            fp_orig=fp_orig,
            orig_include_hashes=orig_inc_hashes,
        )

    return {
        "mode": "polish_exposure",
        "scene_xml": str(scene_xml_lex),
        "out_xml": str(out_xml),
        "ref_source": ref_source,
        "keyframe": keyframe,
        "cameras": {"main": main_cam, "action": act_cam},
        "profile": profile,
        "before": {
            "main": stats_main_before,
            "action": stats_act_before,
            "official": official_before,
        },
        "after": {
            "main": stats_main_after,
            "action": stats_act_after,
            "official": official_after,
        },
        "chosen_damp": chosen_damp,
        "white_balance_rgb": [round(float(v), 4) for v in (x0[0:3] + chosen_damp * (x_opt[0:3] - x0[0:3]))],
        "nlight_before": int(m_orig.nlight),
        "nlight_after": int(m_orig.nlight) + (len(chosen_changes.get("lights_added", [])) if accepted else 0),
        "input_exceeds_7_light_additive_cap": bool(int(m_orig.nlight) > 7),
        "xml_changes": chosen_changes,
        "physics_unchanged": bool(chosen_lock.get("passed", False)),
        "physics_lock": chosen_lock,
        "accepted": accepted,
        "rolled_back": rolled_back,
        "reject_reasons": reject_reasons,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("scene_xml", type=Path)
    ap.add_argument("video", type=Path, nargs="?", default=None, help="Reference video (optional when --polish-exposure is used).")
    ap.add_argument("out_dir", type=Path, nargs="?", default=None, help="Output directory (refine mode) or output XML path (--polish-exposure mode).")
    ap.add_argument("--keyframe", default="stand")
    ap.add_argument("--no-tune-camera", action="store_true", help="Disable bounded main_cam micro-alignment.")
    ap.add_argument(
        "--enable-rolling-friction",
        action="store_true",
        help="DEPRECATED & IGNORED by v2.5 hard physics lock (retained only for CLI compatibility; visual_refiner never mutates physics).",
    )
    ap.add_argument("--width", type=int, default=None, help="Override evaluation render width (default: match video aspect).")
    ap.add_argument("--height", type=int, default=None, help="Override evaluation render height (default: match video aspect).")
    ap.add_argument("--polish-exposure", action="store_true", help="Run standalone adaptive multi-view exposure, dual-fill lighting & pure-visual PBR material polish.")
    ap.add_argument("--out-xml", type=Path, default=None, help="Explicit output XML path for --polish-exposure mode.")
    ap.add_argument("--ref-image", type=Path, default=None, help="Optional reference RGB image path for --polish-exposure mode.")
    ap.add_argument("--no-material-polish", action="store_true", help="Disable pure-visual material specular/shininess/reflectance micro-polish.")
    ap.add_argument("--no-add-fill-lights", action="store_true", help="Disable adding soft directional fill lights in --polish-exposure mode.")
    ap.add_argument("--report-json", type=Path, default=None, help="Optional JSON report path in --polish-exposure mode.")
    args = ap.parse_args()

    if args.polish_exposure:
        out_xml = args.out_xml
        ref_vid = args.video
        if out_xml is None:
            if args.out_dir is not None:
                out_xml = args.out_dir if args.out_dir.suffix.lower() == ".xml" else (args.out_dir / "scene_polished.xml")
            elif args.video is not None and args.video.suffix.lower() == ".xml":
                out_xml = args.video
                ref_vid = None
            else:
                ap.error("--polish-exposure requires --out-xml or an output path.")
        if args.report_json is not None:
            scene_xml_lex = Path(os.path.abspath(str(args.scene_xml)))
            scene_xml_r = scene_xml_lex.resolve(strict=True)
            inc_hashes = snapshot_include_hashes(scene_xml_lex)
            protected_rep: list[tuple[str, Path]] = [
                ("input scene_xml", scene_xml_lex),
                ("input scene_xml", scene_xml_r),
                ("output out_xml", out_xml),
            ]
            for inc_p in inc_hashes:
                protected_rep.append(("included XML dependency", Path(inc_p)))
            if ref_vid is not None:
                protected_rep.append(("ref_video", ref_vid))
            if args.ref_image is not None:
                protected_rep.append(("ref_image", args.ref_image))
            sib_rep_files, sib_rep_dirs = _collect_protected_sibling_assets(scene_xml_r, out_xml.parent, inc_hashes, scene_xml_lex=scene_xml_lex)
            protected_rep.extend(sib_rep_files)
            _assert_safe_output_path(args.report_json, label="report_json", protected=protected_rep, protected_dirs=sib_rep_dirs)
        rep = polish_scene_lighting_and_materials(
            args.scene_xml,
            out_xml,
            ref_video=ref_vid,
            ref_image=args.ref_image,
            keyframe=args.keyframe,
            polish_materials=not args.no_material_polish,
            add_soft_fill_lights=not args.no_add_fill_lights,
            render_width=args.width or 640,
            render_height=args.height or 480,
        )
        if args.report_json is not None:
            _atomic_write_bytes(args.report_json, (json.dumps(rep, indent=2) + "\n").encode("utf-8"))
        print(json.dumps(rep, indent=2))
        return

    if args.video is None or args.out_dir is None:
        ap.error("scene_xml, video, and out_dir are required unless --polish-exposure is set.")
    rep = refine_scene(
        args.scene_xml,
        args.video,
        args.out_dir,
        keyframe=args.keyframe,
        tune_camera=not args.no_tune_camera,
        enable_rolling_friction=bool(args.enable_rolling_friction),
        render_width=args.width,
        render_height=args.height,
    )
    print(json.dumps(rep, indent=2))


if __name__ == "__main__":
    main()
