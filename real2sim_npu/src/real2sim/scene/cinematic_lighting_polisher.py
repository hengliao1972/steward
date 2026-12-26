"""Pure-visual indoor lighting, skybox, and render-quality polisher for MuJoCo scenes.

Strictly modifies ONLY whitelisted visual XML elements:
  - <visual> (<global offwidth/offheight>, <quality shadowsize/offsamples>,
              <headlight active/ambient/diffuse/specular>, <map shadowscale/shadowclip>)
  - <asset>  (soft indoor gradient <texture type="skybox"> to replace pure-black void;
              gentle specular/shininess/reflectance damping on materials used
              EXCLUSIVELY by static, non-robot, non-movable background geoms)
  - <worldbody>/<light> (direct worldbody lights only; soft 3-point indoor rig or
              energy-preserving polish of existing lights, strictly capped at <= 7
              scene lights so OpenGL's 8-light budget including headlight is respected)

Hard safety & verification guarantees:
  1. Never modifies the input XML in place (requires out_xml != in_xml; atomic write).
  2. Strict XML static whitelist audit verifying every other tag, attribute, order,
     and text/tail node (including <compiler>, <option>, <default>, <body>, <joint>,
     <geom>, <camera>, <site>, <actuator>, <sensor>, <keyframe>, <flexcomp>,
     <contact>, <equality>, <tendon>, <include>) is 100% unchanged.
  3. Compiled MjModel core physics scalar + array element-wise SHA-256 parity audit
     (geom_pos/size/quat/contype/conaffinity/condim/friction/solref/solimp,
      body_mass/inertia, jnt_*, dof_*, actuator_*, pair_*, eq_*, tendon_*, key_*,
      qpos0, cam_*, site_*, flex_*, opt.*).
  4. Dynamic rollout parity audit (full ctrl.npz + settle window when supplied, or
     idle gravity settle) verifying finite states, max |dqpos| == 0.0,
     max |dqvel| == 0.0, identical ncon, and identical warning counts.
  5. Optional reference-guided mode (--real-frame / --real-video) using the exact
     official 256x192 metric formula from evaluation1217/release21/score.py
     (SSIM, Edge F1, CIE Lab delta_e, tone_distance, chromatic_distance) to ensure
     candidates improve visual quality without regressing official metrics.

Pure CPU (MUJOCO_GL=osmesa), zero NPU/GPU usage, zero external assets required.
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
import time
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

os.environ.setdefault("MUJOCO_GL", "osmesa")
os.environ.setdefault("PYOPENGL_PLATFORM", "osmesa")

import cv2
import mujoco as mj
import numpy as np

# Official evaluation geometry (matches evaluation1217/release21/score.py)
OFFICIAL_EVAL_W = 256
OFFICIAL_EVAL_H = 192

# OpenGL fixed-function pipeline reserves 1 slot for MuJoCo's headlight
MAX_WORLD_LIGHTS = 7

MANIFEST_PREFIX = "CLP_POLISH_MANIFEST:"

# Strict XML attribute whitelists
ALLOWED_VISUAL_GLOBAL_ATTRS = frozenset({"offwidth", "offheight"})
ALLOWED_VISUAL_QUALITY_ATTRS = frozenset({"shadowsize", "offsamples"})
ALLOWED_VISUAL_HEADLIGHT_ATTRS = frozenset({"active", "ambient", "diffuse", "specular"})
ALLOWED_VISUAL_MAP_ATTRS = frozenset({"shadowscale", "shadowclip", "znear"})
ALLOWED_VISUAL_CHILDREN = {
    "global": ALLOWED_VISUAL_GLOBAL_ATTRS,
    "quality": ALLOWED_VISUAL_QUALITY_ATTRS,
    "headlight": ALLOWED_VISUAL_HEADLIGHT_ATTRS,
    "map": ALLOWED_VISUAL_MAP_ATTRS,
}
ALLOWED_SKYBOX_ATTRS = frozenset({"name", "type", "builtin", "rgb1", "rgb2", "width", "height", "mark", "markrgb"})
ALLOWED_MATERIAL_ATTRS = frozenset({"specular", "shininess", "reflectance"})
ALLOWED_LIGHT_ATTRS = frozenset({
    "name", "pos", "dir", "type", "directional", "mode", "active",
    "castshadow", "cutoff", "exponent", "attenuation", "bulbradius",
    "ambient", "diffuse", "specular", "range", "intensity", "target",
})

# Keywords identifying robot or manipulated/sensitive bodies/geoms/materials
ROBOT_NAME_RE = re.compile(
    r"(?:^|[_\-/])(?:robot|panda|franka|piper|g1|unitree|pelvis|torso|waist|"
    r"shoulder|elbow|wrist|forearm|upper_arm|hand|palm|finger|thumb|gripper|"
    r"hip|thigh|knee|shin|ankle|foot|toe|head|neck|link\d*|arm|leg|mid360|"
    r"d435|rubber_hand|logo|flange|ee)(?:$|[_\-/\d])",
    re.IGNORECASE,
)
PHOTOREAL_PANEL_RE = re.compile(r"^photoreal_(?:panel|pbr|skybox)", re.IGNORECASE)
FLOOR_LIKE_RE = re.compile(r"(?:^|[_\-/])(?:floor|ground|carpet|tile|concrete|wood_floor|table|tabletop|desk|workbench|counter)(?:$|[_\-/])", re.IGNORECASE)

# MjModel scalar & array physics fields checked verbatim via SHA-256
PHYSICS_SCALAR_FIELDS = (
    "nq", "nv", "nu", "na", "nbody", "njnt", "ngeom", "nsite", "ncam",
    "nmesh", "nskin", "nflex", "nhfield", "npair", "nexclude", "neq",
    "ntendon", "nwrap", "nsensor", "nkey", "ntree", "nmat",
)

PHYSICS_OPT_FIELDS = (
    "timestep", "gravity", "wind", "magnetic", "density", "viscosity",
    "impratio", "o_margin", "o_solref", "o_solimp", "o_friction",
    "integrator", "cone", "jacobian", "solver", "iterations",
    "ls_iterations", "noslip_iterations", "ccd_iterations",
    "tolerance", "ls_tolerance", "noslip_tolerance", "ccd_tolerance",
    "disableflags", "enableflags", "sdf_iterations", "sdf_initpoints",
)

PHYSICS_ARRAY_FIELDS = (
    # Geoms (strictly excludes geom_rgba, geom_matid, geom_group if untouched)
    "geom_type", "geom_contype", "geom_conaffinity", "geom_condim",
    "geom_bodyid", "geom_dataid", "geom_matid", "geom_group", "geom_sameframe",
    "geom_size", "geom_rbound", "geom_pos", "geom_quat",
    "geom_friction", "geom_margin", "geom_gap", "geom_solmix",
    "geom_solref", "geom_solimp", "geom_priority", "geom_fluid",
    "geom_rgba",
    # Bodies
    "body_parentid", "body_rootid", "body_weldid", "body_mocapid",
    "body_jntnum", "body_jntadr", "body_dofnum", "body_dofadr",
    "body_pos", "body_quat", "body_ipos", "body_iquat",
    "body_mass", "body_subtreemass", "body_inertia", "body_invweight0",
    "body_gravcomp",
    # Joints
    "jnt_type", "jnt_qposadr", "jnt_dofadr", "jnt_bodyid",
    "jnt_limited", "jnt_actfrclimited", "jnt_solref", "jnt_solimp",
    "jnt_pos", "jnt_axis", "jnt_stiffness", "jnt_range",
    "jnt_actfrcrange", "jnt_margin",
    # DOFs
    "dof_bodyid", "dof_jntid", "dof_parentid", "dof_armature",
    "dof_damping", "dof_invweight0", "dof_frictionloss",
    "dof_solref", "dof_solimp",
    # Actuators
    "actuator_trntype", "actuator_dyntype", "actuator_gaintype",
    "actuator_biastype", "actuator_trnid", "actuator_ctrllimited",
    "actuator_forcelimited", "actuator_actlimited", "actuator_dynprm",
    "actuator_gainprm", "actuator_biasprm", "actuator_ctrlrange",
    "actuator_forcerange", "actuator_actrange", "actuator_gear",
    "actuator_cranklength", "actuator_acc0", "actuator_lengthrange",
    # Contact pairs, excludes, equalities, tendons, sensors
    "pair_dim", "pair_geom1", "pair_geom2", "pair_signature",
    "pair_solref", "pair_solreffriction", "pair_solimp",
    "pair_margin", "pair_gap", "pair_friction",
    "exclude_signature",
    "eq_type", "eq_obj1id", "eq_obj2id", "eq_objtype", "eq_active0",
    "eq_solref", "eq_solimp", "eq_data",
    "tendon_adr", "tendon_num", "tendon_limited", "tendon_actfrclimited",
    "tendon_solref_lim", "tendon_solimp_lim", "tendon_solref_fri", "tendon_solimp_fri",
    "tendon_range", "tendon_actfrcrange", "tendon_margin", "tendon_stiffness",
    "tendon_damping", "tendon_armature", "tendon_frictionloss", "tendon_lengthspring",
    "tendon_length0", "tendon_invweight0",
    "sensor_type", "sensor_datatype", "sensor_needstage", "sensor_objtype",
    "sensor_objid", "sensor_reftype", "sensor_refid", "sensor_dim",
    "sensor_adr", "sensor_cutoff", "sensor_noise",
    # Keyframes & initial state
    "key_time", "key_qpos", "key_qvel", "key_act", "key_mpos", "key_mquat", "key_ctrl",
    "qpos0", "qpos_spring",
    # Cameras & sites (poses and intrinsics untouched)
    "cam_mode", "cam_bodyid", "cam_targetbodyid", "cam_pos", "cam_quat",
    "cam_fovy", "cam_ipd", "cam_intrinsic", "cam_sensorsize", "cam_resolution",
    "site_type", "site_bodyid", "site_size", "site_pos", "site_quat",
    # Flex (if present)
    "flex_dim", "flex_vertnum", "flex_edgenum", "flex_elemnum",
    "flex_vertadr", "flex_edgeadr", "flex_elemadr", "flex_vert",
    "flex_edge", "flex_elem", "flex_friction", "flex_margin",
    "flex_gap", "flex_solref", "flex_solimp", "flex_condim",
    "flex_contype", "flex_conaffinity", "flex_damping", "flex_edgestiffness",
    "flex_edgedamping",
    # Collision/geometry mesh & heightfield payload
    "mesh_vertadr", "mesh_vertnum", "mesh_faceadr", "mesh_facenum",
    "mesh_graphadr", "mesh_vert", "mesh_face", "mesh_graph",
    "mesh_pos", "mesh_quat", "mesh_scale",
    "hfield_size", "hfield_nrow", "hfield_ncol", "hfield_adr", "hfield_data",
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _fmt_vec(vals: list[float] | tuple[float, ...] | np.ndarray, ndigits: int = 4) -> str:
    fmt = f"{{:.{ndigits}f}}"
    return " ".join(fmt.format(float(v)) for v in vals)


def _parse_floats(val: str | None) -> list[float] | None:
    if val is None:
        return None
    parts = val.strip().split()
    if not parts:
        return None
    try:
        return [float(p) for p in parts]
    except ValueError:
        return None


def _parse_int(val: str | None, default: int = 0) -> int:
    if val is None:
        return default
    try:
        return int(round(float(val.strip())))
    except ValueError:
        return default


def _parse_bool(val: str | None, default: bool = False) -> bool:
    if val is None:
        return default
    s = val.strip().lower()
    if s in ("true", "1", "yes"):
        return True
    if s in ("false", "0", "no"):
        return False
    return default


def _is_comment(elem: ET.Element) -> bool:
    return elem.tag is ET.Comment or callable(elem.tag)


def _parse_xml_with_comments(path: Path) -> ET.ElementTree:
    parser = ET.XMLParser(target=ET.TreeBuilder(insert_comments=True))
    return ET.parse(path, parser=parser)


def _atomic_write_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.is_symlink():
        path.unlink()
    fd, tmp_name = tempfile.mkstemp(dir=str(path.parent), prefix=f".{path.name}.", suffix=".tmp")
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, path)
    except Exception:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def _stage_sibling_assets(in_xml: Path, out_xml: Path, orig_root: ET.Element | None = None) -> list[str]:
    """When writing out_xml into a different directory, symlink sibling assets without editing XML paths."""
    src_dir = in_xml.resolve().parent
    dst_dir = out_xml.resolve().parent
    dst_dir.mkdir(parents=True, exist_ok=True)
    if src_dir == dst_dir:
        return []
    if orig_root is not None:
        for comp in orig_root.findall(".//compiler"):
            for attr in ("assetdir", "meshdir", "texturedir"):
                val = comp.get(attr)
                if val and ".." in Path(val).parts:
                    raise ValueError(f"Unsupported parent-relative compiler@{attr}={val!r} when staging across dirs")
        for inc in orig_root.findall(".//include"):
            val = inc.get("file")
            if val and ".." in Path(val).parts:
                raise ValueError(f"Unsupported parent-relative include@file={val!r} when staging across dirs")
    linked: list[str] = []
    for entry in sorted(src_dir.iterdir()):
        if entry.name == in_xml.name or entry.name.startswith(".") or entry.name == out_xml.name:
            continue
        # Skip unrelated output videos/reports (preserve .jpg/.jpeg/.png textures!)
        if entry.is_file() and entry.suffix.lower() in (".mp4", ".log", ".json", ".md"):
            continue
        if entry.is_file() and entry.name in (
            "after_main.png", "after_side.png", "before_main.png", "before_side.png",
            "bg_clean.png", "comparison_sheet.png", "debug_masks.png", "orbit_360_grid.png",
            "compare.jpg",
        ):
            continue
        dst = dst_dir / entry.name
        if dst.exists() or dst.is_symlink():
            if dst.resolve() == entry.resolve():
                continue
            raise FileExistsError(f"Staging collision at {dst} (points to {dst.resolve()}, expected {entry.resolve()})")
        os.symlink(entry.resolve(), dst)
        linked.append(entry.name)
    return linked


# ============================================================================
# Visual metrics (exact evaluation1217/release21/score.py + photoreal_room)
# ============================================================================

def compute_official_metrics(real_bgr: np.ndarray, sim_bgr: np.ndarray) -> dict[str, Any]:
    """Exact formula from evaluation1217/release21/score.py."""
    a, b = [cv2.resize(f, (OFFICIAL_EVAL_W, OFFICIAL_EVAL_H), interpolation=cv2.INTER_AREA) for f in (real_bgr, sim_bgr)]
    lab = [cv2.cvtColor(f.astype(np.float32) / 255.0, cv2.COLOR_BGR2LAB) for f in (a, b)]
    color = float(np.linalg.norm(lab[0] - lab[1], axis=2).mean())
    gray = [cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) for f in (a, b)]
    edges = [cv2.Canny(f, 50, 120) > 0 for f in gray]
    distances = [cv2.distanceTransform((~e).astype("uint8"), cv2.DIST_L2, 5) for e in edges]
    precision, recall = [
        float(np.mean(distances[i][edges[1 - i]] <= 3.0)) if edges[1 - i].any() else 0.0
        for i in range(2)
    ]
    smooth = lambda im: cv2.GaussianBlur(im, (11, 11), 1.5)
    u, v = [f.astype("float64") for f in gray]
    m, n = smooth(u), smooth(v)
    s, t, c = smooth(u * u) - m * m, smooth(v * v) - n * n, smooth(u * v) - m * n
    a1, a2 = (0.01 * 255.0) ** 2, (0.03 * 255.0) ** 2
    ssim = ((2.0 * m * n + a1) * (2.0 * c + a2) / ((m * m + n * n + a1) * (s + t + a2)))[5:-5, 5:-5]
    marginal = [np.sort(z.reshape(-1, 3), axis=0) for z in lab]
    q = np.abs(marginal[0] - marginal[1]).mean(axis=0, dtype=np.float64)
    return {
        "ssim": round(float(ssim.mean()), 4),
        "ssim_raw": float(ssim.mean()),
        "edge_f1": round(2.0 * precision * recall / max(precision + recall, 1e-10), 4),
        "edge_f1_raw": float(2.0 * precision * recall / max(precision + recall, 1e-10)),
        "delta_e": round(color, 2),
        "delta_e_raw": float(color),
        "tone_distance": round(float(q[0]), 3),
        "chromatic_distance": round(float(q[1:].mean()), 3),
        "aspect_change": bool(abs(real_bgr.shape[1] * sim_bgr.shape[0] / max(float(sim_bgr.shape[1] * real_bgr.shape[0]), 1e-9) - 1.0) > 0.02),
    }


def compute_photoreal_metrics(real_bgr: np.ndarray, sim_bgr: np.ndarray) -> dict[str, float]:
    """Full-res RGB SSIM + uint8 Lab L2 + Canny(60,150) dilate 5x5 (matches photoreal_room_builder.py)."""
    h, w = real_bgr.shape[:2]
    sim_r = cv2.resize(sim_bgr, (w, h), interpolation=cv2.INTER_AREA) if sim_bgr.shape[:2] != (h, w) else sim_bgr
    lab_r = cv2.cvtColor(real_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    lab_s = cv2.cvtColor(sim_r, cv2.COLOR_BGR2LAB).astype(np.float32)
    lab_dist = float(np.linalg.norm(lab_r - lab_s, axis=2).mean())
    lum_diff = float(lab_r[:, :, 0].mean() - lab_s[:, :, 0].mean())

    er = cv2.Canny(cv2.cvtColor(real_bgr, cv2.COLOR_BGR2GRAY), 60, 150) > 0
    es = cv2.Canny(cv2.cvtColor(sim_r, cv2.COLOR_BGR2GRAY), 60, 150) > 0
    k = np.ones((5, 5), np.uint8)
    dr = cv2.dilate(er.astype(np.uint8), k) > 0
    ds = cv2.dilate(es.astype(np.uint8), k) > 0
    prec = float((es & dr).sum()) / (float(es.sum()) + 1e-6)
    rec = float((er & ds).sum()) / (float(er.sum()) + 1e-6)
    edge_f1 = 2.0 * prec * rec / (prec + rec + 1e-6)

    af, bf = real_bgr.astype(np.float64), sim_r.astype(np.float64)
    c1, c2 = (0.01 * 255.0) ** 2, (0.03 * 255.0) ** 2
    vals = []
    for ch in range(3):
        x, y = af[:, :, ch], bf[:, :, ch]
        mx = cv2.GaussianBlur(x, (11, 11), 1.5, borderType=cv2.BORDER_REFLECT)
        my = cv2.GaussianBlur(y, (11, 11), 1.5, borderType=cv2.BORDER_REFLECT)
        sx2 = cv2.GaussianBlur(x * x, (11, 11), 1.5, borderType=cv2.BORDER_REFLECT) - mx * mx
        sy2 = cv2.GaussianBlur(y * y, (11, 11), 1.5, borderType=cv2.BORDER_REFLECT) - my * my
        sxy = cv2.GaussianBlur(x * y, (11, 11), 1.5, borderType=cv2.BORDER_REFLECT) - mx * my
        vals.append(float((((2.0 * mx * my + c1) * (2.0 * sxy + c2)) / ((mx * mx + my * my + c1) * (sx2 + sy2 + c2))).mean()))
    return {
        "ssim_rgb": round(float(np.mean(vals)), 4),
        "edge_f1_60_150": round(edge_f1, 4),
        "lab_dist_u8": round(lab_dist, 3),
        "lum_diff_u8": round(lum_diff, 3),
    }


def compute_image_stats(
    bgr: np.ndarray,
    black_thresh: int = 5,
    sky_mask: np.ndarray | None = None,
) -> dict[str, float]:
    """Compute dark-pixel ratios, true sky-void black ratio (if seg mask supplied), clipping, and luma stats."""
    mx = bgr.max(axis=2)
    mn = bgr.min(axis=2)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float64)
    out = {
        "mean_luma": round(float(gray.mean()), 2),
        "std_luma": round(float(gray.std()), 2),
        "p05_luma": round(float(np.percentile(gray, 5)), 1),
        "p95_luma": round(float(np.percentile(gray, 95)), 1),
        "black_exact_pct": round(float((mx == 0).mean() * 100.0), 3),
        "dark_px_le5_pct": round(float((mx <= black_thresh).mean() * 100.0), 3),
        "near_black_10_pct": round(float((mx <= 10).mean() * 100.0), 3),
        "clipped_all_250_pct": round(float((mn >= 250).mean() * 100.0), 3),
        "clipped_any_250_pct": round(float((mx >= 250).mean() * 100.0), 3),
        "clipped_all_255_pct": round(float((mn == 255).mean() * 100.0), 3),
    }
    if sky_mask is not None and sky_mask.shape == mx.shape:
        out["sky_bg_total_pct"] = round(float(sky_mask.mean() * 100.0), 3)
        out["sky_black_void_pct"] = round(float((sky_mask & (mx <= black_thresh)).mean() * 100.0), 3)
    else:
        out["sky_bg_total_pct"] = -1.0
        out["sky_black_void_pct"] = -1.0
    return out


def load_reference_frame(frame_path: Path | None, video_path: Path | None) -> np.ndarray | None:
    if frame_path is not None:
        img = cv2.imread(str(frame_path), cv2.IMREAD_COLOR)
        if img is None:
            raise FileNotFoundError(f"Failed to read reference frame: {frame_path}")
        return img
    if video_path is not None:
        cap = cv2.VideoCapture(str(video_path))
        try:
            ok, img = cap.read()
        finally:
            cap.release()
        if not ok or img is None:
            raise FileNotFoundError(f"Failed to read first frame of video: {video_path}")
        return img
    return None


# ============================================================================
# Scene introspection & static-background material classification
# ============================================================================

def reset_to_keyframe(m: mj.MjModel, d: mj.MjData, keyframe: str) -> str | None:
    if keyframe and keyframe != "auto":
        kid = mj.mj_name2id(m, mj.mjtObj.mjOBJ_KEY, keyframe)
        if kid >= 0:
            mj.mj_resetDataKeyframe(m, d, kid)
            mj.mj_forward(m, d)
            return keyframe
    else:
        for cand in ("stand", "arm_home", "home"):
            kid = mj.mj_name2id(m, mj.mjtObj.mjOBJ_KEY, cand)
            if kid >= 0:
                mj.mj_resetDataKeyframe(m, d, kid)
                mj.mj_forward(m, d)
                return cand
        if m.nkey > 0:
            mj.mj_resetDataKeyframe(m, d, 0)
            mj.mj_forward(m, d)
            return mj.mj_id2name(m, mj.mjtObj.mjOBJ_KEY, 0) or "key_0"
    mj.mj_resetData(m, d)
    mj.mj_forward(m, d)
    return None


def select_cameras(m: mj.MjModel) -> tuple[str | None, str | None, str | None]:
    names = [mj.mj_id2name(m, mj.mjtObj.mjOBJ_CAMERA, i) for i in range(m.ncam)]
    main_cam = "main_cam" if "main_cam" in names else next((n for n in names if n), None)
    side_cam = next((c for c in ("side_cam", "action_cam", "overview_cam", "oblique_cam") if c in names and c != main_cam), None)
    aux_cam = next((c for c in ("overview_cam", "oblique_cam", "side_cam", "watch_cam", "robot_check_cam") if c in names and c not in (main_cam, side_cam)), None)
    return main_cam, side_cam, aux_cam


def classify_static_bg_materials(
    m: mj.MjModel,
    root: ET.Element,
    preserve_photoreal: bool = True,
) -> tuple[set[str], set[str]]:
    """Return (allowed_static_bg_mat_names, floor_like_mat_names).

    Strictly excludes any material referenced by:
      - any body with joints (robot links OR free-joint movable objects)
      - any descendant of a jointed body
      - any body or geom matching ROBOT_NAME_RE
      - any flexcomp / tendon / site / skin
      - any transparent (alpha < 0.99) or strongly emissive (emission > 0.25) material
      - photoreal_* panels (when preserve_photoreal=True)
    """
    dynamic_bodies: set[int] = set()
    for ji in range(m.njnt):
        bi = int(m.jnt_bodyid[ji])
        dynamic_bodies.add(bi)
    for bi in range(1, m.nbody):
        if int(m.body_mocapid[bi]) >= 0:
            dynamic_bodies.add(bi)
            continue
        bname = mj.mj_id2name(m, mj.mjtObj.mjOBJ_BODY, bi) or ""
        if ROBOT_NAME_RE.search(bname):
            dynamic_bodies.add(bi)
    # Propagate down kinematic tree
    changed = True
    while changed:
        changed = False
        for bi in range(1, m.nbody):
            if bi not in dynamic_bodies and int(m.body_parentid[bi]) in dynamic_bodies:
                dynamic_bodies.add(bi)
                changed = True

    forbidden_mats: set[str] = set()
    static_mats: set[str] = set()
    floor_like_mats: set[str] = set()

    for gi in range(m.ngeom):
        mid = int(m.geom_matid[gi])
        if mid < 0:
            continue
        mname = mj.mj_id2name(m, mj.mjtObj.mjOBJ_MATERIAL, mid)
        if not mname:
            continue
        bi = int(m.geom_bodyid[gi])
        gname = mj.mj_id2name(m, mj.mjtObj.mjOBJ_GEOM, gi) or ""
        bname = mj.mj_id2name(m, mj.mjtObj.mjOBJ_BODY, bi) or ""
        if bi in dynamic_bodies or ROBOT_NAME_RE.search(gname) or ROBOT_NAME_RE.search(bname) or ROBOT_NAME_RE.search(mname):
            forbidden_mats.add(mname)
        else:
            static_mats.add(mname)
            gtype = int(m.geom_type[gi])
            if gtype == int(mj.mjtGeom.mjGEOM_PLANE) or FLOOR_LIKE_RE.search(gname) or FLOOR_LIKE_RE.search(mname):
                floor_like_mats.add(mname)

    for fi in range(int(getattr(m, "nflex", 0))):
        mid = int(m.flex_matid[fi])
        if mid >= 0:
            mname = mj.mj_id2name(m, mj.mjtObj.mjOBJ_MATERIAL, mid)
            if mname:
                forbidden_mats.add(mname)
    for ti in range(int(getattr(m, "ntendon", 0))):
        mid = int(m.tendon_matid[ti])
        if mid >= 0:
            mname = mj.mj_id2name(m, mj.mjtObj.mjOBJ_MATERIAL, mid)
            if mname:
                forbidden_mats.add(mname)
    for si in range(int(getattr(m, "nsite", 0))):
        mid = int(m.site_matid[si])
        if mid >= 0:
            mname = mj.mj_id2name(m, mj.mjtObj.mjOBJ_MATERIAL, mid)
            if mname:
                forbidden_mats.add(mname)
    for ki in range(int(getattr(m, "nskin", 0))):
        if hasattr(m, "skin_matid"):
            mid = int(m.skin_matid[ki])
            if mid >= 0:
                mname = mj.mj_id2name(m, mj.mjtObj.mjOBJ_MATERIAL, mid)
                if mname:
                    forbidden_mats.add(mname)

    # Filter against explicit <asset><material> nodes in root XML using compiled properties
    allowed: set[str] = set()
    for mat in root.findall("./asset/material"):
        name = mat.get("name")
        if not name or name in forbidden_mats or name not in static_mats:
            continue
        if preserve_photoreal and PHOTOREAL_PANEL_RE.search(name):
            continue
        low = name.lower()
        if any(k in low for k in ("glass", "window", "screen", "mirror", "display", "led", "lamp", "light", "bulb", "metal", "steel", "chrome", "aluminum")):
            continue
        mid = mj.mj_name2id(m, mj.mjtObj.mjOBJ_MATERIAL, name)
        if mid >= 0:
            if float(m.mat_rgba[mid, 3]) < 0.99:
                continue
            if float(m.mat_emission[mid]) > 0.25:
                continue
        allowed.add(name)

    return allowed, floor_like_mats & allowed


def compute_workspace_focus(m: mj.MjModel, d: mj.MjData, main_cam: str | None) -> tuple[np.ndarray, float, np.ndarray]:
    """Return (focus_center_xyz, approx_radius_m, cam_pos_xyz) for anchoring lights."""
    pts = []
    for ji in range(m.njnt):
        bi = int(m.jnt_bodyid[ji])
        if bi > 0:
            p = d.xpos[bi]
            if np.all(np.isfinite(p)):
                pts.append(p.copy())
    if not pts:
        for gi in range(m.ngeom):
            if int(m.geom_type[gi]) == int(mj.mjtGeom.mjGEOM_PLANE):
                continue
            p = d.geom_xpos[gi]
            if np.all(np.isfinite(p)) and float(np.linalg.norm(p)) < 8.0:
                pts.append(p.copy())
    if pts:
        arr = np.vstack(pts)
        center = np.median(arr, axis=0)
        span = np.percentile(arr, 90, axis=0) - np.percentile(arr, 10, axis=0)
        radius = float(np.clip(0.5 * np.linalg.norm(span[:2]), 0.45, 2.5))
    else:
        center = np.array([0.0, 0.0, 0.85], dtype=np.float64)
        radius = 0.9

    cam_pos = center + np.array([0.0, -1.6, 0.65], dtype=np.float64)
    if main_cam:
        cid = mj.mj_name2id(m, mj.mjtObj.mjOBJ_CAMERA, main_cam)
        if cid >= 0:
            cp = d.cam_xpos[cid]
            if np.all(np.isfinite(cp)):
                cam_pos = cp.copy()
    return center, radius, cam_pos


def infer_interior_bounds(m: mj.MjModel, d: mj.MjData, focus_center: np.ndarray) -> dict[str, float | None]:
    """Detect enclosing static worldbody ceiling/wall planes so lights sit safely inside the room."""
    bounds: dict[str, float | None] = {"xmin": None, "xmax": None, "ymin": None, "ymax": None, "zmax": None}
    fx, fy, fz = float(focus_center[0]), float(focus_center[1]), float(focus_center[2])
    for gi in range(m.ngeom):
        if int(m.geom_bodyid[gi]) != 0 or int(m.geom_type[gi]) != int(mj.mjtGeom.mjGEOM_BOX):
            continue
        gname = (mj.mj_id2name(m, mj.mjtObj.mjOBJ_GEOM, gi) or "").lower()
        pos = d.geom_xpos[gi]
        mat = np.abs(d.geom_xmat[gi].reshape(3, 3))
        ext = mat @ m.geom_size[gi, :3]
        if ("ceiling" in gname or "roof" in gname) or (
            ext[2] <= 0.16 and ext[0] >= 0.6 and ext[1] >= 0.6
            and (pos[0] - ext[0] <= fx <= pos[0] + ext[0])
            and (pos[1] - ext[1] <= fy <= pos[1] + ext[1])
            and (pos[2] - ext[2] > fz + 0.55)
        ):
            z_bot = float(pos[2] - ext[2])
            if z_bot > fz + 0.55:
                bounds["zmax"] = z_bot if bounds["zmax"] is None else min(bounds["zmax"], z_bot)
        if "wall" in gname:
            if ext[0] <= 0.15 and ext[2] >= 0.6:
                if pos[0] < fx - 0.3:
                    val = float(pos[0] + ext[0])
                    bounds["xmin"] = val if bounds["xmin"] is None else max(bounds["xmin"], val)
                elif pos[0] > fx + 0.3:
                    val = float(pos[0] - ext[0])
                    bounds["xmax"] = val if bounds["xmax"] is None else min(bounds["xmax"], val)
            if ext[1] <= 0.15 and ext[2] >= 0.6:
                if pos[1] < fy - 0.3:
                    val = float(pos[1] + ext[1])
                    bounds["ymin"] = val if bounds["ymin"] is None else max(bounds["ymin"], val)
                elif pos[1] > fy + 0.3:
                    val = float(pos[1] - ext[1])
                    bounds["ymax"] = val if bounds["ymax"] is None else min(bounds["ymax"], val)
    return bounds


def _clamp_inside_room(pt: np.ndarray, bounds: dict[str, float | None] | None, margin_xy: float = 0.25, margin_z: float = 0.16) -> np.ndarray:
    p = pt.copy()
    if not bounds:
        return p
    xmin, xmax = bounds.get("xmin"), bounds.get("xmax")
    if xmin is not None and xmax is not None and (float(xmax) - float(xmin) > 2.0 * margin_xy):
        p[0] = float(np.clip(p[0], float(xmin) + margin_xy, float(xmax) - margin_xy))
    ymin, ymax = bounds.get("ymin"), bounds.get("ymax")
    if ymin is not None and ymax is not None and (float(ymax) - float(ymin) > 2.0 * margin_xy):
        p[1] = float(np.clip(p[1], float(ymin) + margin_xy, float(ymax) - margin_xy))
    zmax = bounds.get("zmax")
    if zmax is not None:
        p[2] = min(p[2], float(zmax) - margin_z)
    return p


def infer_skybox_colors(
    real_bgr: np.ndarray | None,
    base_main_bgr: np.ndarray | None,
    warmth: str = "neutral",
) -> tuple[list[float], list[float]]:
    """Derive soft indoor gradient (rgb1_top, rgb2_horizon) in [0.40, 0.88]."""
    sample = real_bgr if real_bgr is not None else base_main_bgr
    if sample is not None and sample.size > 0:
        h = sample.shape[0]
        top_strip = sample[: max(4, h // 3), :, :]
        rgb = top_strip[:, :, ::-1].reshape(-1, 3).astype(np.float64) / 255.0
        # Exclude dead-black pixels if sampling a baseline sim render
        valid = rgb.max(axis=1) > 0.08
        if valid.sum() > 32:
            med = np.median(rgb[valid], axis=0)
            # Desaturate slightly toward neutral indoor plaster
            gray = float(med.mean())
            base = 0.60 * med + 0.40 * gray
            rgb1 = np.clip(base * 1.12, 0.56, 0.86)
            rgb2 = np.clip(base * 0.86, 0.42, 0.72)
            if warmth == "warm":
                rgb1 = np.clip(rgb1 * np.array([1.03, 1.00, 0.95]), 0.45, 0.88)
                rgb2 = np.clip(rgb2 * np.array([1.02, 1.00, 0.95]), 0.38, 0.75)
            elif warmth == "cool":
                rgb1 = np.clip(rgb1 * np.array([0.96, 1.00, 1.04]), 0.45, 0.88)
                rgb2 = np.clip(rgb2 * np.array([0.96, 1.00, 1.03]), 0.38, 0.75)
            return rgb1.tolist(), rgb2.tolist()
    if warmth == "warm":
        return [0.80, 0.78, 0.73], [0.58, 0.56, 0.52]
    if warmth == "cool":
        return [0.74, 0.78, 0.82], [0.53, 0.56, 0.60]
    return [0.78, 0.79, 0.80], [0.56, 0.57, 0.59]


# ============================================================================
# XML candidate builder (pure visual only)
# ============================================================================

def _ensure_single_visual(root: ET.Element) -> ET.Element:
    vis_list = [c for c in root if not _is_comment(c) and c.tag == "visual"]
    if len(vis_list) > 1:
        raise ValueError(f"Ambiguous XML: found {len(vis_list)} <visual> blocks; expected at most 1")
    if vis_list:
        return vis_list[0]
    vis = ET.Element("visual")
    root.insert(0, vis)
    return vis


def _ensure_child(parent: ET.Element, tag: str) -> ET.Element:
    for c in parent:
        if not _is_comment(c) and c.tag == tag:
            return c
    el = ET.SubElement(parent, tag)
    return el


def _ensure_asset(root: ET.Element) -> ET.Element:
    assets = [c for c in root if not _is_comment(c) and c.tag == "asset"]
    if len(assets) > 1:
        raise ValueError(f"Ambiguous XML: found {len(assets)} <asset> blocks; expected at most 1")
    if assets:
        return assets[0]
    asset = ET.Element("asset")
    idx = 0
    for i, c in enumerate(root):
        if not _is_comment(c) and c.tag in ("compiler", "option", "size", "visual", "default"):
            idx = i + 1
    root.insert(idx, asset)
    return asset


def _collect_existing_names(root: ET.Element) -> set[str]:
    names: set[str] = set()
    for el in root.iter():
        if not _is_comment(el):
            n = el.get("name")
            if n:
                names.add(n)
    return names


def _unique_name(base: str, used: set[str]) -> str:
    if base not in used:
        used.add(base)
        return base
    k = 1
    while f"{base}_{k}" in used:
        k += 1
    name = f"{base}_{k}"
    used.add(name)
    return name


def _normalize(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    if n < 1e-9:
        return np.array([0.0, 0.0, -1.0], dtype=np.float64)
    return v / n


def build_polished_tree(
    orig_tree: ET.ElementTree,
    *,
    allowed_mats: set[str],
    floor_like_mats: set[str],
    focus_center: np.ndarray,
    radius: float,
    cam_pos: np.ndarray,
    min_offwidth: int,
    min_offheight: int,
    shadowsize: int,
    offsamples: int,
    preserve_higher_quality: bool,
    sky_rgb1: list[float],
    sky_rgb2: list[float],
    replace_existing_skybox: bool,
    light_strategy: str,
    exposure_gain: float,
    warmth_shift: float,
    headlight_scale: float,
    enable_shadow_key: bool,
    damp_materials: bool,
    max_bg_specular: float,
    max_bg_shininess: float,
    max_bg_reflectance: float,
    subtle_floor_reflectance: float,
    shadowscale: float | None,
    max_znear_m: float | None = None,
    compiled_model: mj.MjModel | None = None,
    room_bounds: dict[str, float | None] | None = None,
    side_cam_pos: np.ndarray | None = None,
    side_lift: float = 0.0,
) -> tuple[ET.ElementTree, dict[str, Any]]:
    """Construct a deep-copied XML tree with strictly whitelisted visual edits."""
    tree = copy.deepcopy(orig_tree)
    root = tree.getroot()
    used_names = _collect_existing_names(root)
    summary: dict[str, Any] = {
        "light_strategy": light_strategy,
        "exposure_gain": round(exposure_gain, 4),
        "warmth_shift": round(warmth_shift, 4),
        "headlight_scale": round(headlight_scale, 4),
        "side_lift": round(side_lift, 4),
        "skybox_action": "none",
        "damped_materials": [],
        "lights_before": 0,
        "lights_after": 0,
    }

    # 1. <visual> (single block, merged if present)
    vis = _ensure_single_visual(root)
    g_el = _ensure_child(vis, "global")
    cur_ow = _parse_int(g_el.get("offwidth"), 0)
    cur_oh = _parse_int(g_el.get("offheight"), 0)
    new_ow = max(cur_ow, min_offwidth) if min_offwidth > 0 else cur_ow
    new_oh = max(cur_oh, min_offheight) if min_offheight > 0 else cur_oh
    if new_ow > 0 and new_ow != cur_ow:
        g_el.set("offwidth", str(new_ow))
    if new_oh > 0 and new_oh != cur_oh:
        g_el.set("offheight", str(new_oh))

    q_el = _ensure_child(vis, "quality")
    cur_ss = _parse_int(q_el.get("shadowsize"), 0)
    cur_os = _parse_int(q_el.get("offsamples"), 0)
    new_ss = max(cur_ss, shadowsize) if preserve_higher_quality else shadowsize
    new_os = max(cur_os, offsamples) if preserve_higher_quality else offsamples
    if new_ss > 0:
        q_el.set("shadowsize", str(new_ss))
    if new_os > 0:
        q_el.set("offsamples", str(new_os))
    summary["visual_quality"] = {"offwidth": g_el.get("offwidth"), "offheight": g_el.get("offheight"), "shadowsize": new_ss, "offsamples": new_os}

    if shadowscale is not None and shadowscale > 0:
        m_el = _ensure_child(vis, "map")
        m_el.set("shadowscale", f"{shadowscale:.3f}")
    if max_znear_m is not None and max_znear_m > 0 and compiled_model is not None:
        ext = max(0.1, float(compiled_model.stat.extent))
        cur_znear_m = float(compiled_model.vis.map.znear) * ext
        if cur_znear_m > max_znear_m:
            new_znear_rel = max(0.0005, max_znear_m / ext)
            m_el = _ensure_child(vis, "map")
            m_el.set("znear", f"{new_znear_rel:.5f}")
            summary["znear_adjusted"] = {"extent_m": round(ext, 3), "before_m": round(cur_znear_m, 4), "after_rel": round(new_znear_rel, 5), "after_m": round(new_znear_rel * ext, 4)}

    # 2. <asset> skybox
    asset = _ensure_asset(root)
    existing_skies = [t for t in asset if not _is_comment(t) and t.tag == "texture" and t.get("type") == "skybox"]
    if not existing_skies:
        sky_name = _unique_name("clp_indoor_skybox", used_names)
        sky = ET.Element("texture", {
            "name": sky_name,
            "type": "skybox",
            "builtin": "gradient",
            "rgb1": _fmt_vec(sky_rgb1, 4),
            "rgb2": _fmt_vec(sky_rgb2, 4),
            "width": "256",
            "height": "1536",
        })
        asset.append(sky)
        summary["skybox_action"] = f"added:{sky_name}"
    elif replace_existing_skybox:
        sky = existing_skies[0]
        if sky.get("file") is not None:
            sky.attrib.pop("file", None)
        sky.set("builtin", "gradient")
        sky.set("rgb1", _fmt_vec(sky_rgb1, 4))
        sky.set("rgb2", _fmt_vec(sky_rgb2, 4))
        if not sky.get("width"):
            sky.set("width", "256")
        if not sky.get("height"):
            sky.set("height", "1536")
        summary["skybox_action"] = f"updated:{sky.get('name', 'unnamed')}"
    else:
        summary["skybox_action"] = f"kept:{existing_skies[0].get('name', 'unnamed')}"

    # 3. <asset> gentle specular/shininess/reflectance damping on static background materials
    if damp_materials and allowed_mats:
        for mat in asset:
            if _is_comment(mat) or mat.tag != "material":
                continue
            mname = mat.get("name")
            if not mname or mname not in allowed_mats:
                continue
            touched = False
            mid = mj.mj_name2id(compiled_model, mj.mjtObj.mjOBJ_MATERIAL, mname) if compiled_model is not None else -1
            if mid >= 0 and compiled_model is not None:
                spec_val = float(compiled_model.mat_specular[mid])
                shin_val = float(compiled_model.mat_shininess[mid])
                refl_val = float(compiled_model.mat_reflectance[mid])
            else:
                spec = _parse_floats(mat.get("specular"))
                spec_val = spec[0] if spec else 0.5
                shin = _parse_floats(mat.get("shininess"))
                shin_val = shin[0] if shin else 0.5
                refl = _parse_floats(mat.get("reflectance"))
                refl_val = refl[0] if refl else 0.0
            if spec_val > max_bg_specular:
                mat.set("specular", f"{max_bg_specular:.3f}")
                touched = True
            if shin_val > max_bg_shininess:
                mat.set("shininess", f"{max_bg_shininess:.3f}")
                touched = True
            if refl_val > max_bg_reflectance:
                mat.set("reflectance", f"{max_bg_reflectance:.3f}")
                touched = True
            elif subtle_floor_reflectance > 0 and mname in floor_like_mats and refl_val < subtle_floor_reflectance:
                mat.set("reflectance", f"{min(subtle_floor_reflectance, max_bg_reflectance):.3f}")
                touched = True
            if touched:
                summary["damped_materials"].append(mname)

    # 4. <worldbody>/<light> and <visual>/<headlight>
    wb = next((c for c in root if not _is_comment(c) and c.tag == "worldbody"), None)
    if wb is None:
        raise ValueError("Scene XML has no <worldbody>")
    direct_lights = [c for c in list(wb) if not _is_comment(c) and c.tag == "light"]
    non_direct_lights = (int(compiled_model.nlight) - len(direct_lights)) if compiled_model is not None else (len(root.findall(".//light")) - len(direct_lights))
    max_direct = max(0, MAX_WORLD_LIGHTS - max(0, non_direct_lights))
    summary["lights_before"] = len(direct_lights)

    tint = np.array([1.0 + warmth_shift, 1.0 + 0.15 * warmth_shift, 1.0 - warmth_shift], dtype=np.float64)
    tint = np.clip(tint, 0.85, 1.15)

    if light_strategy == "quality_skybox_only":
        summary["lights_after"] = len(direct_lights)
    elif light_strategy == "blend_preserve":
        # Preserve existing light rig, apply bounded gain/warmth + tame harsh speculars + gentle headlight
        for lt in direct_lights:
            diff = _parse_floats(lt.get("diffuse"))
            if diff is not None and len(diff) == 3:
                nd = np.clip(np.array(diff) * exposure_gain * tint, 0.0, 0.95)
                lt.set("diffuse", _fmt_vec(nd, 4))
            amb = _parse_floats(lt.get("ambient"))
            if amb is not None and len(amb) == 3:
                na = np.clip(np.array(amb) * (0.5 + 0.5 * exposure_gain), 0.0, 0.65)
                lt.set("ambient", _fmt_vec(na, 4))
            sp = _parse_floats(lt.get("specular"))
            if sp is not None and len(sp) == 3:
                ns = np.clip(np.array(sp) * min(0.65, exposure_gain), 0.0, 0.22)
                lt.set("specular", _fmt_vec(ns, 4))
            elif sp is None:
                lt.set("specular", "0.0800 0.0800 0.0800")

        # Note: in blend_preserve we preserve each existing light's castshadow attribute
        # so scenes without shadows do not suddenly gain harsh OpenGL shadow seams.
        # Optional soft shadowless side-fill lift for dark 3rd-person views.
        if side_lift > 0.0:
            if len(direct_lights) < max_direct:
                sp_pos = (side_cam_pos.copy() if side_cam_pos is not None else (focus_center + np.array([1.2, -1.2, 1.0])))
                sp_pos[2] = max(sp_pos[2] + 0.25, float(focus_center[2]) + 0.85)
                sp_pos = _clamp_inside_room(sp_pos, room_bounds)
                sp_dir = _normalize(focus_center - sp_pos)
                # Use type="spot" with cutoff="180" (OpenGL omnidirectional) rather than
                # type="point" (mjLIGHT_POINT), which MuJoCo 4.1.0 classic OSMesa ignores.
                sf = ET.Element("light", {
                    "name": _unique_name("clp_side_fill", used_names),
                    "type": "spot",
                    "pos": _fmt_vec(sp_pos, 4),
                    "dir": _fmt_vec(sp_dir, 4),
                    "cutoff": "180",
                    "diffuse": _fmt_vec(np.clip(np.array([0.32, 0.33, 0.34]) * side_lift, 0.0, 0.48), 4),
                    "ambient": _fmt_vec(np.clip(np.array([0.10, 0.10, 0.10]) * side_lift, 0.0, 0.16), 4),
                    "specular": "0.0200 0.0200 0.0200",
                    "attenuation": "1.0 0.04 0.01",
                    "castshadow": "false",
                })
                wb.insert(len(direct_lights), sf)
                direct_lights.append(sf)
            else:
                # At 7-light budget (e.g. Franka3): gently lift existing shadowless fill lights
                for lt in direct_lights:
                    if not _parse_bool(lt.get("castshadow"), False):
                        diff = _parse_floats(lt.get("diffuse"))
                        if diff is not None and len(diff) == 3:
                            lt.set("diffuse", _fmt_vec(np.clip(np.array(diff) * (1.0 + 0.18 * side_lift), 0.0, 0.95), 4))
                        amb = _parse_floats(lt.get("ambient")) or [0.0, 0.0, 0.0]
                        lt.set("ambient", _fmt_vec(np.clip(np.array(amb[:3]) + 0.03 * side_lift, 0.0, 0.65), 4))

        # Handle headlight gently (avoid blowing out scenes that explicitly disabled headlight)
        hl_existing = next((c for c in vis if not _is_comment(c) and c.tag == "headlight"), None)
        if hl_existing is not None:
            ha = _parse_floats(hl_existing.get("ambient")) or [0.1, 0.1, 0.1]
            hd = _parse_floats(hl_existing.get("diffuse")) or [0.4, 0.4, 0.4]
            hs = _parse_floats(hl_existing.get("specular")) or [0.5, 0.5, 0.5]
            ha_new = np.clip(np.array(ha[:3]) * headlight_scale, 0.0, 0.30)
            hd_new = np.clip(np.array(hd[:3]) * headlight_scale, 0.0, 0.30)
            hs_new = np.clip(np.array(hs[:3]) * min(0.5, headlight_scale), 0.0, 0.06)
            hl_existing.set("ambient", _fmt_vec(ha_new, 4))
            hl_existing.set("diffuse", _fmt_vec(hd_new, 4))
            hl_existing.set("specular", _fmt_vec(hs_new, 4))
        elif headlight_scale != 1.0:
            # Explicit override of MuJoCo's harsh default specular (0.5)
            hl = ET.SubElement(vis, "headlight")
            hl.set("active", "1")
            hl.set("ambient", _fmt_vec(np.clip(np.array([0.10, 0.10, 0.10]) * headlight_scale, 0.0, 0.25), 4))
            hl.set("diffuse", _fmt_vec(np.clip(np.array([0.28, 0.28, 0.28]) * headlight_scale, 0.0, 0.35), 4))
            hl.set("specular", _fmt_vec(np.clip(np.array([0.06, 0.06, 0.06]) * headlight_scale, 0.0, 0.08), 4))
        summary["lights_after"] = len(direct_lights)

    elif light_strategy == "three_point":
        # Remove direct worldbody lights and install a clean soft 3-point indoor rig (<= 3 lights + headlight)
        for lt in direct_lights:
            wb.remove(lt)

        to_cam = cam_pos - focus_center
        horiz = np.array([to_cam[0], to_cam[1], 0.0], dtype=np.float64)
        if float(np.linalg.norm(horiz)) < 1e-4:
            horiz = np.array([0.0, -1.0, 0.0], dtype=np.float64)
        fwd_to_cam = _normalize(horiz)
        up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        right = _normalize(np.cross(up, fwd_to_cam))

        dist = max(1.1, min(1.8, 1.4 * radius))
        ceil_z = max(float(focus_center[2]) + 1.15, float(cam_pos[2]) + 0.55, 2.05)
        if room_bounds and room_bounds.get("zmax") is not None:
            ceil_z = min(ceil_z, float(room_bounds["zmax"]) - 0.16)

        # Interior ceiling-clamped softbox key (wide spot so closed ceilings/walls never occlude it)
        key_pos = focus_center + (0.55 * dist) * (0.72 * fwd_to_cam - 0.69 * right)
        key_pos[2] = ceil_z
        key_pos = _clamp_inside_room(key_pos, room_bounds, margin_xy=0.25, margin_z=0.16)
        key_dir = _normalize(focus_center - key_pos)

        # Cool soft point fill (camera-right, shadowless, avoids dark corners)
        fill_pos = focus_center + (0.95 * dist) * (0.55 * fwd_to_cam + 0.84 * right)
        fill_pos[2] = max(float(focus_center[2]) + 0.75, ceil_z - 0.30)
        fill_pos = _clamp_inside_room(fill_pos, room_bounds, margin_xy=0.25, margin_z=0.16)

        # Subtle neutral-warm point bounce/rim from opposite rear overhead (or near side_cam if dark)
        if side_cam_pos is not None:
            rim_pos = 0.65 * side_cam_pos + 0.35 * focus_center
            rim_pos[2] = max(float(focus_center[2]) + 0.85, ceil_z - 0.25)
        else:
            rim_pos = focus_center + (0.95 * dist) * (-0.82 * fwd_to_cam + 0.30 * right)
            rim_pos[2] = max(float(focus_center[2]) + 0.85, ceil_z - 0.20)
        rim_pos = _clamp_inside_room(rim_pos, room_bounds, margin_xy=0.25, margin_z=0.16)

        key_diff = np.clip(np.array([0.48, 0.46, 0.43]) * exposure_gain * tint, 0.05, 0.90)
        key_amb = np.clip(np.array([0.30, 0.30, 0.30]) * (0.45 + 0.55 * exposure_gain), 0.02, 0.58)
        key_spec = np.clip(np.array([0.10, 0.10, 0.09]) * min(1.0, exposure_gain), 0.0, 0.16)

        fill_diff = np.clip(np.array([0.26, 0.28, 0.30]) * exposure_gain * (2.0 - tint), 0.02, 0.55)
        fill_spec = np.clip(np.array([0.03, 0.03, 0.035]) * min(1.0, exposure_gain), 0.0, 0.07)

        rim_diff = np.clip(np.array([0.22, 0.22, 0.215]) * exposure_gain, 0.02, 0.45)

        new_lights = [
            ET.Element("light", {
                "name": _unique_name("clp_key_warm", used_names),
                "type": "spot",
                "pos": _fmt_vec(key_pos, 4),
                "dir": _fmt_vec(key_dir, 4),
                "cutoff": "86",
                "exponent": "0.8",
                "attenuation": "1.0 0.0 0.0",
                "diffuse": _fmt_vec(key_diff, 4),
                "ambient": _fmt_vec(key_amb, 4),
                "specular": _fmt_vec(key_spec, 4),
                "castshadow": "true" if enable_shadow_key else "false",
                "bulbradius": "0.25",
            }),
            ET.Element("light", {
                "name": _unique_name("clp_fill_cool", used_names),
                "type": "spot",
                "pos": _fmt_vec(fill_pos, 4),
                "dir": _fmt_vec(_normalize(focus_center - fill_pos), 4),
                "cutoff": "180",
                "attenuation": "1.0 0.02 0.004",
                "diffuse": _fmt_vec(fill_diff, 4),
                "ambient": "0.0000 0.0000 0.0000",
                "specular": _fmt_vec(fill_spec, 4),
                "castshadow": "false",
            }),
            ET.Element("light", {
                "name": _unique_name("clp_rim_bounce", used_names),
                "type": "spot",
                "pos": _fmt_vec(rim_pos, 4),
                "dir": _fmt_vec(_normalize(focus_center - rim_pos), 4),
                "cutoff": "180",
                "attenuation": "1.0 0.02 0.004",
                "diffuse": _fmt_vec(rim_diff, 4),
                "ambient": "0.0000 0.0000 0.0000",
                "specular": "0.0200 0.0200 0.0200",
                "castshadow": "false",
            }),
        ][:max_direct]

        for idx, lt in enumerate(new_lights):
            wb.insert(idx, lt)

        hl = _ensure_child(vis, "headlight")
        hl.set("active", "1")
        hl.set("ambient", _fmt_vec(np.clip(np.array([0.14, 0.14, 0.14]) * headlight_scale, 0.0, 0.28), 4))
        hl.set("diffuse", _fmt_vec(np.clip(np.array([0.18, 0.18, 0.18]) * headlight_scale, 0.0, 0.28), 4))
        hl.set("specular", _fmt_vec(np.clip(np.array([0.04, 0.04, 0.04]) * headlight_scale, 0.0, 0.06), 4))
        summary["lights_after"] = len(new_lights)
    else:
        raise ValueError(f"Unknown light_strategy: {light_strategy}")

    # Enforce <= MAX_WORLD_LIGHTS total
    total_lights = len(root.findall(".//light"))
    if total_lights > MAX_WORLD_LIGHTS:
        raise RuntimeError(f"Light budget exceeded: {total_lights} > {MAX_WORLD_LIGHTS}")

    # Attach ownership manifest comment
    manifest = {
        "version": 1,
        "light_strategy": light_strategy,
        "skybox_action": summary["skybox_action"],
        "damped_materials": summary["damped_materials"],
        "lights_after": summary["lights_after"],
    }
    # Strip any prior CLP manifest comment first
    for c in list(root):
        if _is_comment(c) and (c.text or "").strip().startswith(MANIFEST_PREFIX):
            root.remove(c)
    root.insert(0, ET.Comment(f" {MANIFEST_PREFIX}{json.dumps(manifest, separators=(',', ':'))} "))

    return tree, summary


# ============================================================================
# Audits: XML static whitelist, MjModel SHA-256, dynamic rollout parity
# ============================================================================

def audit_xml_whitelist(
    orig_xml: Path,
    cand_xml: Path,
    allowed_mats: set[str],
) -> tuple[bool, list[str]]:
    """Verify cand_xml differs from orig_xml ONLY in strictly whitelisted visual elements/attrs."""
    orig_root = _parse_xml_with_comments(orig_xml).getroot()
    cand_root = _parse_xml_with_comments(cand_xml).getroot()
    errors: list[str] = []

    def _strip_comments(el: ET.Element, drop_manifest: bool = False) -> list[ET.Element]:
        out = []
        for c in el:
            if _is_comment(c):
                if drop_manifest and (c.text or "").strip().startswith(MANIFEST_PREFIX):
                    continue
                continue
            out.append(c)
        return out

    def _non_manifest_comments(el: ET.Element) -> list[str]:
        return [
            (c.text or "").strip()
            for c in el
            if _is_comment(c) and not (c.text or "").strip().startswith(MANIFEST_PREFIX)
        ]

    def _check_attrs_exact(eo: ET.Element, ec: ET.Element, path: str, allowed: frozenset[str] = frozenset()) -> None:
        for k in sorted(set(eo.attrib) | set(ec.attrib)):
            vo, vc = eo.attrib.get(k), ec.attrib.get(k)
            if vo != vc and k not in allowed:
                errors.append(f"{path}@{k}: disallowed edit {vo!r} -> {vc!r}")

    def _walk_exact(eo: ET.Element, ec: ET.Element, path: str) -> None:
        if len(errors) >= 30:
            return
        if eo.tag != ec.tag:
            errors.append(f"{path}: tag changed {eo.tag!r} -> {ec.tag!r}")
            return
        if (eo.text or "").strip() != (ec.text or "").strip():
            errors.append(f"{path}: text changed")
            return
        if (eo.tail or "").strip() != (ec.tail or "").strip():
            errors.append(f"{path}: tail changed")
            return
        _check_attrs_exact(eo, ec, path)
        co, cc = _strip_comments(eo), _strip_comments(ec)
        if _non_manifest_comments(eo) != _non_manifest_comments(ec):
            errors.append(f"{path}: non-manifest comment changed")
            return
        if len(co) != len(cc):
            errors.append(f"{path}: child count changed {len(co)} -> {len(cc)}")
            return
        for i, (a, b) in enumerate(zip(co, cc)):
            _walk_exact(a, b, f"{path}/{a.tag}[{i}]")

    def _check_visual(vo: ET.Element | None, vc: ET.Element) -> None:
        if vc.attrib != (vo.attrib if vo is not None else {}):
            errors.append(f"/mujoco/visual: root attrib changed")
        if (_non_manifest_comments(vo) if vo is not None else []) != _non_manifest_comments(vc):
            errors.append("/mujoco/visual: non-manifest comment changed")
        co = _strip_comments(vo) if vo is not None else []
        cc = _strip_comments(vc)
        omap: dict[str, list[ET.Element]] = {}
        for c in co:
            omap.setdefault(c.tag, []).append(c)
        cmap: dict[str, list[ET.Element]] = {}
        for c in cc:
            cmap.setdefault(c.tag, []).append(c)
        for tag in sorted(set(omap) | set(cmap)):
            lo = omap.get(tag, [])
            lc = cmap.get(tag, [])
            if tag not in ALLOWED_VISUAL_CHILDREN:
                if len(lo) != len(lc):
                    errors.append(f"/mujoco/visual/{tag}: count changed {len(lo)} -> {len(lc)}")
                else:
                    for i, (a, b) in enumerate(zip(lo, lc)):
                        _walk_exact(a, b, f"/mujoco/visual/{tag}[{i}]")
            else:
                if len(lc) > max(1, len(lo)) or len(lc) < len(lo):
                    errors.append(f"/mujoco/visual/{tag}: unexpected count {len(lo)} -> {len(lc)}")
                    continue
                for i, b in enumerate(lc):
                    if _strip_comments(b):
                        errors.append(f"/mujoco/visual/{tag}[{i}]: unexpected child elements")
                    if i < len(lo):
                        _check_attrs_exact(lo[i], b, f"/mujoco/visual/{tag}[{i}]", ALLOWED_VISUAL_CHILDREN[tag])
                    else:
                        bad = set(b.attrib) - ALLOWED_VISUAL_CHILDREN[tag]
                        if bad:
                            errors.append(f"/mujoco/visual/{tag}[{i}]: disallowed added attrs {sorted(bad)}")

    def _check_asset(ao: ET.Element | None, ac: ET.Element) -> None:
        if ac.attrib != (ao.attrib if ao is not None else {}):
            errors.append("/mujoco/asset: root attrib changed")
        if (_non_manifest_comments(ao) if ao is not None else []) != _non_manifest_comments(ac):
            errors.append("/mujoco/asset: non-manifest comment changed")
        co = _strip_comments(ao) if ao is not None else []
        cc = _strip_comments(ac)
        # Separate skybox textures vs all other asset children
        co_non_sky = [c for c in co if not (c.tag == "texture" and c.get("type") == "skybox")]
        cc_non_sky = [c for c in cc if not (c.tag == "texture" and c.get("type") == "skybox")]
        if len(co_non_sky) != len(cc_non_sky):
            errors.append(f"/mujoco/asset: non-skybox child count changed {len(co_non_sky)} -> {len(cc_non_sky)}")
        else:
            for i, (a, b) in enumerate(zip(co_non_sky, cc_non_sky)):
                if a.tag != b.tag:
                    errors.append(f"/mujoco/asset[{i}]: tag changed {a.tag} -> {b.tag}")
                    continue
                if a.tag == "material" and a.get("name") == b.get("name") and a.get("name") in allowed_mats:
                    _check_attrs_exact(a, b, f"/mujoco/asset/material[@name={a.get('name')}]", ALLOWED_MATERIAL_ATTRS)
                    if _strip_comments(a) or _strip_comments(b):
                        _walk_exact(a, b, f"/mujoco/asset/material[@name={a.get('name')}]")
                else:
                    _walk_exact(a, b, f"/mujoco/asset/{a.tag}[{i}]")
        co_sky = [c for c in co if c.tag == "texture" and c.get("type") == "skybox"]
        cc_sky = [c for c in cc if c.tag == "texture" and c.get("type") == "skybox"]
        if len(cc_sky) < len(co_sky) or len(cc_sky) > max(1, len(co_sky)):
            errors.append(f"/mujoco/asset: unexpected skybox count ({len(co_sky)} -> {len(cc_sky)})")
        for i, s in enumerate(cc_sky):
            if _strip_comments(s):
                errors.append(f"/mujoco/asset/skybox[{i}]: unexpected children")
            if i < len(co_sky):
                orig_s = co_sky[i]
                if dict(orig_s.attrib) == dict(s.attrib):
                    continue  # Unchanged existing skybox (including file-backed) allowed verbatim
                bad = set(s.attrib) - ALLOWED_SKYBOX_ATTRS
                if bad:
                    errors.append(f"/mujoco/asset/skybox[{i}]: disallowed modified attrs {sorted(bad)}")
                if s.get("file") is not None:
                    errors.append(f"/mujoco/asset/skybox[{i}]: modified skybox must not use external file")
                if s.get("builtin") not in ("gradient", "flat"):
                    errors.append(f"/mujoco/asset/skybox[{i}]: modified skybox must use builtin gradient/flat")
            else:
                bad = set(s.attrib) - ALLOWED_SKYBOX_ATTRS
                if bad:
                    errors.append(f"/mujoco/asset/skybox[{i}]: disallowed added attrs {sorted(bad)}")
                if s.get("file") is not None:
                    errors.append(f"/mujoco/asset/skybox[{i}]: newly added skybox must not use external file")
                if s.get("builtin") not in ("gradient", "flat"):
                    errors.append(f"/mujoco/asset/skybox[{i}]: newly added skybox must use builtin gradient/flat")

    def _check_worldbody(wo: ET.Element, wc: ET.Element) -> None:
        _check_attrs_exact(wo, wc, "/mujoco/worldbody")
        if _non_manifest_comments(wo) != _non_manifest_comments(wc):
            errors.append("/mujoco/worldbody: non-manifest comment changed")
        co_nl = [c for c in _strip_comments(wo) if c.tag != "light"]
        cc_nl = [c for c in _strip_comments(wc) if c.tag != "light"]
        if len(co_nl) != len(cc_nl):
            errors.append(f"/mujoco/worldbody: non-light child count changed {len(co_nl)} -> {len(cc_nl)}")
        else:
            for i, (a, b) in enumerate(zip(co_nl, cc_nl)):
                _walk_exact(a, b, f"/mujoco/worldbody/{a.tag}[{i}]")
        cc_l = [c for c in _strip_comments(wc) if c.tag == "light"]
        for i, lt in enumerate(cc_l):
            bad = set(lt.attrib) - ALLOWED_LIGHT_ATTRS
            if bad:
                errors.append(f"/mujoco/worldbody/light[{i}]: disallowed attrs {sorted(bad)}")
            if _strip_comments(lt):
                errors.append(f"/mujoco/worldbody/light[{i}]: unexpected children")

    if orig_root.tag != cand_root.tag:
        errors.append(f"root tag changed {orig_root.tag} -> {cand_root.tag}")
        return False, errors
    _check_attrs_exact(orig_root, cand_root, "/mujoco")
    if _non_manifest_comments(orig_root) != _non_manifest_comments(cand_root):
        errors.append("/mujoco: non-manifest comment changed")

    co_top = _strip_comments(orig_root, drop_manifest=True)
    cc_top = _strip_comments(cand_root, drop_manifest=True)

    # Check visual and asset counts (single visual/asset rule, no silent removal or multiple blocks)
    orig_vis = [c for c in co_top if c.tag == "visual"]
    cand_vis = [c for c in cc_top if c.tag == "visual"]
    if len(orig_vis) > 1 or len(cand_vis) > 1 or len(cand_vis) < len(orig_vis):
        errors.append(f"/mujoco: invalid <visual> block count ({len(orig_vis)} -> {len(cand_vis)})")
    elif cand_vis:
        _check_visual(orig_vis[0] if orig_vis else None, cand_vis[0])

    orig_asset = [c for c in co_top if c.tag == "asset"]
    cand_asset = [c for c in cc_top if c.tag == "asset"]
    if len(orig_asset) > 1 or len(cand_asset) > 1 or len(cand_asset) < len(orig_asset):
        errors.append(f"/mujoco: invalid <asset> block count ({len(orig_asset)} -> {len(cand_asset)})")
    elif cand_asset:
        _check_asset(orig_asset[0] if orig_asset else None, cand_asset[0])

    # Check all remaining top-level children in exact order
    co_rest = [c for c in co_top if c.tag not in ("visual", "asset")]
    cc_rest = [c for c in cc_top if c.tag not in ("visual", "asset")]
    if len(co_rest) != len(cc_rest):
        errors.append(f"/mujoco: top-level non-(visual,asset) child count changed {len(co_rest)} -> {len(cc_rest)}")
    else:
        for i, (a, b) in enumerate(zip(co_rest, cc_rest)):
            if a.tag == "worldbody" and b.tag == "worldbody":
                _check_worldbody(a, b)
            else:
                _walk_exact(a, b, f"/mujoco/{a.tag}[{i}]")

    total_lights = len(cand_root.findall(".//light"))
    if total_lights > MAX_WORLD_LIGHTS:
        errors.append(f"total <light> count {total_lights} exceeds OpenGL budget {MAX_WORLD_LIGHTS}")

    return (len(errors) == 0), errors


def _hash_value(val: Any) -> str:
    arr = np.ascontiguousarray(np.asarray(val))
    h = hashlib.sha256()
    h.update(str(arr.dtype).encode("ascii"))
    h.update(str(arr.shape).encode("ascii"))
    h.update(arr.tobytes())
    return h.hexdigest()


def audit_mjmodel_physics_sha256(orig_xml: Path, cand_xml: Path) -> dict[str, Any]:
    """Compare compiled MjModel core physics scalars, opt, and arrays via exact SHA-256."""
    m0 = mj.MjModel.from_xml_path(str(orig_xml))
    m1 = mj.MjModel.from_xml_path(str(cand_xml))

    scalar_diffs: dict[str, list[int]] = {}
    for f in PHYSICS_SCALAR_FIELDS:
        if hasattr(m0, f) and hasattr(m1, f):
            v0, v1 = int(getattr(m0, f)), int(getattr(m1, f))
            if v0 != v1:
                scalar_diffs[f] = [v0, v1]

    opt_diffs: dict[str, list[str]] = {}
    for f in PHYSICS_OPT_FIELDS:
        if hasattr(m0.opt, f) and hasattr(m1.opt, f):
            h0, h1 = _hash_value(getattr(m0.opt, f)), _hash_value(getattr(m1.opt, f))
            if h0 != h1:
                opt_diffs[f] = [h0[:16], h1[:16]]

    array_diffs: dict[str, list[str]] = {}
    nonfinite_fields: list[str] = []
    checked_fields = 0
    combined = hashlib.sha256()
    for f in PHYSICS_ARRAY_FIELDS:
        if hasattr(m0, f) and hasattr(m1, f):
            v0, v1 = getattr(m0, f), getattr(m1, f)
            if f.startswith("flex_") and int(getattr(m0, "nflex", 0)) == 0 and int(getattr(m1, "nflex", 0)) == 0:
                continue
            if f.startswith("mesh_") and int(getattr(m0, "nmesh", 0)) == 0 and int(getattr(m1, "nmesh", 0)) == 0:
                continue
            if f.startswith("hfield_") and int(getattr(m0, "nhfield", 0)) == 0 and int(getattr(m1, "nhfield", 0)) == 0:
                continue
            a0, a1 = np.asarray(v0), np.asarray(v1)
            if np.issubdtype(a0.dtype, np.floating) and (not np.all(np.isfinite(a0)) or not np.all(np.isfinite(a1))):
                nonfinite_fields.append(f)
            h0, h1 = _hash_value(a0), _hash_value(a1)
            checked_fields += 1
            combined.update(f"{f}:{h1}\n".encode("ascii"))
            if h0 != h1:
                # In MuJoCo 4.1, cameras without sensorsize populate cam_intrinsic[:, :2] with vis.map.znear.
                if f == "cam_intrinsic" and float(m0.vis.map.znear) != float(m1.vis.map.znear):
                    is_placeholder = True
                    for ci in range(int(m0.ncam)):
                        if np.all(m0.cam_sensorsize[ci] == 0) and np.all(m1.cam_sensorsize[ci] == 0):
                            if not (
                                np.allclose(m0.cam_intrinsic[ci, :2], float(m0.vis.map.znear), rtol=0, atol=1e-7)
                                and np.allclose(m1.cam_intrinsic[ci, :2], float(m1.vis.map.znear), rtol=0, atol=1e-7)
                                and np.array_equal(m0.cam_intrinsic[ci, 2:], m1.cam_intrinsic[ci, 2:])
                            ):
                                is_placeholder = False
                                break
                        elif not np.array_equal(m0.cam_intrinsic[ci], m1.cam_intrinsic[ci]):
                            is_placeholder = False
                            break
                    if is_placeholder:
                        continue
                array_diffs[f] = [h0[:16], h1[:16]]

    # Check light count budget on compiled model too
    nlight0, nlight1 = int(m0.nlight), int(m1.nlight)
    light_budget_ok = nlight1 <= MAX_WORLD_LIGHTS
    passed = (not scalar_diffs) and (not opt_diffs) and (not array_diffs) and (not nonfinite_fields) and light_budget_ok
    return {
        "passed": passed,
        "checked_array_fields": checked_fields,
        "combined_physics_sha256": combined.hexdigest(),
        "scalar_diffs": scalar_diffs,
        "opt_diffs": opt_diffs,
        "array_diffs": array_diffs,
        "nonfinite_fields": nonfinite_fields,
        "nlight_before": nlight0,
        "nlight_after": nlight1,
        "light_budget_ok": light_budget_ok,
        "ntex_before": int(m0.ntex),
        "ntex_after": int(m1.ntex),
    }


def audit_dynamic_rollout_parity(
    orig_xml: Path,
    cand_xml: Path,
    keyframe: str = "auto",
    ctrl_npz: Path | None = None,
    settle_seconds: float = 3.0,
) -> dict[str, Any]:
    """Replay orig and cand in lockstep and verify bit-identical qpos/qvel/ncon/warnings."""
    m0 = mj.MjModel.from_xml_path(str(orig_xml))
    m1 = mj.MjModel.from_xml_path(str(cand_xml))
    d0 = mj.MjData(m0)
    d1 = mj.MjData(m1)
    kf0 = reset_to_keyframe(m0, d0, keyframe)
    kf1 = reset_to_keyframe(m1, d1, keyframe)

    dt = float(m0.opt.timestep)
    if not math.isfinite(dt) or dt <= 0.0:
        raise ValueError(f"Invalid timestep: {dt}")
    if settle_seconds < 0.0 or not math.isfinite(settle_seconds):
        raise ValueError(f"Invalid settle_seconds: {settle_seconds}")
    settle_steps = int(round(settle_seconds / dt))
    if ctrl_npz is not None:
        npz = np.load(str(ctrl_npz))
        ctrl = np.asarray(npz["ctrl"], dtype=np.float64)
        if ctrl.ndim != 2 or len(ctrl) == 0 or ctrl.shape[1] != m0.nu:
            raise ValueError(f"ctrl shape {ctrl.shape} incompatible with m.nu={m0.nu}")
        if not np.all(np.isfinite(ctrl)):
            raise ValueError("Non-finite control values in ctrl.npz")
        last_u = ctrl[-1].copy()
        action_steps = len(ctrl)
    else:
        ctrl = None
        last_u = np.zeros(m0.nu, dtype=np.float64)
        action_steps = 0

    total_steps = action_steps + settle_steps
    if total_steps <= 0:
        raise ValueError("Dynamic parity rollout must run at least 1 step")
    max_dqpos = 0.0
    max_dqvel = 0.0
    max_pen0 = 0.0
    max_pen1 = 0.0
    ncon_mismatch = 0
    warn_mismatch = 0
    nonfinite = False
    steps_completed = 0

    def _check_step() -> None:
        nonlocal max_dqpos, max_dqvel, max_pen0, max_pen1, ncon_mismatch, warn_mismatch, nonfinite
        if not (np.all(np.isfinite(d0.qpos)) and np.all(np.isfinite(d1.qpos)) and np.all(np.isfinite(d0.qvel)) and np.all(np.isfinite(d1.qvel))):
            nonfinite = True
            return
        if m0.nq > 0:
            max_dqpos = max(max_dqpos, float(np.max(np.abs(d1.qpos - d0.qpos))))
        if m0.nv > 0:
            max_dqvel = max(max_dqvel, float(np.max(np.abs(d1.qvel - d0.qvel))))
        if d0.ncon != d1.ncon:
            ncon_mismatch += 1
        for ci in range(d0.ncon):
            dist = float(d0.contact[ci].dist)
            if not math.isfinite(dist):
                nonfinite = True
            elif dist < -max_pen0:
                max_pen0 = -dist
        for ci in range(d1.ncon):
            dist = float(d1.contact[ci].dist)
            if not math.isfinite(dist):
                nonfinite = True
            elif dist < -max_pen1:
                max_pen1 = -dist
        w0 = [int(d0.warning[i].number) for i in range(int(mj.mjtWarning.mjNWARNING))]
        w1 = [int(d1.warning[i].number) for i in range(int(mj.mjtWarning.mjNWARNING))]
        if w0 != w1:
            warn_mismatch += 1

    _check_step()
    for step in range(total_steps):
        if nonfinite:
            break
        u = ctrl[step] if (ctrl is not None and step < action_steps) else last_u
        if m0.nu > 0:
            d0.ctrl[:] = u
            d1.ctrl[:] = u
        mj.mj_step(m0, d0)
        mj.mj_step(m1, d1)
        steps_completed += 1
        _check_step()

    total_warn_0 = sum(int(d0.warning[i].number) for i in range(int(mj.mjtWarning.mjNWARNING)))
    total_warn_1 = sum(int(d1.warning[i].number) for i in range(int(mj.mjtWarning.mjNWARNING)))
    passed = (
        (not nonfinite)
        and (steps_completed == total_steps)
        and (kf0 == kf1)
        and (max_dqpos == 0.0)
        and (max_dqvel == 0.0)
        and (ncon_mismatch == 0)
        and (warn_mismatch == 0)
        and (total_warn_0 == 0)
        and (total_warn_1 == 0)
    )
    return {
        "passed": passed,
        "physics_bit_identical": bool((not nonfinite) and (steps_completed == total_steps) and (kf0 == kf1) and (max_dqpos == 0.0) and (max_dqvel == 0.0) and (ncon_mismatch == 0) and (warn_mismatch == 0)),
        "mode": "ctrl_replay" if ctrl is not None else "idle_settle",
        "keyframe": kf0,
        "dt": dt,
        "action_steps": action_steps,
        "settle_steps": settle_steps,
        "total_steps": total_steps,
        "steps_completed": steps_completed,
        "max_dqpos": max_dqpos,
        "max_dqvel": max_dqvel,
        "max_pen_before_mm": round(max_pen0 * 1000.0, 4),
        "max_pen_after_mm": round(max_pen1 * 1000.0, 4),
        "ncon_mismatch_steps": ncon_mismatch,
        "warning_mismatch_steps": warn_mismatch,
        "total_warnings_before": total_warn_0,
        "total_warnings_after": total_warn_1,
        "nonfinite": nonfinite,
    }


# ============================================================================
# Rendering helper
# ============================================================================

def render_camera_bgr(
    xml_path: Path,
    cam_name: str | None,
    width: int,
    height: int,
    keyframe: str = "auto",
) -> tuple[np.ndarray, float]:
    m = mj.MjModel.from_xml_path(str(xml_path))
    m.vis.global_.offwidth = max(int(m.vis.global_.offwidth), int(width))
    m.vis.global_.offheight = max(int(m.vis.global_.offheight), int(height))
    d = mj.MjData(m)
    reset_to_keyframe(m, d, keyframe)
    t0 = time.perf_counter()
    with mj.Renderer(m, height=height, width=width) as r:
        if cam_name:
            r.update_scene(d, camera=cam_name)
        else:
            r.update_scene(d)
        rgb = r.render().copy()
    dt_ms = (time.perf_counter() - t0) * 1000.0
    assert rgb.shape[:2] == (height, width), f"Expected {(height, width)}, got {rgb.shape[:2]}"
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), dt_ms


def render_multi_view(
    xml_path: Path,
    cams: list[str | None],
    width: int,
    height: int,
    keyframe: str = "auto",
    warmup: bool = True,
    timing_repeats: int = 3,
    with_sky_mask: bool = True,
) -> tuple[dict[str, np.ndarray], dict[str, dict[str, float]], dict[str, np.ndarray]]:
    m = mj.MjModel.from_xml_path(str(xml_path))
    m.vis.global_.offwidth = max(int(m.vis.global_.offwidth), int(width))
    m.vis.global_.offheight = max(int(m.vis.global_.offheight), int(height))
    d = mj.MjData(m)
    reset_to_keyframe(m, d, keyframe)
    imgs: dict[str, np.ndarray] = {}
    times: dict[str, dict[str, float]] = {}
    sky_masks: dict[str, np.ndarray] = {}
    reps = max(1, int(timing_repeats))
    with mj.Renderer(m, height=height, width=width) as r:
        for i, cam in enumerate(cams):
            if cam is None:
                continue
            r.update_scene(d, camera=cam)
            if warmup and i == 0:
                _ = r.render()
            samples: list[float] = []
            rgb = None
            for _ in range(reps):
                t0 = time.perf_counter()
                r.update_scene(d, camera=cam)
                rgb = r.render().copy()
                samples.append((time.perf_counter() - t0) * 1000.0)
            assert rgb is not None and rgb.shape[:2] == (height, width)
            imgs[cam] = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
            arr_t = np.asarray(samples, dtype=np.float64)
            times[cam] = {
                "median_ms": round(float(np.median(arr_t)), 2),
                "p95_ms": round(float(np.percentile(arr_t, 95)), 2),
                "min_ms": round(float(arr_t.min()), 2),
                "repeats": reps,
            }
        if with_sky_mask:
            r.enable_segmentation_rendering()
            for cam in cams:
                if cam is None:
                    continue
                r.update_scene(d, camera=cam)
                seg = r.render().copy()
                # MuJoCo segmentation: seg[:,:,0]=objid, seg[:,:,1]=objtype; sky/background is (-1, -1)
                sky_masks[cam] = (seg[:, :, 0] < 0) & (seg[:, :, 1] < 0)
            r.disable_segmentation_rendering()
    return imgs, times, sky_masks


# ============================================================================
# High-level polish & auto-selection pipeline
# ============================================================================

def polish_scene(
    in_xml: Path,
    out_xml: Path,
    *,
    light_strategy: str = "auto",
    warmth: str = "neutral",
    shadowsize: int = 4096,
    offsamples: int = 4,
    preserve_higher_quality: bool = True,
    min_offwidth: int = 0,
    min_offheight: int = 0,
    replace_existing_skybox: bool = False,
    enable_shadow_key: bool = True,
    damp_materials: bool = True,
    max_bg_specular: float = 0.14,
    max_bg_shininess: float = 0.30,
    max_bg_reflectance: float = 0.08,
    subtle_floor_reflectance: float = 0.0,
    shadowscale: float | None = None,
    max_znear_m: float | None = None,
    exposure_gain: float = 1.0,
    warmth_shift: float = 0.0,
    headlight_scale: float = 1.0,
    side_lift: float = 0.0,
    preserve_photoreal: bool = True,
    keyframe: str = "auto",
    real_frame: Path | None = None,
    real_video: Path | None = None,
    ctrl_npz: Path | None = None,
    settle_seconds: float = 3.0,
    render_width: int = 640,
    render_height: int = 480,
    metric_ssim_tol: float = 0.0,
    metric_edge_tol: float = 0.0,
    metric_de_tol: float = 0.0,
    gate_tone_chroma: bool = False,
    timing_repeats: int = 3,
    skip_rollout_parity: bool = False,
    save_views_dir: Path | None = None,
) -> dict[str, Any]:
    in_xml = in_xml.resolve()
    out_xml = out_xml.resolve()
    if in_xml == out_xml:
        raise ValueError("out_xml must differ from in_xml (never edit frozen scene in place)")
    if not in_xml.is_file():
        raise FileNotFoundError(f"Input XML not found: {in_xml}")

    orig_sha = sha256_file(in_xml)
    orig_tree = _parse_xml_with_comments(in_xml)
    orig_root = orig_tree.getroot()

    # Load baseline model for introspection
    m0 = mj.MjModel.from_xml_path(str(in_xml))
    d0 = mj.MjData(m0)
    used_kf = reset_to_keyframe(m0, d0, keyframe)
    main_cam, side_cam, aux_cam = select_cameras(m0)
    allowed_mats, floor_like_mats = classify_static_bg_materials(m0, orig_root, preserve_photoreal=preserve_photoreal)
    focus_center, radius, cam_pos = compute_workspace_focus(m0, d0, main_cam)
    room_bounds = infer_interior_bounds(m0, d0, focus_center)
    side_cam_pos = None
    if side_cam:
        scid = mj.mj_name2id(m0, mj.mjtObj.mjOBJ_CAMERA, side_cam)
        if scid >= 0 and np.all(np.isfinite(d0.cam_xpos[scid])):
            side_cam_pos = d0.cam_xpos[scid].copy()

    ref_bgr = load_reference_frame(real_frame, real_video)
    if ref_bgr is not None and min_offwidth == 0 and min_offheight == 0:
        rh, rw = ref_bgr.shape[:2]
        target_ow, target_oh = rw, rh
    else:
        target_ow, target_oh = min_offwidth, min_offheight

    # Determine native eval render size (in-memory offwidth/offheight expanded identically for Before & After)
    eval_w, eval_h = render_width, render_height
    if ref_bgr is not None:
        rh, rw = ref_bgr.shape[:2]
        eval_w, eval_h = rw, rh

    # Stage sibling assets once if out_xml is in a new directory
    staged_links = _stage_sibling_assets(in_xml, out_xml, orig_root=orig_root)

    # Render baseline main/side/aux views at exact native eval resolution
    cams_to_eval = [c for c in (main_cam, side_cam, aux_cam) if c is not None]
    base_imgs, base_times, base_sky = render_multi_view(in_xml, cams_to_eval, eval_w, eval_h, keyframe=keyframe, timing_repeats=timing_repeats)
    base_main = base_imgs.get(main_cam) if main_cam else None
    sky_rgb1, sky_rgb2 = infer_skybox_colors(ref_bgr, base_main, warmth=warmth)

    base_official = compute_official_metrics(ref_bgr, base_main) if (ref_bgr is not None and base_main is not None) else None
    base_photoreal = compute_photoreal_metrics(ref_bgr, base_main) if (ref_bgr is not None and base_main is not None) else None

    # Build candidate parameter list
    candidates: list[dict[str, Any]] = []
    if light_strategy == "auto":
        # Candidate 0: quality + skybox + gentle material damping (safest baseline upgrade)
        candidates.append({"light_strategy": "quality_skybox_only", "exposure_gain": 1.0, "warmth_shift": 0.0, "headlight_scale": 1.0, "damp_materials": False})
        if damp_materials:
            candidates.append({"light_strategy": "quality_skybox_only", "exposure_gain": 1.0, "warmth_shift": 0.0, "headlight_scale": 1.0, "damp_materials": True})
        if ref_bgr is not None:
            # Focused blend-preserve grid (keeps custom studio rig, optional soft side-fill lift)
            for g, w_sh, hl_s, sl in [
                (1.00, 0.0, 1.00, 0.0),
                (1.06, 0.0, 1.00, 0.0),
                (0.94, 0.0, 1.00, 0.0),
                (1.00, -0.02, 1.00, 0.0),
                (1.00, 0.02, 1.00, 0.0),
                (1.14, 0.0, 1.15, 0.0),
                (1.00, 0.0, 1.15, 0.6),
                (1.06, 0.0, 1.25, 1.0),
            ]:
                candidates.append({"light_strategy": "blend_preserve", "exposure_gain": g, "warmth_shift": w_sh, "headlight_scale": hl_s, "side_lift": sl, "damp_materials": damp_materials})
            # Focused interior-aware 3-point softbox rig grid
            for g, w_sh, hl_s in [
                (0.90, 0.0, 1.00),
                (1.08, 0.0, 1.00),
                (1.26, 0.0, 1.00),
                (1.08, -0.025, 1.00),
                (1.08, 0.025, 1.00),
                (1.08, 0.0, 1.25),
            ]:
                candidates.append({"light_strategy": "three_point", "exposure_gain": g, "warmth_shift": w_sh, "headlight_scale": hl_s, "side_lift": 0.0, "damp_materials": damp_materials})
        else:
            # Reference-free: match interior 3-point luma to baseline render (lifting dark scenes to >=105)
            candidates = [{"light_strategy": "three_point", "exposure_gain": g, "warmth_shift": warmth_shift, "headlight_scale": headlight_scale, "side_lift": 0.0, "damp_materials": damp_materials} for g in (0.75, 0.95, 1.15, 1.35, 1.55)]
    else:
        candidates.append({
            "light_strategy": light_strategy,
            "exposure_gain": exposure_gain,
            "warmth_shift": warmth_shift,
            "headlight_scale": headlight_scale,
            "side_lift": side_lift,
            "damp_materials": damp_materials,
        })

    # Score candidates quickly on a temp XML in out_xml.parent using fast probe size if grid is large
    best_cfg = candidates[0]
    best_score = -1e18
    candidate_records: list[dict[str, Any]] = []
    probe_w = min(eval_w, 320) if len(candidates) > 6 else eval_w
    probe_h = max(16, int(round(probe_w * eval_h / max(eval_w, 1))))
    # Make even
    probe_w += probe_w % 2
    probe_h += probe_h % 2

    if len(candidates) == 1:
        best_cfg = candidates[0]
    else:
        base_main_luma = float(cv2.cvtColor(base_main, cv2.COLOR_BGR2GRAY).mean()) if base_main is not None else 120.0
        for idx, cfg in enumerate(candidates):
            fd, tmp_p = tempfile.mkstemp(dir=str(out_xml.parent), prefix=f".clp_probe_{idx}_", suffix=".xml")
            os.close(fd)
            tmp_xml = Path(tmp_p)
            try:
                ctree, _ = build_polished_tree(
                    orig_tree,
                    allowed_mats=allowed_mats,
                    floor_like_mats=floor_like_mats,
                    focus_center=focus_center,
                    radius=radius,
                    cam_pos=cam_pos,
                    min_offwidth=max(target_ow, probe_w),
                    min_offheight=max(target_oh, probe_h),
                    shadowsize=1024 if len(candidates) > 6 else shadowsize,
                    offsamples=1 if len(candidates) > 6 else offsamples,
                    preserve_higher_quality=False if len(candidates) > 6 else preserve_higher_quality,
                    sky_rgb1=sky_rgb1,
                    sky_rgb2=sky_rgb2,
                    replace_existing_skybox=replace_existing_skybox,
                    light_strategy=cfg["light_strategy"],
                    exposure_gain=cfg["exposure_gain"],
                    warmth_shift=cfg["warmth_shift"],
                    headlight_scale=cfg["headlight_scale"],
                    enable_shadow_key=enable_shadow_key,
                    damp_materials=cfg["damp_materials"],
                    max_bg_specular=max_bg_specular,
                    max_bg_shininess=max_bg_shininess,
                    max_bg_reflectance=max_bg_reflectance,
                    subtle_floor_reflectance=subtle_floor_reflectance,
                    shadowscale=shadowscale,
                    max_znear_m=max_znear_m,
                    compiled_model=m0,
                    room_bounds=room_bounds,
                    side_cam_pos=side_cam_pos,
                    side_lift=float(cfg.get("side_lift", 0.0)),
                )
                tmp_xml.write_bytes(ET.tostring(ctree.getroot(), encoding="utf-8"))
                img, _ = render_camera_bgr(tmp_xml, main_cam, probe_w, probe_h, keyframe=keyframe)
                st = compute_image_stats(img)
                if ref_bgr is not None and base_official is not None:
                    om = compute_official_metrics(ref_bgr, img)
                    d_ssim = om["ssim_raw"] - base_official["ssim_raw"]
                    d_edge = om["edge_f1_raw"] - base_official["edge_f1_raw"]
                    d_de = om["delta_e_raw"] - base_official["delta_e_raw"]
                    # Small preference bonus for richer strategies when metrics tie
                    strat_bonus = {"three_point": 0.0006, "blend_preserve": 0.0003, "quality_skybox_only": 0.0}[cfg["light_strategy"]]
                    if cfg["damp_materials"]:
                        strat_bonus += 0.0002
                    score = 2.0 * d_ssim + 0.8 * d_edge - (d_de / 20.0) - 0.02 * max(0.0, st["clipped_all_250_pct"] - 1.5) + strat_bonus
                    # Strictly penalize regressions beyond tolerance
                    non_reg = (d_ssim >= -metric_ssim_tol - 0.0005) and (d_edge >= -metric_edge_tol - 0.002) and (d_de <= metric_de_tol + 0.05)
                    candidate_records.append({
                        "cfg": cfg,
                        "probe_ssim": om["ssim"],
                        "probe_edge_f1": om["edge_f1"],
                        "probe_delta_e": om["delta_e"],
                        "clipped_all_250_pct": st["clipped_all_250_pct"],
                        "probe_non_reg": non_reg,
                        "score": round(score, 6),
                    })
                    if non_reg and score > best_score:
                        best_score = score
                        best_cfg = cfg
                else:
                    # Reference-free: match baseline luma while avoiding clipping
                    luma_err = abs(st["mean_luma"] - max(base_main_luma, 105.0))
                    score = -luma_err - 3.0 * max(0.0, st["clipped_all_250_pct"] - 1.5)
                    candidate_records.append({"cfg": cfg, "mean_luma": st["mean_luma"], "clipped_all_250_pct": st["clipped_all_250_pct"], "score": round(score, 4)})
                    if score > best_score:
                        best_score = score
                        best_cfg = cfg
            finally:
                tmp_xml.unlink(missing_ok=True)

        # If reference-guided, verify top-5 probe candidates at FULL quality & target resolution against strict non-regression
        if ref_bgr is not None and base_official is not None:
            ranked = sorted(candidate_records, key=lambda r: (r.get("probe_non_reg", False), r["score"]), reverse=True)
            # Always include quality_skybox_only (damp=False and damp=True) as safe anchors
            shortlist = [r["cfg"] for r in ranked[:4]]
            for anchor in candidates[:2]:
                if anchor not in shortlist:
                    shortlist.append(anchor)
            chosen = None
            chosen_score = -1e18
            for idx, cfg in enumerate(shortlist):
                fd, tmp_p = tempfile.mkstemp(dir=str(out_xml.parent), prefix=f".clp_full_{idx}_", suffix=".xml")
                os.close(fd)
                tmp_xml = Path(tmp_p)
                try:
                    ctree, _ = build_polished_tree(
                        orig_tree,
                        allowed_mats=allowed_mats,
                        floor_like_mats=floor_like_mats,
                        focus_center=focus_center,
                        radius=radius,
                        cam_pos=cam_pos,
                        min_offwidth=max(target_ow, eval_w),
                        min_offheight=max(target_oh, eval_h),
                        shadowsize=shadowsize,
                        offsamples=offsamples,
                        preserve_higher_quality=preserve_higher_quality,
                        sky_rgb1=sky_rgb1,
                        sky_rgb2=sky_rgb2,
                        replace_existing_skybox=replace_existing_skybox,
                        light_strategy=cfg["light_strategy"],
                        exposure_gain=cfg["exposure_gain"],
                        warmth_shift=cfg["warmth_shift"],
                        headlight_scale=cfg["headlight_scale"],
                        enable_shadow_key=enable_shadow_key,
                        damp_materials=cfg["damp_materials"],
                        max_bg_specular=max_bg_specular,
                        max_bg_shininess=max_bg_shininess,
                        max_bg_reflectance=max_bg_reflectance,
                        subtle_floor_reflectance=subtle_floor_reflectance,
                        shadowscale=shadowscale,
                        max_znear_m=max_znear_m,
                        compiled_model=m0,
                        room_bounds=room_bounds,
                        side_cam_pos=side_cam_pos,
                        side_lift=float(cfg.get("side_lift", 0.0)),
                    )
                    tmp_xml.write_bytes(ET.tostring(ctree.getroot(), encoding="utf-8"))
                    img, _ = render_camera_bgr(tmp_xml, main_cam, eval_w, eval_h, keyframe=keyframe)
                    om = compute_official_metrics(ref_bgr, img)
                    st = compute_image_stats(img)
                    d_ssim_raw = om["ssim_raw"] - base_official["ssim_raw"]
                    d_edge_raw = om["edge_f1_raw"] - base_official["edge_f1_raw"]
                    d_de_raw = om["delta_e_raw"] - base_official["delta_e_raw"]
                    d_tone = om["tone_distance"] - base_official["tone_distance"]
                    d_chroma = om["chromatic_distance"] - base_official["chromatic_distance"]
                    strict_ok = (d_ssim_raw >= -metric_ssim_tol - 1e-12) and (d_edge_raw >= -metric_edge_tol - 1e-12) and (d_de_raw <= metric_de_tol + 1e-12)
                    if gate_tone_chroma:
                        strict_ok = strict_ok and (d_tone <= 1e-9) and (d_chroma <= 1e-9)
                    strat_bonus = {"three_point": 0.0006, "blend_preserve": 0.0003, "quality_skybox_only": 0.0}[cfg["light_strategy"]]
                    if cfg["damp_materials"]:
                        strat_bonus += 0.0002
                    sc = 2.0 * d_ssim_raw + 0.8 * d_edge_raw - (d_de_raw / 20.0) - 0.02 * max(0.0, st["clipped_all_250_pct"] - 1.5) + strat_bonus
                    if strict_ok and sc > chosen_score:
                        chosen_score = sc
                        chosen = cfg
                finally:
                    tmp_xml.unlink(missing_ok=True)
            if chosen is not None:
                best_cfg = chosen
            else:
                # Fallback: pick highest composite score among shortlist (or quality_skybox_only damp=False)
                best_cfg = candidates[0]

    # Build final XML
    final_tree, edit_summary = build_polished_tree(
        orig_tree,
        allowed_mats=allowed_mats,
        floor_like_mats=floor_like_mats,
        focus_center=focus_center,
        radius=radius,
        cam_pos=cam_pos,
        min_offwidth=max(target_ow, eval_w),
        min_offheight=max(target_oh, eval_h),
        shadowsize=shadowsize,
        offsamples=offsamples,
        preserve_higher_quality=preserve_higher_quality,
        sky_rgb1=sky_rgb1,
        sky_rgb2=sky_rgb2,
        replace_existing_skybox=replace_existing_skybox,
        light_strategy=best_cfg["light_strategy"],
        exposure_gain=best_cfg["exposure_gain"],
        warmth_shift=best_cfg["warmth_shift"],
        headlight_scale=best_cfg["headlight_scale"],
        enable_shadow_key=enable_shadow_key,
        damp_materials=best_cfg["damp_materials"],
        max_bg_specular=max_bg_specular,
        max_bg_shininess=max_bg_shininess,
        max_bg_reflectance=max_bg_reflectance,
        subtle_floor_reflectance=subtle_floor_reflectance,
        shadowscale=shadowscale,
        max_znear_m=max_znear_m,
        compiled_model=m0,
        room_bounds=room_bounds,
        side_cam_pos=side_cam_pos,
        side_lift=float(best_cfg.get("side_lift", 0.0)),
    )
    xml_bytes = ET.tostring(final_tree.getroot(), encoding="utf-8")
    # Write candidate to a unique sibling temp file and audit BEFORE publishing to out_xml,
    # guaranteeing neither failed audits nor exceptions ever publish an unverified XML.
    out_xml.parent.mkdir(parents=True, exist_ok=True)
    fd_c, cand_name = tempfile.mkstemp(dir=str(out_xml.parent), prefix=f".{out_xml.name}.cand.", suffix=".xml")
    cand_tmp = Path(cand_name)
    try:
        with os.fdopen(fd_c, "wb") as fh_c:
            fh_c.write(xml_bytes)
            fh_c.flush()
            os.fsync(fh_c.fileno())
        wl_ok, wl_errors = audit_xml_whitelist(in_xml, cand_tmp, allowed_mats)
        sha_audit = audit_mjmodel_physics_sha256(in_xml, cand_tmp)
        if skip_rollout_parity:
            dyn_audit = {"passed": False, "status": "unverified_skipped", "skipped": True}
        else:
            dyn_audit = audit_dynamic_rollout_parity(in_xml, cand_tmp, keyframe=keyframe, ctrl_npz=ctrl_npz, settle_seconds=settle_seconds)

        publish_ok = bool(wl_ok and sha_audit["passed"] and (dyn_audit["passed"] or skip_rollout_parity))
        if not publish_ok:
            raise RuntimeError(
                f"Safety audit failed for {out_xml}: whitelist_ok={wl_ok} errors={wl_errors[:5]} "
                f"sha_ok={sha_audit['passed']} dyn_ok={dyn_audit['passed']}"
            )
        if out_xml.is_symlink():
            out_xml.unlink()
        os.replace(cand_tmp, out_xml)
    finally:
        try:
            cand_tmp.unlink(missing_ok=True)
        except OSError:
            pass

    # Render final views & measure stats/timing/metrics at exact native eval resolution
    after_imgs, after_times, after_sky = render_multi_view(out_xml, cams_to_eval, eval_w, eval_h, keyframe=keyframe, timing_repeats=timing_repeats)
    after_main = after_imgs.get(main_cam) if main_cam else None
    after_official = compute_official_metrics(ref_bgr, after_main) if (ref_bgr is not None and after_main is not None) else None
    after_photoreal = compute_photoreal_metrics(ref_bgr, after_main) if (ref_bgr is not None and after_main is not None) else None

    view_stats: dict[str, Any] = {}
    for cam in cams_to_eval:
        if cam in base_imgs and cam in after_imgs:
            bs = compute_image_stats(base_imgs[cam], sky_mask=base_sky.get(cam))
            as_ = compute_image_stats(after_imgs[cam], sky_mask=after_sky.get(cam))
            view_stats[cam] = {
                "before": bs,
                "after": as_,
                "render_timing_before": base_times.get(cam),
                "render_timing_after": after_times.get(cam),
                "delta_dark_px_le5_pct": round(as_["dark_px_le5_pct"] - bs["dark_px_le5_pct"], 3),
                "delta_sky_black_void_pct": round(as_["sky_black_void_pct"] - bs["sky_black_void_pct"], 3),
                "delta_mean_luma": round(as_["mean_luma"] - bs["mean_luma"], 2),
                "delta_clipped_all_250_pct": round(as_["clipped_all_250_pct"] - bs["clipped_all_250_pct"], 3),
                "delta_clipped_any_250_pct": round(as_["clipped_any_250_pct"] - bs["clipped_any_250_pct"], 3),
            }

    official_block = None
    metric_gate_passed: bool | None = None
    if base_official is not None and after_official is not None:
        bo = {k: v for k, v in base_official.items() if not k.endswith("_raw")}
        ao = {k: v for k, v in after_official.items() if not k.endswith("_raw")}
        d_ssim_raw = after_official["ssim_raw"] - base_official["ssim_raw"]
        d_edge_raw = after_official["edge_f1_raw"] - base_official["edge_f1_raw"]
        d_de_raw = after_official["delta_e_raw"] - base_official["delta_e_raw"]
        d_tone = ao["tone_distance"] - bo["tone_distance"]
        d_chroma = ao["chromatic_distance"] - bo["chromatic_distance"]
        metric_gate_passed = bool(
            (d_ssim_raw >= -metric_ssim_tol - 1e-12)
            and (d_edge_raw >= -metric_edge_tol - 1e-12)
            and (d_de_raw <= metric_de_tol + 1e-12)
            and ((not gate_tone_chroma) or (d_tone <= 1e-9 and d_chroma <= 1e-9))
        )
        official_block = {
            "note": "Exact evaluation1217/release21/score.py 256x192 formula on keyframe render vs reference frame (in-sample reconstruction-fit diagnostic when reference was used for skybox/search; NOT a frozen decoded-video official lock run).",
            "before": bo,
            "after": ao,
            "delta": {
                "ssim": round(ao["ssim"] - bo["ssim"], 4),
                "ssim_raw": round(d_ssim_raw, 6),
                "edge_f1": round(ao["edge_f1"] - bo["edge_f1"], 4),
                "edge_f1_raw": round(d_edge_raw, 6),
                "delta_e": round(ao["delta_e"] - bo["delta_e"], 2),
                "delta_e_raw": round(d_de_raw, 4),
                "tone_distance": round(d_tone, 3),
                "chromatic_distance": round(d_chroma, 3),
            },
            "metric_gate_passed": metric_gate_passed,
        }
    photoreal_block = None
    if base_photoreal is not None and after_photoreal is not None:
        photoreal_block = {
            "before": base_photoreal,
            "after": after_photoreal,
            "delta": {
                "ssim_rgb": round(after_photoreal["ssim_rgb"] - base_photoreal["ssim_rgb"], 4),
                "edge_f1_60_150": round(after_photoreal["edge_f1_60_150"] - base_photoreal["edge_f1_60_150"], 4),
                "lab_dist_u8": round(after_photoreal["lab_dist_u8"] - base_photoreal["lab_dist_u8"], 3),
                "lum_diff_u8": round(after_photoreal["lum_diff_u8"] - base_photoreal["lum_diff_u8"], 3),
            },
        }

    # Verify input file remained byte-identical
    assert sha256_file(in_xml) == orig_sha, "Input XML SHA-256 changed!"

    if save_views_dir is not None:
        save_views_dir.mkdir(parents=True, exist_ok=True)
        for cam, img in base_imgs.items():
            cv2.imwrite(str(save_views_dir / f"before_{cam}.png"), img)
        for cam, img in after_imgs.items():
            cv2.imwrite(str(save_views_dir / f"after_{cam}.png"), img)
        if ref_bgr is not None:
            cv2.imwrite(str(save_views_dir / "real_ref.png"), ref_bgr)

    report = {
        "input_xml": str(in_xml),
        "input_sha256": orig_sha,
        "output_xml": str(out_xml),
        "output_sha256": sha256_file(out_xml),
        "staged_sibling_links": staged_links,
        "keyframe": used_kf,
        "eval_resolution": [eval_w, eval_h],
        "cameras": {"main": main_cam, "side": side_cam, "aux": aux_cam},
        "skybox_rgb1": [round(x, 4) for x in sky_rgb1],
        "skybox_rgb2": [round(x, 4) for x in sky_rgb2],
        "allowed_static_bg_materials": sorted(allowed_mats),
        "edit_summary": edit_summary,
        "candidates_evaluated": len(candidates),
        "whitelist_audit": {"passed": wl_ok, "errors": wl_errors},
        "mjmodel_physics_sha256_audit": sha_audit,
        "dynamic_parity_audit": dyn_audit,
        "official_metrics_256x192": official_block,
        "photoreal_metrics_fullres": photoreal_block,
        "view_stats": view_stats,
        "reference_used": bool(ref_bgr is not None),
        "safety_passed": bool(wl_ok and sha_audit["passed"] and dyn_audit["passed"]),
        "metric_gate_passed": metric_gate_passed,
        "passed": bool(wl_ok and sha_audit["passed"] and dyn_audit["passed"]),
    }
    return report


# ============================================================================
# Offline self-test
# ============================================================================

def run_self_test() -> dict[str, Any]:
    sample_xml = """<mujoco model="clp_test">
  <!-- PRESERVE_ROOT_COMMENT -->
  <compiler angle="radian"/>
  <option timestep="0.002" gravity="0 0 -9.81"/>
  <visual>
    <global offwidth="320" offheight="240"/>
  </visual>
  <asset>
    <material name="floor_mat" rgba="0.5 0.5 0.5 1" specular="0.7" shininess="0.8"/>
    <material name="robot_mat" rgba="0.9 0.9 0.9 1" specular="0.6" shininess="0.7"/>
    <material name="shared_mat" rgba="0.4 0.4 0.4 1" specular="0.8"/>
    <material name="mocap_mat" rgba="0.3 0.6 0.3 1" specular="0.9"/>
  </asset>
  <worldbody>
    <light name="old_l" pos="0 0 2" dir="0 0 -1" diffuse="0.5 0.5 0.5"/>
    <geom name="floor" type="plane" size="2 2 0.1" material="floor_mat" contype="1" conaffinity="1"/>
    <geom name="shared_wall" type="box" pos="0 1.2 0.8" size="1.5 0.05 0.8" material="shared_mat"/>
    <camera name="main_cam" pos="0 -1.5 0.9" xyaxes="1 0 0 0 0.5 0.866" fovy="50"/>
    <camera name="side_cam" pos="1.4 -1.4 1.0" xyaxes="0.707 0.707 0 -0.25 0.25 0.935" fovy="55"/>
    <body name="box_obj" pos="0 0 0.2">
      <freejoint name="box_free"/>
      <geom name="box_geom" type="box" size="0.05 0.05 0.05" mass="0.3" material="shared_mat"/>
    </body>
    <body name="mocap_target" mocap="true" pos="0.3 0 0.1">
      <geom name="mocap_g" type="sphere" size="0.02" material="mocap_mat" contype="0" conaffinity="0"/>
    </body>
    <body name="panda_link0" pos="-0.3 0 0.1">
      <joint name="j1" type="hinge" axis="0 0 1" range="-1.5 1.5"/>
      <geom name="link0_g" type="capsule" size="0.03 0.1" mass="0.5" material="robot_mat"/>
    </body>
  </worldbody>
  <actuator>
    <position name="a1" joint="j1" kp="20"/>
  </actuator>
</mujoco>
"""
    results: dict[str, Any] = {}
    with tempfile.TemporaryDirectory(prefix="clp_selftest_") as td:
        tdir = Path(td)
        in_x = tdir / "scene.xml"
        in_x.write_text(sample_xml, encoding="utf-8")
        out_dir = tdir / "out"
        out_x = out_dir / "polished.xml"

        # 1. Positive three_point test (also tests native in-memory offscreen expansion 400x300 > 320x240)
        rep = polish_scene(
            in_x, out_x,
            light_strategy="three_point",
            shadowsize=1024, offsamples=2,
            render_width=400, render_height=300,
            settle_seconds=0.5,
            timing_repeats=2,
        )
        assert rep["passed"]
        assert rep["allowed_static_bg_materials"] == ["floor_mat"], f"Got {rep['allowed_static_bg_materials']}"
        assert rep["dynamic_parity_audit"]["max_dqpos"] == 0.0
        assert rep["dynamic_parity_audit"]["max_dqvel"] == 0.0
        assert rep["mjmodel_physics_sha256_audit"]["passed"]
        assert rep["view_stats"]["side_cam"]["after"]["sky_black_void_pct"] < rep["view_stats"]["side_cam"]["before"]["sky_black_void_pct"]
        assert rep["view_stats"]["side_cam"]["after"]["sky_black_void_pct"] == 0.0
        results["positive_three_point"] = "PASS"

        # 2. Negative tests: tamper physics / shared_mat / camera / 8 lights
        allowed = {"floor_mat"}
        txt = out_x.read_text(encoding="utf-8")
        for label, bad_src, bad_dst in [
            ("tamper_geom_pos", 'pos="0 1.2 0.8"', 'pos="0 1.21 0.8"'),
            ("tamper_contype", 'contype="1"', 'contype="0"'),
            ("tamper_robot_mat", 'name="robot_mat" rgba="0.9 0.9 0.9 1" specular="0.6"', 'name="robot_mat" rgba="0.9 0.9 0.9 1" specular="0.1"'),
            ("tamper_shared_mat", 'name="shared_mat" rgba="0.4 0.4 0.4 1" specular="0.8"', 'name="shared_mat" rgba="0.4 0.4 0.4 1" specular="0.1"'),
            ("tamper_mocap_mat", 'name="mocap_mat" rgba="0.3 0.6 0.3 1" specular="0.9"', 'name="mocap_mat" rgba="0.3 0.6 0.3 1" specular="0.1"'),
            ("tamper_camera", 'fovy="50"', 'fovy="51"'),
            ("tamper_kp", 'kp="20"', 'kp="21"'),
        ]:
            assert bad_src in txt, f"Test pattern missing: {label}"
            bad_x = out_dir / f"{label}.xml"
            bad_x.write_text(txt.replace(bad_src, bad_dst, 1), encoding="utf-8")
            ok, errs = audit_xml_whitelist(in_x, bad_x, allowed)
            assert not ok, f"Whitelist failed to catch {label}"
            results[label] = f"PASS ({errs[0][:60]})"

        # 3. Negative test: 8 lights exceeds OpenGL budget
        bad_l = out_dir / "tamper_8lights.xml"
        extra = "".join(f'<light name="ex{i}" pos="0 0 2" dir="0 0 -1"/>' for i in range(6))
        bad_l.write_text(txt.replace("<worldbody>", f"<worldbody>{extra}", 1), encoding="utf-8")
        ok, errs = audit_xml_whitelist(in_x, bad_l, allowed)
        assert not ok, "Failed to catch >7 lights"
        results["tamper_8lights"] = f"PASS ({errs[0][:60]})"

        # 3b. Negative test: remove entire <visual> block
        bad_v = out_dir / "tamper_rm_visual.xml"
        import re as _re
        bad_v.write_text(_re.sub(r"<visual>.*?</visual>", "", txt, flags=_re.S), encoding="utf-8")
        ok, errs = audit_xml_whitelist(in_x, bad_v, allowed)
        assert not ok, "Failed to catch removed <visual>"
        results["tamper_rm_visual"] = f"PASS ({errs[0][:60]})"

        # 4. Positive blend_preserve with ctrl.npz
        ctrl_p = tdir / "ctrl.npz"
        np.savez(ctrl_p, ctrl=np.linspace(0.0, 0.4, 250, dtype=np.float64)[:, None])
        out_bp = out_dir / "polished_bp.xml"
        rep_bp = polish_scene(
            in_x, out_bp,
            light_strategy="blend_preserve",
            shadowsize=1024, offsamples=2,
            render_width=320, render_height=240,
            ctrl_npz=ctrl_p, settle_seconds=0.5,
        )
        assert rep_bp["passed"] and rep_bp["dynamic_parity_audit"]["max_dqpos"] == 0.0
        results["positive_blend_preserve_ctrl"] = "PASS"

        # 5. Negative test: removing a non-manifest root comment is caught
        assert "PRESERVE_ROOT_COMMENT" in txt
        bad_c = out_dir / "tamper_rm_comment.xml"
        bad_c.write_text(txt.replace("<!-- PRESERVE_ROOT_COMMENT -->", "", 1), encoding="utf-8")
        ok, errs = audit_xml_whitelist(in_x, bad_c, allowed)
        assert not ok, "Failed to catch removed root comment"
        results["tamper_rm_root_comment"] = f"PASS ({errs[0][:60]})"

        # 6. Negative test: exception during audit never publishes out_xml or overwrites prior out_xml
        bad_ctrl = tdir / "bad_ctrl.npz"
        np.savez(bad_ctrl, ctrl=np.array([[float("nan")]], dtype=np.float64))
        sentinel_out = out_dir / "sentinel.xml"
        sentinel_out.write_text("KEEP_ME", encoding="utf-8")
        fresh_out = out_dir / "never_created.xml"
        for target in (sentinel_out, fresh_out):
            raised = False
            try:
                polish_scene(in_x, target, light_strategy="blend_preserve", shadowsize=1024, offsamples=2, render_width=320, render_height=240, ctrl_npz=bad_ctrl, settle_seconds=0.5)
            except Exception:
                raised = True
            assert raised, f"Expected exception for {target}"
        assert sentinel_out.read_text(encoding="utf-8") == "KEEP_ME"
        assert not fresh_out.exists()
        results["exception_rollback_atomic"] = "PASS"

        # 7. Regression test: side_lift uses spot cutoff=180 (not mjLIGHT_POINT) and actually changes pixels in OSMesa
        out_sl = out_dir / "polished_sl.xml"
        rep_sl = polish_scene(
            in_x, out_sl,
            light_strategy="blend_preserve",
            side_lift=1.2,
            shadowsize=1024, offsamples=2,
            render_width=160, render_height=120,
            settle_seconds=0.1,
            timing_repeats=1,
        )
        assert rep_sl["passed"], "side_lift polish failed safety audit"
        m_sl = mj.MjModel.from_xml_path(str(out_sl))
        sf_id = mj.mj_name2id(m_sl, mj.mjtObj.mjOBJ_LIGHT, "clp_side_fill")
        assert sf_id >= 0 and int(m_sl.light_type[sf_id]) == int(mj.mjtLightType.mjLIGHT_SPOT)
        assert abs(float(m_sl.light_cutoff[sf_id]) - 180.0) < 1e-3
        img_no_sl, _ = render_camera_bgr(out_bp, "main_cam", 160, 120)
        img_sl, _ = render_camera_bgr(out_sl, "main_cam", 160, 120)
        diff_sl = float(np.mean(np.abs(img_sl.astype(np.float64) - img_no_sl.astype(np.float64))))
        assert diff_sl > 0.5, f"side_lift had no visible effect in OSMesa (mean_abs_diff={diff_sl:.4f})"
        results["side_lift_spot180_active_osmesa"] = f"PASS (mean_abs_diff={diff_sl:.2f})"

    results["all_passed"] = True
    return results


def main() -> None:
    ap = argparse.ArgumentParser(description="Pure-visual indoor lighting & quality polisher for MuJoCo scenes.")
    ap.add_argument("--scene-xml", type=Path, default=None, help="Input frozen MuJoCo scene XML")
    ap.add_argument("--out-xml", type=Path, default=None, help="Output polished XML (must differ from input)")
    ap.add_argument("--light-strategy", choices=["auto", "three_point", "blend_preserve", "quality_skybox_only"], default="auto")
    ap.add_argument("--warmth", choices=["neutral", "warm", "cool"], default="neutral")
    ap.add_argument("--shadowsize", type=int, default=4096)
    ap.add_argument("--offsamples", type=int, default=4)
    ap.add_argument("--no-preserve-higher-quality", action="store_true")
    ap.add_argument("--min-offwidth", type=int, default=0)
    ap.add_argument("--min-offheight", type=int, default=0)
    ap.add_argument("--replace-existing-skybox", action="store_true")
    ap.add_argument("--no-shadow-key", action="store_true")
    ap.add_argument("--no-damp-materials", action="store_true")
    ap.add_argument("--max-bg-specular", type=float, default=0.14)
    ap.add_argument("--max-bg-shininess", type=float, default=0.30)
    ap.add_argument("--max-bg-reflectance", type=float, default=0.08)
    ap.add_argument("--subtle-floor-reflectance", type=float, default=0.0)
    ap.add_argument("--shadowscale", type=float, default=None)
    ap.add_argument("--max-znear-m", type=float, default=None, help="If compiled znear*extent exceeds this (meters), tighten <map znear>")
    ap.add_argument("--exposure-gain", type=float, default=1.0)
    ap.add_argument("--warmth-shift", type=float, default=0.0)
    ap.add_argument("--headlight-scale", type=float, default=1.0)
    ap.add_argument("--side-lift", type=float, default=0.0, help="Soft shadowless point fill near side_cam in blend_preserve (0=off)")
    ap.add_argument("--also-damp-photoreal", action="store_true")
    ap.add_argument("--keyframe", default="auto")
    ap.add_argument("--real-frame", type=Path, default=None)
    ap.add_argument("--real-video", type=Path, default=None)
    ap.add_argument("--ctrl-npz", type=Path, default=None)
    ap.add_argument("--settle-seconds", type=float, default=3.0)
    ap.add_argument("--render-width", type=int, default=640)
    ap.add_argument("--render-height", type=int, default=480)
    ap.add_argument("--metric-ssim-tol", type=float, default=0.0)
    ap.add_argument("--metric-edge-tol", type=float, default=0.0)
    ap.add_argument("--metric-de-tol", type=float, default=0.0)
    ap.add_argument("--gate-tone-chroma", action="store_true")
    ap.add_argument("--timing-repeats", type=int, default=3)
    ap.add_argument("--report-json", type=Path, default=None)
    ap.add_argument("--save-views-dir", type=Path, default=None)
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()

    if args.self_test:
        res = run_self_test()
        print(json.dumps(res, indent=2))
        return

    if args.scene_xml is None or args.out_xml is None:
        ap.error("--scene-xml and --out-xml are required unless --self-test is set")

    rep = polish_scene(
        args.scene_xml,
        args.out_xml,
        light_strategy=args.light_strategy,
        warmth=args.warmth,
        shadowsize=args.shadowsize,
        offsamples=args.offsamples,
        preserve_higher_quality=not args.no_preserve_higher_quality,
        min_offwidth=args.min_offwidth,
        min_offheight=args.min_offheight,
        replace_existing_skybox=args.replace_existing_skybox,
        enable_shadow_key=not args.no_shadow_key,
        damp_materials=not args.no_damp_materials,
        max_bg_specular=args.max_bg_specular,
        max_bg_shininess=args.max_bg_shininess,
        max_bg_reflectance=args.max_bg_reflectance,
        subtle_floor_reflectance=args.subtle_floor_reflectance,
        shadowscale=args.shadowscale,
        max_znear_m=args.max_znear_m,
        exposure_gain=args.exposure_gain,
        warmth_shift=args.warmth_shift,
        headlight_scale=args.headlight_scale,
        side_lift=args.side_lift,
        preserve_photoreal=not args.also_damp_photoreal,
        keyframe=args.keyframe,
        real_frame=args.real_frame,
        real_video=args.real_video,
        ctrl_npz=args.ctrl_npz,
        settle_seconds=args.settle_seconds,
        render_width=args.render_width,
        render_height=args.render_height,
        metric_ssim_tol=args.metric_ssim_tol,
        metric_edge_tol=args.metric_edge_tol,
        metric_de_tol=args.metric_de_tol,
        gate_tone_chroma=args.gate_tone_chroma,
        timing_repeats=args.timing_repeats,
        save_views_dir=args.save_views_dir,
    )
    if args.report_json is not None:
        args.report_json.parent.mkdir(parents=True, exist_ok=True)
        args.report_json.write_text(json.dumps(rep, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(rep, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
