"""Autonomous Multi-Round Stage 2 Visual Self-Refine Loop for Real2Sim v4.

Runs in Stage 2 STRICTLY BEFORE Stage 3 cryptographic scene freeze.
Zero scene hardcoding, zero dataset priors, zero physics-cheating edits.

Architecture:
  Each round (up to `max_rounds`, default 4):
    1. Multi-view OSMesa rendering (`SIM main_cam`, `SIM overview`, `SIM head_cam`/`wrist_cam`)
       + 2x2 side-by-side comparison sheet against `REAL t=0`.
    2. Quantitative visual & geometric diagnostics directly from compiled MuJoCo `MjModel`/`MjData`,
       segmentation masks, and `REAL t=0`:
         - Official 256x192 SSIM, Edge F1, CIE Lab delta_e, luminance/white-balance gap,
           Lab color-histogram distance, overexposure %, sky/void %, wall ratio.
         - Segmentation-guided unoccluded tabletop/wall/floor RGB recovery from `REAL t=0`.
         - Hand & target visibility fractions + 3D framing checks on `main_cam` and ego camera
           (`head_cam` / `wrist_cam`), including 0-deg horizon roll and staring-at-wall detection.
         - Direct MuJoCo XML + kinematic/contact phantom duplicate/slanted/intersecting
           non-supporting furniture detection with hard protection of robot, targets,
           containers, floor, and all supporting structures.
    3. Dual-mode Critic:
         - Online VLM Critic via hardened `common.vlm_transport` AF_UNIX socket (when available),
           or injected `vlm_critic_fn` callback (for unit tests),
         - Deterministic geometric/visual fallback critic (100% offline & zero-flake).
       Outputs a strictly schema-validated JSON action plan restricted to 5 safe allowlisted
       repair actions:
         - `adjust_camera_pose`
         - `remove_phantom_duplicate_furniture`
         - `adjust_lighting_and_exposure`
         - `patch_surface_appearance`
         - `add_enclosure_walls`
    4. Atomic Transactional Gate:
         - Applies actions to a staged candidate XML copy, compiles with MuJoCo (0 warnings),
           runs a 0.5s settle physics gate (`max_penetration_mm <= 4.95`, targets & containers
           undisturbed `< 5.0mm`, robot base/stance stable), re-renders, and scores combined
           visual alignment.
         - Commits ONLY if physics passes AND visual alignment strictly improves; otherwise
           atomically rolls back to the best XML.
         - Early-stops when quality crosses `target_score` with zero critical defects OR after
           2 consecutive rounds without improvement.
    5. Emits `refined_scene.xml`, `stage2_self_refine_report.json`, and `before_after_refine.jpg`.
"""
from __future__ import annotations

import argparse
import base64
import copy
import errno
import hashlib
import json
import math
import os
import re
import select
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import uuid
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

os.environ.setdefault("MUJOCO_GL", "osmesa")
os.environ.setdefault("PYOPENGL_PLATFORM", "osmesa")

import cv2
import mujoco as mj
import numpy as np

# Optional import of frozen v2_arch/common/vlm_transport.py (read-only reuse)
_VLM_TX: Any = None
for _cand_root in (
    os.environ.get("R2S_V2_ARCH_ROOT", ""),
    str(Path(__file__).resolve().parent.parent),
):
    if not _cand_root:
        continue
    _p = Path(_cand_root)
    if (_p / "common" / "vlm_transport.py").is_file():
        if str(_p) not in sys.path:
            sys.path.insert(0, str(_p))
        try:
            from common import vlm_transport as _imported_vlm_tx  # type: ignore

            _VLM_TX = _imported_vlm_tx
            break
        except Exception:
            pass

SCHEMA_VERSION = "stage2_visual_self_refine_v4.0"

# Official evaluation image size (consistent with visual_refiner.py / score.py)
_EVAL_W = 256
_EVAL_H = 192

# Strict allowlisted repair vocabulary
ALLOWED_ACTIONS: frozenset[str] = frozenset({
    "adjust_camera_pose",
    "remove_phantom_duplicate_furniture",
    "adjust_lighting_and_exposure",
    "patch_surface_appearance",
    "add_enclosure_walls",
})

# Safe physical & visual bounds
MAIN_CAM_MAX_DPITCH_DEG = 6.0
MAIN_CAM_MAX_DYAW_DEG = 6.0
MAIN_CAM_MAX_DFOVY_DEG = 8.0
MAIN_CAM_MAX_DPOS_M = 0.08
MAIN_CAM_FOVY_RANGE = (25.0, 110.0)

EGO_CAM_MAX_DPITCH_DEG = 55.0
EGO_CAM_MAX_DYAW_DEG = 25.0
EGO_CAM_MAX_DFOVY_DEG = 20.0
EGO_CAM_MAX_DPOS_M = 0.06
EGO_CAM_PITCH_RANGE = (-75.0, -15.0)
EGO_CAM_FOVY_RANGE = (55.0, 95.0)

EXPOSURE_SCALE_RANGE = (0.55, 1.85)
COLOR_TEMP_RANGE = (0.85, 1.15)
AMBIENT_BOOST_RANGE = (-0.15, 0.25)
SPECULAR_SCALE_RANGE = (0.15, 1.25)
MAX_WORLD_LIGHTS = 7
MAX_OVEREXPOSED_PCT = 5.0
MAX_NEAR_CLIP_M = 0.045

DEFAULT_MAX_ROUNDS = 4
DEFAULT_TARGET_SCORE = 0.90
DEFAULT_MIN_IMPROVEMENT = 1e-4
DEFAULT_SETTLE_SECONDS = 0.5
DEFAULT_MAX_PENETRATION_MM = 4.95
DEFAULT_MAX_BODY_DISP_MM = 5.0
DEFAULT_VLM_TIMEOUT_S = 60.0

_WORLD_UP = np.array([0.0, 0.0, 1.0], dtype=np.float64)
_CAM_ORIENT_ATTRS = ("quat", "euler", "axisangle", "xyaxes", "zaxis")
_NON_XML_ASSET_EXTS = frozenset({".png", ".jpg", ".jpeg", ".webp", ".stl", ".obj", ".msh"})
_SCRATCH_XML_PREFIXES = ("_s2sr_work_", "_s2sr_cand_", "_s2sr_acc_")
_FENCE_BLOCK_RE = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.DOTALL | re.IGNORECASE)

_SHELL_NAME_RE = re.compile(
    r"(?:^rf_|(?:^|[_\-/])(floor|ground|wall|ceiling|roof|baseboard|skirting|dado|stripe|crown|"
    r"partition|backdrop|skybox|room_box|room_wall|room_floor|room_ceiling)(?:$|[_\-/\d]))",
    re.IGNORECASE,
)
_NON_TABLE_PROP_RE = re.compile(
    r"(?:^|[_\-/])(laptop|monitor|screen|pc|cable|wire|cord|plug|adapter|strip|device|"
    r"chair|stool|shoe|sneaker|bottle|can|cup|mug|book|tray|bag|knife|eraser|vise|stand|"
    r"wrapper|pack|carton|package|riser|sideboard|cabinet|shelf|equipment|fixture|person|leg)(?:$|[_\-/\d])",
    re.IGNORECASE,
)
_FLOOR_NAME_RE = re.compile(r"(?:^|[_\-/])(floor|ground|carpet)(?:$|[_\-/\d])", re.IGNORECASE)
_TABLE_NAME_RE = re.compile(
    r"(?:^|[_\-/])(table|tabletop|desk|counter|workbench|breadboard|surface|slab|bench)(?:$|[_\-/\d])",
    re.IGNORECASE,
)
_CONTAINER_NAME_RE = re.compile(
    r"(?:^|[_\-/])(basket|bin|crate|tray|bowl|plate|rack|box|holder|container|bucket|"
    r"drawer|cabinet|shelf|carton|pedestal|mount|conveyor|roller|sink|stove)(?:$|[_\-/\d])",
    re.IGNORECASE,
)
_EGO_HEAD_CAM_NAMES = (
    "head_cam", "g1_head_cam", "head_camera", "d435", "ego_cam", "egocentric_cam", "robot_head_cam",
)
_EGO_WRIST_CAM_NAMES = (
    "wrist_cam", "arm_wrist_cam_left", "arm_wrist_cam_right",
    "wrist_cam_left", "wrist_cam_right", "ee_cam", "hand_cam", "eye_in_hand_cam",
)
_OVERVIEW_CAM_NAMES = ("action_cam", "side_cam", "overview_cam", "oblique_cam", "context_cam", "front_cam")


# ============================================================================
# Utilities: math, hashing, atomic IO, staging, video frame decode
# ============================================================================

def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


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
        os.replace(tmp_path, path)
    except Exception:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def _atomic_write_json(path: Path, obj: dict[str, Any]) -> None:
    payload = (json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8")
    _atomic_write_bytes(path, payload)


def _finite_float(val: Any) -> float | None:
    if isinstance(val, bool) or val is None:
        return None
    if not isinstance(val, (int, float, np.integer, np.floating)):
        return None
    fv = float(val)
    return fv if math.isfinite(fv) else None


def _parse_floats(raw: str | None) -> list[float] | None:
    if not raw:
        return None
    parts = raw.strip().split()
    if not parts:
        return None
    try:
        vals = [float(x) for x in parts]
    except ValueError:
        return None
    return vals if all(math.isfinite(v) for v in vals) else None


def _fmt_vec(vals: Sequence[float] | np.ndarray, ndigits: int = 5) -> str:
    fmt = f"{{:.{ndigits}f}}"
    return " ".join(fmt.format(float(v)) for v in vals)


def _unit(v: np.ndarray, fallback: np.ndarray | None = None) -> np.ndarray:
    arr = np.asarray(v, dtype=np.float64)
    n = float(np.linalg.norm(arr))
    if not math.isfinite(n) or n < 1e-12:
        if fallback is not None:
            return np.asarray(fallback, dtype=np.float64).copy()
        return np.array([1.0, 0.0, 0.0], dtype=np.float64)
    return arr / n


def _rot_z(rad: float) -> np.ndarray:
    c, s = math.cos(rad), math.sin(rad)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)


def _axis_angle_rot(axis: np.ndarray, rad: float) -> np.ndarray:
    k = _unit(axis)
    c, s = math.cos(rad), math.sin(rad)
    kx, ky, kz = float(k[0]), float(k[1]), float(k[2])
    K = np.array([[0.0, -kz, ky], [kz, 0.0, -kx], [-ky, kx, 0.0]], dtype=np.float64)
    return np.eye(3, dtype=np.float64) + s * K + (1.0 - c) * (K @ K)


def _world_dir_to_zero_roll_axes(fwd_w: np.ndarray, fallback_right: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Compute world `(right, up)` for MuJoCo camera looking along `fwd_w` with exact 0-deg horizon roll."""
    f = _unit(fwd_w)
    right = np.cross(f, _WORLD_UP)
    if float(np.linalg.norm(right)) < 1e-5:
        if fallback_right is not None:
            right = np.asarray(fallback_right, dtype=np.float64)
            right = right - float(np.dot(right, f)) * f
        if float(np.linalg.norm(right)) < 1e-5:
            right = np.cross(f, np.array([1.0, 0.0, 0.0], dtype=np.float64))
            if float(np.linalg.norm(right)) < 1e-5:
                right = np.cross(f, np.array([0.0, 1.0, 0.0], dtype=np.float64))
    right = _unit(right)
    up = _unit(np.cross(right, f))
    return right, up


def _camera_orientation_metrics(cam_xmat: np.ndarray) -> tuple[float, float, bool]:
    """Return `(pitch_deg, roll_deg, roll_defined)` in world coordinates (negative pitch = looking down).

    Computes honest roll all the way up to 0.5 deg from exact vertical singularity (|fwd_z| <= 0.99996);
    only marks `roll_defined=False` inside the true <0.5 deg gimbal singularity around straight +/-90 deg.
    """
    R = np.asarray(cam_xmat, dtype=np.float64).reshape(3, 3)
    right = _unit(R[:, 0])
    fwd = _unit(-R[:, 2])
    pitch_deg = math.degrees(math.asin(float(np.clip(fwd[2], -1.0, 1.0))))
    if abs(float(fwd[2])) > 0.99996:
        # True gimbal singularity (<0.51 deg from exact zenith/nadir): report roll_defined=False
        return float(pitch_deg), 0.0, False
    h_right, h_up = _world_dir_to_zero_roll_axes(fwd)
    roll_deg = math.degrees(math.atan2(float(np.dot(right, h_up)), float(np.dot(right, h_right))))
    return float(pitch_deg), float(roll_deg), True


def _camera_pitch_and_roll_deg(cam_xmat: np.ndarray) -> tuple[float, float]:
    """Return `(pitch_deg, roll_deg)` in world coordinates (negative pitch = looking downward)."""
    p, r, _ = _camera_orientation_metrics(cam_xmat)
    return p, r


def decode_real_frame0_bgr(real_source: Path | str) -> np.ndarray:
    """Decode frame 0 BGR uint8 image from an image or video (supports AV1/HEVC via imageio_ffmpeg)."""
    p = Path(real_source)
    if not p.is_file():
        raise FileNotFoundError(f"Reference image/video not found: {p}")
    if p.suffix.lower() in (".png", ".jpg", ".jpeg", ".bmp", ".webp", ".tif", ".tiff"):
        img = cv2.imread(str(p), cv2.IMREAD_COLOR)
        if img is not None and img.size > 0:
            return np.ascontiguousarray(img, dtype=np.uint8)
        raise RuntimeError(f"Failed to decode reference image: {p}")

    cap = cv2.VideoCapture(str(p))
    try:
        ok, frame = cap.read() if cap.isOpened() else (False, None)
    finally:
        cap.release()
    if ok and frame is not None and frame.size > 0:
        return np.ascontiguousarray(frame, dtype=np.uint8)

    # Fallback 1: ffmpeg / imageio_ffmpeg single-frame extract (handles AV1/HEVC cleanly)
    ffmpeg_exe = "ffmpeg"
    try:
        import imageio_ffmpeg  # type: ignore

        ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        pass
    fd, tmp_png = tempfile.mkstemp(prefix=".s2sr_f0_", suffix=".png")
    os.close(fd)
    tmp_path = Path(tmp_png)
    try:
        proc = subprocess.run(
            [ffmpeg_exe, "-y", "-loglevel", "error", "-i", str(p), "-frames:v", "1", str(tmp_path)],
            capture_output=True,
            timeout=60,
            check=False,
        )
        if proc.returncode == 0 and tmp_path.is_file() and tmp_path.stat().st_size > 0:
            img = cv2.imread(str(tmp_path), cv2.IMREAD_COLOR)
            if img is not None and img.size > 0:
                return np.ascontiguousarray(img, dtype=np.uint8)
    except Exception:
        pass
    finally:
        tmp_path.unlink(missing_ok=True)

    # Fallback 2: imageio.v3
    try:
        import imageio.v3 as iio  # type: ignore

        rgb = iio.imread(str(p), index=0)
        if rgb is not None and getattr(rgb, "ndim", 0) == 3 and rgb.shape[2] >= 3:
            return cv2.cvtColor(np.ascontiguousarray(rgb[:, :, :3], dtype=np.uint8), cv2.COLOR_RGB2BGR)
    except Exception:
        pass

    raise RuntimeError(f"Unable to decode frame 0 from reference video: {p}")


def _collect_included_sibling_xmls(src_xml: Path) -> set[Path]:
    """Collect read-only `<include file="..."/>` XML files residing within `src_xml.parent` tree."""
    src_dir = src_xml.resolve().parent
    found: set[Path] = set()
    visited: set[Path] = set()

    def _walk(cur_xml: Path) -> None:
        cur_res = cur_xml.resolve()
        if cur_res in visited or not cur_res.is_file():
            return
        visited.add(cur_res)
        try:
            root = ET.parse(cur_res).getroot()
        except Exception:
            return
        for inc in root.findall(".//include"):
            raw = (inc.get("file") or "").strip()
            if not raw:
                continue
            cand = (src_dir / raw).resolve()
            if not cand.is_file():
                cand = (cur_res.parent / raw).resolve()
            if cand.is_file() and cand != src_xml.resolve():
                if src_dir in cand.parents:
                    found.add(cand)
                _walk(cand)

    _walk(src_xml)
    return found


def _rewrite_include_target_bytes(
    xml_bytes: bytes,
    old_rel_names: set[str],
    new_name: str,
    *,
    xml_parent_dir: Path | None = None,
    root_dir: Path | None = None,
) -> bytes:
    """Rewrite `<include file="..."/>` entries targeting `old_rel_names` to `new_name` in staged XML bytes."""
    try:
        root = ET.fromstring(xml_bytes)
    except Exception:
        return xml_bytes
    changed = False
    for inc in root.findall(".//include"):
        raw = (inc.get("file") or "").strip()
        if not raw:
            continue
        if xml_parent_dir is not None and root_dir is not None:
            cand = Path(os.path.normpath(str(xml_parent_dir / raw)))
            for old_nm in old_rel_names:
                if cand == Path(os.path.normpath(str(root_dir / old_nm))):
                    rel_new = Path(os.path.relpath(root_dir / new_name, xml_parent_dir)).as_posix()
                    inc.set("file", rel_new)
                    changed = True
                    break
        else:
            norm = Path(os.path.normpath(raw)).as_posix()
            if norm in old_rel_names:
                inc.set("file", new_name)
                changed = True
    if not changed:
        return xml_bytes
    return ET.tostring(root, encoding="utf-8", xml_declaration=True)


def _stage_scene_dir(
    src_xml: Path,
    work_dir: Path,
    *,
    reserved_names: frozenset[str] = frozenset(),
) -> dict[str, str]:
    """Stage read-only scene dependencies into `work_dir` without ever symlinking writable XMLs.

    - Read-only asset directories (`assets`, `menagerie`, `textures`, `meshes`, `_room_furnish*`)
      and non-XML sibling assets (`.png`, `.jpg`, `.stl`, `.obj`, `.msh`, `.webp`) are symlinked.
    - Included XML files under `src_xml.parent` (sibling or nested `<include>`, including valid
      included files named `scene.xml` or `refined_scene.xml`!) are COPIED as isolated regular
      files via atomic write (never symlinked!).
    - If a valid included sibling collides with `reserved_names` (e.g. `refined_scene.xml` in the
      final output directory), it is copied under a deterministic collision-free alias verified
      against all existing sibling/included/output filenames, and returned in the rename map so
      staged XMLs rewrite their `<include>` without clobbering or skipping any included file.
    """
    src_xml_res = src_xml.resolve()
    src_dir = src_xml_res.parent
    work_dir.mkdir(parents=True, exist_ok=True)
    dst_dir = work_dir.resolve()
    if src_dir == dst_dir:
        raise ValueError(f"Staging destination must not alias source XML directory: {dst_dir}")

    included_xmls = _collect_included_sibling_xmls(src_xml_res)
    renamed_includes: dict[str, str] = {}

    # Collect all occupied names across src_dir, work_dir, included_xmls, and reserved_names
    occupied_names: set[str] = set(reserved_names)
    for p in src_dir.iterdir():
        occupied_names.add(p.name)
    for p in work_dir.iterdir():
        occupied_names.add(p.name)
    for inc_p in included_xmls:
        try:
            occupied_names.add(inc_p.relative_to(src_dir).parts[0])
        except ValueError:
            pass

    for entry in sorted(src_dir.iterdir(), key=lambda p: p.name):
        if entry.name.startswith(".") or entry.resolve(strict=False) == src_xml_res:
            continue
        is_included = entry.is_file() and entry.suffix.lower() == ".xml" and entry.resolve() in included_xmls
        if entry.name.startswith(_SCRATCH_XML_PREFIXES) and not is_included:
            continue
        if entry.name in reserved_names:
            if is_included:
                alias_name = f"_s2sr_inc_{entry.name}"
                idx = 0
                while alias_name in occupied_names:
                    idx += 1
                    alias_name = f"_s2sr_inc_{idx}_{entry.name}"
                occupied_names.add(alias_name)
                alias_dst = work_dir / alias_name
                _atomic_write_bytes(alias_dst, entry.read_bytes())
                renamed_includes[entry.name] = alias_name
            continue
        dst = work_dir / entry.name
        if dst.exists() or dst.is_symlink():
            continue
        if entry.is_dir():
            if entry.name in ("assets", "menagerie", "textures", "meshes") or entry.name.startswith("_room_furnish"):
                er = entry.resolve()
                if er != dst_dir and er not in dst_dir.parents:
                    dst.symlink_to(er)
        elif entry.is_file():
            suf = entry.suffix.lower()
            if suf in _NON_XML_ASSET_EXTS:
                dst.symlink_to(entry.resolve())
            elif is_included:
                _atomic_write_bytes(dst, entry.read_bytes())

    # Copy any nested `<include file="subdir/part.xml"/>` outside already-symlinked asset dirs
    for inc_path in sorted(included_xmls):
        try:
            rel = inc_path.relative_to(src_dir)
        except ValueError:
            continue
        if len(rel.parts) <= 1:
            continue
        top = work_dir / rel.parts[0]
        if top.is_symlink():
            continue
        dst = work_dir / rel
        if not dst.exists() and not dst.is_symlink():
            _atomic_write_bytes(dst, inc_path.read_bytes())

    # Update any staged included XML that itself references a renamed reserved sibling
    if renamed_includes:
        for orig_nm, alias_nm in renamed_includes.items():
            for inc_path in sorted(included_xmls):
                try:
                    rel = inc_path.relative_to(src_dir)
                except ValueError:
                    continue
                target_nm = renamed_includes.get(rel.as_posix(), rel.as_posix())
                staged_p = work_dir / target_nm
                if staged_p.is_file() and not staged_p.is_symlink():
                    orig_b = staged_p.read_bytes()
                    updated = _rewrite_include_target_bytes(
                        orig_b, {orig_nm}, alias_nm,
                        xml_parent_dir=staged_p.parent, root_dir=work_dir,
                    )
                    if updated != orig_b:
                        _atomic_write_bytes(staged_p, updated)

    return renamed_includes


def _compile_model_capture_warnings(xml_path: Path) -> tuple[mj.MjModel, list[str]]:
    """Compile MuJoCo XML while capturing any MuJoCo warnings cleanly."""
    captured: list[str] = []
    has_cb = hasattr(mj, "set_mju_user_warning") and hasattr(mj, "get_mju_user_warning")
    prev_cb = mj.get_mju_user_warning() if has_cb else None

    def _on_warn(msg: str) -> None:
        captured.append(str(msg))

    try:
        if has_cb:
            mj.set_mju_user_warning(_on_warn)
        model = mj.MjModel.from_xml_path(str(xml_path))
    finally:
        if has_cb:
            mj.set_mju_user_warning(prev_cb)
    return model, captured


def _resolve_keyframe_name(m: mj.MjModel, keyframe: str | None) -> str:
    if keyframe:
        if mj.mj_name2id(m, mj.mjtObj.mjOBJ_KEY, keyframe) >= 0:
            return keyframe
    for cand in ("stand", "arm_home", "neutral_pose", "home"):
        if mj.mj_name2id(m, mj.mjtObj.mjOBJ_KEY, cand) >= 0:
            return cand
    if m.nkey > 0:
        nm = mj.mj_id2name(m, mj.mjtObj.mjOBJ_KEY, 0)
        if nm:
            return nm
    return ""


def _reset_to_keyframe(m: mj.MjModel, d: mj.MjData, keyframe: str | None) -> str:
    kf = _resolve_keyframe_name(m, keyframe)
    if kf:
        kid = mj.mj_name2id(m, mj.mjtObj.mjOBJ_KEY, kf)
        if kid >= 0:
            mj.mj_resetDataKeyframe(m, d, kid)
            mj.mj_forward(m, d)
            return kf
    mj.mj_resetData(m, d)
    mj.mj_forward(m, d)
    return ""


def _ensure_offscreen(m: mj.MjModel, width: int, height: int) -> None:
    m.vis.global_.offwidth = max(int(m.vis.global_.offwidth), int(width))
    m.vis.global_.offheight = max(int(m.vis.global_.offheight), int(height))


# ============================================================================
# Scene Kinematics, AABBs, Protection Graph & Phantom Furniture Detection
# ============================================================================

@dataclass
class SceneProtection:
    robot_body_ids: set[int]
    free_body_ids: set[int]
    flex_body_ids: set[int]
    container_body_ids: set[int]
    supporting_body_ids: set[int]
    supporting_geom_ids: set[int]
    floor_geom_ids: set[int]
    protected_body_ids: set[int]
    protected_geom_ids: set[int]
    protected_body_names: set[str]
    protected_geom_names: set[str]
    hand_body_ids: list[int]
    torso_body_id: int
    is_humanoid: bool
    geom_aabbs: dict[int, tuple[np.ndarray, np.ndarray]]
    body_aabbs: dict[int, tuple[np.ndarray, np.ndarray]]


def _body_children_map(m: mj.MjModel) -> dict[int, list[int]]:
    children: dict[int, list[int]] = {bi: [] for bi in range(m.nbody)}
    for bi in range(1, m.nbody):
        children[int(m.body_parentid[bi])].append(bi)
    return children


def _body_subtree(children: dict[int, list[int]], root_b: int) -> set[int]:
    out: set[int] = set()
    stack = [int(root_b)]
    while stack:
        cur = stack.pop()
        if cur not in out:
            out.add(cur)
            stack.extend(children.get(cur, ()))
    return out


def _compute_geom_aabb(m: mj.MjModel, d: mj.MjData, gi: int) -> tuple[np.ndarray, np.ndarray] | None:
    gt = int(m.geom_type[gi])
    c = np.asarray(d.geom_xpos[gi], dtype=np.float64)
    R = np.asarray(d.geom_xmat[gi], dtype=np.float64).reshape(3, 3)
    sz = np.asarray(m.geom_size[gi], dtype=np.float64)
    if gt == int(mj.mjtGeom.mjGEOM_PLANE):
        hx = float(sz[0]) if float(sz[0]) > 0.0 else 5.0
        hy = float(sz[1]) if float(sz[1]) > 0.0 else 5.0
        ext = np.array([hx, hy, 0.01], dtype=np.float64)
        return c - ext, c + ext
    if gt == int(mj.mjtGeom.mjGEOM_BOX):
        ext = np.abs(R) @ sz
        return c - ext, c + ext
    if gt in (int(mj.mjtGeom.mjGEOM_CYLINDER), int(mj.mjtGeom.mjGEOM_CAPSULE)):
        r = float(sz[0])
        h = float(sz[1]) + (r if gt == int(mj.mjtGeom.mjGEOM_CAPSULE) else 0.0)
        ext = np.abs(R) @ np.array([r, r, h], dtype=np.float64)
        return c - ext, c + ext
    if gt == int(mj.mjtGeom.mjGEOM_SPHERE):
        ext = np.full(3, float(sz[0]), dtype=np.float64)
        return c - ext, c + ext
    if gt == int(mj.mjtGeom.mjGEOM_ELLIPSOID):
        ext = np.sqrt(np.sum((R * sz[None, :]) ** 2, axis=1))
        return c - ext, c + ext
    if gt == int(mj.mjtGeom.mjGEOM_MESH):
        mid = int(m.geom_dataid[gi])
        if 0 <= mid < m.nmesh:
            va = int(m.mesh_vertadr[mid])
            vn = int(m.mesh_vertnum[mid])
            if vn > 0:
                pts = np.asarray(m.mesh_vert[va : va + vn], dtype=np.float64) @ R.T + c
                return pts.min(axis=0), pts.max(axis=0)
    rb = float(m.geom_rbound[gi])
    if rb > 0.0:
        ext = np.full(3, rb, dtype=np.float64)
        return c - ext, c + ext
    return None


def _aabb_xy_overlap_area(a_lo: np.ndarray, a_hi: np.ndarray, b_lo: np.ndarray, b_hi: np.ndarray, pad: float = 0.0) -> float:
    ox = min(float(a_hi[0]) + pad, float(b_hi[0]) + pad) - max(float(a_lo[0]) - pad, float(b_lo[0]) - pad)
    oy = min(float(a_hi[1]) + pad, float(b_hi[1]) + pad) - max(float(a_lo[1]) - pad, float(b_lo[1]) - pad)
    if ox <= 0.0 or oy <= 0.0:
        return 0.0
    return ox * oy


def _aabb_3d_intersects(a_lo: np.ndarray, a_hi: np.ndarray, b_lo: np.ndarray, b_hi: np.ndarray, min_pen: float = 0.01) -> bool:
    for ax in range(3):
        ov = min(float(a_hi[ax]), float(b_hi[ax])) - max(float(a_lo[ax]), float(b_lo[ax]))
        if ov <= min_pen:
            return False
    return True


def _table_prefix_key(name: str) -> str | None:
    """Group related worldbody table geoms (e.g. `adj_table_top`, `adj_table_leg_0`, `adj_table_apron_1` -> `adj_table`)."""
    nl = name.lower().strip()
    if not nl or _SHELL_NAME_RE.search(nl):
        return None
    m = re.match(
        r"^([a-z0-9_]*?(?:table|desk|bench|counter|worktable|sideboard)(?:[_\-]?\d+)?)"
        r"(?:_(?:top|tabletop|surface|slab|leg|apron|beam|frame|rail|trim|edge|brace|foot|footpad|bracket|shelf|panel).*|top)?$",
        nl,
    )
    if m:
        return m.group(1)
    return None


def analyze_scene_protection(
    m: mj.MjModel,
    d: mj.MjData,
    keyframe: str | None = None,
    *,
    run_contact_probe: bool = True,
) -> SceneProtection:
    """Build hard safety protection graph for robot, targets, containers, floor, and ALL supporting geometry."""
    children = _body_children_map(m)

    # 1. Robot bodies (purely kinematic)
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
    hinge_count = 0
    for ji in range(m.njnt):
        jt = int(m.jnt_type[ji])
        bi = int(m.jnt_bodyid[ji])
        if bi <= 0:
            continue
        if jt == int(mj.mjtJoint.mjJNT_FREE):
            free_roots.add(bi)
        elif jt in (int(mj.mjtJoint.mjJNT_HINGE), int(mj.mjtJoint.mjJNT_SLIDE), int(mj.mjtJoint.mjJNT_BALL)):
            if jt == int(mj.mjtJoint.mjJNT_HINGE):
                hinge_count += 1
            if ji in actuated_jnts or not actuated_jnts:
                articulated_roots.add(bi)
                par = int(m.body_parentid[bi])
                if par > 0:
                    mount_ancestors.add(par)

    robot_body_ids: set[int] = set(mount_ancestors)
    for rb in articulated_roots:
        robot_body_ids.update(_body_subtree(children, rb))
    for fb in list(free_roots):
        sub = _body_subtree(children, fb)
        if sub & articulated_roots:
            robot_body_ids.update(sub)

    # 2. Free object bodies (non-robot free-joint subtrees)
    free_body_ids: set[int] = set()
    for fb in free_roots:
        if fb not in robot_body_ids:
            free_body_ids.update(_body_subtree(children, fb))

    # 3. Flex / deformable bodies
    flex_body_ids: set[int] = set()
    if hasattr(m, "nflex") and int(m.nflex) > 0 and hasattr(m, "flex_vertbodyid"):
        for bi_raw in np.asarray(m.flex_vertbodyid).tolist():
            if int(bi_raw) > 0:
                flex_body_ids.add(int(bi_raw))

    # 4. Geom and body AABBs
    geom_aabbs: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    body_aabbs: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    for gi in range(m.ngeom):
        aabb = _compute_geom_aabb(m, d, gi)
        if aabb is None:
            continue
        geom_aabbs[gi] = aabb
        bi = int(m.geom_bodyid[gi])
        if bi > 0:
            if bi not in body_aabbs:
                body_aabbs[bi] = (aabb[0].copy(), aabb[1].copy())
            else:
                body_aabbs[bi] = (np.minimum(body_aabbs[bi][0], aabb[0]), np.maximum(body_aabbs[bi][1], aabb[1]))

    # 5. Floor geoms
    floor_geom_ids: set[int] = set()
    for gi in range(m.ngeom):
        gn = (mj.mj_id2name(m, mj.mjtObj.mjOBJ_GEOM, gi) or "").lower()
        gt = int(m.geom_type[gi])
        if gt == int(mj.mjtGeom.mjGEOM_PLANE):
            floor_geom_ids.add(gi)
            continue
        if _FLOOR_NAME_RE.search(gn):
            aabb = geom_aabbs.get(gi)
            if aabb is None or float(aabb[1][2]) <= 0.08:
                floor_geom_ids.add(gi)

    # 6. Container bodies (multi-geom receptacles or container-named static/free bodies)
    container_body_ids: set[int] = set()
    for bi in range(1, m.nbody):
        if bi in robot_body_ids:
            continue
        bn = (mj.mj_id2name(m, mj.mjtObj.mjOBJ_BODY, bi) or "").lower()
        if _CONTAINER_NAME_RE.search(bn):
            container_body_ids.add(bi)

    # 7. Supporting bodies & supporting geoms (BOTH contact-based AND geometric vertical support!)
    supporting_body_ids: set[int] = set()
    supporting_geom_ids: set[int] = set()
    supported_entities = robot_body_ids | free_body_ids | flex_body_ids | container_body_ids

    # 7a. Contact-based support at current pose + short 0.1s gravity settle probe
    if run_contact_probe:
        d_probe = mj.MjData(m)
        _reset_to_keyframe(m, d_probe, keyframe)
        u_hold = d_probe.ctrl.copy() if m.nu > 0 else None
        n_probe = max(1, min(50, int(round(0.10 / max(float(m.opt.timestep), 1e-4)))))
        for step_i in range(n_probe + 1):
            for ci in range(d_probe.ncon):
                c = d_probe.contact[ci]
                g1 = int(c.geom1)
                g2 = int(c.geom2)
                if g1 < 0 or g2 < 0:
                    continue
                b1 = int(m.geom_bodyid[g1])
                b2 = int(m.geom_bodyid[g2])
                cz = float(c.pos[2])
                if b1 in supported_entities and b2 not in supported_entities:
                    ea = body_aabbs.get(b1)
                    if ea is None or cz <= float(ea[0][2]) + 0.06:
                        supporting_geom_ids.add(g2)
                        if b2 > 0:
                            supporting_body_ids.add(b2)
                elif b2 in supported_entities and b1 not in supported_entities:
                    ea = body_aabbs.get(b2)
                    if ea is None or cz <= float(ea[0][2]) + 0.06:
                        supporting_geom_ids.add(g1)
                        if b1 > 0:
                            supporting_body_ids.add(b1)
            if step_i < n_probe:
                if u_hold is not None:
                    d_probe.ctrl[:] = u_hold
                mj.mj_step(m, d_probe)

    # 7b. Geometric vertical-support check (requires entity COM inside slab XY or >=25% footprint overlap)
    for ent_bi in supported_entities:
        eaabb = body_aabbs.get(ent_bi)
        if eaabb is None:
            continue
        e_lo, e_hi = eaabb
        e_cx = 0.5 * (float(e_lo[0]) + float(e_hi[0]))
        e_cy = 0.5 * (float(e_lo[1]) + float(e_hi[1]))
        e_area = max(1e-6, (float(e_hi[0]) - float(e_lo[0])) * (float(e_hi[1]) - float(e_lo[1])))
        for gi, (g_lo, g_hi) in geom_aabbs.items():
            gbi = int(m.geom_bodyid[gi])
            if gbi in supported_entities:
                continue
            # Ignore purely visual non-colliding room shell geoms
            if int(m.geom_contype[gi]) == 0 and int(m.geom_conaffinity[gi]) == 0:
                continue
            z_top = float(g_hi[2])
            # Static geom's top surface directly supports ent_bi's bottom
            if (float(e_lo[2]) - 0.055 <= z_top <= float(e_lo[2]) + 0.045) and (float(e_hi[2]) > z_top + 0.005):
                com_inside = (
                    (float(g_lo[0]) - 0.015 <= e_cx <= float(g_hi[0]) + 0.015)
                    and (float(g_lo[1]) - 0.015 <= e_cy <= float(g_hi[1]) + 0.015)
                )
                ov_area = _aabb_xy_overlap_area(e_lo, e_hi, g_lo, g_hi, pad=0.01)
                if com_inside or (ov_area / e_area >= 0.25):
                    supporting_geom_ids.add(gi)
                    if gbi > 0:
                        supporting_body_ids.add(gbi)

    # Expand supporting protection to ancestor/descendant bodies of any supporting body,
    # and to any worldbody frame geoms sharing a supporting table's prefix or directly beneath it.
    for sb in list(supporting_body_ids):
        supporting_body_ids.update(_body_subtree(children, sb))
        cur = int(m.body_parentid[sb])
        while cur > 0:
            supporting_body_ids.add(cur)
            cur = int(m.body_parentid[cur])

    sup_prefixes: set[str] = set()
    sup_table_aabbs: list[tuple[np.ndarray, np.ndarray]] = []
    for gi in list(supporting_geom_ids):
        if int(m.geom_bodyid[gi]) == 0:
            gn = mj.mj_id2name(m, mj.mjtObj.mjOBJ_GEOM, gi) or ""
            pk = _table_prefix_key(gn)
            if pk:
                sup_prefixes.add(pk)
            if gi in geom_aabbs and gi not in floor_geom_ids:
                g_lo, g_hi = geom_aabbs[gi]
                if float(g_hi[2]) >= 0.25:
                    sup_table_aabbs.append((g_lo, g_hi))

    for gi in range(m.ngeom):
        if int(m.geom_bodyid[gi]) != 0 or gi in supporting_geom_ids or gi in floor_geom_ids:
            continue
        gn = mj.mj_id2name(m, mj.mjtObj.mjOBJ_GEOM, gi) or ""
        pk = _table_prefix_key(gn)
        if pk and pk in sup_prefixes:
            supporting_geom_ids.add(gi)
            continue
        # Legs/aprons sitting strictly underneath a supporting tabletop
        if gi in geom_aabbs and sup_table_aabbs:
            g_lo, g_hi = geom_aabbs[gi]
            for s_lo, s_hi in sup_table_aabbs:
                if float(g_hi[2]) <= float(s_lo[2]) + 0.04 and _aabb_xy_overlap_area(g_lo, g_hi, s_lo, s_hi, pad=0.02) > 0.0:
                    # Only attach legs/aprons that sit inside the supporting table's footprint (not an adjacent slanted table)
                    gx_area = max(1e-6, (float(g_hi[0]) - float(g_lo[0])) * (float(g_hi[1]) - float(g_lo[1])))
                    ov = _aabb_xy_overlap_area(g_lo, g_hi, s_lo, s_hi, pad=0.02)
                    if ov / gx_area >= 0.70:
                        supporting_geom_ids.add(gi)
                        break

    # Also protect static bodies forming the legs/apron/base assembly directly underneath a supporting tabletop
    # (e.g. `table_main_group` under `tabletop` — aligned within 8 deg, reaching down toward the floor,
    # centered under the supporting tabletop, NOT tilted!)
    for bi in range(1, m.nbody):
        if bi in supporting_body_ids or bi in supported_entities:
            continue
        ba = body_aabbs.get(bi)
        if ba is None or not sup_table_aabbs:
            continue
        b_lo, b_hi = ba
        b_area = max(1e-6, (float(b_hi[0]) - float(b_lo[0])) * (float(b_hi[1]) - float(b_lo[1])))
        b_cx = 0.5 * (float(b_lo[0]) + float(b_hi[0]))
        b_cy = 0.5 * (float(b_lo[1]) + float(b_hi[1]))
        # Check whether the body itself is significantly tilted (tilted bodies are NOT valid primary table legs)
        R_b = np.asarray(d.xmat[bi], dtype=np.float64).reshape(3, 3)
        b_tilt_deg = math.degrees(math.acos(abs(float(np.clip(R_b[2, 2], -1.0, 1.0)))))
        if b_tilt_deg > 4.0:
            continue
        for s_lo, s_hi in sup_table_aabbs:
            s_area = max(1e-6, (float(s_hi[0]) - float(s_lo[0])) * (float(s_hi[1]) - float(s_lo[1])))
            s_cx = 0.5 * (float(s_lo[0]) + float(s_hi[0]))
            s_cy = 0.5 * (float(s_lo[1]) + float(s_hi[1]))
            if float(b_hi[2]) <= float(s_hi[2]) + 0.06:
                ov = _aabb_xy_overlap_area(b_lo, b_hi, s_lo, s_hi, pad=0.05)
                center_dist = math.hypot(b_cx - s_cx, b_cy - s_cy)
                reaches_floor = float(b_lo[2]) <= 0.18
                if (ov / b_area >= 0.65) or (reaches_floor and center_dist <= 0.25 and ov / min(b_area, s_area) >= 0.50):
                    supporting_body_ids.add(bi)
                    break

    protected_body_ids = {0} | robot_body_ids | free_body_ids | flex_body_ids | container_body_ids | supporting_body_ids
    protected_geom_ids = set(floor_geom_ids) | set(supporting_geom_ids)
    for gi in range(m.ngeom):
        if int(m.geom_bodyid[gi]) in protected_body_ids and int(m.geom_bodyid[gi]) != 0:
            protected_geom_ids.add(gi)

    protected_body_names = {
        (mj.mj_id2name(m, mj.mjtObj.mjOBJ_BODY, bi) or "")
        for bi in protected_body_ids
        if bi > 0
    } - {""}
    protected_geom_names = {
        (mj.mj_id2name(m, mj.mjtObj.mjOBJ_GEOM, gi) or "")
        for gi in protected_geom_ids
    } - {""}

    # Discover humanoid torso & robot hands/end-effectors
    torso_body_id = -1
    has_pelvis = False
    for bi in sorted(robot_body_ids):
        bn = (mj.mj_id2name(m, mj.mjtObj.mjOBJ_BODY, bi) or "").lower()
        if bn == "pelvis" or bn.endswith("pelvis"):
            has_pelvis = True
        if torso_body_id < 0 and (bn == "torso_link" or bn.endswith("torso_link") or bn == "torso"):
            torso_body_id = bi
    is_humanoid = bool(has_pelvis and torso_body_id > 0 and hinge_count >= 12)

    hand_body_ids: list[int] = []
    for sfx_group in (
        ("wrist_yaw_link",),
        ("wrist_pitch_link",),
        ("wrist_roll_link",),
        ("palm_link", "palm"),
        ("_hand", "hand", "hand_link", "arm_hand"),
        ("gripper_base", "gripper_base_link", "gripper"),
        ("link7", "link6", "ee_link", "tool0"),
    ):
        found: list[int] = []
        for bi in sorted(robot_body_ids):
            bn = (mj.mj_id2name(m, mj.mjtObj.mjOBJ_BODY, bi) or "").lower()
            if any(k in bn for k in ("finger", "thumb", "index", "middle", "ring", "pinky", "ankle", "foot", "cam")):
                continue
            if any(bn == s or bn.endswith(s) for s in sfx_group):
                found.append(bi)
        if found:
            hand_body_ids = found
            break
    if not hand_body_ids and robot_body_ids:
        leaves = [bi for bi in sorted(robot_body_ids) if not (set(children.get(bi, ())) & robot_body_ids)]
        hand_body_ids = leaves[:2]

    return SceneProtection(
        robot_body_ids=robot_body_ids,
        free_body_ids=free_body_ids,
        flex_body_ids=flex_body_ids,
        container_body_ids=container_body_ids,
        supporting_body_ids=supporting_body_ids,
        supporting_geom_ids=supporting_geom_ids,
        floor_geom_ids=floor_geom_ids,
        protected_body_ids=protected_body_ids,
        protected_geom_ids=protected_geom_ids,
        protected_body_names=protected_body_names,
        protected_geom_names=protected_geom_names,
        hand_body_ids=hand_body_ids,
        torso_body_id=torso_body_id,
        is_humanoid=is_humanoid,
        geom_aabbs=geom_aabbs,
        body_aabbs=body_aabbs,
    )


def _geom_tilt_and_yaw_deg(m: mj.MjModel, d: mj.MjData, gi: int) -> tuple[float, float]:
    """Return `(tilt_from_vertical_deg, yaw_deg)` of a horizontal slab geom."""
    R = np.asarray(d.geom_xmat[gi], dtype=np.float64).reshape(3, 3)
    gt = int(m.geom_type[gi])
    sz = np.asarray(m.geom_size[gi], dtype=np.float64)
    # Pick the thinnest axis for a box slab as its normal; default to local +Z
    if gt == int(mj.mjtGeom.mjGEOM_BOX):
        thin_ax = int(np.argmin(sz))
        normal = R[:, thin_ax]
        long_ax = int(np.argmax(sz))
        horiz_axis = R[:, long_ax]
    else:
        normal = R[:, 2]
        horiz_axis = R[:, 0]
    nz = abs(float(np.clip(normal[2], -1.0, 1.0)))
    tilt_deg = math.degrees(math.acos(nz))
    yaw_deg = math.degrees(math.atan2(float(horiz_axis[1]), float(horiz_axis[0])))
    return float(tilt_deg), float(yaw_deg)


def _yaw_misalignment_mod90_deg(yaw_a: float, yaw_b: float) -> float:
    diff = abs((yaw_a - yaw_b + 180.0) % 360.0 - 180.0)
    diff = diff % 90.0
    return float(min(diff, 90.0 - diff))


def detect_phantom_furniture(
    m: mj.MjModel,
    d: mj.MjData,
    protection: SceneProtection,
) -> list[dict[str, Any]]:
    """Detect clearly duplicate, slanted, or intersecting NON-supporting extra tables/furniture.

    NEVER flags any protected body/geom (robot, targets, containers, floor, or supporting surface).
    """
    # 1. Collect primary supporting tabletop slabs
    primary_slabs: list[dict[str, Any]] = []
    for gi in range(m.ngeom):
        if gi in protection.floor_geom_ids:
            continue
        if gi not in protection.supporting_geom_ids and int(m.geom_bodyid[gi]) not in protection.supporting_body_ids:
            continue
        aabb = protection.geom_aabbs.get(gi)
        if aabb is None:
            continue
        lo, hi = aabb
        dx, dy, dz = float(hi[0] - lo[0]), float(hi[1] - lo[1]), float(hi[2] - lo[2])
        if max(dx, dy) >= 0.30 and min(dx, dy) >= 0.18 and 0.30 <= float(hi[2]) <= 1.25 and dz <= 0.35:
            tilt, yaw = _geom_tilt_and_yaw_deg(m, d, gi)
            primary_slabs.append({
                "geom_id": gi,
                "name": mj.mj_id2name(m, mj.mjtObj.mjOBJ_GEOM, gi) or f"g{gi}",
                "lo": lo,
                "hi": hi,
                "tilt_deg": tilt,
                "yaw_deg": yaw,
            })

    # Compute robot standing column AABB (if robot exists)
    robot_lo = np.full(3, np.inf, dtype=np.float64)
    robot_hi = np.full(3, -np.inf, dtype=np.float64)
    for bi in protection.robot_body_ids:
        ba = protection.body_aabbs.get(bi)
        if ba is not None:
            robot_lo = np.minimum(robot_lo, ba[0])
            robot_hi = np.maximum(robot_hi, ba[1])
    has_robot_aabb = bool(np.all(np.isfinite(robot_lo)))

    candidates: list[dict[str, Any]] = []

    def _evaluate_candidate(
        cand_id: str,
        kind: str,
        target_names: list[str],
        geom_ids: list[int],
    ) -> None:
        if not geom_ids or not target_names:
            return
        # Identify slab-like geoms inside this candidate
        c_lo = np.full(3, np.inf, dtype=np.float64)
        c_hi = np.full(3, -np.inf, dtype=np.float64)
        slab_gids: list[int] = []
        for gi in geom_ids:
            aabb = protection.geom_aabbs.get(gi)
            if aabb is None:
                continue
            lo, hi = aabb
            c_lo = np.minimum(c_lo, lo)
            c_hi = np.maximum(c_hi, hi)
            dx, dy, dz = float(hi[0] - lo[0]), float(hi[1] - lo[1]), float(hi[2] - lo[2])
            tilt_g, _ = _geom_tilt_and_yaw_deg(m, d, gi)
            gt_g = int(m.geom_type[gi])
            if gt_g == int(mj.mjtGeom.mjGEOM_BOX):
                sz_sorted = sorted(float(v) * 2.0 for v in m.geom_size[gi])
                slab_thick, slab_w, slab_l = sz_sorted[0], sz_sorted[1], sz_sorted[2]
            else:
                slab_thick, slab_w, slab_l = dz, min(dx, dy), max(dx, dy)
            # Only horizontal-ish table-sized slabs (exclude vertical panels/walls/cables & small tabletop props)
            if (
                slab_l >= 0.42
                and slab_w >= 0.24
                and slab_thick <= 0.22
                and 0.40 <= float(hi[2]) <= 1.30
                and tilt_g < 45.0
            ):
                slab_gids.append(gi)
        if not np.all(np.isfinite(c_lo)) or not slab_gids:
            return

        # Pick largest slab geom in candidate for tilt/yaw measurement
        best_slab = max(
            slab_gids,
            key=lambda g: (
                (float(protection.geom_aabbs[g][1][0] - protection.geom_aabbs[g][0][0]))
                * (float(protection.geom_aabbs[g][1][1] - protection.geom_aabbs[g][0][1]))
            ),
        )
        s_lo, s_hi = protection.geom_aabbs[best_slab]
        s_area = max(1e-6, float((s_hi[0] - s_lo[0]) * (s_hi[1] - s_lo[1])))
        tilt_deg, yaw_deg = _geom_tilt_and_yaw_deg(m, d, best_slab)

        reasons: list[str] = []
        intersects_primary = False
        max_xy_overlap_frac = 0.0
        min_yaw_diff = 0.0
        min_xy_dist = float("inf")

        if 3.5 < tilt_deg < 45.0:
            reasons.append(f"slanted_tabletop_tilt({tilt_deg:.1f}deg)")

        for ps in primary_slabs:
            p_lo, p_hi = ps["lo"], ps["hi"]
            if _aabb_3d_intersects(c_lo, c_hi, p_lo, p_hi, min_pen=0.01):
                intersects_primary = True
                reasons.append(f"intersects_primary_table({ps['name']})")
            dz_top = abs(float(s_hi[2]) - float(p_hi[2]))
            ov_xy = _aabb_xy_overlap_area(s_lo, s_hi, p_lo, p_hi, pad=0.0)
            ov_frac = ov_xy / s_area
            if ov_frac > max_xy_overlap_frac:
                max_xy_overlap_frac = ov_frac
            if dz_top <= 0.25 and ov_frac >= 0.20:
                reasons.append(f"duplicate_overlapping_table({ov_frac:.2f}xy_overlap)")

            # Distance in XY between slabs
            dx_gap = max(0.0, float(p_lo[0] - s_hi[0]), float(s_lo[0] - p_hi[0]))
            dy_gap = max(0.0, float(p_lo[1] - s_hi[1]), float(s_lo[1] - p_hi[1]))
            xy_dist = math.hypot(dx_gap, dy_gap)
            if xy_dist < min_xy_dist:
                min_xy_dist = xy_dist
                min_yaw_diff = _yaw_misalignment_mod90_deg(yaw_deg, ps["yaw_deg"])
            if dz_top <= 0.20 and xy_dist <= 0.45:
                ydiff = _yaw_misalignment_mod90_deg(yaw_deg, ps["yaw_deg"])
                if ydiff >= 10.0:
                    reasons.append(f"slanted_adjacent_table(yaw_diff={ydiff:.1f}deg,gap={xy_dist:.2f}m)")

        if has_robot_aabb and _aabb_3d_intersects(c_lo, c_hi, robot_lo, robot_hi, min_pen=0.015):
            intersects_primary = True
            reasons.append("intersects_robot_footprint")

        if reasons:
            # Deduplicate reasons preserving order
            uniq_reasons = list(dict.fromkeys(reasons))
            candidates.append({
                "candidate_id": cand_id,
                "kind": kind,
                "target_names": target_names,
                "reasons": uniq_reasons,
                "tilt_deg": round(tilt_deg, 2),
                "yaw_diff_deg": round(min_yaw_diff, 2),
                "xy_overlap_frac": round(max_xy_overlap_frac, 3),
                "intersects_primary": intersects_primary,
                "supports_any_free_obj": False,
                "protected": False,
            })

    # A) Unprotected static <body> elements under worldbody
    for bi in range(1, m.nbody):
        if bi in protection.protected_body_ids:
            continue
        if int(m.body_parentid[bi]) != 0:
            continue
        bname = mj.mj_id2name(m, mj.mjtObj.mjOBJ_BODY, bi) or ""
        if not bname or _SHELL_NAME_RE.search(bname) or _NON_TABLE_PROP_RE.search(bname):
            continue
        # Ensure NO descendant body is protected
        sub = _body_subtree(_body_children_map(m), bi)
        if sub & protection.protected_body_ids:
            continue
        sub_geoms = [gi for gi in range(m.ngeom) if int(m.geom_bodyid[gi]) in sub]
        if any(gi in protection.protected_geom_ids for gi in sub_geoms):
            continue
        _evaluate_candidate(bname, "body", [bname], sub_geoms)

    # B) Unprotected worldbody <geom> table groups (e.g. R5_03 `adj_table_top` + `adj_table_leg_*` + `adj_table_apron_*`)
    wb_groups: dict[str, list[tuple[int, str]]] = {}
    for gi in range(m.ngeom):
        if int(m.geom_bodyid[gi]) != 0:
            continue
        if gi in protection.protected_geom_ids or gi in protection.floor_geom_ids:
            continue
        gn = mj.mj_id2name(m, mj.mjtObj.mjOBJ_GEOM, gi) or ""
        if not gn or _SHELL_NAME_RE.search(gn) or _NON_TABLE_PROP_RE.search(gn):
            continue
        pk = _table_prefix_key(gn)
        if pk is not None:
            wb_groups.setdefault(pk, []).append((gi, gn))
        else:
            # Standalone unnamed-prefix large tilted slab on worldbody
            aabb = protection.geom_aabbs.get(gi)
            if aabb is not None:
                lo, hi = aabb
                if max(float(hi[0] - lo[0]), float(hi[1] - lo[1])) >= 0.30 and 0.30 <= float(hi[2]) <= 1.25:
                    wb_groups.setdefault(f"__geom_{gn}", []).append((gi, gn))

    for grp_key, items in wb_groups.items():
        gids = [it[0] for it in items]
        gnames = [it[1] for it in items]
        _evaluate_candidate(grp_key, "worldbody_geom_group", gnames, gids)

    return candidates


# ============================================================================
# Photometric, Visibility & Multi-View Diagnostics
# ============================================================================

def _select_main_cam(m: mj.MjModel) -> str | None:
    names = [mj.mj_id2name(m, mj.mjtObj.mjOBJ_CAMERA, i) for i in range(m.ncam)]
    if "main_cam" in names:
        return "main_cam"
    for nm in names:
        if nm:
            return nm
    return None


def _select_overview_cam(m: mj.MjModel, main_cam: str | None) -> str | None:
    names = [mj.mj_id2name(m, mj.mjtObj.mjOBJ_CAMERA, i) for i in range(m.ncam)]
    for cand in _OVERVIEW_CAM_NAMES:
        if cand in names and cand != main_cam:
            return cand
    return None


def _select_ego_cam(m: mj.MjModel, protection: SceneProtection) -> str | None:
    names = [mj.mj_id2name(m, mj.mjtObj.mjOBJ_CAMERA, i) for i in range(m.ncam)]
    preferred = _EGO_HEAD_CAM_NAMES if protection.is_humanoid else _EGO_WRIST_CAM_NAMES
    for cand in preferred:
        if cand in names:
            return cand
    for cand in (*_EGO_HEAD_CAM_NAMES, *_EGO_WRIST_CAM_NAMES):
        if cand in names:
            return cand
    # Any camera mounted on a robot body
    for ci in range(m.ncam):
        bid = int(m.cam_bodyid[ci])
        if bid > 0 and bid in protection.robot_body_ids:
            nm = mj.mj_id2name(m, mj.mjtObj.mjOBJ_CAMERA, ci)
            if nm and nm != "main_cam":
                return nm
    return None


def _compute_workspace_focus_point(m: mj.MjModel, d: mj.MjData, protection: SceneProtection) -> np.ndarray:
    """Compute a 3D focus point weighting robot hands + tabletop target objects (generic, zero hardcoding)."""
    hand_pts = [np.asarray(d.xpos[bi], dtype=np.float64) for bi in protection.hand_body_ids if 0 < bi < m.nbody]
    target_pts: list[np.ndarray] = []
    for bi in sorted(protection.free_body_ids):
        if 0 < bi < m.nbody:
            p = np.asarray(d.xipos[bi] if float(m.body_mass[bi]) > 1e-12 else d.xpos[bi], dtype=np.float64)
            if np.all(np.isfinite(p)):
                target_pts.append(p)
    # Limit to nearby tabletop objects (within 1.1m of hands if hands exist) so far floor clutter doesn't skew gaze
    if hand_pts and target_pts:
        h_mean = np.mean(hand_pts, axis=0)
        near_targets = [p for p in target_pts if float(np.linalg.norm(p[:2] - h_mean[:2])) <= 1.10]
        if near_targets:
            target_pts = near_targets
    if hand_pts and target_pts:
        return 0.45 * np.mean(hand_pts, axis=0) + 0.55 * np.mean(target_pts, axis=0)
    if target_pts:
        return np.mean(target_pts, axis=0)
    if hand_pts:
        return np.mean(hand_pts, axis=0)
    # Fallback: supporting tabletop center
    sup_centers = []
    for gi in protection.supporting_geom_ids:
        if gi in protection.geom_aabbs and gi not in protection.floor_geom_ids:
            lo, hi = protection.geom_aabbs[gi]
            sup_centers.append(0.5 * (lo + hi))
    if sup_centers:
        return np.mean(sup_centers, axis=0)
    return np.array([0.0, 0.0, 0.75], dtype=np.float64)


def _compute_nominal_ego_mount_world(
    m: mj.MjModel,
    d: mj.MjData,
    protection: SceneProtection,
) -> tuple[int, np.ndarray, np.ndarray, float]:
    """Compute `(parent_body_id, local_pos, world_eye_pos, nominal_fovy_deg)` for ego camera outside robot mesh."""
    if protection.is_humanoid and protection.torso_body_id > 0:
        tid = protection.torso_body_id
        R_t = np.asarray(d.xmat[tid], dtype=np.float64).reshape(3, 3)
        p_t = np.asarray(d.xpos[tid], dtype=np.float64)
        # Inspect torso/head geoms in torso local frame to place head_cam cleanly outside forehead
        max_x = 0.11
        max_z = 0.44
        for gi in range(m.ngeom):
            if int(m.geom_bodyid[gi]) != tid:
                continue
            gp = np.asarray(m.geom_pos[gi], dtype=np.float64)
            rb = float(m.geom_rbound[gi])
            if float(gp[2]) >= 0.25:
                max_z = max(max_z, float(gp[2]) + 0.07)
                max_x = max(max_x, float(gp[0]) + min(rb, 0.14) + 0.015)
        loc_pos = np.array([float(np.clip(max_x, 0.13, 0.20)), 0.0, float(np.clip(max_z, 0.42, 0.50))], dtype=np.float64)
        world_eye = p_t + R_t @ loc_pos
        return tid, loc_pos, world_eye, 78.0

    # Single-arm / tabletop robot: mount on distal hand/wrist body with raycast-verified zero self-occlusion
    if protection.hand_body_ids:
        hid = protection.hand_body_ids[0]
        R_h = np.asarray(d.xmat[hid], dtype=np.float64).reshape(3, 3)
        p_h = np.asarray(d.xpos[hid], dtype=np.float64)
        focus = _compute_workspace_focus_point(m, d, protection)
        to_focus = _unit(focus - p_h, fallback=np.array([0.0, 0.0, -1.0]))
        horiz_to_f = _unit(np.array([to_focus[0], to_focus[1], 0.0], dtype=np.float64), fallback=np.array([0.0, 1.0, 0.0]))
        side_dir = _unit(np.cross(horiz_to_f, _WORLD_UP), fallback=np.array([1.0, 0.0, 0.0]))

        # Candidate offsets strictly on the forward/lower/side face of the gripper (never behind wrist flange!)
        cand_offsets = [
            0.13 * horiz_to_f - 0.05 * _WORLD_UP,
            0.11 * horiz_to_f - 0.08 * _WORLD_UP,
            0.14 * to_focus + 0.06 * side_dir,
            0.14 * to_focus - 0.06 * side_dir,
            0.15 * horiz_to_f + 0.08 * side_dir - 0.04 * _WORLD_UP,
            0.15 * horiz_to_f - 0.08 * side_dir - 0.04 * _WORLD_UP,
        ]
        geomgroup = np.array([1, 1, 1, 0, 0, 0], dtype=np.uint8)
        best_eye = p_h + cand_offsets[0]
        best_clear = -1
        for off in cand_offsets:
            eye_c = p_h + off
            v_c = focus - eye_c
            dist_f = float(np.linalg.norm(v_c))
            if dist_f < 0.10:
                continue
            fwd_c = v_c / dist_f
            r_c, u_c = _world_dir_to_zero_roll_axes(fwd_c)
            # Cast 5 rays (center + 4 cone directions) and count how many avoid hitting any robot geom close to eye
            clear_rays = 0
            for dx_r, dy_r in ((0.0, 0.0), (0.20, 0.0), (-0.20, 0.0), (0.0, 0.20), (0.0, -0.20)):
                rdir = _unit(fwd_c + dx_r * r_c + dy_r * u_c)
                gid_out = np.array([-1], dtype=np.int32)
                t_hit = float(mj.mj_ray(m, d, eye_c, rdir, geomgroup, 1, -1, gid_out))
                hit_g = int(gid_out[0])
                hit_robot_close = (
                    t_hit >= 0.0
                    and t_hit < dist_f * 0.85
                    and hit_g >= 0
                    and int(m.geom_bodyid[hit_g]) in protection.robot_body_ids
                )
                if not hit_robot_close:
                    clear_rays += 1
            if clear_rays > best_clear:
                best_clear = clear_rays
                best_eye = eye_c
                if clear_rays == 5:
                    break
        loc_pos = R_h.T @ (best_eye - p_h)
        return hid, loc_pos, best_eye, 72.0

    # Fallback: worldbody above workspace
    focus = _compute_workspace_focus_point(m, d, protection)
    world_eye = focus + np.array([0.0, -0.45, 0.55], dtype=np.float64)
    return 0, world_eye.copy(), world_eye, 72.0


def _project_points_in_camera(
    pts_w: list[np.ndarray],
    cam_pos: np.ndarray,
    cam_xmat: np.ndarray,
    fovy_deg: float,
    width: int,
    height: int,
    margin_ndc: float = 0.92,
) -> float:
    """Fraction of 3D world points projecting strictly inside camera FOV (with NDC margin)."""
    if not pts_w:
        return 1.0
    R = np.asarray(cam_xmat, dtype=np.float64).reshape(3, 3)
    right = R[:, 0]
    up = R[:, 1]
    fwd = -R[:, 2]
    tan_y = math.tan(math.radians(max(5.0, min(160.0, float(fovy_deg))) * 0.5))
    aspect = float(width) / max(float(height), 1.0)
    tan_x = tan_y * aspect
    inside = 0
    for pt in pts_w:
        rel = np.asarray(pt, dtype=np.float64) - cam_pos
        z = float(np.dot(rel, fwd))
        if z <= 0.05:
            continue
        nx = float(np.dot(rel, right)) / (z * tan_x)
        ny = float(np.dot(rel, up)) / (z * tan_y)
        if abs(nx) <= margin_ndc and abs(ny) <= margin_ndc:
            inside += 1
    return float(inside) / float(len(pts_w))


def _compute_official_photometric(real_bgr: np.ndarray, sim_bgr: np.ndarray) -> dict[str, float]:
    """Compute official 256x192 CIE Lab delta_e, SSIM, Edge F1, histogram diff, exposure & WB ratio."""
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
    prec = float(np.mean(dist_r[edge_s] <= 3.0)) if edge_s.any() else 0.0
    rec = float(np.mean(dist_s[edge_r] <= 3.0)) if edge_r.any() else 0.0
    edge_f1 = 2.0 * prec * rec / max(prec + rec, 1e-10)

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

    # Normalized Lab histogram L1 distance in [0, 1]
    hist_diffs = []
    for ch, rng in ((0, (0.0, 100.0)), (1, (-128.0, 128.0)), (2, (-128.0, 128.0))):
        hr, _ = np.histogram(lab_r[:, :, ch], bins=32, range=rng, density=False)
        hs, _ = np.histogram(lab_s[:, :, ch], bins=32, range=rng, density=False)
        hr_n = hr.astype(np.float64) / max(float(hr.sum()), 1.0)
        hs_n = hs.astype(np.float64) / max(float(hs.sum()), 1.0)
        hist_diffs.append(0.5 * float(np.abs(hr_n - hs_n).sum()))
    color_hist_diff = float(np.mean(hist_diffs))

    # Brightness, overexposure & neutral white-balance ratio
    luma_r = float(lab_r[:, :, 0].mean())
    luma_s = float(lab_s[:, :, 0].mean())
    rgb_r = cv2.cvtColor(a, cv2.COLOR_BGR2RGB).astype(np.float64) / 255.0
    rgb_s = cv2.cvtColor(b, cv2.COLOR_BGR2RGB).astype(np.float64) / 255.0
    sim_min = b.min(axis=2)
    overexp_pct = float((sim_min >= 250).mean() * 100.0)
    dark_pct = float((b.max(axis=2) <= 10).mean() * 100.0)

    # Neutral midtone WB ratio (REAL / SIM) normalized to mean=1.0
    chroma_r = np.hypot(lab_r[:, :, 1], lab_r[:, :, 2])
    chroma_s = np.hypot(lab_s[:, :, 1], lab_s[:, :, 2])
    mid_r = (lab_r[:, :, 0] >= 20.0) & (lab_r[:, :, 0] <= 92.0) & (chroma_r <= 22.0)
    mid_s = (lab_s[:, :, 0] >= 20.0) & (lab_s[:, :, 0] <= 92.0) & (chroma_s <= 22.0)
    med_r = np.median(rgb_r[mid_r], axis=0) if int(mid_r.sum()) >= 30 else np.median(rgb_r.reshape(-1, 3), axis=0)
    med_s = np.median(rgb_s[mid_s], axis=0) if int(mid_s.sum()) >= 30 else np.median(rgb_s.reshape(-1, 3), axis=0)
    ratio = np.divide(med_r + 0.04, med_s + 0.04)
    ratio /= max(float(ratio.mean()), 1e-6)
    ratio = np.clip(ratio, 0.85, 1.15)

    return {
        "ssim": round(ssim, 4),
        "edge_f1": round(edge_f1, 4),
        "delta_e": round(delta_e, 3),
        "lum_diff": round(lum_diff, 3),
        "da_diff": round(da_diff, 3),
        "db_diff": round(db_diff, 3),
        "color_hist_diff": round(color_hist_diff, 4),
        "brightness_real_L": round(luma_r, 3),
        "brightness_sim_L": round(luma_s, 3),
        "exposure_ratio": round(luma_r / max(luma_s, 1.0), 4),
        "overexposed_pct": round(overexp_pct, 3),
        "dark_pct": round(dark_pct, 3),
        "wb_ratio_rgb": [round(float(x), 4) for x in ratio],
    }


def _render_view_with_seg(
    m: mj.MjModel,
    d: mj.MjData,
    width: int,
    height: int,
    *,
    camera_name: str | None = None,
    free_cam: mj.MjvCamera | None = None,
    renderer: mj.Renderer | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Render `(bgr_uint8, seg_int32)` from a named camera or `MjvCamera` (reusing `renderer` when given)."""
    cam_arg = camera_name if camera_name is not None else free_cam

    def _grab(ren: mj.Renderer) -> tuple[np.ndarray, np.ndarray]:
        if cam_arg is not None:
            ren.update_scene(d, camera=cam_arg)
        else:
            ren.update_scene(d)
        rgb = ren.render().copy()
        ren.enable_segmentation_rendering()
        if cam_arg is not None:
            ren.update_scene(d, camera=cam_arg)
        else:
            ren.update_scene(d)
        seg = ren.render().copy()
        ren.disable_segmentation_rendering()
        return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), seg

    if renderer is not None:
        return _grab(renderer)
    _ensure_offscreen(m, width, height)
    with mj.Renderer(m, height=height, width=width) as ren:
        return _grab(ren)


def _make_mjv_camera_lookat(eye: np.ndarray, target: np.ndarray) -> mj.MjvCamera:
    cam = mj.MjvCamera()
    cam.type = mj.mjtCamera.mjCAMERA_FREE
    cam.lookat[:] = np.asarray(target, dtype=np.float64)
    rel = np.asarray(target, dtype=np.float64) - np.asarray(eye, dtype=np.float64)
    dist = max(0.2, float(np.linalg.norm(rel)))
    cam.distance = dist
    horiz = math.hypot(float(rel[0]), float(rel[1]))
    cam.elevation = math.degrees(math.atan2(float(rel[2]), max(1e-6, horiz)))
    cam.azimuth = math.degrees(math.atan2(float(rel[1]), float(rel[0])))
    return cam


def _analyze_seg_ratios(
    m: mj.MjModel,
    bgr: np.ndarray,
    seg: np.ndarray,
    protection: SceneProtection,
) -> dict[str, Any]:
    """Compute sky/void %, wall %, hand %, target %, and tabletop pixel masks from MuJoCo segmentation."""
    h, w = bgr.shape[:2]
    total = float(max(h * w, 1))
    gids = seg[:, :, 0]
    otypes = seg[:, :, 1]
    is_geom = (otypes == int(mj.mjtObj.mjOBJ_GEOM)) & (gids >= 0) & (gids < m.ngeom)
    sky_mask = ~is_geom
    black_mask = bgr.max(axis=2) <= 8
    sky_void_pct = float(sky_mask.mean() * 100.0)
    black_void_pct = float((sky_mask & black_mask).mean() * 100.0)
    overexp_pct = float((bgr.min(axis=2) >= 250).mean() * 100.0)

    # Precompute geom category lookup tables
    hand_sub_bodies: set[int] = set()
    children = _body_children_map(m)
    for hb in protection.hand_body_ids:
        hand_sub_bodies.update(_body_subtree(children, hb))

    hand_lut = np.zeros(max(m.ngeom, 1), dtype=bool)
    target_lut = np.zeros(max(m.ngeom, 1), dtype=bool)
    wall_lut = np.zeros(max(m.ngeom, 1), dtype=bool)
    floor_lut = np.zeros(max(m.ngeom, 1), dtype=bool)
    table_lut = np.zeros(max(m.ngeom, 1), dtype=bool)

    for gi in range(m.ngeom):
        bi = int(m.geom_bodyid[gi])
        gn = (mj.mj_id2name(m, mj.mjtObj.mjOBJ_GEOM, gi) or "").lower()
        bn = (mj.mj_id2name(m, mj.mjtObj.mjOBJ_BODY, bi) or "").lower()
        if bi in hand_sub_bodies:
            hand_lut[gi] = True
        if bi in protection.free_body_ids or bi in protection.flex_body_ids:
            target_lut[gi] = True
        if gi in protection.floor_geom_ids:
            floor_lut[gi] = True
        elif _SHELL_NAME_RE.search(gn) or _SHELL_NAME_RE.search(bn):
            if "floor" in gn or "floor" in bn:
                floor_lut[gi] = True
            else:
                wall_lut[gi] = True
        elif (
            (gi in protection.supporting_geom_ids or bi in protection.supporting_body_ids)
            and gi not in protection.floor_geom_ids
            and bi not in protection.robot_body_ids
            and bi not in protection.free_body_ids
            and bi not in protection.container_body_ids
        ):
            aabb = protection.geom_aabbs.get(gi)
            if aabb is not None and float(aabb[1][2]) >= 0.30 and max(float(aabb[1][0] - aabb[0][0]), float(aabb[1][1] - aabb[0][1])) >= 0.25:
                table_lut[gi] = True
        elif _TABLE_NAME_RE.search(gn) and ("top" in gn or "breadboard" in gn or "desk" in gn) and bi not in protection.robot_body_ids:
            aabb = protection.geom_aabbs.get(gi)
            if aabb is not None and float(aabb[1][2]) >= 0.30:
                table_lut[gi] = True

    safe_gids = np.where(is_geom, gids, 0)
    hand_mask = is_geom & hand_lut[safe_gids]
    target_mask = is_geom & target_lut[safe_gids]
    wall_mask = is_geom & wall_lut[safe_gids]
    floor_mask = is_geom & floor_lut[safe_gids]
    table_mask = is_geom & table_lut[safe_gids]

    return {
        "sky_void_pct": round(sky_void_pct, 3),
        "black_void_pct": round(black_void_pct, 3),
        "overexposed_pct": round(overexp_pct, 3),
        "wall_ratio": round(float(wall_mask.sum()) / total, 4),
        "floor_ratio": round(float(floor_mask.sum()) / total, 4),
        "table_ratio": round(float(table_mask.sum()) / total, 4),
        "hand_vis_frac": round(float(hand_mask.sum()) / total, 4),
        "target_vis_frac": round(float(target_mask.sum()) / total, 4),
        "_masks": {
            "table": table_mask,
            "wall": wall_mask,
            "floor": floor_mask,
            "sky": sky_mask,
        },
    }


def _sample_surface_patches_vs_real(
    real_bgr: np.ndarray,
    sim_bgr: np.ndarray,
    masks: dict[str, np.ndarray],
) -> dict[str, Any]:
    """Sample unoccluded low-gradient tabletop/wall/floor RGB from REAL t=0 and SIM main_cam."""
    h, w = sim_bgr.shape[:2]
    real_r = cv2.resize(real_bgr, (w, h), interpolation=cv2.INTER_AREA) if real_bgr.shape[:2] != (h, w) else real_bgr
    real_rgb = cv2.cvtColor(real_r, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    sim_rgb = cv2.cvtColor(sim_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    real_lab = cv2.cvtColor(real_rgb, cv2.COLOR_RGB2LAB)
    sim_lab = cv2.cvtColor(sim_rgb, cv2.COLOR_RGB2LAB)

    gray_r = cv2.cvtColor(real_r, cv2.COLOR_BGR2GRAY).astype(np.float32)
    grad_r = np.hypot(cv2.Sobel(gray_r, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(gray_r, cv2.CV_32F, 0, 1, ksize=3))
    erode_k = np.ones((7, 7), np.uint8)

    out: dict[str, Any] = {}
    for role in ("table", "wall", "floor"):
        raw_m = masks.get(role)
        if raw_m is None or int(raw_m.sum()) < 80:
            out[role] = {"visible": False}
            continue
        inner = cv2.erode(raw_m.astype(np.uint8), erode_k) > 0
        if int(inner.sum()) < 40:
            inner = raw_m
        # Filter to lower-gradient 60% of pixels inside the mask to avoid edges/objects/shadows
        g_vals = grad_r[inner]
        g_thr = float(np.percentile(g_vals, 60.0))
        clean = inner & (grad_r <= g_thr)
        if int(clean.sum()) < 25:
            clean = inner
        r_med = np.median(real_rgb[clean], axis=0)
        s_med = np.median(sim_rgb[clean], axis=0)
        r_lab_med = np.median(real_lab[clean], axis=0)
        s_lab_med = np.median(sim_lab[clean], axis=0)
        de = float(np.linalg.norm(r_lab_med - s_lab_med))
        out[role] = {
            "visible": True,
            "pixel_count": int(clean.sum()),
            "real_rgb": [round(float(x), 4) for x in r_med],
            "sim_rgb": [round(float(x), 4) for x in s_med],
            "delta_e": round(de, 3),
            "lum_diff": round(float(r_lab_med[0] - s_lab_med[0]), 3),
        }

    # Also sample upper-border tone of REAL t=0 for fallback enclosure wall RGB
    top_strip = real_rgb[: max(4, int(h * 0.22)), :, :].reshape(-1, 3)
    top_med = np.median(top_strip, axis=0)
    gray_m = float(top_med.mean())
    wall_border_rgb = [
        round(float(np.clip(gray_m + (float(top_med[i]) - gray_m) * 0.55, 0.20, 0.90)), 4)
        for i in range(3)
    ]
    low_strip = real_rgb[int(h * 0.80) :, :, :].reshape(-1, 3)
    low_med = np.median(low_strip, axis=0)
    floor_border_rgb = [round(float(np.clip(float(low_med[i]), 0.15, 0.88)), 4) for i in range(3)]
    out["real_border_wall_rgb"] = wall_border_rgb
    out["real_border_floor_rgb"] = floor_border_rgb
    return out


def compute_visual_alignment_score(
    diagnostics: dict[str, Any],
    *,
    vlm_quality_score: float | None = None,
) -> dict[str, float]:
    """Compute transparent, strictly bounded combined visual alignment score in [0.0, 1.0]."""
    pm = diagnostics["photometric"]
    ssim_norm = float(np.clip((float(pm["ssim"]) + 0.10) / 1.10, 0.0, 1.0))
    edge_f1 = float(np.clip(float(pm["edge_f1"]), 0.0, 1.0))
    color_align = math.exp(-max(0.0, float(pm["delta_e"])) / 35.0)
    luma_align = max(0.0, 1.0 - abs(float(pm["lum_diff"])) / 35.0)
    hist_align = max(0.0, 1.0 - float(pm["color_hist_diff"]))
    overexp_pen = max(0.0, (float(pm["overexposed_pct"]) - MAX_OVEREXPOSED_PCT) / 30.0)
    ov_overexp_pen = max(0.0, (float(diagnostics["overview"]["overexposed_pct"]) - MAX_OVEREXPOSED_PCT) / 35.0)

    photometric_score = float(np.clip(
        0.24 * ssim_norm
        + 0.22 * edge_f1
        + 0.26 * color_align
        + 0.16 * luma_align
        + 0.12 * hist_align
        - 0.30 * overexp_pen
        - 0.15 * ov_overexp_pen,
        0.0,
        1.0,
    ))

    # Framing & visibility across main_cam and ego_cam (head_cam / wrist_cam)
    main_t_in = float(diagnostics["main"]["target_in_frame_ratio"])
    ego = diagnostics["ego"]
    ego_present_bonus = 1.0 if ego["present"] else 0.0
    ego_roll_ok = max(0.0, 1.0 - abs(float(ego["roll_deg"])) / 15.0) if ego["present"] else 0.0
    ego_t_in = float(ego["target_in_frame_ratio"]) if ego["present"] else 0.0
    ego_h_in = float(ego["hand_in_frame_ratio"]) if ego["present"] else 0.0
    ego_wall_pen = 0.45 if ego.get("staring_at_wall") else 0.0
    ego_score = float(np.clip(
        0.25 * ego_present_bonus
        + 0.20 * ego_roll_ok
        + 0.30 * ego_t_in
        + 0.25 * ego_h_in
        - ego_wall_pen,
        0.0,
        1.0,
    ))
    framing_score = float(np.clip(0.45 * main_t_in + 0.55 * ego_score, 0.0, 1.0))

    # Scene hygiene: no black/sky voids + zero phantom duplicate/slanted furniture
    avg_sky = float(np.mean([
        float(diagnostics["main"]["sky_void_pct"]),
        float(diagnostics["overview"]["sky_void_pct"]),
        float(ego["sky_void_pct"]) if ego["present"] else float(diagnostics["main"]["sky_void_pct"]),
    ]))
    max_sky = max(
        float(diagnostics["main"]["sky_void_pct"]),
        float(diagnostics["overview"]["sky_void_pct"]),
        float(ego["sky_void_pct"]) if ego["present"] else 0.0,
    )
    enclosure_score = float(np.clip(1.0 - (0.5 * avg_sky + 0.5 * max_sky) / 30.0, 0.0, 1.0))
    n_phantom = int(len(diagnostics.get("phantom_furniture_candidates") or []))
    phantom_score = float(np.clip(1.0 - 0.45 * n_phantom, 0.0, 1.0))
    hygiene_score = float(np.clip(0.50 * enclosure_score + 0.50 * phantom_score, 0.0, 1.0))

    if vlm_quality_score is not None and math.isfinite(float(vlm_quality_score)):
        vlm_s = float(np.clip(float(vlm_quality_score), 0.0, 1.0))
        combined = 0.42 * photometric_score + 0.28 * framing_score + 0.20 * hygiene_score + 0.10 * vlm_s
    else:
        vlm_s = None
        combined = (0.42 * photometric_score + 0.28 * framing_score + 0.20 * hygiene_score) / 0.90

    return {
        "combined_score": round(float(np.clip(combined, 0.0, 1.0)), 5),
        "photometric_score": round(photometric_score, 5),
        "framing_score": round(framing_score, 5),
        "hygiene_score": round(hygiene_score, 5),
        "ego_score": round(ego_score, 5),
        "enclosure_score": round(enclosure_score, 5),
        "phantom_score": round(phantom_score, 5),
        "vlm_score": round(vlm_s, 5) if vlm_s is not None else None,
    }


def _build_round_comparison_grid(
    real_bgr: np.ndarray,
    main_bgr: np.ndarray,
    overview_bgr: np.ndarray,
    ego_bgr: np.ndarray,
    *,
    main_label: str,
    overview_label: str,
    ego_label: str,
    header_text: str,
) -> np.ndarray:
    h, w = main_bgr.shape[:2]
    real_r = cv2.resize(real_bgr, (w, h), interpolation=cv2.INTER_AREA)
    ov_r = cv2.resize(overview_bgr, (w, h), interpolation=cv2.INTER_AREA)
    ego_r = cv2.resize(ego_bgr, (w, h), interpolation=cv2.INTER_AREA)

    panels = []
    for img, lbl in (
        (real_r.copy(), "REAL t=0"),
        (main_bgr.copy(), main_label),
        (ov_r.copy(), overview_label),
        (ego_r.copy(), ego_label),
    ):
        cv2.rectangle(img, (0, 0), (w, 28), (18, 18, 22), -1)
        cv2.putText(img, lbl[:56], (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.54, (245, 245, 245), 1, cv2.LINE_AA)
        panels.append(img)

    body = np.vstack([np.hstack([panels[0], panels[1]]), np.hstack([panels[2], panels[3]])])
    banner = np.full((36, body.shape[1], 3), (24, 28, 36), dtype=np.uint8)
    cv2.putText(banner, header_text[:130], (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (120, 235, 190), 1, cv2.LINE_AA)
    return np.vstack([banner, body])


def inspect_scene(
    xml_path: Path,
    real_bgr: np.ndarray,
    *,
    keyframe: str | None = None,
    render_size: tuple[int, int] = (480, 360),
    fast_render: bool = False,
) -> tuple[dict[str, Any], dict[str, np.ndarray], mj.MjModel, mj.MjData, SceneProtection]:
    """Compile scene, render all views via a single reused OSMesa Renderer, and compute full diagnostics."""
    m, compile_warnings = _compile_model_capture_warnings(xml_path)
    d = mj.MjData(m)
    resolved_kf = _reset_to_keyframe(m, d, keyframe)
    protection = analyze_scene_protection(m, d, keyframe=resolved_kf)

    w, h = int(render_size[0]), int(render_size[1])
    orig_shadow = int(m.vis.quality.shadowsize)
    orig_msaa = int(m.vis.quality.offsamples)
    if fast_render:
        m.vis.quality.shadowsize = min(orig_shadow, 1024)
        m.vis.quality.offsamples = 0
    _ensure_offscreen(m, w, h)

    main_cam = _select_main_cam(m)
    overview_cam = _select_overview_cam(m, main_cam)
    ego_cam = _select_ego_cam(m, protection)
    focus_pt = _compute_workspace_focus_point(m, d, protection)

    target_pts = [
        np.asarray(d.xipos[bi] if float(m.body_mass[bi]) > 1e-12 else d.xpos[bi], dtype=np.float64)
        for bi in sorted(protection.free_body_ids)
        if 0 < bi < m.nbody
    ]
    hand_pts = [np.asarray(d.xpos[bi], dtype=np.float64) for bi in protection.hand_body_ids if 0 < bi < m.nbody]
    if hand_pts and target_pts:
        h_mean = np.mean(hand_pts, axis=0)
        near_t = [p for p in target_pts if float(np.linalg.norm(p[:2] - h_mean[:2])) <= 1.20]
        if near_t:
            target_pts = near_t

    try:
        with mj.Renderer(m, height=h, width=w) as shared_ren:
            # 1. Render main_cam
            if main_cam is not None:
                main_bgr, main_seg = _render_view_with_seg(m, d, w, h, camera_name=main_cam, renderer=shared_ren)
                mcid = mj.mj_name2id(m, mj.mjtObj.mjOBJ_CAMERA, main_cam)
                main_pos = d.cam_xpos[mcid].copy()
                main_xmat = d.cam_xmat[mcid].copy()
                main_fovy = float(m.cam_fovy[mcid]) if float(m.cam_fovy[mcid]) > 1.0 else 50.0
                main_pitch, main_roll, main_roll_def = _camera_orientation_metrics(main_xmat)
            else:
                fallback_cam = _make_mjv_camera_lookat(focus_pt + np.array([0.0, -0.7, 0.6]), focus_pt)
                main_bgr, main_seg = _render_view_with_seg(m, d, w, h, free_cam=fallback_cam, renderer=shared_ren)
                main_pos = focus_pt + np.array([0.0, -0.7, 0.6])
                r_m, u_m = _world_dir_to_zero_roll_axes(focus_pt - main_pos)
                f_m = _unit(focus_pt - main_pos)
                main_xmat = np.column_stack([r_m, u_m, -f_m]).reshape(-1)
                main_fovy = 55.0
                main_pitch, main_roll, main_roll_def = _camera_orientation_metrics(main_xmat)

            # 2. Render overview_cam
            if overview_cam is not None:
                ov_bgr, ov_seg = _render_view_with_seg(m, d, w, h, camera_name=overview_cam, renderer=shared_ren)
            else:
                ov_eye = focus_pt + np.array([1.25, -1.15, 0.95], dtype=np.float64)
                ov_free = _make_mjv_camera_lookat(ov_eye, focus_pt)
                ov_bgr, ov_seg = _render_view_with_seg(m, d, w, h, free_cam=ov_free, renderer=shared_ren)

            # 3. Render ego_cam (head_cam / wrist_cam)
            if ego_cam is not None:
                ego_bgr, ego_seg = _render_view_with_seg(m, d, w, h, camera_name=ego_cam, renderer=shared_ren)
                ecid = mj.mj_name2id(m, mj.mjtObj.mjOBJ_CAMERA, ego_cam)
                ego_pos = d.cam_xpos[ecid].copy()
                ego_xmat = d.cam_xmat[ecid].copy()
                ego_fovy = float(m.cam_fovy[ecid]) if float(m.cam_fovy[ecid]) > 1.0 else 75.0
                ego_pitch, ego_roll, ego_roll_def = _camera_orientation_metrics(ego_xmat)
                ego_seg_stats = _analyze_seg_ratios(m, ego_bgr, ego_seg, protection)
                ego_target_in = _project_points_in_camera(target_pts, ego_pos, ego_xmat, ego_fovy, w, h)
                ego_hand_in = _project_points_in_camera(hand_pts, ego_pos, ego_xmat, ego_fovy, w, h)
                ego_staring_wall = bool(
                    (ego_pitch > -12.0)
                    or (ego_seg_stats["wall_ratio"] > 0.60 and ego_seg_stats["target_vis_frac"] < 0.004 and ego_target_in < 0.5)
                )
                ego_diag = {
                    "present": True,
                    "camera_name": ego_cam,
                    "pitch_deg": round(ego_pitch, 2),
                    "roll_deg": round(ego_roll, 2),
                    "roll_defined": bool(ego_roll_def),
                    "fovy_deg": round(ego_fovy, 2),
                    "target_in_frame_ratio": round(ego_target_in, 4),
                    "hand_in_frame_ratio": round(ego_hand_in, 4),
                    "staring_at_wall": ego_staring_wall,
                    **{k: v for k, v in ego_seg_stats.items() if k != "_masks"},
                }
            else:
                _, _, eye_nom, fovy_nom = _compute_nominal_ego_mount_world(m, d, protection)
                ego_bgr = np.full((h, w, 3), (26, 26, 30), dtype=np.uint8)
                exp_cam = "head_cam" if protection.is_humanoid else "wrist_cam"
                cv2.putText(ego_bgr, f"MISSING {exp_cam}", (max(20, w // 2 - 125), h // 2 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (60, 190, 255), 2, cv2.LINE_AA)
                cv2.putText(ego_bgr, "(not defined in scene.xml)", (max(20, w // 2 - 135), h // 2 + 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (185, 185, 195), 1, cv2.LINE_AA)
                ego_diag = {
                    "present": False,
                    "camera_name": None,
                    "expected_camera_name": exp_cam,
                    "pitch_deg": 0.0,
                    "roll_deg": 0.0,
                    "roll_defined": False,
                    "fovy_deg": round(fovy_nom, 2),
                    "target_in_frame_ratio": 0.0,
                    "hand_in_frame_ratio": 0.0,
                    "staring_at_wall": True,
                    "sky_void_pct": 100.0,
                    "black_void_pct": 100.0,
                    "overexposed_pct": 0.0,
                    "wall_ratio": 0.0,
                    "floor_ratio": 0.0,
                    "table_ratio": 0.0,
                    "hand_vis_frac": 0.0,
                    "target_vis_frac": 0.0,
                    "nominal_eye_xyz": [round(float(x), 4) for x in eye_nom],
                }
    finally:
        m.vis.quality.shadowsize = orig_shadow
        m.vis.quality.offsamples = orig_msaa

    main_seg_stats = _analyze_seg_ratios(m, main_bgr, main_seg, protection)
    ov_seg_stats = _analyze_seg_ratios(m, ov_bgr, ov_seg, protection)
    photometric = _compute_official_photometric(real_bgr, main_bgr)
    surface_patches = _sample_surface_patches_vs_real(real_bgr, main_bgr, main_seg_stats["_masks"])
    phantom_cands = detect_phantom_furniture(m, d, protection)

    main_target_in = _project_points_in_camera(target_pts, main_pos, main_xmat, main_fovy, w, h)
    main_hand_in = _project_points_in_camera(hand_pts, main_pos, main_xmat, main_fovy, w, h)

    diagnostics: dict[str, Any] = {
        "keyframe": resolved_kf,
        "compile_warnings_count": len(compile_warnings),
        "compile_warnings": compile_warnings[:10],
        "is_humanoid": protection.is_humanoid,
        "near_clip_m": round(float(m.vis.map.znear) * float(m.stat.extent), 5),
        "nlight": int(m.nlight),
        "photometric": photometric,
        "surface_patches": surface_patches,
        "main": {
            "camera_name": main_cam,
            "pitch_deg": round(main_pitch, 2),
            "roll_deg": round(main_roll, 2),
            "roll_defined": bool(main_roll_def),
            "fovy_deg": round(main_fovy, 2),
            "target_in_frame_ratio": round(main_target_in, 4),
            "hand_in_frame_ratio": round(main_hand_in, 4),
            **{k: v for k, v in main_seg_stats.items() if k != "_masks"},
        },
        "overview": {
            "camera_name": overview_cam or "auto_overview",
            **{k: v for k, v in ov_seg_stats.items() if k != "_masks"},
        },
        "ego": ego_diag,
        "phantom_furniture_candidates": phantom_cands,
        "phantom_tables": phantom_cands,
        "protected_summary": {
            "robot_bodies": len(protection.robot_body_ids),
            "free_bodies": len(protection.free_body_ids),
            "container_bodies": len(protection.container_body_ids),
            "supporting_bodies": len(protection.supporting_body_ids),
            "supporting_geoms": len(protection.supporting_geom_ids),
        },
    }
    diagnostics["scores"] = compute_visual_alignment_score(diagnostics)
    renders = {"main": main_bgr, "overview": ov_bgr, "ego": ego_bgr}
    return diagnostics, renders, m, d, protection


# ============================================================================
# Strict Action Plan Validator
# ============================================================================

def validate_action_plan(raw_plan: Any) -> tuple[dict[str, Any], list[str]]:
    """Strictly validate & clamp VLM or fallback critic JSON action plan against allowlist."""
    warnings_out: list[str] = []
    if not isinstance(raw_plan, Mapping):
        return {
            "visual_quality_score": None,
            "defects": [],
            "stop": False,
            "actions": [],
            "summary": "invalid_non_dict_plan",
        }, ["plan_not_mapping"]

    vqs = _finite_float(raw_plan.get("visual_quality_score"))
    if vqs is not None:
        vqs = float(np.clip(vqs, 0.0, 1.0))

    raw_defects = raw_plan.get("defects")
    defects = [str(x)[:120] for x in raw_defects if isinstance(x, str)][:20] if isinstance(raw_defects, list) else []
    stop_flag = bool(raw_plan.get("stop")) if isinstance(raw_plan.get("stop"), bool) else False
    summary = str(raw_plan.get("summary") or "")[:300]

    raw_actions = raw_plan.get("actions")
    if not isinstance(raw_actions, list):
        warnings_out.append("actions_not_list")
        raw_actions = []

    valid_actions: list[dict[str, Any]] = []
    for idx, item in enumerate(raw_actions[:6]):
        if not isinstance(item, Mapping):
            warnings_out.append(f"action[{idx}]_not_dict")
            continue
        act = str(item.get("action") or "").strip()
        if act not in ALLOWED_ACTIONS:
            warnings_out.append(f"action[{idx}]_disallowed:{act}")
            continue
        raw_params = item.get("params")
        if not isinstance(raw_params, Mapping):
            raw_params = {}
        rationale = str(item.get("rationale") or "")[:240]
        clean_params: dict[str, Any] = {}

        if act == "adjust_camera_pose":
            cam_name = str(raw_params.get("camera_name") or "main_cam").strip()
            if not cam_name or len(cam_name) > 64 or not re.match(r"^[A-Za-z0-9_\-]+$", cam_name):
                warnings_out.append(f"action[{idx}]_invalid_camera_name")
                continue
            is_ego = cam_name.lower() in (*_EGO_HEAD_CAM_NAMES, *_EGO_WRIST_CAM_NAMES)
            max_dp = EGO_CAM_MAX_DPITCH_DEG if is_ego else MAIN_CAM_MAX_DPITCH_DEG
            max_dy = EGO_CAM_MAX_DYAW_DEG if is_ego else MAIN_CAM_MAX_DYAW_DEG
            max_df = EGO_CAM_MAX_DFOVY_DEG if is_ego else MAIN_CAM_MAX_DFOVY_DEG
            max_pos = EGO_CAM_MAX_DPOS_M if is_ego else MAIN_CAM_MAX_DPOS_M

            dpitch = _finite_float(raw_params.get("dpitch_deg")) or 0.0
            dyaw = _finite_float(raw_params.get("dyaw_deg")) or 0.0
            dfovy = _finite_float(raw_params.get("dfovy_deg")) or 0.0
            tpitch = _finite_float(raw_params.get("target_pitch_deg"))
            tfovy = _finite_float(raw_params.get("target_fovy_deg"))
            dpos_raw = raw_params.get("dpos_m")
            dpos = [0.0, 0.0, 0.0]
            if isinstance(dpos_raw, (list, tuple)) and len(dpos_raw) == 3:
                vals = [_finite_float(x) for x in dpos_raw]
                if all(v is not None for v in vals):
                    vec = np.array([float(v) for v in vals], dtype=np.float64)
                    nrm = float(np.linalg.norm(vec))
                    if nrm > max_pos and nrm > 1e-9:
                        vec = vec * (max_pos / nrm)
                    dpos = [round(float(x), 5) for x in vec]

            clean_params = {
                "camera_name": cam_name,
                "dpitch_deg": round(float(np.clip(dpitch, -max_dp, max_dp)), 3),
                "dyaw_deg": round(float(np.clip(dyaw, -max_dy, max_dy)), 3),
                "dfovy_deg": round(float(np.clip(dfovy, -max_df, max_df)), 3),
                "dpos_m": dpos,
                "enforce_zero_roll": bool(raw_params.get("enforce_zero_roll", is_ego)) if is_ego else False,
                "aim_at_workspace": bool(raw_params.get("aim_at_workspace", False)) if is_ego else False,
                "create_if_missing": bool(raw_params.get("create_if_missing", is_ego)),
                "auto_align_to_real": bool(raw_params.get("auto_align_to_real", False)),
            }
            if tpitch is not None:
                lo_p, hi_p = EGO_CAM_PITCH_RANGE if is_ego else (-85.0, 10.0)
                clean_params["target_pitch_deg"] = round(float(np.clip(tpitch, lo_p, hi_p)), 3)
            if tfovy is not None:
                lo_f, hi_f = EGO_CAM_FOVY_RANGE if is_ego else (5.0, 175.0)
                clean_params["target_fovy_deg"] = round(float(np.clip(tfovy, lo_f, hi_f)), 3)

        elif act == "remove_phantom_duplicate_furniture":
            tn = raw_params.get("target_names")
            if isinstance(tn, str):
                tn = [tn]
            if not isinstance(tn, list):
                warnings_out.append(f"action[{idx}]_missing_target_names")
                continue
            names = [str(x).strip() for x in tn if isinstance(x, str) and str(x).strip()][:32]
            if not names:
                warnings_out.append(f"action[{idx}]_empty_target_names")
                continue
            mode = str(raw_params.get("mode") or "remove").strip().lower()
            if mode not in ("remove", "hide"):
                mode = "remove"
            clean_params = {"target_names": names, "mode": mode}

        elif act == "adjust_lighting_and_exposure":
            exp = _finite_float(raw_params.get("exposure_scale"))
            exp = float(np.clip(exp if exp is not None else 1.0, EXPOSURE_SCALE_RANGE[0], EXPOSURE_SCALE_RANGE[1]))
            ct_raw = raw_params.get("color_temp_rgb")
            ct = [1.0, 1.0, 1.0]
            if isinstance(ct_raw, (list, tuple)) and len(ct_raw) == 3:
                vals = [_finite_float(x) for x in ct_raw]
                if all(v is not None for v in vals):
                    arr = np.clip(np.array([float(v) for v in vals], dtype=np.float64), COLOR_TEMP_RANGE[0], COLOR_TEMP_RANGE[1])
                    mu = float(arr.mean())
                    if mu > 1e-6:
                        arr = np.clip(arr / mu, COLOR_TEMP_RANGE[0], COLOR_TEMP_RANGE[1])
                    ct = [round(float(x), 4) for x in arr]
            amb = _finite_float(raw_params.get("ambient_boost")) or 0.0
            amb = float(np.clip(amb, AMBIENT_BOOST_RANGE[0], AMBIENT_BOOST_RANGE[1]))
            spec = _finite_float(raw_params.get("specular_scale"))
            spec = float(np.clip(spec if spec is not None else 1.0, SPECULAR_SCALE_RANGE[0], SPECULAR_SCALE_RANGE[1]))
            clean_params = {
                "exposure_scale": round(exp, 4),
                "color_temp_rgb": ct,
                "ambient_boost": round(amb, 4),
                "specular_scale": round(spec, 4),
                "shadow_soften": bool(raw_params.get("shadow_soften", False)),
            }

        elif act == "patch_surface_appearance":
            role = str(raw_params.get("surface_role") or "tabletop").strip().lower()
            if role not in ("tabletop", "wall", "floor"):
                warnings_out.append(f"action[{idx}]_invalid_surface_role:{role}")
                continue
            trgb_raw = raw_params.get("target_rgb")
            trgb = None
            if isinstance(trgb_raw, (list, tuple)) and len(trgb_raw) == 3:
                vals = [_finite_float(x) for x in trgb_raw]
                if all(v is not None for v in vals):
                    trgb = [round(float(np.clip(float(v), 0.05, 0.96)), 4) for v in vals]
            blend = _finite_float(raw_params.get("blend_weight"))
            blend = float(np.clip(blend if blend is not None else 0.65, 0.15, 0.90))
            clean_params = {
                "surface_role": role,
                "target_rgb": trgb,
                "auto_from_real": bool(raw_params.get("auto_from_real", trgb is None)),
                "blend_weight": round(blend, 4),
            }
            for attr, (lo, hi) in (("specular", (0.0, 0.22)), ("shininess", (0.0, 0.25)), ("reflectance", (0.0, 0.015))):
                fv = _finite_float(raw_params.get(attr))
                if fv is not None:
                    clean_params[attr] = round(float(np.clip(fv, lo, hi)), 4)

        elif act == "add_enclosure_walls":
            w_raw = raw_params.get("wall_rgb")
            f_raw = raw_params.get("floor_rgb")
            w_rgb = None
            f_rgb = None
            if isinstance(w_raw, (list, tuple)) and len(w_raw) == 3:
                vals = [_finite_float(x) for x in w_raw]
                if all(v is not None for v in vals):
                    w_rgb = [round(float(np.clip(float(v), 0.12, 0.95)), 4) for v in vals]
            if isinstance(f_raw, (list, tuple)) and len(f_raw) == 3:
                vals = [_finite_float(x) for x in f_raw]
                if all(v is not None for v in vals):
                    f_rgb = [round(float(np.clip(float(v), 0.10, 0.92)), 4) for v in vals]
            margin = _finite_float(raw_params.get("margin_m"))
            margin = float(np.clip(margin if margin is not None else 1.25, 0.80, 3.0))
            clean_params = {
                "wall_rgb": w_rgb,
                "floor_rgb": f_rgb,
                "margin_m": round(margin, 3),
            }

        valid_actions.append({"action": act, "params": clean_params, "rationale": rationale})

    return {
        "visual_quality_score": vqs,
        "defects": defects,
        "stop": stop_flag,
        "actions": valid_actions,
        "summary": summary,
    }, warnings_out


# ============================================================================
# Dual-Mode Critic: Online VLM (vlm_transport) + Deterministic Fallback
# ============================================================================

_VLM_CRITIC_PROMPT = (
    "You are an expert MuJoCo Real2Sim Stage-2 Visual Critic inspecting a 2x2 comparison sheet:\n"
    "  Top-Left: REAL t=0 reference frame\n"
    "  Top-Right: SIM main_cam\n"
    "  Bottom-Left: SIM overview camera\n"
    "  Bottom-Right: SIM ego camera (head_cam for humanoid / wrist_cam for arm)\n\n"
    "Diagnose concrete visual defects comparing SIM against REAL t=0 and the provided quantitative diagnostics, "
    "and output ONLY ONE valid JSON object with an action plan from this STRICT allowlisted vocabulary:\n"
    "1. adjust_camera_pose: params {camera_name, dpitch_deg, dyaw_deg, dfovy_deg, dpos_m:[dx,dy,dz], "
    "enforce_zero_roll:bool, aim_at_workspace:bool, create_if_missing:bool, auto_align_to_real:bool}\n"
    "2. remove_phantom_duplicate_furniture: params {target_names:[...]} (ONLY from unprotected phantom_furniture_candidates!)\n"
    "3. adjust_lighting_and_exposure: params {exposure_scale:[0.55..1.85], color_temp_rgb:[r,g,b], "
    "ambient_boost:[-0.15..0.25], specular_scale:[0.15..1.25], shadow_soften:bool}\n"
    "4. patch_surface_appearance: params {surface_role:'tabletop'|'wall'|'floor', target_rgb:[r,g,b] or null, "
    "auto_from_real:bool, blend_weight:[0.15..0.9], specular, shininess, reflectance}\n"
    "5. add_enclosure_walls: params {wall_rgb:[r,g,b] or null, floor_rgb:[r,g,b] or null, margin_m:[0.8..3.0]}\n\n"
    "Output JSON schema:\n"
    '{"visual_quality_score": 0.0, "defects": ["..."], "stop": false, '
    '"actions": [{"action": "...", "params": {...}, "rationale": "..."}], "summary": "..."}'
)


def _extract_json_from_text(text: str) -> dict[str, Any] | None:
    s = text.strip()
    if not s:
        return None
    for m in _FENCE_BLOCK_RE.finditer(s):
        cand = m.group(1).strip()
        try:
            obj = json.loads(cand)
            if isinstance(obj, dict):
                return obj
        except Exception:
            pass
    dec = json.JSONDecoder()
    for i, ch in enumerate(s):
        if ch == "{":
            try:
                obj, _ = dec.raw_decode(s[i:])
                if isinstance(obj, dict):
                    return obj
            except Exception:
                continue
    return None


def _read_fd_with_deadline(fd: int, max_bytes: int, deadline_mono: float) -> bytes:
    """Non-blocking deadline-bounded read from a file/pipe FD (never blocks past `deadline_mono`)."""
    chunks: list[bytes] = []
    total = 0
    while total < max_bytes:
        remaining = deadline_mono - time.monotonic()
        if remaining <= 0.0:
            raise TimeoutError("vlm_token_fd_timeout")
        rlist, _, _ = select.select([fd], [], [], remaining)
        if not rlist:
            raise TimeoutError("vlm_token_fd_timeout")
        chunk = os.read(fd, max_bytes - total)
        if not chunk:
            break
        chunks.append(chunk)
        total += len(chunk)
        if b"\n" in chunk:
            break
        if time.monotonic() >= deadline_mono:
            raise TimeoutError("vlm_token_fd_timeout")
    return b"".join(chunks)


def _read_token_safely(
    token_fd: int | None,
    token_file: Path | None,
    *,
    deadline_mono: float | None = None,
) -> str | None:
    if token_fd is not None:
        eff_dl = deadline_mono if deadline_mono is not None else (time.monotonic() + 5.0)
        raw_b = _read_fd_with_deadline(int(token_fd), 512, eff_dl)
        raw = raw_b.decode("ascii", errors="strict").strip()
        return raw if raw else None
    if _VLM_TX is None:
        return None
    cand = token_file or (Path.home() / ".dsh_fwd_18597_token")
    if not cand.is_file():
        return None
    if deadline_mono is not None and time.monotonic() >= deadline_mono:
        raise TimeoutError("vlm_token_file_timeout")
    raw_b = _VLM_TX.read_verified_token_file(cand, max_bytes=_VLM_TX.MAX_VLM_TOKEN_BYTES)
    raw = raw_b.decode("ascii", errors="strict").strip()
    return raw if raw else None


def _try_decode_chunked_body(raw: bytes | bytearray, max_bytes: int) -> tuple[bool, bytes]:
    """Incrementally decode RFC 9112 chunked body; returns `(complete, decoded_bytes)`."""
    out = bytearray()
    pos = 0
    n = len(raw)
    while True:
        crlf = raw.find(b"\r\n", pos)
        if crlf < 0:
            return False, b""
        size_tok = bytes(raw[pos:crlf]).split(b";", 1)[0].strip()
        try:
            chunk_len = int(size_tok, 16)
        except ValueError as exc:
            raise ValueError("malformed_chunked_size") from exc
        if chunk_len < 0:
            raise ValueError("negative_chunk_size")
        pos = crlf + 2
        if chunk_len == 0:
            # Consume optional trailer headers up to terminating CRLF
            if pos + 2 <= n and raw[pos : pos + 2] == b"\r\n":
                return True, bytes(out)
            end_tr = raw.find(b"\r\n\r\n", pos)
            if end_tr >= 0:
                return True, bytes(out)
            return False, b""
        if len(out) + chunk_len > max_bytes:
            raise ValueError("vlm_response_too_large")
        if pos + chunk_len + 2 > n:
            return False, b""
        out.extend(raw[pos : pos + chunk_len])
        if raw[pos + chunk_len : pos + chunk_len + 2] != b"\r\n":
            raise ValueError("malformed_chunked_delimiter")
        pos += chunk_len + 2


def _post_pinned_unix_http_with_deadline(
    socket_path: Path,
    path: str,
    headers: Mapping[str, str],
    body: bytes,
    *,
    max_response_bytes: int,
    deadline_mono: float,
) -> tuple[int, bytes]:
    """Raw non-blocking HTTP/1.1 POST over dirfd-pinned AF_UNIX socket with strict wall-clock deadline.

    Uses `select.select` + non-blocking single `sock.send()`/`sock.recv()` calls (zero `http.client`
    buffered read loops), so slow-trickling headers or body bytes can NEVER extend past `deadline_mono`.
    """
    if _VLM_TX is None:
        raise RuntimeError("common.vlm_transport unavailable")

    rem = deadline_mono - time.monotonic()
    if rem <= 0.0:
        raise TimeoutError("vlm_deadline_exceeded")

    parent_fd: int | None = None
    sock: socket.socket | None = None
    try:
        parent_fd, connect_target = _VLM_TX.open_verified_unix_socket_endpoint(Path(socket_path))
        sock = _VLM_TX.connect_pinned_unix_socket(
            connect_target,
            expected_uid=os.geteuid(),
            timeout=max(0.005, rem),
        )
    finally:
        if parent_fd is not None:
            _VLM_TX.close_fd_safely(parent_fd)

    try:
        sock.setblocking(False)
        req_lines = [
            f"POST {path} HTTP/1.1",
            "Host: localhost",
            f"Content-Length: {len(body)}",
            "Connection: close",
        ]
        for k, v in headers.items():
            req_lines.append(f"{k}: {v}")
        req_bytes = ("\r\n".join(req_lines) + "\r\n\r\n").encode("ascii") + body

        # Non-blocking deadline-bounded write loop
        sent = 0
        req_view = memoryview(req_bytes)
        while sent < len(req_bytes):
            rem = deadline_mono - time.monotonic()
            if rem <= 0.0:
                raise TimeoutError("vlm_deadline_exceeded")
            _, wlist, _ = select.select([], [sock], [], rem)
            if not wlist:
                raise TimeoutError("vlm_deadline_exceeded")
            try:
                n = sock.send(req_view[sent:])
            except (BlockingIOError, InterruptedError):
                continue
            if n <= 0:
                raise ConnectionError("vlm_socket_closed_during_send")
            sent += n

        # Non-blocking deadline-bounded read loop (headers + Content-Length / chunked / EOF body)
        buf = bytearray()
        header_end = -1
        status_code: int | None = None
        content_length: int | None = None
        is_chunked = False
        max_header_bytes = 65536

        while True:
            rem = deadline_mono - time.monotonic()
            if rem <= 0.0:
                raise TimeoutError("vlm_deadline_exceeded")
            rlist, _, _ = select.select([sock], [], [], rem)
            if not rlist:
                raise TimeoutError("vlm_deadline_exceeded")
            try:
                chunk = sock.recv(16384)
            except (BlockingIOError, InterruptedError):
                continue

            if chunk:
                buf.extend(chunk)
                if header_end < 0:
                    idx = buf.find(b"\r\n\r\n")
                    if idx >= 0:
                        header_end = idx
                        hdr_lines = bytes(buf[:header_end]).decode("latin-1", errors="replace").split("\r\n")
                        if not hdr_lines:
                            raise ValueError("empty_http_status")
                        parts = hdr_lines[0].split(None, 2)
                        if len(parts) < 2 or not parts[0].upper().startswith("HTTP/"):
                            raise ValueError("malformed_http_status")
                        status_code = int(parts[1])
                        for hln in hdr_lines[1:]:
                            if ":" not in hln:
                                continue
                            hk, hv = hln.split(":", 1)
                            hkl = hk.strip().lower()
                            hvl = hv.strip().lower()
                            if hkl == "content-length":
                                content_length = int(hvl)
                                if content_length < 0 or content_length > max_response_bytes:
                                    raise ValueError("vlm_response_too_large")
                            elif hkl == "transfer-encoding" and "chunked" in hvl:
                                is_chunked = True
                    elif len(buf) > max_header_bytes:
                        raise ValueError("vlm_headers_too_large")

                if header_end >= 0:
                    body_start = header_end + 4
                    body_len = len(buf) - body_start
                    if is_chunked:
                        done, decoded = _try_decode_chunked_body(buf[body_start:], max_response_bytes)
                        if done:
                            assert status_code is not None
                            return status_code, decoded
                        if body_len > max_response_bytes + 65536:
                            raise ValueError("vlm_response_too_large")
                    elif content_length is not None:
                        if body_len >= content_length:
                            assert status_code is not None
                            return status_code, bytes(buf[body_start : body_start + content_length])
                    elif body_len > max_response_bytes:
                        raise ValueError("vlm_response_too_large")

                if time.monotonic() >= deadline_mono:
                    raise TimeoutError("vlm_deadline_exceeded")
            else:
                # Peer closed connection (EOF)
                if header_end < 0 or status_code is None:
                    raise ConnectionError("vlm_eof_before_headers")
                body_start = header_end + 4
                if is_chunked:
                    done, decoded = _try_decode_chunked_body(buf[body_start:], max_response_bytes)
                    if not done:
                        raise ConnectionError("vlm_truncated_chunked_body")
                    return status_code, decoded
                if content_length is not None and (len(buf) - body_start) < content_length:
                    raise ConnectionError("vlm_truncated_body")
                raw_body = bytes(buf[body_start : body_start + content_length] if content_length is not None else buf[body_start:])
                if len(raw_body) > max_response_bytes:
                    raise ValueError("vlm_response_too_large")
                return status_code, raw_body
    finally:
        if sock is not None:
            try:
                sock.close()
            except OSError:
                pass


def query_vlm_critic(
    diagnostics: dict[str, Any],
    compare_bgr: np.ndarray,
    round_idx: int,
    *,
    vlm_socket: Path | None = None,
    vlm_token_file: Path | None = None,
    vlm_token_fd: int | None = None,
    cached_token: str | None = None,
    vlm_model: str | None = None,
    timeout_s: float = DEFAULT_VLM_TIMEOUT_S,
) -> tuple[dict[str, Any] | None, str]:
    """Query local VLM critic over dirfd-pinned AF_UNIX socket enforcing one overall monotonic deadline."""
    if _VLM_TX is None:
        return None, "vlm_transport_unavailable"
    if vlm_socket is None or not Path(vlm_socket).exists():
        return None, "vlm_socket_missing"
    eff_timeout = float(timeout_s)
    if not math.isfinite(eff_timeout) or eff_timeout <= 0.0:
        raise ValueError(f"vlm timeout_s must be finite positive, got {timeout_s!r}")

    deadline = time.monotonic() + eff_timeout

    if cached_token is not None:
        token: str | None = cached_token
    else:
        try:
            token = _read_token_safely(vlm_token_fd, vlm_token_file, deadline_mono=deadline)
        except TimeoutError:
            return None, "vlm_token_timeout"
        except Exception as exc:
            return None, f"vlm_token_error:{type(exc).__name__}"
    if not token:
        return None, "vlm_token_missing"

    if time.monotonic() >= deadline:
        return None, "vlm_deadline_exceeded"

    # Compact JPEG encoding
    h, w = compare_bgr.shape[:2]
    scale = min(1.0, 960.0 / float(max(w, 1)))
    img_send = cv2.resize(compare_bgr, (max(64, int(round(w * scale))), max(64, int(round(h * scale)))), interpolation=cv2.INTER_AREA) if scale < 1.0 else compare_bgr
    ok_enc, buf = cv2.imencode(".jpg", img_send, [int(cv2.IMWRITE_JPEG_QUALITY), 84])
    if not ok_enc:
        return None, "jpeg_encode_failed"
    b64 = base64.b64encode(buf.tobytes()).decode("ascii")

    # Compact diagnostics context (only JSON-serializable summary)
    diag_brief = {
        "round": round_idx,
        "is_humanoid": diagnostics.get("is_humanoid"),
        "photometric": diagnostics.get("photometric"),
        "surface_patches": diagnostics.get("surface_patches"),
        "main": diagnostics.get("main"),
        "overview": diagnostics.get("overview"),
        "ego": diagnostics.get("ego"),
        "phantom_furniture_candidates": diagnostics.get("phantom_furniture_candidates"),
        "scores": diagnostics.get("scores"),
    }
    user_text = f"{_VLM_CRITIC_PROMPT}\n\nQuantitative Diagnostics (Round {round_idx}):\n{json.dumps(diag_brief, separators=(',', ':'))}"
    model_name = vlm_model or os.environ.get("STAGE2_REFINE_VLM_MODEL", _VLM_TX.DEFAULT_VLM_MODEL)
    payload = _VLM_TX.build_vlm_chat_payload(
        model_name,
        [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": user_text},
                    {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
                ],
            }
        ],
        temperature=0.0,
        max_tokens=1536,
        thinking_mode="disabled",
    )

    for attempt in range(2):
        if time.monotonic() >= deadline:
            return None, "vlm_deadline_exceeded"
        body = json.dumps(payload, separators=(",", ":")).encode("utf-8")
        try:
            http_status, raw = _post_pinned_unix_http_with_deadline(
                Path(vlm_socket),
                "/chat/completions",
                {
                    "Authorization": f"Bearer {token}",
                    "Content-Type": "application/json",
                },
                body,
                max_response_bytes=_VLM_TX.MAX_VLM_RESPONSE_BYTES,
                deadline_mono=deadline,
            )
        except (TimeoutError, socket.timeout):
            return None, "vlm_deadline_exceeded"
        except Exception as exc:
            return None, f"vlm_http_error:{type(exc).__name__}"

        if http_status != 200:
            return None, f"vlm_http_status_{http_status}"
        try:
            env = json.loads(raw.decode("utf-8", errors="replace"))
            extracted = _VLM_TX.extract_vlm_chat_content(env)
        except Exception as exc:
            return None, f"vlm_envelope_error:{type(exc).__name__}"

        if extracted.get("needs_retry") and attempt == 0:
            if time.monotonic() >= deadline:
                return None, "vlm_deadline_exceeded"
            payload = _VLM_TX.build_thinking_retry_payload(payload)
            continue

        parsed = _extract_json_from_text(str(extracted.get("content") or ""))
        if parsed is not None:
            return parsed, "ok_vlm_socket"
        return None, "vlm_json_parse_failed"

    return None, "vlm_retry_exhausted"


def propose_deterministic_actions(
    diagnostics: dict[str, Any],
    round_idx: int,
    tried_keys: set[str],
) -> dict[str, Any]:
    """Deterministic geometric + photometric fallback critic (zero scene hardcoding)."""
    defects: list[str] = []
    actions: list[dict[str, Any]] = []

    pm = diagnostics["photometric"]
    ego = diagnostics["ego"]
    ov = diagnostics["overview"]
    mn = diagnostics["main"]
    sp = diagnostics.get("surface_patches") or {}
    phantoms = diagnostics.get("phantom_furniture_candidates") or []

    # 1. Phantom duplicate / slanted / intersecting non-supporting furniture
    if phantoms:
        all_names: list[str] = []
        for pc in phantoms:
            all_names.extend(pc.get("target_names") or [])
        key = f"phantom:{','.join(sorted(all_names))}"
        defects.append(f"phantom_duplicate_furniture({len(phantoms)})")
        if all_names and key not in tried_keys:
            actions.append({
                "action": "remove_phantom_duplicate_furniture",
                "params": {"target_names": all_names, "mode": "remove"},
                "rationale": f"Remove {len(phantoms)} unprotected slanted/duplicate non-supporting furniture item(s).",
            })

    # 2. Missing walls / large black or sky void
    max_sky = max(
        float(mn["sky_void_pct"]),
        float(ov["sky_void_pct"]),
        float(ego["sky_void_pct"]) if ego["present"] else 0.0,
    )
    if max_sky > 5.0:
        defects.append(f"large_sky_void({max_sky:.1f}%)")
        if "enclosure_walls" not in tried_keys:
            actions.append({
                "action": "add_enclosure_walls",
                "params": {
                    "wall_rgb": sp.get("real_border_wall_rgb"),
                    "floor_rgb": sp.get("real_border_floor_rgb"),
                    "margin_m": 1.35,
                },
                "rationale": f"Add clean matte visual enclosure walls outside workspace keepout (sky void {max_sky:.1f}%).",
            })

    # 3. Ego camera (head_cam / wrist_cam) missing, staring at wall, rolled, or missing hands/targets
    ego_needs_fix = bool(
        (not ego["present"])
        or ego.get("staring_at_wall")
        or abs(float(ego["roll_deg"])) > 1.5
        or float(ego["target_in_frame_ratio"]) < 0.70
        or float(ego["hand_in_frame_ratio"]) < 0.50
    )
    if ego_needs_fix:
        cam_nm = ego["camera_name"] or ego.get("expected_camera_name") or ("head_cam" if diagnostics.get("is_humanoid") else "wrist_cam")
        defects.append(
            f"ego_cam_misaligned(present={ego['present']},pitch={ego['pitch_deg']},roll={ego['roll_deg']},"
            f"target_in={ego['target_in_frame_ratio']},hand_in={ego['hand_in_frame_ratio']})"
        )
        ego_key = f"ego_cam:{cam_nm}:r{round_idx}"
        if f"ego_cam_done:{cam_nm}" not in tried_keys and ego_key not in tried_keys:
            actions.append({
                "action": "adjust_camera_pose",
                "params": {
                    "camera_name": cam_nm,
                    "dpitch_deg": 0.0,
                    "dyaw_deg": 0.0,
                    "dfovy_deg": 0.0,
                    "dpos_m": [0.0, 0.0, 0.0],
                    "enforce_zero_roll": True,
                    "aim_at_workspace": True,
                    "create_if_missing": True,
                },
                "rationale": f"Calibrate {cam_nm} with 0-deg horizon roll aimed cleanly at robot hands and workspace targets.",
            })

    # 4. Surface appearance recovery from unoccluded REAL t=0 patches
    tbl = sp.get("table") or {}
    if tbl.get("visible") and float(tbl.get("delta_e", 0.0)) > 3.5:
        defects.append(f"tabletop_albedo_mismatch(delta_e={tbl['delta_e']})")
        tkey = f"patch_table:r{round_idx}"
        if tkey not in tried_keys and (round_idx <= 2 or "patch_table:r1" not in tried_keys):
            actions.append({
                "action": "patch_surface_appearance",
                "params": {
                    "surface_role": "tabletop",
                    "target_rgb": tbl.get("real_rgb"),
                    "auto_from_real": True,
                    "blend_weight": 0.72 if round_idx == 1 else 0.50,
                    "specular": 0.08,
                    "shininess": 0.12,
                    "reflectance": 0.0,
                },
                "rationale": f"Match tabletop surface RGB albedo to unoccluded REAL t=0 patch (delta_e={tbl['delta_e']}).",
            })

    flr = sp.get("floor") or {}
    if (flr.get("visible") and float(flr.get("delta_e", 0.0)) > 6.0) or float(ov["overexposed_pct"]) > 3.0:
        defects.append(f"floor_glare_or_albedo(ov_overexp={ov['overexposed_pct']}%)")
        fkey = f"patch_floor:r{round_idx}"
        if fkey not in tried_keys and round_idx <= 2:
            actions.append({
                "action": "patch_surface_appearance",
                "params": {
                    "surface_role": "floor",
                    "target_rgb": flr.get("real_rgb") if flr.get("visible") else sp.get("real_border_floor_rgb"),
                    "auto_from_real": bool(flr.get("visible")),
                    "blend_weight": 0.55,
                    "specular": 0.04,
                    "shininess": 0.08,
                    "reflectance": 0.0,
                },
                "rationale": "Reduce floor specular glare and match floor tone toward REAL t=0.",
            })

    # 5. Lighting, exposure & white-balance matching
    lum_diff = float(pm["lum_diff"])
    wb = pm.get("wb_ratio_rgb") or [1.0, 1.0, 1.0]
    wb_dev = max(abs(float(x) - 1.0) for x in wb)
    if abs(lum_diff) > 2.5 or wb_dev > 0.035 or float(pm["overexposed_pct"]) > 3.5 or float(ov["overexposed_pct"]) > 3.5:
        defects.append(f"lighting_exposure_wb_gap(lum_diff={lum_diff:+.1f},wb_dev={wb_dev:.3f})")
        lkey = f"lighting:r{round_idx}"
        if lkey not in tried_keys:
            # Map CIE L* gap to smooth bounded exposure scale
            raw_exp = 1.0 + float(np.clip(lum_diff / 42.0, -0.35, 0.55))
            if float(pm["overexposed_pct"]) > 4.0:
                raw_exp = min(raw_exp, 0.90)
            amb_boost = float(np.clip(lum_diff / 180.0, -0.06, 0.14))
            spec_scale = 0.65 if (float(ov["overexposed_pct"]) > 3.0 or float(pm["overexposed_pct"]) > 3.0) else 0.90
            actions.append({
                "action": "adjust_lighting_and_exposure",
                "params": {
                    "exposure_scale": round(float(np.clip(raw_exp, EXPOSURE_SCALE_RANGE[0], EXPOSURE_SCALE_RANGE[1])), 4),
                    "color_temp_rgb": [round(float(x), 4) for x in wb],
                    "ambient_boost": round(amb_boost, 4),
                    "specular_scale": spec_scale,
                    "shadow_soften": bool(lum_diff > 4.0 or float(pm["dark_pct"]) > 8.0),
                },
                "rationale": f"Tune lighting exposure/WB/ambient to close lum_diff={lum_diff:+.1f} and reduce glare/harsh shadows.",
            })

    # 6. main_cam bounded framing micro-alignment against REAL t=0 (especially Round 2+ or if edge/SSIM low)
    if (round_idx >= 2 or not actions) and "main_cam_auto_align" not in tried_keys:
        if float(pm["edge_f1"]) < 0.72 or float(pm["ssim"]) < 0.80:
            defects.append(f"main_cam_micro_alignment(edge_f1={pm['edge_f1']},ssim={pm['ssim']})")
            actions.append({
                "action": "adjust_camera_pose",
                "params": {
                    "camera_name": mn.get("camera_name") or "main_cam",
                    "dpitch_deg": 0.0,
                    "dyaw_deg": 0.0,
                    "dfovy_deg": 0.0,
                    "dpos_m": [0.0, 0.0, 0.0],
                    "enforce_zero_roll": False,
                    "aim_at_workspace": False,
                    "create_if_missing": False,
                    "auto_align_to_real": True,
                },
                "rationale": "Micro-align main_cam bounded pose/FOV to improve Edge F1 and SSIM against REAL t=0.",
            })

    # Limit actions per round to keep each round focused & interpretable
    actions = actions[:4]
    return {
        "visual_quality_score": None,
        "defects": defects,
        "stop": len(actions) == 0,
        "actions": actions,
        "summary": f"Deterministic critic round {round_idx}: {len(defects)} defect(s), {len(actions)} action(s).",
    }


# ============================================================================
# Safe XML Mutation Executors (Allowlisted Pure-Visual + Protected Removal)
# ============================================================================

def _find_body_elem(root: ET.Element, body_name: str) -> ET.Element | None:
    if body_name == "world":
        return root.find("worldbody")
    for b in root.findall(".//worldbody//body"):
        if (b.get("name") or "") == body_name:
            return b
    return None


def _find_camera_elem(root: ET.Element, cam_name: str) -> ET.Element | None:
    for c in root.findall(".//camera"):
        if (c.get("name") or "") == cam_name:
            return c
    return None


def _compiler_angle_and_eulerseq(root: ET.Element) -> tuple[bool, str]:
    """Read MuJoCo `<compiler angle='degree|radian' eulerseq='xyz'/>` defaults (degree, xyz)."""
    is_deg = True
    seq = "xyz"
    for comp in root.findall("compiler"):
        ang = (comp.get("angle") or "").strip().lower()
        if ang == "radian":
            is_deg = False
        elif ang == "degree":
            is_deg = True
        es = (comp.get("eulerseq") or "").strip()
        if len(es) == 3 and all(c.lower() in ("x", "y", "z") for c in es):
            seq = es
    return is_deg, seq


def _rot_axis_char(axis_ch: str, rad: float) -> np.ndarray:
    c, s = math.cos(rad), math.sin(rad)
    ch = axis_ch.lower()
    if ch == "x":
        return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]], dtype=np.float64)
    if ch == "y":
        return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=np.float64)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)


def _parse_xml_frame_pose(el: ET.Element, *, is_deg: bool, eulerseq: str) -> tuple[np.ndarray, np.ndarray]:
    """Parse local `(pos, R)` of a MuJoCo `<frame>` element (pos, quat, euler, axisangle, xyaxes, zaxis)."""
    pos_v = _parse_floats(el.get("pos"))
    pos = np.array(pos_v[:3], dtype=np.float64) if (pos_v and len(pos_v) >= 3) else np.zeros(3, dtype=np.float64)

    q_v = _parse_floats(el.get("quat"))
    if q_v and len(q_v) == 4:
        q = np.array(q_v, dtype=np.float64)
        n = float(np.linalg.norm(q))
        if n > 1e-12:
            q /= n
            mat = np.zeros(9, dtype=np.float64)
            mj.mju_quat2Mat(mat, q)
            return pos, mat.reshape(3, 3)

    xy_v = _parse_floats(el.get("xyaxes"))
    if xy_v and len(xy_v) == 6:
        x = _unit(np.array(xy_v[:3], dtype=np.float64))
        y = np.array(xy_v[3:6], dtype=np.float64)
        y = _unit(y - float(np.dot(y, x)) * x)
        z = _unit(np.cross(x, y))
        return pos, np.column_stack([x, y, z])

    aa_v = _parse_floats(el.get("axisangle"))
    if aa_v and len(aa_v) == 4:
        ax = np.array(aa_v[:3], dtype=np.float64)
        ang = math.radians(aa_v[3]) if is_deg else float(aa_v[3])
        return pos, _axis_angle_rot(ax, ang)

    za_v = _parse_floats(el.get("zaxis"))
    if za_v and len(za_v) == 3:
        z = _unit(np.array(za_v, dtype=np.float64), fallback=_WORLD_UP)
        q = np.zeros(4, dtype=np.float64)
        mj.mju_quatZ2Vec(q, np.ascontiguousarray(z, dtype=np.float64))
        mat = np.zeros(9, dtype=np.float64)
        mj.mju_quat2Mat(mat, q)
        return pos, mat.reshape(3, 3)

    eu_v = _parse_floats(el.get("euler"))
    if eu_v and len(eu_v) == 3:
        rads = [math.radians(a) if is_deg else float(a) for a in eu_v]
        # Exact MuJoCo mju_euler2Quat per-axis rule: lowercase=intrinsic (R @ Ri), uppercase=extrinsic (Ri @ R)
        R = np.eye(3, dtype=np.float64)
        for ch, r_ang in zip(eulerseq, rads):
            Ri = _rot_axis_char(ch, r_ang)
            R = (Ri @ R) if ch.isupper() else (R @ Ri)
        return pos, R

    return pos, np.eye(3, dtype=np.float64)


def _resolve_xml_frame_chain(root: ET.Element, target_elem: ET.Element) -> tuple[np.ndarray, np.ndarray]:
    """Compose all enclosing `<frame>` transforms between `target_elem` and its owning `<body>`/`<worldbody>`."""
    parent_map = {child: parent for parent in root.iter() for child in parent}
    frames: list[ET.Element] = []
    cur = parent_map.get(target_elem)
    while cur is not None and cur.tag == "frame":
        frames.append(cur)
        cur = parent_map.get(cur)
    if not frames:
        return np.zeros(3, dtype=np.float64), np.eye(3, dtype=np.float64)

    is_deg, seq = _compiler_angle_and_eulerseq(root)
    p_acc = np.zeros(3, dtype=np.float64)
    R_acc = np.eye(3, dtype=np.float64)
    for fr in reversed(frames):
        pf, Rf = _parse_xml_frame_pose(fr, is_deg=is_deg, eulerseq=seq)
        p_acc = p_acc + R_acc @ pf
        R_acc = R_acc @ Rf
    return p_acc, R_acc


def _set_camera_world_pose_in_xml(
    cam_el: ET.Element,
    parent_body_id: int,
    d: mj.MjData,
    eye_w: np.ndarray,
    right_w: np.ndarray,
    up_w: np.ndarray,
    fovy_deg: float,
    *,
    root: ET.Element | None = None,
) -> None:
    """Write camera pose in immediate XML parent's local coordinates (honoring body + enclosing `<frame>`s)."""
    if parent_body_id > 0:
        R_b = np.asarray(d.xmat[parent_body_id], dtype=np.float64).reshape(3, 3)
        p_b = np.asarray(d.xpos[parent_body_id], dtype=np.float64)
    else:
        R_b = np.eye(3, dtype=np.float64)
        p_b = np.zeros(3, dtype=np.float64)

    if root is not None:
        p_fr, R_fr = _resolve_xml_frame_chain(root, cam_el)
        p_p = p_b + R_b @ p_fr
        R_p = R_b @ R_fr
    else:
        p_p = p_b
        R_p = R_b

    pos_loc = R_p.T @ (eye_w - p_p)
    right_loc = _unit(R_p.T @ right_w)
    up_loc = _unit(R_p.T @ up_w)
    up_loc = _unit(up_loc - float(np.dot(up_loc, right_loc)) * right_loc)

    for attr in _CAM_ORIENT_ATTRS:
        if attr in cam_el.attrib:
            del cam_el.attrib[attr]
    cam_el.set("pos", _fmt_vec(pos_loc, 5))
    cam_el.set("xyaxes", _fmt_vec(np.concatenate([right_loc, up_loc]), 6))
    cam_el.set("fovy", f"{float(fovy_deg):.3f}")


def _capture_camera_baseline_state(m: mj.MjModel, d: mj.MjData, cam_name: str | None) -> dict[str, Any] | None:
    """Snapshot original world pose, pitch, yaw, and fovy of a camera for cumulative delta clamping."""
    if not cam_name:
        return None
    cid = mj.mj_name2id(m, mj.mjtObj.mjOBJ_CAMERA, cam_name)
    if cid < 0:
        return None
    eye = d.cam_xpos[cid].copy()
    R = d.cam_xmat[cid].reshape(3, 3).copy()
    fwd = _unit(-R[:, 2])
    pitch_deg, roll_deg, _ = _camera_orientation_metrics(R)
    yaw_deg = math.degrees(math.atan2(float(fwd[1]), float(fwd[0])))
    fovy_deg = float(m.cam_fovy[cid]) if float(m.cam_fovy[cid]) > 1.0 else 55.0
    return {
        "camera_name": cam_name,
        "eye": eye,
        "R": R,
        "fwd": fwd,
        "pitch_deg": float(pitch_deg),
        "yaw_deg": float(yaw_deg),
        "roll_deg": float(roll_deg),
        "fovy_deg": float(fovy_deg),
    }


def _clamp_main_cam_fovy(fovy_n: float, orig_fovy: float | None) -> float:
    """Clamp main_cam fovy without inverting bounds when baseline lies outside MAIN_CAM_FOVY_RANGE."""
    if orig_fovy is None:
        return float(np.clip(float(fovy_n), MAIN_CAM_FOVY_RANGE[0], MAIN_CAM_FOVY_RANGE[1]))
    base = float(orig_fovy)
    lo_allow = max(5.0, min(base, MAIN_CAM_FOVY_RANGE[0]), base - MAIN_CAM_MAX_DFOVY_DEG)
    hi_allow = min(175.0, max(base, MAIN_CAM_FOVY_RANGE[1]), base + MAIN_CAM_MAX_DFOVY_DEG)
    return float(np.clip(float(fovy_n), lo_allow, hi_allow))


def _clamp_main_cam_pose_to_origin(
    eye_n: np.ndarray,
    right_n: np.ndarray,
    up_n: np.ndarray,
    fovy_n: float,
    orig_state: dict[str, Any] | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Strictly clamp non-ego main_cam world pose/pitch/yaw/fovy against Round-0 baseline deltas."""
    if orig_state is None:
        return eye_n, right_n, up_n, _clamp_main_cam_fovy(fovy_n, None)
    orig_eye = np.asarray(orig_state["eye"], dtype=np.float64)
    d_eye = eye_n - orig_eye
    dn = float(np.linalg.norm(d_eye))
    if dn > MAIN_CAM_MAX_DPOS_M and dn > 1e-9:
        eye_n = orig_eye + d_eye * (MAIN_CAM_MAX_DPOS_M / dn)

    fovy_n = _clamp_main_cam_fovy(fovy_n, float(orig_state["fovy_deg"]))

    fwd_n = _unit(np.cross(up_n, right_n))  # right x up = +Z = -fwd => up x right = +fwd
    cur_pitch = math.degrees(math.asin(float(np.clip(fwd_n[2], -1.0, 1.0))))
    orig_pitch = float(orig_state["pitch_deg"])
    clamped_pitch = float(np.clip(cur_pitch, orig_pitch - MAIN_CAM_MAX_DPITCH_DEG, orig_pitch + MAIN_CAM_MAX_DPITCH_DEG))

    cur_yaw = math.degrees(math.atan2(float(fwd_n[1]), float(fwd_n[0])))
    orig_yaw = float(orig_state["yaw_deg"])
    dyaw = math.degrees(math.atan2(math.sin(math.radians(cur_yaw - orig_yaw)), math.cos(math.radians(cur_yaw - orig_yaw))))
    clamped_dyaw = float(np.clip(dyaw, -MAIN_CAM_MAX_DYAW_DEG, MAIN_CAM_MAX_DYAW_DEG))
    clamped_yaw = orig_yaw + clamped_dyaw

    if abs(clamped_pitch - cur_pitch) > 1e-4 or abs(clamped_dyaw - dyaw) > 1e-4:
        # Preserve original camera roll while clamping pitch & yaw to baseline delta bounds
        p_rad = math.radians(clamped_pitch)
        y_rad = math.radians(clamped_yaw)
        fwd_c = _unit(np.array([math.cos(p_rad) * math.cos(y_rad), math.cos(p_rad) * math.sin(y_rad), math.sin(p_rad)], dtype=np.float64))
        # Minimal rotation mapping fwd_n -> fwd_c applied to right_n and up_n
        c_ang = float(np.clip(np.dot(fwd_n, fwd_c), -1.0, 1.0))
        ax = np.cross(fwd_n, fwd_c)
        ax_n = float(np.linalg.norm(ax))
        if ax_n > 1e-9:
            R_fix = _axis_angle_rot(ax / ax_n, math.acos(c_ang))
            right_n = _unit(R_fix @ right_n)
            up_n = _unit(R_fix @ up_n)
            up_n = _unit(up_n - float(np.dot(up_n, right_n)) * right_n)
        elif c_ang < -0.9999:
            R_fix = _axis_angle_rot(up_n, math.pi)
            right_n = _unit(R_fix @ right_n)
            up_n = _unit(R_fix @ up_n)

    return eye_n, right_n, up_n, fovy_n


def _auto_align_main_cam_search(
    m_in: mj.MjModel,
    d_in: mj.MjData,
    cid: int,
    cam_name: str,
    real_bgr: np.ndarray,
    keyframe: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, bool]:
    """Fast bounded coordinate search over [dfovy, dpitch, dyaw, dx, dy, dz] maximizing Edge F1 + SSIM."""
    # Work on an isolated copy of model arrays by reloading or mutating a local copy safely
    # Here we mutate m_in's camera fields inside a try/finally restore block!
    orig_pos_local = m_in.cam_pos[cid].copy()
    orig_quat_local = m_in.cam_quat[cid].copy()
    orig_fovy = float(m_in.cam_fovy[cid])
    orig_shadow = int(m_in.vis.quality.shadowsize)
    orig_msaa = int(m_in.vis.quality.offsamples)

    eye0 = d_in.cam_xpos[cid].copy()
    R0 = d_in.cam_xmat[cid].reshape(3, 3).copy()
    right0 = _unit(R0[:, 0])
    up0 = _unit(R0[:, 1])
    fwd0 = _unit(-R0[:, 2])
    pbid = int(m_in.cam_bodyid[cid])
    R_p = np.asarray(d_in.xmat[pbid], dtype=np.float64).reshape(3, 3) if pbid > 0 else np.eye(3, dtype=np.float64)
    p_p = np.asarray(d_in.xpos[pbid], dtype=np.float64) if pbid > 0 else np.zeros(3, dtype=np.float64)

    sw, sh = _EVAL_W, _EVAL_H
    _ensure_offscreen(m_in, sw, sh)
    m_in.vis.quality.shadowsize = 0
    m_in.vis.quality.offsamples = 0

    best_vec = np.zeros(6, dtype=np.float64)  # [dfovy, dpitch, dyaw, dx, dy, dz]
    best_pose = (eye0.copy(), right0.copy(), up0.copy(), orig_fovy)

    def _vec_to_world_pose(vec: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
        dfovy = float(np.clip(vec[0], -MAIN_CAM_MAX_DFOVY_DEG, MAIN_CAM_MAX_DFOVY_DEG))
        dpitch = float(np.clip(vec[1], -MAIN_CAM_MAX_DPITCH_DEG, MAIN_CAM_MAX_DPITCH_DEG))
        dyaw = float(np.clip(vec[2], -MAIN_CAM_MAX_DYAW_DEG, MAIN_CAM_MAX_DYAW_DEG))
        t_cam = np.array(vec[3:6], dtype=np.float64)
        tn = float(np.linalg.norm(t_cam))
        if tn > MAIN_CAM_MAX_DPOS_M and tn > 1e-9:
            t_cam = t_cam * (MAIN_CAM_MAX_DPOS_M / tn)
        new_fovy = _clamp_main_cam_fovy(orig_fovy + dfovy, orig_fovy)
        R_yaw = _rot_z(math.radians(dyaw))
        r1 = _unit(R_yaw @ right0)
        u1 = _unit(R_yaw @ up0)
        f1 = _unit(R_yaw @ fwd0)
        R_pit = _axis_angle_rot(r1, math.radians(dpitch))
        r2 = _unit(R_pit @ r1)
        u2 = _unit(R_pit @ u1)
        eye = eye0 + R0 @ t_cam
        return eye, r2, u2, new_fovy

    try:
        with mj.Renderer(m_in, height=sh, width=sw) as ren:
            def _eval_vec(vec: np.ndarray) -> float:
                eye, rw, uw, fovy = _vec_to_world_pose(vec)
                pos_loc = R_p.T @ (eye - p_p)
                rl = _unit(R_p.T @ rw)
                ul = _unit(R_p.T @ uw)
                ul = _unit(ul - float(np.dot(ul, rl)) * rl)
                zl = _unit(np.cross(rl, ul))
                R_loc = np.column_stack([rl, ul, zl])
                q_loc = np.zeros(4, dtype=np.float64)
                mj.mju_mat2Quat(q_loc, np.ascontiguousarray(R_loc.reshape(9), dtype=np.float64))
                m_in.cam_pos[cid] = pos_loc
                m_in.cam_quat[cid] = q_loc
                m_in.cam_fovy[cid] = fovy
                mj.mj_camlight(m_in, d_in)
                ren.update_scene(d_in, camera=cam_name)
                sim_bgr = cv2.cvtColor(ren.render().copy(), cv2.COLOR_RGB2BGR)
                pm = _compute_official_photometric(real_bgr, sim_bgr)
                return 0.50 * float(pm["edge_f1"]) + 0.35 * float(pm["ssim"]) + 0.15 * math.exp(-float(pm["delta_e"]) / 35.0)

            base_obj = _eval_vec(best_vec)
            best_obj = base_obj

            # Two-stage coordinate pattern search (coarse then fine)
            step_schedules = (
                (3.0, 2.5, 2.5, 0.025, 0.025, 0.025),
                (1.2, 1.0, 1.0, 0.010, 0.010, 0.010),
            )
            for steps in step_schedules:
                for dim, st in enumerate(steps):
                    improved_dim = False
                    for sign in (-1.0, 1.0):
                        cand = best_vec.copy()
                        cand[dim] += sign * st
                        val = _eval_vec(cand)
                        if val > best_obj + 5e-4:
                            best_obj = val
                            best_vec = cand
                            improved_dim = True
                    if improved_dim:
                        best_pose = _vec_to_world_pose(best_vec)
            changed = bool(best_obj > base_obj + 1e-3 and float(np.linalg.norm(best_vec)) > 1e-6)
            return best_pose[0], best_pose[1], best_pose[2], best_pose[3], changed
    finally:
        m_in.cam_pos[cid] = orig_pos_local
        m_in.cam_quat[cid] = orig_quat_local
        m_in.cam_fovy[cid] = orig_fovy
        m_in.vis.quality.shadowsize = orig_shadow
        m_in.vis.quality.offsamples = orig_msaa
        mj.mj_camlight(m_in, d_in)


def _align_ego_horiz_to_torso(
    m: mj.MjModel,
    d: mj.MjData,
    protection: SceneProtection,
    raw_horiz: np.ndarray,
    max_yaw_offset_deg: float = 8.0,
) -> np.ndarray:
    """Keep humanoid head_cam yaw symmetrically aligned within `max_yaw_offset_deg` of torso forward."""
    if not (protection.is_humanoid and protection.torso_body_id > 0):
        return _unit(raw_horiz, fallback=np.array([0.0, 1.0, 0.0]))
    R_t = np.asarray(d.xmat[protection.torso_body_id], dtype=np.float64).reshape(3, 3)
    torso_fwd = _unit(np.array([float(R_t[0, 0]), float(R_t[1, 0]), 0.0], dtype=np.float64), fallback=np.array([0.0, 1.0, 0.0]))
    rh = _unit(np.array([float(raw_horiz[0]), float(raw_horiz[1]), 0.0], dtype=np.float64), fallback=torso_fwd)
    ang_t = math.atan2(float(torso_fwd[1]), float(torso_fwd[0]))
    ang_r = math.atan2(float(rh[1]), float(rh[0]))
    diff_deg = math.degrees(math.atan2(math.sin(ang_r - ang_t), math.cos(ang_r - ang_t)))
    clamped_deg = float(np.clip(diff_deg, -max_yaw_offset_deg, max_yaw_offset_deg))
    out_ang = ang_t + math.radians(clamped_deg)
    return _unit(np.array([math.cos(out_ang), math.sin(out_ang), 0.0], dtype=np.float64))


def apply_adjust_camera_pose(
    root: ET.Element,
    m: mj.MjModel,
    d: mj.MjData,
    protection: SceneProtection,
    real_bgr: np.ndarray,
    keyframe: str,
    params: dict[str, Any],
    *,
    orig_main_cam_state: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Adjust an existing camera (or inject & calibrate a missing robot head_cam/wrist_cam)."""
    cam_name = str(params["camera_name"])
    is_ego = cam_name.lower() in (*_EGO_HEAD_CAM_NAMES, *_EGO_WRIST_CAM_NAMES)
    cam_el = _find_camera_elem(root, cam_name)
    cid = mj.mj_name2id(m, mj.mjtObj.mjOBJ_CAMERA, cam_name)

    if cam_el is None or cid < 0:
        if not params.get("create_if_missing", False):
            return {"applied": False, "reason": f"camera_not_found:{cam_name}"}
        pbid, loc_pos, eye_w, nom_fovy = _compute_nominal_ego_mount_world(m, d, protection)
        parent_name = mj.mj_id2name(m, mj.mjtObj.mjOBJ_BODY, pbid) if pbid > 0 else "world"
        parent_el = _find_body_elem(root, parent_name or "world")
        if parent_el is None:
            return {"applied": False, "reason": f"parent_body_xml_missing:{parent_name}"}
        focus = _compute_workspace_focus_point(m, d, protection)
        fwd_w = _unit(focus - eye_w)
        # Clamp downward pitch into safe ergonomic range for ego cam
        horiz = math.hypot(float(fwd_w[0]), float(fwd_w[1]))
        pitch_deg = math.degrees(math.atan2(float(fwd_w[2]), max(1e-6, horiz)))
        clamped_pitch = float(np.clip(
            params.get("target_pitch_deg", pitch_deg),
            EGO_CAM_PITCH_RANGE[0],
            EGO_CAM_PITCH_RANGE[1],
        ))
        horiz_dir = _align_ego_horiz_to_torso(m, d, protection, np.array([fwd_w[0], fwd_w[1], 0.0], dtype=np.float64))
        p_rad = math.radians(clamped_pitch)
        fwd_w = _unit(math.cos(p_rad) * horiz_dir + math.sin(p_rad) * _WORLD_UP)
        right_w, up_w = _world_dir_to_zero_roll_axes(fwd_w)
        fovy = float(np.clip(params.get("target_fovy_deg", nom_fovy), EGO_CAM_FOVY_RANGE[0], EGO_CAM_FOVY_RANGE[1]))
        new_cam = ET.SubElement(parent_el, "camera", {"name": cam_name})
        _set_camera_world_pose_in_xml(new_cam, pbid, d, eye_w, right_w, up_w, fovy, root=root)
        return {
            "applied": True,
            "created": True,
            "camera_name": cam_name,
            "parent_body": parent_name,
            "pitch_deg": round(clamped_pitch, 2),
            "roll_deg": 0.0,
            "fovy_deg": round(fovy, 2),
        }

    # Existing camera
    pbid = int(m.cam_bodyid[cid])
    eye0 = d.cam_xpos[cid].copy()
    R0 = d.cam_xmat[cid].reshape(3, 3).copy()
    right0 = _unit(R0[:, 0])
    up0 = _unit(R0[:, 1])
    fwd0 = _unit(-R0[:, 2])
    fovy0 = float(m.cam_fovy[cid]) if float(m.cam_fovy[cid]) > 1.0 else 55.0
    # Effective origin baseline for non-ego delta clamping (defaults to current pose if caller didn't pass Round-0 state)
    eff_orig_main = (
        orig_main_cam_state
        if (not is_ego and orig_main_cam_state is not None and orig_main_cam_state.get("camera_name") == cam_name)
        else (_capture_camera_baseline_state(m, d, cam_name) if not is_ego else None)
    )

    # Special mode 1: main_cam bounded coordinate alignment against REAL t=0
    if params.get("auto_align_to_real") and not is_ego:
        eye_n, right_n, up_n, fovy_n, changed = _auto_align_main_cam_search(m, d, cid, cam_name, real_bgr, keyframe)
        if not changed:
            return {"applied": False, "reason": "main_cam_already_optimal"}
        eye_n, right_n, up_n, fovy_n = _clamp_main_cam_pose_to_origin(eye_n, right_n, up_n, fovy_n, eff_orig_main)
        _set_camera_world_pose_in_xml(cam_el, pbid, d, eye_n, right_n, up_n, fovy_n, root=root)
        pitch_n, roll_n = _camera_pitch_and_roll_deg(np.column_stack([right_n, up_n, np.cross(right_n, up_n)]))
        return {
            "applied": True,
            "camera_name": cam_name,
            "mode": "auto_align_to_real",
            "pitch_deg": round(pitch_n, 2),
            "roll_deg": round(roll_n, 2),
            "fovy_deg": round(fovy_n, 2),
        }

    # Special mode 2: ego camera aim_at_workspace with 0-deg horizon roll
    if params.get("aim_at_workspace") and is_ego:
        focus = _compute_workspace_focus_point(m, d, protection)
        dpos = np.array(params.get("dpos_m") or [0.0, 0.0, 0.0], dtype=np.float64)
        eye_n = eye0 + R0 @ dpos
        fwd_w = _unit(focus - eye_n)
        horiz = math.hypot(float(fwd_w[0]), float(fwd_w[1]))
        pitch_deg = math.degrees(math.atan2(float(fwd_w[2]), max(1e-6, horiz)))
        if "target_pitch_deg" in params:
            pitch_deg = float(params["target_pitch_deg"])
        else:
            pitch_deg = float(np.clip(pitch_deg + float(params.get("dpitch_deg", 0.0)), EGO_CAM_PITCH_RANGE[0], EGO_CAM_PITCH_RANGE[1]))
        horiz_dir = _align_ego_horiz_to_torso(m, d, protection, np.array([fwd_w[0], fwd_w[1], 0.0], dtype=np.float64))
        if abs(float(params.get("dyaw_deg", 0.0))) > 1e-6:
            horiz_dir = _unit(_rot_z(math.radians(float(params["dyaw_deg"]))) @ horiz_dir)
        p_rad = math.radians(pitch_deg)
        fwd_n = _unit(math.cos(p_rad) * horiz_dir + math.sin(p_rad) * _WORLD_UP)
        right_n, up_n = _world_dir_to_zero_roll_axes(fwd_n)
        fovy_n = float(params.get("target_fovy_deg", fovy0 + float(params.get("dfovy_deg", 0.0))))
        fovy_n = float(np.clip(max(fovy_n, 68.0), EGO_CAM_FOVY_RANGE[0], EGO_CAM_FOVY_RANGE[1]))
        _set_camera_world_pose_in_xml(cam_el, pbid, d, eye_n, right_n, up_n, fovy_n, root=root)
        return {
            "applied": True,
            "camera_name": cam_name,
            "mode": "aim_at_workspace",
            "pitch_deg": round(pitch_deg, 2),
            "roll_deg": 0.0,
            "fovy_deg": round(fovy_n, 2),
        }

    # General bounded delta mode
    dpitch = float(params.get("dpitch_deg", 0.0))
    dyaw = float(params.get("dyaw_deg", 0.0))
    dfovy = float(params.get("dfovy_deg", 0.0))
    dpos = np.array(params.get("dpos_m") or [0.0, 0.0, 0.0], dtype=np.float64)
    enforce_zero_roll = bool(params.get("enforce_zero_roll", is_ego))

    eye_n = eye0 + R0 @ dpos
    R_yaw = _rot_z(math.radians(dyaw))
    r1 = _unit(R_yaw @ right0)
    u1 = _unit(R_yaw @ up0)
    f1 = _unit(R_yaw @ fwd0)

    if "target_pitch_deg" in params:
        tp = float(params["target_pitch_deg"])
        if not is_ego and eff_orig_main is not None:
            orig_p = float(eff_orig_main["pitch_deg"])
            tp = float(np.clip(tp, orig_p - MAIN_CAM_MAX_DPITCH_DEG, orig_p + MAIN_CAM_MAX_DPITCH_DEG))
        h_dir = _unit(np.array([f1[0], f1[1], 0.0], dtype=np.float64), fallback=np.array([0.0, 1.0, 0.0]))
        p_rad = math.radians(tp)
        f2 = _unit(math.cos(p_rad) * h_dir + math.sin(p_rad) * _WORLD_UP)
        if enforce_zero_roll:
            r2, u2 = _world_dir_to_zero_roll_axes(f2, fallback_right=r1)
        else:
            c_ang = float(np.clip(np.dot(f1, f2), -1.0, 1.0))
            ax = np.cross(f1, f2)
            ax_n = float(np.linalg.norm(ax))
            if ax_n > 1e-9:
                R_fix = _axis_angle_rot(ax / ax_n, math.acos(c_ang))
                r2 = _unit(R_fix @ r1)
                u2 = _unit(R_fix @ u1)
            else:
                r2, u2 = r1, u1
    else:
        R_pit = _axis_angle_rot(r1, math.radians(dpitch))
        r2 = _unit(R_pit @ r1)
        u2 = _unit(R_pit @ u1)
        f2 = _unit(R_pit @ f1)
        if enforce_zero_roll:
            r2, u2 = _world_dir_to_zero_roll_axes(f2, fallback_right=r2)

    raw_fovy_n = float(params.get("target_fovy_deg", fovy0 + dfovy))
    if is_ego:
        fovy_n = float(np.clip(raw_fovy_n, EGO_CAM_FOVY_RANGE[0], EGO_CAM_FOVY_RANGE[1]))
    else:
        eye_n, r2, u2, fovy_n = _clamp_main_cam_pose_to_origin(eye_n, r2, u2, raw_fovy_n, eff_orig_main)
    _set_camera_world_pose_in_xml(cam_el, pbid, d, eye_n, r2, u2, fovy_n, root=root)
    pitch_n, roll_n = _camera_pitch_and_roll_deg(np.column_stack([r2, u2, np.cross(r2, u2)]))
    return {
        "applied": True,
        "camera_name": cam_name,
        "mode": "bounded_delta",
        "pitch_deg": round(pitch_n, 2),
        "roll_deg": round(roll_n, 2),
        "fovy_deg": round(fovy_n, 2),
    }


def apply_remove_phantom_duplicate_furniture(
    root: ET.Element,
    m: mj.MjModel,
    protection: SceneProtection,
    params: dict[str, Any],
    *,
    allowed_phantom_names: set[str] | frozenset[str] | None = None,
) -> dict[str, Any]:
    """Remove or hide ONLY verified phantom duplicate furniture; HARD SAFETY GUARD rejects all others.

    Fail-closed invariant (P0 #1):
      Every target MUST be BOTH:
        1. A verified member of `allowed_phantom_names` (derived strictly from current round's
           `diag["phantom_tables"]` / `diag["phantom_furniture_candidates"]`), AND
        2. Unprotected by ALL hard safety guards (robot, targets, containers, floor, supports).
      Any arbitrary non-phantom static object is unconditionally rejected (neither removed nor
      hidden/collision-disabled!).
    """
    wb = root.find("worldbody")
    if wb is None:
        return {"applied": False, "reason": "missing_worldbody", "removed": [], "blocked": []}

    requested = list(dict.fromkeys(str(x) for x in (params.get("target_names") or [])))
    mode = str(params.get("mode") or "remove")
    verified_set = set(allowed_phantom_names) if allowed_phantom_names is not None else set()
    removed: list[str] = []
    blocked: list[dict[str, str]] = []

    def _protection_reason_for_body(bname: str, b_el: ET.Element) -> str | None:
        bid = mj.mj_name2id(m, mj.mjtObj.mjOBJ_BODY, bname)
        if bid == 0:
            return "worldbody_protected"
        if bid > 0:
            sub = _body_subtree(_body_children_map(m), bid)
            if sub & protection.robot_body_ids:
                return "robot_body_protected"
            if sub & protection.free_body_ids:
                return "free_target_body_protected"
            if sub & protection.flex_body_ids:
                return "flex_body_protected"
            if sub & protection.container_body_ids:
                return "container_body_protected"
            if sub & protection.supporting_body_ids:
                return "supporting_body_protected"
            if sub & protection.protected_body_ids:
                return "protected_body"
            for gi in range(m.ngeom):
                if int(m.geom_bodyid[gi]) in sub and gi in protection.protected_geom_ids:
                    return "contains_protected_geom"
        # Extra static XML defense-in-depth checks
        if b_el.find(".//freejoint") is not None or b_el.find(".//joint") is not None:
            return "xml_joint_or_freejoint_protected"
        if _SHELL_NAME_RE.search(bname) or _CONTAINER_NAME_RE.search(bname) or _NON_TABLE_PROP_RE.search(bname):
            return "xml_shell_container_or_prop_protected"
        return None

    def _protection_reason_for_geom(gname: str, g_el: ET.Element) -> str | None:
        gid = mj.mj_name2id(m, mj.mjtObj.mjOBJ_GEOM, gname)
        if gid >= 0:
            bid = int(m.geom_bodyid[gid])
            if bid > 0:
                if bid in protection.protected_body_ids:
                    return "geom_belongs_to_protected_body"
            if gid in protection.floor_geom_ids:
                return "floor_geom_protected"
            if gid in protection.supporting_geom_ids:
                return "supporting_geom_protected"
            if gid in protection.protected_geom_ids:
                return "protected_geom"
        if (g_el.get("type") or "").lower() == "plane" or _FLOOR_NAME_RE.search(gname) or _SHELL_NAME_RE.search(gname) or _NON_TABLE_PROP_RE.search(gname):
            return "xml_floor_shell_or_prop_protected"
        return None

    for name in requested:
        # Check direct worldbody child bodies first
        matched_body = None
        for b in list(wb.findall("body")):
            if (b.get("name") or "") == name:
                matched_body = b
                break
        if matched_body is not None:
            reason = _protection_reason_for_body(name, matched_body)
            if reason is not None:
                blocked.append({"name": name, "reason": f"safety_guard_blocked:{reason}"})
                continue
            if name not in verified_set:
                blocked.append({"name": name, "reason": "safety_guard_blocked:not_verified_phantom_candidate"})
                continue
            if mode == "hide":
                for g in matched_body.findall(".//geom"):
                    g.set("group", "4")
                    g.set("contype", "0")
                    g.set("conaffinity", "0")
            else:
                wb.remove(matched_body)
            removed.append(name)
            continue

        # Check any nested body (must be rejected if protected or non-phantom!)
        nested_body = _find_body_elem(root, name)
        if nested_body is not None and nested_body is not wb:
            reason = _protection_reason_for_body(name, nested_body) or "nested_body_protected"
            blocked.append({"name": name, "reason": f"safety_guard_blocked:{reason}"})
            continue

        # Check direct worldbody geoms
        matched_geom = None
        for g in list(wb.findall("geom")):
            if (g.get("name") or "") == name:
                matched_geom = g
                break
        if matched_geom is not None:
            reason = _protection_reason_for_geom(name, matched_geom)
            if reason is not None:
                blocked.append({"name": name, "reason": f"safety_guard_blocked:{reason}"})
                continue
            if name not in verified_set:
                blocked.append({"name": name, "reason": "safety_guard_blocked:not_verified_phantom_candidate"})
                continue
            if mode == "hide":
                matched_geom.set("group", "4")
                matched_geom.set("contype", "0")
                matched_geom.set("conaffinity", "0")
            else:
                wb.remove(matched_geom)
            removed.append(name)
            continue

        # Check geom inside a body (never allow ripping individual geoms out of bodies)
        for g in root.findall(".//geom"):
            if (g.get("name") or "") == name:
                reason = _protection_reason_for_geom(name, g) or "non_worldbody_geom_protected"
                blocked.append({"name": name, "reason": f"safety_guard_blocked:{reason}"})
                break
        else:
            blocked.append({"name": name, "reason": "not_found"})

    return {
        "applied": len(removed) > 0,
        "removed": removed,
        "blocked": blocked,
        "mode": mode,
    }


def apply_adjust_lighting_and_exposure(
    root: ET.Element,
    m: mj.MjModel,
    params: dict[str, Any],
) -> dict[str, Any]:
    """Tune scene lights, headlight, ambient/diffuse balance, and color temperature (pure visual)."""
    exp = float(params["exposure_scale"])
    ct = [float(x) for x in params["color_temp_rgb"]]
    amb_boost = float(params["ambient_boost"])
    spec_scale = float(params["specular_scale"])
    shadow_soften = bool(params.get("shadow_soften", False))

    default_elems = {el for d_el in root.findall(".//default") for el in d_el.iter()}
    lights = [el for el in root.findall(".//light") if el not in default_elems]

    edited_lights = 0
    for l_el in lights:
        # Skip narrow accent colored LEDs
        diff = _parse_floats(l_el.get("diffuse"))
        if diff is not None and len(diff) == 3:
            pk, mn = max(diff), min(diff)
            if pk > 0.05 and (pk - mn) / max(pk, 1e-6) > 0.35:
                continue
            scaled = [
                float(np.clip(diff[i] * exp * ct[i], 0.02, 0.92)) if diff[i] > 1e-4 else 0.0
                for i in range(3)
            ]
            l_el.set("diffuse", _fmt_vec(scaled, 4))
            edited_lights += 1
        amb = _parse_floats(l_el.get("ambient"))
        if amb is not None and len(amb) == 3:
            if max(amb) > 1e-4 or amb_boost > 0.02:
                scaled_a = [
                    float(np.clip((amb[i] * exp + max(0.0, amb_boost * 0.25)) * ct[i], 0.0, 0.45))
                    for i in range(3)
                ]
                l_el.set("ambient", _fmt_vec(scaled_a, 4))
        spec = _parse_floats(l_el.get("specular"))
        if spec is not None and len(spec) == 3:
            scaled_s = [float(np.clip(spec[i] * spec_scale, 0.0, 0.35)) for i in range(3)]
            l_el.set("specular", _fmt_vec(scaled_s, 4))
        elif spec_scale < 0.85:
            l_el.set("specular", _fmt_vec([0.08 * spec_scale] * 3, 4))

    # Headlight balance
    vis = root.find("visual")
    if vis is None:
        vis = ET.SubElement(root, "visual")
    hl = vis.find("headlight")
    if hl is None:
        hl = ET.SubElement(vis, "headlight", {
            "ambient": "0.18 0.18 0.18",
            "diffuse": "0.28 0.28 0.28",
            "specular": "0.05 0.05 0.05",
        })
    hl_diff = _parse_floats(hl.get("diffuse")) or [0.25, 0.25, 0.25]
    hl_amb = _parse_floats(hl.get("ambient")) or [0.15, 0.15, 0.15]
    hl_spec = _parse_floats(hl.get("specular")) or [0.05, 0.05, 0.05]
    if len(hl_diff) == 3:
        new_d = [float(np.clip(hl_diff[i] * (0.5 + 0.5 * exp) * ct[i], 0.08, 0.65)) for i in range(3)]
        hl.set("diffuse", _fmt_vec(new_d, 4))
    if len(hl_amb) == 3:
        new_a = [float(np.clip((hl_amb[i] * (0.6 + 0.4 * exp) + amb_boost * 0.5) * ct[i], 0.06, 0.42)) for i in range(3)]
        hl.set("ambient", _fmt_vec(new_a, 4))
    if len(hl_spec) == 3:
        new_s = [float(np.clip(hl_spec[i] * spec_scale, 0.0, 0.20)) for i in range(3)]
        hl.set("specular", _fmt_vec(new_s, 4))

    # Optional soft non-shadow-casting fill light if shadow_soften requested and under OpenGL 7-light budget
    added_fill = False
    if shadow_soften:
        wb = root.find("worldbody")
        existing_fill = any((el.get("name") or "") == "s2sr_soft_fill" for el in lights)
        if wb is not None and not existing_fill and len(lights) < MAX_WORLD_LIGHTS:
            fill_d = [float(np.clip(0.18 * ct[i], 0.08, 0.30)) for i in range(3)]
            fill_a = [float(np.clip(0.06 * ct[i], 0.02, 0.14)) for i in range(3)]
            ET.SubElement(wb, "light", {
                "name": "s2sr_soft_fill",
                "directional": "true",
                "castshadow": "false",
                "dir": "0.15 0.20 -0.96",
                "diffuse": _fmt_vec(fill_d, 4),
                "ambient": _fmt_vec(fill_a, 4),
                "specular": "0.02 0.02 0.02",
            })
            added_fill = True
        elif existing_fill:
            for l_el in lights:
                if (l_el.get("name") or "") == "s2sr_soft_fill":
                    l_el.set("castshadow", "false")

    return {
        "applied": True,
        "edited_lights": edited_lights,
        "added_soft_fill": added_fill,
        "exposure_scale": exp,
        "color_temp_rgb": ct,
        "ambient_boost": amb_boost,
        "specular_scale": spec_scale,
    }


def apply_patch_surface_appearance(
    root: ET.Element,
    m: mj.MjModel,
    protection: SceneProtection,
    diagnostics: dict[str, Any],
    params: dict[str, Any],
) -> dict[str, Any]:
    """Patch visual-only material/geom albedo & roughness for tabletop/wall/floor (ZERO physics edits)."""
    role = str(params["surface_role"])
    blend = float(params["blend_weight"])
    sp_info = (diagnostics.get("surface_patches") or {}).get(
        "table" if role == "tabletop" else role, {}
    )

    target_rgb = params.get("target_rgb")
    if (target_rgb is None or params.get("auto_from_real")) and sp_info.get("visible") and sp_info.get("real_rgb"):
        target_rgb = [float(x) for x in sp_info["real_rgb"]]
    if target_rgb is None:
        if role == "wall":
            target_rgb = (diagnostics.get("surface_patches") or {}).get("real_border_wall_rgb") or [0.84, 0.85, 0.84]
        elif role == "floor":
            target_rgb = (diagnostics.get("surface_patches") or {}).get("real_border_floor_rgb") or [0.72, 0.72, 0.70]
        else:
            return {"applied": False, "reason": f"no_target_rgb_for_{role}"}
    target_rgb = [float(np.clip(x, 0.05, 0.96)) for x in target_rgb]
    sim_obs_rgb = [float(x) for x in sp_info["sim_rgb"]] if (sp_info.get("visible") and sp_info.get("sim_rgb")) else None

    # Find materials used ONLY by matching static role geoms (NEVER shared with robot/free targets!)
    forbidden_mat_ids: set[int] = set()
    role_mat_ids: set[int] = set()
    role_pure_visual_geom_names: list[str] = []

    for gi in range(m.ngeom):
        bi = int(m.geom_bodyid[gi])
        mid = int(m.geom_matid[gi])
        if bi in protection.robot_body_ids or bi in protection.free_body_ids or bi in protection.flex_body_ids or bi in protection.container_body_ids:
            if mid >= 0:
                forbidden_mat_ids.add(mid)
            continue

        gn = (mj.mj_id2name(m, mj.mjtObj.mjOBJ_GEOM, gi) or "").lower()
        bn = (mj.mj_id2name(m, mj.mjtObj.mjOBJ_BODY, bi) or "").lower()
        is_match = False
        if role == "tabletop":
            aabb = protection.geom_aabbs.get(gi)
            if (
                gi not in protection.floor_geom_ids
                and not _SHELL_NAME_RE.search(gn)
                and (
                    (gi in protection.supporting_geom_ids and aabb is not None and float(aabb[1][2]) >= 0.30 and max(float(aabb[1][0] - aabb[0][0]), float(aabb[1][1] - aabb[0][1])) >= 0.25)
                    or (_TABLE_NAME_RE.search(gn) and any(k in gn for k in ("top", "desk", "breadboard", "surface", "slab")))
                )
            ):
                is_match = True
        elif role == "wall":
            if ("wall" in gn or "dado" in gn or "backdrop" in gn or "partition" in gn) and "floor" not in gn:
                is_match = True
        elif role == "floor":
            if gi in protection.floor_geom_ids or "floor" in gn or "carpet" in gn or "rf_floor" in gn:
                is_match = True

        if is_match:
            if mid >= 0:
                role_mat_ids.add(mid)
            elif int(m.geom_contype[gi]) == 0 and int(m.geom_conaffinity[gi]) == 0:
                orig_gn = mj.mj_id2name(m, mj.mjtObj.mjOBJ_GEOM, gi)
                if orig_gn:
                    role_pure_visual_geom_names.append(orig_gn)

    safe_mat_names = {
        mj.mj_id2name(m, mj.mjtObj.mjOBJ_MATERIAL, mid)
        for mid in (role_mat_ids - forbidden_mat_ids)
        if mj.mj_id2name(m, mj.mjtObj.mjOBJ_MATERIAL, mid)
    }

    default_elems = {el for d_el in root.findall(".//default") for el in d_el.iter()}
    edited_mats: list[str] = []
    for mat_el in root.findall(".//asset/material"):
        if mat_el in default_elems:
            continue
        mn = mat_el.get("name") or ""
        if mn not in safe_mat_names:
            continue
        cur_rgba = _parse_floats(mat_el.get("rgba")) or [1.0, 1.0, 1.0, 1.0]
        if len(cur_rgba) == 3:
            cur_rgba = cur_rgba + [1.0]
        has_tex = bool(mat_el.get("texture"))
        if has_tex and sim_obs_rgb is not None:
            # Multiplicative albedo correction for textured materials
            new_rgb = []
            for i in range(3):
                ratio = (target_rgb[i] + 0.03) / max(sim_obs_rgb[i] + 0.03, 0.05)
                ratio_blended = 1.0 + blend * (float(np.clip(ratio, 0.50, 1.65)) - 1.0)
                new_rgb.append(float(np.clip(cur_rgba[i] * ratio_blended, 0.10, 1.0)))
        else:
            new_rgb = [
                float(np.clip(cur_rgba[i] * (1.0 - blend) + target_rgb[i] * blend, 0.06, 0.98))
                for i in range(3)
            ]
        mat_el.set("rgba", _fmt_vec([new_rgb[0], new_rgb[1], new_rgb[2], cur_rgba[3]], 4))
        for attr in ("specular", "shininess", "reflectance"):
            if attr in params and params[attr] is not None:
                mat_el.set(attr, f"{float(params[attr]):.4f}")
        edited_mats.append(mn)

    edited_geoms: list[str] = []
    if role_pure_visual_geom_names:
        for g_el in root.findall(".//geom"):
            if g_el in default_elems:
                continue
            gn = g_el.get("name") or ""
            if gn not in role_pure_visual_geom_names:
                continue
            # Double-check pure-visual guard
            if g_el.get("contype") != "0" or g_el.get("conaffinity") != "0":
                continue
            cur_rgba = _parse_floats(g_el.get("rgba")) or [0.7, 0.7, 0.7, 1.0]
            if len(cur_rgba) == 3:
                cur_rgba = cur_rgba + [1.0]
            new_rgb = [
                float(np.clip(cur_rgba[i] * (1.0 - blend) + target_rgb[i] * blend, 0.06, 0.98))
                for i in range(3)
            ]
            g_el.set("rgba", _fmt_vec([new_rgb[0], new_rgb[1], new_rgb[2], cur_rgba[3]], 4))
            edited_geoms.append(gn)

    return {
        "applied": bool(edited_mats or edited_geoms),
        "surface_role": role,
        "target_rgb": [round(x, 4) for x in target_rgb],
        "edited_materials": edited_mats,
        "edited_pure_visual_geoms": edited_geoms,
    }


def _collect_xml_element_names(root: ET.Element) -> set[str]:
    """Return all named elements (`geom`, `material`, `texture`, `body`, `light`) present in `root`."""
    out: set[str] = set()
    for el in root.iter():
        nm = el.get("name")
        if nm:
            out.add(nm)
    return out


def apply_add_enclosure_walls(
    root: ET.Element,
    m: mj.MjModel,
    d: mj.MjData,
    protection: SceneProtection,
    diagnostics: dict[str, Any],
    params: dict[str, Any],
    *,
    owned_enclosure_names: set[str] | None = None,
    baseline_xml_names: set[str] | frozenset[str] | None = None,
) -> dict[str, Any]:
    """Add clean matte visual-only enclosure walls + ceiling + floor backdrop strictly outside workspace & cameras.

    Provenance invariant (P0 #3):
      Cleanup ONLY removes elements explicitly tracked in `owned_enclosure_names` that are NOT in
      `baseline_xml_names` and (for geoms) are verified non-collidable (`contype=='0' and conaffinity=='0'`)
      and unprotected — pre-existing user/floor geometry is NEVER deleted even if named `s2sr_enclosure_*`.
    """
    wb = root.find("worldbody")
    if wb is None:
        return {"applied": False, "reason": "missing_worldbody"}

    margin = float(params.get("margin_m", 1.25))
    sp = diagnostics.get("surface_patches") or {}
    wall_rgb = params.get("wall_rgb") or sp.get("real_border_wall_rgb") or [0.84, 0.85, 0.84]
    floor_rgb = params.get("floor_rgb") or sp.get("real_border_floor_rgb") or [0.72, 0.72, 0.70]
    ceil_rgb = [min(0.95, float(c) + 0.06) for c in wall_rgb]

    # Compute full non-shell workspace + camera bounding box so walls NEVER clip or collide with anything
    lo = np.array([-0.8, -0.8, 0.0], dtype=np.float64)
    hi = np.array([0.8, 0.8, 1.8], dtype=np.float64)
    for gi, (g_lo, g_hi) in protection.geom_aabbs.items():
        if gi in protection.floor_geom_ids:
            continue
        gn = (mj.mj_id2name(m, mj.mjtObj.mjOBJ_GEOM, gi) or "").lower()
        if _SHELL_NAME_RE.search(gn):
            continue
        lo = np.minimum(lo, g_lo)
        hi = np.maximum(hi, g_hi)
    for ci in range(m.ncam):
        cp = np.asarray(d.cam_xpos[ci], dtype=np.float64)
        if np.all(np.isfinite(cp)):
            lo = np.minimum(lo, cp - 0.35)
            hi = np.maximum(hi, cp + 0.35)

    x_min, x_max = float(lo[0]) - margin, float(hi[0]) + margin
    y_min, y_max = float(lo[1]) - margin, float(hi[1]) + margin
    z_floor = min(0.0, float(lo[2]))
    z_ceil = max(2.85, float(hi[2]) + 0.90)

    cx = 0.5 * (x_min + x_max)
    cy = 0.5 * (y_min + y_max)
    hx = max(1.8, 0.5 * (x_max - x_min))
    hy = max(1.8, 0.5 * (y_max - y_min))
    hz = 0.5 * (z_ceil - z_floor)
    cz = 0.5 * (z_ceil + z_floor)
    thick = 0.03

    base_names = set(baseline_xml_names) if baseline_xml_names is not None else _collect_xml_element_names(root)
    owned = set(owned_enclosure_names) if owned_enclosure_names is not None else set()

    asset = root.find("asset")
    if asset is None:
        asset = ET.SubElement(root, "asset")

    # Provenance-gated cleanup: remove ONLY elements created by THIS run (never baseline elements or colliders!)
    for old_el in list(asset):
        nm = old_el.get("name") or ""
        if nm and nm in owned and nm not in base_names:
            asset.remove(old_el)
    for old_g in list(wb.findall("geom")):
        nm = old_g.get("name") or ""
        if (
            nm
            and nm in owned
            and nm not in base_names
            and old_g.get("contype") == "0"
            and old_g.get("conaffinity") == "0"
            and nm not in protection.protected_geom_names
        ):
            wb.remove(old_g)

    # Choose a guaranteed non-colliding name prefix that never clashes with any existing baseline element
    existing_all = _collect_xml_element_names(root) | base_names
    prefix = "s2sr_enclosure_"
    if any(nm.startswith(prefix) for nm in existing_all):
        prefix = f"s2sr_encl_{uuid.uuid4().hex[:8]}_"

    wall_mat_nm = f"{prefix}wall_mat"
    ceil_mat_nm = f"{prefix}ceil_mat"
    floor_mat_nm = f"{prefix}floor_mat"
    skybox_nm = f"{prefix}skybox"

    created_names: list[str] = [wall_mat_nm, ceil_mat_nm, floor_mat_nm]
    ET.SubElement(asset, "material", {
        "name": wall_mat_nm,
        "rgba": _fmt_vec([wall_rgb[0], wall_rgb[1], wall_rgb[2], 1.0], 4),
        "specular": "0.03",
        "shininess": "0.06",
        "reflectance": "0.0",
    })
    ET.SubElement(asset, "material", {
        "name": ceil_mat_nm,
        "rgba": _fmt_vec([ceil_rgb[0], ceil_rgb[1], ceil_rgb[2], 1.0], 4),
        "specular": "0.02",
        "shininess": "0.05",
        "reflectance": "0.0",
    })
    ET.SubElement(asset, "material", {
        "name": floor_mat_nm,
        "rgba": _fmt_vec([floor_rgb[0], floor_rgb[1], floor_rgb[2], 1.0], 4),
        "specular": "0.04",
        "shininess": "0.08",
        "reflectance": "0.0",
    })
    has_skybox = any(t.get("type") == "skybox" for t in asset.findall("texture"))
    if not has_skybox:
        ET.SubElement(asset, "texture", {
            "name": skybox_nm,
            "type": "skybox",
            "builtin": "gradient",
            "rgb1": _fmt_vec(ceil_rgb, 4),
            "rgb2": _fmt_vec(wall_rgb, 4),
            "width": "128",
            "height": "128",
        })
        created_names.append(skybox_nm)

    wall_specs = [
        (f"{prefix}wall_back", [cx, y_max + thick, cz], [hx + thick, thick, hz], wall_mat_nm),
        (f"{prefix}wall_front", [cx, y_min - thick, cz], [hx + thick, thick, hz], wall_mat_nm),
        (f"{prefix}wall_left", [x_min - thick, cy, cz], [thick, hy + thick, hz], wall_mat_nm),
        (f"{prefix}wall_right", [x_max + thick, cy, cz], [thick, hy + thick, hz], wall_mat_nm),
        (f"{prefix}ceiling", [cx, cy, z_ceil + thick], [hx + thick, hy + thick, thick], ceil_mat_nm),
        (f"{prefix}floor_pad", [cx, cy, z_floor - 0.025], [hx + thick, hy + thick, 0.02], floor_mat_nm),
    ]
    for gname, gpos, gsize, gmat in wall_specs:
        ET.SubElement(wb, "geom", {
            "name": gname,
            "type": "box",
            "pos": _fmt_vec(gpos, 4),
            "size": _fmt_vec(gsize, 4),
            "material": gmat,
            "contype": "0",
            "conaffinity": "0",
            "group": "2",
        })
        created_names.append(gname)

    # Guard visual/map/@znear so enlarged room extent never increases near-clip plane > 0.045m
    vis = root.find("visual")
    if vis is None:
        vis = ET.SubElement(root, "visual")
    vmap = vis.find("map")
    if vmap is None:
        vmap = ET.SubElement(vis, "map")
    est_extent = max(
        float(m.stat.extent) * 1.4,
        2.5 * math.sqrt((2.0 * hx) ** 2 + (2.0 * hy) ** 2 + (2.0 * hz) ** 2),
        18.0,
    )
    safe_znear = min(0.0022, (MAX_NEAR_CLIP_M * 0.55) / max(est_extent, 1.0))
    cur_znear = _finite_float(vmap.get("znear"))
    if cur_znear is None or cur_znear * est_extent > MAX_NEAR_CLIP_M * 0.70:
        vmap.set("znear", f"{safe_znear:.6f}")

    return {
        "applied": True,
        "prefix": prefix,
        "created_enclosure_names": created_names,
        "room_bounds_xy": [round(x_min, 3), round(x_max, 3), round(y_min, 3), round(y_max, 3)],
        "room_z": [round(z_floor, 3), round(z_ceil, 3)],
        "wall_rgb": [round(float(x), 4) for x in wall_rgb],
        "floor_rgb": [round(float(x), 4) for x in floor_rgb],
    }


def apply_action_list_to_xml(
    src_xml: Path,
    dst_xml: Path,
    m: mj.MjModel,
    d: mj.MjData,
    protection: SceneProtection,
    diagnostics: dict[str, Any],
    real_bgr: np.ndarray,
    keyframe: str,
    actions: list[dict[str, Any]],
    *,
    orig_main_cam_state: dict[str, Any] | None = None,
    owned_enclosure_names: set[str] | None = None,
    baseline_xml_names: set[str] | frozenset[str] | None = None,
) -> tuple[bool, list[dict[str, Any]]]:
    """Apply validated actions onto a fresh XML copy and atomically write `dst_xml`."""
    tree = ET.parse(src_xml)
    root = tree.getroot()
    results: list[dict[str, Any]] = []
    any_applied = False

    # Verified phantom candidate names from THIS round's diagnostics (fail-closed P0 #1)
    phantom_list = diagnostics.get("phantom_tables")
    if phantom_list is None:
        phantom_list = diagnostics.get("phantom_furniture_candidates") or []
    allowed_phantom_names: set[str] = {
        str(nm)
        for cand in phantom_list
        if isinstance(cand, Mapping)
        for nm in (cand.get("target_names") or [])
        if isinstance(nm, str) and nm
    }
    local_owned = set(owned_enclosure_names) if owned_enclosure_names is not None else set()

    for act_item in actions:
        act = act_item["action"]
        params = act_item["params"]
        if act == "adjust_camera_pose":
            res = apply_adjust_camera_pose(
                root, m, d, protection, real_bgr, keyframe, params,
                orig_main_cam_state=orig_main_cam_state,
            )
        elif act == "remove_phantom_duplicate_furniture":
            res = apply_remove_phantom_duplicate_furniture(
                root, m, protection, params,
                allowed_phantom_names=allowed_phantom_names,
            )
        elif act == "adjust_lighting_and_exposure":
            res = apply_adjust_lighting_and_exposure(root, m, params)
        elif act == "patch_surface_appearance":
            res = apply_patch_surface_appearance(root, m, protection, diagnostics, params)
        elif act == "add_enclosure_walls":
            res = apply_add_enclosure_walls(
                root, m, d, protection, diagnostics, params,
                owned_enclosure_names=local_owned,
                baseline_xml_names=baseline_xml_names,
            )
            if res.get("applied"):
                local_owned.update(res.get("created_enclosure_names") or ())
        else:
            res = {"applied": False, "reason": f"unknown_action:{act}"}
        res["action"] = act
        results.append(res)
        if res.get("applied"):
            any_applied = True

    if any_applied:
        xml_bytes = ET.tostring(root, encoding="utf-8", xml_declaration=True)
        _atomic_write_bytes(dst_xml, xml_bytes)
    return any_applied, results


# ============================================================================
# Atomic Transactional Physics Gate (0 warnings + 0.5s settle)
# ============================================================================

def _validate_control_params(
    *,
    settle_seconds: float,
    max_penetration_mm: float,
    max_body_disp_mm: float,
    min_improvement: float = DEFAULT_MIN_IMPROVEMENT,
    target_score: float = DEFAULT_TARGET_SCORE,
    max_rounds: int = DEFAULT_MAX_ROUNDS,
    render_size: tuple[int, int] = (480, 360),
    vlm_timeout_s: float = DEFAULT_VLM_TIMEOUT_S,
) -> dict[str, Any]:
    """Fail-closed validation of all loop and physics gate control parameters (rejects NaN/bool/invalid)."""
    def _req_float(name: str, val: Any, lo: float, hi: float, *, inclusive_lo: bool = True) -> float:
        if isinstance(val, bool) or not isinstance(val, (int, float, np.integer, np.floating)):
            raise ValueError(f"{name} must be a finite float, got {val!r}")
        fv = float(val)
        if not math.isfinite(fv):
            raise ValueError(f"{name} must be finite, got {val!r}")
        if (fv < lo if inclusive_lo else fv <= lo) or fv > hi:
            op = ">=" if inclusive_lo else ">"
            raise ValueError(f"{name} must satisfy {op} {lo} and <= {hi}, got {fv!r}")
        return fv

    if isinstance(max_rounds, bool) or not isinstance(max_rounds, (int, np.integer)):
        raise ValueError(f"max_rounds must be an int in [1, 8], got {max_rounds!r}")
    mr = int(max_rounds)
    if not (1 <= mr <= 8):
        raise ValueError(f"max_rounds must be in [1, 8], got {mr!r}")

    if not (isinstance(render_size, (tuple, list)) and len(render_size) == 2):
        raise ValueError(f"render_size must be a 2-tuple of ints, got {render_size!r}")
    rw_raw, rh_raw = render_size
    if isinstance(rw_raw, bool) or isinstance(rh_raw, bool) or not isinstance(rw_raw, (int, np.integer)) or not isinstance(rh_raw, (int, np.integer)):
        raise ValueError(f"render_size elements must be ints, got {render_size!r}")
    rw, rh = int(rw_raw), int(rh_raw)
    if not (64 <= rw <= 2048 and 64 <= rh <= 2048):
        raise ValueError(f"render_size dimensions must be in [64, 2048], got {(rw, rh)!r}")

    return {
        "settle_seconds": _req_float("settle_seconds", settle_seconds, 0.1, 30.0, inclusive_lo=True),
        "max_penetration_mm": _req_float("max_penetration_mm", max_penetration_mm, 0.0, DEFAULT_MAX_PENETRATION_MM, inclusive_lo=False),
        "max_body_disp_mm": _req_float("max_body_disp_mm", max_body_disp_mm, 0.0, DEFAULT_MAX_BODY_DISP_MM, inclusive_lo=False),
        "min_improvement": _req_float("min_improvement", min_improvement, 0.0, 1.0, inclusive_lo=True),
        "target_score": _req_float("target_score", target_score, 0.0, 1.0, inclusive_lo=False),
        "max_rounds": mr,
        "render_size": (rw, rh),
        "vlm_timeout_s": _req_float("vlm_timeout_s", vlm_timeout_s, 0.01, 600.0, inclusive_lo=True),
    }


def _rot_angle_deg(R_a: np.ndarray, R_b: np.ndarray) -> float:
    tr = float(np.clip((np.trace(np.asarray(R_a, dtype=np.float64).T @ np.asarray(R_b, dtype=np.float64)) - 1.0) * 0.5, -1.0, 1.0))
    return float(math.degrees(math.acos(tr)))


def _quat_angle_deg(q_a: np.ndarray, q_b: np.ndarray) -> float:
    """Return shortest 3D rotation angle in degrees between two MuJoCo (w, x, y, z) quaternions."""
    ident = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    a = _unit(np.asarray(q_a, dtype=np.float64), fallback=ident)
    b = _unit(np.asarray(q_b, dtype=np.float64), fallback=ident)
    dot = abs(float(np.clip(np.dot(a, b), -1.0, 1.0)))
    return float(math.degrees(2.0 * math.acos(dot)))


def _run_settle_probe(
    xml_path: Path,
    keyframe: str | None,
    settle_seconds: float,
) -> dict[str, Any]:
    """Compile model (capturing warnings) and run `settle_seconds` physics settle with full invariants."""
    if isinstance(settle_seconds, bool) or not isinstance(settle_seconds, (int, float, np.integer, np.floating)):
        raise ValueError(f"settle_seconds must be a finite float >= 0.1, got {settle_seconds!r}")
    settle_s = float(settle_seconds)
    if not math.isfinite(settle_s) or settle_s < 0.1 or settle_s > 30.0:
        raise ValueError(f"settle_seconds must be finite in [0.1, 30.0], got {settle_seconds!r}")

    try:
        m, compile_warnings = _compile_model_capture_warnings(xml_path)
    except Exception as exc:
        return {"ok": False, "error": f"compile_failed:{type(exc).__name__}:{str(exc)[:220]}"}

    d = mj.MjData(m)
    resolved_kf = _reset_to_keyframe(m, d, keyframe)
    prot = analyze_scene_protection(m, d, keyframe=resolved_kf, run_contact_probe=False)

    # Record initial poses & orientations of free objects and containers
    tracked_bodies: dict[str, int] = {}
    for bi in sorted(prot.free_body_ids | prot.container_body_ids):
        nm = mj.mj_id2name(m, mj.mjtObj.mjOBJ_BODY, bi)
        if nm:
            tracked_bodies[nm] = bi

    pelvis_id = -1
    foot_bodies: dict[str, int] = {}
    for bi in sorted(prot.robot_body_ids):
        bn = mj.mj_id2name(m, mj.mjtObj.mjOBJ_BODY, bi) or ""
        bn_l = bn.lower()
        if bn_l == "pelvis" or bn_l.endswith("pelvis"):
            pelvis_id = bi
        if any(k in bn_l for k in ("ankle_roll", "foot", "base_link", "link0", "arm_link0")):
            foot_bodies[bn] = bi

    # Robot non-free joints (hinge / slide / ball) for full stance & joint stability auditing
    robot_hinges: dict[str, int] = {}
    robot_slides: dict[str, int] = {}
    robot_balls: dict[str, int] = {}
    for ji in range(m.njnt):
        bi = int(m.jnt_bodyid[ji])
        if bi not in prot.robot_body_ids:
            continue
        jt = int(m.jnt_type[ji])
        jn = mj.mj_id2name(m, mj.mjtObj.mjOBJ_JOINT, ji) or f"j{ji}"
        qadr = int(m.jnt_qposadr[ji])
        if jt == int(mj.mjtJoint.mjJNT_HINGE):
            robot_hinges[jn] = qadr
        elif jt == int(mj.mjtJoint.mjJNT_SLIDE):
            robot_slides[jn] = qadr
        elif jt == int(mj.mjtJoint.mjJNT_BALL):
            robot_balls[jn] = qadr

    init_pos = {nm: d.xpos[bi].copy() for nm, bi in tracked_bodies.items()}
    init_xmat = {nm: d.xmat[bi].reshape(3, 3).copy() for nm, bi in tracked_bodies.items()}
    init_foot_pos = {nm: d.xpos[bi].copy() for nm, bi in foot_bodies.items()}
    init_hinge_q = {jn: float(d.qpos[adr]) for jn, adr in robot_hinges.items()}
    init_slide_q = {jn: float(d.qpos[adr]) for jn, adr in robot_slides.items()}
    init_ball_q = {jn: d.qpos[adr : adr + 4].copy() for jn, adr in robot_balls.items()}
    init_pelvis = d.xpos[pelvis_id].copy() if pelvis_id > 0 else None
    init_pelvis_up = d.xmat[pelvis_id].reshape(3, 3)[:, 2].copy() if pelvis_id > 0 else None

    # Protected body masses for invariant check
    prot_masses = {
        mj.mj_id2name(m, mj.mjtObj.mjOBJ_BODY, bi): float(m.body_mass[bi])
        for bi in (prot.robot_body_ids | prot.free_body_ids | prot.container_body_ids)
        if mj.mj_id2name(m, mj.mjtObj.mjOBJ_BODY, bi)
    }

    static_ids = set(range(m.nbody)) - prot.robot_body_ids - prot.free_body_ids - prot.flex_body_ids
    dt = max(float(m.opt.timestep), 1e-4)
    n_steps = max(1, int(round(settle_s / dt)))
    u_hold = d.ctrl.copy() if m.nu > 0 else None

    max_pen_mm = 0.0
    nan_detected = False
    for _ in range(n_steps):
        if u_hold is not None:
            d.ctrl[:] = u_hold
        mj.mj_step(m, d)
        if not (np.all(np.isfinite(d.qpos)) and np.all(np.isfinite(d.qvel))):
            nan_detected = True
            break
        for ci in range(d.ncon):
            c = d.contact[ci]
            dist = float(c.dist)
            if not math.isfinite(dist):
                nan_detected = True
                break
            if dist >= 0.0:
                continue
            b1 = int(m.geom_bodyid[c.geom1]) if c.geom1 >= 0 else -1
            b2 = int(m.geom_bodyid[c.geom2]) if c.geom2 >= 0 else -1
            # Ignore internal static-static contacts on the same immutable static body
            if b1 >= 0 and b1 == b2 and b1 in static_ids:
                continue
            pen_mm = -dist * 1000.0
            if pen_mm > max_pen_mm:
                max_pen_mm = pen_mm
        if nan_detected:
            break

    runtime_warnings = int(np.sum(d.warning.number))
    end_pos = {nm: d.xpos[bi].copy() for nm, bi in tracked_bodies.items()}
    end_xmat = {nm: d.xmat[bi].reshape(3, 3).copy() for nm, bi in tracked_bodies.items()}
    end_foot_pos = {nm: d.xpos[bi].copy() for nm, bi in foot_bodies.items()}
    end_hinge_q = {jn: float(d.qpos[adr]) for jn, adr in robot_hinges.items()}
    end_slide_q = {jn: float(d.qpos[adr]) for jn, adr in robot_slides.items()}
    end_ball_q = {jn: d.qpos[adr : adr + 4].copy() for jn, adr in robot_balls.items()}

    drift_mm = {nm: float(np.linalg.norm(end_pos[nm] - init_pos[nm]) * 1000.0) for nm in tracked_bodies}
    rot_drift_deg = {nm: _rot_angle_deg(init_xmat[nm], end_xmat[nm]) for nm in tracked_bodies}
    foot_drift_mm = {nm: float(np.linalg.norm(end_foot_pos[nm] - init_foot_pos[nm]) * 1000.0) for nm in foot_bodies}
    hinge_drift_deg = {jn: abs(math.degrees(end_hinge_q[jn] - init_hinge_q[jn])) for jn in robot_hinges}
    slide_drift_mm = {jn: abs((end_slide_q[jn] - init_slide_q[jn]) * 1000.0) for jn in robot_slides}
    ball_drift_deg = {jn: _quat_angle_deg(init_ball_q[jn], end_ball_q[jn]) for jn in robot_balls}

    end_pelvis = d.xpos[pelvis_id].copy() if pelvis_id > 0 else None
    end_pelvis_up = d.xmat[pelvis_id].reshape(3, 3)[:, 2].copy() if pelvis_id > 0 else None
    pelvis_drop_mm = float((init_pelvis[2] - end_pelvis[2]) * 1000.0) if (init_pelvis is not None and end_pelvis is not None) else 0.0
    pelvis_tilt_deg = (
        math.degrees(math.acos(float(np.clip(np.dot(_unit(init_pelvis_up), _unit(end_pelvis_up)), -1.0, 1.0))))
        if (init_pelvis_up is not None and end_pelvis_up is not None)
        else 0.0
    )

    return {
        "ok": True,
        "compile_warnings": compile_warnings,
        "runtime_warnings": runtime_warnings,
        "nan_detected": nan_detected,
        "max_penetration_mm": round(max_pen_mm, 4),
        "near_clip_m": round(float(m.vis.map.znear) * float(m.stat.extent), 5),
        "tracked_end_pos": end_pos,
        "tracked_end_xmat": end_xmat,
        "tracked_drift_mm": drift_mm,
        "tracked_rot_drift_deg": rot_drift_deg,
        "max_tracked_drift_mm": round(max(drift_mm.values(), default=0.0), 4),
        "max_tracked_rot_drift_deg": round(max(rot_drift_deg.values(), default=0.0), 4),
        "foot_end_pos": end_foot_pos,
        "foot_drift_mm": foot_drift_mm,
        "max_foot_drift_mm": round(max(foot_drift_mm.values(), default=0.0), 4),
        "robot_hinge_end_q": end_hinge_q,
        "robot_slide_end_q": end_slide_q,
        "robot_ball_end_q": end_ball_q,
        "max_hinge_drift_deg": round(max(hinge_drift_deg.values(), default=0.0), 4),
        "max_slide_drift_mm": round(max(slide_drift_mm.values(), default=0.0), 4),
        "max_ball_drift_deg": round(max(ball_drift_deg.values(), default=0.0), 4),
        "pelvis_end_pos": end_pelvis,
        "pelvis_drop_mm": round(pelvis_drop_mm, 4),
        "pelvis_tilt_deg": round(pelvis_tilt_deg, 4),
        "protected_masses": prot_masses,
        "nrobot": len(prot.robot_body_ids),
        "nfree": len(prot.free_body_ids),
    }


def verify_physics_transaction(
    base_probe: dict[str, Any],
    cand_xml: Path,
    *,
    keyframe: str | None = None,
    settle_seconds: float = DEFAULT_SETTLE_SECONDS,
    max_penetration_mm: float = DEFAULT_MAX_PENETRATION_MM,
    max_body_disp_mm: float = DEFAULT_MAX_BODY_DISP_MM,
    max_target_rot_deg: float = 3.0,
) -> dict[str, Any]:
    """Fail-closed 0.5s settle physics gate enforcing strict penetration, pose/orientation, drift & stance invariants."""
    cfg = _validate_control_params(
        settle_seconds=settle_seconds,
        max_penetration_mm=max_penetration_mm,
        max_body_disp_mm=max_body_disp_mm,
    )
    if isinstance(max_target_rot_deg, bool) or not isinstance(max_target_rot_deg, (int, float, np.integer, np.floating)):
        raise ValueError(f"max_target_rot_deg must be finite positive float, got {max_target_rot_deg!r}")
    max_rot_deg = float(max_target_rot_deg)
    if not math.isfinite(max_rot_deg) or max_rot_deg <= 0.0 or max_rot_deg > 3.0:
        raise ValueError(f"max_target_rot_deg must be finite float in (0.0, 3.0], got {max_target_rot_deg!r}")

    eff_settle = cfg["settle_seconds"]
    eff_pen_cap = cfg["max_penetration_mm"]
    eff_disp_cap = cfg["max_body_disp_mm"]

    cand = _run_settle_probe(cand_xml, keyframe, eff_settle)
    if not cand.get("ok"):
        return {
            "passed": False,
            "reasons": [str(cand.get("error") or "cand_compile_failed")],
            "max_penetration_mm": float("nan"),
            "candidate_probe": {},
        }

    reasons: list[str] = []
    if len(cand["compile_warnings"]) > 0:
        reasons.append(f"compile_warnings({len(cand['compile_warnings'])})")
    if int(cand["runtime_warnings"]) > 0:
        reasons.append(f"runtime_warnings({cand['runtime_warnings']})")
    if cand["nan_detected"]:
        reasons.append("nan_detected")

    # Strict hard penetration cap <= max_penetration_mm (NEVER grandfathers unsafe baselines!)
    cand_pen = float(cand["max_penetration_mm"])
    if not math.isfinite(cand_pen) or cand_pen > eff_pen_cap:
        reasons.append(f"max_penetration_exceeded({cand_pen:.3f}mm>{eff_pen_cap:.2f}mm)")

    if float(cand["near_clip_m"]) > MAX_NEAR_CLIP_M and float(cand["near_clip_m"]) > float(base_probe.get("near_clip_m", 0.0)) + 1e-4:
        reasons.append(f"near_clip_exceeded({cand['near_clip_m']:.4f}m>{MAX_NEAR_CLIP_M}m)")

    # Protected body integrity & mass invariance
    base_masses = base_probe.get("protected_masses") or {}
    cand_masses = cand.get("protected_masses") or {}
    for bname, bm in base_masses.items():
        if bname not in cand_masses:
            reasons.append(f"protected_body_missing:{bname}")
        elif abs(float(cand_masses[bname]) - float(bm)) > 1e-6:
            reasons.append(f"protected_body_mass_changed:{bname}")

    # Undisturbed free targets & containers: position vs baseline, absolute settle drift, AND orientation delta
    base_end = base_probe.get("tracked_end_pos") or {}
    cand_end = cand.get("tracked_end_pos") or {}
    base_xmat = base_probe.get("tracked_end_xmat") or {}
    cand_xmat = cand.get("tracked_end_xmat") or {}
    max_vs_base_mm = 0.0
    worst_body = None
    max_rot_vs_base_deg = 0.0
    worst_rot_body = None
    for nm, bp in base_end.items():
        if nm not in cand_end:
            reasons.append(f"tracked_body_missing:{nm}")
            continue
        disp_mm = float(np.linalg.norm(cand_end[nm] - bp) * 1000.0)
        if disp_mm > max_vs_base_mm:
            max_vs_base_mm = disp_mm
            worst_body = nm
        if nm in base_xmat and nm in cand_xmat:
            r_deg = _rot_angle_deg(base_xmat[nm], cand_xmat[nm])
            if r_deg > max_rot_vs_base_deg:
                max_rot_vs_base_deg = r_deg
                worst_rot_body = nm
    if max_vs_base_mm >= eff_disp_cap:
        reasons.append(f"target_or_container_disturbed({worst_body}:{max_vs_base_mm:.2f}mm>={eff_disp_cap}mm)")
    if max_rot_vs_base_deg > max_rot_deg:
        reasons.append(f"target_or_container_rotated_vs_base({worst_rot_body}:{max_rot_vs_base_deg:.2f}deg>{max_rot_deg}deg)")

    cand_abs_drift_mm = float(cand.get("max_tracked_drift_mm", 0.0))
    if cand_abs_drift_mm > eff_disp_cap:
        reasons.append(f"target_or_container_abs_settle_drift({cand_abs_drift_mm:.2f}mm>{eff_disp_cap}mm)")
    cand_abs_rot_deg = float(cand.get("max_tracked_rot_drift_deg", 0.0))
    if cand_abs_rot_deg > max_rot_deg:
        reasons.append(f"target_or_container_abs_rot_drift({cand_abs_rot_deg:.2f}deg>{max_rot_deg}deg)")

    # Robot stance: pelvis, foot grounding, and robot joint deltas (both vs baseline & absolute stability)
    pelvis_vs_base_mm = 0.0
    if base_probe.get("pelvis_end_pos") is not None and cand.get("pelvis_end_pos") is not None:
        pelvis_vs_base_mm = float(np.linalg.norm(cand["pelvis_end_pos"] - base_probe["pelvis_end_pos"]) * 1000.0)
        if pelvis_vs_base_mm >= eff_disp_cap:
            reasons.append(f"robot_pelvis_shifted({pelvis_vs_base_mm:.2f}mm>={eff_disp_cap}mm)")
        tilt_delta = abs(float(cand["pelvis_tilt_deg"]) - float(base_probe.get("pelvis_tilt_deg", 0.0)))
        if tilt_delta > 2.0:
            reasons.append(f"robot_stance_tilt_changed({tilt_delta:.2f}deg>2.0deg)")
        if float(cand["pelvis_drop_mm"]) > 15.0:
            reasons.append(f"robot_pelvis_abs_drop({cand['pelvis_drop_mm']:.2f}mm>15.0mm)")
        if float(cand["pelvis_tilt_deg"]) > 10.0:
            reasons.append(f"robot_pelvis_abs_tilt({cand['pelvis_tilt_deg']:.2f}deg>10.0deg)")

    base_feet = base_probe.get("foot_end_pos") or {}
    cand_feet = cand.get("foot_end_pos") or {}
    max_foot_vs_base_mm = 0.0
    for fnm, fp in base_feet.items():
        if fnm in cand_feet:
            fd = float(np.linalg.norm(cand_feet[fnm] - fp) * 1000.0)
            if fd > max_foot_vs_base_mm:
                max_foot_vs_base_mm = fd
    if max_foot_vs_base_mm >= eff_disp_cap:
        reasons.append(f"robot_foot_grounding_shifted({max_foot_vs_base_mm:.2f}mm>={eff_disp_cap}mm)")
    if float(cand.get("max_foot_drift_mm", 0.0)) > 10.0:
        reasons.append(f"robot_foot_abs_drift({cand['max_foot_drift_mm']:.2f}mm>10.0mm)")

    base_hinges = base_probe.get("robot_hinge_end_q") or {}
    cand_hinges = cand.get("robot_hinge_end_q") or {}
    max_hinge_vs_base_deg = 0.0
    for jn, q0 in base_hinges.items():
        if jn in cand_hinges:
            dq = abs(math.degrees(float(cand_hinges[jn]) - float(q0)))
            if dq > max_hinge_vs_base_deg:
                max_hinge_vs_base_deg = dq
    if max_hinge_vs_base_deg > 2.0:
        reasons.append(f"robot_joint_delta_vs_base({max_hinge_vs_base_deg:.2f}deg>2.0deg)")
    if float(cand.get("max_hinge_drift_deg", 0.0)) > 10.0:
        reasons.append(f"robot_joint_abs_drift({cand['max_hinge_drift_deg']:.2f}deg>10.0deg)")

    base_slides = base_probe.get("robot_slide_end_q") or {}
    cand_slides = cand.get("robot_slide_end_q") or {}
    max_slide_vs_base_mm = 0.0
    for jn, q0 in base_slides.items():
        if jn in cand_slides:
            ds = abs((float(cand_slides[jn]) - float(q0)) * 1000.0)
            if ds > max_slide_vs_base_mm:
                max_slide_vs_base_mm = ds
    if max_slide_vs_base_mm >= eff_disp_cap:
        reasons.append(f"robot_slide_delta_vs_base({max_slide_vs_base_mm:.2f}mm>={eff_disp_cap}mm)")
    cand_abs_slide_mm = float(cand.get("max_slide_drift_mm", 0.0))
    if cand_abs_slide_mm > eff_disp_cap:
        reasons.append(f"robot_slide_abs_drift({cand_abs_slide_mm:.2f}mm>{eff_disp_cap}mm)")

    base_balls = base_probe.get("robot_ball_end_q") or {}
    cand_balls = cand.get("robot_ball_end_q") or {}
    max_ball_vs_base_deg = 0.0
    for jn, q0 in base_balls.items():
        if jn in cand_balls:
            db = _quat_angle_deg(np.asarray(q0, dtype=np.float64), np.asarray(cand_balls[jn], dtype=np.float64))
            if db > max_ball_vs_base_deg:
                max_ball_vs_base_deg = db
    if max_ball_vs_base_deg > 2.0:
        reasons.append(f"robot_ball_delta_vs_base({max_ball_vs_base_deg:.2f}deg>2.0deg)")
    cand_abs_ball_deg = float(cand.get("max_ball_drift_deg", 0.0))
    if cand_abs_ball_deg > 10.0:
        reasons.append(f"robot_ball_abs_drift({cand_abs_ball_deg:.2f}deg>10.0deg)")

    return {
        "passed": len(reasons) == 0,
        "reasons": reasons,
        "max_penetration_mm": cand_pen,
        "max_target_disp_vs_base_mm": round(max_vs_base_mm, 4),
        "max_target_rot_vs_base_deg": round(max_rot_vs_base_deg, 4),
        "max_tracked_drift_mm": cand_abs_drift_mm,
        "max_tracked_rot_drift_deg": cand_abs_rot_deg,
        "pelvis_disp_vs_base_mm": round(pelvis_vs_base_mm, 4),
        "max_foot_disp_vs_base_mm": round(max_foot_vs_base_mm, 4),
        "max_robot_hinge_delta_deg": round(max_hinge_vs_base_deg, 4),
        "max_robot_slide_delta_mm": round(max_slide_vs_base_mm, 4),
        "max_slide_drift_mm": cand_abs_slide_mm,
        "max_robot_ball_delta_deg": round(max_ball_vs_base_deg, 4),
        "max_ball_drift_deg": cand_abs_ball_deg,
        "compile_warnings_count": len(cand["compile_warnings"]),
        "runtime_warnings": int(cand["runtime_warnings"]),
        "near_clip_m": cand["near_clip_m"],
        "candidate_probe_summary": {
            "max_penetration_mm": cand_pen,
            "max_tracked_drift_mm": cand_abs_drift_mm,
            "max_tracked_rot_drift_deg": cand_abs_rot_deg,
            "max_foot_drift_mm": cand["max_foot_drift_mm"],
            "max_hinge_drift_deg": cand["max_hinge_drift_deg"],
            "max_slide_drift_mm": cand_abs_slide_mm,
            "max_ball_drift_deg": cand_abs_ball_deg,
            "pelvis_drop_mm": cand["pelvis_drop_mm"],
            "pelvis_tilt_deg": cand["pelvis_tilt_deg"],
        },
    }


# ============================================================================
# Before-vs-After Visual Comparison Sheet Builder
# ============================================================================

def render_before_after_sheet(
    real_bgr: np.ndarray,
    before_renders: dict[str, np.ndarray],
    after_renders: dict[str, np.ndarray],
    before_diag: dict[str, Any],
    after_diag: dict[str, Any],
    *,
    scene_label: str,
    accepted_rounds: int,
    total_rounds: int,
    max_pen_mm: float,
    out_jpg: Path,
) -> Path:
    """Create a crisp 2x4 Before-vs-After comparison grid + Lab error heatmap."""
    tw, th = 400, 300

    def _fit(im: np.ndarray) -> np.ndarray:
        return cv2.resize(im, (tw, th), interpolation=cv2.INTER_AREA)

    real_fit = _fit(real_bgr)
    b_main = _fit(before_renders["main"])
    a_main = _fit(after_renders["main"])
    b_ov = _fit(before_renders["overview"])
    a_ov = _fit(after_renders["overview"])
    b_ego = _fit(before_renders["ego"])
    a_ego = _fit(after_renders["ego"])

    # Compute side-by-side Lab |REAL - SIM| error heatmap (left=BEFORE, right=AFTER)
    lab_r = cv2.cvtColor(real_fit.astype(np.float32) / 255.0, cv2.COLOR_BGR2LAB)
    lab_b = cv2.cvtColor(b_main.astype(np.float32) / 255.0, cv2.COLOR_BGR2LAB)
    lab_a = cv2.cvtColor(a_main.astype(np.float32) / 255.0, cv2.COLOR_BGR2LAB)
    err_b = np.clip(np.linalg.norm(lab_r - lab_b, axis=2) * (255.0 / 60.0), 0, 255).astype(np.uint8)
    err_a = np.clip(np.linalg.norm(lab_r - lab_a, axis=2) * (255.0 / 60.0), 0, 255).astype(np.uint8)
    hm_b = cv2.applyColorMap(err_b, cv2.COLORMAP_INFERNO)
    hm_a = cv2.applyColorMap(err_a, cv2.COLORMAP_INFERNO)
    diff_split = np.hstack([hm_b[:, : tw // 2], hm_a[:, tw // 2 :]])
    cv2.line(diff_split, (tw // 2, 0), (tw // 2, th), (255, 255, 255), 2)
    cv2.putText(diff_split, "ERR BEFORE", (8, th - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(diff_split, "ERR AFTER", (tw // 2 + 8, th - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (140, 255, 180), 1, cv2.LINE_AA)

    def _tag(img: np.ndarray, text: str, color: tuple[int, int, int] = (245, 245, 245)) -> np.ndarray:
        out = img.copy()
        cv2.rectangle(out, (0, 0), (tw, 26), (16, 18, 24), -1)
        cv2.putText(out, text[:48], (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.48, color, 1, cv2.LINE_AA)
        return out

    b_sc = before_diag["scores"]["combined_score"]
    a_sc = after_diag["scores"]["combined_score"]
    b_pm = before_diag["photometric"]
    a_pm = after_diag["photometric"]
    b_ego_d = before_diag["ego"]
    a_ego_d = after_diag["ego"]

    row1 = np.hstack([
        _tag(real_fit, "REAL t=0 (Reference)"),
        _tag(b_main, f"BEFORE main | dE={b_pm['delta_e']:.1f} SSIM={b_pm['ssim']:.3f}"),
        _tag(b_ov, f"BEFORE overview | sky={before_diag['overview']['sky_void_pct']:.1f}%"),
        _tag(b_ego, f"BEFORE ego | {b_ego_d.get('camera_name') or 'MISSING'} p={b_ego_d['pitch_deg']:.0f} r={b_ego_d['roll_deg']:.0f}"),
    ])
    row2 = np.hstack([
        _tag(diff_split, "Lab Error Split (BEFORE | AFTER)", (160, 235, 255)),
        _tag(a_main, f"AFTER main  | dE={a_pm['delta_e']:.1f} SSIM={a_pm['ssim']:.3f}", (140, 255, 175)),
        _tag(a_ov, f"AFTER overview  | sky={after_diag['overview']['sky_void_pct']:.1f}%", (140, 255, 175)),
        _tag(a_ego, f"AFTER ego  | {a_ego_d.get('camera_name') or 'MISSING'} p={a_ego_d['pitch_deg']:.0f} r={a_ego_d['roll_deg']:.1f}", (140, 255, 175)),
    ])
    body = np.vstack([row1, row2])

    banner = np.full((56, body.shape[1], 3), (20, 24, 32), dtype=np.uint8)
    line1 = (
        f"Stage 2 Visual Self-Refine [{scene_label}] | Rounds accepted: {accepted_rounds}/{total_rounds} | "
        f"Score: {b_sc:.4f} -> {a_sc:.4f} ({a_sc - b_sc:+.4f}) | Physics settle pen={max_pen_mm:.2f}mm (<=4.95mm)"
    )
    line2 = (
        f"main_cam: dE {b_pm['delta_e']:.2f}->{a_pm['delta_e']:.2f}, SSIM {b_pm['ssim']:.4f}->{a_pm['ssim']:.4f}, "
        f"EdgeF1 {b_pm['edge_f1']:.4f}->{a_pm['edge_f1']:.4f}, lum_diff {b_pm['lum_diff']:+.1f}->{a_pm['lum_diff']:+.1f} | "
        f"Phantoms: {len(before_diag['phantom_furniture_candidates'])}->{len(after_diag['phantom_furniture_candidates'])}"
    )
    cv2.putText(banner, line1[:155], (12, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.54, (130, 245, 195), 1, cv2.LINE_AA)
    cv2.putText(banner, line2[:155], (12, 44), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (220, 225, 235), 1, cv2.LINE_AA)
    grid = np.vstack([banner, body])

    out_jpg.parent.mkdir(parents=True, exist_ok=True)
    ok, enc = cv2.imencode(".jpg", grid, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
    if not ok:
        raise RuntimeError(f"Failed to encode comparison JPEG for {out_jpg}")
    _atomic_write_bytes(out_jpg, enc.tobytes())
    return out_jpg


# ============================================================================
# Main Orchestrator: Autonomous Multi-Round Visual Self-Refine Loop
# ============================================================================

def _has_critical_defects(diag: dict[str, Any]) -> bool:
    if diag.get("phantom_furniture_candidates"):
        return True
    if not diag["ego"]["present"] or diag["ego"].get("staring_at_wall"):
        return True
    if abs(float(diag["ego"]["roll_deg"])) > 2.0:
        return True
    if max(float(diag["main"]["sky_void_pct"]), float(diag["overview"]["sky_void_pct"])) > 8.0:
        return True
    return False


def _check_pareto_photometric(ref_diag: dict[str, Any], cand_diag: dict[str, Any]) -> tuple[bool, list[str]]:
    """Verify candidate does not regress main_cam photometrics relative to `ref_diag`."""
    ref_pm = ref_diag["photometric"]
    cand_pm = cand_diag["photometric"]
    ref_ps = float(ref_diag["scores"]["photometric_score"])
    cand_ps = float(cand_diag["scores"]["photometric_score"])
    fails: list[str] = []
    if cand_ps < ref_ps - 0.008:
        fails.append(f"photometric_score({cand_ps:.4f}<{ref_ps - 0.008:.4f})")
    if float(cand_pm["delta_e"]) > float(ref_pm["delta_e"]) + 1.5:
        fails.append(f"delta_e({cand_pm['delta_e']:.2f}>{float(ref_pm['delta_e']) + 1.5:.2f})")
    if float(cand_pm["ssim"]) < float(ref_pm["ssim"]) - 0.015:
        fails.append(f"ssim({cand_pm['ssim']:.4f}<{float(ref_pm['ssim']) - 0.015:.4f})")
    return len(fails) == 0, fails


def run_stage2_visual_self_refine(
    scene_xml: Path | str,
    real_source: Path | str,
    out_dir: Path | str,
    *,
    keyframe: str | None = None,
    max_rounds: int = DEFAULT_MAX_ROUNDS,
    target_score: float = DEFAULT_TARGET_SCORE,
    min_improvement: float = DEFAULT_MIN_IMPROVEMENT,
    vlm_socket: Path | str | None = None,
    vlm_token_file: Path | str | None = None,
    vlm_token_fd: int | None = None,
    vlm_model: str | None = None,
    vlm_timeout_s: float = DEFAULT_VLM_TIMEOUT_S,
    use_vlm: bool = True,
    vlm_critic_fn: Callable[[dict[str, Any], np.ndarray, int], dict[str, Any]] | None = None,
    render_size: tuple[int, int] = (480, 360),
    settle_seconds: float = DEFAULT_SETTLE_SECONDS,
    max_penetration_mm: float = DEFAULT_MAX_PENETRATION_MM,
    max_body_disp_mm: float = DEFAULT_MAX_BODY_DISP_MM,
    scene_label: str | None = None,
) -> dict[str, Any]:
    """Run autonomous multi-round Stage 2 Visual Self-Refine Loop with atomic transactional rollback.

    Clean Stage 2 integration hook for `run_video_v2.py` right before Stage 3 cryptographic freeze.
    """
    t0 = time.monotonic()
    cfg = _validate_control_params(
        settle_seconds=settle_seconds,
        max_penetration_mm=max_penetration_mm,
        max_body_disp_mm=max_body_disp_mm,
        min_improvement=min_improvement,
        target_score=target_score,
        max_rounds=max_rounds,
        render_size=render_size,
        vlm_timeout_s=vlm_timeout_s,
    )
    max_rounds = cfg["max_rounds"]
    target_score = cfg["target_score"]
    min_improvement = cfg["min_improvement"]
    render_size = cfg["render_size"]
    settle_seconds = cfg["settle_seconds"]
    max_penetration_mm = cfg["max_penetration_mm"]
    max_body_disp_mm = cfg["max_body_disp_mm"]
    vlm_timeout_s = cfg["vlm_timeout_s"]

    src_xml = Path(scene_xml).resolve()
    real_path = Path(real_source).resolve()
    out_path = Path(out_dir).resolve()

    if not src_xml.is_file():
        raise FileNotFoundError(f"Scene XML not found: {src_xml}")

    # Fail-closed input/output path aliasing & symlink protection (P0 #2)
    raw_src_parent = Path(scene_xml).parent.resolve()
    if (
        out_path == src_xml.parent
        or out_path in src_xml.parents
        or out_path == raw_src_parent
        or out_path in raw_src_parent.parents
    ):
        raise ValueError(f"out_dir ({out_path}) must not alias or contain src_xml.parent ({src_xml.parent})")
    if (out_path / "refined_scene.xml").resolve(strict=False) == src_xml:
        raise ValueError(f"refined_scene.xml output path must not alias src_xml ({src_xml})")
    if (out_path / "_work" / "_s2sr_work_best.xml").resolve(strict=False) == src_xml:
        raise ValueError(f"work _s2sr_work_best.xml path must not alias src_xml ({src_xml})")

    out_path.mkdir(parents=True, exist_ok=True)
    real_bgr = decode_real_frame0_bgr(real_path)

    # Read original source bytes ONCE (never mutate or write through symlinks to src_xml)
    orig_xml_bytes = src_xml.read_bytes()
    orig_sha = _sha256_bytes(orig_xml_bytes)
    baseline_xml_names = _collect_xml_element_names(ET.fromstring(orig_xml_bytes))
    owned_enclosure_names: set[str] = set()

    # Stage an isolated working directory (only read-only assets symlinked; never writable XMLs!)
    work_dir = out_path / "_work"
    if work_dir.is_symlink():
        work_dir.unlink()
    elif work_dir.exists():
        shutil.rmtree(work_dir)
    _stage_scene_dir(src_xml, work_dir, reserved_names=frozenset({"_s2sr_work_best.xml"}))
    out_renamed_includes = _stage_scene_dir(src_xml, out_path, reserved_names=frozenset({"refined_scene.xml"}))

    best_xml = work_dir / "_s2sr_work_best.xml"
    _atomic_write_bytes(best_xml, orig_xml_bytes)

    # Read VLM token ONCE at loop start so pipes/FDs never hit EOF on Round 2+ (P2 #1 + P1 #7)
    sock_path = Path(vlm_socket) if vlm_socket is not None else None
    tok_path = Path(vlm_token_file) if vlm_token_file is not None else None
    cached_vlm_token: str | None = None
    pre_token_status: str | None = None
    if vlm_critic_fn is None and use_vlm and sock_path is not None and sock_path.exists():
        try:
            cached_vlm_token = _read_token_safely(
                vlm_token_fd,
                tok_path,
                deadline_mono=time.monotonic() + min(vlm_timeout_s, 10.0),
            )
            if not cached_vlm_token:
                pre_token_status = "vlm_token_missing"
        except TimeoutError:
            pre_token_status = "vlm_token_timeout"
        except Exception as exc:
            pre_token_status = f"vlm_token_error:{type(exc).__name__}"

    # Round 0 baseline inspection + baseline physics settle probe
    base_probe = _run_settle_probe(best_xml, keyframe, settle_seconds)
    if not base_probe.get("ok"):
        raise RuntimeError(f"Baseline scene failed MuJoCo compile/settle: {base_probe.get('error')}")

    best_diag, best_renders, best_m, best_d, best_prot = inspect_scene(
        best_xml, real_bgr, keyframe=keyframe, render_size=render_size, fast_render=True
    )
    resolved_kf = best_diag["keyframe"]
    orig_fast_diag = copy.deepcopy(best_diag)
    orig_main_cam_state = _capture_camera_baseline_state(best_m, best_d, best_diag["main"].get("camera_name"))

    before_diag_full, before_renders_full, _, _, _ = inspect_scene(
        best_xml, real_bgr, keyframe=resolved_kf, render_size=render_size, fast_render=False
    )
    before_diag = copy.deepcopy(before_diag_full)
    before_renders = {k: v.copy() for k, v in before_renders_full.items()}
    best_score = float(best_diag["scores"]["combined_score"])

    # Save round 0 comparison sheet
    r0_grid = _build_round_comparison_grid(
        real_bgr,
        best_renders["main"],
        best_renders["overview"],
        best_renders["ego"],
        main_label=f"SIM {best_diag['main']['camera_name'] or 'main'} (R0)",
        overview_label=f"SIM {best_diag['overview']['camera_name']} (R0)",
        ego_label=f"SIM {best_diag['ego'].get('camera_name') or 'MISSING'} (R0)",
        header_text=f"Round 0 Baseline | score={best_score:.4f} dE={best_diag['photometric']['delta_e']:.2f} SSIM={best_diag['photometric']['ssim']:.3f}",
    )
    ok_r0, enc_r0 = cv2.imencode(".jpg", r0_grid, [int(cv2.IMWRITE_JPEG_QUALITY), 86])
    if ok_r0:
        _atomic_write_bytes(out_path / "round_0_compare.jpg", enc_r0.tobytes())

    rounds_log: list[dict[str, Any]] = []
    tried_keys: set[str] = set()
    accepted_rounds = 0
    consecutive_no_improve = 0
    stop_reason = "max_rounds_reached"
    latest_pen_mm = float(base_probe["max_penetration_mm"])

    for r_idx in range(1, max_rounds + 1):
        # Early stop check before running round
        if best_score >= float(target_score) and not _has_critical_defects(best_diag):
            stop_reason = "target_score_reached"
            break

        cur_grid = _build_round_comparison_grid(
            real_bgr,
            best_renders["main"],
            best_renders["overview"],
            best_renders["ego"],
            main_label=f"SIM {best_diag['main']['camera_name'] or 'main'} (pre-R{r_idx})",
            overview_label=f"SIM {best_diag['overview']['camera_name']} (pre-R{r_idx})",
            ego_label=f"SIM {best_diag['ego'].get('camera_name') or 'MISSING'} (pre-R{r_idx})",
            header_text=f"Pre-Round {r_idx} | score={best_score:.4f} dE={best_diag['photometric']['delta_e']:.2f}",
        )

        # Step 1: Query Critic (mock callback -> online VLM using cached token -> deterministic fallback)
        critic_source = "deterministic_fallback"
        vlm_status = "disabled"
        raw_plan: dict[str, Any] | None = None
        if vlm_critic_fn is not None:
            try:
                raw_plan = vlm_critic_fn(copy.deepcopy(best_diag), cur_grid, r_idx)
                critic_source = "vlm_critic_fn"
                vlm_status = "ok_mock_or_callback"
            except Exception as exc:
                vlm_status = f"callback_err:{type(exc).__name__}"
        elif use_vlm and sock_path is not None and sock_path.exists():
            if pre_token_status is not None:
                vlm_status = pre_token_status
            else:
                raw_plan, vlm_status = query_vlm_critic(
                    best_diag,
                    cur_grid,
                    r_idx,
                    vlm_socket=sock_path,
                    cached_token=cached_vlm_token,
                    vlm_model=vlm_model,
                    timeout_s=vlm_timeout_s,
                )
                if raw_plan is not None:
                    critic_source = "vlm_socket"

        if raw_plan is not None:
            plan, val_warnings = validate_action_plan(raw_plan)
            if not plan["actions"] and not plan["stop"] and _has_critical_defects(best_diag):
                fb_plan = propose_deterministic_actions(best_diag, r_idx, tried_keys)
                plan, fb_w = validate_action_plan(fb_plan)
                val_warnings.extend(fb_w)
                critic_source = f"{critic_source}+deterministic_supplement"
        else:
            fb_plan = propose_deterministic_actions(best_diag, r_idx, tried_keys)
            plan, val_warnings = validate_action_plan(fb_plan)

        round_rec: dict[str, Any] = {
            "round": r_idx,
            "critic_source": critic_source,
            "vlm_status": vlm_status,
            "vlm_quality_score": plan.get("visual_quality_score"),
            "defects": plan.get("defects", []),
            "proposed_actions": plan.get("actions", []),
            "validation_warnings": val_warnings,
            "score_before": best_score,
            "decision": "no_actions",
        }

        if plan.get("stop") and not plan["actions"]:
            round_rec["decision"] = "critic_stop"
            round_rec["score_after"] = best_score
            round_rec["score_delta"] = 0.0
            rounds_log.append(round_rec)
            stop_reason = "critic_requested_stop"
            break

        if not plan["actions"]:
            consecutive_no_improve += 1
            round_rec["decision"] = "no_valid_actions"
            round_rec["score_after"] = best_score
            round_rec["score_delta"] = 0.0
            rounds_log.append(round_rec)
            if consecutive_no_improve >= 2:
                stop_reason = "no_improvement_2_rounds"
                break
            continue

        # Record tried keys so fallback critic explores fresh fixes in subsequent rounds
        for act_it in plan["actions"]:
            act_n = act_it["action"]
            p = act_it["params"]
            if act_n == "remove_phantom_duplicate_furniture":
                tried_keys.add(f"phantom:{','.join(sorted(p.get('target_names') or []))}")
            elif act_n == "add_enclosure_walls":
                tried_keys.add("enclosure_walls")
            elif act_n == "adjust_camera_pose":
                if p.get("auto_align_to_real"):
                    tried_keys.add("main_cam_auto_align")
                else:
                    tried_keys.add(f"ego_cam:{p.get('camera_name')}:r{r_idx}")
            elif act_n == "patch_surface_appearance":
                tried_keys.add(f"patch_{p.get('surface_role')}:r{r_idx}")
            elif act_n == "adjust_lighting_and_exposure":
                tried_keys.add(f"lighting:r{r_idx}")

        # Step 2: Atomic Transactional Evaluation with Cumulative Pareto Photometric Non-Regression Guard
        def _try_candidate(
            action_subset: list[dict[str, Any]],
            tag: str,
            cur_xml: Path,
            cur_m: mj.MjModel,
            cur_d: mj.MjData,
            cur_prot: SceneProtection,
            cur_diag: dict[str, Any],
            cur_score: float,
            cur_owned_encl: set[str],
        ) -> dict[str, Any]:
            cand_xml = work_dir / f"_s2sr_cand_r{r_idx}_{tag}.xml"
            if cand_xml.is_symlink() or cand_xml.exists():
                cand_xml.unlink()
            any_applied, exec_results = apply_action_list_to_xml(
                cur_xml,
                cand_xml,
                cur_m,
                cur_d,
                cur_prot,
                cur_diag,
                real_bgr,
                resolved_kf,
                action_subset,
                orig_main_cam_state=orig_main_cam_state,
                owned_enclosure_names=cur_owned_encl,
                baseline_xml_names=baseline_xml_names,
            )
            if not any_applied or not cand_xml.is_file():
                return {
                    "ok": False,
                    "reason": "no_xml_changes_applied",
                    "exec_results": exec_results,
                }
            phys = verify_physics_transaction(
                base_probe,
                cand_xml,
                keyframe=resolved_kf,
                settle_seconds=settle_seconds,
                max_penetration_mm=max_penetration_mm,
                max_body_disp_mm=max_body_disp_mm,
            )
            if not phys["passed"]:
                cand_xml.unlink(missing_ok=True)
                return {
                    "ok": False,
                    "reason": "physics_rollback",
                    "exec_results": exec_results,
                    "physics": phys,
                }
            c_diag, c_renders, c_m, c_d, c_prot = inspect_scene(
                cand_xml, real_bgr, keyframe=resolved_kf, render_size=render_size, fast_render=True
            )
            c_score = float(c_diag["scores"]["combined_score"])
            improved = c_score > cur_score + float(min_improvement)
            # Pareto photometric non-regression anchored against BOTH previous accepted step AND Round-0 original!
            pareto_step_ok, pareto_step_fails = _check_pareto_photometric(cur_diag, c_diag)
            pareto_orig_ok, pareto_orig_fails = _check_pareto_photometric(orig_fast_diag, c_diag)
            photometric_regressed = not (pareto_step_ok and pareto_orig_ok)
            if (not improved) or photometric_regressed:
                cand_xml.unlink(missing_ok=True)
                return {
                    "ok": False,
                    "reason": "photometric_regression_rollback" if (improved and photometric_regressed) else "visual_non_improvement_rollback",
                    "exec_results": exec_results,
                    "physics": phys,
                    "candidate_score": c_score,
                    "candidate_photometric": c_diag["photometric"],
                    "pareto_fails": pareto_step_fails + pareto_orig_fails,
                }
            next_owned = set(cur_owned_encl)
            for er in exec_results:
                if er.get("action") == "add_enclosure_walls" and er.get("applied"):
                    next_owned.update(er.get("created_enclosure_names") or ())
            return {
                "ok": True,
                "cand_xml": cand_xml,
                "exec_results": exec_results,
                "physics": phys,
                "diag": c_diag,
                "renders": c_renders,
                "model": c_m,
                "data": c_d,
                "prot": c_prot,
                "score": c_score,
                "owned_encl": next_owned,
            }

        trial = _try_candidate(
            plan["actions"], "bundle", best_xml, best_m, best_d, best_prot, best_diag, best_score, owned_enclosure_names
        )
        used_isolation = False
        if not trial["ok"] and len(plan["actions"]) > 1:
            iso_attempts: list[dict[str, Any]] = []
            acc_xml = work_dir / f"_s2sr_acc_r{r_idx}.xml"
            _atomic_write_bytes(acc_xml, best_xml.read_bytes())
            acc_m, acc_d, acc_prot, acc_diag, acc_renders = best_m, best_d, best_prot, best_diag, best_renders
            acc_score = best_score
            acc_owned = set(owned_enclosure_names)
            acc_exec: list[dict[str, Any]] = []
            acc_phys: dict[str, Any] | None = None
            acc_count = 0
            for ai, single_act in enumerate(plan["actions"]):
                st = _try_candidate(
                    [single_act], f"iso{ai}", acc_xml, acc_m, acc_d, acc_prot, acc_diag, acc_score, acc_owned
                )
                iso_attempts.append({
                    "action": single_act["action"],
                    "ok": st["ok"],
                    "reason": st.get("reason"),
                    "candidate_score": st.get("score") or st.get("candidate_score"),
                })
                if st["ok"]:
                    _atomic_write_bytes(acc_xml, Path(st["cand_xml"]).read_bytes())
                    Path(st["cand_xml"]).unlink(missing_ok=True)
                    acc_m, acc_d, acc_prot = st["model"], st["data"], st["prot"]
                    acc_diag, acc_renders = st["diag"], st["renders"]
                    acc_score = float(st["score"])
                    acc_owned = set(st["owned_encl"])
                    acc_exec.extend(st["exec_results"])
                    acc_phys = st["physics"]
                    acc_count += 1
            round_rec["isolation_attempts"] = iso_attempts
            if acc_count > 0 and acc_phys is not None:
                trial = {
                    "ok": True,
                    "cand_xml": acc_xml,
                    "exec_results": acc_exec,
                    "physics": acc_phys,
                    "diag": acc_diag,
                    "renders": acc_renders,
                    "model": acc_m,
                    "data": acc_d,
                    "prot": acc_prot,
                    "score": acc_score,
                    "owned_encl": acc_owned,
                }
                used_isolation = True
            else:
                acc_xml.unlink(missing_ok=True)

        if trial["ok"]:
            # Atomic commit to best_xml (never follows symlinks)
            _atomic_write_bytes(best_xml, Path(trial["cand_xml"]).read_bytes())
            Path(trial["cand_xml"]).unlink(missing_ok=True)
            best_diag = trial["diag"]
            best_renders = trial["renders"]
            best_m = trial["model"]
            best_d = trial["data"]
            best_prot = trial["prot"]
            best_score = float(trial["score"])
            owned_enclosure_names = set(trial["owned_encl"])
            latest_pen_mm = float(trial["physics"]["max_penetration_mm"])
            accepted_rounds += 1
            consecutive_no_improve = 0
            if best_diag["ego"]["present"] and not best_diag["ego"]["staring_at_wall"] and abs(float(best_diag["ego"]["roll_deg"])) <= 1.5:
                tried_keys.add(f"ego_cam_done:{best_diag['ego']['camera_name']}")

            round_rec.update({
                "decision": "committed_isolated" if used_isolation else "committed",
                "score_after": best_score,
                "score_delta": round(best_score - float(round_rec["score_before"]), 5),
                "exec_results": trial["exec_results"],
                "physics_gate": trial["physics"],
                "photometric_after": best_diag["photometric"],
                "ego_after": best_diag["ego"],
            })

            rk_grid = _build_round_comparison_grid(
                real_bgr,
                best_renders["main"],
                best_renders["overview"],
                best_renders["ego"],
                main_label=f"SIM {best_diag['main']['camera_name'] or 'main'} (R{r_idx})",
                overview_label=f"SIM {best_diag['overview']['camera_name']} (R{r_idx})",
                ego_label=f"SIM {best_diag['ego'].get('camera_name') or 'MISSING'} (R{r_idx})",
                header_text=f"Round {r_idx} COMMITTED | score={best_score:.4f} ({round_rec['score_delta']:+.4f}) dE={best_diag['photometric']['delta_e']:.2f}",
            )
            ok_rk, enc_rk = cv2.imencode(".jpg", rk_grid, [int(cv2.IMWRITE_JPEG_QUALITY), 86])
            if ok_rk:
                _atomic_write_bytes(out_path / f"round_{r_idx}_compare.jpg", enc_rk.tobytes())
        else:
            consecutive_no_improve += 1
            round_rec.update({
                "decision": f"rolled_back:{trial.get('reason', 'unknown')}",
                "score_after": best_score,
                "score_delta": 0.0,
                "exec_results": trial.get("exec_results", []),
                "physics_gate": trial.get("physics"),
                "rejected_candidate_score": trial.get("candidate_score"),
            })

        rounds_log.append(round_rec)

        if best_score >= float(target_score) and not _has_critical_defects(best_diag):
            stop_reason = "target_score_reached"
            break
        if consecutive_no_improve >= 2:
            stop_reason = "no_improvement_2_rounds"
            break

    # Materialize final refined_scene.xml (exact byte-copy of original if 0 edits accepted,
    # rewriting only colliding `<include file="refined_scene.xml"/>` alias if present!)
    def _materialize_out_bytes(raw_bytes: bytes) -> bytes:
        if not out_renamed_includes:
            return raw_bytes
        out_b = raw_bytes
        for orig_nm, alias_nm in out_renamed_includes.items():
            out_b = _rewrite_include_target_bytes(
                out_b, {orig_nm}, alias_nm, xml_parent_dir=out_path, root_dir=out_path
            )
        return out_b

    orig_out_bytes = _materialize_out_bytes(orig_xml_bytes)
    refined_xml = out_path / "refined_scene.xml"
    if accepted_rounds > 0:
        _atomic_write_bytes(refined_xml, _materialize_out_bytes(best_xml.read_bytes()))
    else:
        _atomic_write_bytes(refined_xml, orig_out_bytes)

    # Final independent settle check on materialized refined_scene.xml
    final_phys = verify_physics_transaction(
        base_probe,
        refined_xml,
        keyframe=resolved_kf,
        settle_seconds=settle_seconds,
        max_penetration_mm=max_penetration_mm,
        max_body_disp_mm=max_body_disp_mm,
    )
    if not final_phys["passed"]:
        # Fail-closed safety net: restore exact original XML and re-verify restored XML
        _atomic_write_bytes(refined_xml, orig_out_bytes)
        accepted_rounds = 0
        best_diag = before_diag
        best_renders = before_renders
        best_score = float(before_diag["scores"]["combined_score"])
        stop_reason = f"final_physics_safety_rollback:{';'.join(final_phys['reasons'])}"
        final_phys = verify_physics_transaction(
            base_probe,
            refined_xml,
            keyframe=resolved_kf,
            settle_seconds=settle_seconds,
            max_penetration_mm=max_penetration_mm,
            max_body_disp_mm=max_body_disp_mm,
        )

    # Final full-quality re-render + full-quality Pareto photometric guard (P1 #4 & P2 #3)
    if accepted_rounds > 0:
        after_diag_full, after_renders_full, _, _, _ = inspect_scene(
            refined_xml, real_bgr, keyframe=resolved_kf, render_size=render_size, fast_render=False
        )
        full_improved = float(after_diag_full["scores"]["combined_score"]) > float(before_diag["scores"]["combined_score"]) + float(min_improvement)
        full_pareto_ok, full_pareto_fails = _check_pareto_photometric(before_diag, after_diag_full)
        if full_improved and full_pareto_ok:
            best_diag = after_diag_full
            best_renders = after_renders_full
            best_score = float(after_diag_full["scores"]["combined_score"])
        else:
            # Fail-closed rollback to original XML AND refresh final_phys to describe restored XML!
            _atomic_write_bytes(refined_xml, orig_out_bytes)
            accepted_rounds = 0
            best_diag = before_diag
            best_renders = before_renders
            best_score = float(before_diag["scores"]["combined_score"])
            stop_reason = (
                f"final_full_quality_pareto_rollback:{';'.join(full_pareto_fails)}"
                if (full_improved and not full_pareto_ok)
                else "final_full_quality_non_improvement_rollback"
            )
            final_phys = verify_physics_transaction(
                base_probe,
                refined_xml,
                keyframe=resolved_kf,
                settle_seconds=settle_seconds,
                max_penetration_mm=max_penetration_mm,
                max_body_disp_mm=max_body_disp_mm,
            )
    else:
        best_diag = before_diag
        best_renders = before_renders
        best_score = float(before_diag["scores"]["combined_score"])

    overall_status = "ok" if bool(final_phys.get("passed")) else "failed_physics"
    pen_for_banner = float(final_phys["max_penetration_mm"]) if _finite_float(final_phys.get("max_penetration_mm")) is not None else latest_pen_mm

    before_after_jpg = render_before_after_sheet(
        real_bgr,
        before_renders,
        best_renders,
        before_diag,
        best_diag,
        scene_label=scene_label or src_xml.parent.parent.name or src_xml.stem,
        accepted_rounds=accepted_rounds,
        total_rounds=len(rounds_log),
        max_pen_mm=pen_for_banner,
        out_jpg=out_path / "before_after_refine.jpg",
    )

    # Clean up temporary scratch workdir (keep clean outputs)
    shutil.rmtree(work_dir, ignore_errors=True)

    # Ensure finite JSON serialization even if final_phys failed compile
    clean_final_phys = copy.deepcopy(final_phys)
    if _finite_float(clean_final_phys.get("max_penetration_mm")) is None:
        clean_final_phys["max_penetration_mm"] = None

    report: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "status": overall_status,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "input_scene_xml": str(src_xml),
        "input_scene_sha256": orig_sha,
        "real_source": str(real_path),
        "refined_xml": str(refined_xml),
        "refined_xml_sha256": _sha256_file(refined_xml),
        "before_after_image": str(before_after_jpg),
        "keyframe": resolved_kf,
        "max_rounds": max_rounds,
        "rounds_executed": len(rounds_log),
        "accepted_rounds": accepted_rounds,
        "accepted": accepted_rounds > 0 and overall_status == "ok",
        "stop_reason": stop_reason,
        "before_score": float(before_diag["scores"]["combined_score"]),
        "after_score": float(best_diag["scores"]["combined_score"]),
        "score_delta": round(float(best_diag["scores"]["combined_score"]) - float(before_diag["scores"]["combined_score"]), 5),
        "before": {
            "scores": before_diag["scores"],
            "photometric": before_diag["photometric"],
            "main": before_diag["main"],
            "overview": before_diag["overview"],
            "ego": before_diag["ego"],
            "phantom_count": len(before_diag["phantom_furniture_candidates"]),
            "phantom_candidates": before_diag["phantom_furniture_candidates"],
        },
        "after": {
            "scores": best_diag["scores"],
            "photometric": best_diag["photometric"],
            "main": best_diag["main"],
            "overview": best_diag["overview"],
            "ego": best_diag["ego"],
            "phantom_count": len(best_diag["phantom_furniture_candidates"]),
            "phantom_candidates": best_diag["phantom_furniture_candidates"],
        },
        "final_physics_gate": clean_final_phys,
        "rounds": rounds_log,
        "elapsed_seconds": round(time.monotonic() - t0, 2),
    }
    report_path = out_path / "stage2_self_refine_report.json"
    _atomic_write_json(report_path, report)
    report["report_path"] = str(report_path)
    return report


# ============================================================================
# CLI Entrypoint (drop-in Stage 2 subprocess step for run_video_v2.py)
# ============================================================================

def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Stage 2 Autonomous Multi-Round Visual Self-Refine Loop (pre-freeze, physics-gated)."
    )
    ap.add_argument("scene_xml", type=Path, help="Input MuJoCo scene XML (read-only)")
    ap.add_argument("real_source", type=Path, help="Real demonstration video (.mp4) or reference frame image")
    ap.add_argument("out_dir", type=Path, help="Output directory for refined_scene.xml, report, and comparison sheets")
    ap.add_argument("--keyframe", type=str, default=None, help="MuJoCo keyframe name (auto-detected if omitted)")
    ap.add_argument("--max-rounds", type=int, default=DEFAULT_MAX_ROUNDS, help="Max self-refine rounds (default: 4)")
    ap.add_argument("--target-score", type=float, default=DEFAULT_TARGET_SCORE, help="Early-stop visual score threshold")
    ap.add_argument("--min-improvement", type=float, default=DEFAULT_MIN_IMPROVEMENT, help="Minimum score delta to commit")
    ap.add_argument("--vlm-socket", type=Path, default=None, help="Optional AF_UNIX VLM gateway socket (uplink22/api.sock)")
    ap.add_argument("--vlm-token-file", type=Path, default=None, help="Optional 0600 VLM bearer token file")
    ap.add_argument("--vlm-token-fd", type=int, default=None, help="Optional inherited FD holding VLM bearer token")
    ap.add_argument("--vlm-model", type=str, default=None, help="Optional VLM model name override")
    ap.add_argument("--vlm-timeout", type=float, default=DEFAULT_VLM_TIMEOUT_S, help="Overall VLM deadline per query (s)")
    ap.add_argument("--no-vlm", action="store_true", help="Disable VLM socket calls (pure deterministic critic)")
    ap.add_argument("--width", type=int, default=480, help="Render width per view")
    ap.add_argument("--height", type=int, default=360, help="Render height per view")
    ap.add_argument("--settle-seconds", type=float, default=DEFAULT_SETTLE_SECONDS, help="Transactional settle duration (s)")
    ap.add_argument("--max-penetration-mm", type=float, default=DEFAULT_MAX_PENETRATION_MM, help="Max allowed penetration (mm)")
    ap.add_argument("--scene-label", type=str, default=None, help="Optional human-readable label for banner")
    args = ap.parse_args(argv)

    rep = run_stage2_visual_self_refine(
        args.scene_xml,
        args.real_source,
        args.out_dir,
        keyframe=args.keyframe,
        max_rounds=args.max_rounds,
        target_score=args.target_score,
        min_improvement=args.min_improvement,
        vlm_socket=args.vlm_socket,
        vlm_token_file=args.vlm_token_file,
        vlm_token_fd=args.vlm_token_fd,
        vlm_model=args.vlm_model,
        vlm_timeout_s=args.vlm_timeout,
        use_vlm=not args.no_vlm,
        render_size=(args.width, args.height),
        settle_seconds=args.settle_seconds,
        max_penetration_mm=args.max_penetration_mm,
        scene_label=args.scene_label,
    )
    print(json.dumps({
        "status": rep["status"],
        "accepted": rep["accepted"],
        "accepted_rounds": rep["accepted_rounds"],
        "rounds_executed": rep["rounds_executed"],
        "stop_reason": rep["stop_reason"],
        "before_score": rep["before_score"],
        "after_score": rep["after_score"],
        "score_delta": rep["score_delta"],
        "before_delta_e": rep["before"]["photometric"]["delta_e"],
        "after_delta_e": rep["after"]["photometric"]["delta_e"],
        "before_ssim": rep["before"]["photometric"]["ssim"],
        "after_ssim": rep["after"]["photometric"]["ssim"],
        "before_edge_f1": rep["before"]["photometric"]["edge_f1"],
        "after_edge_f1": rep["after"]["photometric"]["edge_f1"],
        "max_penetration_mm": rep["final_physics_gate"]["max_penetration_mm"],
        "physics_passed": bool(rep["final_physics_gate"].get("passed")),
        "refined_xml": rep["refined_xml"],
        "report_path": rep["report_path"],
        "before_after_image": rep["before_after_image"],
    }, indent=2))
    return 0 if rep["status"] == "ok" else 2


if __name__ == "__main__":
    raise SystemExit(main())
