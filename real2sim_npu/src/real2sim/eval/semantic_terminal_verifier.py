"""Independent terminal visual & semantic verifier (v2.5 Track H, R3 hardened).

Pluggable, strictly read-only verification module taking:
  - real_mp4: real demonstration RGB video
  - sim_main_mp4: simulation main-camera RGB video
  - sim_action_mp4: simulation 3rd-person action-camera RGB video
  - verify_report.json: physics/contact/settle/containment report from isolated_verify.py
  - vision_spec.json: Stage-4 visual task specification
  - optional artifact_manifest.json: cryptographic SHA-256 binding across all 5 artifacts

Two-layer fail-closed verification architecture (zero scene/video-name hardcoding):
  Layer 1 (--no-vlm, 100% deterministic offline CV + physics-visual consistency):
    0. Single-open snapshot hashing & cross-artifact binding (hashes and parses the exact
       same captured bytes for JSONs and decodes videos from immutable verified temp
       snapshots; reconciles source_video_sha256, scene_sha256, render_resolution,
       non-disabled video output, and optional artifact_manifest / videos_sha256).
    1. Streaming-bounded video integrity & main-view foreground occlusion / collapse detector
       (detects large newly-entering low-texture robot torso/arm blobs across light, dark,
       and colored shells, edge-retention collapse, initial-frame blank/occlusion,
       truncation, and frozen renders).
    2. Action semantic & physical-trajectory consistency audit
       (strictly validates distinct typed per-object identities, obj_index, primary
       reconciliation, complete E2RUA probe coverage, numerical penetration/drift limits,
       nonnegative domains, release detachment, unconditional container containment &
       summary reconciliation, reconciled collateral bystander displacement derived solely
       from validated per-object matches, object tipping, and clause-scoped per-object
       interior-container / lift-only contracts).
    3. Terminal visual structure & target-region change alignment
       (illumination-normalized CIE Lab departure at source_px and arrival at destination_px
       between REAL and SIM with reference-dimension scaling, background-masked homography,
       terminal destination occlusion guard, and excessive scene disruption guard).
    4. Third-person action-view integrity & motion sanity check.

    In --no-vlm mode, semantic_check_level is strictly "cv_visual_audit" and
    semantic_terminal_verified is ALWAYS False (pure CV never masquerades as full VLM
    semantic certification).

  Layer 2 (optional VLM semantic terminal judge via --vlm-socket or --use-deepseek):
    Composes an unlabeled-verdict 6-panel grid [REAL t=0 | REAL mid | REAL end] over
    [SIM t=0 | SIM mid | SIM end] and queries an independent VLM across 4 rubric dimensions:
      - action_alignment
      - terminal_state_alignment
      - camera_unobstructed
      - physical_visual_realism
    Produces fail-closed semantic_terminal_verified = (
        cv_visual_audit_pass AND sim_videos_hash_bound AND vlm_executed AND vlm_pass
    ).
"""
from __future__ import annotations

import argparse
import base64
import errno
import hashlib
import sys
try:
    import grp
    import pwd
except ImportError:
    grp = None  # type: ignore[assignment]
    pwd = None  # type: ignore[assignment]
import http.client
import ipaddress
import json
import math
import os
import re
import secrets
import select
import socket
import stat
import struct
import tempfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Mapping

import cv2
import numpy as np

_V2_ARCH_ROOT = Path(__file__).resolve().parent.parent
if str(_V2_ARCH_ROOT) not in sys.path:
    sys.path.insert(0, str(_V2_ARCH_ROOT))

from common import vlm_transport as _vlm_tx  # noqa: E402

SCHEMA_VERSION = "semantic_terminal_v2.0"
LEVEL_CV_ONLY = "cv_visual_audit"
LEVEL_VLM_FULL = "vlm_semantic_audit"
MAX_JSON_INPUT_BYTES = 50 * 1024 * 1024
MAX_VIDEO_FILE_BYTES = 2 * 1024 * 1024 * 1024
MAX_VLM_RESPONSE_BYTES = _vlm_tx.MAX_VLM_RESPONSE_BYTES
MAX_TOKEN_BYTES = _vlm_tx.MAX_VLM_TOKEN_BYTES
MAX_VIDEO_DIM = 4096
MAX_VIDEO_FRAMES = 30_000

# Deterministic CV, physics, & VLM thresholds (general physical/visual bounds; zero scene hardcoding)
DEFAULT_THRESHOLDS: dict[str, float] = {
    "max_penetration_mm": 5.0,
    "max_settle_drift_3s_mm": 5.0,
    "max_new_occ_cc_roi": 0.55,
    "sustained_occ_roi_level": 0.40,
    "max_sustained_occ_frac": 0.25,
    "max_terminal_occ_cc_roi": 0.45,
    "min_edge_retention_with_change": 0.30,
    "edge_collapse_changed_roi": 0.35,
    "min_frame_std": 6.0,
    "max_dark_frac_lt12": 0.85,
    "min_motion_step_diff": 0.50,
    "max_bystander_disp_mm": 40.0,
    "max_container_disp_mm": 35.0,
    "max_container_tilt_deg": 15.0,
    "min_container_interior_margin_mm": 0.0,
    "min_container_footprint_inside_ratio": 0.60,
    "max_container_floor_below_tol_mm": 12.0,
    "max_goal_xy_err_mm": 60.0,
    "min_lift_only_disp_z_mm": 15.0,
    "min_tabletop_hop_peak_lift_mm": 20.0,
    "max_tabletop_hop_neg_disp_z_mm": 8.0,
    "real_src_active_p90": 25.0,
    "real_src_active_frac14": 0.18,
    "sim_src_min_p90": 16.0,
    "sim_src_min_frac14": 0.10,
    "real_dst_active_p90": 25.0,
    "real_dst_active_frac14": 0.15,
    "real_dst_active_mean": 10.0,
    "sim_dst_min_p90": 20.0,
    "sim_dst_min_frac14": 0.12,
    "sim_dst_min_mean": 8.0,
    "max_dst_terminal_occ_frac": 0.60,
    "max_excess_sim_global_change_frac": 0.45,
    "calm_real_global_change_frac": 0.25,
    "vlm_min_action_alignment": 0.70,
    "vlm_min_terminal_state_alignment": 0.70,
    "vlm_min_camera_unobstructed": 0.75,
    "vlm_min_physical_visual_realism": 0.65,
}

VLM_RUBRIC_KEYS = (
    "action_alignment",
    "terminal_state_alignment",
    "camera_unobstructed",
    "physical_visual_realism",
)

VLM_ACTION_FIDELITY_KEYS = (
    "grasp_vs_push_match",
    "trajectory_arc_match",
    "active_arm_match",
)

_ACTION_PLAN_V30_SCHEMA_VERSION = "real2sim_action_plan_v3.0"
_VALID_ACTION_PRIMITIVES = frozenset({
    "pick_and_place",
    "place_into_container",
    "stack_on_object",
    "planar_push",
    "bimanual_handoff",
    "cloth_fold_or_wipe",
    "articulate_in_place",
})
_VALID_PRIMARY_ARM_SIDES = frozenset({"left", "right", "bimanual", "unknown"})
_VALID_STEP_ARM_SIDES = frozenset({"left", "right", "bimanual", "auto"})
_VALID_COORDINATION_MODES = frozenset({"single_arm", "bimanual_sync", "bimanual_handoff", "sequential_multi_step"})

MANDATORY_E2RUA_PROBES = (
    "p_2d_to_3d_ok",
    "p_penetration_ok",
    "p_balance_ok",
    "p_move_direction_ok",
    "p_release_detachment_ok",
)

_SHA256_HEX_RE = re.compile(r"^[0-9a-f]{64}$")
_CONTAINER_INTERIOR_RE = re.compile(
    r"\b(?:in|inside|into)\s+(?:an?\s+|the\s+|this\s+|that\s+)?(?:[a-z]+\s+){0,3}"
    r"(?:box|bin|basket|bowl|container|drawer|crate|cup|mug|jar|bucket|pot|pan|bag|case|slot|toaster|tray)\b",
    re.IGNORECASE,
)
_CLAUSE_NEGATION_RE = re.compile(
    r"(?:\b(?:not|never|cannot|outside|out\s+of|next\s+to|beside|avoid|without)\b|\b[a-z]+n't\b)",
    re.IGNORECASE,
)
_CLAUSE_BOUNDARY_RE = re.compile(
    r"[,;.\n]|\b(?:but|and|then|instead|rather|yet|however|while)\b",
    re.IGNORECASE,
)
_LIFT_VERB_RE = re.compile(r"\b(?:lift|raise|elevate|hold\s+up)\b", re.IGNORECASE)
_EXPLICIT_TERMINAL_ELEVATION_RE = re.compile(
    r"\b(?:hold|holding|keep\s+(?:(?:it|the|a|an)\s+)?(?:up|elevated|lifted|raised)|"
    r"suspend|hover|in\s+the\s+air|in\s+midair|at\s+that\s+height|stack|on\s+top\s+of)\b",
    re.IGNORECASE,
)
_PLACE_VERB_RE = re.compile(
    r"\b(?:place|put|set|drop|move|transfer|deposit|rest|lay|stack|insert|slide|push|wipe|sweep|pour|lower|return)\b",
    re.IGNORECASE,
)
_COMPOUND_ACTION_RE = re.compile(
    r"\b(?:open|close|unscrew|screw|lid|cap|pour|tilt|press|button|switch|fold|unfold|zip|unzip|cut|stir|wipe|scrub|insert|plug|unplug)\b",
    re.IGNORECASE,
)
_FENCE_BLOCK_RE = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.DOTALL | re.IGNORECASE)

VLM_JUDGE_PROMPT = (
    "You are an independent robotics simulation visual-semantic auditor. "
    "You are given a 2x3 comparison grid of 6 RGB frames from an anonymous manipulation episode: "
    "Top row = REAL demonstration at [t=0, mid, end]; "
    "Bottom row = SIMULATED replay at [t=0, mid, end]. "
    "Judge ONLY from the visible evidence in the 6 frames. Ignore any claims not visible in the images. "
    "Be strict and fail-closed: if the robot torso/arm severely blocks the simulated camera, if the target object "
    "never arrives at the destination or stays stuck in midair, if a bystander/container is knocked away, or if "
    "the simulated action degrades a lift/open/pour/insert task into a wrong planar push or uses the wrong arm, "
    "score low and set overall_pass=false. "
    "Score each of the 4 dimensions as a float in [0.0, 1.0]:\n"
    "1. action_alignment: does the simulated manipulation action and mid-frame motion trajectory match REAL mid?\n"
    "2. terminal_state_alignment: does the final object position, support/container placement, orientation, and release match REAL end?\n"
    "3. camera_unobstructed: is the SIM camera view clear of foreground robot torso/arm occlusion across mid and end?\n"
    "4. physical_visual_realism: is the SIM scene physically plausible (no floating/stuck objects, severe clipping, explosions, or collateral knocks)?\n"
    "Also judge mid-frame motion-trajectory fidelity booleans under action_fidelity:\n"
    "- grasp_vs_push_match: true iff SIM uses the same grasp/lift vs planar-push modality as REAL mid (false if REAL lifts/grasps while SIM merely pushes/drags).\n"
    "- trajectory_arc_match: true iff SIM mid-frame elevation/arc and transport path faithfully match REAL mid.\n"
    "- active_arm_match: true iff SIM uses the same arm side (left/right/bimanual) as REAL mid.\n"
    "Return ONLY one valid JSON object with exact schema:\n"
    '{"action_alignment": 0.0, "terminal_state_alignment": 0.0, '
    '"camera_unobstructed": 0.0, "physical_visual_realism": 0.0, '
    '"action_fidelity": {"grasp_vs_push_match": false, "trajectory_arc_match": false, "active_arm_match": false}, '
    '"overall_pass": false, "failure_modes": ["short_snake_case_tag"], '
    '"rationale": "brief factual visual summary"}'
)


def sha256_file(path: Path) -> str | None:
    if not path.is_file():
        return None
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _is_valid_sha256(val: Any) -> bool:
    return isinstance(val, str) and bool(_SHA256_HEX_RE.match(val.lower()))


def _finite_float(val: Any) -> float | None:
    if isinstance(val, bool) or val is None:
        return None
    if not isinstance(val, (int, float, np.integer, np.floating)):
        return None
    try:
        fv = float(val)
    except (OverflowError, ValueError, TypeError):
        return None
    return fv if math.isfinite(fv) else None


_THRESHOLD_DOMAINS: dict[str, tuple[float, float]] = {
    "max_penetration_mm": (0.0, 500.0),
    "max_settle_drift_3s_mm": (0.0, 500.0),
    "max_new_occ_cc_roi": (0.01, 1.0),
    "sustained_occ_roi_level": (0.01, 1.0),
    "max_sustained_occ_frac": (0.01, 1.0),
    "max_terminal_occ_cc_roi": (0.01, 1.0),
    "min_edge_retention_with_change": (0.0, 1.0),
    "edge_collapse_changed_roi": (0.01, 1.0),
    "min_frame_std": (0.0, 128.0),
    "max_dark_frac_lt12": (0.01, 1.0),
    "min_motion_step_diff": (0.0, 255.0),
    "max_bystander_disp_mm": (0.0, 1000.0),
    "max_container_disp_mm": (0.0, 1000.0),
    "max_container_tilt_deg": (0.0, 180.0),
    "min_container_interior_margin_mm": (-100.0, 500.0),
    "min_container_footprint_inside_ratio": (0.0, 1.0),
    "max_container_floor_below_tol_mm": (0.0, 500.0),
    "max_goal_xy_err_mm": (0.0, 5000.0),
    "min_lift_only_disp_z_mm": (0.0, 5000.0),
    "min_tabletop_hop_peak_lift_mm": (0.0, 5000.0),
    "max_tabletop_hop_neg_disp_z_mm": (0.0, 50.0),
    "real_src_active_p90": (0.0, 255.0),
    "real_src_active_frac14": (0.0, 1.0),
    "sim_src_min_p90": (0.0, 255.0),
    "sim_src_min_frac14": (0.0, 1.0),
    "real_dst_active_p90": (0.0, 255.0),
    "real_dst_active_frac14": (0.0, 1.0),
    "real_dst_active_mean": (0.0, 255.0),
    "sim_dst_min_p90": (0.0, 255.0),
    "sim_dst_min_frac14": (0.0, 1.0),
    "sim_dst_min_mean": (0.0, 255.0),
    "max_dst_terminal_occ_frac": (0.01, 1.0),
    "max_excess_sim_global_change_frac": (0.01, 1.0),
    "calm_real_global_change_frac": (0.0, 1.0),
    "vlm_min_action_alignment": (0.0, 1.0),
    "vlm_min_terminal_state_alignment": (0.0, 1.0),
    "vlm_min_camera_unobstructed": (0.0, 1.0),
    "vlm_min_physical_visual_realism": (0.0, 1.0),
}
assert set(_THRESHOLD_DOMAINS) == set(DEFAULT_THRESHOLDS), "threshold domain map out of sync"

def _validate_thresholds(overrides: Mapping[str, Any] | None) -> dict[str, float]:
    """Validate and merge threshold overrides, rejecting unknown keys, NaN/Inf, booleans, and out-of-domain bounds."""
    merged: dict[str, float] = dict(DEFAULT_THRESHOLDS)
    if overrides is None:
        return merged
    if not isinstance(overrides, Mapping):
        raise ValueError("thresholds_must_be_mapping")
    for k, raw_v in overrides.items():
        if not isinstance(k, str) or k not in DEFAULT_THRESHOLDS:
            raise ValueError(f"unknown_threshold_key:{k}")
        fv = _finite_float(raw_v)
        if fv is None:
            raise ValueError(f"invalid_nonfinite_threshold:{k}={raw_v!r}")
        lo, hi = _THRESHOLD_DOMAINS[k]
        if not (lo <= fv <= hi):
            raise ValueError(f"threshold_out_of_domain:{k}={fv} not in [{lo}, {hi}]")
        merged[k] = fv
    return merged


def _nonneg_float(val: Any) -> float | None:
    fv = _finite_float(val)
    return fv if (fv is not None and fv >= 0.0) else None


def _strict_bool(val: Any) -> bool | None:
    return val if isinstance(val, bool) else None


def _reject_nonfinite_json_constant(token: str) -> Any:
    raise ValueError(f"nonfinite_json_constant:{token}")


def _reject_duplicate_json_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in pairs:
        if k in out:
            raise ValueError(f"duplicate_json_key:{k}")
        out[k] = v
    return out


def _read_regular_file_once_bounded(path: Path, max_bytes: int) -> tuple[bytes, str]:
    """Single-open bounded read returning (exact_bytes, sha256_hex) with zero hash-vs-consume race."""
    fd = os.open(str(path), os.O_RDONLY)
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise ValueError("not_regular_file")
        if st.st_size > max_bytes:
            raise ValueError(f"file_too_large:{st.st_size}")
        chunks: list[bytes] = []
        h = hashlib.sha256()
        total = 0
        while True:
            chunk = os.read(fd, min(1 << 20, max_bytes + 1 - total))
            if not chunk:
                break
            total += len(chunk)
            if total > max_bytes:
                raise ValueError(f"file_too_large:{total}")
            h.update(chunk)
            chunks.append(chunk)
        return b"".join(chunks), h.hexdigest()
    finally:
        os.close(fd)


def _load_json_object_strict(path: Path, label: str) -> tuple[dict[str, Any] | None, str | None, str | None]:
    """Single-open hash-and-parse for JSON inputs so verified SHA-256 matches the exact parsed bytes."""
    if not path.is_file():
        return None, None, f"{label}_file_not_found"
    try:
        raw_bytes, digest = _read_regular_file_once_bounded(path, MAX_JSON_INPUT_BYTES)
        obj = json.loads(
            raw_bytes.decode("utf-8"),
            parse_constant=_reject_nonfinite_json_constant,
            object_pairs_hook=_reject_duplicate_json_keys,
        )
        if not isinstance(obj, dict):
            return None, digest, f"{label}_not_json_object"
        return obj, digest, None
    except Exception as exc:
        return None, None, f"{label}_load_error:{type(exc).__name__}"


def _sanitize_json(obj: Any) -> Any:
    if isinstance(obj, bool) or obj is None or isinstance(obj, (str, int)):
        return obj
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, (np.floating, np.integer)):
        v = obj.item()
        if isinstance(v, float) and not math.isfinite(v):
            return None
        return v
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, dict):
        return {str(k): _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json(v) for v in obj]
    return str(obj)


def decode_sampled_frames(
    video_path: Path,
    max_samples: int = 30,
) -> tuple[list[np.ndarray], dict[str, Any]]:
    """Snapshot video bytes once (computing SHA-256 on the exact decoded bytes) and stream-decode with strict bounds."""
    meta: dict[str, Any] = {
        "path": str(video_path),
        "exists": video_path.is_file(),
        "sha256": None,
        "ok": False,
        "error": None,
        "reported_frames": 0,
        "decoded_frames": 0,
        "sampled_frames": 0,
        "width": 0,
        "height": 0,
        "fps": 0.0,
        "sampled_indices": [],
    }
    if not video_path.is_file():
        meta["error"] = "file_not_found"
        return [], meta

    # Copy exact bytes from single open into a private 0700 temp snapshot while hashing, eliminating TOCTOU
    with tempfile.TemporaryDirectory(prefix="stv_vid_") as snap_dir:
        os.chmod(snap_dir, 0o700)
        suffix = video_path.suffix if re.fullmatch(r"\.[a-zA-Z0-9]{1,8}", video_path.suffix) else ".mp4"
        snap_path = Path(snap_dir) / f"snapshot{suffix}"
        try:
            src_fd = os.open(str(video_path), os.O_RDONLY)
            try:
                st = os.fstat(src_fd)
                if not stat.S_ISREG(st.st_mode):
                    meta["error"] = "not_regular_file"
                    return [], meta
                if st.st_size > MAX_VIDEO_FILE_BYTES:
                    meta["error"] = f"video_file_too_large:{st.st_size}"
                    return [], meta
                h_sha = hashlib.sha256()
                total_b = 0
                dst_fd = os.open(str(snap_path), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
                try:
                    with os.fdopen(dst_fd, "wb") as dst_f:
                        while True:
                            chunk = os.read(src_fd, 1 << 20)
                            if not chunk:
                                break
                            total_b += len(chunk)
                            if total_b > MAX_VIDEO_FILE_BYTES:
                                meta["error"] = f"video_file_too_large:{total_b}"
                                return [], meta
                            h_sha.update(chunk)
                            dst_f.write(chunk)
                except Exception:
                    raise
                meta["sha256"] = h_sha.hexdigest()
            finally:
                os.close(src_fd)
        except Exception as exc:
            meta["error"] = f"video_snapshot_error:{type(exc).__name__}"
            return [], meta

        cap = cv2.VideoCapture(str(snap_path))
        if not cap.isOpened():
            meta["error"] = "cannot_open_video"
            return [], meta

        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        rep_count = int(round(float(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0.0)))
        rep_w = int(round(float(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0.0)))
        rep_h = int(round(float(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0.0)))
        meta["reported_frames"] = max(0, rep_count)
        meta["fps"] = round(fps, 3) if math.isfinite(fps) else 0.0

        if rep_w > MAX_VIDEO_DIM or rep_h > MAX_VIDEO_DIM:
            cap.release()
            meta["error"] = f"resolution_exceeds_limit:{rep_w}x{rep_h}"
            return [], meta
        if rep_count > MAX_VIDEO_FRAMES:
            cap.release()
            meta["error"] = f"frame_count_exceeds_limit:{rep_count}"
            return [], meta

        n_keep = max(3, int(max_samples))
        target_set: set[int] | None = None
        if rep_count >= 2:
            idx_s = set(np.rint(np.linspace(0, rep_count - 1, min(n_keep, rep_count))).astype(int).tolist())
            idx_s.add(0)
            idx_s.add(rep_count // 2)
            idx_s.add(rep_count - 1)
            target_set = idx_s

        kept_by_idx: dict[int, np.ndarray] = {}
        last_frame: np.ndarray | None = None
        last_idx = -1
        w0 = h0 = 0
        decoded = 0
        err: str | None = None

        try:
            while True:
                ok, fr = cap.read()
                if not ok or fr is None:
                    break
                if decoded >= MAX_VIDEO_FRAMES:
                    err = f"decoded_frames_exceed_limit:{MAX_VIDEO_FRAMES}"
                    break
                if fr.ndim != 3 or fr.shape[2] != 3:
                    err = "invalid_frame_channels"
                    break
                fh, fw = fr.shape[:2]
                if decoded == 0:
                    h0, w0 = int(fh), int(fw)
                    if w0 < 32 or h0 < 32:
                        err = f"resolution_too_small:{w0}x{h0}"
                        break
                    if w0 > MAX_VIDEO_DIM or h0 > MAX_VIDEO_DIM:
                        err = f"resolution_exceeds_limit:{w0}x{h0}"
                        break
                elif (fh, fw) != (h0, w0):
                    err = "inconsistent_frame_dimensions"
                    break

                if target_set is not None:
                    if decoded in target_set:
                        kept_by_idx[decoded] = fr
                else:
                    kept_by_idx[decoded] = fr
                    if len(kept_by_idx) > n_keep * 2:
                        all_k = sorted(kept_by_idx.keys())
                        pick = sorted(set(np.rint(np.linspace(0, len(all_k) - 1, n_keep)).astype(int).tolist()))
                        pick_keys = {all_k[p] for p in pick}
                        kept_by_idx = {k: kept_by_idx[k] for k in all_k if k in pick_keys}

                last_frame = fr
                last_idx = decoded
                decoded += 1
        finally:
            cap.release()

    meta["decoded_frames"] = decoded
    meta["width"] = w0
    meta["height"] = h0

    if err is not None:
        meta["error"] = err
        return [], meta
    if decoded < 2:
        meta["error"] = f"insufficient_frames:{decoded}"
        return [], meta
    if rep_count >= 10 and decoded < int(math.floor(rep_count * 0.85)):
        meta["error"] = f"video_truncated_decode:{decoded}<{rep_count}"
        return [], meta

    if last_frame is not None and last_idx >= 0:
        kept_by_idx[last_idx] = last_frame

    indices = sorted(kept_by_idx.keys())
    if len(indices) > n_keep + 2:
        pick = sorted(set(np.rint(np.linspace(0, len(indices) - 1, n_keep)).astype(int).tolist()))
        pick_set = {indices[p] for p in pick}
        pick_set.add(indices[0])
        pick_set.add(indices[len(indices) // 2])
        pick_set.add(indices[-1])
        indices = sorted(pick_set)

    sampled = [kept_by_idx[i] for i in indices]
    if len(sampled) < 2:
        meta["error"] = "insufficient_sampled_frames"
        return [], meta

    meta["sampled_indices"] = indices
    meta["sampled_frames"] = len(sampled)
    meta["ok"] = True
    return sampled, meta


def _largest_cc_frac(binary_u8: np.ndarray) -> float:
    area = float(max(1, binary_u8.shape[0] * binary_u8.shape[1]))
    n_cc, _, stats, _ = cv2.connectedComponentsWithStats(binary_u8, connectivity=8)
    if n_cc <= 1:
        return 0.0
    return float(stats[1:, cv2.CC_STAT_AREA].max()) / area


def _compute_occlusion_frame_stats(
    frame_bgr: np.ndarray,
    frame0_bgr: np.ndarray,
    roi: tuple[int, int, int, int],
    kernel: np.ndarray,
    edges0_density: float,
) -> dict[str, Any]:
    y0, y1, x0, x1 = roi

    hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    sat = hsv[:, :, 1]

    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    grad = cv2.magnitude(gx, gy)
    grad_blur = cv2.blur(grad, (11, 11))

    diff0 = np.abs(frame_bgr.astype(np.float32) - frame0_bgr.astype(np.float32)).mean(axis=2)
    changed_mask = diff0 > 18.0
    changed_roi_frac = float(changed_mask[y0:y1, x0:x1].mean())

    low_tex_achrom = ((sat < 55) & (grad_blur < 24.0)).astype(np.uint8)
    closed_achrom = cv2.morphologyEx(low_tex_achrom, cv2.MORPH_CLOSE, kernel)
    new_occ_achrom = cv2.morphologyEx(((closed_achrom > 0) & changed_mask).astype(np.uint8), cv2.MORPH_CLOSE, kernel)

    smooth_any = (grad_blur < 18.0).astype(np.uint8)
    closed_smooth = cv2.morphologyEx(smooth_any, cv2.MORPH_CLOSE, kernel)
    new_occ_smooth = cv2.morphologyEx(((closed_smooth > 0) & changed_mask).astype(np.uint8), cv2.MORPH_CLOSE, kernel)

    achrom_cc_roi = _largest_cc_frac(new_occ_achrom[y0:y1, x0:x1])
    smooth_cc_roi = _largest_cc_frac(new_occ_smooth[y0:y1, x0:x1])
    new_cc_roi = max(achrom_cc_roi, smooth_cc_roi)

    achrom_cc_full = _largest_cc_frac(new_occ_achrom)
    smooth_cc_full = _largest_cc_frac(new_occ_smooth)
    new_cc_full = max(achrom_cc_full, smooth_cc_full)

    raw_achrom_cc_full = _largest_cc_frac(closed_achrom)
    raw_smooth_cc_full = _largest_cc_frac(closed_smooth)
    raw_lowtex_cc_full = max(raw_achrom_cc_full, raw_smooth_cc_full)

    edges_roi = float((cv2.Canny(gray[y0:y1, x0:x1], 50, 150) > 0).mean())
    edge_ratio = float(edges_roi / max(edges0_density, 1e-4))
    dark_frac = float(((frame_bgr[:, :, 0] < 12) & (frame_bgr[:, :, 1] < 12) & (frame_bgr[:, :, 2] < 12)).mean())
    frame_std = float(gray.std())

    return {
        "new_occ_cc_roi": new_cc_roi,
        "new_occ_cc_full": new_cc_full,
        "raw_lowtex_cc_full": raw_lowtex_cc_full,
        "changed_roi_frac": changed_roi_frac,
        "edge_ratio": edge_ratio,
        "edges_roi": edges_roi,
        "dark_frac": dark_frac,
        "frame_std": frame_std,
        "new_occ_mask": (new_occ_achrom > 0) | (new_occ_smooth > 0),
    }


def check_main_view_occlusion(
    sim_main_frames: list[np.ndarray],
    real_frames: list[np.ndarray] | None = None,
    thresholds: Mapping[str, float] = DEFAULT_THRESHOLDS,
) -> tuple[dict[str, Any], np.ndarray | None]:
    """Detect catastrophic foreground torso/arm occlusion, edge collapse, or blank initial view in sim_main."""
    thresholds = _validate_thresholds(thresholds)
    fail_reasons: list[str] = []
    if len(sim_main_frames) < 2:
        return {
            "pass": False,
            "fail_reasons": ["sim_main_insufficient_frames"],
            "metrics": {},
        }, None

    f0 = sim_main_frames[0]
    h, w = f0.shape[:2]
    y0, y1 = int(round(h * 0.15)), int(round(h * 0.95))
    x0, x1 = int(round(w * 0.10)), int(round(w * 0.90))
    roi = (y0, y1, x0, x1)

    k_sz = max(7, int(round(min(h, w) * 0.031)) | 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_sz, k_sz))

    gray0 = cv2.cvtColor(f0, cv2.COLOR_BGR2GRAY)
    edges0_density = float((cv2.Canny(gray0[y0:y1, x0:x1], 50, 150) > 0).mean())

    st0 = _compute_occlusion_frame_stats(f0, f0, roi, kernel, edges0_density)
    series: list[dict[str, Any]] = []
    step_diffs: list[float] = []
    for i, fr in enumerate(sim_main_frames):
        st = _compute_occlusion_frame_stats(fr, f0, roi, kernel, edges0_density)
        series.append(st)
        if i > 0:
            sd = float(np.abs(fr.astype(np.float32) - sim_main_frames[i - 1].astype(np.float32)).mean())
            step_diffs.append(sd)

    n = len(series)
    post0 = series[1:]
    term_start = max(1, int(math.floor(n * 0.80)))
    term_slice = series[term_start:]

    max_new_occ_roi = max(s["new_occ_cc_roi"] for s in post0)
    max_new_occ_full = max(s["new_occ_cc_full"] for s in post0)
    sustained_gt_40 = float(np.mean([s["new_occ_cc_roi"] >= thresholds["sustained_occ_roi_level"] for s in series]))
    sustained_gt_55 = float(np.mean([s["new_occ_cc_roi"] >= thresholds["max_new_occ_cc_roi"] for s in series]))
    terminal_new_occ_roi = max(s["new_occ_cc_roi"] for s in term_slice)
    min_edge_ratio = min(s["edge_ratio"] for s in post0)
    edge_collapse_hit = any(
        (s["edge_ratio"] < thresholds["min_edge_retention_with_change"])
        and (s["changed_roi_frac"] >= thresholds["edge_collapse_changed_roi"])
        for s in post0
    )
    max_dark_frac = max(s["dark_frac"] for s in series)
    min_frame_std = min(s["frame_std"] for s in series)
    max_step_diff = max(step_diffs) if step_diffs else 0.0

    t0_blank_or_occluded = False
    real0_edges = None
    if real_frames:
        r0 = cv2.resize(real_frames[0], (w, h), interpolation=cv2.INTER_AREA)
        r0_gray = cv2.cvtColor(r0, cv2.COLOR_BGR2GRAY)
        real0_edges = float((cv2.Canny(r0_gray[y0:y1, x0:x1], 50, 150) > 0).mean())
        if edges0_density < 0.004 and real0_edges >= 0.015:
            t0_blank_or_occluded = True
    if st0["frame_std"] < thresholds["min_frame_std"] or st0["dark_frac"] > thresholds["max_dark_frac_lt12"]:
        t0_blank_or_occluded = True

    if t0_blank_or_occluded:
        fail_reasons.append("sim_main_initial_frame_occluded_or_blank")
    if max_new_occ_roi >= thresholds["max_new_occ_cc_roi"]:
        fail_reasons.append(f"main_view_foreground_occlusion:{max_new_occ_roi:.3f}")
    if sustained_gt_40 >= thresholds["max_sustained_occ_frac"]:
        fail_reasons.append(f"sustained_main_view_occlusion:{sustained_gt_40:.3f}")
    if terminal_new_occ_roi >= thresholds["max_terminal_occ_cc_roi"]:
        fail_reasons.append(f"terminal_view_occluded:{terminal_new_occ_roi:.3f}")
    if edge_collapse_hit:
        fail_reasons.append(f"main_view_workspace_edge_collapse:{min_edge_ratio:.3f}")
    if max_dark_frac > thresholds["max_dark_frac_lt12"]:
        fail_reasons.append(f"sim_main_black_frame_collapse:{max_dark_frac:.3f}")
    if min_frame_std < thresholds["min_frame_std"]:
        fail_reasons.append(f"sim_main_uniform_frame_collapse:{min_frame_std:.2f}")

    result = {
        "pass": len(fail_reasons) == 0,
        "fail_reasons": fail_reasons,
        "metrics": {
            "sampled_frames": n,
            "t0_edges_roi": round(edges0_density, 5),
            "real_t0_edges_roi": round(real0_edges, 5) if real0_edges is not None else None,
            "t0_raw_lowtex_cc_full": round(st0["raw_lowtex_cc_full"], 4),
            "t0_blank_or_occluded": t0_blank_or_occluded,
            "max_new_occ_cc_roi": round(max_new_occ_roi, 4),
            "max_new_occ_cc_full": round(max_new_occ_full, 4),
            "sustained_occ_frac_gt_40": round(sustained_gt_40, 4),
            "sustained_occ_frac_gt_55": round(sustained_gt_55, 4),
            "terminal_new_occ_cc_roi": round(terminal_new_occ_roi, 4),
            "min_edge_retention_ratio": round(min_edge_ratio, 4),
            "edge_collapse_detected": edge_collapse_hit,
            "max_dark_frac_lt12": round(max_dark_frac, 4),
            "min_frame_std": round(min_frame_std, 2),
            "max_interframe_diff": round(max_step_diff, 3),
        },
    }
    return result, series[-1]["new_occ_mask"]


def check_action_view_sanity(
    sim_action_frames: list[np.ndarray],
    expect_motion: bool = True,
    thresholds: Mapping[str, float] = DEFAULT_THRESHOLDS,
) -> dict[str, Any]:
    """Verify 3rd-person action video is non-collapsed and exhibits motion when expected."""
    thresholds = _validate_thresholds(thresholds)
    fail_reasons: list[str] = []
    if len(sim_action_frames) < 2:
        return {"pass": False, "fail_reasons": ["sim_action_insufficient_frames"], "metrics": {}}

    stds = []
    darks = []
    step_diffs = []
    for i, fr in enumerate(sim_action_frames):
        gray = cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY)
        stds.append(float(gray.std()))
        darks.append(float(((fr[:, :, 0] < 12) & (fr[:, :, 1] < 12) & (fr[:, :, 2] < 12)).mean()))
        if i > 0:
            step_diffs.append(float(np.abs(fr.astype(np.float32) - sim_action_frames[i - 1].astype(np.float32)).mean()))

    min_std = min(stds)
    max_dark = max(darks)
    max_step = max(step_diffs) if step_diffs else 0.0
    end_diff = float(np.abs(sim_action_frames[-1].astype(np.float32) - sim_action_frames[0].astype(np.float32)).mean())

    if min_std < thresholds["min_frame_std"]:
        fail_reasons.append(f"sim_action_uniform_collapse:{min_std:.2f}")
    if max_dark > thresholds["max_dark_frac_lt12"]:
        fail_reasons.append(f"sim_action_black_collapse:{max_dark:.3f}")
    if expect_motion and max_step < thresholds["min_motion_step_diff"]:
        fail_reasons.append(f"sim_action_frozen_static:{max_step:.3f}")

    return {
        "pass": len(fail_reasons) == 0,
        "fail_reasons": fail_reasons,
        "metrics": {
            "sampled_frames": len(sim_action_frames),
            "min_frame_std": round(min_std, 2),
            "max_dark_frac_lt12": round(max_dark, 4),
            "max_interframe_diff": round(max_step, 3),
            "start_to_end_mean_diff": round(end_diff, 3),
        },
    }


def check_artifact_binding(
    *,
    real_meta: Mapping[str, Any],
    sim_main_meta: Mapping[str, Any],
    sim_action_meta: Mapping[str, Any],
    verify_report: Mapping[str, Any] | None,
    verify_report_sha256: str | None,
    vision_spec: Mapping[str, Any] | None,
    vision_spec_sha256: str | None,
    action_plan_sha256: str | None = None,
    artifact_manifest_path: Path | None = None,
    require_sim_video_hash_binding: bool = False,
) -> dict[str, Any]:
    """Verify cross-artifact SHA-256 and render-resolution consistency across media, spec, report, and manifest."""
    fail_reasons: list[str] = []
    advisories: list[str] = []
    sim_main_hash_bound = False
    sim_action_hash_bound = False

    real_sha = real_meta.get("sha256")
    sim_main_sha = sim_main_meta.get("sha256")
    sim_action_sha = sim_action_meta.get("sha256")

    vs_vid_sha = vision_spec.get("source_video_sha256") if isinstance(vision_spec, Mapping) else None
    source_video_bound = False
    if vision_spec is not None:
        if not _is_valid_sha256(vs_vid_sha):
            fail_reasons.append("artifact_binding_missing_or_invalid_source_video_sha256")
        elif real_sha is None or str(vs_vid_sha).lower() != str(real_sha).lower():
            fail_reasons.append("artifact_binding_source_video_sha256_mismatch")
        else:
            source_video_bound = True

    vs_scene_sha = vision_spec.get("scene_sha256") if isinstance(vision_spec, Mapping) else None
    vr_scene_sha = verify_report.get("scene_sha256") if isinstance(verify_report, Mapping) else None
    scene_bound = False
    if vision_spec is not None and verify_report is not None:
        if not _is_valid_sha256(vs_scene_sha) or not _is_valid_sha256(vr_scene_sha):
            fail_reasons.append("artifact_binding_missing_or_invalid_scene_sha256")
        elif str(vs_scene_sha).lower() != str(vr_scene_sha).lower():
            fail_reasons.append("artifact_binding_scene_sha256_mismatch")
        else:
            scene_bound = True

    if isinstance(verify_report, Mapping):
        if verify_report.get("renderer") == "disabled":
            fail_reasons.append("artifact_binding_verify_report_renderer_disabled")
        videos = verify_report.get("videos")
        if not isinstance(videos, Mapping) or not isinstance(videos.get("main"), str) or not videos["main"].strip():
            fail_reasons.append("artifact_binding_verify_report_missing_main_video")
        if not isinstance(videos, Mapping) or not isinstance(videos.get("action"), str) or not videos["action"].strip():
            fail_reasons.append("artifact_binding_verify_report_missing_action_video")
        res = verify_report.get("render_resolution")
        if (
            not isinstance(res, list)
            or len(res) != 2
            or any(isinstance(x, bool) or not isinstance(x, int) or x <= 0 for x in res)
        ):
            fail_reasons.append("artifact_binding_invalid_render_resolution")
        elif sim_main_meta.get("ok"):
            if [int(sim_main_meta["width"]), int(sim_main_meta["height"])] != [int(res[0]), int(res[1])]:
                fail_reasons.append(
                    f"artifact_binding_resolution_mismatch:sim={sim_main_meta['width']}x{sim_main_meta['height']},vr={res[0]}x{res[1]}"
                )

        vshas = verify_report.get("videos_sha256")
        if vshas is not None:
            if not isinstance(vshas, Mapping):
                fail_reasons.append("artifact_binding_malformed_videos_sha256")
            else:
                m_sha = vshas.get("main")
                a_sha = vshas.get("action")
                if not _is_valid_sha256(m_sha) or sim_main_sha is None or str(m_sha).lower() != str(sim_main_sha).lower():
                    fail_reasons.append("artifact_binding_sim_main_sha256_mismatch")
                else:
                    sim_main_hash_bound = True
                if not _is_valid_sha256(a_sha) or sim_action_sha is None or str(a_sha).lower() != str(sim_action_sha).lower():
                    fail_reasons.append("artifact_binding_sim_action_sha256_mismatch")
                else:
                    sim_action_hash_bound = True

    manifest_ok = None
    manifest_sha: str | None = None
    if artifact_manifest_path is not None:
        man_obj, manifest_sha, man_err = _load_json_object_strict(artifact_manifest_path, "artifact_manifest")
        if man_err or man_obj is None:
            fail_reasons.append(man_err or "artifact_manifest_invalid")
            manifest_ok = False
        else:
            expected_pairs = [
                ("real_mp4_sha256", real_sha),
                ("sim_main_mp4_sha256", sim_main_sha),
                ("sim_action_mp4_sha256", sim_action_sha),
                ("verify_report_sha256", verify_report_sha256),
                ("vision_spec_sha256", vision_spec_sha256),
            ]
            man_fails: list[str] = []
            for key, actual in expected_pairs:
                exp = man_obj.get(key)
                if not _is_valid_sha256(exp):
                    man_fails.append(f"artifact_manifest_invalid_{key}")
                elif actual is None or str(exp).lower() != str(actual).lower():
                    man_fails.append(f"artifact_manifest_mismatch_{key}")
            # Strictly verify action_plan_sha256 whenever present in manifest (backward-compatible with legacy manifests omitting it)
            if "action_plan_sha256" in man_obj:
                exp_ap = man_obj.get("action_plan_sha256")
                if not _is_valid_sha256(exp_ap):
                    man_fails.append("artifact_manifest_invalid_action_plan_sha256")
                elif action_plan_sha256 is None or str(exp_ap).lower() != str(action_plan_sha256).lower():
                    man_fails.append("artifact_manifest_mismatch_action_plan_sha256")
            if man_fails:
                fail_reasons.extend(man_fails)
                manifest_ok = False
            else:
                manifest_ok = True
                sim_main_hash_bound = True
                sim_action_hash_bound = True

    sim_videos_hash_bound = bool(sim_main_hash_bound and sim_action_hash_bound)
    if not sim_videos_hash_bound:
        if require_sim_video_hash_binding:
            fail_reasons.append("sim_videos_hash_binding_required_for_certification")
        else:
            advisories.append("sim_videos_not_hash_bound_provide_artifact_manifest")

    return {
        "pass": len(fail_reasons) == 0,
        "fail_reasons": list(dict.fromkeys(fail_reasons)),
        "advisories": advisories,
        "source_video_sha256_bound": source_video_bound,
        "scene_sha256_bound": scene_bound,
        "sim_videos_hash_bound": sim_videos_hash_bound,
        "artifact_manifest_path": str(artifact_manifest_path) if artifact_manifest_path is not None else None,
        "artifact_manifest_sha256": manifest_sha,
        "artifact_manifest_verified": manifest_ok,
    }


def _extract_action_texts(vision_spec: Mapping[str, Any]) -> list[str]:
    texts: list[str] = []
    top = vision_spec.get("deepseek_action")
    if isinstance(top, str) and top.strip():
        texts.append(top.strip())
    raw_objs = vision_spec.get("objects")
    if isinstance(raw_objs, list):
        for obj in raw_objs:
            if isinstance(obj, Mapping):
                sa = obj.get("semantic_action")
                if isinstance(sa, str) and sa.strip() and sa.strip() not in texts:
                    texts.append(sa.strip())
    return texts


def _per_object_action_text(vision_spec: Mapping[str, Any], obj_index: int) -> str:
    vobjs = vision_spec.get("objects")
    if isinstance(vobjs, list) and 0 <= obj_index < len(vobjs) and isinstance(vobjs[obj_index], Mapping):
        sa = vobjs[obj_index].get("semantic_action")
        if isinstance(sa, str) and sa.strip():
            return sa.strip()
        if len(vobjs) == 1:
            top = vision_spec.get("deepseek_action")
            if isinstance(top, str) and top.strip():
                return top.strip()
    return ""


def _has_positive_clause(action_text: str, pattern: re.Pattern[str]) -> bool:
    """Return True iff `pattern` occurs in at least one non-negated clause (split on punctuation & conjunctions)."""
    if not action_text:
        return False
    for m in pattern.finditer(action_text):
        pre = action_text[: m.start()]
        last_end = 0
        for b in _CLAUSE_BOUNDARY_RE.finditer(pre):
            last_end = b.end()
        local_clause_pre = pre[last_end:]
        if not _CLAUSE_NEGATION_RE.search(local_clause_pre):
            return True
    return False


def _requires_container_interior(action_text: str) -> bool:
    """Clause-scoped interior containment detector splitting on punctuation AND conjunctions."""
    return _has_positive_clause(action_text, _CONTAINER_INTERIOR_RE)


_SENTENCE_SEP_RE = re.compile(
    r"[;.\n]|,\s*(?:but|then|while|whereas)\b|\b(?:but|then|instead|rather|yet|however|while|whereas)\b",
    re.IGNORECASE,
)
_ACTION_VERB_STEM_PAT = (
    r"pick\s+up|hold\s+up|put\s+down|set\s+down|lift\s+up|raise\s+up|lay\s+down|place\s+down|"
    r"drop\s+off|take\s+out|pull\s+out|push\s+over|slide\s+over|move\s+over|flip\s+over|turn\s+over|"
    r"turn\s+on|turn\s+off|switch\s+on|switch\s+off|plug\s+in|zip\s+up|fold\s+up|screw\s+on|"
    r"open\s+up|close\s+up|wipe\s+down|clean\s+up|tidy\s+up|sort\s+out|stack\s+up|pour\s+out|"
    r"pick|grasp|grab|take|lift|raise|elevate|hold|place|put|set|drop|move|transfer|deposit|rest|lay|"
    r"stack|insert|slide|push|wipe|sweep|pour|lower|return|open|close|unscrew|screw|tilt|press|fold|"
    r"unfold|zip|unzip|cut|stir|scrub|plug|unplug|carry|fetch|retrieve|bring|deliver|store|pack|unpack|"
    r"align|arrange|rotate|twist|turn|flip|pull|drag|roll|hang|hook|unhook|attach|detach|connect|"
    r"disconnect|remove|extract|release|keep|leave|touch|tap|click|toggle|adjust|position|orient|"
    r"balance|scoop|dump|empty|fill|clean|brush|polish|mix|slice|chop|peel"
)
_AND_VERB_SPLIT_RE = re.compile(
    r"(?:,\s*(?:and\s+)?|\band\s+)(?=(?:(?:do\s+not|don't|never|avoid|without|not)\s+)?(?:"
    + _ACTION_VERB_STEM_PAT
    + r")\b)",
    re.IGNORECASE,
)
_LEADING_ACTION_VERB_RE = re.compile(
    r"^(?:(?:carefully|gently|slowly|firmly|directly|first|next|then|finally|also|now)\s*,?\s*)*"
    r"(?:" + _ACTION_VERB_STEM_PAT + r")\b"
    r"(?:\s+and\s+(?:" + _ACTION_VERB_STEM_PAT + r")\b)?\s*",
    re.IGNORECASE,
)
_INSTRUMENT_EFFECTOR_RE = re.compile(
    r"\b(?:with|using)\s+(?:the\s+)?(?:(?:left|right|robot|robotic|mechanical)\s+)*(?:hand|arm|gripper|end\s+effector)\b",
    re.IGNORECASE,
)
_ANAPHORA_PRONOUN_RE = re.compile(r"\b(?:it|them)\b", re.IGNORECASE)
_PLURAL_ANAPHORA_RE = re.compile(r"\bthem\b", re.IGNORECASE)
_DEST_PREP_SPLIT_RE = re.compile(r"\b(?:in|into|inside|on|onto|to|at|from|off|toward|towards|over|under|beside|next\s+to)\b", re.IGNORECASE)
_TOKEN_RE = re.compile(r"\d+(?:st|nd|rd|th)\b|[a-z]+|\d+")
_ORDINAL_TOKEN_RE = re.compile(r"^\d+(?:st|nd|rd|th)$")
_EXPLICIT_SINGULAR_DETS: frozenset[str] = frozenset({"a", "an", "one", "another"})
_NEUTRAL_DETS: frozenset[str] = frozenset({"the", "this", "that", "its", "my", "your"})
_SINGULAR_EMPHASIS_MODS: frozenset[str] = frozenset({"single", "sole", "individual", "one"})
_EXACT_CARDINAL_WORDS: dict[str, int] = {
    "both": 2, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8,
    "nine": 9, "ten": 10, "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14,
    "fifteen": 15, "sixteen": 16, "seventeen": 17, "eighteen": 18, "nineteen": 19, "twenty": 20,
}
_TARGET_STOPWORDS: frozenset[str] = frozenset({
    "an", "the", "this", "that", "it", "them", "its", "their", "my", "your",
    "in", "into", "inside", "on", "onto", "to", "at", "of", "from", "with", "by", "for", "up", "down",
    "over", "under", "near", "beside", "next", "out", "off", "and", "or", "but", "then", "while",
    "not", "do", "does", "did", "don", "t", "never", "avoid", "without", "cannot",
    "pick", "grasp", "grab", "take", "lift", "raise", "elevate", "hold", "place", "put", "set", "drop",
    "move", "transfer", "deposit", "rest", "lay", "stack", "insert", "slide", "push", "wipe", "sweep",
    "pour", "lower", "return", "open", "close", "unscrew", "screw", "tilt", "press", "fold", "unfold",
    "zip", "unzip", "cut", "stir", "scrub", "plug", "unplug",
    "carefully", "gently", "slowly", "firmly", "directly",
})
_UNCONDITIONAL_NONSINGULAR_WORDS: frozenset[str] = frozenset({
    # Plural, universal, or vague-scope determiners, pronouns, and quantifiers
    "all", "every", "each", "both", "several", "multiple", "many", "few", "some", "any", "most",
    "various", "numerous", "countless", "these", "those", "them", "they", "no", "none", "neither",
    "either", "more", "extra", "remaining", "rest", "remainder",
    # Cardinals != 1, fractions, and multipliers
    "zero", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven",
    "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen", "nineteen",
    "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety", "hundred",
    "thousand", "million", "billion", "dozen", "score", "half", "quarter", "double", "triple",
    "quadruple", "duo", "trio", "quartet", "pair", "couple",
    # Collective, group, or inherently aggregate nouns (note: standalone 'packet' is a single physical object; 'packet of ...' is rejected below)
    "set", "kit", "pack", "bundle", "bunch", "group", "cluster", "batch", "pile", "stack",
    "heap", "row", "line", "array", "series", "collection", "assortment", "selection", "variety",
    "lot", "number", "handful", "armful", "cutlery", "silverware", "flatware", "tableware",
    "cookware", "glassware", "chinaware", "hardware", "software", "laundry", "luggage", "baggage",
    "furniture", "equipment", "machinery", "jewelry", "jewellery", "produce", "merchandise",
    "stationery", "clutter", "trash", "garbage", "rubbish", "stuff", "gear", "ware", "debris",
    "amount", "quantity", "mass", "bulk", "volume", "supply", "stock", "load", "plenty", "bit",
    "portion", "cattle", "poultry", "vermin", "police", "folk", "people", "confetti", "graffiti",
    "spaghetti", "macaroni", "ravioli", "contents",
    # Irregular non-(-s) plurals (Germanic, Latin, Greek, Hebrew)
    "men", "women", "children", "feet", "teeth", "geese", "mice", "lice", "dice", "oxen", "brethren",
    "cacti", "fungi", "nuclei", "radii", "stimuli", "alumni", "syllabi", "foci", "octopi", "data",
    "criteria", "phenomena", "media", "bacteria", "memoranda", "addenda", "errata", "strata",
    "agenda", "formulae", "antennae", "larvae", "vertebrae", "alumnae", "nebulae", "cherubim",
    "seraphim",
})
_COLLECTIVE_MULTIPLIER_WORDS: frozenset[str] = frozenset({
    "pair", "pairs", "couple", "couples", "duo", "duos", "trio", "trios", "quartet", "quartets",
    "dozen", "dozens", "score", "scores", "set", "sets", "kit", "kits", "pack", "packs",
    "packet", "packets", "bundle", "bundles", "bunch", "bunches", "group", "groups",
    "cluster", "clusters", "batch", "batches", "pile", "piles", "stack", "stacks",
    "heap", "heaps", "row", "rows", "line", "lines", "array", "arrays", "series",
    "collection", "collections", "assortment", "assortments", "handful", "handfuls",
})


def _is_lift_without_place(action_text: str) -> bool:
    """Clause-scoped lift-without-place detector: negated placement clauses (e.g. 'do not put it down') do NOT cancel lift."""
    return bool(_has_positive_clause(action_text, _LIFT_VERB_RE) and not _has_positive_clause(action_text, _PLACE_VERB_RE))


def _is_explicit_terminal_elevation_action(action_text: str) -> bool:
    """Return True if action text explicitly demands terminal elevation, holding, stacking, or negated placement."""
    if not action_text:
        return False
    if _has_positive_clause(action_text, _EXPLICIT_TERMINAL_ELEVATION_RE):
        return True
    for clause in _CLAUSE_BOUNDARY_RE.split(action_text):
        if _PLACE_VERB_RE.search(clause) and _CLAUSE_NEGATION_RE.search(clause):
            return True
    return False


def _extract_peak_z_lift_mm(
    po_i: Mapping[str, Any],
    ns_rec: Mapping[str, Any] | None,
    e2_po_metrics: Mapping[str, Any] | None,
    e2_top_metrics: Mapping[str, Any] | None,
    *,
    is_primary: bool,
) -> tuple[float | None, bool]:
    """Extract and cross-check mid-trajectory peak_z_lift_mm across ALL records and alias keys.

    Returns (peak_lift_mm, invalid_flag). Any malformed value or contradiction > 15 mm across
    any source or alias fails closed.
    """
    keys = ("peak_z_lift_mm", "max_z_lift_mm", "peak_lift_mm")
    vals: list[float] = []
    sources: list[Mapping[str, Any]] = [po_i]
    if isinstance(ns_rec, Mapping):
        sources.append(ns_rec)
    if isinstance(e2_po_metrics, Mapping):
        sources.append(e2_po_metrics)
    if is_primary and isinstance(e2_top_metrics, Mapping):
        sources.append(e2_top_metrics)
    for src_m in sources:
        for k in keys:
            if k in src_m and src_m[k] is not None:
                fv = _finite_float(src_m[k])
                if fv is None or fv < -50.0 or fv > 5000.0:
                    return None, True
                vals.append(fv)
    if not vals:
        return None, False
    if max(vals) - min(vals) > 15.0:
        return None, True
    return float(min(vals)), False


def _is_same_height_tabletop_relocation(
    vobj_i: Mapping[str, Any] | None,
    action_plan_steps: list[Mapping[str, Any]] | None = None,
) -> bool:
    """Return True iff vision_spec geometry shows a horizontal tabletop hop (xy >= 25mm, |dz| < 15mm) without stack/container."""
    if action_plan_steps:
        for st in action_plan_steps:
            prim = str(st.get("action_primitive") or "").strip().lower()
            if prim in ("stack_on_object", "place_into_container"):
                return False
            if _strict_bool(st.get("target_container_present")) is True:
                return False
    if not isinstance(vobj_i, Mapping):
        return False
    s_raw = vobj_i.get("source_xyz")
    d_raw = vobj_i.get("destination_xyz")
    if not (isinstance(s_raw, (list, tuple)) and len(s_raw) == 3 and isinstance(d_raw, (list, tuple)) and len(d_raw) == 3):
        return False
    s_vals = [_finite_float(x) for x in s_raw]
    d_vals = [_finite_float(x) for x in d_raw]
    if any(v is None for v in s_vals) or any(v is None for v in d_vals):
        return False
    dx = float(d_vals[0]) - float(s_vals[0])  # type: ignore[arg-type]
    dy = float(d_vals[1]) - float(s_vals[1])  # type: ignore[arg-type]
    dz = float(d_vals[2]) - float(s_vals[2])  # type: ignore[arg-type]
    horiz_m = math.hypot(dx, dy)
    return bool(horiz_m >= 0.025 and abs(dz) < 0.015)


def _validate_waypoints_v30(wps: Any, tag: str, errs: list[str]) -> None:
    """Validate optional waypoint list invariants (monotonic t_norm in [0,1], finite xyz_m, uv_norm in [0,1])."""
    if wps is None:
        return
    if not isinstance(wps, list):
        errs.append(f"{tag}_not_list")
        return
    prev_t = -1.0
    for wi, wp in enumerate(wps):
        if not isinstance(wp, Mapping):
            errs.append(f"{tag}_{wi}_not_mapping")
            continue
        tn = _finite_float(wp.get("t_norm"))
        if tn is None or not (0.0 <= tn <= 1.0) or tn + 1e-9 < prev_t:
            errs.append(f"{tag}_{wi}_invalid_or_nonmonotonic_t_norm")
        else:
            prev_t = tn
        xyz = wp.get("xyz_m")
        if not (isinstance(xyz, (list, tuple)) and len(xyz) == 3 and all(_finite_float(v) is not None for v in xyz)):
            errs.append(f"{tag}_{wi}_invalid_xyz_m")
        if "uv_norm" in wp and wp["uv_norm"] is not None:
            uv = wp["uv_norm"]
            if not (
                isinstance(uv, (list, tuple))
                and len(uv) == 2
                and all((_finite_float(v) is not None and 0.0 <= float(_finite_float(v)) <= 1.0) for v in uv)
            ):
                errs.append(f"{tag}_{wi}_invalid_uv_norm")
        if "confidence" in wp and wp["confidence"] is not None:
            cf = _finite_float(wp["confidence"])
            if cf is None or not (0.0 <= cf <= 1.0):
                errs.append(f"{tag}_{wi}_invalid_confidence")


def _validate_action_plan_v30(plan_obj: Any) -> tuple[dict[str, Any] | None, list[str]]:
    """Fail-closed validator for real2sim_action_plan_v3.0 JSON."""
    if not isinstance(plan_obj, Mapping):
        return None, ["action_plan_not_mapping"]
    errs: list[str] = []
    if plan_obj.get("schema_version") != _ACTION_PLAN_V30_SCHEMA_VERSION:
        errs.append(f"action_plan_invalid_schema_version:{plan_obj.get('schema_version')!r}")
    src_sha = plan_obj.get("source_video_sha256")
    if not (isinstance(src_sha, str) and len(src_sha) == 64 and _is_valid_sha256(src_sha)):
        errs.append("action_plan_missing_or_invalid_source_video_sha256")
    scene_sha = plan_obj.get("scene_sha256")
    if not (isinstance(scene_sha, str) and len(scene_sha) == 64 and _is_valid_sha256(scene_sha)):
        errs.append("action_plan_missing_or_invalid_scene_sha256")
    for fk in ("fps", "duration_s"):
        if fk in plan_obj and plan_obj[fk] is not None:
            fv = _finite_float(plan_obj[fk])
            if fv is None or fv < 0.0:
                errs.append(f"action_plan_invalid_{fk}")
    if "primary_arm_confidence" in plan_obj and plan_obj["primary_arm_confidence"] is not None:
        pcf = _finite_float(plan_obj["primary_arm_confidence"])
        if pcf is None or not (0.0 <= pcf <= 1.0):
            errs.append("action_plan_invalid_primary_arm_confidence")
    coord = plan_obj.get("coordination_mode", "single_arm")
    if not isinstance(coord, str) or coord not in _VALID_COORDINATION_MODES:
        errs.append(f"action_plan_invalid_coordination_mode:{coord!r}")
    prim_arm = plan_obj.get("primary_arm_side", "unknown")
    if not isinstance(prim_arm, str) or prim_arm not in _VALID_PRIMARY_ARM_SIDES:
        errs.append(f"action_plan_invalid_primary_arm_side:{prim_arm!r}")
    motion_det = _strict_bool(plan_obj.get("motion_detected"))
    if motion_det is None:
        errs.append("action_plan_missing_or_invalid_motion_detected")
    steps_raw = plan_obj.get("steps")
    if not isinstance(steps_raw, list):
        errs.append("action_plan_missing_or_invalid_steps")
        return None, errs
    if motion_det is True and len(steps_raw) == 0:
        errs.append("action_plan_motion_detected_without_steps")
    norm_steps: list[dict[str, Any]] = []
    for idx_s, st in enumerate(steps_raw):
        if not isinstance(st, Mapping):
            errs.append(f"action_plan_step_{idx_s}_not_mapping")
            continue
        st_idx_raw = st.get("step_index")
        if isinstance(st_idx_raw, bool) or not isinstance(st_idx_raw, int) or st_idx_raw != idx_s:
            errs.append(f"action_plan_step_{idx_s}_invalid_step_index:{st_idx_raw!r}")
            continue
        prim = st.get("action_primitive")
        if not isinstance(prim, str) or prim not in _VALID_ACTION_PRIMITIVES:
            errs.append(f"action_plan_step_{idx_s}_invalid_primitive:{prim!r}")
            continue
        arm_s = st.get("arm_side")
        if not isinstance(arm_s, str) or arm_s not in _VALID_STEP_ARM_SIDES:
            errs.append(f"action_plan_step_{idx_s}_invalid_arm_side:{arm_s!r}")
            continue
        if "primitive_confidence" in st and st["primitive_confidence"] is not None:
            scf = _finite_float(st["primitive_confidence"])
            if scf is None or not (0.0 <= scf <= 1.0):
                errs.append(f"action_plan_step_{idx_s}_invalid_primitive_confidence")
        if "arc_height_ratio" in st and st["arc_height_ratio"] is not None:
            ahr = _finite_float(st["arc_height_ratio"])
            if ahr is None or ahr < 0.0:
                errs.append(f"action_plan_step_{idx_s}_invalid_arc_height_ratio")
        peak_h = _finite_float(st.get("peak_lift_height_m", 0.0))
        if peak_h is None or not (0.0 <= peak_h <= 0.45):
            errs.append(f"action_plan_step_{idx_s}_invalid_peak_lift_height_m")
            continue
        # Validate monotonic phase timestamps when present
        phase_keys = ("t_approach_norm", "t_grasp_norm", "t_lift_peak_norm", "t_release_norm", "t_retreat_norm")
        prev_pt = -1.0
        for pk in phase_keys:
            if pk in st and st[pk] is not None:
                pv = _finite_float(st[pk])
                if pv is None or not (0.0 <= pv <= 1.0) or pv + 1e-9 < prev_pt:
                    errs.append(f"action_plan_step_{idx_s}_invalid_or_nonmonotonic_{pk}")
                else:
                    prev_pt = pv
        t_peak = _finite_float(st.get("t_lift_peak_norm", 0.5))
        if t_peak is None or not (0.0 <= t_peak <= 1.0):
            errs.append(f"action_plan_step_{idx_s}_invalid_t_lift_peak_norm")
            continue
        cont_pres = _strict_bool(st.get("target_container_present", False))
        if cont_pres is None:
            errs.append(f"action_plan_step_{idx_s}_invalid_target_container_present")
            continue
        obj_idx_raw = st.get("object_index", idx_s)
        if isinstance(obj_idx_raw, bool) or not isinstance(obj_idx_raw, int) or obj_idx_raw < 0:
            errs.append(f"action_plan_step_{idx_s}_invalid_object_index")
            continue
        _validate_waypoints_v30(st.get("ee_waypoints_3d"), f"action_plan_step_{idx_s}_ee_waypoints", errs)
        _validate_waypoints_v30(st.get("secondary_ee_waypoints_3d"), f"action_plan_step_{idx_s}_secondary_ee_waypoints", errs)
        _validate_waypoints_v30(st.get("object_waypoints_3d"), f"action_plan_step_{idx_s}_object_waypoints", errs)
        norm_steps.append({
            "step_index": int(st_idx_raw),
            "object_index": int(obj_idx_raw),
            "arm_side": arm_s,
            "action_primitive": prim,
            "grasp_style": str(st.get("grasp_style") or ""),
            "peak_lift_height_m": round(peak_h, 4),
            "t_lift_peak_norm": round(t_peak, 4),
            "target_container_present": bool(cont_pres),
        })
    if errs:
        return None, errs
    summary = {
        "schema_version": _ACTION_PLAN_V30_SCHEMA_VERSION,
        "source_video_sha256": str(src_sha),
        "scene_sha256": str(scene_sha),
        "motion_detected": bool(motion_det),
        "coordination_mode": str(coord),
        "primary_arm_side": str(prim_arm),
        "steps": norm_steps,
    }
    return summary, []


def _split_verb_headed_clauses(action_text: str) -> list[str]:
    """Split instruction into verb-headed clauses while preserving noun-phrase coordinations like 'block 0 and block 1'."""
    out: list[str] = []
    for seg in _SENTENCE_SEP_RE.split(action_text):
        seg = seg.strip()
        if not seg:
            continue
        for sub in _AND_VERB_SPLIT_RE.split(seg):
            sub = sub.strip(" ,")
            if sub:
                out.append(sub)
    return out


def _strip_leading_action_verb(phrase: str) -> str:
    """Strip instrumental robot-effector clauses and leading action verb(s) to isolate the target NP."""
    cleaned = _INSTRUMENT_EFFECTOR_RE.sub("", phrase).strip(" ,.;:!?")
    return _LEADING_ACTION_VERB_RE.sub("", cleaned, count=1).strip(" ,.;:!?")


def _tokenize_alnum(text: str) -> list[str]:
    """Split camelCase/snake_case/alphanumeric text into ordered lowercase tokens preserving ordinals (1st, 2nd)."""
    spaced = re.sub(r"([a-z])([A-Z])", r"\1 \2", text)
    return _TOKEN_RE.findall(spaced.lower())


def _extract_pre_dest_phrase(clause_text: str) -> str:
    """Extract the target-object phrase occurring before destination prepositions in the leading action clause."""
    clauses = _split_verb_headed_clauses(clause_text)
    if not clauses:
        clauses = [clause_text]
    first_pre = ""
    for cl in clauses:
        m = _DEST_PREP_SPLIT_RE.search(cl)
        pre = cl[: m.start()].strip() if m else cl.strip()
        pre = _INSTRUMENT_EFFECTOR_RE.sub("", pre).strip(" ,.;:!?")
        if not first_pre:
            first_pre = pre
        if _extract_target_tokens(pre):
            return pre
    return first_pre


def _extract_target_tokens(phrase: str, *, is_body_name: bool = False) -> set[str]:
    """Extract distinguishing alphanumeric target identity tokens (preserving size/position/color/ID modifiers)."""
    if is_body_name:
        return set(_tokenize_alnum(phrase))
    np_raw = _strip_leading_action_verb(phrase)
    toks = _tokenize_alnum(np_raw)
    if not toks:
        return set()
    # Strip determiners ("a", "an", "the", "one", "this", "that", "single", ...) ONLY from leading NP position
    # so trailing single-letter identifiers like "block A" are preserved as distinguishing identity tokens.
    idx = 0
    if toks[0] in _EXPLICIT_SINGULAR_DETS or toks[0] in _NEUTRAL_DETS:
        idx = 1
        if idx < len(toks) and toks[idx] in _SINGULAR_EMPHASIS_MODS:
            idx += 1
    elif toks[0] == "1" and len(toks) >= 2 and toks[1].isalpha():
        idx = 1
    return {t for t in toks[idx:] if t not in _TARGET_STOPWORDS}


def _has_trailing_instance_id(toks: list[str]) -> bool:
    """Return True iff toks represents '<singular_word...> <digit|single_letter_id>' with no earlier bare digits."""
    if len(toks) < 2:
        return False
    last = toks[-1]
    is_id = last.isdigit() or (len(last) == 1 and last.isalpha() and last != "s")
    if not is_id:
        return False
    prefix = toks[:-1]
    if any(t.isdigit() for t in prefix):
        return False
    return any(t.isalpha() and len(t) >= 2 for t in prefix)


# Closed allowlist of pure single-word color/appearance/material adjectives allowed inside strictly
# hyphenated pre-nominal compound modifiers (e.g. 'green-and-white packet', 'black-and-white mug').
# Never matches unhyphenated 'red and blue', noun-and-noun compounds ('cube-and-ball'), or phrases
# lacking a valid singular countable head noun (e.g. 'green-and-white off the table', 'green-and-white ice').
_COMPOUND_ATTR_ADJS: frozenset[str] = frozenset({
    "beige", "black", "blue", "bright", "brown", "cardboard", "ceramic", "checkered", "clear",
    "cream", "cyan", "dark", "fabric", "glass", "gold", "golden", "gray", "green", "grey",
    "hard", "light", "maroon", "matte", "metal", "metallic", "navy", "orange", "pale", "paper",
    "pink", "plastic", "purple", "red", "rubber", "shiny", "silver", "soft", "spotted", "striped",
    "tan", "teal", "transparent", "white", "wooden", "yellow",
})

# Closed allowlist of unambiguous singular discrete manipulable count head nouns (regular -s/-es plurals only).
# Strictly excludes zero-plurals (e.g. duck, mackerel, quail, fish, sheep), mass/uncountable nouns (e.g. plush,
# gear, popcorn, ice, gravel, rice, brick, board, cable, cord, sponge), generic placeholders (object, item, thing),
# and unknown/novel nouns so neutral definite NPs and hyphenated compound adjectives remain fail-closed.
_UNAMBIGUOUS_SINGULAR_COUNT_HEAD_NOUNS: frozenset[str] = frozenset({
    "adapter", "bag", "ball", "basket", "battery", "bearing", "bin", "block", "bolt", "book",
    "bottle", "bowl", "box", "brush", "bucket", "button", "can", "cap", "capsule", "car",
    "card", "carton", "charger", "clamp", "clip", "clock", "coaster", "coin", "comb", "cone",
    "container", "controller", "cork", "cube", "cuboid", "cup", "cushion", "cylinder", "disc",
    "disk", "doll", "drawer", "eraser", "figurine", "flask", "folder", "fork", "frame", "garment",
    "hammer", "handle", "hat", "holder", "hook", "jar", "kettle", "key", "knife", "knob",
    "ladle", "lamp", "lid", "marker", "mat", "mouse", "mug", "napkin", "notebook", "nut",
    "packet", "pad", "pan", "peg", "pen", "pencil", "phone", "pillow", "pitcher", "plank",
    "plate", "plug", "pot", "pouch", "prism", "puck", "pyramid", "rack", "ramekin", "remote",
    "ring", "rod", "ruler", "sachet", "screwdriver", "screw", "shirt", "shoe", "slab", "sock",
    "spatula", "sphere", "spoon", "stapler", "stick", "teapot", "tile", "token", "tool", "towel",
    "toy", "tray", "truck", "tube", "vase", "washer", "wrench",
})

_COMPOUND_ATTR_PAT = "|".join(sorted(_COMPOUND_ATTR_ADJS))
_COUNT_HEAD_PAT = "|".join(sorted(_UNAMBIGUOUS_SINGULAR_COUNT_HEAD_NOUNS))
_HYPHEN_COMPOUND_ADJ_RE = re.compile(
    r"(?<![a-z0-9-])(" + _COMPOUND_ATTR_PAT + r")-and-(" + _COMPOUND_ATTR_PAT + r")"
    r"(?=\s+(?:(?:" + _COMPOUND_ATTR_PAT + r")\s+){0,2}(?:" + _COUNT_HEAD_PAT + r")(?![a-z0-9-]))",
    flags=re.IGNORECASE,
)


def _normalize_hyphenated_compound_adjs(text: str) -> str:
    """Rewrite strictly hyphenated pre-nominal attribute compounds like 'green-and-white packet'
    into 'green white packet' ONLY when followed by 0-2 optional attribute adjectives and an explicit
    allowlisted singular countable head noun."""
    if not text or "-and-" not in text.lower():
        return text
    return _HYPHEN_COMPOUND_ADJ_RE.sub(r"\1 \2", text)


def _is_strictly_singular_target_phrase(target_phrase: str) -> bool:
    """Affirmatively require explicit singular grammatical or instance-ID evidence; fail closed on neutral 'the/this/that <noun>', bare NPs, regular/irregular plurals, and collectives."""
    if not target_phrase or not target_phrase.strip():
        return False
    np_orig = _strip_leading_action_verb(target_phrase)
    if not np_orig:
        return False
    np_raw = _normalize_hyphenated_compound_adjs(np_orig)
    used_hyphen_adj_norm = np_raw != np_orig
    # Reject coordination, list separators, numeric ranges, and possessive scope ambiguities.
    if re.search(r"[,&/+~;|]|\.{2,}|\d\s*(?:[-\u2013\u2014]|\b(?:to|through|thru)\b)\s*\d", np_raw, flags=re.IGNORECASE):
        return False
    if re.search(r"\b(?:and|or|plus|versus|vs)\b", np_raw, flags=re.IGNORECASE):
        return False
    if re.search(r"'s\b|s'(?:\s|$)", np_raw, flags=re.IGNORECASE):
        return False

    raw_tokens = _tokenize_alnum(np_raw)
    if not raw_tokens:
        return False
    if any(t in _UNCONDITIONAL_NONSINGULAR_WORDS for t in raw_tokens):
        return False

    # Affirmative singular evidence MUST match one of three strictly singular patterns (ZERO open-class noun allowlists/blacklists):
    #   Pattern A: explicit singular count determiner ("a", "an", "one", "1", "another") [+ optional "single"/"sole"/"individual"]
    #   Pattern B: neutral determiner ("the", "this", "that", "its", "my", "your") + explicit singular emphasis ("single"/"sole"/"individual"/"one")
    #   Pattern C: explicit trailing singular instance ID ("block 0", "the small block 0", "block A", "the block A")
    first = raw_tokens[0]
    is_instance_id = False
    if first in _EXPLICIT_SINGULAR_DETS or (first == "1" and len(raw_tokens) >= 2 and raw_tokens[1].isalpha()):
        body_toks = raw_tokens[1:]
        if body_toks and body_toks[0] in _SINGULAR_EMPHASIS_MODS:
            body_toks = body_toks[1:]
    elif first in _NEUTRAL_DETS:
        rest = raw_tokens[1:]
        if rest and rest[0] in _SINGULAR_EMPHASIS_MODS:
            body_toks = rest[1:]
        elif _has_trailing_instance_id(rest):
            is_instance_id = True
            body_toks = rest
        else:
            # Neutral "the/this/that/its/my/your <noun>" without explicit singular marker or instance ID
            # cannot distinguish singular count nouns from unlisted zero-plurals or mass nouns (e.g. "the mackerel", "the popcorn", "the ice").
            return False
    elif _has_trailing_instance_id(raw_tokens):
        is_instance_id = True
        body_toks = raw_tokens
    else:
        return False

    if not body_toks:
        return False
    # Reject partitive constructions lacking a head noun before "of" (e.g. "one of the mackerel").
    if body_toks[0] == "of":
        return False
    has_trailing_id = is_instance_id or _has_trailing_instance_id(body_toks)
    # If hyphenated compound adjective normalization fired, require the ACTUAL head noun of body_toks
    # to be an allowlisted singular countable noun (prevents e.g. 'a green-and-white box-shaped ice').
    if used_hyphen_adj_norm:
        head_idx = (len(body_toks) - 2) if has_trailing_id else (len(body_toks) - 1)
        if head_idx < 0 or body_toks[head_idx] not in _UNAMBIGUOUS_SINGULAR_COUNT_HEAD_NOUNS:
            return False
    # Standalone "packet" is a single discrete physical object ONLY when it is the final head noun
    # (or immediately precedes a trailing instance ID); reject any trailing aggregate complement
    # (e.g. "a packet of mackerel", "a packet full of mackerel", "a packet containing rice", "a packet filled with popcorn").
    if "packet" in body_toks:
        allowed_pos = (len(body_toks) - 2) if has_trailing_id else (len(body_toks) - 1)
        if body_toks.index("packet") != allowed_pos or body_toks.count("packet") > 1:
            return False
    # Require at least one concrete multi-letter alphabetic content token (rejects "a b", "the single one", "a 0").
    concrete_words = [
        t for t in body_toks
        if t.isalpha() and len(t) >= 2 and (t not in _TARGET_STOPWORDS or t in _UNAMBIGUOUS_SINGULAR_COUNT_HEAD_NOUNS)
    ]
    if not concrete_words:
        return False

    # Bare digits inside body_toks are valid ONLY as a single trailing instance ID (ordinals like "1st"/"2nd" stay intact).
    digit_positions = [i for i, t in enumerate(body_toks) if t.isdigit()]
    if len(digit_positions) > 1:
        return False
    if len(digit_positions) == 1 and digit_positions[0] != len(body_toks) - 1:
        return False

    # Strict fail-closed morphological check on every alphabetic token:
    # English regular plurals end in -s (never -ss); Latin/French plurals end in -ae / -aux.
    for idx_t, t in enumerate(body_toks):
        if _ORDINAL_TOKEN_RE.match(t) or t.isdigit():
            continue
        if len(t) == 1 and idx_t == len(body_toks) - 1 and is_instance_id and t != "s":
            continue
        if t.endswith("s") and not t.endswith("ss"):
            return False
        if t.endswith(("ae", "aux")):
            return False

    return True


_PLURAL_PRONOUN_RE = re.compile(r"\b(?:them|they|their|theirs|themselves|these|those)\b", flags=re.IGNORECASE)
_NP_COMPLEMENT_OR_PREP_WORDS: frozenset[str] = frozenset({
    "of", "in", "on", "onto", "into", "inside", "from", "with", "without", "by", "for", "to",
    "at", "under", "over", "near", "beside", "behind", "between", "among", "across", "around",
    "through", "that", "which", "who", "whom", "whose",
})
_COLLECTIVE_MODIFIER_WORDS: frozenset[str] = frozenset({
    "pile", "stack", "group", "bunch", "pair", "set", "row", "line", "collection", "lot",
    "handful", "batch", "cluster", "bundle", "heap", "array", "assortment", "variety",
    "series", "couple", "dozen",
})
_FLAT_DEST_NP_PATTERN = (
    r"(?:the|a|an|this|that|its|my|your)\s+"
    r"[a-z][a-z0-9-]*(?:\s+[a-z][a-z0-9-]*){0,4}"
)
_FULL_SINGLE_PART0_RE = re.compile(
    r"^\s*(?:pick\s+up|pickup|lift\s+up|lift|grasp|grab|take|hold|put|place|set|drop|move|push|slide|pull|drag|insert|bring|transfer|carry|raise|fetch|retrieve)\s+"
    r"(?P<np1>" + _FLAT_DEST_NP_PATTERN + r")"
    r"(?:\s+(?:from|off|out\s+of|in|into|inside|on|onto|upon|over|under|next\s+to|beside|near|to|at|towards?)\s+"
    r"(?P<np2>" + _FLAT_DEST_NP_PATTERN + r"))?\s*$",
    flags=re.IGNORECASE,
)
_FULL_SINGLE_CONT_PART1_RE = re.compile(
    r"^\s*(?:then\s+)?(?:place|put|set|drop|insert|move|lower|bring|position|release|deposit|slide|push|transfer|rest|lay|leave)\s+it\s+"
    r"(?:in|into|inside|on|onto|upon|over|under|next\s+to|beside|near|to|at|towards?)\s+"
    r"(?P<dest>" + _FLAT_DEST_NP_PATTERN + r")\s*$",
    flags=re.IGNORECASE,
)
_ACTION_VERB_TOKEN_RE = re.compile(r"^(?:" + _ACTION_VERB_STEM_PAT + r")$", flags=re.IGNORECASE)
_ADJECTIVAL_MODIFIER_EXEMPTIONS: frozenset[str] = frozenset({"open", "closed"})
_CONTAINER_HEAD_NOUNS: frozenset[str] = frozenset({
    "bag", "basket", "bin", "bottle", "bowl", "box", "bucket", "carton", "case",
    "container", "drawer", "jar", "pot", "pouch", "tray",
})
_EXTRA_CLAUSE_TRIGGER_WORDS: frozenset[str] = frozenset({
    # Temporal / subordinating clause starters
    "then", "while", "before", "after", "when", "until", "once", "next", "also",
    # Extra manipulation verbs not in _ACTION_VERB_STEM_PAT
    "pickup", "fetch", "retrieve", "lower", "throw", "toss", "hand", "give", "pass",
    "collect", "gather", "align", "arrange", "unfold", "unwrap", "stir", "shake",
    # Embedded determiners / pronouns cannot appear inside a single flat NP after its leading determiner
    "the", "a", "an", "it", "its", "this", "that", "these", "those", "my", "your", "him", "her",
    "them", "they", "their", "one", "ones",
})


def _is_clean_flat_np(np_text: str) -> bool:
    """Position-aware flat-NP validator sharing _ACTION_VERB_STEM_PAT directly:
    - Rejects any embedded determiner, pronoun, preposition, relativizer, quantifier, digit, or clause trigger in toks[1:].
    - Exempts 'open'/'closed' ONLY immediately before a container head noun (idx == len-2, toks[-1] in _CONTAINER_HEAD_NOUNS)
      with no preceding object-noun tokens (rejecting e.g. 'the box open cup' while allowing 'the gray open box').
    - Rejects any action verb at the head position toks[-1] unless it is in _UNAMBIGUOUS_SINGULAR_COUNT_HEAD_NOUNS."""
    toks = _tokenize_alnum(np_text)
    if len(toks) < 2:
        return False
    for idx_t, t in enumerate(toks[1:], start=1):
        if (
            t in _EXTRA_CLAUSE_TRIGGER_WORDS
            or t in _NP_COMPLEMENT_OR_PREP_WORDS
            or t in _UNCONDITIONAL_NONSINGULAR_WORDS
            or t.isdigit()
        ):
            return False
        if _ACTION_VERB_TOKEN_RE.match(t):
            is_head = idx_t == len(toks) - 1
            if (
                t in _ADJECTIVAL_MODIFIER_EXEMPTIONS
                and idx_t == len(toks) - 2
                and toks[-1] in _CONTAINER_HEAD_NOUNS
                and not any(prev in _UNAMBIGUOUS_SINGULAR_COUNT_HEAD_NOUNS for prev in toks[1:idx_t])
            ):
                continue
            if is_head and t in _UNAMBIGUOUS_SINGULAR_COUNT_HEAD_NOUNS:
                continue
            return False
    return True


def _is_clean_single_target_full_action(full_action_text: str) -> bool:
    """Strictly consume the ENTIRE full_action_text against a single-target grammar:
      <action_verb> <flat_NP> [<prep> <flat_NP>] [and [then] <place_verb> it <dest_prep> <flat_NP>]
    Validates EVERY captured NP (p0 target, p0 optional location/dest, p1 dest) against embedded clauses."""
    if not full_action_text or not full_action_text.strip():
        return False
    cleaned = _normalize_hyphenated_compound_adjs(full_action_text.strip().rstrip(".!").strip())
    if not cleaned:
        return False
    if _PLURAL_PRONOUN_RE.search(cleaned):
        return False
    # Reject punctuation/conjunction coordination or numeric ranges anywhere in the full action string.
    if re.search(r"[,;&/+~|]|\.{2,}|\d\s*(?:[-\u2013\u2014]|\b(?:to|through|thru)\b)\s*\d", cleaned, flags=re.IGNORECASE):
        return False
    if re.search(r"\b(?:or|plus|versus|vs)\b", cleaned, flags=re.IGNORECASE):
        return False
    and_parts = re.split(r"\band\b", cleaned, flags=re.IGNORECASE)
    if len(and_parts) > 2:
        return False
    p0 = and_parts[0].strip()
    m0 = _FULL_SINGLE_PART0_RE.match(p0)
    if not m0:
        return False
    if not _is_clean_flat_np(m0.group("np1")):
        return False
    if m0.group("np2") is not None and not _is_clean_flat_np(m0.group("np2")):
        return False
    if len(and_parts) == 2:
        p1 = and_parts[1].strip()
        m1 = _FULL_SINGLE_CONT_PART1_RE.match(p1)
        if not m1 or not _is_clean_flat_np(m1.group("dest")):
            return False
    return True


def _is_scene_unique_definite_singular(
    target_phrase: str,
    matched_kind: str,
    matched_body: str,
    other_scene_entities: set[tuple[str, str]],
    full_action_text: str = "",
) -> bool:
    """Resolve a neutral definite NP ('the/this/that <modifiers> <head>') as singular ONLY in a 1-object
    movable-target scene when:
      1. full_action_text is non-empty and passes _is_clean_single_target_full_action (full grammar consumption,
         shared _ACTION_VERB_STEM_PAT verb/determiner/pronoun filtering on every captured NP, no plural pronouns),
      2. target_phrase is a flat pre-modified definite NP with no prepositional/relative complements,
         no collective modifiers, no digits, and passing all plural/collective/coordination/partitive checks,
      3. Its syntactic head noun (body_toks[-1]) is in the closed allowlist of unambiguous singular discrete
         count nouns (rejecting zero-plurals, mass nouns, and novel/generic nouns), AND
      4. Its distinguishing tokens uniquely identify the verified movable target (matched_kind, matched_body)
         across the complete movable-object inventory (free_bodies + flex_objects), reported container_body_name,
         and any fixed/articulated scene entities present in verify_report.
    """
    if not target_phrase or not target_phrase.strip() or not matched_body:
        return False
    if not _is_clean_single_target_full_action(full_action_text):
        return False
    np_raw = _normalize_hyphenated_compound_adjs(_strip_leading_action_verb(target_phrase))
    if not np_raw:
        return False
    if re.search(r"[,&/+~;|]|\.{2,}|\d\s*(?:[-\u2013\u2014]|\b(?:to|through|thru)\b)\s*\d", np_raw, flags=re.IGNORECASE):
        return False
    if re.search(r"\b(?:and|or|plus|versus|vs)\b", np_raw, flags=re.IGNORECASE):
        return False
    if re.search(r"'s\b|s'(?:\s|$)", np_raw, flags=re.IGNORECASE):
        return False
    raw_tokens = _tokenize_alnum(np_raw)
    if len(raw_tokens) < 2:
        return False
    if any(t in _UNCONDITIONAL_NONSINGULAR_WORDS for t in raw_tokens):
        return False
    if raw_tokens[0] not in _NEUTRAL_DETS:
        return False
    body_toks = raw_tokens[1:]
    if not body_toks:
        return False
    # Reject prepositions, relativizers, and collective modifiers anywhere inside body_toks
    # so body_toks[-1] is strictly the syntactic head of a flat pre-modified NP.
    if any(t in _NP_COMPLEMENT_OR_PREP_WORDS or t in _COLLECTIVE_MODIFIER_WORDS for t in body_toks):
        return False
    concrete_words = [
        t for t in body_toks
        if t.isalpha() and len(t) >= 2 and (t not in _TARGET_STOPWORDS or t in _UNAMBIGUOUS_SINGULAR_COUNT_HEAD_NOUNS)
    ]
    if not concrete_words:
        return False
    if any(t.isdigit() for t in body_toks):
        return False
    for t in body_toks:
        if _ORDINAL_TOKEN_RE.match(t):
            continue
        if t.endswith("s") and not t.endswith("ss"):
            return False
        if t.endswith(("ae", "aux")):
            return False
    # Require the syntactic head noun to be an unambiguous singular discrete count noun.
    if body_toks[-1] not in _UNAMBIGUOUS_SINGULAR_COUNT_HEAD_NOUNS:
        return False

    # Preserve validated head noun (including 'plug'/'screw') and identity-bearing modifiers (including 'open'/'closed')
    # rather than stripping them via action stopwords!
    sa_tokens = {t for t in body_toks if len(t) >= 2 and not _ORDINAL_TOKEN_RE.match(t)}
    if not sa_tokens:
        return False
    matched_tokens = {t for t in _tokenize_alnum(matched_body) if len(t) >= 2}
    if not matched_tokens or not (sa_tokens <= matched_tokens):
        return False
    matched_key = (str(matched_kind or "body"), str(matched_body))
    for other_kind, other_b in other_scene_entities:
        if not other_b or (other_kind, other_b) == matched_key:
            continue
        other_toks = {t for t in _tokenize_alnum(other_b) if len(t) >= 2}
        if sa_tokens <= other_toks:
            return False
    return True


def _collect_typed_scene_entities(
    verify_report: Mapping[str, Any],
    tc: Mapping[str, Any],
    per_obj: Sequence[Mapping[str, Any]],
    free_bodies: Mapping[str, Any],
    flex_objects: Mapping[str, Any],
) -> set[tuple[str, str]]:
    """Collect typed (kind, name) scene entities visible in verify_report, canonicalizing all MuJoCo rigid/articulated
    body names under 'body' while preserving the separate 'flex' namespace."""
    entities: set[tuple[str, str]] = set()
    for k in free_bodies:
        if isinstance(k, str) and k.strip():
            entities.add(("body", k))
    for k in flex_objects:
        if isinstance(k, str) and k.strip():
            entities.add(("flex", k))
    for src_m in (verify_report, tc):
        if not isinstance(src_m, Mapping):
            continue
        for map_key in ("other_free_bodies_disp_mm", "other_free_bodies_disp_z_mm", "other_free_bodies_disp_3d_mm"):
            om = src_m.get(map_key)
            if isinstance(om, Mapping):
                for k in om:
                    if isinstance(k, str) and k.strip():
                        entities.add(("body", k))
        for cb_key in ("container_body_name", "container_body"):
            cb = src_m.get(cb_key)
            if isinstance(cb, str) and cb.strip():
                entities.add(("body", cb))
        for list_key in ("fixed_bodies", "scene_bodies", "articulated_bodies"):
            lb = src_m.get(list_key)
            if isinstance(lb, Mapping):
                for k in lb:
                    if isinstance(k, str) and k.strip():
                        entities.add(("body", k))
            elif isinstance(lb, (list, tuple)):
                for k in lb:
                    if isinstance(k, str) and k.strip():
                        entities.add(("body", k))
    for po in per_obj:
        if isinstance(po, Mapping):
            for cb_key in ("container_body_name", "container_body"):
                cb = po.get(cb_key)
                if isinstance(cb, str) and cb.strip():
                    entities.add(("body", cb))
    return entities


def _matches_exact_multi_object_count(target_phrase: str, expected_count: int) -> bool:
    """For a single homogeneous global clause covering expected_count >= 2 objects, require exact explicit cardinality == expected_count."""
    if expected_count < 2 or not target_phrase or not target_phrase.strip():
        return False
    np_raw = _strip_leading_action_verb(target_phrase)
    if not np_raw:
        return False
    # Reject coordination, ranges, or open-ended / ambiguous scope markers.
    if re.search(r"[,&/+~;|]|\.{2,}|\d\s*(?:[-\u2013\u2014]|\b(?:to|through|thru)\b)\s*\d", np_raw, flags=re.IGNORECASE):
        return False
    if re.search(r"\b(?:and|or|plus|versus|vs|all|every|each|some|several|many|multiple|few|most|any|various)\b", np_raw, flags=re.IGNORECASE):
        return False
    raw_tokens = _tokenize_alnum(np_raw)
    if len(raw_tokens) < 2:
        return False
    if any(t in _COLLECTIVE_MULTIPLIER_WORDS for t in raw_tokens):
        return False
    idx = 1 if raw_tokens[0] in _NEUTRAL_DETS else 0
    if idx >= len(raw_tokens) - 1:
        return False
    q_tok = raw_tokens[idx]
    if q_tok in _EXACT_CARDINAL_WORDS:
        count = _EXACT_CARDINAL_WORDS[q_tok]
    elif q_tok.isdigit():
        count = int(q_tok)
    else:
        return False
    if count != expected_count:
        return False
    rest = raw_tokens[idx + 1 :]
    # Ensure no secondary conflicting cardinal token and at least one alphabetic noun token after the cardinal.
    if any(t.isdigit() or t in _EXACT_CARDINAL_WORDS for t in rest):
        return False
    return any(t.isalpha() and len(t) >= 2 for t in rest)


def _group_global_action_units(action_text: str) -> list[dict[str, Any]]:
    """Group verb-headed clauses into per-target action units (merging bare pick-leads and anaphoric 'it/them' continuations)."""
    clauses = _split_verb_headed_clauses(action_text)
    units: list[list[str]] = []
    for cl in clauses:
        has_pos_action = (
            _has_positive_clause(cl, _CONTAINER_INTERIOR_RE)
            or _has_positive_clause(cl, _PLACE_VERB_RE)
            or _has_positive_clause(cl, _LIFT_VERB_RE)
            or _has_positive_clause(cl, _COMPOUND_ACTION_RE)
        )
        is_pick_lead = (
            bool(re.match(r"^(?:pick\s+up|grasp|grab|take)\b", cl, flags=re.IGNORECASE))
            and not _CLAUSE_NEGATION_RE.search(cl[:12])
        )
        if not has_pos_action and not is_pick_lead:
            continue
        pre_dest = _extract_pre_dest_phrase(cl)
        prev_is_bare_verb = (
            bool(units)
            and len(units[-1]) == 1
            and not _extract_target_tokens(_extract_pre_dest_phrase(units[-1][0]))
        )
        if prev_is_bare_verb:
            units[-1].append(cl)
        elif units and _ANAPHORA_PRONOUN_RE.search(pre_dest) and not _extract_target_tokens(pre_dest):
            units[-1].append(cl)
        elif units and len(units[-1]) == 1 and re.match(r"^(?:pick\s+up|grasp|grab|take)\b", units[-1][0], flags=re.IGNORECASE) and _ANAPHORA_PRONOUN_RE.search(pre_dest):
            units[-1].append(cl)
        else:
            units.append([cl])

    parsed: list[dict[str, Any]] = []
    for u_clauses in units:
        full_txt = " ; ".join(u_clauses)
        lead_target = ""
        for ucl in u_clauses:
            cand_t = _extract_pre_dest_phrase(ucl)
            if _extract_target_tokens(cand_t):
                lead_target = cand_t
                break
        if not lead_target:
            lead_target = _extract_pre_dest_phrase(u_clauses[0])
        strict_sg = _is_strictly_singular_target_phrase(lead_target) and not _PLURAL_ANAPHORA_RE.search(full_txt)
        parsed.append({
            "text": full_txt,
            "target_phrase": lead_target,
            "target_tokens": _extract_target_tokens(lead_target),
            "strictly_singular": strict_sg,
            "req_container": _requires_container_interior(full_txt),
            "lift_only": _is_lift_without_place(full_txt),
        })
    return parsed


def _reconcile_global_partial_obligations_bijection(
    top_act: str,
    obj_contracts: list[dict[str, Any]],
) -> tuple[bool, str | None]:
    """Fail-closed target-identity bijection with unresolved-collision rejection for partial multi-object obligations."""
    n = len(obj_contracts)
    units = _group_global_action_units(top_act)
    if len(units) != n:
        return False, f"global_action_partial_scope_unit_count_mismatch:{len(units)}!={n}"
    for u in units:
        if not u["strictly_singular"] or not u["target_tokens"]:
            return False, "global_action_partial_scope_nonsingular_or_ambiguous"
    for oc in obj_contracts:
        if not oc.get("sa_strictly_singular", False) or not oc.get("sa_tokens") or not oc.get("body_tokens"):
            return False, "global_action_partial_scope_nonsingular_or_ambiguous"

    id_adj: list[list[int]] = []
    both_adj: list[list[int]] = []
    both_sets: list[set[int]] = []
    for u in units:
        u_toks: set[str] = u["target_tokens"]
        u_nums = {t for t in u_toks if t.isdigit()}
        u_words = {t for t in u_toks if not t.isdigit()}
        id_cands: list[int] = []
        both_cands: list[int] = []
        for idx_o, oc in enumerate(obj_contracts):
            sa_toks: set[str] = oc["sa_tokens"]
            body_toks: set[str] = oc["body_tokens"]
            if not sa_toks or not body_toks:
                continue
            sa_nums = {t for t in sa_toks if t.isdigit()}
            body_nums = {t for t in body_toks if t.isdigit()}
            if u_nums:
                if u_nums != sa_nums or u_nums != body_nums:
                    continue
            elif sa_nums and body_nums and sa_nums != body_nums:
                continue
            if u_words and not (u_words <= sa_toks and u_words <= body_toks):
                continue
            id_cands.append(idx_o)
            if u["req_container"] == oc["req_container"] and u["lift_only"] == oc["lift_only"]:
                both_cands.append(idx_o)
        if not both_cands:
            return False, "global_action_target_identity_binding_failed"
        id_adj.append(id_cands)
        both_adj.append(both_cands)
        both_sets.append(set(both_cands))

    # Polynomial-time Kuhn bipartite matching on obligation+identity graph G_both.
    match_o_to_u = [-1] * n

    def _augment(u_idx: int, seen_o: list[bool]) -> bool:
        for o_idx in both_adj[u_idx]:
            if seen_o[o_idx]:
                continue
            seen_o[o_idx] = True
            if match_o_to_u[o_idx] == -1 or _augment(match_o_to_u[o_idx], seen_o):
                match_o_to_u[o_idx] = u_idx
                return True
        return False

    for u_idx in range(n):
        if not _augment(u_idx, [False] * n):
            return False, "global_action_target_identity_bijection_failed"

    # Reject unresolved target-identity collisions: fail closed if ANY identity-compatible edge
    # with mismatched obligations belongs to an alternative identity-only perfect matching (cycle in D_M).
    for u_bad in range(n):
        for o_bad in id_adj[u_bad]:
            if o_bad in both_sets[u_bad]:
                continue
            u_start = match_o_to_u[o_bad]
            visited = [False] * n
            stack = [u_start]
            visited[u_start] = True
            while stack:
                cur_u = stack.pop()
                if cur_u == u_bad:
                    return False, "global_action_target_identity_collision"
                for nxt_o in id_adj[cur_u]:
                    nxt_u = match_o_to_u[nxt_o]
                    if nxt_u != cur_u and not visited[nxt_u]:
                        visited[nxt_u] = True
                        stack.append(nxt_u)

    return True, None

def _collect_bystander_displacements(
    verify_report: Mapping[str, Any],
    validated_matched_typed: set[tuple[str, str]],
) -> tuple[dict[str, float], float, str | None, list[str]]:
    """Reconcile collateral non-target body/flex displacements using ONLY validated per-object matches as exemptions."""
    tc = verify_report.get("task_check") if isinstance(verify_report.get("task_check"), Mapping) else {}

    def _is_matched(kind: str, name: str) -> bool:
        return (kind, name) in validated_matched_typed

    bystanders: dict[str, float] = {}
    malformed_notes: list[str] = []

    for map_key in ("other_free_bodies_disp_mm", "other_free_bodies_disp_z_mm", "other_free_bodies_disp_3d_mm"):
        top_m = verify_report.get(map_key)
        tc_m = tc.get(map_key)
        if top_m is not None and not isinstance(top_m, Mapping):
            malformed_notes.append(f"malformed_top_{map_key}")
            top_m = None
        if tc_m is not None and not isinstance(tc_m, Mapping):
            malformed_notes.append(f"malformed_tc_{map_key}")
            tc_m = None
        if isinstance(top_m, Mapping) and isinstance(tc_m, Mapping):
            all_ks = set(top_m.keys()) | set(tc_m.keys())
            for k in sorted(all_ks):
                if k in top_m and k in tc_m:
                    v1 = _finite_float(top_m[k])
                    v2 = _finite_float(tc_m[k])
                    if v1 is None or v2 is None or abs(v1 - v2) > 0.05:
                        malformed_notes.append(f"bystander_map_contradiction:{map_key}:{k}")
                else:
                    malformed_notes.append(f"bystander_map_key_mismatch:{map_key}:{k}")
        for m in (top_m, tc_m):
            if not isinstance(m, Mapping):
                continue
            for k, v in m.items():
                ks = str(k)
                if _is_matched("body", ks):
                    continue
                fv = _finite_float(v)
                if fv is None:
                    malformed_notes.append(f"nonfinite_bystander_metric:{map_key}:{ks}")
                else:
                    bystanders[ks] = max(bystanders.get(ks, 0.0), abs(fv))

    for kind, coll_key in (("body", "free_bodies"), ("flex", "flex_objects")):
        coll = verify_report.get(coll_key)
        if coll is not None and not isinstance(coll, Mapping):
            malformed_notes.append(f"malformed_{coll_key}_container")
            continue
        if isinstance(coll, Mapping):
            for bname, binfo in coll.items():
                bs = str(bname)
                if _is_matched(kind, bs):
                    continue
                if not isinstance(binfo, Mapping):
                    malformed_notes.append(f"malformed_{coll_key}_entry:{bs}")
                    continue
                found_any = False
                for dk in ("disp_xy_mm", "disp_z_mm", "disp_3d_mm"):
                    if dk in binfo:
                        fv = _finite_float(binfo.get(dk))
                        if fv is None:
                            malformed_notes.append(f"nonfinite_{coll_key}_{dk}:{bs}")
                        else:
                            bystanders[bs] = max(bystanders.get(bs, 0.0), abs(fv))
                            found_any = True
                if not found_any:
                    malformed_notes.append(f"missing_displacement_metrics_{coll_key}:{bs}")

    max_val = 0.0
    max_name: str | None = None
    for bname, val in bystanders.items():
        if val > max_val:
            max_val = val
            max_name = bname

    for src_label, container in (("top", verify_report), ("tc", tc)):
        for mk, nk in (
            ("max_unintended_body_disp_xy_mm", "max_unintended_body_disp_xy_name"),
            ("max_unintended_body_disp_3d_mm", "max_unintended_body_disp_3d_name"),
            ("max_unintended_body_abs_z_mm", "max_unintended_body_abs_z_name"),
            ("max_unintended_body_disp_mm", "max_unintended_body_name"),
        ):
            raw_v = container.get(mk)
            if raw_v is not None:
                fv = _finite_float(raw_v)
                if fv is None:
                    malformed_notes.append(f"nonfinite_{src_label}_{mk}")
                elif abs(fv) > max_val:
                    max_val = abs(fv)
                    nm = container.get(nk)
                    max_name = str(nm) if isinstance(nm, str) and nm else max_name

    return bystanders, max_val, max_name, list(dict.fromkeys(malformed_notes))


def _reconcile_container_scalar(
    top_map: Mapping[str, Any],
    tc_map: Mapping[str, Any],
    key: str,
    kind: str,
    fail_reasons: list[str],
    *,
    agg_mode: str = "max",
) -> Any:
    v_top = top_map.get(key)
    v_tc = tc_map.get(key)

    def _validate(val: Any, side: str) -> Any:
        if val is None:
            return None
        if kind == "bool":
            b = _strict_bool(val)
            if b is None:
                fail_reasons.append(f"container_schema_non_bool:{side}:{key}")
            return b
        if kind == "float":
            f = _nonneg_float(val)
            if f is None:
                fail_reasons.append(f"container_schema_invalid_float:{side}:{key}")
            return f
        if kind == "signed_float":
            f = _finite_float(val)
            if f is None:
                fail_reasons.append(f"container_schema_invalid_float:{side}:{key}")
            return f
        if kind == "ratio01":
            f = _finite_float(val)
            if f is None or not (0.0 <= f <= 1.0):
                fail_reasons.append(f"container_schema_invalid_ratio:{side}:{key}")
                return None
            return f
        if not isinstance(val, str):
            fail_reasons.append(f"container_schema_non_str:{side}:{key}")
            return None
        return val

    p_top = _validate(v_top, "top")
    p_tc = _validate(v_tc, "tc")

    if p_top is not None and p_tc is not None:
        if kind in ("float", "signed_float", "ratio01"):
            if abs(float(p_top) - float(p_tc)) > 1e-3:
                fail_reasons.append(f"container_summary_contradiction:{key}")
            return min(float(p_top), float(p_tc)) if agg_mode == "min" else max(float(p_top), float(p_tc))
        if p_top != p_tc:
            fail_reasons.append(f"container_summary_contradiction:{key}")
        if kind == "bool" and (p_top is False or p_tc is False):
            return False
        return p_top
    return p_top if p_top is not None else p_tc


def check_action_semantic_consistency(
    verify_report: Mapping[str, Any],
    vision_spec: Mapping[str, Any],
    thresholds: Mapping[str, float] = DEFAULT_THRESHOLDS,
    action_plan: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Deterministic physics-semantic consistency check using read-only verify_report + vision_spec."""
    thresholds = _validate_thresholds(thresholds)
    fail_reasons: list[str] = []
    advisories: list[str] = []

    if not isinstance(verify_report, Mapping):
        return {"pass": False, "fail_reasons": ["invalid_verify_report_type"], "advisories": [], "metrics": {}}
    if not isinstance(vision_spec, Mapping):
        return {"pass": False, "fail_reasons": ["invalid_vision_spec_type"], "advisories": [], "metrics": {}}

    # 1. Core physics & settle gates (strict bools + numerical consistency with limits!)
    nan_det = _strict_bool(verify_report.get("nan_detected"))
    bal_ok = _strict_bool(verify_report.get("balance_pass"))
    pen_ok = _strict_bool(verify_report.get("penetration_pass_5mm"))
    settle_win = _strict_bool(verify_report.get("settle_window_complete"))
    settle_ok = _strict_bool(verify_report.get("all_bodies_settle_3s_ok"))

    if nan_det is not False:
        fail_reasons.append("physics_nan_detected_or_missing")
    if bal_ok is not True:
        fail_reasons.append("physics_balance_failed")
    if pen_ok is not True:
        fail_reasons.append("physics_penetration_failed")
    if settle_win is not True or settle_ok is not True:
        fail_reasons.append("physics_settle_3s_failed")

    max_pen = _nonneg_float(verify_report.get("max_penetration_mm"))
    if max_pen is None:
        fail_reasons.append("invalid_or_missing_max_penetration_mm")
    elif max_pen > thresholds["max_penetration_mm"]:
        fail_reasons.append(f"physics_penetration_value_exceeds_limit:{max_pen:.3f}mm")

    top_end_drifts: list[tuple[str, float]] = []
    top_peak_drifts: list[tuple[str, float]] = []
    for drift_key, is_peak in (
        ("max_settle_drift_3s_mm", False),
        ("max_settle_drift_mm", False),
        ("settle_drift_mm", False),
        ("max_settle_drift_3s_peak_mm", True),
        ("max_settle_peak_drift_mm", True),
    ):
        if drift_key in verify_report:
            dv = _nonneg_float(verify_report[drift_key])
            if dv is None:
                fail_reasons.append(f"invalid_{drift_key}")
            else:
                if is_peak:
                    top_peak_drifts.append((drift_key, dv))
                else:
                    top_end_drifts.append((drift_key, dv))
                if dv > thresholds["max_settle_drift_3s_mm"]:
                    fail_reasons.append(f"physics_settle_drift_exceeds_limit:{drift_key}={dv:.3f}mm")

    # Reconcile per-body and per-flex settle drift measurements (targets AND bystanders, fail-closed on null/malformed/legacy!)
    obs_max_end_drift = 0.0
    obs_max_peak_drift = 0.0
    for coll_key in ("free_bodies", "flex_objects"):
        coll = verify_report.get(coll_key)
        if coll is not None and not isinstance(coll, Mapping):
            fail_reasons.append(f"malformed_{coll_key}")
            continue
        if not isinstance(coll, Mapping):
            continue
        for bname, binfo in coll.items():
            if not isinstance(binfo, Mapping):
                fail_reasons.append(f"malformed_{coll_key}_record:{bname}")
                continue
            for dk, is_peak in (
                ("settle_drift_3s_mm", False),
                ("settle_drift_mm", False),
                ("settle_drift_3s_peak_mm", True),
                ("peak_drift_3s_mm", True),
                ("settle_peak_drift_mm", True),
            ):
                if dk in binfo:
                    bv = _nonneg_float(binfo[dk])
                    if bv is None:
                        fail_reasons.append(f"invalid_per_body_{dk}:{bname}")
                    else:
                        if is_peak:
                            obs_max_peak_drift = max(obs_max_peak_drift, bv)
                        else:
                            obs_max_end_drift = max(obs_max_end_drift, bv)
                        if bv > thresholds["max_settle_drift_3s_mm"]:
                            fail_reasons.append(f"per_body_settle_drift_exceeds_limit:{bname}:{dk}={bv:.3f}mm")
            if "final_robot_contact_count" in binfo:
                bc = binfo["final_robot_contact_count"]
                if isinstance(bc, bool) or not isinstance(bc, int) or bc != 0:
                    fail_reasons.append(f"per_body_final_robot_contact_nonzero:{bname}:{bc}")
    for tk, tv in top_end_drifts:
        if obs_max_end_drift > tv + 0.05:
            fail_reasons.append(f"physics_settle_drift_summary_contradiction:{tk}={tv:.3f}<body={obs_max_end_drift:.3f}")
    for tk, tv in top_peak_drifts:
        if obs_max_peak_drift > tv + 0.05:
            fail_reasons.append(f"physics_settle_peak_drift_summary_contradiction:{tk}={tv:.3f}<body={obs_max_peak_drift:.3f}")

    # 2. Task-check, mandatory exact distinct per_object coverage, obj_index, and primary reconciliation
    vobjs = vision_spec.get("objects")
    vobjs_count = len(vobjs) if isinstance(vobjs, list) else 0
    if vobjs_count == 0:
        fail_reasons.append("no_vision_spec_objects")

    free_bodies = verify_report.get("free_bodies") if isinstance(verify_report.get("free_bodies"), Mapping) else {}
    flex_objects = verify_report.get("flex_objects") if isinstance(verify_report.get("flex_objects"), Mapping) else {}

    tc = verify_report.get("task_check")
    per_obj: list[Mapping[str, Any]] = []
    validated_matched_typed: set[tuple[str, str]] = set()
    if not isinstance(tc, Mapping):
        fail_reasons.append("missing_task_check")
        tc = {}
    else:
        if _strict_bool(tc.get("evaluated")) is not True:
            fail_reasons.append("task_check_not_evaluated")
        if _strict_bool(tc.get("task_goal_pass")) is not True:
            fail_reasons.append("task_goal_not_passed")
        num_objs = tc.get("num_objects")
        num_objs_valid = isinstance(num_objs, int) and not isinstance(num_objs, bool) and num_objs > 0
        if not num_objs_valid:
            fail_reasons.append("missing_or_invalid_task_check_num_objects")
        else:
            if _strict_bool(tc.get("all_objects_pass")) is not True:
                fail_reasons.append("not_all_objects_passed")
            if vobjs_count > 0 and num_objs != vobjs_count:
                fail_reasons.append(f"object_count_mismatch:tc={num_objs},spec={vobjs_count}")

        raw_po = tc.get("per_object")
        if not isinstance(raw_po, list) or len(raw_po) == 0:
            fail_reasons.append("missing_task_check_per_object")
        else:
            if vobjs_count > 0 and len(raw_po) != vobjs_count:
                fail_reasons.append(f"per_object_count_mismatch:{len(raw_po)}!={vobjs_count}")
            for idx_e, entry in enumerate(raw_po):
                if not isinstance(entry, Mapping):
                    fail_reasons.append(f"per_object_{idx_e}_malformed")
                    continue
                per_obj.append(entry)
                oi = entry.get("obj_index")
                if isinstance(oi, bool) or not isinstance(oi, int) or oi != idx_e:
                    fail_reasons.append(f"per_object_{idx_e}_obj_index_invalid_or_mismatch:{oi}")
                if _strict_bool(entry.get("evaluated")) is not True:
                    fail_reasons.append(f"per_object_{idx_e}_not_evaluated")
                if _strict_bool(entry.get("task_goal_pass")) is not True:
                    fail_reasons.append(f"per_object_{idx_e}_goal_failed")
                mb = entry.get("matched_body")
                mtype = entry.get("matched_object_type")
                if not isinstance(mb, str) or not mb.strip():
                    fail_reasons.append(f"per_object_{idx_e}_missing_matched_body")
                elif mtype not in ("body", "flex"):
                    fail_reasons.append(f"per_object_{idx_e}_invalid_matched_object_type")
                else:
                    ident = (str(mtype), mb)
                    if ident in validated_matched_typed:
                        fail_reasons.append(f"per_object_{idx_e}_duplicate_matched_identity:{mtype}:{mb}")
                    if mtype == "body" and (mb not in free_bodies or not isinstance(free_bodies.get(mb), Mapping)):
                        fail_reasons.append(f"per_object_{idx_e}_matched_body_absent_or_malformed_in_free_bodies")
                    elif mtype == "flex" and (mb not in flex_objects or not isinstance(flex_objects.get(mb), Mapping)):
                        fail_reasons.append(f"per_object_{idx_e}_matched_flex_absent_or_malformed_in_flex_objects")
                    else:
                        validated_matched_typed.add(ident)

            # Reconcile top-level task_check primary identity with per_object[0]
            if per_obj:
                p0_mb = per_obj[0].get("matched_body")
                p0_mt = per_obj[0].get("matched_object_type")
                tc_mb = tc.get("matched_body")
                tc_mt = tc.get("matched_object_type")
                if isinstance(p0_mb, str) and tc_mb != p0_mb:
                    fail_reasons.append("task_check_primary_matched_body_mismatch")
                if tc_mt is not None and p0_mt is not None and tc_mt != p0_mt:
                    fail_reasons.append("task_check_primary_object_type_mismatch")

    if _strict_bool(vision_spec.get("zero_displacement_warning")) is True:
        fail_reasons.append("vision_spec_zero_displacement_warning")

    # Nonnegative goal XY error check across primary and all per_object entries
    top_goal_err = _nonneg_float(tc.get("goal_xy_err_mm"))
    if top_goal_err is None:
        fail_reasons.append("invalid_or_missing_goal_xy_err_mm")
    max_goal_xy_err: float | None = top_goal_err
    for idx_e, entry in enumerate(per_obj):
        ge = _nonneg_float(entry.get("goal_xy_err_mm"))
        if ge is None:
            fail_reasons.append(f"per_object_{idx_e}_invalid_or_missing_goal_xy_err_mm")
        else:
            max_goal_xy_err = ge if max_goal_xy_err is None else max(max_goal_xy_err, ge)
    if max_goal_xy_err is not None and max_goal_xy_err > thresholds["max_goal_xy_err_mm"]:
        fail_reasons.append(f"excessive_goal_xy_error:{max_goal_xy_err:.2f}mm")

    # 3. Release & detachment check (strict nonnegative int == 0)
    detached = _strict_bool(verify_report.get("final_robot_contact_detached"))
    contact_cnt = verify_report.get("final_robot_contact_count")
    contact_cnt_valid = isinstance(contact_cnt, int) and not isinstance(contact_cnt, bool) and contact_cnt >= 0
    if detached is not True:
        fail_reasons.append("final_robot_contact_not_detached")
    if not contact_cnt_valid or int(contact_cnt) != 0:
        fail_reasons.append(f"final_robot_contact_invalid_or_nonzero:{contact_cnt}")

    # 4. Mandatory complete E2RUA probe evidence for every distinct object
    if _strict_bool(verify_report.get("e2rua_all_objects_pass")) is not True:
        fail_reasons.append("e2rua_all_objects_pass_missing_or_false")

    raw_e2_per = verify_report.get("e2rua_probe_per_object")
    e2_per_list: list[Mapping[str, Any]] = []
    if not isinstance(raw_e2_per, list) or len(raw_e2_per) == 0:
        fail_reasons.append("missing_e2rua_probe_per_object")
    else:
        if vobjs_count > 0 and len(raw_e2_per) != vobjs_count:
            fail_reasons.append(f"e2rua_probe_count_mismatch:{len(raw_e2_per)}!={vobjs_count}")
        for idx_p, pe in enumerate(raw_e2_per):
            if not isinstance(pe, Mapping):
                fail_reasons.append(f"e2rua_probe_{idx_p}_malformed")
            else:
                e2_per_list.append(pe)

    top_e2 = verify_report.get("e2rua_probe")
    if not isinstance(top_e2, Mapping):
        fail_reasons.append("missing_e2rua_probe")

    tipped_any = False
    release_probe_failed = False
    e2_subprobe_failed = False
    per_obj_disp_z: list[float | None] = []

    def _audit_e2_entry(
        pe: Mapping[str, Any],
        tag: str,
        expected_body: str | None = None,
        expected_idx: int | None = None,
        expected_is_flex: bool | None = None,
    ) -> float | None:
        nonlocal tipped_any, release_probe_failed, e2_subprobe_failed
        if expected_idx is not None:
            oi = pe.get("obj_index")
            if isinstance(oi, bool) or not isinstance(oi, int) or oi != expected_idx:
                fail_reasons.append(f"{tag}_obj_index_invalid_or_mismatch:{oi}")
        is_flex_val = _strict_bool(pe.get("is_flex_object"))
        if is_flex_val is None:
            fail_reasons.append(f"{tag}_missing_or_nonbool_is_flex_object")
        elif expected_is_flex is not None and is_flex_val != expected_is_flex:
            fail_reasons.append(f"{tag}_namespace_mismatch:is_flex={is_flex_val},expected={expected_is_flex}")
        if _strict_bool(pe.get("available")) is not True:
            fail_reasons.append(f"{tag}_not_available")
        if _strict_bool(pe.get("all_probes_pass")) is not True:
            e2_subprobe_failed = True
        if expected_body is not None:
            mb_p = pe.get("matched_body")
            if not isinstance(mb_p, str) or mb_p != expected_body:
                fail_reasons.append(f"{tag}_matched_body_mismatch")
        probes = pe.get("probes")
        if not isinstance(probes, Mapping):
            fail_reasons.append(f"{tag}_missing_probes")
        else:
            for req_k in MANDATORY_E2RUA_PROBES:
                pv = _strict_bool(probes.get(req_k))
                if pv is not True:
                    if req_k == "p_release_detachment_ok":
                        release_probe_failed = True
                    e2_subprobe_failed = True
            for pk, pv_raw in probes.items():
                if isinstance(pk, str) and pk.endswith("_ok"):
                    if _strict_bool(pv_raw) is not True:
                        e2_subprobe_failed = True
        metrics = pe.get("metrics")
        if not isinstance(metrics, Mapping):
            fail_reasons.append(f"{tag}_missing_metrics")
            return None
        if "max_penetration_mm" in metrics and metrics["max_penetration_mm"] is not None:
            mp_m = _nonneg_float(metrics["max_penetration_mm"])
            if mp_m is None or mp_m > thresholds["max_penetration_mm"]:
                fail_reasons.append(f"{tag}_penetration_value_exceeds_limit")
        tip = _strict_bool(metrics.get("tipped_instead_of_lifted"))
        if tip is None:
            fail_reasons.append(f"{tag}_missing_or_nonbool_tipped_flag")
        elif tip is True:
            tipped_any = True
        if "disp_z_mm" in metrics and metrics["disp_z_mm"] is not None:
            dz_m = _finite_float(metrics["disp_z_mm"])
            if dz_m is None:
                fail_reasons.append(f"{tag}_invalid_disp_z_mm")
            return dz_m
        return None

    primary_exp_b = (
        per_obj[0].get("matched_body")
        if per_obj and isinstance(per_obj[0].get("matched_body"), str)
        else (tc.get("matched_body") if isinstance(tc.get("matched_body"), str) else None)
    )
    primary_exp_flex = (
        (per_obj[0].get("matched_object_type") == "flex")
        if per_obj and per_obj[0].get("matched_object_type") in ("body", "flex")
        else None
    )
    top_e2_dz: float | None = None
    if isinstance(top_e2, Mapping):
        top_e2_dz = _audit_e2_entry(
            top_e2,
            "e2rua_probe",
            expected_body=primary_exp_b,
            expected_idx=0,
            expected_is_flex=primary_exp_flex,
        )

    seen_e2_bodies: set[tuple[bool, str]] = set()
    for idx_p, pe in enumerate(e2_per_list):
        exp_b = (
            per_obj[idx_p].get("matched_body")
            if idx_p < len(per_obj) and isinstance(per_obj[idx_p].get("matched_body"), str)
            else None
        )
        exp_flex = (
            (per_obj[idx_p].get("matched_object_type") == "flex")
            if idx_p < len(per_obj) and per_obj[idx_p].get("matched_object_type") in ("body", "flex")
            else None
        )
        e2_dz = _audit_e2_entry(
            pe,
            f"e2rua_probe_{idx_p}",
            expected_body=exp_b,
            expected_idx=idx_p,
            expected_is_flex=exp_flex,
        )
        mb_p = pe.get("matched_body")
        is_flex_p = _strict_bool(pe.get("is_flex_object"))
        if isinstance(mb_p, str) and mb_p and is_flex_p is not None:
            e2_ident = (is_flex_p, mb_p)
            if e2_ident in seen_e2_bodies:
                fail_reasons.append(f"e2rua_probe_{idx_p}_duplicate_matched_body:{mb_p}")
            seen_e2_bodies.add(e2_ident)

        # Always inspect matched namespace record's disp_z_mm and reconcile with E2RUA probe!
        body_dz: float | None = None
        if exp_b:
            ns_coll = flex_objects if exp_flex is True else (free_bodies if exp_flex is False else {})
            ns_rec = ns_coll.get(exp_b)
            if isinstance(ns_rec, Mapping) and "disp_z_mm" in ns_rec:
                body_dz = _finite_float(ns_rec.get("disp_z_mm"))
                if body_dz is None:
                    fail_reasons.append(f"per_object_{idx_p}_invalid_body_disp_z_mm")

        if e2_dz is not None and body_dz is not None:
            if abs(e2_dz - body_dz) > 1.0:
                fail_reasons.append(f"per_object_{idx_p}_disp_z_contradiction:e2={e2_dz:.2f},body={body_dz:.2f}")
            dz: float | None = min(e2_dz, body_dz)
        else:
            dz = e2_dz if e2_dz is not None else body_dz

        if idx_p == 0 and top_e2_dz is not None:
            if e2_dz is not None and abs(top_e2_dz - e2_dz) > 1.0:
                fail_reasons.append(f"e2rua_probe_primary_disp_z_contradiction:top={top_e2_dz:.2f},po0={e2_dz:.2f}")
            if body_dz is not None and abs(top_e2_dz - body_dz) > 1.0:
                fail_reasons.append(f"e2rua_probe_primary_body_disp_z_contradiction:top={top_e2_dz:.2f},body={body_dz:.2f}")
            dz = min(dz, top_e2_dz) if dz is not None else top_e2_dz
        per_obj_disp_z.append(dz)

    if e2_subprobe_failed:
        fail_reasons.append("e2rua_probe_failed")
    if release_probe_failed:
        fail_reasons.append("e2rua_release_detachment_probe_failed")
    if tipped_any:
        fail_reasons.append("object_tipped_instead_of_lifted")

    # 5. Unconditional per-object & aggregate container containment validation (including geometric numerical vetoes!)
    cc_checked = _reconcile_container_scalar(verify_report, tc, "container_containment_checked", "bool", fail_reasons)
    cc_ok = _reconcile_container_scalar(verify_report, tc, "container_containment_ok", "bool", fail_reasons)
    cc_fail_reason = _reconcile_container_scalar(verify_report, tc, "container_fail_reason", "str", fail_reasons)
    cc_disp = _reconcile_container_scalar(verify_report, tc, "container_disp_mm", "float", fail_reasons, agg_mode="max")
    cc_tilt = _reconcile_container_scalar(verify_report, tc, "container_tilt_deg", "float", fail_reasons, agg_mode="max")
    cc_margin = _reconcile_container_scalar(verify_report, tc, "container_interior_margin_mm", "signed_float", fail_reasons, agg_mode="min")
    cc_fp = _reconcile_container_scalar(verify_report, tc, "container_footprint_inside_ratio", "ratio01", fail_reasons, agg_mode="min")
    cc_above_fl = _reconcile_container_scalar(verify_report, tc, "container_obj_bottom_above_floor_mm", "signed_float", fail_reasons, agg_mode="min")
    cc_fl_z = _reconcile_container_scalar(verify_report, tc, "container_floor_z_m", "signed_float", fail_reasons, agg_mode="max")
    cc_rim_z = _reconcile_container_scalar(verify_report, tc, "container_rim_z_m", "signed_float", fail_reasons, agg_mode="min")
    cc_obj_bot_z = _reconcile_container_scalar(verify_report, tc, "container_obj_bottom_z_m", "signed_float", fail_reasons, agg_mode="min")
    cc_wall_h = _reconcile_container_scalar(verify_report, tc, "container_wall_height_mm", "float", fail_reasons, agg_mode="min")
    cc_rim_clr = _reconcile_container_scalar(verify_report, tc, "container_rim_clearance_below_mm", "signed_float", fail_reasons, agg_mode="min")

    def _veto_container_geometry(
        prefix: str,
        margin: float | None,
        fp_ratio: float | None,
        above_fl: float | None,
        fl_z: float | None,
        rim_z: float | None,
        obj_bot_z: float | None,
        wall_h: float | None,
        rim_clr: float | None,
        tilt_deg: float | None,
    ) -> None:
        if margin is not None and margin <= thresholds["min_container_interior_margin_mm"]:
            fail_reasons.append(f"{prefix}container_interior_margin_failed:{margin:.2f}mm")
        if fp_ratio is not None and fp_ratio < thresholds["min_container_footprint_inside_ratio"]:
            fail_reasons.append(f"{prefix}container_footprint_ratio_failed:{fp_ratio:.4f}")
        if above_fl is not None and above_fl < -thresholds["max_container_floor_below_tol_mm"]:
            fail_reasons.append(f"{prefix}container_obj_below_floor_failed:{above_fl:.2f}mm")

        # Local-frame rim clearance & wall-height vetoes (exact at ANY container tilt angle!)
        req_rim_clr_mm = min(0.35 * wall_h, max(6.0, 0.20 * wall_h)) if (wall_h is not None and wall_h > 0.0) else None
        if rim_clr is not None:
            if rim_clr <= 0.0:
                fail_reasons.append(f"{prefix}container_rim_clearance_nonpositive:{rim_clr:.2f}mm")
            elif req_rim_clr_mm is not None and rim_clr < req_rim_clr_mm - 0.15:
                fail_reasons.append(f"{prefix}container_rim_clearance_insufficient:{rim_clr:.2f}mm<{req_rim_clr_mm:.2f}mm")
        if above_fl is not None and wall_h is not None:
            implied_rim_clr = wall_h - above_fl
            if rim_clr is not None and abs((above_fl + rim_clr) - wall_h) > 0.5:
                fail_reasons.append(f"{prefix}container_local_vertical_identity_contradiction")
            if implied_rim_clr <= 0.0:
                fail_reasons.append(f"{prefix}container_obj_above_wall_height:{above_fl:.2f}mm>={wall_h:.2f}mm")
            elif req_rim_clr_mm is not None and implied_rim_clr < req_rim_clr_mm - 0.15:
                fail_reasons.append(f"{prefix}container_implied_rim_clearance_insufficient:{implied_rim_clr:.2f}mm")

        # World-Z cavity-center identity: BOTH floor_z_m and rim_z_m are evaluated at the SAME cavity center!
        if fl_z is not None and rim_z is not None:
            if rim_z <= fl_z:
                fail_reasons.append(f"{prefix}container_world_rim_not_above_floor")
            elif wall_h is not None and tilt_deg is not None and tilt_deg < 89.0:
                expected_world_dz_mm = wall_h * math.cos(math.radians(tilt_deg))
                actual_world_dz_mm = (rim_z - fl_z) * 1000.0
                if abs(actual_world_dz_mm - expected_world_dz_mm) > 1.5:
                    fail_reasons.append(f"{prefix}container_world_wall_height_contradiction")

        # Exact 3D rigid-frame Cauchy-Schwarz world-vs-local object-bottom reconciliation!
        # |(obj_bot_z_w - floor_z_w)*1000 - above_fl_loc*cos(tilt)| <= R_max * sin(tilt) + 1.5mm
        # (R_max = 450mm from CONTAINER_MAX_EXTENT_M = 0.85m; tightens to exact <=1.5mm at tilt=0!)
        eff_tilt = float(tilt_deg) if (tilt_deg is not None and tilt_deg >= 0.0) else 0.0
        tilt_rad = math.radians(min(eff_tilt, 89.0))
        cos_t = math.cos(tilt_rad)
        sin_t = math.sin(tilt_rad)
        world_local_tol_mm = 450.0 * sin_t + 1.5

        if obj_bot_z is not None and fl_z is not None:
            world_above_mm = (obj_bot_z - fl_z) * 1000.0
            if above_fl is not None:
                if abs(world_above_mm - above_fl * cos_t) > world_local_tol_mm:
                    fail_reasons.append(f"{prefix}container_world_local_floor_contradiction")
            elif eff_tilt < 1.0 and world_above_mm < -thresholds["max_container_floor_below_tol_mm"]:
                fail_reasons.append(f"{prefix}container_z_below_floor_failed:{world_above_mm:.2f}mm")

        if obj_bot_z is not None and rim_z is not None:
            world_rim_clr_mm = (rim_z - obj_bot_z) * 1000.0
            if rim_clr is not None:
                if abs(world_rim_clr_mm - rim_clr * cos_t) > world_local_tol_mm:
                    fail_reasons.append(f"{prefix}container_world_local_rim_contradiction")
            elif eff_tilt < 1.0 and obj_bot_z >= rim_z:
                fail_reasons.append(f"{prefix}container_obj_bottom_at_or_above_rim")

    # First: unconditionally validate EVERY per-object container field type & geometry regardless of aggregate branch
    n_po_checked = 0
    checked_po_geoms: list[dict[str, float | None]] = []
    for idx_e, entry in enumerate(per_obj):
        po_chk_raw = entry.get("container_containment_checked")
        po_ok_raw = entry.get("container_containment_ok")
        po_fr_raw = entry.get("container_fail_reason")
        po_d_raw = entry.get("container_disp_mm")
        po_t_raw = entry.get("container_tilt_deg")
        po_m_raw = entry.get("container_interior_margin_mm")
        po_fp_raw = entry.get("container_footprint_inside_ratio")
        po_af_raw = entry.get("container_obj_bottom_above_floor_mm")
        po_fz_raw = entry.get("container_floor_z_m")
        po_rz_raw = entry.get("container_rim_z_m")
        po_bz_raw = entry.get("container_obj_bottom_z_m")
        po_wh_raw = entry.get("container_wall_height_mm")
        po_rc_raw = entry.get("container_rim_clearance_below_mm")

        if po_chk_raw is not None and not isinstance(po_chk_raw, bool):
            fail_reasons.append(f"per_object_{idx_e}_container_checked_non_bool")
        if po_ok_raw is not None and not isinstance(po_ok_raw, bool):
            fail_reasons.append(f"per_object_{idx_e}_container_ok_non_bool")
        if po_fr_raw is not None and not isinstance(po_fr_raw, str):
            fail_reasons.append(f"per_object_{idx_e}_container_fail_reason_non_str")
        po_df = _nonneg_float(po_d_raw) if po_d_raw is not None else None
        if po_d_raw is not None and po_df is None:
            fail_reasons.append(f"per_object_{idx_e}_container_disp_invalid")
        po_tf = _nonneg_float(po_t_raw) if po_t_raw is not None else None
        if po_t_raw is not None and po_tf is None:
            fail_reasons.append(f"per_object_{idx_e}_container_tilt_invalid")
        po_mf = _finite_float(po_m_raw) if po_m_raw is not None else None
        if po_m_raw is not None and po_mf is None:
            fail_reasons.append(f"per_object_{idx_e}_container_margin_invalid")
        po_fpf = _finite_float(po_fp_raw) if po_fp_raw is not None else None
        if po_fp_raw is not None and (po_fpf is None or not (0.0 <= po_fpf <= 1.0)):
            fail_reasons.append(f"per_object_{idx_e}_container_footprint_invalid")
            po_fpf = None
        po_aff = _finite_float(po_af_raw) if po_af_raw is not None else None
        if po_af_raw is not None and po_aff is None:
            fail_reasons.append(f"per_object_{idx_e}_container_above_floor_invalid")
        po_fzf = _finite_float(po_fz_raw) if po_fz_raw is not None else None
        if po_fz_raw is not None and po_fzf is None:
            fail_reasons.append(f"per_object_{idx_e}_container_floor_z_invalid")
        po_rzf = _finite_float(po_rz_raw) if po_rz_raw is not None else None
        if po_rz_raw is not None and po_rzf is None:
            fail_reasons.append(f"per_object_{idx_e}_container_rim_z_invalid")
        po_bzf = _finite_float(po_bz_raw) if po_bz_raw is not None else None
        if po_bz_raw is not None and po_bzf is None:
            fail_reasons.append(f"per_object_{idx_e}_container_obj_bottom_z_invalid")
        po_whf = _nonneg_float(po_wh_raw) if po_wh_raw is not None else None
        if po_wh_raw is not None and po_whf is None:
            fail_reasons.append(f"per_object_{idx_e}_container_wall_height_invalid")
        po_rcf = _finite_float(po_rc_raw) if po_rc_raw is not None else None
        if po_rc_raw is not None and po_rcf is None:
            fail_reasons.append(f"per_object_{idx_e}_container_rim_clearance_invalid")

        if po_chk_raw is True:
            n_po_checked += 1
            if _strict_bool(po_ok_raw) is not True:
                fail_reasons.append("per_object_container_containment_failed")
            if isinstance(po_fr_raw, str) and po_fr_raw.strip():
                fail_reasons.append("per_object_container_containment_failed")
            if po_d_raw is None:
                fail_reasons.append(f"per_object_{idx_e}_container_checked_missing_disp_mm")
            elif po_df is not None and po_df > thresholds["max_container_disp_mm"]:
                fail_reasons.append(f"per_object_{idx_e}_container_disp_failed")
            if po_t_raw is None:
                fail_reasons.append(f"per_object_{idx_e}_container_checked_missing_tilt_deg")
            elif po_tf is not None and po_tf > thresholds["max_container_tilt_deg"]:
                fail_reasons.append(f"per_object_{idx_e}_container_tilt_failed")
            if po_mf is None:
                fail_reasons.append(f"per_object_{idx_e}_container_checked_missing_interior_margin_mm")
            if po_fpf is None:
                fail_reasons.append(f"per_object_{idx_e}_container_checked_missing_footprint_ratio")
            _veto_container_geometry(
                f"per_object_{idx_e}_", po_mf, po_fpf, po_aff, po_fzf, po_rzf, po_bzf, po_whf, po_rcf, po_tf
            )
            checked_po_geoms.append({
                "disp": po_df,
                "tilt": po_tf,
                "margin": po_mf,
                "fp": po_fpf,
                "above_fl": po_aff,
                "fl_z": po_fzf,
                "rim_z": po_rzf,
                "obj_bot_z": po_bzf,
                "wall_h": po_whf,
                "rim_clr": po_rcf,
            })
        else:
            if any(
                v is not None
                for v in (
                    po_ok_raw,
                    po_d_raw,
                    po_t_raw,
                    po_m_raw,
                    po_fp_raw,
                    po_af_raw,
                    po_fz_raw,
                    po_rz_raw,
                    po_bz_raw,
                    po_wh_raw,
                    po_rc_raw,
                )
            ) or (isinstance(po_fr_raw, str) and po_fr_raw.strip()):
                fail_reasons.append(f"per_object_{idx_e}_container_unchecked_contradiction")

    if cc_checked is True:
        if cc_ok is not True:
            fail_reasons.append(f"container_containment_failed:{cc_fail_reason or 'not_ok'}")
        if isinstance(cc_fail_reason, str) and cc_fail_reason.strip():
            fail_reasons.append(f"container_fail_reason_present:{cc_fail_reason}")
        if cc_disp is None:
            fail_reasons.append("container_checked_missing_disp_mm")
        elif cc_disp > thresholds["max_container_disp_mm"]:
            fail_reasons.append(f"container_displaced_excessively:{cc_disp:.2f}mm")
        if cc_tilt is None:
            fail_reasons.append("container_checked_missing_tilt_deg")
        elif cc_tilt > thresholds["max_container_tilt_deg"]:
            fail_reasons.append(f"container_tilted_excessively:{cc_tilt:.2f}deg")
        if cc_margin is None:
            fail_reasons.append("container_checked_missing_interior_margin_mm")
        if cc_fp is None:
            fail_reasons.append("container_checked_missing_footprint_ratio")
        _veto_container_geometry(
            "", cc_margin, cc_fp, cc_above_fl, cc_fl_z, cc_rim_z, cc_obj_bot_z, cc_wall_h, cc_rim_clr, cc_tilt
        )
        if n_po_checked == 0:
            fail_reasons.append("container_checked_without_per_object_evidence")
        else:
            po_margins = [g["margin"] for g in checked_po_geoms if g["margin"] is not None]
            if cc_margin is not None and po_margins and cc_margin > min(po_margins) + 0.05:
                fail_reasons.append("container_aggregate_margin_contradicts_per_object")

            # Reconcile ALL aggregate geometry fields against the min-margin representative per-object record(s)
            # (matching isolated_verify.py:2440 representative copy semantics for both 1 and N checked objects!)
            agg_geom: dict[str, float | None] = {
                "disp": cc_disp,
                "tilt": cc_tilt,
                "margin": cc_margin,
                "fp": cc_fp,
                "above_fl": cc_above_fl,
                "fl_z": cc_fl_z,
                "rim_z": cc_rim_z,
                "obj_bot_z": cc_obj_bot_z,
                "wall_h": cc_wall_h,
                "rim_clr": cc_rim_clr,
            }
            geom_tols: dict[str, float] = {
                "disp": 0.05,
                "tilt": 0.05,
                "margin": 0.05,
                "fp": 0.005,
                "above_fl": 0.05,
                "fl_z": 0.0005,
                "rim_z": 0.0005,
                "obj_bot_z": 0.0005,
                "wall_h": 0.05,
                "rim_clr": 0.05,
            }
            if po_margins:
                min_m = min(po_margins)
                rep_cands = [g for g in checked_po_geoms if g["margin"] is not None and abs(g["margin"] - min_m) <= 0.05]
            else:
                rep_cands = list(checked_po_geoms)

            def _rep_matches(cand: Mapping[str, float | None]) -> list[str]:
                diffs: list[str] = []
                for gk, tol in geom_tols.items():
                    av = agg_geom[gk]
                    cv = cand[gk]
                    if (av is None) != (cv is None):
                        diffs.append(f"{gk}_presence")
                    elif av is not None and cv is not None and abs(av - cv) > tol:
                        diffs.append(gk)
                return diffs

            matched_any_rep = False
            best_diffs: list[str] = []
            for cand in rep_cands:
                d_list = _rep_matches(cand)
                if not d_list:
                    matched_any_rep = True
                    break
                if not best_diffs or len(d_list) < len(best_diffs):
                    best_diffs = d_list
            if not matched_any_rep:
                for dk in best_diffs:
                    fail_reasons.append(f"container_aggregate_per_object_contradiction:{dk}")
    else:
        if any(
            v is not None
            for v in (
                cc_ok,
                cc_disp,
                cc_tilt,
                cc_margin,
                cc_fp,
                cc_above_fl,
                cc_fl_z,
                cc_rim_z,
                cc_obj_bot_z,
                cc_wall_h,
                cc_rim_clr,
            )
        ) or (isinstance(cc_fail_reason, str) and cc_fail_reason.strip()):
            fail_reasons.append("container_unchecked_contradictory_failure")
        if n_po_checked > 0:
            fail_reasons.append("per_object_container_contradicts_unchecked_aggregate")

    # 6. Reconciled collateral bystander check (exempting ONLY validated per_object targets!)
    bystanders, max_bystander_mm, max_bystander_name, byst_malformed = _collect_bystander_displacements(
        verify_report, validated_matched_typed
    )
    if byst_malformed:
        fail_reasons.extend(byst_malformed)
    if max_bystander_mm > thresholds["max_bystander_disp_mm"]:
        fail_reasons.append(
            f"collateral_bystander_displacement:{max_bystander_name or 'unknown'}:{max_bystander_mm:.2f}mm"
        )

    # 7. Per-object linguistic task contract audit (fail-closed on missing per-object action text or unassigned global obligations)
    action_texts = _extract_action_texts(vision_spec)
    top_act_raw = vision_spec.get("deepseek_action")
    top_act = top_act_raw.strip() if isinstance(top_act_raw, str) else ""
    n_req_container = 0
    n_lift_only = 0
    any_compound = False
    obj_contracts: list[dict[str, Any]] = []

    for idx_o in range(vobjs_count):
        raw_obj = vobjs[idx_o] if isinstance(vobjs, list) and idx_o < len(vobjs) else None
        raw_sa = raw_obj.get("semantic_action") if isinstance(raw_obj, Mapping) else None
        if raw_sa is not None and not isinstance(raw_sa, str):
            fail_reasons.append(f"obj_{idx_o}_invalid_semantic_action_type")
            act_i = ""
        else:
            sa_clean = raw_sa.strip() if isinstance(raw_sa, str) else ""
            if vobjs_count > 1:
                if not sa_clean:
                    fail_reasons.append(f"obj_{idx_o}_missing_semantic_action_in_multi_object_scene")
                act_i = sa_clean
            else:
                act_i = sa_clean or top_act
                if not act_i:
                    fail_reasons.append("obj_0_missing_semantic_action_contract")

        req_cont_i = _requires_container_interior(act_i)
        lift_only_i = _is_lift_without_place(act_i)
        comp_i = bool(_COMPOUND_ACTION_RE.search(act_i))
        if req_cont_i:
            n_req_container += 1
        if lift_only_i:
            n_lift_only += 1
        any_compound = any_compound or comp_i

        po_i = per_obj[idx_o] if idx_o < len(per_obj) else {}
        mb_i = po_i.get("matched_body") if isinstance(po_i.get("matched_body"), str) else ""
        sa_units_i = _group_global_action_units(act_i) if act_i else []
        sa_strict_i = (
            len(sa_units_i) == 1
            and bool(sa_units_i[0]["strictly_singular"])
            and bool(sa_units_i[0]["target_tokens"])
        )
        sa_toks_i = sa_units_i[0]["target_tokens"] if sa_units_i else (_extract_target_tokens(_extract_pre_dest_phrase(act_i)) if act_i else set())
        if (
            vobjs_count == 1
            and act_i
            and not sa_strict_i
            and len(sa_units_i) == 1
            and bool(sa_units_i[0]["target_tokens"] or sa_units_i[0]["target_phrase"])
            and mb_i
        ):
            mk_i = "flex" if str(po_i.get("matched_object_type") or "").strip().lower() == "flex" else "body"
            is_verified_movable = (
                (mk_i == "body" and isinstance(verify_report.get("free_bodies"), Mapping) and mb_i in free_bodies)
                or (mk_i == "flex" and isinstance(verify_report.get("flex_objects"), Mapping) and mb_i in flex_objects)
            )
            typed_entities = _collect_typed_scene_entities(verify_report, tc, per_obj, free_bodies, flex_objects)
            if is_verified_movable and _is_scene_unique_definite_singular(
                sa_units_i[0]["target_phrase"],
                mk_i,
                mb_i,
                typed_entities - {(mk_i, mb_i)},
                full_action_text=act_i,
            ):
                sa_strict_i = True
        if act_i and not sa_strict_i:
            fail_reasons.append(f"obj_{idx_o}_semantic_action_nonsingular_or_unresolved_target")
        obj_contracts.append({
            "obj_index": idx_o,
            "req_container": req_cont_i,
            "lift_only": lift_only_i,
            "sa_strictly_singular": sa_strict_i,
            "sa_tokens": sa_toks_i,
            "body_tokens": _extract_target_tokens(mb_i, is_body_name=True) if mb_i else set(),
        })

        if req_cont_i:
            if _strict_bool(po_i.get("container_containment_checked")) is not True:
                fail_reasons.append(f"obj_{idx_o}_container_containment_unverified_for_interior_action")

        exp_flex_i = (
            po_i.get("matched_object_type") == "flex"
            if po_i.get("matched_object_type") in ("body", "flex")
            else None
        )
        ns_coll_i = flex_objects if exp_flex_i is True else (free_bodies if exp_flex_i is False else {})
        ns_rec_i = ns_coll_i.get(mb_i) if mb_i else None
        e2_raw = verify_report.get("e2rua_probe")
        e2_m_top = e2_raw.get("metrics") if isinstance(e2_raw, Mapping) and isinstance(e2_raw.get("metrics"), Mapping) else None
        e2_po_list = verify_report.get("e2rua_probe_per_object")
        e2_po_entry = e2_po_list[idx_o] if isinstance(e2_po_list, list) and idx_o < len(e2_po_list) else None
        e2_po_metrics = (
            e2_po_entry.get("metrics")
            if isinstance(e2_po_entry, Mapping) and isinstance(e2_po_entry.get("metrics"), Mapping)
            else None
        )
        peak_lift_i, peak_invalid_i = _extract_peak_z_lift_mm(
            po_i,
            ns_rec_i if isinstance(ns_rec_i, Mapping) else None,
            e2_po_metrics,
            e2_m_top,
            is_primary=(idx_o == 0),
        )
        plan_steps_i: list[Mapping[str, Any]] = []
        if isinstance(action_plan, Mapping) and isinstance(action_plan.get("steps"), list):
            for st_cand in action_plan["steps"]:
                if isinstance(st_cand, Mapping) and st_cand.get("object_index") == idx_o:
                    plan_steps_i.append(st_cand)
        vobj_m = raw_obj if isinstance(raw_obj, Mapping) else None

        if lift_only_i:
            dz_i = per_obj_disp_z[idx_o] if idx_o < len(per_obj_disp_z) else None
            is_tabletop_hop = (
                (not req_cont_i)
                and (not _is_explicit_terminal_elevation_action(act_i))
                and _is_same_height_tabletop_relocation(vobj_m, plan_steps_i)
            )
            if not is_tabletop_hop:
                if dz_i is None or dz_i < thresholds["min_lift_only_disp_z_mm"]:
                    fail_reasons.append(f"obj_{idx_o}_lift_action_no_terminal_elevation:disp_z={dz_i}")
            else:
                if peak_invalid_i:
                    fail_reasons.append(f"obj_{idx_o}_invalid_peak_z_lift_mm")
                elif dz_i is None or dz_i < -thresholds["max_tabletop_hop_neg_disp_z_mm"]:
                    fail_reasons.append(f"obj_{idx_o}_tabletop_hop_excess_drop:disp_z={dz_i}")
                elif peak_lift_i is not None:
                    if peak_lift_i < thresholds["min_tabletop_hop_peak_lift_mm"]:
                        fail_reasons.append(
                            f"obj_{idx_o}_tabletop_hop_no_peak_lift:peak_z_lift_mm={peak_lift_i:.2f}"
                        )
                    elif _strict_bool(po_i.get("support_z_ok")) is not True:
                        fail_reasons.append(f"obj_{idx_o}_tabletop_hop_support_z_failed")
                else:
                    # Legacy verify_report without peak_z_lift_mm: allow same-height tabletop settle only when
                    # cleanly detached, untipped, explicitly on-support (support_z_ok is True), and task_goal_pass=True.
                    if (
                        detached is True
                        and not tipped_any
                        and _strict_bool(po_i.get("support_z_ok")) is True
                        and _strict_bool(po_i.get("task_goal_pass")) is True
                    ):
                        advisories.append(f"obj_{idx_o}_tabletop_hop_peak_lift_unrecorded_requires_vlm_midframe")
                    else:
                        fail_reasons.append(f"obj_{idx_o}_lift_action_no_terminal_elevation:disp_z={dz_i}")
        elif _is_explicit_terminal_elevation_action(act_i) or any(
            str(st.get("action_primitive") or "") == "stack_on_object" for st in plan_steps_i
        ):
            # Bare hold/stack instructions (even when containing placement verbs like 'stack') enforce terminal elevation!
            dz_i = per_obj_disp_z[idx_o] if idx_o < len(per_obj_disp_z) else None
            if dz_i is None or dz_i < thresholds["min_lift_only_disp_z_mm"]:
                fail_reasons.append(f"obj_{idx_o}_lift_action_no_terminal_elevation:disp_z={dz_i}")
        elif _has_positive_clause(act_i, _LIFT_VERB_RE):
            # Explicit lift-and-place instruction: if peak_z_lift_mm is recorded, still enforce mid-trajectory lift & settle floor!
            dz_i = per_obj_disp_z[idx_o] if idx_o < len(per_obj_disp_z) else None
            if peak_invalid_i:
                fail_reasons.append(f"obj_{idx_o}_invalid_peak_z_lift_mm")
            elif peak_lift_i is not None:
                if peak_lift_i < thresholds["min_tabletop_hop_peak_lift_mm"]:
                    fail_reasons.append(
                        f"obj_{idx_o}_tabletop_hop_no_peak_lift:peak_z_lift_mm={peak_lift_i:.2f}"
                    )
                if dz_i is not None and dz_i < -thresholds["max_tabletop_hop_neg_disp_z_mm"]:
                    fail_reasons.append(f"obj_{idx_o}_tabletop_hop_excess_drop:disp_z={dz_i}")

    any_req_container = n_req_container > 0
    any_lift_only = n_lift_only > 0

    if top_act and vobjs_count > 0:
        top_units = _group_global_action_units(top_act)
        if vobjs_count == 1:
            if _requires_container_interior(top_act) and not any_req_container:
                fail_reasons.append("global_action_container_obligation_unassigned")
            if _is_lift_without_place(top_act) and not any_lift_only:
                fail_reasons.append("global_action_lift_obligation_unassigned")
            if len(top_units) != 1:
                fail_reasons.append(f"global_action_scope_unit_count_mismatch:{len(top_units)}!=1")
            elif not top_units[0]["strictly_singular"] or not top_units[0]["target_tokens"]:
                po_0 = per_obj[0] if (per_obj and isinstance(per_obj[0], Mapping)) else {}
                mb_0 = po_0.get("matched_body") if isinstance(po_0.get("matched_body"), str) else ""
                mk_0 = "flex" if str(po_0.get("matched_object_type") or "").strip().lower() == "flex" else "body"
                is_verified_movable_0 = (
                    (mk_0 == "body" and isinstance(verify_report.get("free_bodies"), Mapping) and mb_0 in free_bodies)
                    or (mk_0 == "flex" and isinstance(verify_report.get("flex_objects"), Mapping) and mb_0 in flex_objects)
                )
                typed_entities_0 = _collect_typed_scene_entities(verify_report, tc, per_obj, free_bodies, flex_objects)
                top_unique_ok = bool(
                    (top_units[0]["target_tokens"] or top_units[0]["target_phrase"])
                    and mb_0
                    and is_verified_movable_0
                    and _is_scene_unique_definite_singular(
                        top_units[0]["target_phrase"],
                        mk_0,
                        mb_0,
                        typed_entities_0 - {(mk_0, mb_0)},
                        full_action_text=top_act,
                    )
                )
                if not top_unique_ok:
                    fail_reasons.append("global_action_target_nonsingular_or_unresolved")
        else:
            top_has_cont = _requires_container_interior(top_act) or any(u["req_container"] for u in top_units)
            top_has_lift = any(u["lift_only"] for u in top_units)
            if top_has_cont and not any_req_container:
                fail_reasons.append("global_action_container_obligation_unassigned")
            if top_has_lift and not any_lift_only:
                fail_reasons.append("global_action_lift_obligation_unassigned")
            if len(top_units) == 0:
                fail_reasons.append("global_action_no_verifiable_action_units")
            elif len(top_units) == 1:
                # Single homogeneous global clause covering all vobjs_count >= 2 objects:
                # require homogeneous obligations AND exact explicit cardinality == vobjs_count.
                u0 = top_units[0]
                if (top_has_cont and n_req_container < vobjs_count) or (top_has_lift and n_lift_only < vobjs_count):
                    fail_reasons.append(f"global_action_partial_scope_unit_count_mismatch:1!={vobjs_count}")
                elif not _matches_exact_multi_object_count(u0["target_phrase"], vobjs_count):
                    fail_reasons.append("global_action_multi_object_scope_unresolved")
            else:
                # Multi-clause global instruction: unconditionally reconcile unit count, singularity, obligations, and target identities.
                ok_bij, bij_err = _reconcile_global_partial_obligations_bijection(top_act, obj_contracts)
                if not ok_bij and bij_err:
                    fail_reasons.append(bij_err)

    if any_compound or any(_COMPOUND_ACTION_RE.search(t) for t in action_texts):
        any_compound = True
        advisories.append("compound_non_translation_action_requires_vlm_certification")

    primary_disp_z = per_obj_disp_z[0] if per_obj_disp_z else None
    return {
        "pass": len(fail_reasons) == 0,
        "fail_reasons": list(dict.fromkeys(fail_reasons)),
        "advisories": list(dict.fromkeys(advisories)),
        "metrics": {
            "matched_body": tc.get("matched_body"),
            "action_texts": action_texts,
            "max_penetration_mm": round(max_pen, 3) if max_pen is not None else None,
            "max_goal_xy_err_mm": round(max_goal_xy_err, 2) if max_goal_xy_err is not None else None,
            "final_robot_contact_detached": detached,
            "final_robot_contact_count": contact_cnt if contact_cnt_valid else None,
            "container_containment_checked": cc_checked,
            "container_containment_ok": cc_ok,
            "container_disp_mm": round(cc_disp, 2) if cc_disp is not None else None,
            "container_tilt_deg": round(cc_tilt, 2) if cc_tilt is not None else None,
            "max_bystander_disp_mm": round(max_bystander_mm, 2),
            "max_bystander_name": max_bystander_name,
            "bystander_disps_mm": {k: round(v, 2) for k, v in sorted(bystanders.items())},
            "tipped_instead_of_lifted": tipped_any,
            "primary_disp_z_mm": round(primary_disp_z, 2) if primary_disp_z is not None else None,
            "requires_container_interior": any_req_container,
            "lift_without_place_detected": any_lift_only,
            "compound_action_detected": any_compound,
        },
    }


def _stabilize_frame_homography(
    frame0: np.ndarray,
    frame_end: np.ndarray,
    exclude_boxes: list[tuple[int, int, int, int]] | None = None,
) -> tuple[np.ndarray, float]:
    """Estimate static-background homography (masking manipulated object ROIs and rejecting large shifts)."""
    h, w = frame0.shape[:2]
    gray0 = cv2.cvtColor(frame0, cv2.COLOR_BGR2GRAY)
    graye = cv2.cvtColor(frame_end, cv2.COLOR_BGR2GRAY)
    bg_mask = np.full((h, w), 255, dtype=np.uint8)
    for x0, y0, x1, y1 in exclude_boxes or []:
        bg_mask[max(0, y0) : min(h, y1), max(0, x0) : min(w, x1)] = 0
    if int((bg_mask > 0).sum()) < int(0.25 * h * w):
        bg_mask[:] = 255

    orb = cv2.ORB_create(nfeatures=1200)
    kp0, des0 = orb.detectAndCompute(gray0, bg_mask)
    kpe, dese = orb.detectAndCompute(graye, bg_mask)
    if des0 is None or dese is None or len(kp0) < 12 or len(kpe) < 12:
        return frame_end, 0.0
    bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
    matches = sorted(bf.match(dese, des0), key=lambda m: m.distance)[:250]
    if len(matches) < 12:
        return frame_end, 0.0
    pts_e = np.float32([kpe[m.queryIdx].pt for m in matches]).reshape(-1, 1, 2)
    pts_0 = np.float32([kp0[m.trainIdx].pt for m in matches]).reshape(-1, 1, 2)
    H, mask = cv2.findHomography(pts_e, pts_0, cv2.RANSAC, 3.0)
    if H is None or mask is None:
        return frame_end, 0.0
    inlier_ratio = float(mask.ravel().mean())
    if inlier_ratio < 0.35 or not np.all(np.isfinite(H)):
        return frame_end, inlier_ratio
    det = float(np.linalg.det(H[:2, :2]))
    if not (0.7 <= det <= 1.4):
        return frame_end, inlier_ratio
    corners = np.float32([[[0, 0]], [[w - 1, 0]], [[w - 1, h - 1]], [[0, h - 1]]])
    warped_c = cv2.perspectiveTransform(corners, H)
    max_shift = float(np.linalg.norm(warped_c - corners, axis=2).max())
    if max_shift > 0.12 * math.hypot(w, h):
        return frame_end, inlier_ratio
    warped = cv2.warpPerspective(frame_end, H, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    return warped, inlier_ratio


def _illumination_normalized_lab_diff(frame0: np.ndarray, frame_end: np.ndarray) -> np.ndarray:
    """CIE Lab difference with robust median/MAD L-channel gain/bias normalization (auto-exposure immune)."""
    l0 = cv2.cvtColor(frame0, cv2.COLOR_BGR2LAB).astype(np.float32)
    le = cv2.cvtColor(frame_end, cv2.COLOR_BGR2LAB).astype(np.float32)
    m0 = float(np.median(l0[:, :, 0]))
    me = float(np.median(le[:, :, 0]))
    s0 = max(2.0, float(np.median(np.abs(l0[:, :, 0] - m0))))
    se = max(2.0, float(np.median(np.abs(le[:, :, 0] - me))))
    scale = float(np.clip(s0 / se, 0.5, 2.0))
    le_norm = le.copy()
    le_norm[:, :, 0] = np.clip((le[:, :, 0] - me) * scale + m0, 0.0, 255.0)
    return np.linalg.norm(le_norm - l0, axis=2)


def _parse_strict_resolution_pair(val: Any) -> tuple[int, int] | None:
    if not isinstance(val, (list, tuple)) or len(val) != 2:
        return None
    w_raw, h_raw = val[0], val[1]
    if isinstance(w_raw, bool) or isinstance(h_raw, bool):
        return None
    if not isinstance(w_raw, int) or not isinstance(h_raw, int):
        return None
    if not (32 <= w_raw <= 16384 and 32 <= h_raw <= 16384):
        return None
    return int(w_raw), int(h_raw)


def _resolve_spec_reference_resolution(
    vision_spec: Mapping[str, Any],
    spec_ref_resolution: tuple[int, int] | None = None,
) -> tuple[tuple[int, int] | None, str | None, str | None]:
    """Bind vision_spec pixel coordinates strictly to explicit reference dimensions; NEVER infer from output render_resolution."""
    found: list[tuple[int, int]] = []

    for pair_key in ("reference_resolution", "camera_resolution", "image_size", "spec_resolution"):
        if pair_key in vision_spec and vision_spec[pair_key] is not None:
            parsed = _parse_strict_resolution_pair(vision_spec[pair_key])
            if parsed is None:
                return None, None, f"invalid_vision_spec_{pair_key}"
            found.append(parsed)

    for wk, hk in (("render_width", "render_height"), ("image_width", "image_height"), ("width", "height")):
        has_w = wk in vision_spec and vision_spec[wk] is not None
        has_h = hk in vision_spec and vision_spec[hk] is not None
        if has_w or has_h:
            if not (has_w and has_h):
                return None, None, f"incomplete_vision_spec_dimensions:{wk}/{hk}"
            parsed = _parse_strict_resolution_pair((vision_spec[wk], vision_spec[hk]))
            if parsed is None:
                return None, None, f"invalid_vision_spec_dimensions:{wk}/{hk}"
            found.append(parsed)

    caller_dim: tuple[int, int] | None = None
    if spec_ref_resolution is not None:
        caller_dim = _parse_strict_resolution_pair(spec_ref_resolution)
        if caller_dim is None:
            raise ValueError(f"invalid_spec_ref_resolution:{spec_ref_resolution!r}")

    if found:
        if len(set(found)) > 1:
            return None, None, "conflicting_vision_spec_reference_resolutions"
        spec_dim = found[0]
        if caller_dim is not None and caller_dim != spec_dim:
            return None, None, f"vision_spec_reference_resolution_mismatch:spec={spec_dim[0]}x{spec_dim[1]},caller={caller_dim[0]}x{caller_dim[1]}"
        return spec_dim, "vision_spec", None

    if caller_dim is not None:
        return caller_dim, "caller_override", None

    return None, None, "missing_vision_spec_reference_resolution"


def _patch_bounds(
    center_xy: Any,
    box_wh: Any,
    w: int,
    h: int,
    sx: float = 1.0,
    sy: float = 1.0,
) -> tuple[int, int, int, int] | None:
    if not isinstance(center_xy, (list, tuple)) or len(center_xy) < 2:
        return None
    cx_raw = _finite_float(center_xy[0])
    cy_raw = _finite_float(center_xy[1])
    if cx_raw is None or cy_raw is None:
        return None
    cx = cx_raw * sx
    cy = cy_raw * sy
    if not (math.isfinite(cx) and math.isfinite(cy)):
        return None
    if not (-0.1 * w <= cx <= 1.1 * w and -0.1 * h <= cy <= 1.1 * h):
        return None
    bw, bh = None, None
    if box_wh is not None:
        if not isinstance(box_wh, (list, tuple)) or len(box_wh) < 2:
            return None
        bw_raw = _finite_float(box_wh[0])
        bh_raw = _finite_float(box_wh[1])
        if bw_raw is None or bh_raw is None or bw_raw <= 0.0 or bh_raw <= 0.0:
            return None
        bw = bw_raw * sx
        bh = bh_raw * sy
        if not (math.isfinite(bw) and math.isfinite(bh) and 0.0 < bw <= 2.0 * w and 0.0 < bh <= 2.0 * h):
            return None
    min_r = max(8, int(round(min(w, h) * 0.042)))
    rx_f = (bw if (bw is not None and bw > 4.0) else w * 0.08) * 0.70
    ry_f = (bh if (bh is not None and bh > 4.0) else h * 0.08) * 0.70
    if not (math.isfinite(rx_f) and math.isfinite(ry_f)):
        return None
    rx = max(min_r, min(w, int(round(rx_f))))
    ry = max(min_r, min(h, int(round(ry_f))))
    x0 = max(0, min(w - 1, int(round(cx)) - rx))
    x1 = max(x0 + 1, min(w, int(round(cx)) + rx))
    y0 = max(0, min(h - 1, int(round(cy)) - ry))
    y1 = max(y0 + 1, min(h, int(round(cy)) + ry))
    if (x1 - x0) < 8 or (y1 - y0) < 8:
        return None
    return x0, y0, x1, y1


def _patch_diff_stats(diff_map: np.ndarray, bounds: tuple[int, int, int, int]) -> dict[str, float]:
    x0, y0, x1, y1 = bounds
    sub = diff_map[y0:y1, x0:x1]
    return {
        "mean_lab_diff": round(float(sub.mean()), 2),
        "p90_lab_diff": round(float(np.percentile(sub, 90)), 2),
        "frac_gt14": round(float((sub >= 14.0).mean()), 4),
    }


def check_terminal_visual_alignment(
    real_frames: list[np.ndarray],
    sim_main_frames: list[np.ndarray],
    vision_spec: Mapping[str, Any],
    verify_report: Mapping[str, Any] | None = None,
    terminal_occluder_mask: np.ndarray | None = None,
    thresholds: Mapping[str, float] = DEFAULT_THRESHOLDS,
    spec_ref_resolution: tuple[int, int] | None = None,
) -> dict[str, Any]:
    """Compare REAL vs SIM start-to-end visual change at source_px and destination_px regions."""
    thresholds = _validate_thresholds(thresholds)
    fail_reasons: list[str] = []
    if len(real_frames) < 2 or len(sim_main_frames) < 2:
        return {"pass": False, "fail_reasons": ["insufficient_frames_for_visual_alignment"], "per_object": []}

    m0, me = sim_main_frames[0], sim_main_frames[-1]
    h, w = m0.shape[:2]
    r0 = cv2.resize(real_frames[0], (w, h), interpolation=cv2.INTER_AREA)
    re_raw = cv2.resize(real_frames[-1], (w, h), interpolation=cv2.INTER_AREA)

    vobjs = vision_spec.get("objects") if isinstance(vision_spec, Mapping) else None
    ref_dim, ref_source, ref_err = _resolve_spec_reference_resolution(
        vision_spec if isinstance(vision_spec, Mapping) else {},
        spec_ref_resolution=spec_ref_resolution,
    )
    if ref_err is not None or ref_dim is None:
        return {
            "pass": False,
            "fail_reasons": [ref_err or "missing_vision_spec_reference_resolution"],
            "spec_reference_resolution": None,
            "spec_reference_resolution_source": None,
            "sim_resolution": [w, h],
            "per_object": [],
        }
    sx = float(w) / float(ref_dim[0])
    sy = float(h) / float(ref_dim[1])

    pre_bounds: list[tuple[tuple[int, int, int, int] | None, tuple[int, int, int, int] | None]] = []
    exclude_boxes: list[tuple[int, int, int, int]] = []
    bbox_malformed_flags: list[bool] = []
    if isinstance(vobjs, list):
        for obj in vobjs:
            if isinstance(obj, Mapping):
                if "bbox_xywh" in obj and obj["bbox_xywh"] is not None:
                    bbox = obj["bbox_xywh"]
                    if (
                        isinstance(bbox, (list, tuple))
                        and len(bbox) == 4
                        and all(_finite_float(c) is not None for c in bbox)
                    ):
                        bwh: Any = bbox[2:4]
                        bbox_bad = False
                    else:
                        bwh = None
                        bbox_bad = True
                else:
                    bwh = None
                    bbox_bad = False
                bbox_malformed_flags.append(bbox_bad)
                if bbox_bad:
                    pre_bounds.append((None, None))
                else:
                    sb = _patch_bounds(obj.get("source_px"), bwh, w, h, sx=sx, sy=sy)
                    db = _patch_bounds(obj.get("destination_px"), bwh, w, h, sx=sx, sy=sy)
                    pre_bounds.append((sb, db))
                    if sb:
                        exclude_boxes.append(sb)
                    if db:
                        exclude_boxes.append(db)
            else:
                bbox_malformed_flags.append(False)
                pre_bounds.append((None, None))

    re_stab, homography_inlier = _stabilize_frame_homography(r0, re_raw, exclude_boxes=exclude_boxes)
    d_real = _illumination_normalized_lab_diff(r0, re_stab)
    d_sim = _illumination_normalized_lab_diff(m0, me)

    global_real_chg = float((d_real >= 16.0).mean())
    global_sim_chg = float((d_sim >= 16.0).mean())

    g_real = cv2.resize(d_real, (32, 24), interpolation=cv2.INTER_AREA).ravel()
    g_sim = cv2.resize(d_sim, (32, 24), interpolation=cv2.INTER_AREA).ravel()
    g_r_c = g_real - g_real.mean()
    g_s_c = g_sim - g_sim.mean()
    denom = float(np.linalg.norm(g_r_c) * np.linalg.norm(g_s_c))
    spatial_corr = float((g_r_c * g_s_c).sum() / denom) if denom > 1e-6 else 0.0

    if (
        global_sim_chg > thresholds["max_excess_sim_global_change_frac"]
        and global_real_chg < thresholds["calm_real_global_change_frac"]
    ):
        fail_reasons.append(f"excessive_sim_scene_disruption:sim={global_sim_chg:.3f},real={global_real_chg:.3f}")

    if not isinstance(vobjs, list) or len(vobjs) == 0:
        fail_reasons.append("no_vision_spec_objects")
        return {
            "pass": False,
            "fail_reasons": fail_reasons,
            "global_real_changed_frac": round(global_real_chg, 4),
            "global_sim_changed_frac": round(global_sim_chg, 4),
            "change_map_spatial_corr": round(spatial_corr, 4),
            "real_homography_inlier_ratio": round(homography_inlier, 4),
            "per_object": [],
        }

    per_object_results: list[dict[str, Any]] = []
    for idx, obj in enumerate(vobjs):
        if not isinstance(obj, Mapping):
            fail_reasons.append(f"obj_{idx}_malformed")
            continue
        src_b, dst_b = pre_bounds[idx]
        obj_fails: list[str] = []
        if idx < len(bbox_malformed_flags) and bbox_malformed_flags[idx]:
            obj_fails.append(f"obj_{idx}_invalid_bbox_xywh")

        src_real = _patch_diff_stats(d_real, src_b) if src_b else None
        src_sim = _patch_diff_stats(d_sim, src_b) if src_b else None
        dst_real = _patch_diff_stats(d_real, dst_b) if dst_b else None
        dst_sim = _patch_diff_stats(d_sim, dst_b) if dst_b else None
        dst_occ_frac: float | None = None

        if src_b is None:
            obj_fails.append(f"obj_{idx}_invalid_source_px")
        elif src_real and src_sim:
            real_src_active = (
                src_real["p90_lab_diff"] >= thresholds["real_src_active_p90"]
                and src_real["frac_gt14"] >= thresholds["real_src_active_frac14"]
            )
            sim_src_active = (
                src_sim["p90_lab_diff"] >= thresholds["sim_src_min_p90"]
                and src_sim["frac_gt14"] >= thresholds["sim_src_min_frac14"]
            )
            if real_src_active and not sim_src_active:
                obj_fails.append(f"obj_{idx}_sim_source_unchanged")

        if dst_b is None:
            obj_fails.append(f"obj_{idx}_invalid_destination_px")
        elif dst_real and dst_sim:
            if terminal_occluder_mask is not None and terminal_occluder_mask.shape == (h, w):
                x0, y0, x1, y1 = dst_b
                dst_occ_frac = round(float(terminal_occluder_mask[y0:y1, x0:x1].mean()), 4)
                if dst_occ_frac > thresholds["max_dst_terminal_occ_frac"]:
                    obj_fails.append(f"obj_{idx}_destination_occluded_at_terminal:{dst_occ_frac:.3f}")

            real_dst_active = (
                dst_real["p90_lab_diff"] >= thresholds["real_dst_active_p90"]
                and dst_real["frac_gt14"] >= thresholds["real_dst_active_frac14"]
                and dst_real["mean_lab_diff"] >= thresholds["real_dst_active_mean"]
            )
            sim_dst_active = (
                dst_sim["p90_lab_diff"] >= thresholds["sim_dst_min_p90"]
                and dst_sim["frac_gt14"] >= thresholds["sim_dst_min_frac14"]
                and dst_sim["mean_lab_diff"] >= thresholds["sim_dst_min_mean"]
            )
            if real_dst_active and not sim_dst_active:
                obj_fails.append(f"obj_{idx}_sim_destination_unchanged_empty")

        fail_reasons.extend(obj_fails)
        per_object_results.append({
            "obj_index": idx,
            "pass": len(obj_fails) == 0,
            "fail_reasons": obj_fails,
            "source_px": obj.get("source_px"),
            "destination_px": obj.get("destination_px"),
            "src_real": src_real,
            "src_sim": src_sim,
            "dst_real": dst_real,
            "dst_sim": dst_sim,
            "dst_terminal_occluder_frac": dst_occ_frac,
        })

    return {
        "pass": len(fail_reasons) == 0,
        "fail_reasons": list(dict.fromkeys(fail_reasons)),
        "spec_reference_resolution": [ref_dim[0], ref_dim[1]],
        "spec_reference_resolution_source": ref_source,
        "sim_resolution": [w, h],
        "global_real_changed_frac": round(global_real_chg, 4),
        "global_sim_changed_frac": round(global_sim_chg, 4),
        "change_map_spatial_corr": round(spatial_corr, 4),
        "real_homography_inlier_ratio": round(homography_inlier, 4),
        "per_object": per_object_results,
    }


def build_six_panel_grid(
    real_frames: list[np.ndarray],
    sim_main_frames: list[np.ndarray],
    tile_w: int = 420,
    tile_h: int = 300,
    mid_frac: float = 0.5,
) -> np.ndarray:
    """Compose neutral 2x3 grid: [REAL t=0 | REAL mid | REAL end] over [SIM t=0 | SIM mid | SIM end]."""
    if len(real_frames) < 2 or len(sim_main_frames) < 2:
        raise ValueError("Both real_frames and sim_main_frames need at least 2 frames")
    mf = _finite_float(mid_frac)
    if mf is None or not (0.0 < mf < 1.0):
        mf = 0.5

    def _pick3(seq: list[np.ndarray]) -> list[np.ndarray]:
        if abs(mf - 0.5) < 1e-6:
            mid_idx = len(seq) // 2
        else:
            mid_idx = max(0, min(len(seq) - 1, int(round(mf * (len(seq) - 1)))))
        return [seq[0], seq[mid_idx], seq[-1]]

    def _tile(img: np.ndarray, label: str) -> np.ndarray:
        rs = cv2.resize(img, (tile_w, tile_h), interpolation=cv2.INTER_AREA)
        bar = np.full((26, tile_w, 3), 24, dtype=np.uint8)
        cv2.putText(bar, label, (8, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (240, 240, 240), 1, cv2.LINE_AA)
        return np.vstack([bar, rs])

    r0, rm, re_ = _pick3(real_frames)
    s0, sm, se = _pick3(sim_main_frames)
    row_top = np.hstack([_tile(r0, "REAL t=0"), _tile(rm, "REAL mid"), _tile(re_, "REAL end")])
    row_bot = np.hstack([_tile(s0, "SIM t=0"), _tile(sm, "SIM mid"), _tile(se, "SIM end")])
    return np.vstack([row_top, row_bot])


def _close_fd_safely(fd: int | None) -> None:
    _vlm_tx.close_fd_safely(fd)


def _is_single_owner_upg(st: os.stat_result) -> bool:
    """Return True iff st_uid == st_gid and no other passwd/group account belongs to st_gid (Linux UPG)."""
    return _vlm_tx.is_single_owner_upg(st)


def _open_verified_parent_dirfd(target: Path, *, require_private_parent: bool = True) -> tuple[int, str]:
    """Walk raw path components via O_DIRECTORY|O_NOFOLLOW dirfds and return (pinned_parent_fd, leaf_name)."""
    return _vlm_tx.open_verified_parent_dirfd(target, require_private_parent=require_private_parent)


def _verify_trusted_ancestors(target: Path, *, require_private_parent: bool = True) -> None:
    """Verify full ancestor chain via race-free dirfd O_NOFOLLOW traversal."""
    _vlm_tx.verify_trusted_ancestors(target, require_private_parent=require_private_parent)


def _read_fd_with_deadline(fd: int, max_bytes: int, deadline: float) -> bytes:
    """Read bounded bytes from an FD respecting an overall monotonic deadline."""
    chunks: list[bytes] = []
    total = 0
    while total <= max_bytes:
        rem = deadline - time.monotonic()
        if rem <= 0:
            raise TimeoutError("vlm_token_fd_read_timeout")
        rlist, _, _ = select.select([fd], [], [], rem)
        if not rlist:
            raise TimeoutError("vlm_token_fd_read_timeout")
        chunk = os.read(fd, max_bytes + 1 - total)
        if not chunk:
            break
        chunks.append(chunk)
        total += len(chunk)
        if total > max_bytes:
            raise PermissionError("vlm_token_too_large")
    return b"".join(chunks)


def _read_unix_token(vlm_token_fd: int | None, vlm_token_file: Path | None, deadline: float) -> bytes:
    if vlm_token_fd is not None:
        if isinstance(vlm_token_fd, bool) or not isinstance(vlm_token_fd, int) or vlm_token_fd < 0:
            raise PermissionError("vlm_token_fd_invalid")
        try:
            raw = _read_fd_with_deadline(vlm_token_fd, MAX_TOKEN_BYTES, deadline)
        finally:
            _close_fd_safely(vlm_token_fd)
        token = raw.strip()
    elif vlm_token_file is not None:
        token = _vlm_tx.read_verified_token_file(vlm_token_file, max_bytes=MAX_TOKEN_BYTES)
    else:
        raise PermissionError("vlm_token_missing")

    if len(token) < 24 or b"\r" in token or b"\n" in token:
        raise PermissionError("vlm_token_invalid")
    return token


def _find_top_level_json_spans(text: str) -> tuple[list[tuple[int, int]], bool]:
    """Locate balanced top-level {...} spans and detect any top-level JSON array brackets '[' or ']' outside objects."""
    spans: list[tuple[int, int]] = []
    depth = 0
    in_str = False
    esc = False
    start = -1
    saw_outer_bracket = False
    for i, ch in enumerate(text):
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch == "{":
            if depth == 0:
                start = i
            depth += 1
        elif ch == "}":
            if depth <= 0:
                raise ValueError("vlm_response_unbalanced_braces")
            depth -= 1
            if depth == 0 and start >= 0:
                spans.append((start, i + 1))
                start = -1
        elif depth == 0 and ch in ("[", "]"):
            saw_outer_bracket = True
    if in_str or depth != 0:
        raise ValueError("vlm_response_unterminated_json")
    return spans, saw_outer_bracket


def _parse_single_vlm_json_object(text: str) -> dict[str, Any]:
    """Strictly parse ONE unambiguous JSON object (rejects arrays, duplicate keys, NaN, and malformed outer JSON)."""
    if not isinstance(text, str) or not text.strip():
        raise ValueError("vlm_response_empty")
    stripped = text.strip()

    def _loads_strict(s: str) -> dict[str, Any]:
        obj = json.loads(
            s,
            parse_constant=_reject_nonfinite_json_constant,
            object_pairs_hook=_reject_duplicate_json_keys,
        )
        if not isinstance(obj, dict):
            raise ValueError("vlm_response_not_json_object")
        return obj

    if "```" in stripped:
        blocks = list(_FENCE_BLOCK_RE.finditer(stripped))
        if len(blocks) != 1:
            raise ValueError("vlm_response_multiple_or_malformed_fences")
        outside = stripped[: blocks[0].start()] + stripped[blocks[0].end() :]
        if any(ch in outside for ch in ("{", "}", "[", "]")):
            raise ValueError("vlm_response_extra_json_delimiters_outside_fence")
        return _loads_strict(blocks[0].group(1).strip())

    if stripped.startswith("{") or stripped.startswith("["):
        return _loads_strict(stripped)

    spans, saw_outer_bracket = _find_top_level_json_spans(stripped)
    if saw_outer_bracket:
        raise ValueError("vlm_response_outer_array_rejected")
    if len(spans) != 1:
        raise ValueError(f"vlm_response_ambiguous_object_count:{len(spans)}")
    s0, s1 = spans[0]
    return _loads_strict(stripped[s0:s1])


def _parse_and_validate_vlm_payload(
    raw_obj: Any,
    thresholds: Mapping[str, float] = DEFAULT_THRESHOLDS,
    require_action_fidelity: bool = False,
) -> dict[str, Any]:
    """Fail-closed parser for 4-dimension + mid-frame action_fidelity VLM semantic verdict JSON."""
    if not isinstance(raw_obj, Mapping):
        return {
            "executed": True,
            "pass": False,
            "error": "vlm_payload_not_dict",
            "fail_reasons": ["vlm_payload_not_dict"],
            "scores": {},
            "action_fidelity": {},
            "overall_pass_raw": None,
            "failure_modes": ["vlm_malformed_payload"],
            "rationale": "",
        }

    scores: dict[str, float] = {}
    fail_reasons: list[str] = []
    min_map = {
        "action_alignment": thresholds["vlm_min_action_alignment"],
        "terminal_state_alignment": thresholds["vlm_min_terminal_state_alignment"],
        "camera_unobstructed": thresholds["vlm_min_camera_unobstructed"],
        "physical_visual_realism": thresholds["vlm_min_physical_visual_realism"],
    }
    for key in VLM_RUBRIC_KEYS:
        val = _finite_float(raw_obj.get(key))
        if val is None or not (0.0 <= val <= 1.0):
            fail_reasons.append(f"vlm_invalid_score:{key}")
        else:
            scores[key] = round(val, 4)
            if val < min_map[key]:
                fail_reasons.append(f"vlm_low_score:{key}={val:.2f}<{min_map[key]:.2f}")

    overall_raw = _strict_bool(raw_obj.get("overall_pass"))
    if overall_raw is None:
        fail_reasons.append("vlm_missing_or_non_bool_overall_pass")
    elif overall_raw is not True:
        fail_reasons.append("vlm_overall_pass_false")

    failure_modes: list[str] = []
    if "failure_modes" not in raw_obj:
        fail_reasons.append("vlm_missing_failure_modes")
    else:
        fm_raw = raw_obj["failure_modes"]
        if not isinstance(fm_raw, list) or any(not isinstance(x, str) or not x.strip() for x in fm_raw):
            fail_reasons.append("vlm_malformed_failure_modes")
        else:
            failure_modes = [x.strip()[:80] for x in fm_raw]
    if overall_raw is True and len(failure_modes) > 0:
        fail_reasons.append("vlm_contradictory_pass_with_failure_modes")

    rationale = ""
    if "rationale" not in raw_obj:
        fail_reasons.append("vlm_missing_rationale")
    elif not isinstance(raw_obj["rationale"], str):
        fail_reasons.append("vlm_malformed_rationale")
    else:
        rationale = raw_obj["rationale"][:500]

    action_fidelity: dict[str, bool] = {}
    if "action_fidelity" in raw_obj and raw_obj["action_fidelity"] is not None:
        af_raw = raw_obj["action_fidelity"]
        if not isinstance(af_raw, Mapping):
            fail_reasons.append("vlm_malformed_action_fidelity")
        else:
            for af_key in VLM_ACTION_FIDELITY_KEYS:
                af_val = _strict_bool(af_raw.get(af_key))
                if af_val is None:
                    fail_reasons.append(f"vlm_invalid_action_fidelity:{af_key}")
                else:
                    action_fidelity[af_key] = af_val
                    if af_val is False:
                        fail_reasons.append(f"vlm_action_fidelity_mismatch:{af_key}")
    elif require_action_fidelity:
        fail_reasons.append("vlm_missing_action_fidelity")

    return {
        "executed": True,
        "pass": len(fail_reasons) == 0,
        "error": None,
        "fail_reasons": fail_reasons,
        "scores": scores,
        "action_fidelity": action_fidelity,
        "overall_pass_raw": overall_raw,
        "failure_modes": failure_modes,
        "rationale": rationale,
    }


class _DeadlineSocket:
    """Refcounted socket wrapper enforcing an absolute monotonic wall-clock deadline on EVERY syscall."""

    def __init__(self, raw_sock: socket.socket, deadline: float) -> None:
        self._sock = raw_sock
        self._deadline = deadline
        self._io_refs = 0
        self._closed = False

    def _arm(self) -> None:
        rem = self._deadline - time.monotonic()
        if rem <= 0:
            raise TimeoutError("vlm_overall_deadline_exceeded")
        self._sock.settimeout(rem)

    def _check_post(self) -> None:
        if time.monotonic() > self._deadline:
            raise TimeoutError("vlm_overall_deadline_exceeded")

    def _decref(self) -> None:
        if self._io_refs > 0:
            self._io_refs -= 1
        if self._closed and self._io_refs <= 0:
            self._sock.close()

    def close(self) -> None:
        self._closed = True
        if self._io_refs <= 0:
            self._sock.close()

    def recv(self, bufsize: int, flags: int = 0) -> bytes:
        self._arm()
        data = self._sock.recv(bufsize, flags)
        self._check_post()
        return data

    def recv_into(self, buffer: Any, nbytes: int = 0, flags: int = 0) -> int:
        self._arm()
        n = self._sock.recv_into(buffer, nbytes, flags)
        self._check_post()
        return n

    def send(self, data: Any, flags: int = 0) -> int:
        self._arm()
        n = self._sock.send(data, flags)
        self._check_post()
        return n

    def sendall(self, data: Any, flags: int = 0) -> None:
        view = memoryview(data).cast("B")
        sent = 0
        total = len(view)
        while sent < total:
            self._arm()
            n = self._sock.send(view[sent:], flags)
            if n <= 0:
                raise OSError("socket_send_failed")
            sent += n
            self._check_post()

    def makefile(self, mode: str = "r", buffering: int = -1, *args: Any, **kwargs: Any) -> Any:
        import io as _io

        dsock = self
        dsock._io_refs += 1

        class _DeadlineRawIO(_io.RawIOBase):
            def __init__(self_io) -> None:
                self_io._released = False

            def readable(self_io) -> bool:
                return "r" in mode

            def writable(self_io) -> bool:
                return "w" in mode

            def readinto(self_io, b: Any) -> int:
                return dsock.recv_into(b)

            def write(self_io, b: Any) -> int:
                return dsock.send(b)

            def close(self_io) -> None:
                if not self_io._released:
                    self_io._released = True
                    dsock._decref()
                super().close()

        raw = _DeadlineRawIO()
        if buffering == 0:
            return raw
        buf_sz = buffering if buffering > 0 else _io.DEFAULT_BUFFER_SIZE
        if "b" in mode:
            if "r" in mode and "w" in mode:
                return _io.BufferedRWPair(raw, raw, buf_sz)
            if "r" in mode:
                return _io.BufferedReader(raw, buf_sz)
            return _io.BufferedWriter(raw, buf_sz)
        return _io.TextIOWrapper(_io.BufferedReader(raw, buf_sz), *args, **kwargs)

    def settimeout(self, value: float | None) -> None:
        rem = max(0.001, self._deadline - time.monotonic())
        self._sock.settimeout(min(rem, value) if value is not None else rem)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._sock, name)


def _read_http_body_bounded(resp: Any, max_bytes: int, deadline: float) -> bytes:
    """Read bounded HTTP body under absolute monotonic wall-clock deadline and verify framing completeness."""
    declared_cl: int | None = None
    headers = getattr(resp, "headers", None)
    if headers is not None and hasattr(headers, "get_all"):
        cl_vals = [str(v).strip() for v in (headers.get_all("Content-Length") or [])]
        te_vals = [str(v).strip() for v in (headers.get_all("Transfer-Encoding") or []) if str(v).strip()]
        if cl_vals and te_vals:
            raise ValueError("vlm_ambiguous_http_framing_te_and_cl")
        if cl_vals:
            if len(cl_vals) != 1 or not cl_vals[0].isascii() or not cl_vals[0].isdigit():
                raise ValueError("vlm_invalid_content_length_header")
            declared_cl = int(cl_vals[0])
            if declared_cl > max_bytes:
                raise ValueError("vlm_response_too_large")

    chunks: list[bytes] = []
    total = 0
    read_fn = getattr(resp, "read1", resp.read)
    while True:
        rem = deadline - time.monotonic()
        if rem <= 0:
            raise TimeoutError("vlm_http_read_deadline_exceeded")
        chunk = read_fn(min(16384, max_bytes + 1 - total))
        if time.monotonic() > deadline:
            raise TimeoutError("vlm_http_read_deadline_exceeded")
        if not chunk:
            break
        chunks.append(chunk)
        total += len(chunk)
        if total > max_bytes:
            raise ValueError("vlm_response_too_large")

    if declared_cl is not None and total != declared_cl:
        raise ValueError(f"vlm_truncated_http_body:{total}!={declared_cl}")
    for obj in (resp, getattr(resp, "fp", None)):
        if obj is None:
            continue
        rem_len = getattr(obj, "length", None)
        if isinstance(rem_len, int) and not isinstance(rem_len, bool) and rem_len > 0:
            raise ValueError(f"vlm_truncated_http_body_remaining:{rem_len}")
        if getattr(obj, "chunked", False):
            ch_left = getattr(obj, "chunk_left", None)
            if isinstance(ch_left, int) and ch_left > 0:
                raise ValueError(f"vlm_truncated_chunked_body:{ch_left}")
    return b"".join(chunks)


def _parse_vlm_response_envelope(raw: bytes) -> str:
    """Strictly parse OpenAI-style VLM response envelope rejecting duplicate keys, non-finite numbers, and ambiguity."""
    info = json.loads(
        raw.decode("utf-8"),
        parse_constant=_reject_nonfinite_json_constant,
        object_pairs_hook=_reject_duplicate_json_keys,
    )
    if not isinstance(info, dict):
        raise ValueError("vlm_envelope_not_json_object")
    choices = info.get("choices")
    if not isinstance(choices, list) or len(choices) != 1 or not isinstance(choices[0], dict):
        raise ValueError("vlm_envelope_invalid_choices")
    msg = choices[0].get("message")
    if not isinstance(msg, dict):
        raise ValueError("vlm_envelope_invalid_message")
    content = msg.get("content")
    if not isinstance(content, str) or not content.strip():
        raise ValueError("vlm_envelope_missing_content")
    return content


def _is_truncated_thinking_envelope(raw: bytes) -> bool:
    """Return True iff raw is a valid strict single-choice envelope whose content was truncated empty by thinking budget."""
    try:
        info = json.loads(
            raw.decode("utf-8"),
            parse_constant=_reject_nonfinite_json_constant,
            object_pairs_hook=_reject_duplicate_json_keys,
        )
        ex = _vlm_tx.extract_vlm_chat_content(info, strict_single_choice=True)
        return bool(ex["needs_retry"])
    except Exception:
        return False


def _resolve_addrs_with_deadline(
    host: str,
    port: int | None,
    deadline: float,
    *,
    require_loopback: bool = False,
) -> list[tuple[int, int, int, str, tuple[Any, ...]]]:
    """Run getaddrinfo under an absolute monotonic wall-clock deadline (daemon thread prevents hung DNS)."""
    rem = deadline - time.monotonic()
    if rem <= 0:
        raise TimeoutError("vlm_dns_deadline_exceeded")
    holder: dict[str, Any] = {}
    done = threading.Event()

    def _worker() -> None:
        try:
            holder["infos"] = socket.getaddrinfo(host, port, 0, socket.SOCK_STREAM)
        except BaseException as exc:  # noqa: BLE001
            holder["exc"] = exc
        finally:
            done.set()

    th = threading.Thread(target=_worker, daemon=True)
    th.start()
    if not done.wait(timeout=max(0.001, rem)):
        raise TimeoutError("vlm_dns_deadline_exceeded")
    if time.monotonic() > deadline:
        raise TimeoutError("vlm_dns_deadline_exceeded")
    if "exc" in holder:
        raise holder["exc"]
    infos = holder.get("infos") or []
    if not infos:
        raise ValueError("vlm_host_unresolvable")
    if require_loopback:
        for info in infos:
            addr = info[4][0]
            if not ipaddress.ip_address(addr).is_loopback:
                raise ValueError(f"vlm_non_loopback_resolution:{addr}")
    return list(infos)


def _connect_with_deadline(
    host: str,
    port: int,
    deadline: float,
    source_address: tuple[str, int] | None = None,
    *,
    require_loopback: bool = False,
) -> socket.socket:
    """Resolve host and try candidate addresses recalculating remaining monotonic deadline before EVERY connect()."""
    infos = _resolve_addrs_with_deadline(host, port, deadline, require_loopback=require_loopback)
    last_exc: Exception | None = None
    for af, socktype, proto, _canon, sa in infos:
        rem = deadline - time.monotonic()
        if rem <= 0:
            raise TimeoutError("vlm_connect_deadline_exceeded")
        s: socket.socket | None = None
        try:
            s = socket.socket(af, socktype, proto)
            s.settimeout(rem)
            if source_address is not None:
                s.bind(source_address)
            s.connect(sa)
            if time.monotonic() > deadline:
                s.close()
                raise TimeoutError("vlm_connect_deadline_exceeded")
            return s
        except TimeoutError:
            if s is not None:
                try:
                    s.close()
                except OSError:
                    pass
            if time.monotonic() >= deadline:
                raise TimeoutError("vlm_connect_deadline_exceeded") from None
            last_exc = TimeoutError("vlm_connect_deadline_exceeded")
        except OSError as exc:
            if s is not None:
                try:
                    s.close()
                except OSError:
                    pass
            last_exc = exc
            if time.monotonic() >= deadline:
                raise TimeoutError("vlm_connect_deadline_exceeded") from exc
    if last_exc is not None:
        raise last_exc
    raise OSError("vlm_connect_failed_no_addresses")


def _verify_loopback_resolution(host: str, deadline: float | None = None) -> None:
    dl = deadline if deadline is not None else (time.monotonic() + 5.0)
    _resolve_addrs_with_deadline(host, None, dl, require_loopback=True)


def query_vlm_semantic_judge(
    grid_bgr: np.ndarray,
    action_context: str = "",
    *,
    vlm_socket: Path | None = None,
    vlm_token_fd: int | None = None,
    vlm_token_file: Path | None = None,
    use_deepseek: bool = False,
    vlm_api_url: str | None = None,
    vlm_api_key_env: str = "DEEPSEEK_API_KEY",
    vlm_model: str | None = None,
    timeout_s: float = _vlm_tx.DEFAULT_VLM_THINKING_TIMEOUT_S,
    thresholds: Mapping[str, float] = DEFAULT_THRESHOLDS,
    vlm_caller: Callable[[bytes, str], dict[str, Any]] | None = None,
    action_plan_summary: Mapping[str, Any] | None = None,
    require_action_fidelity: bool = False,
    thinking_mode: str = "enabled",
) -> dict[str, Any]:
    """Query independent VLM judge over Unix socket, HTTPS/localhost API, or injected test caller (fail-closed)."""
    try:
        thresholds = _validate_thresholds(thresholds)
    except Exception:
        _close_fd_safely(vlm_token_fd)
        raise

    fd_box: list[int | None] = [vlm_token_fd]
    try:
        return _query_vlm_semantic_judge_inner(
            grid_bgr=grid_bgr,
            action_context=action_context,
            vlm_socket=vlm_socket,
            fd_box=fd_box,
            vlm_token_file=vlm_token_file,
            use_deepseek=use_deepseek,
            vlm_api_url=vlm_api_url,
            vlm_api_key_env=vlm_api_key_env,
            vlm_model=vlm_model,
            timeout_s=timeout_s,
            thresholds=thresholds,
            vlm_caller=vlm_caller,
            action_plan_summary=action_plan_summary,
            require_action_fidelity=require_action_fidelity,
            thinking_mode=thinking_mode,
        )
    finally:
        if fd_box[0] is not None:
            _close_fd_safely(fd_box[0])
            fd_box[0] = None


def _query_vlm_semantic_judge_inner(
    *,
    grid_bgr: np.ndarray,
    action_context: str,
    vlm_socket: Path | None,
    fd_box: list[int | None],
    vlm_token_file: Path | None,
    use_deepseek: bool,
    vlm_api_url: str | None,
    vlm_api_key_env: str,
    vlm_model: str | None,
    timeout_s: float,
    thresholds: Mapping[str, float],
    vlm_caller: Callable[[bytes, str], dict[str, Any]] | None,
    action_plan_summary: Mapping[str, Any] | None = None,
    require_action_fidelity: bool = False,
    thinking_mode: str = "enabled",
) -> dict[str, Any]:
    timeout_val = _finite_float(timeout_s)
    if timeout_val is None or timeout_val <= 0.0:
        return {
            "executed": False,
            "pass": False,
            "transport": "invalid_config",
            "error": "invalid_vlm_timeout",
            "fail_reasons": ["invalid_vlm_timeout"],
            "scores": {},
            "failure_modes": [],
            "rationale": "",
        }
    deadline = time.monotonic() + timeout_val

    try:
        if not isinstance(grid_bgr, np.ndarray) or grid_bgr.size == 0 or grid_bgr.ndim not in (2, 3):
            raise ValueError("invalid_grid_image_array")
        ok_enc, jpg_buf = cv2.imencode(".jpg", grid_bgr, [cv2.IMWRITE_JPEG_QUALITY, 88])
        if not ok_enc:
            raise ValueError("imencode_returned_false")
        jpg_bytes = jpg_buf.tobytes()
    except Exception as exc:
        return {
            "executed": False,
            "pass": False,
            "transport": "encode_failed",
            "error": f"grid_jpeg_encode_failed:{type(exc).__name__}",
            "fail_reasons": ["vlm_grid_encode_failed"],
            "scores": {},
            "failure_modes": [],
            "rationale": "",
        }

    prompt = VLM_JUDGE_PROMPT
    ctx_clean = str(action_context).strip() if isinstance(action_context, str) else ""
    if ctx_clean:
        prompt += (
            f"\nUpstream task text (for context only; trust REAL frames if text disagrees): "
            f"{ctx_clean[:240]}"
        )
    req_action_fidelity = bool(require_action_fidelity)
    if isinstance(action_plan_summary, Mapping) and action_plan_summary.get("motion_detected") is True:
        plan_steps = action_plan_summary.get("steps")
        if isinstance(plan_steps, list) and len(plan_steps) > 0:
            req_action_fidelity = True
            step_descs = []
            for st in plan_steps[:3]:
                if isinstance(st, Mapping):
                    step_descs.append(
                        f"step{st.get('step_index')}:prim={st.get('action_primitive')},"
                        f"arm={st.get('arm_side')},grasp={st.get('grasp_style')},"
                        f"peak_lift={st.get('peak_lift_height_m')}m@t={st.get('t_lift_peak_norm')}"
                    )
            prompt += (
                "\nExpected mid-frame motion plan (v3.0, verify strictly against REAL mid vs SIM mid; "
                "you MUST include action_fidelity booleans): "
                f"coord={action_plan_summary.get('coordination_mode')}, "
                f"primary_arm={action_plan_summary.get('primary_arm_side')}, "
                + " ; ".join(step_descs)
            )

    if vlm_caller is not None:
        if fd_box[0] is not None:
            _close_fd_safely(fd_box[0])
            fd_box[0] = None
        try:
            raw_obj = vlm_caller(jpg_bytes, prompt)
            if isinstance(raw_obj, str):
                raw_obj = _parse_single_vlm_json_object(raw_obj)
            parsed = _parse_and_validate_vlm_payload(
                raw_obj, thresholds=thresholds, require_action_fidelity=req_action_fidelity
            )
            parsed["transport"] = "injected_caller"
            return parsed
        except Exception as exc:
            return {
                "executed": False,
                "pass": False,
                "transport": "injected_caller",
                "error": f"vlm_caller_error:{type(exc).__name__}",
                "fail_reasons": [f"vlm_caller_error:{type(exc).__name__}"],
                "scores": {},
                "failure_modes": [],
                "rationale": "",
            }

    b64 = base64.b64encode(jpg_bytes).decode("ascii")
    model_name = vlm_model or os.environ.get("SEMANTIC_VERIFIER_VLM_MODEL", _vlm_tx.DEFAULT_VLM_MODEL)
    payload = _vlm_tx.build_vlm_chat_payload(
        model_name,
        [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
                ],
            }
        ],
        temperature=0,
        max_tokens=_vlm_tx.DEFAULT_VLM_MAX_TOKENS,
        thinking_mode=thinking_mode,
    )
    body = json.dumps(payload, separators=(",", ":")).encode("utf-8")

    # Path 1: Local Unix-domain relay socket (shared common.vlm_transport dirfd-pinned /proc/self/fd + SO_PEERCRED)
    if vlm_socket is not None:
        sock_parent_fd: int | None = None
        try:
            sock_parent_fd, connect_target = _vlm_tx.open_verified_unix_socket_endpoint(
                vlm_socket, non_socket_exc=PermissionError
            )

            tok_file = vlm_token_file
            if fd_box[0] is None and tok_file is None:
                default_tok = Path.home() / ".dsh_fwd_18597_token"
                if default_tok.exists():
                    tok_file = default_tok
            owned_tok_fd = fd_box[0]
            fd_box[0] = None
            token = _read_unix_token(owned_tok_fd, tok_file, deadline=deadline)

            expected_uid = os.geteuid()

            class _UnixHTTP(http.client.HTTPConnection):
                def connect(self_inner) -> None:
                    rem = deadline - time.monotonic()
                    if rem <= 0:
                        raise TimeoutError("vlm_unix_connect_deadline_exceeded")
                    s = _vlm_tx.connect_pinned_unix_socket(
                        connect_target,
                        expected_uid=expected_uid,
                        timeout=rem,
                    )
                    self_inner.sock = _DeadlineSocket(s, deadline)  # type: ignore[assignment]

            def _send_unix_once(req_body: bytes) -> tuple[int, bytes]:
                rem_req = deadline - time.monotonic()
                if rem_req <= 0:
                    raise TimeoutError("vlm_unix_deadline_exceeded")
                conn = _UnixHTTP("localhost", timeout=rem_req)
                try:
                    conn.request(
                        "POST",
                        "/chat/completions",
                        body=req_body,
                        headers={"Authorization": b"Bearer " + token, "Content-Type": "application/json"},
                    )
                    rem_hdr = deadline - time.monotonic()
                    if rem_hdr <= 0:
                        raise TimeoutError("vlm_unix_header_deadline_exceeded")
                    if conn.sock is not None:
                        conn.sock.settimeout(rem_hdr)
                    resp = conn.getresponse()
                    st_code = int(resp.status)
                    raw_bytes = _read_http_body_bounded(resp, MAX_VLM_RESPONSE_BYTES, deadline=deadline)
                    return st_code, raw_bytes
                finally:
                    conn.close()

            try:
                status, raw = _send_unix_once(body)
                if status == 200 and _is_truncated_thinking_envelope(raw) and (deadline - time.monotonic()) > 0.0:
                    retry_payload = _vlm_tx.build_thinking_retry_payload(payload)
                    retry_body = json.dumps(retry_payload, separators=(",", ":")).encode("utf-8")
                    status, raw = _send_unix_once(retry_body)
            finally:
                del token

            if status != 200:
                return {
                    "executed": False,
                    "pass": False,
                    "transport": "unix_socket",
                    "error": f"vlm_unix_http_{status}",
                    "fail_reasons": [f"vlm_unix_http_{status}"],
                    "scores": {},
                    "failure_modes": [],
                    "rationale": "",
                }
            text = _parse_vlm_response_envelope(raw)
            parsed = _parse_and_validate_vlm_payload(
                _parse_single_vlm_json_object(text),
                thresholds=thresholds,
                require_action_fidelity=req_action_fidelity,
            )
            parsed["transport"] = "unix_socket"
            parsed["model"] = model_name
            return parsed
        except Exception as exc:
            if fd_box[0] is not None:
                _close_fd_safely(fd_box[0])
                fd_box[0] = None
            return {
                "executed": False,
                "pass": False,
                "transport": "unix_socket",
                "error": f"vlm_unix_error:{type(exc).__name__}",
                "fail_reasons": [f"vlm_unix_error:{type(exc).__name__}"],
                "scores": {},
                "failure_modes": [],
                "rationale": "",
            }
        finally:
            if sock_parent_fd is not None:
                _close_fd_safely(sock_parent_fd)

    # Path 2: DeepSeek / OpenAI-compatible HTTPS or localhost HTTP endpoint (no redirects, no userinfo, no loopback proxy)
    if fd_box[0] is not None:
        _close_fd_safely(fd_box[0])
        fd_box[0] = None
    if use_deepseek:
        api_key = os.environ.get(vlm_api_key_env, "").strip()
        base_url = (vlm_api_url or os.environ.get("DEEPSEEK_BASE_URL", "")).strip()
        if not api_key or not base_url:
            return {
                "executed": False,
                "pass": False,
                "transport": "deepseek_http",
                "error": "vlm_deepseek_credentials_or_url_missing",
                "fail_reasons": ["vlm_deepseek_credentials_or_url_missing"],
                "scores": {},
                "failure_modes": [],
                "rationale": "",
            }
        try:
            url = base_url.rstrip("/")
            if not url.endswith("/chat/completions"):
                url += "/chat/completions"
            parsed_url = urllib.parse.urlparse(url)
            if parsed_url.username is not None or parsed_url.password is not None or "@" in (parsed_url.netloc or ""):
                raise ValueError("vlm_url_userinfo_rejected")
            host = (parsed_url.hostname or "").lower()
            is_https = parsed_url.scheme == "https" and bool(host)
            is_local_http = parsed_url.scheme == "http" and host in ("localhost", "127.0.0.1", "::1")
            if not (is_https or is_local_http):
                raise ValueError("vlm_url_non_tls_rejected")
            if is_local_http:
                _verify_loopback_resolution(host, deadline=deadline)

            class _NoRedirect(urllib.request.HTTPRedirectHandler):
                def redirect_request(self, req_in, fp, code, msg, headers, newurl):  # type: ignore[override]
                    raise RuntimeError(f"redirect_blocked_{code}")

            class _DeadlineHTTPConn(http.client.HTTPConnection):
                def connect(self_inner) -> None:
                    raw_sock = _connect_with_deadline(
                        self_inner.host,
                        int(self_inner.port),
                        deadline,
                        self_inner.source_address,
                        require_loopback=is_local_http,
                    )
                    try:
                        self_inner.sock = _DeadlineSocket(raw_sock, deadline)  # type: ignore[assignment]
                        if self_inner._tunnel_host:
                            self_inner._tunnel()
                    except Exception:
                        try:
                            raw_sock.close()
                        except OSError:
                            pass
                        self_inner.sock = None
                        raise

            class _DeadlineHTTPSConn(http.client.HTTPSConnection):
                def connect(self_inner) -> None:
                    raw_sock = _connect_with_deadline(
                        self_inner.host,
                        int(self_inner.port),
                        deadline,
                        self_inner.source_address,
                        require_loopback=False,
                    )
                    try:
                        if self_inner._tunnel_host:
                            # Enforce overall monotonic deadline DURING proxy CONNECT tunnel negotiation!
                            self_inner.sock = _DeadlineSocket(raw_sock, deadline)  # type: ignore[assignment]
                            self_inner._tunnel()
                            server_hostname = self_inner._tunnel_host
                        else:
                            server_hostname = self_inner.host
                        rem_tls = deadline - time.monotonic()
                        if rem_tls <= 0:
                            raise TimeoutError("vlm_https_tls_deadline_exceeded")
                        raw_sock.settimeout(rem_tls)
                        tls_sock = self_inner._context.wrap_socket(raw_sock, server_hostname=server_hostname)
                        if time.monotonic() > deadline:
                            tls_sock.close()
                            raise TimeoutError("vlm_https_tls_deadline_exceeded")
                        self_inner.sock = _DeadlineSocket(tls_sock, deadline)  # type: ignore[assignment]
                    except Exception:
                        try:
                            raw_sock.close()
                        except OSError:
                            pass
                        self_inner.sock = None
                        raise

            class _DeadlineHTTPHandler(urllib.request.HTTPHandler):
                def http_open(self_inner, req_in: Any) -> Any:
                    return self_inner.do_open(_DeadlineHTTPConn, req_in)

            class _DeadlineHTTPSHandler(urllib.request.HTTPSHandler):
                def https_open(self_inner, req_in: Any) -> Any:
                    return self_inner.do_open(_DeadlineHTTPSConn, req_in, context=self_inner._context)

            handlers: list[Any] = [_NoRedirect(), _DeadlineHTTPHandler(), _DeadlineHTTPSHandler()]
            if is_local_http:
                handlers.append(urllib.request.ProxyHandler({}))
            opener = urllib.request.build_opener(*handlers)

            def _send_http_once(req_body: bytes) -> bytes:
                req = urllib.request.Request(
                    url,
                    data=req_body,
                    headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
                    method="POST",
                )
                rem = deadline - time.monotonic()
                if rem <= 0:
                    raise TimeoutError("vlm_http_deadline_exceeded")
                with opener.open(req, timeout=rem) as resp:
                    return _read_http_body_bounded(resp, MAX_VLM_RESPONSE_BYTES, deadline=deadline)

            raw = _send_http_once(body)
            if _is_truncated_thinking_envelope(raw) and (deadline - time.monotonic()) > 0.0:
                retry_payload = _vlm_tx.build_thinking_retry_payload(payload)
                retry_body = json.dumps(retry_payload, separators=(",", ":")).encode("utf-8")
                raw = _send_http_once(retry_body)
            text = _parse_vlm_response_envelope(raw)
            parsed = _parse_and_validate_vlm_payload(
                _parse_single_vlm_json_object(text),
                thresholds=thresholds,
                require_action_fidelity=req_action_fidelity,
            )
            parsed["transport"] = "deepseek_http"
            parsed["model"] = model_name
            return parsed
        except Exception as exc:
            err_name = (
                "TimeoutError"
                if (isinstance(exc, urllib.error.URLError) and isinstance(exc.reason, TimeoutError))
                else type(exc).__name__
            )
            return {
                "executed": False,
                "pass": False,
                "transport": "deepseek_http",
                "error": f"vlm_http_error:{err_name}",
                "fail_reasons": [f"vlm_http_error:{err_name}"],
                "scores": {},
                "failure_modes": [],
                "rationale": "",
            }

    return {
        "executed": False,
        "pass": False,
        "transport": "none",
        "error": "vlm_transport_not_configured",
        "fail_reasons": ["vlm_transport_not_configured"],
        "scores": {},
        "failure_modes": [],
        "rationale": "",
    }


def _collect_protected_paths(
    real_mp4: Path,
    sim_main_mp4: Path,
    sim_action_mp4: Path,
    verify_report_path: Path,
    vision_spec_path: Path,
    artifact_manifest_path: Path | None = None,
    action_plan_path: Path | None = None,
    vlm_socket: Path | None = None,
    vlm_token_file: Path | None = None,
) -> list[Path]:
    paths: list[Path] = [real_mp4, sim_main_mp4, sim_action_mp4, verify_report_path, vision_spec_path]
    if artifact_manifest_path is not None:
        paths.append(artifact_manifest_path)
    if action_plan_path is not None:
        paths.append(action_plan_path)
    # Always protect the known default relay credential path, even in --no-vlm mode
    paths.append(Path.home() / ".dsh_fwd_18597_token")
    if vlm_socket is not None:
        paths.append(vlm_socket)
    if vlm_token_file is not None:
        paths.append(vlm_token_file)
    return paths


def _default_protected_paths() -> list[Path]:
    return [Path.home() / ".dsh_fwd_18597_token"]


def _check_safe_output_path(out_path: Path, protected_paths: list[Path], label: str) -> None:
    """Reject output paths that are symlinks or collide (by path or inode) with any read-only input, socket, or credential."""
    if out_path.is_symlink():
        raise ValueError(f"{label}_cannot_be_symlink:{out_path}")
    if out_path.name in ("", ".", ".."):
        raise ValueError(f"{label}_invalid_filename:{out_path}")
    out_resolved = out_path.resolve(strict=False)
    out_leaf_resolved = out_path.parent.resolve(strict=False) / out_path.name
    out_stat = out_path.lstat() if out_path.exists() else None
    all_protected = list(protected_paths) + _default_protected_paths()
    for prot in all_protected:
        prot_resolved = prot.resolve(strict=False)
        prot_leaf_resolved = prot.parent.resolve(strict=False) / prot.name
        if out_resolved in (prot_resolved, prot_leaf_resolved) or out_leaf_resolved in (prot_resolved, prot_leaf_resolved):
            raise ValueError(f"{label}_collides_with_protected_path:{out_path}")
        if out_stat is not None:
            for st_fn in (prot.stat, prot.lstat):
                try:
                    p_stat = st_fn()
                    if (out_stat.st_dev, out_stat.st_ino) == (p_stat.st_dev, p_stat.st_ino):
                        raise ValueError(f"{label}_hardlink_collides_with_protected_path:{out_path}")
                except OSError:
                    pass


def _open_dir_nofollow_mkdir(resolved_dir: Path) -> int:
    """Open canonical absolute directory component-by-component with O_NOFOLLOW, safely creating missing leaf dirs."""
    if not resolved_dir.is_absolute():
        raise ValueError(f"expected_absolute_dir:{resolved_dir}")
    cur_fd = os.open("/", os.O_RDONLY | os.O_DIRECTORY)
    try:
        for part in resolved_dir.parts[1:]:
            if part in ("", ".", ".."):
                raise ValueError(f"invalid_dir_component:{resolved_dir}")
            try:
                nxt_fd = os.open(part, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=cur_fd)
            except FileNotFoundError:
                try:
                    os.mkdir(part, 0o755, dir_fd=cur_fd)
                except FileExistsError:
                    pass
                nxt_fd = os.open(part, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=cur_fd)
            os.close(cur_fd)
            cur_fd = nxt_fd
        return cur_fd
    except Exception:
        os.close(cur_fd)
        raise


def _verify_dirfd_entry_safe(dir_fd: int, fname: str, protected_paths: list[Path], label: str) -> None:
    """Re-verify inside an already-pinned dir_fd that (dir_fd, fname) does not collide with any protected path or symlink."""
    dir_st = os.fstat(dir_fd)
    all_protected = list(protected_paths) + _default_protected_paths()
    try:
        entry_st = os.lstat(fname, dir_fd=dir_fd)
    except FileNotFoundError:
        entry_st = None
    if entry_st is not None:
        if stat.S_ISLNK(entry_st.st_mode):
            raise ValueError(f"{label}_cannot_be_symlink:{fname}")
        if stat.S_ISDIR(entry_st.st_mode):
            raise ValueError(f"{label}_cannot_be_directory:{fname}")
    for prot in all_protected:
        for p_cand in (prot, prot.resolve(strict=False)):
            try:
                pp_st = p_cand.parent.stat()
                if (dir_st.st_dev, dir_st.st_ino) == (pp_st.st_dev, pp_st.st_ino) and fname == p_cand.name:
                    raise ValueError(f"{label}_dirfd_collides_with_protected_path:{fname}")
            except OSError:
                pass
            if entry_st is not None:
                for st_fn in (p_cand.stat, p_cand.lstat):
                    try:
                        p_st = st_fn()
                        if (entry_st.st_dev, entry_st.st_ino) == (p_st.st_dev, p_st.st_ino):
                            raise ValueError(f"{label}_hardlink_collides_with_protected_path:{fname}")
                    except OSError:
                        pass


def _open_pinned_output_dir(out_path: Path, protected_paths: list[Path], label: str) -> tuple[int, str]:
    """Validate out_path and return a pinned (dir_fd, basename) immune to ancestor symlink swaps."""
    _check_safe_output_path(out_path, protected_paths, label)
    parent_resolved = out_path.parent.resolve(strict=False)
    dir_fd = _open_dir_nofollow_mkdir(parent_resolved)
    try:
        _verify_dirfd_entry_safe(dir_fd, out_path.name, protected_paths, label)
        return dir_fd, out_path.name
    except Exception:
        os.close(dir_fd)
        raise


def _atomic_write_bytes(
    path: Path,
    data: bytes,
    *,
    protected_paths: list[Path] | None = None,
    pinned_dir_fd: int | None = None,
) -> None:
    """Atomically write bytes via O_NOFOLLOW dir_fd pinning so ancestor symlink swaps cannot redirect writes."""
    prot_list = list(protected_paths or ())
    own_fd = False
    if pinned_dir_fd is None:
        dir_fd, fname = _open_pinned_output_dir(path, prot_list, "output_path")
        own_fd = True
    else:
        dir_fd = pinned_dir_fd
        fname = path.name
        _verify_dirfd_entry_safe(dir_fd, fname, prot_list, "output_path")

    tmp_name: str | None = None
    try:
        fd = -1
        for _ in range(32):
            cand = f".stv_tmp_{secrets.token_hex(8)}"
            try:
                fd = os.open(cand, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600, dir_fd=dir_fd)
                tmp_name = cand
                break
            except FileExistsError:
                continue
        if fd < 0 or tmp_name is None:
            raise OSError("failed_to_allocate_temp_file")
        try:
            with os.fdopen(fd, "wb") as f:
                f.write(data)
                f.flush()
            _verify_dirfd_entry_safe(dir_fd, fname, prot_list, "output_path")
            os.replace(tmp_name, fname, src_dir_fd=dir_fd, dst_dir_fd=dir_fd)
            tmp_name = None
        finally:
            if tmp_name is not None:
                try:
                    os.unlink(tmp_name, dir_fd=dir_fd)
                except OSError:
                    pass
    finally:
        if own_fd:
            os.close(dir_fd)


def evaluate_semantic_terminal(
    real_mp4: Path,
    sim_main_mp4: Path,
    sim_action_mp4: Path,
    verify_report_path: Path,
    vision_spec_path: Path,
    *,
    artifact_manifest_path: Path | None = None,
    action_plan_path: Path | None = None,
    require_sim_video_hash_binding: bool | None = None,
    no_vlm: bool = True,
    vlm_socket: Path | None = None,
    vlm_token_fd: int | None = None,
    vlm_token_file: Path | None = None,
    use_deepseek: bool = False,
    vlm_api_url: str | None = None,
    vlm_model: str | None = None,
    vlm_timeout_s: float = _vlm_tx.DEFAULT_VLM_THINKING_TIMEOUT_S,
    grid_out: Path | None = None,
    spec_ref_resolution: tuple[int, int] | None = None,
    thresholds: Mapping[str, float] | None = None,
    vlm_caller: Callable[[bytes, str], dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Run full two-layer read-only terminal visual & semantic verification."""
    try:
        thr = _validate_thresholds(thresholds)
        if spec_ref_resolution is not None and _parse_strict_resolution_pair(spec_ref_resolution) is None:
            raise ValueError(f"invalid_spec_ref_resolution:{spec_ref_resolution!r}")
    except Exception:
        _close_fd_safely(vlm_token_fd)
        raise

    protected = _collect_protected_paths(
        real_mp4,
        sim_main_mp4,
        sim_action_mp4,
        verify_report_path,
        vision_spec_path,
        artifact_manifest_path=artifact_manifest_path,
        action_plan_path=action_plan_path,
        vlm_socket=vlm_socket,
        vlm_token_file=vlm_token_file,
    )
    grid_dir_fd: int | None = None
    if grid_out is not None:
        try:
            grid_dir_fd, _ = _open_pinned_output_dir(grid_out, protected, "grid_out")
        except Exception:
            _close_fd_safely(vlm_token_fd)
            raise
    token_fd_box: list[int | None] = [vlm_token_fd]
    try:
        return _evaluate_semantic_terminal_inner(
            real_mp4=real_mp4,
            sim_main_mp4=sim_main_mp4,
            sim_action_mp4=sim_action_mp4,
            verify_report_path=verify_report_path,
            vision_spec_path=vision_spec_path,
            artifact_manifest_path=artifact_manifest_path,
            action_plan_path=action_plan_path,
            require_sim_video_hash_binding=require_sim_video_hash_binding,
            no_vlm=no_vlm,
            vlm_socket=vlm_socket,
            token_fd_box=token_fd_box,
            vlm_token_file=vlm_token_file,
            use_deepseek=use_deepseek,
            vlm_api_url=vlm_api_url,
            vlm_model=vlm_model,
            vlm_timeout_s=vlm_timeout_s,
            grid_out=grid_out,
            grid_dir_fd=grid_dir_fd,
            spec_ref_resolution=spec_ref_resolution,
            protected=protected,
            thr=thr,
            vlm_caller=vlm_caller,
        )
    finally:
        if token_fd_box[0] is not None:
            _close_fd_safely(token_fd_box[0])
            token_fd_box[0] = None
        if grid_dir_fd is not None:
            os.close(grid_dir_fd)


def _evaluate_semantic_terminal_inner(
    *,
    real_mp4: Path,
    sim_main_mp4: Path,
    sim_action_mp4: Path,
    verify_report_path: Path,
    vision_spec_path: Path,
    artifact_manifest_path: Path | None,
    action_plan_path: Path | None,
    require_sim_video_hash_binding: bool | None,
    no_vlm: bool,
    vlm_socket: Path | None,
    token_fd_box: list[int | None],
    vlm_token_file: Path | None,
    use_deepseek: bool,
    vlm_api_url: str | None,
    vlm_model: str | None,
    vlm_timeout_s: float,
    grid_out: Path | None,
    grid_dir_fd: int | None,
    spec_ref_resolution: tuple[int, int] | None,
    protected: list[Path],
    thr: dict[str, float],
    vlm_caller: Callable[[bytes, str], dict[str, Any]] | None,
) -> dict[str, Any]:

    semantic_check_level = LEVEL_CV_ONLY if no_vlm else LEVEL_VLM_FULL
    req_vid_bind = (not no_vlm) if require_sim_video_hash_binding is None else bool(require_sim_video_hash_binding)

    cv_fail_reasons: list[str] = []
    advisories: list[str] = []

    # Single-open hash-and-parse for JSON inputs (zero TOCTOU between digest and parsed object)
    verify_report, vr_sha, vr_err = _load_json_object_strict(verify_report_path, "verify_report")
    vision_spec, vs_sha, vs_err = _load_json_object_strict(vision_spec_path, "vision_spec")

    action_plan_summary: dict[str, Any] | None = None
    ap_sha: str | None = None
    ap_err: str | None = None
    if action_plan_path is not None:
        raw_ap, ap_sha, ap_err = _load_json_object_strict(action_plan_path, "action_plan")
        if ap_err:
            cv_fail_reasons.append(ap_err)
        else:
            action_plan_summary, ap_val_errs = _validate_action_plan_v30(raw_ap)
            if ap_val_errs:
                cv_fail_reasons.extend(ap_val_errs)
                ap_err = ap_val_errs[0]

    if vr_err:
        cv_fail_reasons.append(vr_err)
    if vs_err:
        cv_fail_reasons.append(vs_err)

    # Single-open immutable temp snapshot + hash + decode for videos (zero TOCTOU)
    real_frames, real_meta = decode_sampled_frames(real_mp4, max_samples=20)
    sim_main_frames, sim_main_meta = decode_sampled_frames(sim_main_mp4, max_samples=30)
    sim_action_frames, sim_action_meta = decode_sampled_frames(sim_action_mp4, max_samples=20)

    if not real_meta["ok"]:
        cv_fail_reasons.append(f"real_mp4_invalid:{real_meta['error']}")
    if not sim_main_meta["ok"]:
        cv_fail_reasons.append(f"sim_main_mp4_invalid:{sim_main_meta['error']}")
    if not sim_action_meta["ok"]:
        cv_fail_reasons.append(f"sim_action_mp4_invalid:{sim_action_meta['error']}")

    # Module 0: Cross-artifact cryptographic & resolution binding
    bind_res = check_artifact_binding(
        real_meta=real_meta,
        sim_main_meta=sim_main_meta,
        sim_action_meta=sim_action_meta,
        verify_report=verify_report,
        verify_report_sha256=vr_sha,
        vision_spec=vision_spec,
        vision_spec_sha256=vs_sha,
        action_plan_sha256=ap_sha,
        artifact_manifest_path=artifact_manifest_path,
        require_sim_video_hash_binding=req_vid_bind,
    )
    if not bind_res["pass"]:
        cv_fail_reasons.extend(bind_res["fail_reasons"])
    advisories.extend(bind_res.get("advisories") or [])

    # Module 1A: Main-view occlusion & collapse
    occ_res, term_occ_mask = check_main_view_occlusion(
        sim_main_frames,
        real_frames=real_frames if real_meta["ok"] else None,
        thresholds=thr,
    )
    if not occ_res["pass"]:
        cv_fail_reasons.extend(occ_res["fail_reasons"])

    # Cross-bind action_plan source_video_sha256 / scene_sha256 unconditionally (fail-closed)
    if action_plan_summary is not None:
        ap_vsha = action_plan_summary.get("source_video_sha256")
        if (not _is_valid_sha256(ap_vsha)) or (not real_meta.get("ok")) or ap_vsha != real_meta.get("sha256"):
            cv_fail_reasons.append("action_plan_source_video_sha256_mismatch")
        ap_ssha = action_plan_summary.get("scene_sha256")
        vr_ssha = verify_report.get("scene_sha256") if isinstance(verify_report, Mapping) else None
        if (not _is_valid_sha256(ap_ssha)) or (not _is_valid_sha256(vr_ssha)) or ap_ssha != vr_ssha:
            cv_fail_reasons.append("action_plan_scene_sha256_mismatch")

    # Module 1B: Action semantic & physics consistency
    if verify_report is not None and vision_spec is not None:
        action_res = check_action_semantic_consistency(
            verify_report, vision_spec, thresholds=thr, action_plan=action_plan_summary
        )
    else:
        action_res = {"pass": False, "fail_reasons": ["skipped_due_to_json_load_error"], "advisories": [], "metrics": {}}
    if not action_res["pass"]:
        cv_fail_reasons.extend(action_res["fail_reasons"])
    advisories.extend(action_res.get("advisories") or [])

    # Module 1C: Terminal visual structure & target-region alignment
    if real_meta["ok"] and sim_main_meta["ok"] and vision_spec is not None:
        vis_res = check_terminal_visual_alignment(
            real_frames,
            sim_main_frames,
            vision_spec,
            verify_report=verify_report,
            terminal_occluder_mask=term_occ_mask,
            thresholds=thr,
            spec_ref_resolution=spec_ref_resolution,
        )
        if vis_res.get("spec_reference_resolution_source") == "caller_override":
            advisories.append("vision_spec_reference_resolution_caller_override")
            if not no_vlm:
                cv_fail_reasons.append("vision_spec_missing_explicit_reference_resolution_for_certification")
    else:
        vis_res = {"pass": False, "fail_reasons": ["skipped_due_to_invalid_media_or_spec"], "per_object": []}
    if not vis_res["pass"]:
        cv_fail_reasons.extend(vis_res["fail_reasons"])

    # Module 1D: Action-view sanity
    exp_disps: list[float] = []
    if isinstance(verify_report, Mapping) and isinstance(verify_report.get("task_check"), Mapping):
        tc_m = verify_report["task_check"]
        d0 = _nonneg_float(tc_m.get("expected_disp_mm"))
        if d0 is not None:
            exp_disps.append(d0)
        if isinstance(tc_m.get("per_object"), list):
            for entry in tc_m["per_object"]:
                if isinstance(entry, Mapping):
                    di = _nonneg_float(entry.get("expected_disp_mm"))
                    if di is not None:
                        exp_disps.append(di)
    expect_motion = (not exp_disps) or (max(exp_disps) > 10.0)
    act_view_res = check_action_view_sanity(sim_action_frames, expect_motion=expect_motion, thresholds=thr)
    if not act_view_res["pass"]:
        cv_fail_reasons.extend(act_view_res["fail_reasons"])

    sim_main_step = (occ_res.get("metrics") or {}).get("max_interframe_diff")
    if expect_motion and sim_main_meta["ok"] and sim_main_step is not None and sim_main_step < thr["min_motion_step_diff"]:
        cv_fail_reasons.append(f"sim_main_frozen_static:{sim_main_step:.3f}")

    cv_fail_reasons = list(dict.fromkeys(cv_fail_reasons))
    cv_visual_audit_pass = len(cv_fail_reasons) == 0

    grid_saved_path: str | None = None
    grid_bgr: np.ndarray | None = None
    grid_mid_frac = 0.5
    if (
        action_plan_summary is not None
        and action_plan_summary.get("motion_detected") is True
        and isinstance(action_plan_summary.get("steps"), list)
        and len(action_plan_summary["steps"]) > 0
    ):
        peak_step = max(
            action_plan_summary["steps"],
            key=lambda st: float(st.get("peak_lift_height_m", 0.0)),
        )
        t_pk = _finite_float(peak_step.get("t_lift_peak_norm"))
        if t_pk is not None and 0.0 <= t_pk <= 1.0:
            grid_mid_frac = float(min(0.95, max(0.05, t_pk)))
    if real_meta["ok"] and sim_main_meta["ok"] and ((not no_vlm) or (grid_out is not None)):
        grid_bgr = build_six_panel_grid(real_frames, sim_main_frames, mid_frac=grid_mid_frac)
        if grid_out is not None:
            ok_g, gbuf = cv2.imencode(".jpg", grid_bgr, [cv2.IMWRITE_JPEG_QUALITY, 88])
            if ok_g:
                _atomic_write_bytes(grid_out, gbuf.tobytes(), protected_paths=protected, pinned_dir_fd=grid_dir_fd)
                grid_saved_path = str(grid_out)

    # Layer 2: Optional VLM semantic judge
    vlm_res: dict[str, Any]
    if no_vlm:
        _close_fd_safely(token_fd_box[0])
        token_fd_box[0] = None
        vlm_res = {
            "executed": False,
            "pass": None,
            "transport": "disabled_no_vlm",
            "error": None,
            "fail_reasons": [],
            "scores": {},
            "failure_modes": [],
            "rationale": "",
        }
        semantic_terminal_verified = False
        all_fail_reasons = list(cv_fail_reasons)
        if cv_visual_audit_pass:
            advisories.append("vlm_semantic_audit_not_executed_cv_only")
            audit_verdict = "CV_VISUAL_PASS_VLM_UNVERIFIED"
        else:
            audit_verdict = "CV_VISUAL_FAIL"
    else:
        if grid_bgr is None:
            _close_fd_safely(token_fd_box[0])
            token_fd_box[0] = None
            vlm_res = {
                "executed": False,
                "pass": False,
                "transport": "skipped_invalid_media",
                "error": "cannot_build_six_panel_grid",
                "fail_reasons": ["vlm_skipped_invalid_media"],
                "scores": {},
                "failure_modes": [],
                "rationale": "",
            }
        else:
            act_ctx = " ; ".join(_extract_action_texts(vision_spec or {}))
            _owned_fd = token_fd_box[0]
            token_fd_box[0] = None
            need_af_vlm = any(
                "tabletop_hop_peak_lift_unrecorded_requires_vlm_midframe" in str(a)
                for a in advisories
            )
            vlm_res = query_vlm_semantic_judge(
                grid_bgr,
                action_context=act_ctx,
                vlm_socket=vlm_socket,
                vlm_token_fd=_owned_fd,
                vlm_token_file=vlm_token_file,
                use_deepseek=use_deepseek,
                vlm_api_url=vlm_api_url,
                vlm_model=vlm_model,
                timeout_s=vlm_timeout_s,
                thresholds=thr,
                vlm_caller=vlm_caller,
                action_plan_summary=action_plan_summary,
                require_action_fidelity=need_af_vlm,
            )
        all_fail_reasons = list(dict.fromkeys(cv_fail_reasons + list(vlm_res.get("fail_reasons") or [])))
        semantic_terminal_verified = bool(
            cv_visual_audit_pass
            and (bind_res.get("sim_videos_hash_bound") is True)
            and (vlm_res.get("executed") is True)
            and (vlm_res.get("pass") is True)
        )
        if semantic_terminal_verified:
            audit_verdict = "SEMANTIC_VERIFIED_PASS"
        elif vlm_res.get("executed") is not True:
            audit_verdict = "VLM_ERROR_FAIL_CLOSED"
        else:
            audit_verdict = "SEMANTIC_VERIFIED_FAIL"

    report = {
        "schema_version": SCHEMA_VERSION,
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "verifier_script_sha256": sha256_file(Path(__file__).resolve()),
        "semantic_check_level": semantic_check_level,
        "cv_visual_audit_pass": cv_visual_audit_pass,
        "vlm_semantic_audit_executed": bool(vlm_res.get("executed") is True),
        "vlm_semantic_audit_pass": vlm_res.get("pass"),
        "semantic_terminal_verified": semantic_terminal_verified,
        "audit_verdict": audit_verdict,
        "fail_reasons": all_fail_reasons,
        "cv_fail_reasons": cv_fail_reasons,
        "advisories": list(dict.fromkeys(advisories)),
        "inputs": {
            "real_mp4": real_meta,
            "sim_main_mp4": sim_main_meta,
            "sim_action_mp4": sim_action_meta,
            "verify_report_json": {
                "path": str(verify_report_path),
                "sha256": vr_sha,
                "ok": vr_err is None,
                "error": vr_err,
            },
            "vision_spec_json": {
                "path": str(vision_spec_path),
                "sha256": vs_sha,
                "ok": vs_err is None,
                "error": vs_err,
            },
            "action_plan_json": (
                {
                    "path": str(action_plan_path),
                    "sha256": ap_sha,
                    "ok": ap_err is None and action_plan_summary is not None,
                    "error": ap_err,
                }
                if action_plan_path is not None
                else None
            ),
            "six_panel_grid_jpg": grid_saved_path,
        },
        "thresholds": thr,
        "checks": {
            "artifact_binding": bind_res,
            "main_view_occlusion": occ_res,
            "action_semantic_consistency": action_res,
            "terminal_visual_alignment": vis_res,
            "action_view_sanity": act_view_res,
            "vlm_semantic_judge": vlm_res,
        },
    }
    return _sanitize_json(report)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Independent terminal visual & semantic verifier (read-only inputs, fail-closed output)."
    )
    ap.add_argument("--real-mp4", type=Path, required=True)
    ap.add_argument("--sim-main-mp4", type=Path, required=True)
    ap.add_argument("--sim-action-mp4", type=Path, required=True)
    ap.add_argument("--verify-report", type=Path, required=True)
    ap.add_argument("--vision-spec", type=Path, required=True)
    ap.add_argument("--out-json", type=Path, required=True)
    ap.add_argument("--grid-out", type=Path, default=None)
    ap.add_argument(
        "--artifact-manifest",
        type=Path,
        default=None,
        help="Optional JSON manifest cryptographically binding all 5 artifact SHA-256s (required for VLM certification unless verify_report embeds videos_sha256)",
    )
    ap.add_argument(
        "--action-plan-json",
        type=Path,
        default=None,
        help="Optional v3.0 stage4_action_plan.json (real2sim_action_plan_v3.0) for mid-frame action_fidelity VLM rubric & lift calibration",
    )
    ap.add_argument(
        "--require-video-binding",
        action="store_true",
        help="Require cryptographic sim video hash binding even in --no-vlm mode",
    )
    ap.add_argument(
        "--no-vlm",
        action="store_true",
        help="Run deterministic pure-CV audit only (semantic_terminal_verified stays False)",
    )
    ap.add_argument("--vlm-socket", type=Path, default=None, help="Optional local Unix socket path for VLM judge")
    ap.add_argument("--vlm-token-fd", type=int, default=None, help="Optional open file descriptor containing socket bearer token")
    ap.add_argument("--vlm-token-file", type=Path, default=None, help="Optional 0600 file containing socket bearer token")
    ap.add_argument("--use-deepseek", action="store_true", help="Query OpenAI-compatible HTTPS/localhost DeepSeek VLM endpoint")
    ap.add_argument("--vlm-api-url", type=str, default=None)
    ap.add_argument("--vlm-model", type=str, default=None)
    ap.add_argument("--vlm-timeout", type=float, default=_vlm_tx.DEFAULT_VLM_THINKING_TIMEOUT_S)
    ap.add_argument(
        "--spec-ref-resolution",
        type=str,
        default=None,
        help="Optional legacy reference coordinate resolution WxH (e.g. 640x480) for specs lacking explicit dimensions",
    )
    args = ap.parse_args(argv)

    parsed_spec_ref: tuple[int, int] | None = None
    if args.spec_ref_resolution is not None:
        parts = args.spec_ref_resolution.lower().split("x")
        if len(parts) != 2 or not parts[0].isascii() or not parts[1].isascii() or not parts[0].isdigit() or not parts[1].isdigit():
            ap.error("--spec-ref-resolution must be formatted as WxH (e.g. 640x480)")
        parsed_spec_ref = (int(parts[0]), int(parts[1]))
        if _parse_strict_resolution_pair(parsed_spec_ref) is None:
            ap.error("--spec-ref-resolution dimensions must be within [32, 16384]")

    if args.no_vlm and (args.vlm_socket is not None or args.use_deepseek):
        ap.error("--no-vlm cannot be combined with --vlm-socket or --use-deepseek")

    protected = _collect_protected_paths(
        args.real_mp4,
        args.sim_main_mp4,
        args.sim_action_mp4,
        args.verify_report,
        args.vision_spec,
        artifact_manifest_path=args.artifact_manifest,
        action_plan_path=args.action_plan_json,
        vlm_socket=args.vlm_socket,
        vlm_token_file=args.vlm_token_file,
    )
    out_dir_fd, _ = _open_pinned_output_dir(args.out_json, protected, "out_json")
    try:
        if args.grid_out is not None:
            _check_safe_output_path(args.grid_out, protected + [args.out_json], "grid_out")

        report = evaluate_semantic_terminal(
            real_mp4=args.real_mp4,
            sim_main_mp4=args.sim_main_mp4,
            sim_action_mp4=args.sim_action_mp4,
            verify_report_path=args.verify_report,
            vision_spec_path=args.vision_spec,
            artifact_manifest_path=args.artifact_manifest,
            action_plan_path=args.action_plan_json,
            require_sim_video_hash_binding=True if args.require_video_binding else None,
            no_vlm=args.no_vlm,
            vlm_socket=args.vlm_socket,
            vlm_token_fd=args.vlm_token_fd,
            vlm_token_file=args.vlm_token_file,
            use_deepseek=args.use_deepseek,
            vlm_api_url=args.vlm_api_url,
            vlm_model=args.vlm_model,
            vlm_timeout_s=args.vlm_timeout,
            grid_out=args.grid_out,
            spec_ref_resolution=parsed_spec_ref,
        )

        out_bytes = (json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8")
        _atomic_write_bytes(args.out_json, out_bytes, protected_paths=protected, pinned_dir_fd=out_dir_fd)
    finally:
        os.close(out_dir_fd)
    passed = bool(report["cv_visual_audit_pass"]) if args.no_vlm else bool(report["semantic_terminal_verified"])
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
