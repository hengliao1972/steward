"""Shared typed ActionPlan contract & fail-closed validator for Real2Sim v3.0.

Single source of truth for `stage4_action_plan.json` (`schema_version = "real2sim_action_plan_v3.0"`)
connecting:
  - Producer: `perception/npu_action_tracker.py` (NPU dense video tracking + depth projection)
  - Orchestrator: `pipeline/run_video_v2.py` & `control/agentic_stage5_loop.py`
  - Consumers: `control/video_retarget_ctrl.py`, `control/g1_dexterous_grasp_ctrl.py`,
               `control/cem_grasp_optimizer.py`, `control/dual_arm_tabletop_ctrl.py`
  - Verifier: `eval/semantic_terminal_verifier.py`

Design guarantees:
  1. Pure Python stdlib (zero MuJoCo/OpenCV/NumPy/torch_npu runtime dependencies) so it imports
     identically across `r2s_v3`, `ta_sam3`, and plain CPU environments.
  2. Fail-closed strict validation (`validate_action_plan`):
     - Validates both mappings AND raw dataclass instances WITHOUT prior type coercion
     - Iterative recursive finiteness, bounded integers (`|n| <= 10**18`, `object_index <= 10_000`),
       and nesting depth check (`depth <= 16`, immune to RecursionError)
     - Strict boolean vs integer/float separation, exact `fullmatch()` hex/camera checks (rejects `\n`)
     - Bounded JSON integer parsing (normalizes Python 3.11+ digit-limit `ValueError`), duplicate-key & NaN/Inf rejection
     - Monotonic `t_norm in [0.0, 1.0]`, global step + object-motion ordering for `sequential_multi_step`,
       waypoint phase order & event-aligned grasp/release/grip schedule checks, `uv_norm in [0.0, 1.0]`
     - Two-sided `peak_lift_height_m in [0.0, 0.45]` consistency against object Z rise above start Z,
       plus full-track `abs(delta_z)` bound for `planar_push`
     - Strict coordination/bimanual/handoff/primary-vs-step arm/container compatibility matrix
     - Optional cryptographic SHA-256 binding against `source_video_sha256` and `scene_sha256`
  3. Race-free, FIFO-safe dirfd-anchored file I/O (`load_action_plan`, `save_action_plan`):
     - Walks raw path components via `openat(O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC)` rejecting `..` & symlinks
     - Opens read leaves with `O_RDONLY | O_NONBLOCK | O_NOFOLLOW` + `fstat(S_ISREG)` so FIFOs never block
     - Enforces shared `max_bytes` serialization limit BEFORE writing; atomically replaces via `dir_fd`
  4. Zero-oracle backward-compatible fallback synthesis (`synthesize_fallback_action_plan`):
     - Strictly validates optional Stage 4b sidecar (schema, required hashes, alias parity, full path list)
     - Derives EE held poses directly from shared object keyframes (zero EE/object divergence)
     - Preserves valid short/late observed timings & orders multi-step objects by `first_change_frame_frac`
     - Never fabricates unsupported lift for nontransport articulation or parallel-carry handoffs.
"""
from __future__ import annotations

import errno
import json
import math
import os
import re
import secrets
import stat
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

SCHEMA_VERSION = "real2sim_action_plan_v3.0"
SUPPORTED_SCHEMA_VERSIONS: frozenset[str] = frozenset({SCHEMA_VERSION})
SUPPORTED_STAGE4B_SCHEMA_VERSIONS: frozenset[str] = frozenset({"v2.5_trackM_v1"})

MAX_JSON_DEPTH = 16
MAX_JSON_BYTES = 10 * 1024 * 1024
MAX_JSON_INT_DIGITS = 18
MAX_INT_ABS = 10**MAX_JSON_INT_DIGITS - 1
MAX_STEPS = 32
MAX_OBJECT_INDEX = 10_000
MAX_WAYPOINTS_PER_TRACK = 1024
MAX_STAGE4B_PATH_POINTS = 16
MAX_COORD_ABS_M = 100.0
MAX_FPS = 1000.0
MAX_DURATION_S = 36_000.0
PEAK_LIFT_HEIGHT_MIN_M = 0.0
PEAK_LIFT_HEIGHT_MAX_M = 0.45
LIFT_META_TOL_M = 0.05
PLANAR_PUSH_MAX_LIFT_M = 0.02
EVENT_TIME_TOL = 0.05
OBJECT_MOTION_POS_TOL_M = 0.005

VALID_COORDINATION_MODES: frozenset[str] = frozenset({
    "single_arm",
    "bimanual_sync",
    "bimanual_handoff",
    "sequential_multi_step",
})
VALID_PRIMARY_ARM_SIDES: frozenset[str] = frozenset({
    "left",
    "right",
    "bimanual",
    "unknown",
})
VALID_STEP_ARM_SIDES: frozenset[str] = frozenset({
    "right",
    "left",
    "bimanual",
    "auto",
})
VALID_TRACKER_BACKENDS: frozenset[str] = frozenset({
    "npu_sam3_depth_lk",
    "cpu_optical_flow_fallback",
})
VALID_ACTION_PRIMITIVES: frozenset[str] = frozenset({
    "pick_and_place",
    "place_into_container",
    "stack_on_object",
    "planar_push",
    "bimanual_handoff",
    "cloth_fold_or_wipe",
    "articulate_in_place",
})
VALID_GRASP_STYLES: frozenset[str] = frozenset({
    "top_down_pinch",
    "side_pinch",
    "dexterous_power",
    "palm_push",
    "bimanual_pinch",
})
VALID_WAYPOINT_PHASES: frozenset[str] = frozenset({
    "approach",
    "pre_grasp",
    "grasp",
    "lift",
    "carry",
    "pre_place",
    "release",
    "retreat",
})
_PHASE_ORDER: dict[str, int] = {
    "approach": 0,
    "pre_grasp": 1,
    "grasp": 2,
    "lift": 3,
    "carry": 4,
    "pre_place": 5,
    "release": 6,
    "retreat": 7,
}
VALID_GRIP_STATES: frozenset[str] = frozenset({
    "open",
    "closing",
    "closed",
    "opening",
})
_STAGE4B_VALID_ARM_SIDES: frozenset[str] = frozenset({"left", "right", "bimanual", "single", "unknown"})
_STAGE4B_VALID_PRIMITIVES: frozenset[str] = frozenset({
    "lift_and_place",
    "planar_push",
    "in_place_articulate",
    "static_no_motion",
    "unknown",
})

_TOP_LEVEL_KEYS: frozenset[str] = frozenset({
    "schema_version",
    "source_video_sha256",
    "scene_sha256",
    "camera_name",
    "fps",
    "duration_s",
    "motion_detected",
    "coordination_mode",
    "primary_arm_side",
    "primary_arm_confidence",
    "tracker_backend",
    "steps",
})
_STEP_KEYS: frozenset[str] = frozenset({
    "step_index",
    "object_index",
    "arm_side",
    "action_primitive",
    "primitive_confidence",
    "grasp_style",
    "t_approach_norm",
    "t_grasp_norm",
    "t_lift_peak_norm",
    "t_release_norm",
    "t_retreat_norm",
    "peak_lift_height_m",
    "arc_height_ratio",
    "ee_waypoints_3d",
    "secondary_ee_waypoints_3d",
    "object_waypoints_3d",
    "target_container_present",
})
_WAYPOINT_KEYS: frozenset[str] = frozenset({
    "t_norm",
    "xyz_m",
    "uv_norm",
    "confidence",
    "phase",
    "grip_state",
})

_HEX64_RE = re.compile(r"[0-9a-fA-F]{64}")
_SAFE_CAMERA_NAME_RE = re.compile(r"[A-Za-z0-9_.:-]{1,128}")

# Generic semantic regexes for fallback synthesis (zero scene/video/object-name hardcoding)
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
_STACK_RE = re.compile(r"\b(?:stack|on\s+top\s+of)\b", re.IGNORECASE)
_CLOTH_RE = re.compile(
    r"\b(?:wipe|scrub|cloth|towel|rag|napkin|fold|unfold|smooth|fabric|shirt|garment)\b",
    re.IGNORECASE,
)
_WIPE_RE = re.compile(r"\b(?:wipe|scrub|sweep|smooth)\b", re.IGNORECASE)
_UPRIGHT_ASPECT_MIN = 1.65
_UPRIGHT_HEIGHT_MIN_M = 0.11
_UPRIGHT_WIDTH_MAX_M = 0.115


class ActionPlanValidationError(ValueError):
    """Fail-closed validation error raised on any malformed or inconsistent ActionPlan."""


@dataclass(frozen=True)
class Waypoint3D:
    """Single timestamped 3D/2D waypoint for an end-effector or manipulated object."""

    t_norm: float
    xyz_m: tuple[float, float, float]
    uv_norm: tuple[float, float]
    confidence: float
    phase: str | None = None
    grip_state: str | None = None

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {"t_norm": float(self.t_norm)}
        if self.phase is not None:
            out["phase"] = self.phase
        out["xyz_m"] = [float(v) for v in self.xyz_m]
        out["uv_norm"] = [float(v) for v in self.uv_norm]
        if self.grip_state is not None:
            out["grip_state"] = self.grip_state
        out["confidence"] = float(self.confidence)
        return out


@dataclass(frozen=True)
class ActionStep:
    """One semantic manipulation step with phase timings and 3D EE/object waypoints."""

    step_index: int
    object_index: int
    arm_side: str
    action_primitive: str
    primitive_confidence: float
    grasp_style: str
    t_approach_norm: float
    t_grasp_norm: float
    t_lift_peak_norm: float
    t_release_norm: float
    t_retreat_norm: float
    peak_lift_height_m: float
    arc_height_ratio: float
    ee_waypoints_3d: tuple[Waypoint3D, ...]
    secondary_ee_waypoints_3d: tuple[Waypoint3D, ...]
    object_waypoints_3d: tuple[Waypoint3D, ...]
    target_container_present: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "step_index": int(self.step_index),
            "object_index": int(self.object_index),
            "arm_side": self.arm_side,
            "action_primitive": self.action_primitive,
            "primitive_confidence": float(self.primitive_confidence),
            "grasp_style": self.grasp_style,
            "t_approach_norm": float(self.t_approach_norm),
            "t_grasp_norm": float(self.t_grasp_norm),
            "t_lift_peak_norm": float(self.t_lift_peak_norm),
            "t_release_norm": float(self.t_release_norm),
            "t_retreat_norm": float(self.t_retreat_norm),
            "peak_lift_height_m": float(self.peak_lift_height_m),
            "arc_height_ratio": float(self.arc_height_ratio),
            "ee_waypoints_3d": [wp.to_dict() for wp in self.ee_waypoints_3d],
            "secondary_ee_waypoints_3d": [wp.to_dict() for wp in self.secondary_ee_waypoints_3d],
            "object_waypoints_3d": [wp.to_dict() for wp in self.object_waypoints_3d],
            "target_container_present": bool(self.target_container_present),
        }


@dataclass(frozen=True)
class ActionPlan:
    """Canonical Real2Sim v3.0 action plan (`stage4_action_plan.json`)."""

    schema_version: str
    source_video_sha256: str
    scene_sha256: str
    camera_name: str
    fps: float
    duration_s: float
    motion_detected: bool
    coordination_mode: str
    primary_arm_side: str
    primary_arm_confidence: float
    tracker_backend: str
    steps: tuple[ActionStep, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "source_video_sha256": self.source_video_sha256,
            "scene_sha256": self.scene_sha256,
            "camera_name": self.camera_name,
            "fps": float(self.fps),
            "duration_s": float(self.duration_s),
            "motion_detected": bool(self.motion_detected),
            "coordination_mode": self.coordination_mode,
            "primary_arm_side": self.primary_arm_side,
            "primary_arm_confidence": float(self.primary_arm_confidence),
            "tracker_backend": self.tracker_backend,
            "steps": [st.to_dict() for st in self.steps],
        }


# ---------------------------------------------------------------------------
# Strict Low-Level Validators & Type-Preserving Dataclass Unwrapper
# ---------------------------------------------------------------------------
def _reject_nonfinite_json_constant(token: str) -> Any:
    raise ActionPlanValidationError(f"nonfinite_json_constant:{token}")


def _parse_bounded_json_int(raw_digits: str) -> int:
    s = raw_digits[1:] if raw_digits.startswith("-") else raw_digits
    if len(s) > MAX_JSON_INT_DIGITS:
        raise ActionPlanValidationError(f"json_integer_too_large:digits={len(s)}>{MAX_JSON_INT_DIGITS}")
    return int(raw_digits)


def _reject_duplicate_json_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in pairs:
        if k in out:
            raise ActionPlanValidationError(f"duplicate_json_key:{k}")
        out[k] = v
    return out


def _loads_json_strict(raw_bytes: bytes, label: str) -> Any:
    try:
        return json.loads(
            raw_bytes.decode("utf-8"),
            parse_constant=_reject_nonfinite_json_constant,
            parse_int=_parse_bounded_json_int,
            object_pairs_hook=_reject_duplicate_json_keys,
        )
    except ActionPlanValidationError:
        raise
    except (UnicodeDecodeError, json.JSONDecodeError, ValueError, RecursionError) as exc:
        raise ActionPlanValidationError(f"{label}_json_parse_error:{type(exc).__name__}:{exc}") from exc


def _unwrap_dataclasses_preserving_types(obj: Any, *, max_depth: int = MAX_JSON_DEPTH) -> Any:
    """Convert ActionPlan/ActionStep/Waypoint3D to plain dicts/lists WITHOUT coercing field types."""

    def _conv(cur: Any, depth: int) -> Any:
        if depth > max_depth:
            raise ActionPlanValidationError(f"max_nesting_depth_exceeded:depth={depth}>{max_depth}")
        if isinstance(cur, ActionPlan):
            return {
                "schema_version": cur.schema_version,
                "source_video_sha256": cur.source_video_sha256,
                "scene_sha256": cur.scene_sha256,
                "camera_name": cur.camera_name,
                "fps": cur.fps,
                "duration_s": cur.duration_s,
                "motion_detected": cur.motion_detected,
                "coordination_mode": cur.coordination_mode,
                "primary_arm_side": cur.primary_arm_side,
                "primary_arm_confidence": cur.primary_arm_confidence,
                "tracker_backend": cur.tracker_backend,
                "steps": _conv(cur.steps, depth + 1),
            }
        if isinstance(cur, ActionStep):
            return {
                "step_index": cur.step_index,
                "object_index": cur.object_index,
                "arm_side": cur.arm_side,
                "action_primitive": cur.action_primitive,
                "primitive_confidence": cur.primitive_confidence,
                "grasp_style": cur.grasp_style,
                "t_approach_norm": cur.t_approach_norm,
                "t_grasp_norm": cur.t_grasp_norm,
                "t_lift_peak_norm": cur.t_lift_peak_norm,
                "t_release_norm": cur.t_release_norm,
                "t_retreat_norm": cur.t_retreat_norm,
                "peak_lift_height_m": cur.peak_lift_height_m,
                "arc_height_ratio": cur.arc_height_ratio,
                "ee_waypoints_3d": _conv(cur.ee_waypoints_3d, depth + 1),
                "secondary_ee_waypoints_3d": _conv(cur.secondary_ee_waypoints_3d, depth + 1),
                "object_waypoints_3d": _conv(cur.object_waypoints_3d, depth + 1),
                "target_container_present": cur.target_container_present,
            }
        if isinstance(cur, Waypoint3D):
            d: dict[str, Any] = {
                "t_norm": cur.t_norm,
                "xyz_m": _conv(cur.xyz_m, depth + 1),
                "uv_norm": _conv(cur.uv_norm, depth + 1),
                "confidence": cur.confidence,
            }
            if cur.phase is not None:
                d["phase"] = cur.phase
            if cur.grip_state is not None:
                d["grip_state"] = cur.grip_state
            return d
        if isinstance(cur, (list, tuple)):
            return [_conv(x, depth + 1) for x in cur]
        if isinstance(cur, Mapping):
            out: dict[Any, Any] = {}
            for k, v in cur.items():
                out[k] = _conv(v, depth + 1)
            return out
        return cur

    return _conv(obj, 0)


def _assert_recursive_finite_and_depth(obj: Any, *, max_depth: int = MAX_JSON_DEPTH) -> None:
    """Iteratively verify every node is JSON-safe, finite, integer-bounded, and nested at depth <= max_depth."""
    stack: list[tuple[Any, int, str]] = [(obj, 0, "$")]
    while stack:
        cur, depth, path = stack.pop()
        if depth > max_depth:
            raise ActionPlanValidationError(f"max_nesting_depth_exceeded:{path}:depth={depth}>{max_depth}")
        if cur is None or isinstance(cur, (bool, str)):
            continue
        if isinstance(cur, int):
            if abs(cur) > MAX_INT_ABS:
                raise ActionPlanValidationError(f"integer_out_of_bounds:{path}:abs>{MAX_INT_ABS}")
            continue
        if isinstance(cur, float):
            if not math.isfinite(cur):
                raise ActionPlanValidationError(f"nonfinite_float:{path}={cur!r}")
            continue
        if isinstance(cur, Mapping):
            for k, v in cur.items():
                if not isinstance(k, str):
                    raise ActionPlanValidationError(f"non_string_dict_key:{path}:{type(k).__name__}")
                stack.append((v, depth + 1, f"{path}.{k}"))
            continue
        if isinstance(cur, (list, tuple)):
            for idx, item in enumerate(cur):
                stack.append((item, depth + 1, f"{path}[{idx}]"))
            continue
        raise ActionPlanValidationError(f"unsupported_value_type:{path}:{type(cur).__name__}")


def _require_strict_bool(val: Any, field: str) -> bool:
    if not isinstance(val, bool):
        raise ActionPlanValidationError(f"{field}_must_be_bool:got_{type(val).__name__}")
    return val


def _require_strict_int(val: Any, field: str, *, min_val: int = 0, max_val: int | None = None) -> int:
    if isinstance(val, bool) or not isinstance(val, int):
        raise ActionPlanValidationError(f"{field}_must_be_int:got_{type(val).__name__}")
    if val < min_val:
        raise ActionPlanValidationError(f"{field}_below_min:{val}<{min_val}")
    if max_val is not None and val > max_val:
        raise ActionPlanValidationError(f"{field}_above_max:{val}>{max_val}")
    return int(val)


def _require_finite_float(
    val: Any,
    field: str,
    *,
    min_val: float | None = None,
    max_val: float | None = None,
    strictly_greater_than: float | None = None,
) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ActionPlanValidationError(f"{field}_must_be_number:got_{type(val).__name__}")
    try:
        fv = float(val)
    except OverflowError as exc:
        raise ActionPlanValidationError(f"{field}_overflow") from exc
    if not math.isfinite(fv):
        raise ActionPlanValidationError(f"{field}_nonfinite:{val!r}")
    if strictly_greater_than is not None and not (fv > strictly_greater_than):
        raise ActionPlanValidationError(f"{field}_must_be_gt_{strictly_greater_than}:got_{fv}")
    if min_val is not None and fv < min_val:
        raise ActionPlanValidationError(f"{field}_below_min:{fv}<{min_val}")
    if max_val is not None and fv > max_val:
        raise ActionPlanValidationError(f"{field}_above_max:{fv}>{max_val}")
    return fv


def _require_enum(val: Any, allowed: frozenset[str], field: str) -> str:
    if not isinstance(val, str) or val not in allowed:
        raise ActionPlanValidationError(f"{field}_invalid_enum:{val!r}:allowed={sorted(allowed)}")
    return val


def _require_sha256(val: Any, field: str) -> str:
    if not isinstance(val, str) or _HEX64_RE.fullmatch(val) is None:
        raise ActionPlanValidationError(f"{field}_invalid_sha256:{val!r}")
    return val.lower()


def _validate_waypoint(
    raw: Any,
    *,
    field: str,
    require_ee_fields: bool,
) -> Waypoint3D:
    if not isinstance(raw, Mapping):
        raise ActionPlanValidationError(f"{field}_must_be_object:got_{type(raw).__name__}")
    extra = set(raw.keys()) - _WAYPOINT_KEYS
    if extra:
        raise ActionPlanValidationError(f"{field}_unknown_keys:{sorted(extra)}")

    t_norm = _require_finite_float(raw.get("t_norm"), f"{field}.t_norm", min_val=0.0, max_val=1.0)

    xyz_raw = raw.get("xyz_m")
    if not isinstance(xyz_raw, (list, tuple)) or len(xyz_raw) != 3:
        raise ActionPlanValidationError(f"{field}.xyz_m_must_be_len3_sequence")
    xyz = (
        _require_finite_float(xyz_raw[0], f"{field}.xyz_m[0]", min_val=-MAX_COORD_ABS_M, max_val=MAX_COORD_ABS_M),
        _require_finite_float(xyz_raw[1], f"{field}.xyz_m[1]", min_val=-MAX_COORD_ABS_M, max_val=MAX_COORD_ABS_M),
        _require_finite_float(xyz_raw[2], f"{field}.xyz_m[2]", min_val=-MAX_COORD_ABS_M, max_val=MAX_COORD_ABS_M),
    )

    uv_raw = raw.get("uv_norm")
    if not isinstance(uv_raw, (list, tuple)) or len(uv_raw) != 2:
        raise ActionPlanValidationError(f"{field}.uv_norm_must_be_len2_sequence")
    uv = (
        _require_finite_float(uv_raw[0], f"{field}.uv_norm[0]", min_val=0.0, max_val=1.0),
        _require_finite_float(uv_raw[1], f"{field}.uv_norm[1]", min_val=0.0, max_val=1.0),
    )

    conf = _require_finite_float(raw.get("confidence"), f"{field}.confidence", min_val=0.0, max_val=1.0)

    phase_raw = raw.get("phase")
    grip_raw = raw.get("grip_state")
    if require_ee_fields:
        phase: str | None = _require_enum(phase_raw, VALID_WAYPOINT_PHASES, f"{field}.phase")
        grip_state: str | None = _require_enum(grip_raw, VALID_GRIP_STATES, f"{field}.grip_state")
    else:
        phase = _require_enum(phase_raw, VALID_WAYPOINT_PHASES, f"{field}.phase") if phase_raw is not None else None
        grip_state = _require_enum(grip_raw, VALID_GRIP_STATES, f"{field}.grip_state") if grip_raw is not None else None

    return Waypoint3D(
        t_norm=t_norm,
        xyz_m=xyz,
        uv_norm=uv,
        confidence=conf,
        phase=phase,
        grip_state=grip_state,
    )


def _validate_waypoint_track(
    raw_list: Any,
    *,
    field: str,
    require_ee_fields: bool,
    allow_empty: bool,
) -> tuple[Waypoint3D, ...]:
    if not isinstance(raw_list, (list, tuple)):
        raise ActionPlanValidationError(f"{field}_must_be_list:got_{type(raw_list).__name__}")
    if len(raw_list) > MAX_WAYPOINTS_PER_TRACK:
        raise ActionPlanValidationError(f"{field}_too_many_waypoints:{len(raw_list)}>{MAX_WAYPOINTS_PER_TRACK}")
    if not allow_empty and len(raw_list) == 0:
        raise ActionPlanValidationError(f"{field}_must_be_non_empty")
    out: list[Waypoint3D] = []
    prev_t: float | None = None
    for idx, item in enumerate(raw_list):
        wp = _validate_waypoint(item, field=f"{field}[{idx}]", require_ee_fields=require_ee_fields)
        if prev_t is not None and wp.t_norm < prev_t:
            raise ActionPlanValidationError(
                f"{field}_non_monotonic_t_norm:idx={idx}:{wp.t_norm}<{prev_t}"
            )
        prev_t = wp.t_norm
        out.append(wp)
    return tuple(out)


def _validate_ee_track_schedule(
    track: tuple[Waypoint3D, ...],
    *,
    field: str,
    grasp_style: str,
    t_approach: float,
    t_grasp: float,
    t_lift_peak: float,
    t_release: float,
    t_retreat: float,
) -> None:
    """Enforce non-regressing phase order, event-aligned timings, and monotonic grip-state transitions."""
    eps = 1e-6
    prev_rank = -1
    prev_grip_stage = -1
    is_palm = grasp_style == "palm_push"
    for idx, wp in enumerate(track):
        assert wp.phase is not None and wp.grip_state is not None
        rank = _PHASE_ORDER[wp.phase]
        if rank < prev_rank:
            raise ActionPlanValidationError(
                f"{field}_phase_regression:idx={idx}:phase={wp.phase}"
            )
        prev_rank = rank

        t = wp.t_norm
        if wp.phase in ("approach", "pre_grasp"):
            if t > t_grasp + eps:
                raise ActionPlanValidationError(
                    f"{field}_phase_time_contradiction:idx={idx}:{wp.phase}({t})>t_grasp_norm({t_grasp})"
                )
            allowed_g = {"open", "closed"} if is_palm else {"open"}
            grip_stage = 0 if wp.grip_state == "open" else 2
        elif wp.phase == "grasp":
            if t < t_approach - eps or t > t_lift_peak + eps or abs(t - t_grasp) > EVENT_TIME_TOL + eps:
                raise ActionPlanValidationError(
                    f"{field}_phase_time_contradiction:idx={idx}:grasp({t})_misaligned_with_t_grasp_norm({t_grasp})"
                )
            allowed_g = {"closing", "closed"}
            grip_stage = 1 if wp.grip_state == "closing" else 2
        elif wp.phase in ("lift", "carry"):
            if t < t_grasp - eps or t > t_release + eps:
                raise ActionPlanValidationError(
                    f"{field}_phase_time_contradiction:idx={idx}:{wp.phase}({t})_outside_[{t_grasp},{t_release}]"
                )
            allowed_g = {"closed", "closing"}
            grip_stage = 1 if wp.grip_state == "closing" else 2
        elif wp.phase == "pre_place":
            if t < t_lift_peak - eps or t > t_release + eps:
                raise ActionPlanValidationError(
                    f"{field}_phase_time_contradiction:idx={idx}:pre_place({t})_outside_[{t_lift_peak},{t_release}]"
                )
            allowed_g = {"closed", "closing"}
            grip_stage = 1 if wp.grip_state == "closing" else 2
        elif wp.phase == "release":
            if t < t_lift_peak - eps or t > t_retreat + eps or abs(t - t_release) > EVENT_TIME_TOL + eps:
                raise ActionPlanValidationError(
                    f"{field}_phase_time_contradiction:idx={idx}:release({t})_misaligned_with_t_release_norm({t_release})"
                )
            allowed_g = {"opening", "open", "closed"} if is_palm else {"opening", "open"}
            grip_stage = 2 if wp.grip_state == "closed" else (3 if wp.grip_state == "opening" else 4)
        else:  # retreat
            if t < t_release - eps or t > t_retreat + EVENT_TIME_TOL + eps:
                raise ActionPlanValidationError(
                    f"{field}_phase_time_contradiction:idx={idx}:retreat({t})_outside_[{t_release},{t_retreat}]"
                )
            allowed_g = {"open", "opening", "closed"} if is_palm else {"open", "opening"}
            grip_stage = 2 if wp.grip_state == "closed" else (3 if wp.grip_state == "opening" else 4)

        if wp.grip_state not in allowed_g:
            raise ActionPlanValidationError(
                f"{field}_invalid_grip_for_phase:idx={idx}:phase={wp.phase}:grip={wp.grip_state}:allowed={sorted(allowed_g)}"
            )
        if grip_stage < prev_grip_stage:
            raise ActionPlanValidationError(
                f"{field}_grip_state_regression:idx={idx}:phase={wp.phase}:grip={wp.grip_state}"
            )
        prev_grip_stage = grip_stage


def _segment_ball_crossing(
    p0: tuple[float, float, float],
    t0: float,
    p1: tuple[float, float, float],
    t1: float,
    center: tuple[float, float, float],
    radius: float,
    *,
    leaving: bool,
) -> float:
    """Exact time in `[t0, t1]` where linear segment `p0 -> p1` crosses sphere `(center, radius)`."""
    ux, uy, uz = p0[0] - center[0], p0[1] - center[1], p0[2] - center[2]
    dx, dy, dz = p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]
    a = dx * dx + dy * dy + dz * dz
    if a <= 1e-18:
        return t1
    b = 2.0 * (ux * dx + uy * dy + uz * dz)
    c = (ux * ux + uy * uy + uz * uz) - radius * radius
    sqrt_disc = math.sqrt(max(0.0, b * b - 4.0 * a * c))
    if leaving:
        # f(0) <= 0 < f(1): unique root in [0, 1) is the larger root (cancellation-free form)
        alpha = (-2.0 * c) / (b + sqrt_disc) if b > 0.0 and (b + sqrt_disc) > 0.0 else (-b + sqrt_disc) / (2.0 * a)
    else:
        # f(0) > 0 >= f(1): unique root in (0, 1] is the smaller root (cancellation-free form)
        denom = -b + sqrt_disc
        alpha = (2.0 * c) / denom if denom > 0.0 else (-b - sqrt_disc) / (2.0 * a)
    alpha = max(0.0, min(1.0, alpha))
    return t0 + alpha * (t1 - t0)


def _extract_object_motion_interval(
    obj_wps: tuple[Waypoint3D, ...],
) -> tuple[float, float] | None:
    """Return `(first_moved_t_norm, last_moved_t_norm)` via analytical ball-crossing on cumulative excursion.

    - For any anchored trajectory (either having an explicit stationary hold before departure `i >= 2`,
      or starting after `t = 0`), departure and settling times are solved analytically where the
      piecewise-linear path crosses the `OBJECT_MOTION_POS_TOL_M` sphere around `p_start` / `p_end`,
      guaranteeing exact resampling invariance across arbitrary sampling densities (1x, 10x, 35x, ...).
    - Preserves canonical sparse discrete-observation snapshots (`ACTION_PLAN_SCHEMA_V30.md`, where a
      single `t = 0.0` initial sample is followed directly by an in-flight observation at `i == 1`).
    """
    if len(obj_wps) < 2:
        return None
    p_start = obj_wps[0].xyz_m
    p_end = obj_wps[-1].xyz_m

    def _dist(a: tuple[float, float, float], b: tuple[float, float, float]) -> float:
        return math.sqrt((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2 + (a[2] - b[2]) ** 2)

    first_idx: int | None = None
    for i in range(1, len(obj_wps)):
        if _dist(obj_wps[i].xyz_m, p_start) > OBJECT_MOTION_POS_TOL_M:
            first_idx = i
            break
    if first_idx is None:
        return None

    if obj_wps[first_idx - 1].t_norm == 0.0:
        # Canonical sparse unanchored snapshot: all pre-departure samples are at t = 0.0 (no elapsed hold)
        first_moved = obj_wps[first_idx].t_norm
    else:
        first_moved = _segment_ball_crossing(
            obj_wps[first_idx - 1].xyz_m,
            obj_wps[first_idx - 1].t_norm,
            obj_wps[first_idx].xyz_m,
            obj_wps[first_idx].t_norm,
            p_start,
            OBJECT_MOTION_POS_TOL_M,
            leaving=True,
        )

    # Scan backwards from final pose: last index whose pose still differs from final settled pose by > tol
    last_away_idx: int | None = None
    for i in range(len(obj_wps) - 2, -1, -1):
        if _dist(obj_wps[i].xyz_m, p_end) > OBJECT_MOTION_POS_TOL_M:
            last_away_idx = i
            break
    if last_away_idx is None:
        # Object departed p_start and returned within tol of p_end == p_start; solve final re-entry into p_start
        last_out_idx = first_idx
        for i in range(len(obj_wps) - 1, 0, -1):
            if _dist(obj_wps[i].xyz_m, p_start) > OBJECT_MOTION_POS_TOL_M:
                last_out_idx = i
                break
        if last_out_idx >= len(obj_wps) - 1:
            last_moved = obj_wps[last_out_idx].t_norm
        else:
            last_moved = _segment_ball_crossing(
                obj_wps[last_out_idx].xyz_m,
                obj_wps[last_out_idx].t_norm,
                obj_wps[last_out_idx + 1].xyz_m,
                obj_wps[last_out_idx + 1].t_norm,
                p_start,
                OBJECT_MOTION_POS_TOL_M,
                leaving=False,
            )
        return (first_moved, max(first_moved, last_moved))

    last_moved = _segment_ball_crossing(
        obj_wps[last_away_idx].xyz_m,
        obj_wps[last_away_idx].t_norm,
        obj_wps[last_away_idx + 1].xyz_m,
        obj_wps[last_away_idx + 1].t_norm,
        p_end,
        OBJECT_MOTION_POS_TOL_M,
        leaving=False,
    )
    return (first_moved, max(first_moved, last_moved))


def _validate_step(raw: Any, *, expected_index: int) -> ActionStep:
    field = f"steps[{expected_index}]"
    if not isinstance(raw, Mapping):
        raise ActionPlanValidationError(f"{field}_must_be_object:got_{type(raw).__name__}")
    extra = set(raw.keys()) - _STEP_KEYS
    if extra:
        raise ActionPlanValidationError(f"{field}_unknown_keys:{sorted(extra)}")
    missing = _STEP_KEYS - set(raw.keys())
    if missing:
        raise ActionPlanValidationError(f"{field}_missing_keys:{sorted(missing)}")

    step_index = _require_strict_int(raw["step_index"], f"{field}.step_index", min_val=0, max_val=MAX_STEPS - 1)
    if step_index != expected_index:
        raise ActionPlanValidationError(
            f"{field}.step_index_mismatch:got_{step_index}_expected_{expected_index}"
        )
    object_index = _require_strict_int(raw["object_index"], f"{field}.object_index", min_val=0, max_val=MAX_OBJECT_INDEX)
    arm_side = _require_enum(raw["arm_side"], VALID_STEP_ARM_SIDES, f"{field}.arm_side")
    action_primitive = _require_enum(raw["action_primitive"], VALID_ACTION_PRIMITIVES, f"{field}.action_primitive")
    primitive_confidence = _require_finite_float(
        raw["primitive_confidence"], f"{field}.primitive_confidence", min_val=0.0, max_val=1.0
    )
    grasp_style = _require_enum(raw["grasp_style"], VALID_GRASP_STYLES, f"{field}.grasp_style")

    t_approach = _require_finite_float(raw["t_approach_norm"], f"{field}.t_approach_norm", min_val=0.0, max_val=1.0)
    t_grasp = _require_finite_float(raw["t_grasp_norm"], f"{field}.t_grasp_norm", min_val=0.0, max_val=1.0)
    t_lift_peak = _require_finite_float(raw["t_lift_peak_norm"], f"{field}.t_lift_peak_norm", min_val=0.0, max_val=1.0)
    t_release = _require_finite_float(raw["t_release_norm"], f"{field}.t_release_norm", min_val=0.0, max_val=1.0)
    t_retreat = _require_finite_float(raw["t_retreat_norm"], f"{field}.t_retreat_norm", min_val=0.0, max_val=1.0)

    phase_times = (
        ("t_approach_norm", t_approach),
        ("t_grasp_norm", t_grasp),
        ("t_lift_peak_norm", t_lift_peak),
        ("t_release_norm", t_release),
        ("t_retreat_norm", t_retreat),
    )
    for idx in range(1, len(phase_times)):
        prev_name, prev_v = phase_times[idx - 1]
        cur_name, cur_v = phase_times[idx]
        if cur_v < prev_v:
            raise ActionPlanValidationError(
                f"{field}_non_monotonic_phase_timing:{cur_name}({cur_v})<{prev_name}({prev_v})"
            )

    peak_lift_height_m = _require_finite_float(
        raw["peak_lift_height_m"],
        f"{field}.peak_lift_height_m",
        min_val=PEAK_LIFT_HEIGHT_MIN_M,
        max_val=PEAK_LIFT_HEIGHT_MAX_M,
    )
    arc_height_ratio = _require_finite_float(
        raw["arc_height_ratio"], f"{field}.arc_height_ratio", min_val=0.0
    )

    ee_wps = _validate_waypoint_track(
        raw["ee_waypoints_3d"], field=f"{field}.ee_waypoints_3d", require_ee_fields=True, allow_empty=False
    )
    sec_ee_wps = _validate_waypoint_track(
        raw["secondary_ee_waypoints_3d"],
        field=f"{field}.secondary_ee_waypoints_3d",
        require_ee_fields=True,
        allow_empty=True,
    )
    obj_wps = _validate_waypoint_track(
        raw["object_waypoints_3d"],
        field=f"{field}.object_waypoints_3d",
        require_ee_fields=False,
        allow_empty=False,
    )
    target_container_present = _require_strict_bool(
        raw["target_container_present"], f"{field}.target_container_present"
    )

    _validate_ee_track_schedule(
        ee_wps,
        field=f"{field}.ee_waypoints_3d",
        grasp_style=grasp_style,
        t_approach=t_approach,
        t_grasp=t_grasp,
        t_lift_peak=t_lift_peak,
        t_release=t_release,
        t_retreat=t_retreat,
    )
    if sec_ee_wps:
        _validate_ee_track_schedule(
            sec_ee_wps,
            field=f"{field}.secondary_ee_waypoints_3d",
            grasp_style=grasp_style,
            t_approach=t_approach,
            t_grasp=t_grasp,
            t_lift_peak=t_lift_peak,
            t_release=t_release,
            t_retreat=t_retreat,
        )

    # Validate moving object interval against the step's manipulation window (stationary anchors allowed outside)
    obj_motion = _extract_object_motion_interval(obj_wps)
    if obj_motion is not None:
        m_start, m_end = obj_motion
        if m_start < t_grasp - EVENT_TIME_TOL - 1e-6:
            raise ActionPlanValidationError(
                f"{field}_object_motion_before_grasp:first_moved={m_start}<t_grasp_norm({t_grasp})"
            )
        if m_end > max(t_release, t_retreat) + EVENT_TIME_TOL + 1e-6:
            raise ActionPlanValidationError(
                f"{field}_object_motion_after_release:last_moved={m_end}>t_retreat_norm({t_retreat})"
            )

    # Per-step semantic & bimanual track compatibility
    if arm_side == "bimanual" or grasp_style == "bimanual_pinch":
        if arm_side != "bimanual":
            raise ActionPlanValidationError(f"{field}_bimanual_pinch_requires_bimanual_arm_side")
        if not sec_ee_wps:
            raise ActionPlanValidationError(f"{field}_bimanual_step_requires_non_empty_secondary_ee_waypoints")
    elif sec_ee_wps:
        raise ActionPlanValidationError(f"{field}_single_arm_step_forbids_secondary_ee_waypoints")

    if action_primitive == "bimanual_handoff" and arm_side == "auto":
        raise ActionPlanValidationError(f"{field}_bimanual_handoff_forbids_auto_arm_side")

    if action_primitive == "place_into_container" and not target_container_present:
        raise ActionPlanValidationError(f"{field}_place_into_container_requires_target_container_present")

    # Lift & vertical-deviation consistency (TWO-SIDED for peak_lift_height_m; FULL-TRACK abs(dz) for planar_push)
    obj_start_z = obj_wps[0].xyz_m[2]
    obj_peak_rise = max(0.0, max(wp.xyz_m[2] for wp in obj_wps) - obj_start_z)
    obj_max_abs_dz = max(abs(wp.xyz_m[2] - obj_start_z) for wp in obj_wps)

    if action_primitive == "planar_push":
        if peak_lift_height_m > PLANAR_PUSH_MAX_LIFT_M:
            raise ActionPlanValidationError(
                f"{field}_planar_push_excessive_lift:{peak_lift_height_m}>{PLANAR_PUSH_MAX_LIFT_M}"
            )
        if obj_max_abs_dz > PLANAR_PUSH_MAX_LIFT_M + 1e-3:
            raise ActionPlanValidationError(
                f"{field}_planar_push_vertical_deviation_exceeds_limit:{obj_max_abs_dz:.4f}>{PLANAR_PUSH_MAX_LIFT_M}"
            )

    if obj_peak_rise > PEAK_LIFT_HEIGHT_MAX_M + 1e-3:
        raise ActionPlanValidationError(
            f"{field}_object_rise_exceeds_max_lift:{obj_peak_rise:.4f}>{PEAK_LIFT_HEIGHT_MAX_M}"
        )
    if abs(obj_peak_rise - peak_lift_height_m) > LIFT_META_TOL_M + 1e-6:
        raise ActionPlanValidationError(
            f"{field}_peak_lift_height_m_contradicts_object_trajectory:rise={obj_peak_rise:.4f},meta={peak_lift_height_m:.4f}"
        )

    return ActionStep(
        step_index=step_index,
        object_index=object_index,
        arm_side=arm_side,
        action_primitive=action_primitive,
        primitive_confidence=primitive_confidence,
        grasp_style=grasp_style,
        t_approach_norm=t_approach,
        t_grasp_norm=t_grasp,
        t_lift_peak_norm=t_lift_peak,
        t_release_norm=t_release,
        t_retreat_norm=t_retreat,
        peak_lift_height_m=peak_lift_height_m,
        arc_height_ratio=arc_height_ratio,
        ee_waypoints_3d=ee_wps,
        secondary_ee_waypoints_3d=sec_ee_wps,
        object_waypoints_3d=obj_wps,
        target_container_present=target_container_present,
    )


def _validate_plan_coordination(
    *,
    motion_detected: bool,
    coordination_mode: str,
    primary_arm_side: str,
    primary_arm_confidence: float,
    steps: tuple[ActionStep, ...],
) -> None:
    """Enforce plan-level coordination, bimanual/handoff role, arm agreement, and global temporal contracts."""
    if not motion_detected:
        if steps:
            raise ActionPlanValidationError("motion_detected_false_forbids_steps")
        if coordination_mode != "single_arm":
            raise ActionPlanValidationError(
                f"motion_detected_false_requires_single_arm_coordination:got_{coordination_mode}"
            )
        if primary_arm_side != "unknown" or primary_arm_confidence != 0.0:
            raise ActionPlanValidationError(
                "motion_detected_false_requires_unknown_arm_with_zero_confidence"
            )
        return

    if not steps:
        raise ActionPlanValidationError("motion_detected_true_requires_non_empty_steps")

    # Handoff steps are ONLY allowed under coordination_mode == "bimanual_handoff"
    if coordination_mode != "bimanual_handoff" and any(st.action_primitive == "bimanual_handoff" for st in steps):
        raise ActionPlanValidationError(
            f"bimanual_handoff_step_forbids_coordination_mode:{coordination_mode}"
        )

    if coordination_mode == "single_arm":
        if len(steps) != 1:
            raise ActionPlanValidationError(f"single_arm_coordination_requires_exactly_1_step:got_{len(steps)}")
        if primary_arm_side == "bimanual":
            raise ActionPlanValidationError("single_arm_coordination_forbids_bimanual_primary_arm")
        st0 = steps[0]
        if st0.arm_side == "bimanual" or st0.secondary_ee_waypoints_3d:
            raise ActionPlanValidationError("single_arm_coordination_forbids_bimanual_step")
        if primary_arm_side in ("left", "right") and st0.arm_side in ("left", "right") and st0.arm_side != primary_arm_side:
            raise ActionPlanValidationError(
                f"single_arm_primary_vs_step_arm_mismatch:primary={primary_arm_side}!=step={st0.arm_side}"
            )
    elif coordination_mode == "bimanual_sync":
        if primary_arm_side != "bimanual":
            raise ActionPlanValidationError("bimanual_sync_requires_primary_arm_side_bimanual")
        if not any(st.arm_side == "bimanual" and len(st.secondary_ee_waypoints_3d) > 0 for st in steps):
            raise ActionPlanValidationError("bimanual_sync_requires_bimanual_step_with_secondary_ee_track")
    elif coordination_mode == "bimanual_handoff":
        if primary_arm_side != "bimanual":
            raise ActionPlanValidationError("bimanual_handoff_requires_primary_arm_side_bimanual")
        handoff_steps = [st for st in steps if st.action_primitive == "bimanual_handoff"]
        if not handoff_steps:
            raise ActionPlanValidationError("bimanual_handoff_requires_bimanual_handoff_step")
        has_dual_track = any(st.arm_side == "bimanual" and len(st.secondary_ee_waypoints_3d) > 0 for st in handoff_steps)
        has_both_sides = {"left", "right"}.issubset({st.arm_side for st in steps})
        if not (has_dual_track or has_both_sides):
            raise ActionPlanValidationError(
                "bimanual_handoff_requires_both_arm_trajectories_or_explicit_left_and_right_steps"
            )
    elif coordination_mode == "sequential_multi_step":
        if len(steps) < 2:
            raise ActionPlanValidationError(
                f"sequential_multi_step_requires_at_least_2_steps:got_{len(steps)}"
            )
        if primary_arm_side in ("left", "right") and all(st.arm_side in ("left", "right") and st.arm_side != primary_arm_side for st in steps):
            raise ActionPlanValidationError(
                f"sequential_primary_arm_never_used:primary={primary_arm_side}"
            )
        eps = 1e-6
        for i in range(1, len(steps)):
            prev_st = steps[i - 1]
            cur_st = steps[i]
            if cur_st.t_approach_norm + eps < prev_st.t_retreat_norm:
                raise ActionPlanValidationError(
                    f"sequential_multi_step_overlap:step_{i}.t_approach_norm({cur_st.t_approach_norm})"
                    f"<step_{i - 1}.t_retreat_norm({prev_st.t_retreat_norm})"
                )
            prev_ee_end = max(
                prev_st.ee_waypoints_3d[-1].t_norm,
                prev_st.secondary_ee_waypoints_3d[-1].t_norm if prev_st.secondary_ee_waypoints_3d else 0.0,
            )
            cur_ee_start = min(
                cur_st.ee_waypoints_3d[0].t_norm,
                cur_st.secondary_ee_waypoints_3d[0].t_norm if cur_st.secondary_ee_waypoints_3d else 1.0,
            )
            if cur_ee_start + eps < prev_ee_end:
                raise ActionPlanValidationError(
                    f"sequential_multi_step_ee_overlap:step_{i}_starts_before_step_{i - 1}_ends"
                )
        last_moving_idx: int | None = None
        last_moving_end = -1.0
        for i, cur_st in enumerate(steps):
            cur_obj_m = _extract_object_motion_interval(cur_st.object_waypoints_3d)
            if cur_obj_m is not None:
                if last_moving_idx is not None and cur_obj_m[0] + EVENT_TIME_TOL + eps < last_moving_end:
                    raise ActionPlanValidationError(
                        f"sequential_multi_step_object_motion_overlap:step_{i}_moves_before_step_{last_moving_idx}_finishes"
                    )
                last_moving_idx = i
                last_moving_end = max(last_moving_end, cur_obj_m[1])


# ---------------------------------------------------------------------------
# Public Validation & Dirfd-Anchored Safe File I/O API
# ---------------------------------------------------------------------------
def validate_action_plan(
    raw: Mapping[str, Any] | ActionPlan,
    *,
    expected_video_sha256: str | None = None,
    expected_scene_sha256: str | None = None,
) -> ActionPlan:
    """Strictly validate an ActionPlan dict or dataclass instance without type coercion (fail-closed)."""
    raw_obj = _unwrap_dataclasses_preserving_types(raw, max_depth=MAX_JSON_DEPTH)
    _assert_recursive_finite_and_depth(raw_obj, max_depth=MAX_JSON_DEPTH)

    if not isinstance(raw_obj, Mapping):
        raise ActionPlanValidationError(f"action_plan_must_be_object:got_{type(raw_obj).__name__}")

    extra = set(raw_obj.keys()) - _TOP_LEVEL_KEYS
    if extra:
        raise ActionPlanValidationError(f"action_plan_unknown_keys:{sorted(extra)}")
    missing = _TOP_LEVEL_KEYS - set(raw_obj.keys())
    if missing:
        raise ActionPlanValidationError(f"action_plan_missing_keys:{sorted(missing)}")

    schema_ver = _require_enum(raw_obj["schema_version"], SUPPORTED_SCHEMA_VERSIONS, "schema_version")
    src_vid_sha = _require_sha256(raw_obj["source_video_sha256"], "source_video_sha256")
    scene_sha = _require_sha256(raw_obj["scene_sha256"], "scene_sha256")

    if expected_video_sha256 is not None:
        exp_v = _require_sha256(expected_video_sha256, "expected_video_sha256")
        if src_vid_sha != exp_v:
            raise ActionPlanValidationError(
                f"source_video_sha256_mismatch:plan={src_vid_sha}!=expected={exp_v}"
            )
    if expected_scene_sha256 is not None:
        exp_s = _require_sha256(expected_scene_sha256, "expected_scene_sha256")
        if scene_sha != exp_s:
            raise ActionPlanValidationError(
                f"scene_sha256_mismatch:plan={scene_sha}!=expected={exp_s}"
            )

    cam_raw = raw_obj["camera_name"]
    if not isinstance(cam_raw, str) or _SAFE_CAMERA_NAME_RE.fullmatch(cam_raw) is None:
        raise ActionPlanValidationError(f"camera_name_invalid:{cam_raw!r}")

    fps = _require_finite_float(raw_obj["fps"], "fps", strictly_greater_than=0.0, max_val=MAX_FPS)
    duration_s = _require_finite_float(
        raw_obj["duration_s"], "duration_s", strictly_greater_than=0.0, max_val=MAX_DURATION_S
    )
    motion_detected = _require_strict_bool(raw_obj["motion_detected"], "motion_detected")
    coordination_mode = _require_enum(raw_obj["coordination_mode"], VALID_COORDINATION_MODES, "coordination_mode")
    primary_arm_side = _require_enum(raw_obj["primary_arm_side"], VALID_PRIMARY_ARM_SIDES, "primary_arm_side")
    primary_arm_confidence = _require_finite_float(
        raw_obj["primary_arm_confidence"], "primary_arm_confidence", min_val=0.0, max_val=1.0
    )
    tracker_backend = _require_enum(raw_obj["tracker_backend"], VALID_TRACKER_BACKENDS, "tracker_backend")

    steps_raw = raw_obj["steps"]
    if not isinstance(steps_raw, (list, tuple)):
        raise ActionPlanValidationError(f"steps_must_be_list:got_{type(steps_raw).__name__}")
    if len(steps_raw) > MAX_STEPS:
        raise ActionPlanValidationError(f"too_many_steps:{len(steps_raw)}>{MAX_STEPS}")

    steps = tuple(_validate_step(st, expected_index=i) for i, st in enumerate(steps_raw))
    _validate_plan_coordination(
        motion_detected=motion_detected,
        coordination_mode=coordination_mode,
        primary_arm_side=primary_arm_side,
        primary_arm_confidence=primary_arm_confidence,
        steps=steps,
    )

    return ActionPlan(
        schema_version=schema_ver,
        source_video_sha256=src_vid_sha,
        scene_sha256=scene_sha,
        camera_name=cam_raw,
        fps=fps,
        duration_s=duration_s,
        motion_detected=motion_detected,
        coordination_mode=coordination_mode,
        primary_arm_side=primary_arm_side,
        primary_arm_confidence=primary_arm_confidence,
        tracker_backend=tracker_backend,
        steps=steps,
    )


def _open_parent_dirfd_nofollow(target: Path, *, create_missing: bool = False) -> tuple[int, str]:
    """Walk raw path components via O_DIRECTORY|O_NOFOLLOW dirfds; rejects `..` and symlink ancestors."""
    raw_str = str(target)
    raw_parts = Path(raw_str).parts
    if ".." in raw_parts:
        raise ActionPlanValidationError(f"path_traversal_dotdot_rejected:{raw_str}")
    if not target.is_absolute():
        cwd_parts = Path(os.getcwd()).parts
        if ".." in cwd_parts:
            raise ActionPlanValidationError("cwd_contains_dotdot")
        full_parts = cwd_parts + tuple(p for p in raw_parts if p not in ("", "."))
    else:
        full_parts = tuple(p for p in raw_parts if p not in ("", "."))
    if len(full_parts) < 2:
        raise ActionPlanValidationError(f"invalid_path:{raw_str}")
    leaf_name = full_parts[-1]
    if not leaf_name or leaf_name in (".", "..") or "/" in leaf_name:
        raise ActionPlanValidationError(f"invalid_filename:{raw_str}")

    parent_parts = full_parts[:-1]
    dir_flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_CLOEXEC", 0)
    step_flags = dir_flags | getattr(os, "O_NOFOLLOW", 0)

    cur_fd: int | None = None
    cur_path = Path(parent_parts[0])
    try:
        cur_fd = os.open(str(cur_path), dir_flags)
        for seg in parent_parts[1:]:
            cur_path = cur_path / seg
            try:
                nxt_fd = os.open(seg, step_flags, dir_fd=cur_fd)
            except FileNotFoundError:
                if not create_missing:
                    raise
                try:
                    os.mkdir(seg, 0o755, dir_fd=cur_fd)
                except FileExistsError:
                    pass
                try:
                    nxt_fd = os.open(seg, step_flags, dir_fd=cur_fd)
                except OSError as exc:
                    if exc.errno in (errno.ELOOP, errno.ENOTDIR):
                        raise ActionPlanValidationError(f"symlink_or_nondir_ancestor_rejected:{cur_path}") from exc
                    raise
            except OSError as exc:
                if exc.errno in (errno.ELOOP, errno.ENOTDIR):
                    raise ActionPlanValidationError(f"symlink_or_nondir_ancestor_rejected:{cur_path}") from exc
                raise
            os.close(cur_fd)
            cur_fd = nxt_fd
        out_fd = cur_fd
        cur_fd = None
        return out_fd, leaf_name
    finally:
        if cur_fd is not None:
            try:
                os.close(cur_fd)
            except OSError:
                pass


def _read_regular_file_bounded(path: Path, max_bytes: int) -> bytes:
    """Dirfd-anchored, O_NONBLOCK + O_NOFOLLOW bounded read (immune to FIFO hangs and symlink swaps)."""
    parent_fd, leaf_name = _open_parent_dirfd_nofollow(path, create_missing=False)
    open_flags = (
        os.O_RDONLY
        | getattr(os, "O_NONBLOCK", 0)
        | getattr(os, "O_NOFOLLOW", 0)
        | getattr(os, "O_CLOEXEC", 0)
    )
    fd: int | None = None
    try:
        try:
            fd = os.open(leaf_name, open_flags, dir_fd=parent_fd)
        except OSError as exc:
            if exc.errno == errno.ELOOP:
                raise ActionPlanValidationError(f"load_refuses_symlink:{path}") from exc
            if exc.errno == errno.ENOENT:
                raise FileNotFoundError(f"File not found: {path}") from exc
            if exc.errno == errno.ENXIO:
                raise ActionPlanValidationError(f"not_regular_file:{path}") from exc
            raise
    finally:
        os.close(parent_fd)

    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise ActionPlanValidationError(f"not_regular_file:{path}")
        if st.st_size > max_bytes:
            raise ActionPlanValidationError(f"action_plan_file_too_large:{st.st_size}>{max_bytes}")
        chunks: list[bytes] = []
        total = 0
        while True:
            chunk = os.read(fd, min(1 << 20, max_bytes + 1 - total))
            if not chunk:
                break
            total += len(chunk)
            if total > max_bytes:
                raise ActionPlanValidationError(f"action_plan_file_too_large:{total}>{max_bytes}")
            chunks.append(chunk)
        return b"".join(chunks)
    finally:
        os.close(fd)


def load_action_plan(
    path: Path | str,
    *,
    expected_video_sha256: str | None = None,
    expected_scene_sha256: str | None = None,
    max_bytes: int = MAX_JSON_BYTES,
) -> ActionPlan:
    """Load and fail-closed validate an ActionPlan JSON file (FIFO-safe, symlink-safe, bounded)."""
    p = Path(path)
    raw_bytes = _read_regular_file_bounded(p, max_bytes=max_bytes)
    raw_obj = _loads_json_strict(raw_bytes, "action_plan")
    return validate_action_plan(
        raw_obj,
        expected_video_sha256=expected_video_sha256,
        expected_scene_sha256=expected_scene_sha256,
    )


def save_action_plan(
    plan: ActionPlan | Mapping[str, Any],
    path: Path | str,
    *,
    expected_video_sha256: str | None = None,
    expected_scene_sha256: str | None = None,
    max_bytes: int = MAX_JSON_BYTES,
) -> Path:
    """Validate and dirfd-anchored atomically write an ActionPlan JSON file (`allow_nan=False`)."""
    p = Path(path)
    validated = validate_action_plan(
        plan,
        expected_video_sha256=expected_video_sha256,
        expected_scene_sha256=expected_scene_sha256,
    )
    payload = (json.dumps(validated.to_dict(), indent=2, allow_nan=False) + "\n").encode("utf-8")
    if len(payload) > max_bytes:
        raise ActionPlanValidationError(f"serialized_action_plan_too_large:{len(payload)}>{max_bytes}")

    parent_fd, leaf_name = _open_parent_dirfd_nofollow(p, create_missing=True)
    tmp_name: str | None = None
    try:
        try:
            leaf_st = os.lstat(leaf_name, dir_fd=parent_fd)
        except FileNotFoundError:
            leaf_st = None
        if leaf_st is not None:
            if stat.S_ISLNK(leaf_st.st_mode):
                raise ActionPlanValidationError(f"save_action_plan_refuses_symlink:{p}")
            if stat.S_ISDIR(leaf_st.st_mode):
                raise ActionPlanValidationError(f"save_action_plan_refuses_directory:{p}")

        fd = -1
        create_flags = (
            os.O_WRONLY
            | os.O_CREAT
            | os.O_EXCL
            | getattr(os, "O_NOFOLLOW", 0)
            | getattr(os, "O_CLOEXEC", 0)
        )
        for _ in range(32):
            cand = f".{leaf_name}.tmp_{secrets.token_hex(6)}"
            try:
                fd = os.open(cand, create_flags, 0o644, dir_fd=parent_fd)
                tmp_name = cand
                break
            except FileExistsError:
                continue
        if fd < 0 or tmp_name is None:
            raise OSError("failed_to_allocate_temp_file")

        try:
            fobj = os.fdopen(fd, "wb")
        except Exception:
            os.close(fd)
            raise
        with fobj:
            fobj.write(payload)
            fobj.flush()

        try:
            leaf_st2 = os.lstat(leaf_name, dir_fd=parent_fd)
        except FileNotFoundError:
            leaf_st2 = None
        if leaf_st2 is not None:
            if stat.S_ISLNK(leaf_st2.st_mode):
                raise ActionPlanValidationError(f"save_action_plan_refuses_symlink:{p}")
            if stat.S_ISDIR(leaf_st2.st_mode):
                raise ActionPlanValidationError(f"save_action_plan_refuses_directory:{p}")

        os.replace(tmp_name, leaf_name, src_dir_fd=parent_fd, dst_dir_fd=parent_fd)
        tmp_name = None
    finally:
        if tmp_name is not None:
            try:
                os.unlink(tmp_name, dir_fd=parent_fd)
            except OSError:
                pass
        os.close(parent_fd)
    return p


# ---------------------------------------------------------------------------
# Zero-Oracle Fallback Synthesis from v2.6 Stage 4 + Validated Stage 4b
# ---------------------------------------------------------------------------
def _opt_finite_float(val: Any) -> float | None:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        return None
    try:
        fv = float(val)
    except OverflowError:
        return None
    return fv if math.isfinite(fv) else None


def _clamp(val: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, float(val)))


def _has_affirmative_container_text(text: str) -> bool:
    if not text:
        return False
    for clause in _CLAUSE_BOUNDARY_RE.split(text):
        c = clause.strip()
        if not c:
            continue
        if _CONTAINER_INTERIOR_RE.search(c) and not _CLAUSE_NEGATION_RE.search(c):
            return True
    return False


def _detect_container_target(obj: Mapping[str, Any], global_action: str) -> bool:
    if obj.get("in_container") is True:
        return True
    for k in ("destination_container", "container_bbox", "target_container"):
        v = obj.get(k)
        if v is True or (isinstance(v, (dict, list, tuple)) and len(v) > 0) or (
            isinstance(v, str) and v.strip().lower() not in ("", "false", "none", "null", "0")
        ):
            return True
    ch_m = _opt_finite_float(obj.get("container_height_m"))
    if ch_m is not None and ch_m >= 0.012:
        return True
    sem = str(obj.get("semantic_action") or "").strip()
    if sem:
        return _has_affirmative_container_text(sem)
    return _has_affirmative_container_text(global_action)


def _require_xyz3(raw: Any, field: str) -> tuple[float, float, float]:
    if not isinstance(raw, (list, tuple)) or len(raw) != 3:
        raise ActionPlanValidationError(f"{field}_must_be_len3_sequence")
    return (
        _require_finite_float(raw[0], f"{field}[0]", min_val=-MAX_COORD_ABS_M, max_val=MAX_COORD_ABS_M),
        _require_finite_float(raw[1], f"{field}[1]", min_val=-MAX_COORD_ABS_M, max_val=MAX_COORD_ABS_M),
        _require_finite_float(raw[2], f"{field}[2]", min_val=-MAX_COORD_ABS_M, max_val=MAX_COORD_ABS_M),
    )


def _px_to_uv_norm(px_raw: Any, ref_w: float, ref_h: float, fallback: tuple[float, float]) -> tuple[float, float]:
    if not isinstance(px_raw, (list, tuple)) or len(px_raw) != 2:
        return fallback
    u_px = _opt_finite_float(px_raw[0])
    v_px = _opt_finite_float(px_raw[1])
    if u_px is None or v_px is None or ref_w <= 0.0 or ref_h <= 0.0:
        return fallback
    return (_clamp(u_px / ref_w, 0.0, 1.0), _clamp(v_px / ref_h, 0.0, 1.0))


def _lerp3(a: tuple[float, float, float], b: tuple[float, float, float], alpha: float) -> tuple[float, float, float]:
    t = _clamp(alpha, 0.0, 1.0)
    return (
        a[0] + (b[0] - a[0]) * t,
        a[1] + (b[1] - a[1]) * t,
        a[2] + (b[2] - a[2]) * t,
    )


def _lerp2(a: tuple[float, float], b: tuple[float, float], alpha: float) -> tuple[float, float]:
    t = _clamp(alpha, 0.0, 1.0)
    return (
        _clamp(a[0] + (b[0] - a[0]) * t, 0.0, 1.0),
        _clamp(a[1] + (b[1] - a[1]) * t, 0.0, 1.0),
    )


def _sample_uv_polyline(pts: list[tuple[float, float]], frac: float) -> tuple[float, float]:
    """Piecewise-linear resample of a 2D UV polyline at normalized arc fraction `frac in [0, 1]`."""
    f = _clamp(frac, 0.0, 1.0)
    n = len(pts)
    if n == 1:
        return pts[0]
    pos = f * float(n - 1)
    idx = min(n - 2, int(math.floor(pos)))
    local = pos - float(idx)
    return _lerp2(pts[idx], pts[idx + 1], local)


def _resolve_sha_with_conflict_check(
    explicit: str | None,
    candidates: list[tuple[str, Any]],
    field_name: str,
) -> str:
    resolved: str | None = None
    if explicit is not None:
        resolved = _require_sha256(explicit, field_name)
    for src_label, cand in candidates:
        if cand is None or cand == "":
            continue
        if isinstance(cand, str) and _HEX64_RE.fullmatch(cand) is not None:
            norm = cand.lower()
            if resolved is None:
                resolved = norm
            elif resolved != norm:
                raise ActionPlanValidationError(
                    f"{field_name}_conflict_with_{src_label}:{resolved}!={norm}"
                )
        else:
            raise ActionPlanValidationError(f"{field_name}_invalid_in_{src_label}:{cand!r}")
    if resolved is None:
        raise ActionPlanValidationError(f"{field_name}_missing_in_fallback_synthesis")
    return resolved


def _validate_stage4b_sidecar(traj_obj: Mapping[str, Any]) -> dict[str, Any]:
    """Strictly validate Stage 4b `stage4_video_trajectory.json` schema, aliases, types, and full path list."""
    schema_ver = traj_obj.get("schema_version")
    if not isinstance(schema_ver, str) or schema_ver not in SUPPORTED_STAGE4B_SCHEMA_VERSIONS:
        raise ActionPlanValidationError(
            f"trajectory_unsupported_schema_version:{schema_ver!r}:supported={sorted(SUPPORTED_STAGE4B_SCHEMA_VERSIONS)}"
        )

    motion_detected = _require_strict_bool(traj_obj.get("motion_detected"), "trajectory.motion_detected")
    object_transport = _require_strict_bool(
        traj_obj.get("object_transport_detected"), "trajectory.object_transport_detected"
    )

    arm_side_raw = traj_obj.get("active_arm_side")
    if not isinstance(arm_side_raw, str) or arm_side_raw.strip().lower() not in _STAGE4B_VALID_ARM_SIDES:
        raise ActionPlanValidationError(f"trajectory_invalid_active_arm_side:{arm_side_raw!r}")
    arm_side = arm_side_raw.strip().lower()
    arm_conf = _require_finite_float(
        traj_obj.get("active_arm_confidence"), "trajectory.active_arm_confidence", min_val=0.0, max_val=1.0
    )

    prim_raw = traj_obj.get("action_primitive")
    if not isinstance(prim_raw, str) or prim_raw.strip().lower() not in _STAGE4B_VALID_PRIMITIVES:
        raise ActionPlanValidationError(f"trajectory_invalid_action_primitive:{prim_raw!r}")
    prim = prim_raw.strip().lower()
    prim_conf = _require_finite_float(
        traj_obj.get("primitive_confidence"), "trajectory.primitive_confidence", min_val=0.0, max_val=1.0
    )

    if not motion_detected and (object_transport or prim in ("lift_and_place", "planar_push")):
        raise ActionPlanValidationError(
            f"trajectory_inconsistent:motion_detected=False_conflicts_with_transport={object_transport}_prim={prim}"
        )
    if prim == "static_no_motion" and object_transport:
        raise ActionPlanValidationError(
            "trajectory_inconsistent:static_no_motion_conflicts_with_object_transport_detected=True"
        )

    vmeta = traj_obj.get("video_meta")
    if not isinstance(vmeta, Mapping):
        raise ActionPlanValidationError("trajectory_missing_video_meta")
    sha_aliases: list[str] = []
    for k in ("source_video_sha256", "source_sha256"):
        if k in vmeta and vmeta[k] is not None and vmeta[k] != "":
            sha_aliases.append(_require_sha256(vmeta[k], f"trajectory.video_meta.{k}"))
    if not sha_aliases:
        raise ActionPlanValidationError("trajectory_missing_video_meta_sha256")
    if len(sha_aliases) == 2 and sha_aliases[0] != sha_aliases[1]:
        raise ActionPlanValidationError(
            f"trajectory_conflicting_video_sha256_aliases:{sha_aliases[0]}!={sha_aliases[1]}"
        )
    traj_vid_sha = sha_aliases[0]

    fps_val: float | None = None
    if vmeta.get("fps") is not None:
        fps_val = _require_finite_float(vmeta["fps"], "trajectory.video_meta.fps", strictly_greater_than=0.0, max_val=MAX_FPS)
    dur_val: float | None = None
    if vmeta.get("duration_s") is not None:
        dur_val = _require_finite_float(
            vmeta["duration_s"], "trajectory.video_meta.duration_s", strictly_greater_than=0.0, max_val=MAX_DURATION_S
        )
    w_val = _require_finite_float(vmeta["width"], "trajectory.video_meta.width", strictly_greater_than=0.0) if vmeta.get("width") is not None else None
    h_val = _require_finite_float(vmeta["height"], "trajectory.video_meta.height", strictly_greater_than=0.0) if vmeta.get("height") is not None else None

    arc_ratio = 0.0
    if traj_obj.get("arc_height_ratio") is not None:
        arc_ratio = _require_finite_float(traj_obj["arc_height_ratio"], "trajectory.arc_height_ratio", min_val=0.0)

    active_win: tuple[float, float] | None = None
    if traj_obj.get("active_window_frac") is not None:
        aw = traj_obj["active_window_frac"]
        if not isinstance(aw, (list, tuple)) or len(aw) != 2:
            raise ActionPlanValidationError("trajectory_invalid_active_window_frac")
        a0 = _require_finite_float(aw[0], "trajectory.active_window_frac[0]", min_val=0.0, max_val=1.0)
        a1 = _require_finite_float(aw[1], "trajectory.active_window_frac[1]", min_val=0.0, max_val=1.0)
        if a1 < a0:
            raise ActionPlanValidationError(f"trajectory_non_monotonic_active_window_frac:{a1}<{a0}")
        active_win = (a0, a1)

    path_uv: list[tuple[float, float]] = []
    if traj_obj.get("path_uv_6pt") is not None:
        raw_p6 = traj_obj["path_uv_6pt"]
        if not isinstance(raw_p6, list):
            raise ActionPlanValidationError("trajectory_path_uv_6pt_must_be_list")
        if len(raw_p6) > MAX_STAGE4B_PATH_POINTS:
            raise ActionPlanValidationError(
                f"trajectory_path_uv_6pt_too_long:{len(raw_p6)}>{MAX_STAGE4B_PATH_POINTS}"
            )
        for idx, pt in enumerate(raw_p6):
            if not isinstance(pt, (list, tuple)) or len(pt) != 2:
                raise ActionPlanValidationError(f"trajectory_path_uv_6pt[{idx}]_must_be_len2")
            u_f = _require_finite_float(pt[0], f"trajectory.path_uv_6pt[{idx}][0]", min_val=0.0, max_val=1.0)
            v_f = _require_finite_float(pt[1], f"trajectory.path_uv_6pt[{idx}][1]", min_val=0.0, max_val=1.0)
            path_uv.append((u_f, v_f))

    return {
        "motion_detected": motion_detected,
        "object_transport_detected": object_transport,
        "active_arm_side": arm_side,
        "active_arm_confidence": arm_conf,
        "action_primitive": prim,
        "primitive_confidence": prim_conf,
        "arc_height_ratio": arc_ratio,
        "active_window_frac": active_win,
        "path_uv_6pt": path_uv,
        "source_video_sha256": traj_vid_sha,
        "fps": fps_val,
        "duration_s": dur_val,
        "width": w_val,
        "height": h_val,
    }


def _compute_step_schedule_windows(
    valid_objs: list[tuple[int, Mapping[str, Any], tuple[float, float, float], tuple[float, float, float], float | None]],
    stage4b_window: tuple[float, float] | None,
) -> tuple[
    list[tuple[int, Mapping[str, Any], tuple[float, float, float], tuple[float, float, float], float | None]],
    list[tuple[float, float, float, float]],
]:
    """Order steps by observed video timing and return `(ordered_objs, [(w0, t_grasp, t_rel, w1), ...])`.

    Validates and preserves EVERY observed `active_window_frac` and `first_change_frame_frac` across both
    single-object and multi-object plans; rejects insufficient horizons or contradictory timing combinations.
    """
    min_horizon = 1e-4
    n_steps = len(valid_objs)

    if stage4b_window is not None:
        a0, a1 = stage4b_window
        req_span = float(n_steps) * min_horizon
        if (a1 - a0) < req_span:
            raise ActionPlanValidationError(
                f"insufficient_active_window_span:{a1}-{a0}<{req_span:g}"
            )

    if n_steps == 1:
        fc = valid_objs[0][4]
        if fc is not None and (1.0 - fc) < min_horizon:
            raise ActionPlanValidationError(f"insufficient_remaining_horizon:first_change_frame_frac={fc}")
        if stage4b_window is not None:
            a0, a1 = stage4b_window
            if fc is not None:
                if fc < a0 - EVENT_TIME_TOL - 1e-6 or fc > a1 - min_horizon + 1e-9:
                    raise ActionPlanValidationError(
                        f"conflicting_observed_timings:first_change_frame_frac={fc}_outside_active_window=[{a0},{a1}]"
                    )
                t_start = min(a0, fc)
                lead = min(0.05, 0.5 * t_start)
                tail = min(0.05, 0.5 * (1.0 - a1))
                w0 = round(_clamp(t_start - lead, 0.0, fc), 6)
                w1 = round(_clamp(a1 + tail, a1, 1.0), 6)
                return valid_objs, [(w0, round(fc, 6), round(a1, 6), w1)]
            lead = min(0.05, 0.5 * a0)
            tail = min(0.05, 0.5 * (1.0 - a1))
            w0 = round(_clamp(a0 - lead, 0.0, a0), 6)
            w1 = round(_clamp(a1 + tail, a1, 1.0), 6)
            return valid_objs, [(w0, round(a0, 6), round(a1, 6), w1)]
        if fc is not None:
            t_g = round(fc, 6)
            lead = min(0.05, 0.5 * t_g)
            w0 = round(max(0.0, t_g - lead), 6)
            rem = 1.0 - t_g
            t_r = round(_clamp(t_g + 0.78 * rem, t_g, 1.0), 6)
            return valid_objs, [(w0, t_g, t_r, 1.0)]
        return valid_objs, [(0.0, 0.30, 0.82, 1.0)]

    has_any_fc = any(v[4] is not None for v in valid_objs)
    has_all_fc = all(v[4] is not None for v in valid_objs)
    if has_any_fc and not has_all_fc:
        raise ActionPlanValidationError("partial_first_change_frame_frac_unsupported_in_multi_step")

    if has_all_fc:
        ordered = sorted(valid_objs, key=lambda item: (float(item[4]), item[0]))  # type: ignore[arg-type]
        obs = [float(item[4]) for item in ordered]  # type: ignore[arg-type]
        if (1.0 - obs[-1]) < min_horizon:
            raise ActionPlanValidationError(f"insufficient_remaining_horizon:first_change_frame_frac={obs[-1]}")
        for i in range(1, n_steps):
            if obs[i] - obs[i - 1] < 0.02:
                raise ActionPlanValidationError(
                    f"overlapping_observed_step_timings:idx={i}:{obs[i]}-{obs[i - 1]}<0.02"
                )
        if stage4b_window is not None:
            a0, a1 = stage4b_window
            if obs[0] < a0 - EVENT_TIME_TOL - 1e-6 or obs[-1] > a1 - min_horizon + 1e-9:
                raise ActionPlanValidationError(
                    f"conflicting_observed_timings:first_change_range=[{obs[0]},{obs[-1]}]_outside_active_window=[{a0},{a1}]"
                )
        windows: list[tuple[float, float, float, float]] = []
        for i in range(n_steps):
            t_g = round(obs[i], 6)
            prev_end = windows[-1][3] if i > 0 else 0.0
            next_start = obs[i + 1] if (i + 1 < n_steps) else 1.0
            lead = min(0.03, 0.5 * max(0.0, t_g - prev_end))
            w0 = round(max(prev_end, t_g - lead), 6)
            if i + 1 < n_steps:
                w1 = round(
                    max(t_g + min_horizon, next_start - min(0.015, 0.15 * max(0.0, next_start - t_g))),
                    6,
                )
                w1 = min(1.0, max(w1, t_g))
                rem = max(0.0, w1 - t_g)
                t_r = round(_clamp(t_g + 0.78 * rem, t_g, w1), 6)
            elif stage4b_window is not None:
                a1 = stage4b_window[1]
                t_r = round(a1, 6)
                tail = min(0.03, 0.5 * (1.0 - a1))
                w1 = round(_clamp(a1 + tail, a1, 1.0), 6)
            else:
                w1 = 1.0
                rem = max(0.0, w1 - t_g)
                t_r = round(_clamp(t_g + 0.78 * rem, t_g, w1), 6)
            windows.append((w0, t_g, t_r, w1))
        return ordered, windows

    if stage4b_window is not None:
        a0, a1 = stage4b_window
        sub_span = (a1 - a0) / float(n_steps)
        windows = []
        for i in range(n_steps):
            s0 = a0 + float(i) * sub_span
            s1 = a1 if (i == n_steps - 1) else (a0 + float(i + 1) * sub_span)
            if i == 0:
                lead = min(0.03, 0.5 * a0)
                w0 = round(_clamp(a0 - lead, 0.0, a0), 6)
                t_g = round(a0, 6)
            else:
                w0 = round(s0, 6)
                t_g = round(_clamp(s0 + 0.15 * sub_span, s0, s1), 6)
            if i == n_steps - 1:
                tail = min(0.03, 0.5 * (1.0 - a1))
                t_r = round(a1, 6)
                w1 = round(_clamp(a1 + tail, a1, 1.0), 6)
            else:
                t_r = round(_clamp(s1 - 0.15 * sub_span, t_g, s1), 6)
                w1 = round(s1, 6)
            windows.append((w0, t_g, t_r, w1))
        return valid_objs, windows

    windows = []
    for i in range(n_steps):
        w0 = round(float(i) / float(n_steps), 6)
        w1 = round(float(i + 1) / float(n_steps), 6)
        span = w1 - w0
        windows.append((w0, round(w0 + 0.30 * span, 6), round(w0 + 0.82 * span, 6), w1))
    return valid_objs, windows


def _build_coupled_ee_and_obj_tracks(
    *,
    src_xyz: tuple[float, float, float],
    dst_xyz: tuple[float, float, float],
    src_uv: tuple[float, float],
    dst_uv: tuple[float, float],
    path_uv_6pt: list[tuple[float, float]],
    mode: str,
    peak_lift: float,
    grasp_offset_z: float,
    w0: float,
    t_grasp: float,
    t_rel: float,
    w1: float,
    wp_conf: float,
    secondary_offset_xyz: tuple[float, float, float] | None = None,
    secondary_src_uv: tuple[float, float] | None = None,
    secondary_dst_uv: tuple[float, float] | None = None,
) -> tuple[dict[str, float], list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Generate ONE shared object keyframe timeline and derive BOTH primary & secondary held EE poses from it.

    Modes:
      - `"contact_slide"`: planar push or wiping — linear surface glide from `src_xyz` to `dst_xyz` (zero lift).
      - `"articulate_linear"`: local 3D articulation directly along `src_xyz -> dst_xyz` with peak timing
        derived from the emitted object Z trajectory (t_release on ascent, t_grasp on descent).
      - `"lift_transport"`: vertical lift above `src_xyz`, carry across exact apex `src_z + peak_lift`, lower to `dst_xyz`.
    """

    def _r3(x: float, y: float, z: float) -> list[float]:
        return [
            round(_clamp(x, -MAX_COORD_ABS_M, MAX_COORD_ABS_M), 6),
            round(_clamp(y, -MAX_COORD_ABS_M, MAX_COORD_ABS_M), 6),
            round(_clamp(z, -MAX_COORD_ABS_M, MAX_COORD_ABS_M), 6),
        ]

    def _r2(uv: tuple[float, float]) -> list[float]:
        return [round(_clamp(uv[0], 0.0, 1.0), 6), round(_clamp(uv[1], 0.0, 1.0), 6)]

    pre_span = max(0.0, t_grasp - w0)
    act_span = max(0.0, t_rel - t_grasp)
    post_span = max(0.0, w1 - t_rel)

    t_app = round(_clamp(w0 + 0.25 * pre_span, w0, t_grasp), 6)
    t_pre_g = round(_clamp(w0 + 0.65 * pre_span, t_app, t_grasp), 6)
    t_g = round(_clamp(t_grasp, t_pre_g, 1.0), 6)
    t_25 = round(_clamp(t_g + 0.25 * act_span, t_g, t_rel), 6)
    t_50 = round(_clamp(t_g + 0.50 * act_span, t_25, t_rel), 6)
    t_75 = round(_clamp(t_g + 0.75 * act_span, t_50, t_rel), 6)
    t_r = round(_clamp(t_rel, t_75, w1), 6)
    t_ret = round(_clamp(t_r + 0.75 * post_span, t_r, w1), 6)

    def _uv_at(frac: float) -> tuple[float, float]:
        if len(path_uv_6pt) >= 2:
            return _sample_uv_polyline(path_uv_6pt, frac)
        return _lerp2(src_uv, dst_uv, frac)

    # 1. Build the SINGLE authoritative held-object keyframes & derive true peak timing from emitted Z!
    mid_xy = (0.5 * (src_xyz[0] + dst_xyz[0]), 0.5 * (src_xyz[1] + dst_xyz[1]))
    dz = dst_xyz[2] - src_xyz[2]
    if mode == "contact_slide":
        held_obj_pts: list[tuple[float, str, tuple[float, float, float], tuple[float, float]]] = [
            (t_g, "grasp", src_xyz, _uv_at(0.0)),
            (t_25, "lift", _lerp3(src_xyz, dst_xyz, 0.25), _uv_at(0.25)),
            (t_50, "carry", _lerp3(src_xyz, dst_xyz, 0.50), _uv_at(0.50)),
            (t_75, "pre_place", _lerp3(src_xyz, dst_xyz, 0.75), _uv_at(0.75)),
            (t_r, "release", dst_xyz, _uv_at(1.0)),
        ]
        t_lift_peak_actual = t_50
        apex_obj_z = max(src_xyz[2], dst_xyz[2])
    elif mode == "articulate_linear":
        if dz > 1e-6:
            # Continuous upward articulation: peak Z is reached at release (t_r)
            held_obj_pts = [
                (t_g, "grasp", src_xyz, _uv_at(0.0)),
                (t_25, "lift", _lerp3(src_xyz, dst_xyz, 0.25), _uv_at(0.25)),
                (t_50, "lift", _lerp3(src_xyz, dst_xyz, 0.50), _uv_at(0.50)),
                (t_75, "lift", _lerp3(src_xyz, dst_xyz, 0.75), _uv_at(0.75)),
                (t_r, "release", dst_xyz, _uv_at(1.0)),
            ]
            t_lift_peak_actual = t_r
        elif dz < -1e-6:
            # Continuous downward articulation: peak Z is at grasp (t_g)
            held_obj_pts = [
                (t_g, "grasp", src_xyz, _uv_at(0.0)),
                (t_25, "carry", _lerp3(src_xyz, dst_xyz, 0.25), _uv_at(0.25)),
                (t_50, "pre_place", _lerp3(src_xyz, dst_xyz, 0.50), _uv_at(0.50)),
                (t_75, "pre_place", _lerp3(src_xyz, dst_xyz, 0.75), _uv_at(0.75)),
                (t_r, "release", dst_xyz, _uv_at(1.0)),
            ]
            t_lift_peak_actual = t_g
        else:
            # Flat horizontal articulation
            held_obj_pts = [
                (t_g, "grasp", src_xyz, _uv_at(0.0)),
                (t_25, "lift", _lerp3(src_xyz, dst_xyz, 0.25), _uv_at(0.25)),
                (t_50, "carry", _lerp3(src_xyz, dst_xyz, 0.50), _uv_at(0.50)),
                (t_75, "pre_place", _lerp3(src_xyz, dst_xyz, 0.75), _uv_at(0.75)),
                (t_r, "release", dst_xyz, _uv_at(1.0)),
            ]
            t_lift_peak_actual = t_50
        apex_obj_z = max(src_xyz[2], dst_xyz[2])
    else:
        apex_obj_z = max(src_xyz[2] + peak_lift, dst_xyz[2])
        lift_obj_z = src_xyz[2] + 0.65 * (apex_obj_z - src_xyz[2])
        pre_place_obj_z = dst_xyz[2] + 0.65 * max(0.0, apex_obj_z - dst_xyz[2])
        held_obj_pts = [
            (t_g, "grasp", src_xyz, _uv_at(0.0)),
            (t_25, "lift", (src_xyz[0], src_xyz[1], lift_obj_z), _uv_at(0.25)),
            (t_50, "carry", (mid_xy[0], mid_xy[1], apex_obj_z), _uv_at(0.50)),
            (t_75, "pre_place", (dst_xyz[0], dst_xyz[1], pre_place_obj_z), _uv_at(0.75)),
            (t_r, "release", dst_xyz, _uv_at(1.0)),
        ]
        t_lift_peak_actual = t_50

    # 2. Emit object_waypoints_3d directly from the shared held keyframes (+ stationary anchor at w0)
    obj_wps: list[dict[str, Any]] = []
    if w0 < t_g:
        obj_wps.append({
            "t_norm": round(w0, 6),
            "xyz_m": _r3(*src_xyz),
            "uv_norm": _r2(_uv_at(0.0)),
            "confidence": wp_conf,
        })
    for t_k, _ph, xyz_k, uv_k in held_obj_pts:
        obj_wps.append({
            "t_norm": t_k,
            "xyz_m": _r3(*xyz_k),
            "uv_norm": _r2(uv_k),
            "confidence": wp_conf,
        })

    # 3. Helper deriving an EE track directly from the authoritative held_obj_pts + constant contact offset
    is_contact = mode == "contact_slide"

    def _derive_ee_track(
        offset_xyz: tuple[float, float, float],
        uv_fn: Any,
    ) -> list[dict[str, Any]]:
        ox, oy, oz = offset_xyz
        hover_z = max(src_xyz[2], dst_xyz[2], apex_obj_z) + oz + 0.06
        track: list[dict[str, Any]] = [
            {
                "t_norm": t_app,
                "phase": "approach",
                "xyz_m": _r3(src_xyz[0] + ox, src_xyz[1] + oy, hover_z + 0.03),
                "uv_norm": _r2(uv_fn(0.0)),
                "grip_state": "open",
                "confidence": wp_conf,
            },
            {
                "t_norm": t_pre_g,
                "phase": "pre_grasp",
                "xyz_m": _r3(src_xyz[0] + ox, src_xyz[1] + oy, hover_z),
                "uv_norm": _r2(uv_fn(0.0)),
                "grip_state": "open",
                "confidence": wp_conf,
            },
        ]
        fracs = (0.0, 0.25, 0.50, 0.75, 1.0)
        for (t_k, ph, xyz_k, _uv_k), fr in zip(held_obj_pts, fracs):
            if ph == "grasp":
                grip = "closing"
            elif ph == "release":
                grip = "closed" if is_contact else "opening"
            else:
                grip = "closed"
            track.append({
                "t_norm": t_k,
                "phase": ph,
                "xyz_m": _r3(xyz_k[0] + ox, xyz_k[1] + oy, xyz_k[2] + oz),
                "uv_norm": _r2(uv_fn(fr)),
                "grip_state": grip,
                "confidence": wp_conf,
            })
        track.append({
            "t_norm": t_ret,
            "phase": "retreat",
            "xyz_m": _r3(dst_xyz[0] + ox, dst_xyz[1] + oy, hover_z),
            "uv_norm": _r2(uv_fn(1.0)),
            "grip_state": "open",
            "confidence": wp_conf,
        })
        return track

    ee_wps = _derive_ee_track((0.0, 0.0, grasp_offset_z), _uv_at)
    sec_ee_wps: list[dict[str, Any]] = []
    if secondary_offset_xyz is not None:
        s_uv0 = secondary_src_uv if secondary_src_uv is not None else src_uv
        s_uv1 = secondary_dst_uv if secondary_dst_uv is not None else dst_uv
        sec_ee_wps = _derive_ee_track(
            (secondary_offset_xyz[0], secondary_offset_xyz[1], secondary_offset_xyz[2] + grasp_offset_z),
            lambda fr: _lerp2(s_uv0, s_uv1, fr),
        )

    timings = {
        "t_approach_norm": t_app,
        "t_grasp_norm": t_g,
        "t_lift_peak_norm": t_lift_peak_actual,
        "t_release_norm": t_r,
        "t_retreat_norm": t_ret,
    }
    return timings, ee_wps, sec_ee_wps, obj_wps


def synthesize_fallback_action_plan(
    vision_spec: Mapping[str, Any],
    trajectory_json: Mapping[str, Any] | Path | str | None = None,
    *,
    source_video_sha256: str | None = None,
    scene_sha256: str | None = None,
    camera_name: str = "main",
    default_fps: float = 20.0,
    default_duration_s: float = 6.0,
) -> ActionPlan:
    """Convert v2.6 Stage 4 `stage4_auto_vision.json` + optional validated Stage 4b JSON into a v3.0 ActionPlan.

    Zero-oracle guarantee: uses ONLY Stage 4 visual detections and validated Stage 4b optical-flow cues.
    """
    if not isinstance(vision_spec, Mapping):
        raise ActionPlanValidationError(f"vision_spec_must_be_mapping:got_{type(vision_spec).__name__}")
    _assert_recursive_finite_and_depth(vision_spec, max_depth=MAX_JSON_DEPTH)

    _require_finite_float(default_fps, "default_fps", strictly_greater_than=0.0, max_val=MAX_FPS)
    _require_finite_float(default_duration_s, "default_duration_s", strictly_greater_than=0.0, max_val=MAX_DURATION_S)

    traj_raw: Mapping[str, Any] | None = None
    if isinstance(trajectory_json, (Path, str)):
        tp = Path(trajectory_json)
        raw_t = _read_regular_file_bounded(tp, max_bytes=MAX_JSON_BYTES)
        parsed_t = _loads_json_strict(raw_t, "trajectory_json")
        if not isinstance(parsed_t, Mapping):
            raise ActionPlanValidationError("trajectory_json_must_be_object")
        traj_raw = parsed_t
    elif trajectory_json is not None:
        if not isinstance(trajectory_json, Mapping):
            raise ActionPlanValidationError(
                f"trajectory_json_must_be_mapping_or_path:got_{type(trajectory_json).__name__}"
            )
        traj_raw = trajectory_json

    traj_val: dict[str, Any] | None = None
    if traj_raw is not None:
        _assert_recursive_finite_and_depth(traj_raw, max_depth=MAX_JSON_DEPTH)
        traj_val = _validate_stage4b_sidecar(traj_raw)

    resolved_video_sha = _resolve_sha_with_conflict_check(
        source_video_sha256,
        [
            ("vision_spec", vision_spec.get("source_video_sha256")),
            ("trajectory_json", traj_val["source_video_sha256"] if traj_val is not None else None),
        ],
        "source_video_sha256",
    )
    resolved_scene_sha = _resolve_sha_with_conflict_check(
        scene_sha256,
        [("vision_spec", vision_spec.get("scene_sha256"))],
        "scene_sha256",
    )

    fps: Any = traj_val["fps"] if (traj_val is not None and traj_val["fps"] is not None) else default_fps
    duration_s: Any = (
        traj_val["duration_s"] if (traj_val is not None and traj_val["duration_s"] is not None) else default_duration_s
    )

    ref_w, ref_h = 640.0, 480.0
    ref_res = vision_spec.get("reference_resolution")
    if isinstance(ref_res, (list, tuple)) and len(ref_res) == 2:
        rw, rh = _opt_finite_float(ref_res[0]), _opt_finite_float(ref_res[1])
        if rw is not None and rh is not None and rw > 0.0 and rh > 0.0:
            ref_w, ref_h = rw, rh
    elif traj_val is not None and traj_val["width"] is not None and traj_val["height"] is not None:
        ref_w, ref_h = float(traj_val["width"]), float(traj_val["height"])

    traj_active = bool(traj_val is not None and traj_val["motion_detected"])
    traj_arm_raw = traj_val["active_arm_side"] if traj_active and traj_val is not None else "unknown"
    traj_arm_conf = float(traj_val["active_arm_confidence"]) if traj_active and traj_val is not None else 0.0
    traj_prim_raw = traj_val["action_primitive"] if traj_active and traj_val is not None else "unknown"
    traj_prim_conf = float(traj_val["primitive_confidence"]) if traj_active and traj_val is not None else 0.0
    traj_arc_ratio = float(traj_val["arc_height_ratio"]) if traj_active and traj_val is not None else 0.0
    traj_win = traj_val["active_window_frac"] if traj_active and traj_val is not None else None
    traj_path_uv_6pt = list(traj_val["path_uv_6pt"]) if traj_active and traj_val is not None else []
    traj_in_place = traj_active and traj_prim_raw == "in_place_articulate" and traj_prim_conf >= 0.55
    traj_nontransport_articulate = bool(
        traj_in_place and traj_val is not None and not traj_val["object_transport_detected"]
    )

    # Validate & filter vision objects fail-closed: require genuine 3D displacement (never invent unsupported lift/motion!)
    raw_objs = vision_spec.get("objects")
    if raw_objs is None:
        raw_objs_list: list[Any] = []
    elif isinstance(raw_objs, list):
        raw_objs_list = raw_objs
    else:
        raise ActionPlanValidationError(f"vision_spec.objects_must_be_list:got_{type(raw_objs).__name__}")

    valid_objs: list[tuple[int, Mapping[str, Any], tuple[float, float, float], tuple[float, float, float], float | None]] = []
    for orig_idx, item in enumerate(raw_objs_list):
        if not isinstance(item, Mapping):
            raise ActionPlanValidationError(f"vision_spec.objects[{orig_idx}]_must_be_object")
        src_raw = item.get("source_xyz") if "source_xyz" in item else item.get("contact_xyz")
        if src_raw is None:
            raise ActionPlanValidationError(f"vision_spec.objects[{orig_idx}]_missing_source_xyz")
        src_xyz = _require_xyz3(src_raw, f"vision_spec.objects[{orig_idx}].source_xyz")

        dst_raw = item.get("destination_xyz")
        if dst_raw is None:
            # Missing 3D destination cannot describe a transport or 3D articulation -> decline cleanly
            continue
        dst_xyz = _require_xyz3(dst_raw, f"vision_spec.objects[{orig_idx}].destination_xyz")

        disp_xy = math.hypot(dst_xyz[0] - src_xyz[0], dst_xyz[1] - src_xyz[1])
        disp_z = abs(dst_xyz[2] - src_xyz[2])
        if disp_xy < 0.015 and disp_z < 0.015:
            # Degenerate equal endpoints -> no supported 3D motion to synthesize
            continue

        fc_raw = item.get("first_change_frame_frac")
        fc_val: float | None = None
        if fc_raw is not None:
            fc_val = _require_finite_float(
                fc_raw, f"vision_spec.objects[{orig_idx}].first_change_frame_frac", min_val=0.0, max_val=1.0
            )
        valid_objs.append((orig_idx, item, src_xyz, dst_xyz, fc_val))

    if len(valid_objs) > MAX_STEPS:
        raise ActionPlanValidationError(f"too_many_objects_in_vision_spec:{len(valid_objs)}>{MAX_STEPS}")

    if not valid_objs:
        return validate_action_plan(
            {
                "schema_version": SCHEMA_VERSION,
                "source_video_sha256": resolved_video_sha,
                "scene_sha256": resolved_scene_sha,
                "camera_name": camera_name,
                "fps": fps,
                "duration_s": duration_s,
                "motion_detected": False,
                "coordination_mode": "single_arm",
                "primary_arm_side": "unknown",
                "primary_arm_confidence": 0.0,
                "tracker_backend": "cpu_optical_flow_fallback",
                "steps": [],
            },
            expected_video_sha256=resolved_video_sha,
            expected_scene_sha256=resolved_scene_sha,
        )

    global_action = str(vision_spec.get("deepseek_action") or "").strip()
    table_z = _opt_finite_float(vision_spec.get("table_z"))
    ordered_objs, windows = _compute_step_schedule_windows(valid_objs, traj_win)
    n_steps = len(ordered_objs)

    # Single-arm fallback side (bimanual_sync requires explicit secondary endpoints; bimanual_handoff declined without NPU transfer tracking)
    if traj_active and traj_arm_raw in ("left", "right"):
        base_primary_arm = traj_arm_raw
        base_primary_conf = traj_arm_conf
        default_step_arm = traj_arm_raw
    else:
        base_primary_arm = "unknown"
        base_primary_conf = 0.0
        default_step_arm = "auto"

    steps_dicts: list[dict[str, Any]] = []
    any_bimanual_step = False

    for step_idx in range(n_steps):
        orig_idx, obj, src_xyz, dst_xyz, _fc = ordered_objs[step_idx]
        ext_raw = obj.get("extent_xyz")
        ext_xyz = _require_xyz3(ext_raw, f"vision_spec.objects[{orig_idx}].extent_xyz") if ext_raw is not None else (0.06, 0.06, 0.06)
        wx, wy, oh = abs(ext_xyz[0]), abs(ext_xyz[1]), abs(ext_xyz[2])
        max_w = max(wx, wy)
        is_upright = max_w > 1e-4 and (oh / max_w) >= _UPRIGHT_ASPECT_MIN and oh >= _UPRIGHT_HEIGHT_MIN_M and max_w <= _UPRIGHT_WIDTH_MAX_M
        is_flex = (obj.get("is_flexcomp") is True) or (obj.get("is_flex") is True)
        sem_text = str(obj.get("semantic_action") or global_action).strip()
        target_container = _detect_container_target(obj, global_action)

        sec_src_present = obj.get("secondary_source_xyz") is not None
        sec_dst_present = obj.get("secondary_destination_xyz") is not None
        if sec_src_present != sec_dst_present:
            raise ActionPlanValidationError(f"vision_spec.objects[{orig_idx}]_incomplete_secondary_ee_endpoints")
        has_sec_endpoints = sec_src_present and sec_dst_present
        sec_src_xyz = _require_xyz3(obj["secondary_source_xyz"], f"vision_spec.objects[{orig_idx}].secondary_source_xyz") if has_sec_endpoints else None
        sec_dst_xyz = _require_xyz3(obj["secondary_destination_xyz"], f"vision_spec.objects[{orig_idx}].secondary_destination_xyz") if has_sec_endpoints else None

        disp_xy = math.hypot(dst_xyz[0] - src_xyz[0], dst_xyz[1] - src_xyz[1])
        delta_z = dst_xyz[2] - src_xyz[2]
        abs_delta_z = abs(delta_z)
        wants_bimanual = bool(traj_active and traj_arm_raw == "bimanual" and has_sec_endpoints)

        # Resolve confident nontransport articulation BEFORE transport/material heuristics (R3 P1-2)
        if traj_nontransport_articulate:
            if target_container:
                raise ActionPlanValidationError(
                    f"vision_spec.objects[{orig_idx}]_contradictory_nontransport_articulate_with_container_target"
                )
            action_prim = "articulate_in_place"
            grasp_style = "bimanual_pinch" if wants_bimanual else ("side_pinch" if (is_upright and not is_flex) else "top_down_pinch")
            traj_mode = "articulate_linear"
            prim_conf = traj_prim_conf
        elif target_container:
            action_prim = "place_into_container"
            grasp_style = "bimanual_pinch" if wants_bimanual else ("side_pinch" if (is_upright and not is_flex) else "top_down_pinch")
            traj_mode = "lift_transport"
            prim_conf = max(0.75, traj_prim_conf if (traj_active and traj_prim_raw == "lift_and_place") else 0.0)
        elif is_flex or (_CLOTH_RE.search(sem_text) and not is_upright):
            action_prim = "cloth_fold_or_wipe"
            is_wipe = bool(_WIPE_RE.search(sem_text))
            grasp_style = "palm_push" if is_wipe else ("bimanual_pinch" if wants_bimanual else "top_down_pinch")
            traj_mode = "contact_slide" if is_wipe else "lift_transport"
            prim_conf = 0.72
        elif disp_xy < 0.018 and abs_delta_z >= 0.015:
            action_prim = "articulate_in_place"
            grasp_style = "side_pinch" if is_upright else "top_down_pinch"
            traj_mode = "articulate_linear"
            prim_conf = max(0.68, traj_prim_conf if traj_in_place else 0.0)
        elif _STACK_RE.search(sem_text) or delta_z >= 0.025:
            action_prim = "stack_on_object"
            grasp_style = "bimanual_pinch" if wants_bimanual else "top_down_pinch"
            traj_mode = "lift_transport"
            prim_conf = max(0.72, traj_prim_conf if (traj_active and traj_prim_raw == "lift_and_place") else 0.0)
        elif traj_active and traj_prim_raw == "planar_push" and traj_prim_conf >= 0.55 and abs_delta_z < PLANAR_PUSH_MAX_LIFT_M:
            action_prim = "planar_push"
            grasp_style = "palm_push"
            traj_mode = "contact_slide"
            prim_conf = traj_prim_conf
        else:
            action_prim = "pick_and_place"
            grasp_style = "bimanual_pinch" if wants_bimanual else ("side_pinch" if is_upright else "top_down_pinch")
            traj_mode = "lift_transport"
            prim_conf = max(0.70, traj_prim_conf if (traj_active and traj_prim_raw == "lift_and_place") else 0.0)

        step_arm = "bimanual" if (wants_bimanual or grasp_style == "bimanual_pinch") else default_step_arm
        if step_arm == "bimanual":
            any_bimanual_step = True

        # Exact lift reference: peak_lift_height_m == max(obj_z) - src_xyz[2], clamped to [0.0, 0.45]
        if delta_z > PEAK_LIFT_HEIGHT_MAX_M:
            raise ActionPlanValidationError(
                f"vision_spec.objects[{orig_idx}]_vertical_delta_exceeds_max_lift:{delta_z:.4f}>{PEAK_LIFT_HEIGHT_MAX_M}"
            )
        if traj_mode == "contact_slide":
            peak_lift = max(0.0, delta_z)
            arc_ratio = 0.0
        elif traj_mode == "articulate_linear":
            peak_lift = max(0.0, delta_z)
            arc_ratio = round(peak_lift / max(disp_xy, 0.05), 4)
        elif action_prim == "cloth_fold_or_wipe":
            desired_apex = max(src_xyz[2], dst_xyz[2]) + 0.07
            peak_lift = _clamp(desired_apex - src_xyz[2], max(0.0, delta_z), PEAK_LIFT_HEIGHT_MAX_M)
            arc_ratio = round(peak_lift / max(disp_xy, 0.05), 4)
        else:
            clearance = 0.07
            if target_container:
                ch_m = _opt_finite_float(obj.get("container_height_m")) or 0.06
                clearance = max(clearance, ch_m + 0.05)
            if traj_active and traj_arc_ratio > 0.0:
                clearance = max(clearance, min(0.20, 0.07 + 0.04 * min(traj_arc_ratio, 2.0)))
            desired_apex = max(src_xyz[2], dst_xyz[2]) + clearance
            peak_lift = _clamp(desired_apex - src_xyz[2], max(0.0, delta_z), PEAK_LIFT_HEIGHT_MAX_M)
            arc_ratio = traj_arc_ratio if (traj_active and traj_arc_ratio > 0.0) else round(peak_lift / max(disp_xy, 0.05), 4)

        w0, t_g, t_r, w1 = windows[step_idx]
        src_uv = _px_to_uv_norm(obj.get("source_px"), ref_w, ref_h, (0.45, 0.55))
        dst_uv = _px_to_uv_norm(obj.get("destination_px"), ref_w, ref_h, (0.55, 0.55))
        use_p6 = traj_path_uv_6pt if (traj_active and n_steps == 1 and len(traj_path_uv_6pt) >= 2) else []

        base_floor = table_z if table_z is not None else min(src_xyz[2], dst_xyz[2])
        min_off = max(0.0, base_floor + 0.01 - min(src_xyz[2], dst_xyz[2]))
        grasp_off_z = max(min_off, 0.0 if grasp_style in ("side_pinch", "palm_push") else 0.02)
        wp_conf = round(_clamp(prim_conf, 0.5, 0.95), 4)

        sec_offset_xyz: tuple[float, float, float] | None = None
        sec_src_uv: tuple[float, float] | None = None
        sec_dst_uv: tuple[float, float] | None = None
        if step_arm == "bimanual" and sec_src_xyz is not None and sec_dst_xyz is not None:
            # Rigid transport requires consistent contact offset between secondary EE and object (R3 P1-1)
            obj_d = (dst_xyz[0] - src_xyz[0], dst_xyz[1] - src_xyz[1], dst_xyz[2] - src_xyz[2])
            sec_d = (sec_dst_xyz[0] - sec_src_xyz[0], sec_dst_xyz[1] - sec_src_xyz[1], sec_dst_xyz[2] - sec_src_xyz[2])
            disp_err = math.sqrt(
                (sec_d[0] - obj_d[0]) ** 2 + (sec_d[1] - obj_d[1]) ** 2 + (sec_d[2] - obj_d[2]) ** 2
            )
            if disp_err > 0.02:
                raise ActionPlanValidationError(
                    f"vision_spec.objects[{orig_idx}]_contradictory_secondary_ee_displacement:err={disp_err:.4f}>0.02"
                )
            sec_offset_xyz = (
                sec_src_xyz[0] - src_xyz[0],
                sec_src_xyz[1] - src_xyz[1],
                sec_src_xyz[2] - src_xyz[2],
            )
            sec_src_uv = _px_to_uv_norm(obj.get("secondary_source_px"), ref_w, ref_h, src_uv)
            sec_dst_uv = _px_to_uv_norm(obj.get("secondary_destination_px"), ref_w, ref_h, dst_uv)

        timings, ee_wps, sec_ee_wps, obj_wps = _build_coupled_ee_and_obj_tracks(
            src_xyz=src_xyz,
            dst_xyz=dst_xyz,
            src_uv=src_uv,
            dst_uv=dst_uv,
            path_uv_6pt=use_p6,
            mode=traj_mode,
            peak_lift=peak_lift,
            grasp_offset_z=grasp_off_z,
            w0=w0,
            t_grasp=t_g,
            t_rel=t_r,
            w1=w1,
            wp_conf=wp_conf,
            secondary_offset_xyz=sec_offset_xyz,
            secondary_src_uv=sec_src_uv,
            secondary_dst_uv=sec_dst_uv,
        )

        steps_dicts.append({
            "step_index": step_idx,
            "object_index": int(orig_idx),
            "arm_side": step_arm,
            "action_primitive": action_prim,
            "primitive_confidence": round(prim_conf, 4),
            "grasp_style": grasp_style,
            "t_approach_norm": timings["t_approach_norm"],
            "t_grasp_norm": timings["t_grasp_norm"],
            "t_lift_peak_norm": timings["t_lift_peak_norm"],
            "t_release_norm": timings["t_release_norm"],
            "t_retreat_norm": timings["t_retreat_norm"],
            "peak_lift_height_m": round(peak_lift, 5),
            "arc_height_ratio": round(arc_ratio, 4),
            "ee_waypoints_3d": ee_wps,
            "secondary_ee_waypoints_3d": sec_ee_wps,
            "object_waypoints_3d": obj_wps,
            "target_container_present": target_container,
        })

    if any_bimanual_step:
        coordination_mode = "bimanual_sync"
        primary_arm_side = "bimanual"
        primary_arm_conf = max(base_primary_conf, traj_arm_conf if traj_arm_raw == "bimanual" else 0.75)
    elif n_steps > 1:
        coordination_mode = "sequential_multi_step"
        primary_arm_side = base_primary_arm
        primary_arm_conf = base_primary_conf
    else:
        coordination_mode = "single_arm"
        primary_arm_side = base_primary_arm
        primary_arm_conf = base_primary_conf

    return validate_action_plan(
        {
            "schema_version": SCHEMA_VERSION,
            "source_video_sha256": resolved_video_sha,
            "scene_sha256": resolved_scene_sha,
            "camera_name": camera_name,
            "fps": fps,
            "duration_s": duration_s,
            "motion_detected": True,
            "coordination_mode": coordination_mode,
            "primary_arm_side": primary_arm_side,
            "primary_arm_confidence": round(primary_arm_conf, 4),
            "tracker_backend": "cpu_optical_flow_fallback",
            "steps": steps_dicts,
        },
        expected_video_sha256=resolved_video_sha,
        expected_scene_sha256=resolved_scene_sha,
    )
