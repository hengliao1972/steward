"""Inner-loop World-ICL physical state ledger, pre-execution rehearsal check, and recovery advisor.

Activated via the ``STEWARD_WORLD_ICL`` environment variable (``1``/``true``/``yes``/``on``/``auto``).
``STEWARD_WORLD_ICL=shadow`` records transitions and computes verdicts for diagnostics only: predict()
never becomes infeasible, risk is never raised, and reflection keeps the stock cause.
When disabled (default), stock UniversalEgoRuntime and reflection behavior are preserved byte-for-byte.
Every hook is fail-open: an exception inside the ledger never changes a stock verdict or job outcome.

Design invariants:
- 100% Tier-D deployable signals only (proprioception, Ego-State tracks, skill receipts, atomic calls).
- Zero task-name, benchmark-name, seed, or simulator ground-truth references.
- Purely geometric, kinematic, and embodiment-declarative (``is_dual_arm``, ``fixed_base``, reach/lift).
"""

from __future__ import annotations

import collections
import dataclasses
import json
import math
import os
import threading
from typing import Any

_ENABLED_VALUES = frozenset({"1", "true", "yes", "on", "auto", "block"})
_OFF_VALUES = frozenset({"", "0", "false", "no", "off"})
_SHADOW_VALUES = frozenset({"shadow"})

_ARTICULATION_SKILLS = frozenset({"open", "close", "press", "turn_on", "turn_off"})
_MANIPULATION_SKILLS = frozenset({
    "pick",
    "place",
    "open",
    "close",
    "press",
    "turn_on",
    "turn_off",
    "wipe",
    "pour",
    "assemble_onto",
    "fasten_onto",
    "insert_screw_into_hole",
})
_STATE_CHANGING_SKILLS = frozenset({
    "navigate",
    "pick",
    "place",
    "open",
    "close",
    "press",
    "turn_on",
    "turn_off",
    "atomic_move_tcp_delta",
    "atomic_gripper",
    "atomic_base_delta",
})

# Physical state-change thresholds separating an unrecovered repeat from a modified attempt
_BASE_XY_CHANGE_M = 0.03
_BASE_YAW_CHANGE_RAD = 0.10  # ~5.7 deg
_TARGET_POS_CHANGE_M = 0.025
_ARTICULATION_MIN_DISP_M = 0.01
_TIGHT_HORIZON_RATIO = 0.45
# A failed attempt that itself moved the object/handle this far made partial progress
_PROGRESS_OBJ_DISP_M = 0.02
# Stop reasons where the macro was cut off mid-progress (a retry continues the motion)
_MID_PROGRESS_STOP_REASONS = frozenset({"budget_exceeded", "stalled"})
# Stock fixed-base envelope slack (UniversalEgoRuntime._check_envelope tolerates reach_max + 0.035)
_STOCK_REACH_SLACK_M = 0.035
_ADVISORY_RISK_FLOOR = 0.28
_GUARD_CLEARING_ACTIONS = (
    "any successful POST /ego/move-tcp-delta or POST /ego/gripper, a base move >= 3 cm, an arm switch, "
    "a target pose change >= 2.5 cm, or different action parameters (offset/at/contact point) clears this guard; "
    "re-observing alone does not"
)
# Parameter keys that name the target (already matched by id/label) or are not part of the physical action
_ACTION_SIG_EXCLUDED_KEYS = frozenset({"target", "on", "part", "support", "entity", "body", "arm", "owner"})
_ACTION_SIG_ROUND_M = 0.01
_TRANSPORT_TIMEOUT_TOKENS = (
    "timeouterror",
    "timed out",
    "connectionerror",
    "connection refused",
    "connection reset",
    "broken pipe",
    "remotedisconnected",
    "urlopen error",
)


def normalize_world_icl_mode(raw: Any) -> str:
    """Validate and normalize an explicit World-ICL runtime mode to ``off``, ``shadow``, or ``block``."""
    val = str(raw or "").strip().lower()
    if val in _OFF_VALUES:
        return "off"
    if val in _SHADOW_VALUES:
        return "shadow"
    if val in _ENABLED_VALUES:
        return "block"
    raise ValueError(f"unknown world_icl mode {raw!r}; expected 'off', 'shadow', or 'block'")


def world_icl_mode() -> str:
    """Return ``"on"``, ``"shadow"`` or ``"off"`` from ``STEWARD_WORLD_ICL``."""
    raw = os.environ.get("STEWARD_WORLD_ICL", "").strip().lower()
    if raw in _ENABLED_VALUES:
        return "on"
    if raw in _SHADOW_VALUES:
        return "shadow"
    return "off"


def world_icl_enabled() -> bool:
    """Return True when the ledger records transitions (``on`` or ``shadow``)."""
    return world_icl_mode() != "off"


def world_icl_blocking_enabled() -> bool:
    """Return True when ledger verdicts may block or alter agent-visible outputs (``on`` only)."""
    return world_icl_mode() == "on"


def _normalize_sig_value(val: Any) -> Any:
    if isinstance(val, bool) or val is None or isinstance(val, str):
        return val
    if isinstance(val, (int, float)):
        f = float(val)
        if not math.isfinite(f):
            return str(f)
        q = round(f / _ACTION_SIG_ROUND_M) * _ACTION_SIG_ROUND_M
        return round(q, 4) + 0.0
    if isinstance(val, dict):
        return {str(k): _normalize_sig_value(v) for k, v in sorted(val.items(), key=lambda kv: str(kv[0]))}
    if isinstance(val, (list, tuple)):
        return [_normalize_sig_value(v) for v in val]
    return str(val)


def action_signature(skill: str, params: dict[str, Any] | None) -> str:
    """Normalized skill-specific action-parameter signature (target ids and arm excluded).

    Numeric parameters (``at``, ``offset``, ``endOffset``, ``delta``, contact points, ...) are rounded
    to 1 cm so that a genuinely different placement spot, wipe offset or press contact never collides
    with the failed attempt, while float noise in an identical retry does.
    """
    if not isinstance(params, dict):
        return ""
    kept: dict[str, Any] = {}
    for k, v in params.items():
        key = str(k)
        if key in _ACTION_SIG_EXCLUDED_KEYS or v is None:
            continue
        if key == "into" and isinstance(v, str):
            continue  # ``into=<id>`` names the target
        kept[key] = _normalize_sig_value(v)
    if not kept:
        return ""
    return f"{skill}:" + json.dumps(kept, sort_keys=True, separators=(",", ":"), default=str)


def _angle_diff(a: float, b: float) -> float:
    d = (a - b + math.pi) % (2.0 * math.pi) - math.pi
    return abs(d)


def _dist3(a: tuple[float, float, float] | None, b: tuple[float, float, float] | None) -> float | None:
    if a is None or b is None:
        return None
    return math.sqrt((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2 + (a[2] - b[2]) ** 2)


def _base_changed(
    a: tuple[float, float, float] | None,
    b: tuple[float, float, float] | None,
) -> bool:
    if a is None or b is None:
        return False
    xy = math.hypot(a[0] - b[0], a[1] - b[1])
    dyaw = _angle_diff(a[2], b[2])
    return xy >= _BASE_XY_CHANGE_M or dyaw >= _BASE_YAW_CHANGE_RAD


def _holding_key(val: Any) -> str:
    if val is None or val is False or val == "":
        return ""
    if val is True:
        return "holding"
    if isinstance(val, dict):
        parts = [f"{k}={v}" for k, v in sorted(val.items()) if v]
        return ",".join(parts)
    return str(val)


def infer_stop_reason(
    skill: str,
    status: str,
    message: str,
    postcondition: dict[str, Any] | None,
    *,
    holding_before: Any = None,
    holding_after: Any = None,
    obj_disp: float = 0.0,
    tcp_disp: float = 0.0,
) -> str:
    """Classify a physical execution outcome into a normalized Tier-D stop reason."""
    pc = postcondition or {}
    msg = (message or "").lower()
    if pc.get("requires_reobserve"):
        return "requires_reobserve"
    contradictory = (
        pc.get("contact_confirmed") is False
        or pc.get("holding_after") is False and skill == "pick"
        or pc.get("on_target") is False and skill == "place"
        or pc.get("enclosure_closed")
        or pc.get("verified") is False
    )
    if contradictory:
        return "requires_reobserve"
    if status == "succeeded":
        if skill in _ARTICULATION_SKILLS:
            disp_pc = pc.get("handle_displacement_m", pc.get("displacement_m"))
            if isinstance(disp_pc, (int, float)) and float(disp_pc) < _ARTICULATION_MIN_DISP_M:
                return "articulation_zero_displacement"
        if skill == "place" and pc.get("on_target") is None:
            return "requires_reobserve"
        return "ok"
    if status == "stopped":
        return "aborted"

    # Classify transient RPC / transport timeouts FIRST so they never masquerade as physical misses.
    if any(tok in msg for tok in _TRANSPORT_TIMEOUT_TOKENS):
        return "transport_timeout"
    if pc.get("stalled") or "stalled" in msg:
        if skill == "navigate" or "base stalled" in msg or "base is blocked" in msg:
            return "base_stalled"
        return "stalled"
    if pc.get("budget_exceeded") or "per-skill budget" in msg or "budget" in msg:
        return "budget_exceeded"
    if any(tok in msg for tok in ("donor_retained", "midline transit", "receiving gripper")):
        return "bimanual_conflict"
    if pc.get("rolled_out_to") or "rolled_out" in msg:
        return "rolled_out_after_place"
    if skill in _ARTICULATION_SKILLS:
        disp_pc = pc.get("handle_displacement_m")
        eff_disp = float(disp_pc) if isinstance(disp_pc, (int, float)) else float(obj_disp)
        if eff_disp < _ARTICULATION_MIN_DISP_M or "missed/slipped handle" in msg or "handle_displacement_m=0.000" in msg:
            return "articulation_zero_displacement"
    if skill == "pick":
        if not _holding_key(holding_after):
            if "slip" in msg or "dropped" in msg:
                return "grasp_slip"
            return "empty_grasp"
    if _holding_key(holding_before) and not _holding_key(holding_after) and skill not in ("place", "atomic_gripper"):
        return "lost_hold"
    if any(tok in msg for tok in ("lost hold", "dropped", "empty gripper", "gripper is empty", "not holding")):
        return "lost_hold"
    if any(tok in msg for tok in ("handover", "both grippers", "other arm", "bimanual")):
        return "bimanual_conflict"
    if any(tok in msg for tok in ("out of range", "unreachable", "lift range", "too far", "off fixed arm", "ik")):
        return "out_of_reach"
    if pc.get("contact_stopped") or "contact" in msg:
        return "contact_stopped"
    if skill == "pick" and tcp_disp < 0.015:
        return "out_of_reach"
    return "failed"


@dataclasses.dataclass(frozen=True)
class WorldTransition:
    """Single recorded physical execution transition inside an episode."""

    seq: int
    stamp: float
    skill: str
    target_id: str | None
    label: str | None
    arm: str | None
    target_pos: tuple[float, float, float] | None
    base_pose: tuple[float, float, float]
    holding_before: Any
    holding_after: Any
    obj_disp: float
    tcp_disp: float
    status: str
    stop_reason: str
    ticks_used: int
    message: str = ""
    base_pose_before: tuple[float, float, float] | None = None
    port_steps_delta: int = 0
    horizon_ratio: float | None = None
    postcondition: dict[str, Any] = dataclasses.field(default_factory=dict)
    action_sig: str | None = None

    def made_progress(self) -> bool:
        """Whether this (failed) attempt itself changed physical state or was cut off mid-progress."""
        if self.obj_disp >= _PROGRESS_OBJ_DISP_M:
            return True
        if _base_changed(self.base_pose_before, self.base_pose):
            return True
        if _holding_key(self.holding_before) != _holding_key(self.holding_after):
            return True
        return self.stop_reason in _MID_PROGRESS_STOP_REASONS

    def to_dict(self) -> dict[str, Any]:
        return {
            "seq": self.seq,
            "stamp": round(float(self.stamp), 3),
            "skill": self.skill,
            "target_id": self.target_id,
            "label": self.label,
            "arm": self.arm,
            "target_pos": [round(float(v), 4) for v in self.target_pos] if self.target_pos is not None else None,
            "base_pose": [round(float(v), 4) for v in self.base_pose],
            "base_pose_before": (
                [round(float(v), 4) for v in self.base_pose_before] if self.base_pose_before is not None else None
            ),
            "action_sig": self.action_sig or None,
            "holding_before": self.holding_before,
            "holding_after": self.holding_after,
            "obj_disp": round(float(self.obj_disp), 4),
            "tcp_disp": round(float(self.tcp_disp), 4),
            "status": self.status,
            "stop_reason": self.stop_reason,
            "ticks_used": int(self.ticks_used),
            "port_steps_delta": int(self.port_steps_delta),
            "horizon_ratio": round(float(self.horizon_ratio), 3) if self.horizon_ratio is not None else None,
            "message": self.message[:200],
        }


@dataclasses.dataclass(frozen=True)
class PreExecutionVerdict:
    """Result of the lightweight World-ICL counterfactual pre-execution check."""

    feasible: bool = True
    issues: tuple[str, ...] = ()
    warnings: tuple[str, ...] = ()
    risk_floor: float = 0.0
    reason: str = ""
    recovery_hint: str = ""


@dataclasses.dataclass(frozen=True)
class PhysicalDiagnosis:
    """Structured physical failure diagnosis consumed by UniversalEgoRuntime.reflect()."""

    key: str
    label: str
    advice: str
    evidence: dict[str, Any] = dataclasses.field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "key": self.key,
            "label": self.label,
            "advice": self.advice,
            "evidence": dict(self.evidence),
        }


def _atomic_pattern_snippet(fixed_base: bool, is_dual_arm: bool) -> str:
    arm_hint = ', "arm": "left"|"right"' if is_dual_arm else ""
    base_hint = (
        ""
        if fixed_base
        else '; POST /ego/base-delta {"dx": -0.12, "dy": 0.0, "dyaw": 0.0, "frame": "robot"}'
    )
    return (
        "Use concise PTC TypeScript fetch calls with JSON POST bodies (never bash/python scripts or GET/OPTIONS; "
        "use tools.ego_state() for state): "
        'POST /ego/pixel-to-3d {"camera": "<cam>", "u": u, "v": v}; '
        f'POST /ego/move-tcp-delta {{"dxyz": [dx, dy, dz]{arm_hint}}}; '
        f'POST /ego/gripper {{"action": "open"|"close"{arm_hint}}}'
        f"{base_hint}."
    )


class EpisodeWorldLedger:
    """Per-episode physical transition ledger for counterfactual rehearsal and reflection."""

    def __init__(self, max_entries: int = 200) -> None:
        self._lock = threading.RLock()
        self._entries: collections.deque[WorldTransition] = collections.deque(maxlen=max_entries)
        self._seq: int = 0
        # One-shot block cap: each failed transition may hard-block an identical retry at most once
        self._blocked_fail_seqs: set[int] = set()
        self._blocked_reach_seqs: set[int] = set()
        self._blocked_look_seqs: set[int] = set()
        # Verdicts that would have blocked in ``shadow`` mode (diagnostics / offline would-block counts)
        self.shadow_verdicts: collections.deque[dict[str, Any]] = collections.deque(maxlen=max_entries)

    def record(
        self,
        *,
        stamp: float,
        skill: str,
        target_id: str | None,
        label: str | None,
        arm: str | None,
        target_pos: tuple[float, float, float] | None,
        base_pose: tuple[float, float, float],
        holding_before: Any,
        holding_after: Any,
        obj_disp: float,
        tcp_disp: float,
        status: str,
        stop_reason: str | None = None,
        ticks_used: int = 0,
        message: str = "",
        base_pose_before: tuple[float, float, float] | None = None,
        port_steps_delta: int = 0,
        horizon_ratio: float | None = None,
        postcondition: dict[str, Any] | None = None,
        action_sig: str | None = None,
    ) -> WorldTransition:
        reason = stop_reason or infer_stop_reason(
            skill,
            status,
            message,
            postcondition,
            holding_before=holding_before,
            holding_after=holding_after,
            obj_disp=obj_disp,
            tcp_disp=tcp_disp,
        )
        with self._lock:
            self._seq += 1
            entry = WorldTransition(
                seq=self._seq,
                stamp=float(stamp),
                skill=str(skill),
                target_id=target_id,
                label=label,
                arm=arm,
                target_pos=tuple(float(v) for v in target_pos) if target_pos is not None else None,
                base_pose=(float(base_pose[0]), float(base_pose[1]), float(base_pose[2])),
                base_pose_before=(
                    (float(base_pose_before[0]), float(base_pose_before[1]), float(base_pose_before[2]))
                    if base_pose_before is not None
                    else None
                ),
                holding_before=holding_before,
                holding_after=holding_after,
                obj_disp=max(0.0, float(obj_disp)),
                tcp_disp=max(0.0, float(tcp_disp)),
                status=str(status),
                stop_reason=str(reason),
                ticks_used=max(0, int(ticks_used)),
                message=str(message or ""),
                port_steps_delta=max(0, int(port_steps_delta)),
                horizon_ratio=float(horizon_ratio) if horizon_ratio is not None else None,
                postcondition=dict(postcondition or {}),
                action_sig=(str(action_sig) if action_sig else None),
            )
            self._entries.append(entry)
            return entry

    @property
    def entries(self) -> list[WorldTransition]:
        with self._lock:
            return list(self._entries)

    def recent(self, limit: int = 6) -> list[dict[str, Any]]:
        with self._lock:
            return [e.to_dict() for e in list(self._entries)[-max(1, int(limit)):]]

    def last_entry(self, *, skill: str | None = None) -> WorldTransition | None:
        with self._lock:
            if skill is None:
                return self._entries[-1] if self._entries else None
            for entry in reversed(self._entries):
                if entry.skill == skill:
                    return entry
        return None

    def latest_failure(self) -> WorldTransition | None:
        """The most recent transition, only if it failed (never an older, stale failure)."""
        last = self.last_entry()
        return last if last is not None and last.status == "failed" else None

    def last_failure(
        self,
        *,
        skill: str | None = None,
        target_id: str | None = None,
        label: str | None = None,
        arm: str | None = None,
    ) -> WorldTransition | None:
        with self._lock:
            for entry in reversed(self._entries):
                if entry.status != "failed":
                    continue
                if skill is not None and entry.skill != skill:
                    continue
                if arm is not None and entry.arm is not None and entry.arm != arm:
                    continue
                if target_id is not None or label is not None:
                    id_match = target_id is not None and entry.target_id == target_id
                    lbl_match = (
                        target_id is None
                        and label is not None
                        and entry.label is not None
                        and entry.label == label
                    )
                    if not (id_match or lbl_match):
                        continue
                return entry
        return None

    def _has_intervening_physical_change(
        self,
        prev: WorldTransition,
        *,
        current_base: tuple[float, float, float],
        current_arm: str | None,
        current_holding: Any,
        current_target_pos: tuple[float, float, float] | None,
    ) -> bool:
        if _base_changed(current_base, prev.base_pose):
            return True
        if current_arm is not None and prev.arm is not None and current_arm != prev.arm:
            return True
        if _holding_key(current_holding) != _holding_key(prev.holding_after):
            return True
        td = _dist3(current_target_pos, prev.target_pos)
        if td is not None and td >= _TARGET_POS_CHANGE_M:
            return True
        with self._lock:
            after = [e for e in self._entries if e.seq > prev.seq]
        for e in after:
            if e.status == "succeeded" and e.skill in _STATE_CHANGING_SKILLS:
                if e.skill in ("atomic_move_tcp_delta", "atomic_gripper", "atomic_base_delta"):
                    return True
                if e.tcp_disp >= 0.02 or e.obj_disp >= 0.02 or _base_changed(e.base_pose, prev.base_pose):
                    return True
                if _holding_key(e.holding_after) != _holding_key(prev.holding_after):
                    return True
        return False

    def check_pre_execution(
        self,
        *,
        skill: str,
        target_id: str | None,
        label: str | None,
        arm: str | None,
        target_pos: tuple[float, float, float] | None,
        target_last_seen: float | None = None,
        base_pose: tuple[float, float, float],
        holding_state: Any,
        is_dual_arm: bool,
        fixed_base: bool,
        arm_mounts: dict[str, tuple[float, float, float]] | None = None,
        reach_max: float = 0.80,
        arm_held_map: dict[str, Any] | None = None,
        arm_requested: str | None = None,
        base_to_target_xy: float | None = None,
        action_sig: str | None = None,
        handover_from: str | None = None,
        tracked_object_count: int | None = None,
        episode_horizon: int | None = None,
        blocking: bool = True,
    ) -> PreExecutionVerdict:
        """Run lightweight counterfactual precondition & repeat-failure checks before emitting a receipt.

        Fail-open: any internal error yields a feasible verdict. With ``blocking=False`` (shadow mode)
        a would-block verdict is downgraded to a feasible verdict carrying ``[world-icl shadow]``
        warnings with zero risk floor, and recorded in :attr:`shadow_verdicts`.
        """
        try:
            verdict = self._check_pre_execution(
                skill=skill,
                target_id=target_id,
                label=label,
                arm=arm,
                target_pos=target_pos,
                target_last_seen=target_last_seen,
                base_pose=base_pose,
                holding_state=holding_state,
                is_dual_arm=is_dual_arm,
                fixed_base=fixed_base,
                arm_mounts=arm_mounts,
                reach_max=reach_max,
                arm_held_map=arm_held_map,
                arm_requested=arm_requested,
                base_to_target_xy=base_to_target_xy,
                action_sig=action_sig,
                handover_from=handover_from,
                tracked_object_count=tracked_object_count,
                episode_horizon=episode_horizon,
            )
        except Exception:
            return PreExecutionVerdict(feasible=True, reason="world_icl_internal_error")
        if blocking:
            return verdict
        try:
            if not verdict.feasible or verdict.warnings:
                self.shadow_verdicts.append({
                    "skill": str(skill),
                    "target_id": target_id,
                    "arm": arm,
                    "would_block": not verdict.feasible,
                    "reason": verdict.reason,
                    "issues": list(verdict.issues),
                    "warnings": list(verdict.warnings),
                })
            shadow_warnings = tuple(
                f"[world-icl shadow: would block ({verdict.reason})] {iss}" for iss in verdict.issues
            ) if not verdict.feasible else ()
            return PreExecutionVerdict(
                feasible=True,
                issues=(),
                warnings=shadow_warnings + tuple(f"[world-icl shadow] {w}" for w in verdict.warnings),
                risk_floor=0.0,
                reason=(f"shadow:{verdict.reason}" if verdict.reason else ""),
                recovery_hint=verdict.recovery_hint,
            )
        except Exception:
            return PreExecutionVerdict(feasible=True, reason="world_icl_internal_error")

    def _repeat_recovery_hint(
        self,
        *,
        skill: str,
        prev_fail: WorldTransition,
        arm: str | None,
        is_dual_arm: bool,
        fixed_base: bool,
    ) -> str:
        recovery_parts: list[str] = []
        if prev_fail.stop_reason == "articulation_zero_displacement" or skill in _ARTICULATION_SKILLS:
            recovery_parts.append(
                "probe along the joint pull/push axis with POST /ego/pixel-to-3d + POST /ego/move-tcp-delta "
                "on the exact handle/button"
            )
        if not fixed_base and not is_dual_arm:
            recovery_parts.append(
                "reposition the mobile base >= 3 cm to change standoff distance and approach angle"
            )
        if is_dual_arm and not fixed_base and arm in ("left", "right"):
            opp = "right" if arm == "left" else "left"
            recovery_parts.append(f"switch to the opposite arm (arm='{opp}') or stage a mid-air handover")
        recovery_parts.append(
            "change the grasp site (rim, center, or handle), adjust approach_clearance_m, "
            "open the enclosing front when closed, or re-observe before retrying"
        )
        return "Recovery: " + "; or ".join(recovery_parts) + f". Note: {_GUARD_CLEARING_ACTIONS}."

    def _check_pre_execution(
        self,
        *,
        skill: str,
        target_id: str | None,
        label: str | None,
        arm: str | None,
        target_pos: tuple[float, float, float] | None,
        target_last_seen: float | None = None,
        base_pose: tuple[float, float, float],
        holding_state: Any,
        is_dual_arm: bool,
        fixed_base: bool,
        arm_mounts: dict[str, tuple[float, float, float]] | None,
        reach_max: float,
        arm_held_map: dict[str, Any] | None,
        arm_requested: str | None,
        base_to_target_xy: float | None,
        action_sig: str | None,
        handover_from: str | None,
        tracked_object_count: int | None,
        episode_horizon: int | None,
    ) -> PreExecutionVerdict:
        issues: list[str] = []
        warnings: list[str] = []
        risk_floor = 0.0
        reason = ""
        recovery_hint = ""

        # 1. Lost-hold / empty-gripper place trap (adds physical recovery guidance from ledger history).
        # Only the latest pick transition (or the latest transition overall) counts, never a stale failure.
        if skill == "place" and not _holding_key(holding_state):
            latest_pick = self.last_entry(skill="pick")
            latest_any = self.last_entry()
            culprit: WorldTransition | None = None
            if (
                latest_pick is not None
                and latest_pick.status == "failed"
                and latest_pick.stop_reason in ("empty_grasp", "grasp_slip", "lost_hold")
            ):
                culprit = latest_pick
            elif latest_any is not None and latest_any.stop_reason in ("empty_grasp", "grasp_slip", "lost_hold"):
                culprit = latest_any
            if culprit is not None:
                hint = (
                    "Recent grasp did not secure the object (empty/lost hold). "
                    "Re-observe with look_around or ego_inspect to locate the object's live 3D pose, "
                    "re-grasp with adjusted alignment (or /ego/pixel-to-3d + /ego/move-tcp-delta + /ego/gripper), "
                    "and verify holding=True before calling place."
                )
                issues.append(f"world-icl precondition: gripper lost hold / empty after prior {culprit.skill}. {hint}")
                return PreExecutionVerdict(
                    feasible=False,
                    issues=tuple(issues),
                    risk_floor=0.95,
                    reason="lost_hold_before_place",
                    recovery_hint=hint,
                )

        # 2. Unrecovered identical retry blocker (one hard block per failed transition, then advisory)
        if skill in _MANIPULATION_SKILLS:
            prev_fail = self.last_failure(skill=skill, target_id=target_id, label=label, arm=arm)
            if (
                prev_fail is not None
                and prev_fail.stop_reason not in ("transport_timeout", "requires_reobserve")
                and not (prev_fail.postcondition or {}).get("requires_reobserve")
                and (prev_fail.action_sig or "") == (action_sig or "")
                and not prev_fail.made_progress()
                and not self._has_intervening_physical_change(
                    prev_fail,
                    current_base=base_pose,
                    current_arm=arm,
                    current_holding=holding_state,
                    current_target_pos=target_pos,
                )
                and not (target_last_seen is not None and target_last_seen > prev_fail.stamp + 1e-4)
            ):
                hint = self._repeat_recovery_hint(
                    skill=skill, prev_fail=prev_fail, arm=arm, is_dual_arm=is_dual_arm, fixed_base=fixed_base
                )
                tgt_desc = target_id or label or "target"
                arm_desc = f", arm={arm}" if arm else ""
                with self._lock:
                    already_blocked = prev_fail.seq in self._blocked_fail_seqs
                    if not already_blocked:
                        self._blocked_fail_seqs.add(prev_fail.seq)
                if already_blocked:
                    warnings.append(
                        f"world-icl repeat-failure advisory: {skill}({tgt_desc}{arm_desc}) is identical to an attempt "
                        f"that failed ({prev_fail.stop_reason}) and was already flagged once; allowing the retry. {hint}"
                    )
                    risk_floor = max(risk_floor, _ADVISORY_RISK_FLOOR)
                    reason = "unrecovered_identical_retry_advisory"
                    recovery_hint = hint
                else:
                    issues.append(
                        f"world-icl repeat-failure guard: {skill}({tgt_desc}{arm_desc}) just failed "
                        f"({prev_fail.stop_reason}) with no change in base pose, arm choice, holding state, "
                        f"target 3D pose, or action parameters; repeating the identical action will fail again. {hint}"
                    )
                    return PreExecutionVerdict(
                        feasible=False,
                        issues=tuple(issues),
                        risk_floor=0.95,
                        reason="unrecovered_identical_retry",
                        recovery_hint=hint,
                    )

        # 3. Bimanual cross-body overreach guard (general dual-arm kinematics).
        # Skipped for a planned handover; advisory inside the stock reach envelope.
        if (
            is_dual_arm
            and not handover_from
            and target_pos is not None
            and arm in ("left", "right")
            and arm_mounts
            and "left" in arm_mounts
            and "right" in arm_mounts
            and skill in ("pick", "open", "close", "press", "turn_on", "turn_off")
        ):
            opp = "right" if arm == "left" else "left"
            opp_held = (arm_held_map or {}).get(opp)
            if opp_held is None or opp_held is False:
                bx, by, byaw = base_pose
                c, s = math.cos(byaw), math.sin(byaw)
                ml = arm_mounts[arm]
                mo = arm_mounts[opp]
                w_sel = (bx + c * ml[0] - s * ml[1], by + s * ml[0] + c * ml[1])
                w_opp = (bx + c * mo[0] - s * mo[1], by + s * mo[0] + c * mo[1])
                d_sel = math.hypot(target_pos[0] - w_sel[0], target_pos[1] - w_sel[1])
                d_opp = math.hypot(target_pos[0] - w_opp[0], target_pos[1] - w_opp[1])
                if d_sel > reach_max * 0.98 and d_opp <= reach_max * 0.92 and (d_sel - d_opp) >= 0.10:
                    hint = (
                        f"Target is {d_sel:.2f}m from {arm} arm mount (near/beyond {reach_max:.2f}m reach) "
                        f"but only {d_opp:.2f}m from free {opp} arm; retry with arm='{opp}'."
                    )
                    in_envelope = d_sel <= reach_max + _STOCK_REACH_SLACK_M
                    if (fixed_base or arm_requested in ("left", "right")) and not in_envelope:
                        issues.append(f"world-icl bimanual cross-body overreach: {hint}")
                        return PreExecutionVerdict(
                            feasible=False,
                            issues=tuple(issues),
                            risk_floor=0.90,
                            reason="bimanual_cross_body_overreach",
                            recovery_hint=hint,
                        )
                    warnings.append(f"world-icl bimanual cross-body advisory: {hint}")
                    risk_floor = max(risk_floor, _ADVISORY_RISK_FLOOR)
                    if not reason:
                        reason = "bimanual_cross_body_warning"
                        recovery_hint = hint

        # 4. Mobile-base reach shortfall guard after a reach failure on the SAME target (one block each)
        if (
            not fixed_base
            and target_id is not None
            and skill in _MANIPULATION_SKILLS
            and base_to_target_xy is not None
            and base_to_target_xy > reach_max + 0.25
        ):
            recent_reach_fail = self.last_failure(target_id=target_id)
            if recent_reach_fail is not None and recent_reach_fail.stop_reason in (
                "base_stalled",
                "out_of_reach",
                "budget_exceeded",
                "stalled",
            ):
                if not _base_changed(base_pose, recent_reach_fail.base_pose):
                    hint = (
                        f"Target is {base_to_target_xy:.2f}m away (arm reach ~{reach_max:.2f}m) and base "
                        "has not moved since the prior reach/stall failure. Move base laterally or adjust "
                        'standoff with POST /ego/base-delta {"dx": ..., "dy": ..., "frame": "robot"} first.'
                    )
                    with self._lock:
                        already_blocked = recent_reach_fail.seq in self._blocked_reach_seqs
                        if not already_blocked:
                            self._blocked_reach_seqs.add(recent_reach_fail.seq)
                    if already_blocked:
                        warnings.append(f"world-icl mobile-base reach advisory: {hint}")
                        risk_floor = max(risk_floor, _ADVISORY_RISK_FLOOR)
                        if not reason:
                            reason = "mobile_base_reach_advisory"
                            recovery_hint = hint
                    else:
                        issues.append(f"world-icl mobile-base reach shortfall: {hint}")
                        return PreExecutionVerdict(
                            feasible=False,
                            issues=tuple(issues),
                            risk_floor=0.92,
                            reason="mobile_base_reach_shortfall",
                            recovery_hint=hint,
                        )

        # 5. Short-horizon repeated look_around conservation guard (one-shot cap when objects already tracked)
        if skill == "look_around" and tracked_object_count is not None and tracked_object_count >= 1:
            prev_look = self.last_entry(skill="look_around")
            if prev_look is not None and not _base_changed(base_pose, prev_look.base_pose):
                with self._lock:
                    intervening_base = any(
                        e.seq > prev_look.seq and _base_changed(e.base_pose, prev_look.base_pose)
                        for e in self._entries
                    )
                if not intervening_base:
                    hint = (
                        f"{tracked_object_count} non-structural object(s) are already tracked in Ego-State and the "
                        "base has not moved since the previous look_around. Use ego_state()/ego_observe() to read "
                        "tracked targets or move the base / execute manipulation directly instead of repeating look_around."
                    )
                    if episode_horizon is not None and episode_horizon <= 60:
                        with self._lock:
                            already_blocked = prev_look.seq in self._blocked_look_seqs
                            if not already_blocked:
                                self._blocked_look_seqs.add(prev_look.seq)
                        if already_blocked:
                            warnings.append(f"world-icl short-horizon look_around advisory: {hint}")
                            risk_floor = max(risk_floor, _ADVISORY_RISK_FLOOR)
                            if not reason:
                                reason = "redundant_look_around_advisory"
                                recovery_hint = hint
                        else:
                            issues.append(f"world-icl short-horizon step conservation: {hint}")
                            return PreExecutionVerdict(
                                feasible=False,
                                issues=tuple(issues),
                                risk_floor=0.90,
                                reason="redundant_look_around",
                                recovery_hint=hint,
                            )
                    else:
                        warnings.append(f"world-icl look_around advisory: {hint}")
                        if not reason:
                            reason = "redundant_look_around_warning"
                            recovery_hint = hint

        return PreExecutionVerdict(
            feasible=True,
            issues=tuple(issues),
            warnings=tuple(warnings),
            risk_floor=risk_floor,
            reason=reason,
            recovery_hint=recovery_hint,
        )

    def diagnose_physical_failure(
        self,
        *,
        failure: dict[str, Any],
        is_dual_arm: bool,
        fixed_base: bool,
        consecutive_failures: int = 0,
        horizon_remaining_ratio: float | None = None,
    ) -> PhysicalDiagnosis | None:
        """Analyze recent physical transitions and return a structured recovery diagnosis."""
        message = str(failure.get("message") or "")
        msg_l = message.lower()
        args = failure.get("arguments") or {}
        if isinstance(args.get("params"), dict):
            args = {**args["params"], **args}
        target_arg = next(
            (args.get(k) for k in ("target", "on", "entity", "support", "part") if isinstance(args.get(k), str)),
            None,
        )
        skill_arg = str(args.get("skill") or failure.get("tool") or "").strip().lower()

        # Only the latest transition is evidence for this failure; an older failure is stale/unrelated.
        latest = self.latest_failure()
        if latest is not None:
            if target_arg is not None and latest.target_id is not None and latest.target_id != target_arg:
                latest = None
            elif (
                skill_arg in (_MANIPULATION_SKILLS | {"navigate"})
                and latest.skill != skill_arg
                and not latest.skill.startswith("atomic_")
            ):
                latest = None
        evidence: dict[str, Any] = {
            "consecutiveFailures": int(consecutive_failures),
            "fixedBase": bool(fixed_base),
            "isDualArm": bool(is_dual_arm),
            "horizonRemainingRatio": (
                round(float(horizon_remaining_ratio), 3) if horizon_remaining_ratio is not None else None
            ),
        }
        if latest is not None:
            evidence["lastFailure"] = latest.to_dict()

        tight_horizon = horizon_remaining_ratio is not None and horizon_remaining_ratio <= _TIGHT_HORIZON_RATIO
        atomic_tip = _atomic_pattern_snippet(fixed_base, is_dual_arm)

        # 0. Transient transport/RPC timeout (non-physical — must precede grasp/articulation inference)
        is_transport = (
            (latest is not None and latest.stop_reason == "transport_timeout")
            or any(tok in msg_l for tok in _TRANSPORT_TIMEOUT_TOKENS)
        )
        if is_transport:
            advice = (
                "Transient transport or RPC timeout occurred during robot communication (not a confirmed physical "
                "grasp or articulation miss). Call tools.ego_state() first to inspect whether the robot or target "
                "already moved before retrying or adjusting the next action."
            )
            return PhysicalDiagnosis(
                key="transport_timeout",
                label="通信超时（非物理操作失败，请先核对实时状态）",
                advice=advice,
                evidence=evidence,
            )

        # 1. Articulation zero-displacement (open / close / press / turn_on / turn_off)
        is_artic_msg = any(
            tok in msg_l
            for tok in (
                "handle_displacement_m=0.000",
                "missed/slipped handle",
                "lever failed",
                "door did not",
                "drawer did not",
            )
        )
        is_artic_ledger = (
            latest is not None
            and (
                latest.stop_reason == "articulation_zero_displacement"
                or (latest.skill in _ARTICULATION_SKILLS and latest.obj_disp < _ARTICULATION_MIN_DISP_M)
            )
        )
        if is_artic_ledger or is_artic_msg or (skill_arg in _ARTICULATION_SKILLS and "zero" in msg_l):
            disp_m = latest.obj_disp if latest is not None else 0.0
            evidence["displacementM"] = round(float(disp_m), 4)
            base_tip = (
                ""
                if fixed_base
                else " On this mobile base, back up 0.10–0.18 m via /ego/base-delta if a hinged door or drawer swings into the base."
            )
            advice = (
                f"Articulation produced negligible displacement ({disp_m:.3f}m): contact likely missed the handle/button "
                "or pushed/pulled off-axis. Note: even a macro press returning succeeded does not prove actuation — "
                "verify state/position change in ego_state/ego_observe, re-observe closely (ego_inspect or "
                "/ego/color-blobs + /ego/pixel-to-3d on the exact handle/knob/button), and probe along the "
                f"pull/push/tangent direction with bounded /ego/move-tcp-delta steps before retrying.{base_tip} {atomic_tip}"
            )
            return PhysicalDiagnosis(
                key="articulation_zero_displacement",
                label="铰接/按键零位移（把手未对准或推拉轴偏差）",
                advice=advice,
                evidence=evidence,
            )

        # 1b. Placed object rolled/bounced out of target container
        is_rolled_out = (
            (latest is not None and latest.stop_reason == "rolled_out_after_place")
            or "rolled_out" in msg_l
        )
        if is_rolled_out:
            esc_id = latest.postcondition.get("rolled_out_to") if latest is not None else None
            esc_ref = f" ({esc_id})" if esc_id else ""
            advice = (
                f"Released object rolled or bounced outside the target container{esc_ref} and is NOT seated inside. "
                "Do not declare completion: call ego_state() to confirm the escaped object's live entity ID, "
                f"re-pick it, and release lower inside the container interior before retracting. {atomic_tip}"
            )
            return PhysicalDiagnosis(
                key="rolled_out_after_place",
                label="放置后物体滚出容器（需重新抓取并低位放入）",
                advice=advice,
                evidence=evidence,
            )

        # 2. Bimanual alignment / handover / dual-arm conflict (check before generic lost-hold so
        # handover drops like donor_retained=False keep dual-arm handover recovery guidance)
        is_bimanual = is_dual_arm and (
            (latest is not None and latest.stop_reason == "bimanual_conflict")
            or skill_arg in ("assemble_onto", "fasten_onto", "insert_screw_into_hole")
            or any(
                tok in msg_l
                for tok in (
                    "both grippers",
                    "handover",
                    "donor_retained",
                    "midline transit",
                    "receiving gripper",
                    "cross-body",
                    "other arm",
                    "left gripper already holds",
                    "right gripper already holds",
                    "bimanual",
                    "assemble_onto",
                    "seating",
                )
            )
        )
        if is_bimanual:
            handover_drop_note = (
                " Handover release dropped the object (donor_retained=False): verify live 3D pose, re-grasp firmly, "
                "and ALWAYS confirm the receiving gripper holds the object (holding=True) before opening the donor gripper."
                if ("donor_retained=false" in msg_l or "dropped object during midline" in msg_l)
                else ""
            )
            advice = (
                "Dual-arm coordination, handover, or mating alignment issue detected. Check holdingLeft/holdingRight in "
                "ego_state; during bimanual handover, confirm receiver gripper hold before opening the donor gripper. "
                "For bimanual mating/assembly (assemble_onto), never equate macro succeeded with physical seating: "
                "verify relative alignment in ego_state/ego_observe and apply small bounded axial /ego/move-tcp-delta "
                f"corrections.{handover_drop_note} {atomic_tip}"
            )
            return PhysicalDiagnosis(
                key="bimanual_alignment_or_handover",
                label="双臂分工/交接或对准冲突",
                advice=advice,
                evidence=evidence,
            )

        # 3. Empty grasp / grasp slip / lost hold
        is_lost_hold = (
            (latest is not None and latest.stop_reason in ("empty_grasp", "grasp_slip", "lost_hold"))
            or any(
                tok in msg_l
                for tok in (
                    "empty_grasp",
                    "grasp_slip",
                    "lost hold",
                    "gripper is empty",
                    "holding=false",
                    "missed the",
                    "did not grasp",
                    "dropped",
                )
            )
        )
        if is_lost_hold:
            subkey = latest.stop_reason if (latest is not None and latest.stop_reason in ("empty_grasp", "grasp_slip", "lost_hold")) else "empty_grasp"
            if "lost hold" in msg_l or "gripper is empty" in msg_l:
                subkey = "lost_hold"
            elif "slip" in msg_l or "dropped" in msg_l:
                subkey = "grasp_slip"
            arm_note = (
                " On this dual-arm body, consider switching to the closer arm if the current approach angle is obstructed."
                if is_dual_arm
                else ""
            )
            lifted_pc = latest.postcondition.get("lifted_dz_m") if latest is not None else None
            zero_lift = (
                "lifted_dz_m=0.000" in msg_l
                or "lifted_dz_m=0.0" in msg_l
                or (isinstance(lifted_pc, (int, float)) and not isinstance(lifted_pc, bool) and float(lifted_pc) < 0.005)
            )
            zero_lift_note = (
                " Zero vertical lift (lifted_dz_m=0.000m) indicates the gripper closed above or off-center of a low "
                "tabletop target: check live 3D z via ego_observe/pixel-to-3d, then descend incrementally with "
                "POST /ego/move-tcp-delta (dz < 0) until aligned before POST /ego/gripper close."
                if zero_lift
                else ""
            )
            advice = (
                "Gripper did not retain the target object (empty grasp / slip / lost hold). "
                "Call look_around or ego_inspect first to confirm whether the object shifted or rolled, "
                "verify its live 3D center and depth, then re-grasp with adjusted approach/depth or use "
                f"slow-path pixel-to-3d -> move-tcp-delta -> gripper close.{zero_lift_note}{arm_note} {atomic_tip}"
            )
            return PhysicalDiagnosis(
                key=subkey,
                label="空抓或持物滑脱（夹爪未稳定持物）",
                advice=advice,
                evidence=evidence,
            )

        # 4. Reachability or mobile-base offset (check before generic stall so "base stalled" maps here)
        is_reach = (
            (latest is not None and latest.stop_reason in ("out_of_reach", "base_stalled", "contact_stopped"))
            or any(
                tok in msg_l
                for tok in (
                    "out of range",
                    "unreachable",
                    "lift range",
                    "base stalled",
                    "base is blocked",
                    "too far",
                    "off fixed arm",
                    "reach shortfall",
                )
            )
        )
        if is_reach and not (tight_horizon and consecutive_failures >= 1):
            if not fixed_base:
                advice = (
                    "Target is outside current arm reach or the mobile base stalled against a fixture. "
                    "Do not retry from the exact same base pose: reposition standoff/lateral offset via "
                    'navigate or POST /ego/base-delta {"dx": ..., "dy": ..., "dyaw": ..., "frame": "robot"} '
                    f"to bring the target into mid-reach clearance, then re-observe and act. {atomic_tip}"
                )
            elif is_dual_arm:
                advice = (
                    "Target is outside the selected arm's fixed-base reach envelope. "
                    "Switch to the opposite arm closer to the target, or use a mid-air bimanual handover if "
                    f"already held by the far arm. {atomic_tip}"
                )
            else:
                advice = (
                    "Target lies near or beyond the fixed-base arm workspace boundary. "
                    "Re-observe to verify the 3D position is not a background/depth artifact, then approach "
                    f"with bounded /ego/move-tcp-delta steps inside the reachable envelope. {atomic_tip}"
                )
            return PhysicalDiagnosis(
                key="reach_or_base_offset",
                label="可达性受限或底盘停靠偏置",
                advice=advice,
                evidence=evidence,
            )

        # 5. Horizon tight or per-skill stall / budget exceeded
        is_stall_or_budget = (
            (latest is not None and latest.stop_reason in ("budget_exceeded", "stalled"))
            or any(tok in msg_l for tok in ("per-skill budget", "budget_exceeded", "stalled", "repeat-failure guard"))
            or (tight_horizon and consecutive_failures >= 1)
        )
        if is_stall_or_budget:
            rem_note = (
                f" Remaining episode horizon ratio is tight ({horizon_remaining_ratio:.0%})."
                if horizon_remaining_ratio is not None
                else ""
            )
            advice = (
                f"Macro skill stalled, hit its per-skill step budget, or repeated without state progress.{rem_note} "
                "Stop repeating the same high-level macro call; immediately switch to targeted slow-path atomic steps "
                f"(measure live 3D point -> bounded TCP/base delta -> gripper action -> verify state). {atomic_tip}"
            )
            return PhysicalDiagnosis(
                key="horizon_or_stall_recovery",
                label="步数预算紧张或动作停滞（需切入原子慢路径恢复）",
                advice=advice,
                evidence=evidence,
            )

        # 6. Repeated failure fallback -> horizon_or_stall_recovery
        if consecutive_failures >= 2:
            advice = (
                f"Consecutive skill failures ({consecutive_failures}) detected. "
                "Avoid repeating identical macro plans; re-observe live state and execute explicit slow-path "
                f"atomic steps with postcondition verification. {atomic_tip}"
            )
            return PhysicalDiagnosis(
                key="horizon_or_stall_recovery",
                label="连续失败恢复（建议切入慢路径原子操作）",
                advice=advice,
                evidence=evidence,
            )

        return None


def should_attach_atomic_api(
    job_dict: dict[str, Any],
    *,
    consecutive_failures: int,
    horizon_remaining_ratio: float | None = None,
    ledger: EpisodeWorldLedger | None = None,
    enabled: bool | None = None,
) -> bool:
    """Decide whether a failed job payload should carry the slow-path atomicApi escape hatch."""
    if job_dict.get("state") != "failed":
        return False
    if int(consecutive_failures) >= 2:
        return True
    active = world_icl_blocking_enabled() if enabled is None else bool(enabled)
    if not active:
        return False
    pc = job_dict.get("postcondition") or {}
    if pc.get("budget_exceeded") or pc.get("stalled"):
        return True
    if horizon_remaining_ratio is not None and horizon_remaining_ratio <= _TIGHT_HORIZON_RATIO:
        return True
    if ledger is not None:
        last = ledger.latest_failure()
        if last is not None and last.stop_reason in ("articulation_zero_displacement", "base_stalled"):
            return True
    return False
