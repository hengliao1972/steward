"""Advisory execution monitor. One instance per instruction, no controller or simulator access."""

from dataclasses import dataclass, field
from enum import StrEnum
from math import isfinite


class Status(StrEnum):
    CONTINUE = "continue"
    LOCAL_RECOVERY = "local_recovery"
    NEEDS_ASSISTANCE = "needs_assistance"
    SAFETY_STOP = "safety_stop"


@dataclass(frozen=True)
class Limits:
    """Diagnostic tolerances, not calibrated probabilities or actuator permissions."""

    max_sigma_mm: float = 4.0
    max_innovation_mm: float = 2.0
    min_scale_ratio: float = 0.5
    min_progress_ratio: float = 0.35
    min_improvement_mm: float = 2.0
    max_lateral_mm: float | None = None
    retries: int = 0

    def __post_init__(self):
        if (
            not all(
                isfinite(x) and x > 0
                for x in (
                    self.max_sigma_mm,
                    self.max_innovation_mm,
                    self.min_scale_ratio,
                    self.min_progress_ratio,
                    self.min_improvement_mm,
                )
            )
            or max(self.min_scale_ratio, self.min_progress_ratio) > 1
        ):
            raise ValueError("invalid tolerances")
        if self.max_lateral_mm is not None and not (
            isfinite(self.max_lateral_mm) and self.max_lateral_mm > 0
        ):
            raise ValueError("invalid lateral limit")
        if type(self.retries) is not int or self.retries < 0:
            raise ValueError("invalid retry count")


@dataclass(frozen=True)
class Sample:
    """Facts available at one control step. Omitted fields do not imply success."""

    step: int
    remaining: int
    safe: bool = True
    observer_permission_required: bool = False
    grip_ok: bool | None = None
    required_steps: int | None = None
    observed: bool | None = None
    last_view: bool = False
    pending_view: bool = False
    sigma_mm: float | None = None
    scale_ratio: float | None = None
    innovation_mm: float | None = None
    sources: int = 0
    lateral_mm: float | None = None
    requested_mm: float | None = None
    advanced_mm: float | None = None
    goal_error_mm: float | None = None
    missed: bool = False
    recoverable: bool = False
    at_retry_pose: bool = False
    final_approach: bool = False
    orientation_confirmed: bool | None = None
    # Before insertion, compare alignment with the proposed next instruction.
    entry_limit_mm: float | None = None


@dataclass(frozen=True)
class Decision:
    status: Status
    reason: str
    request: str | None = None


@dataclass
class ExecutionMonitor:
    """Consume chronological samples. Shadow replay can continue after a proposed stop."""

    limits: Limits = field(default_factory=Limits)
    last_step: int = field(default=-1, init=False)
    weak_frames: int = field(default=0, init=False)
    misses: int = field(default=0, init=False)
    best_error: float | None = field(default=None, init=False)

    def assess(self, x: Sample) -> Decision:
        if type(x.step) is not int or x.step <= self.last_step:
            raise ValueError("samples must advance within one instruction")
        self.last_step = x.step
        if any(type(n) is not int or n < 0 for n in (x.remaining, x.sources)) or (
            x.required_steps is not None
            and (type(x.required_steps) is not int or x.required_steps < 0)
        ):
            return Decision(Status.SAFETY_STOP, "invalid_measurement")
        if not x.safe:
            return Decision(Status.SAFETY_STOP, "unsafe_feedback")
        if x.grip_ok is False:
            return Decision(Status.SAFETY_STOP, "grip_lost")
        values = (
            x.sigma_mm,
            x.scale_ratio,
            x.innovation_mm,
            x.lateral_mm,
            x.requested_mm,
            x.goal_error_mm,
            x.entry_limit_mm,
        )
        if any(v is not None and (not isfinite(v) or v < 0) for v in values) or (
            x.advanced_mm is not None and not isfinite(x.advanced_mm)
        ):
            return Decision(Status.SAFETY_STOP, "invalid_measurement")
        p = self.limits
        if (
            x.lateral_mm is not None
            and p.max_lateral_mm is not None
            and x.lateral_mm > p.max_lateral_mm
        ):
            return Decision(Status.SAFETY_STOP, "lateral_limit")
        if x.remaining == 0 or (x.required_steps is not None and x.required_steps >= x.remaining):
            return Decision(Status.NEEDS_ASSISTANCE, "budget", "replan_within_budget")

        if x.entry_limit_mm is not None:
            if x.entry_limit_mm <= 0 or x.lateral_mm is None:
                return Decision(Status.SAFETY_STOP, "invalid_measurement")
            if x.lateral_mm > x.entry_limit_mm:
                if x.recoverable and x.observed and not x.missed:
                    return Decision(Status.NEEDS_ASSISTANCE, "off_axis", "backoff_realign")
                return Decision(Status.SAFETY_STOP, "no_safe_realign")

        if x.observer_permission_required:
            return Decision(Status.NEEDS_ASSISTANCE, "observer_permission", "authorize_survey")

        if x.observed is not None:
            weak = not x.observed or (x.sigma_mm is not None and x.sigma_mm > p.max_sigma_mm)
            self.weak_frames = self.weak_frames + 1 if weak else 0
            if weak and x.scale_ratio is not None and x.scale_ratio < p.min_scale_ratio:
                return Decision(Status.NEEDS_ASSISTANCE, "scale_conflict", "independent_view")
            loss_limit = 3 if x.pending_view else 2
            if self.weak_frames >= loss_limit or (weak and x.last_view):
                return Decision(Status.NEEDS_ASSISTANCE, "tracking_lost", "independent_view")
        if x.innovation_mm is not None and x.sources < 2 and x.innovation_mm > p.max_innovation_mm:
            return Decision(Status.NEEDS_ASSISTANCE, "center_jump", "independent_view")

        stalled = (
            x.requested_mm is not None
            and x.requested_mm > 0
            and x.advanced_mm is not None
            and (x.advanced_mm < p.min_progress_ratio * x.requested_mm)
        )
        if x.final_approach:
            if (
                x.missed
                and stalled
                and x.recoverable
                and x.observed
                and x.sources
                and not self.weak_frames
            ):
                self.misses += 1
                return Decision(Status.NEEDS_ASSISTANCE, "approach_stalled", "backoff_realign")
            return Decision(Status.SAFETY_STOP, "unconfirmed_approach_stall")
        if x.missed or stalled:
            self.misses += 1
            if x.orientation_confirmed is False:
                return Decision(
                    Status.NEEDS_ASSISTANCE, "uncertain_orientation", "measure_orientation"
                )
            if x.goal_error_mm is not None:
                if (
                    self.best_error is not None
                    and self.best_error - x.goal_error_mm < p.min_improvement_mm
                ):
                    return Decision(Status.NEEDS_ASSISTANCE, "no_progress", "change_strategy")
                self.best_error = x.goal_error_mm
            if self.misses <= p.retries and x.recoverable and not self.weak_frames:
                return Decision(Status.LOCAL_RECOVERY, "shortfall")
            return Decision(Status.NEEDS_ASSISTANCE, "unreached", "replan_motion")
        if self.misses and x.at_retry_pose and x.orientation_confirmed is not True:
            return Decision(Status.NEEDS_ASSISTANCE, "uncertain_orientation", "measure_orientation")
        if x.observed is not None and self.weak_frames:
            return Decision(Status.LOCAL_RECOVERY, "reobserve")
        return Decision(Status.CONTINUE, "within_limits")
