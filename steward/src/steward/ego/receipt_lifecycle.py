"""Execution lifecycle of a skill receipt: admitted → controller_ack → state_reached → outcome_verified.

The first three stages describe motor execution; they are recorded by the executor as the job
runs.  ``outcome_verified`` is different in kind: it is an *independent* judgement derived from
post-execution evidence (a fresh post-release observation, a load-binding check, assembly checks),
never from ``job.state == "succeeded"`` alone.  A skill can finish kinematically ("succeeded")
while its physical result stays ``unknown``; that combination is flagged ``unverifiedSuccess`` so
neither the planner nor an evaluator mistakes a motion acknowledgement for a verified outcome.
"""

from __future__ import annotations

import math
import time

STAGES = ("admitted", "controller_ack", "state_reached", "outcome_verified")

VERIFIED = "verified"
FAILED = "failed"
UNKNOWN = "unknown"

# Assembly skills whose postcondition carries per-check [bool | None, …, reason] rows.
_ASSEMBLY_SKILLS = frozenset({
    "seat_screw", "fasten_onto", "assemble_onto", "drive_screw",
    "insert_screw_into_hole", "flip_assembly", "regrasp_upright", "complete_assembly",
})
# Priority order of decisive assembly checks: the first one present decides the outcome.
_DECISIVE_CHECKS = ("completionGate", "seatDelivery")


def _wall() -> float:
    return round(time.time(), 3)


def admitted(receipt_id: str, skill: str, stamp: float | None = None) -> dict:
    """Create the lifecycle record at the moment a validated receipt is admitted for execution."""
    return {
        "receipt": receipt_id,
        "skill": skill,
        "stage": "admitted",
        "stages": {"admitted": {"at": stamp, "wall": _wall()}},
        "outcome": None,
    }


def controller_ack(job, stamp: float | None = None) -> dict | None:
    """The executor thread picked the job up and preparation passed."""
    lc = getattr(job, "lifecycle", None)
    if lc is None or "controller_ack" in lc["stages"]:
        return lc
    lc["stages"]["controller_ack"] = {"at": stamp, "wall": _wall()}
    lc["stage"] = "controller_ack"
    return lc


def finish(job, stamp: float | None = None) -> dict | None:
    """Close motor execution (state_reached) and run the independent outcome verification once.

    Idempotent: a job whose lifecycle is already closed is left untouched.
    """
    lc = getattr(job, "lifecycle", None)
    if lc is None:
        return None
    if "state_reached" not in lc["stages"]:
        lc["stages"]["state_reached"] = {
            "at": stamp, "wall": _wall(),
            "terminal": job.state,
            "reached": job.state == "succeeded",
        }
        lc["stage"] = "state_reached"
    verify(job, stamp=stamp)
    return lc


def verify(job, stamp: float | None = None) -> dict | None:
    """Independent outcome verification; computes the verdict once and returns it."""
    lc = getattr(job, "lifecycle", None)
    if lc is None:
        return None
    if lc.get("outcome") is not None:
        return lc["outcome"]
    outcome = _judge(job)
    outcome["at"] = stamp
    lc["outcome"] = outcome
    lc["stages"]["outcome_verified"] = {
        "at": stamp, "wall": _wall(),
        "status": outcome["status"],
        "source": outcome["source"],
    }
    lc["stage"] = "outcome_verified"
    return outcome


def _verdict(status: str, verified, source: str, reason: str, evidence=None) -> dict:
    return {"status": status, "verified": verified, "source": source, "reason": reason,
            **({"evidence": evidence} if evidence is not None else {})}


def _place_evidence(post: dict) -> dict:
    evidence = {k: post[k] for k in ("status", "entity", "deltaXYM", "observation") if k in post}
    orientation = post.get("orientation")
    if isinstance(orientation, dict):
        evidence["orientation"] = {k: orientation.get(k) for k in ("status", "axisDeltaDeg", "directedDeltaDeg")}
    return evidence


def _grasp_evidence(post: dict) -> dict:
    return {k: post[k] for k in ("bindingStatus", "holdingDetected", "requestedTarget",
                                 "transportCommitted", "bindingUnconfirmed") if k in post}


def _wrap(angle: float) -> float:
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


def _judge_kind(kind: str, post: dict) -> dict | None:
    """Verdicts for skills whose evidence carries an explicit ``kind`` (navigate / drawer / pour / wipe)."""
    if kind == "navigate":
        term = post.get("terminal") or {}
        tx, ty, tyaw = post.get("targetX"), post.get("targetY"), post.get("targetYaw")
        if tx is None or ty is None or tyaw is None or not all(k in term for k in ("x", "y", "yaw")):
            return _verdict(UNKNOWN, None, "navigation_terminal_pose",
                            "terminal pose evidence is incomplete",
                            {k: post.get(k) for k in ("terminal", "targetX", "targetY", "targetYaw", "positionTol", "yawTol")})
        dist = math.hypot(float(term["x"]) - float(tx), float(term["y"]) - float(ty))
        yaw_err = _wrap(float(term["yaw"]) - float(tyaw))
        ptol, ytol = float(post.get("positionTol", 0.05)), float(post.get("yawTol", 0.05))
        evidence = {"terminal": term, "target": {"x": float(tx), "y": float(ty), "yaw": float(tyaw)},
                    "distanceM": round(dist, 4), "yawErrRad": round(yaw_err, 4),
                    "positionTol": ptol, "yawTol": ytol}
        if dist <= ptol and abs(yaw_err) <= ytol:
            return _verdict(VERIFIED, True, "navigation_terminal_pose",
                            "odometry readback is at the planned target within tolerance", evidence)
        return _verdict(FAILED, False, "navigation_terminal_pose",
                        f"odometry readback is {dist:.3f} m / {yaw_err:.3f} rad from the target", evidence)

    if kind == "drawer":
        measured, planned = post.get("measuredM"), post.get("plannedM")
        if measured is None:
            return _verdict(UNKNOWN, None, "drawer_travel", "no measured drawer travel on the job")
        measured, planned = float(measured), float(planned or 0.0)
        min_travel = post.get("minTravelM")
        min_travel = float(min_travel) if min_travel is not None else (max(0.02, 0.5 * abs(planned)) if planned else 0.02)
        evidence = {"verb": post.get("verb"), "drawer": post.get("drawer"), "measuredM": measured,
                    "plannedM": planned, "minTravelM": min_travel}
        if planned and abs(measured) > 0.005 and (measured > 0) != (planned > 0):
            return _verdict(FAILED, False, "drawer_travel",
                            "drawer moved opposite to the commanded direction", evidence)
        if abs(measured) >= min_travel:
            return _verdict(VERIFIED, True, "drawer_travel",
                            "measured drawer travel reached the requested stroke", evidence)
        return _verdict(FAILED, False, "drawer_travel",
                        f"drawer travelled {abs(measured):.3f} m, short of {min_travel:.3f} m", evidence)

    if kind == "pour":
        before, after = post.get("contentsBefore"), post.get("contentsAfter")
        evidence = {"object": post.get("object"), "support": post.get("support"),
                    "tiltRoll": post.get("tiltRoll"), "contentsBefore": before, "contentsAfter": after}
        if before is None:
            return _verdict(UNKNOWN, None, "pour_contents",
                            "no carried-contents state source; observe where the contents landed", evidence)
        if not before:
            return _verdict(UNKNOWN, None, "pour_contents",
                            "no carried contents were tracked before the pour; nothing to verify", evidence)
        if not after:
            return _verdict(VERIFIED, True, "pour_contents",
                            "container emptied: no contents remain carried after the pour", evidence)
        return _verdict(FAILED, False, "pour_contents",
                        f"{len(after)} content(s) still carried after the pour", evidence)

    if kind == "wipe":
        return _verdict(UNKNOWN, None, "wipe_no_surface_sensor",
                        "surface cleanliness has no independent sensor; check with the camera",
                        {k: post.get(k) for k in ("object", "support", "strokeHalfM", "clothHeld")})
    return None


def _judge(job) -> dict:
    """Derive an outcome verdict from post-execution evidence, never from the executor's claim."""
    if job.state != "succeeded":
        return _verdict(FAILED, False, "executor_terminal_state",
                        f"skill ended {job.state}" + (f": {job.message}" if job.message else ""))
    post = job.postcondition if isinstance(job.postcondition, dict) else {}
    posterior = job.posterior if isinstance(job.posterior, dict) else {}
    skill = job.skill

    by_kind = _judge_kind(post.get("kind"), post) if post.get("kind") else None
    if by_kind is not None:
        return by_kind

    if skill in ("place", "place_floor", "tighten"):
        if post.get("status") == "observed":
            return _verdict(VERIFIED, True, "postcondition_observed",
                            "post-release observation measured the object", _place_evidence(post))
        if post.get("ok") is True:
            return _verdict(VERIFIED, True, "postcondition_ok",
                            "post-release evidence passed", _place_evidence(post))
        if posterior.get("observed"):
            return _verdict(VERIFIED, True, "posterior_look",
                            "post-release look observed the object",
                            {"observed": True, "p": posterior.get("p")})
        return _verdict(UNKNOWN, None, "place_postcondition",
                        post.get("reason") or "no post-release observation", _place_evidence(post))

    if skill == "pick":
        binding = post.get("bindingStatus")
        if binding == "verified":
            return _verdict(VERIFIED, True, "grasp_binding",
                            "load binding verified by post-lift observation", _grasp_evidence(post))
        if binding == "contradicted":
            return _verdict(FAILED, False, "grasp_binding",
                            "post-lift observation contradicts the intended load", _grasp_evidence(post))
        if binding == "tentative":
            return _verdict(UNKNOWN, None, "grasp_binding",
                            "load binding is tentative; observe before relying on it", _grasp_evidence(post))
        return _verdict(UNKNOWN, None, "grasp_binding",
                        "no grasp binding evidence on the job", _grasp_evidence(post))

    if skill in _ASSEMBLY_SKILLS:
        checks = {k: v[0] for k, v in post.items()
                  if isinstance(v, (list, tuple)) and v and isinstance(v[0], bool)}
        decisive = next((k for k in _DECISIVE_CHECKS if k in checks), None)
        if decisive is not None:
            evidence = {"decisive": decisive, "checks": checks}
            if checks[decisive]:
                return _verdict(VERIFIED, True, "assembly_postcondition",
                                f"postcondition.{decisive} passed", evidence)
            return _verdict(FAILED, False, "assembly_postcondition",
                            f"postcondition.{decisive} failed", evidence)
        return _verdict(UNKNOWN, None, "assembly_postcondition",
                        "no decisive assembly check on the job", {"checks": checks})

    if skill == "look_around":
        complete = post.get("coverageComplete")
        if complete is True:
            return _verdict(VERIFIED, True, "look_coverage",
                            "timed look reported complete angular coverage",
                            {"stopReason": post.get("stopReason"), "timedOut": post.get("timedOut")})
        return _verdict(UNKNOWN, None, "look_coverage",
                        f"look coverage not verified (stopReason={post.get('stopReason')})")

    return _verdict(UNKNOWN, None, "no_verifier",
                    f"no independent verifier for skill {skill!r}; "
                    "execution success alone does not verify the physical outcome")


def public(job) -> dict | None:
    """Serializable lifecycle view merged into ``Job.to_dict``; None for bare jobs."""
    lc = getattr(job, "lifecycle", None)
    if lc is None:
        return None
    outcome = lc.get("outcome")
    status = outcome["status"] if isinstance(outcome, dict) else UNKNOWN
    claimed = job.state == "succeeded"
    return {
        "stage": lc.get("stage"),
        "order": list(STAGES),
        "stages": {k: dict(v) for k, v in lc["stages"].items()},
        "outcome": dict(outcome) if isinstance(outcome, dict) else None,
        "claimedSuccess": claimed,
        "unverifiedSuccess": bool(claimed and status != VERIFIED),
    }
