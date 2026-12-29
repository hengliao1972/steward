"""RoboDojo X5 wrist servo. Unit is mm. Only the caller can command a motion."""

from dataclasses import dataclass

import numpy as np
from rap.adapters.robodojo import pyrua_planner as planner

from .clearance import swept
from .device import check
from .motion import preview
from .recovery import AttemptFailed


@dataclass(frozen=True)
class Reading:
    step: int
    eye: np.ndarray
    travel: float
    cross: float
    gap: float


def guard(b, a, z):
    check(b.step == z.step and not b.done, "stale wrist observation or terminal episode")
    check(1.5 < z.gap < 32 and abs(z.gap - b.gap[a]) < 0.1, "grip changed since wrist observation")
    check(b.step < 720, "insufficient remaining steps for insertion and withdrawal")
    check(np.isfinite([z.travel, z.cross, *z.eye]).all() and z.cross >= 0, "bad handle estimate")


def retreat(b, a, k, env, z):
    """Reverse only along the outward shaft axis, never through the opening."""
    guard(b, a, z)
    check(z.travel <= -14 and z.cross <= 35, "insufficient evidence for axial retreat")
    u = k["axis"] / np.linalg.norm(k["axis"])
    for length in (14, 10, 7):
        T = b.tcp[a].copy()
        T[:3, 3] += length * u / 1000
        margin = float(min(swept([b.tcp[a], T], env)))
        if margin < 2:
            continue
        try:
            preview(b, a, [("backoff", T)])
        except (planner.PlanningError, RuntimeError):
            continue
        return T, length, margin
    raise RuntimeError("no verified outward retreat")


def restage(b, a, k, env, z, measure, move, event):
    """One pre-insertion outward-only recovery. No lateral motion in the tip guard band."""
    guard(b, a, z)
    s = b.spatial
    if (
        z.travel >= 0
        or z.cross > 35
        or s["mode"] != "observed"
        or s["step"] != b.step
        or s["sigmaMM"] > 4
        or abs(s["outside_mm"] + z.travel) > 0.01
    ):
        raise AttemptFailed("cannot verify staging pose", "unseen")
    u = k["axis"] / np.linalg.norm(k["axis"])
    for length in [29 + z.travel, 18.0, 14.0]:
        P = b.tcp[a].copy()
        P[:3, 3] += length * u / 1000
        margin = float(min(swept([b.tcp[a], P], env)))
        if margin < 3:
            continue
        try:
            cost, _ = preview(b, a, [("restage", P)])
        except (planner.PlanningError, RuntimeError):
            continue
        if b.step + cost + 95 >= 800:
            continue
        event("restage-plan", outwardMM=length, minMM=margin)
        move("restage", P)
        fresh = measure("reobserve")
        guard(b, a, fresh)
        if (
            fresh.step <= z.step
            or b.spatial["mode"] != "observed"
            or fresh.travel > -14
            or abs((z.travel - fresh.travel) - length) > 6
            or abs(z.gap - fresh.gap) > 1.5
        ):
            raise AttemptFailed("staging displacement not confirmed", "unseen")
        event("restaged", outsideMM=-fresh.travel)
        return fresh
    raise AttemptFailed("no verified staging path", "unseen")


def approach(
    b,
    a,
    k,
    env,
    measure,
    move,
    verify,
    plan,
    event,
    entry=None,
    *,
    correct=None,
    standoff=29,
    resurvey=False,
):
    """Read both handle edges after every correction and replan from that reading.

    Corrections can move sideways only in front of the hook. Inside the
    tip guard band we allow checked insertion, or abort and withdraw axially.
    """
    z = entry if entry is not None and entry.step == b.step else measure("entry")
    retries = 0
    for attempt in range(3):
        fault = None
        prior_cross = None
        for cycle in range(5):
            guard(b, a, z)
            if z.travel >= -8:
                if retries:
                    raise AttemptFailed("staging guard reached again", "unseen")
                z = restage(b, a, k, env, z, measure, move, event)
                retries += 1
                if correct:
                    z = correct(z)
                    guard(b, a, z)
                    if z.travel > -14:
                        raise AttemptFailed("lost standoff after rotation", "unseen")
            # Keep the requested standoff outside the rod until alignment settles.
            # First observation of each attempt is always used for centering.
            if cycle and z.cross > 10 and (prior_cross is None or z.cross > prior_cross - 3):
                fault = "drift"
                break
            centered = z.cross <= 4 and abs(z.travel + standoff) < 5
            # Use a confirmed exterior view before further translation can
            # occlude a rail. Keep all pivot, grip and path guards in Engine.
            if cycle and correct and b.spatial.get("normalAgeSteps") is not None:
                fresh = (
                    z.travel <= -20
                    and b.spatial.get("graspPose", {}).get("used")
                    and b.spatial.get("planeEvidence", {}).get("confirmed")
                    and b.spatial.get("directAgeSteps") == 0
                )
                if centered or fresh:
                    updated = correct(z)
                    if updated.step != z.step:
                        z = updated
                        continue
            if cycle and centered:
                break
            path = plan(z.eye)
            center = path[0][1].copy()
            delta = center[:3, 3] - b.tcp[a][:3, 3]
            length = float(np.linalg.norm(delta) * 1000)
            # Cap the requested translation so a major shift gets remeasured.
            # After an explicitly authorized withdrawal, sample the still-visible
            # loop again in the exterior zone before reaching the usual standoff.
            limit = 8 if resurvey and cycle == 0 else 18
            if length > limit:
                center[:3, 3] = b.tcp[a][:3, 3] + delta * (limit / length)
            try:
                verify([("center", center)] + path[1:])
            except RuntimeError as exc:
                fault = str(exc)
                break
            prior_cross = z.cross
            move("center", center)
            z = measure("centered")
        else:
            fault = "centering did not converge"
        if fault is None:
            # Approach in two strokes. Correct each against a fresh wrist frame.
            for offset, phase in ((15, "approach-tip"), (4, "at-tip")):
                guard(b, a, z)
                path = plan(z.eye)
                P = path[1][1].copy()
                u = k["axis"] / np.linalg.norm(k["axis"])
                P[:3, 3] += (offset - 4) * u / 1000
                try:
                    verify([(phase, P)] + path[2:])
                except RuntimeError as exc:
                    fault = str(exc)
                    break
                partial = move(phase, P)
                z = measure(phase)
                if partial is not None:
                    from .feedback import qualify

                    event("tip-feedback", xr=partial, crossMM=z.cross, outsideMM=-z.travel)
                    margin = qualify(b.spatial, b.step)
                    b.tip_feedback = dict(partial, marginMM=margin, outsideMM=-z.travel)
                    event("tip-replanned", marginMM=margin)
                if z.cross > 6 or abs(z.travel + offset) > 8:
                    fault = "tip alignment uncertain"
                    break
        if fault is None:
            guard(b, a, z)
            return z, retries
        # This branch is only reachable BEFORE the thread command. The cleanup
        # planner must still prove the outward path and stable grasp.
        if attempt >= 2 or z.travel > -14 or z.cross > 35:
            raise AttemptFailed("pre-insertion abort: " + fault, "unseen")
        try:
            T, length, margin = retreat(b, a, k, env, z)
        except RuntimeError as exc:
            raise AttemptFailed(str(exc), "unseen") from exc
        event(
            "recovery", attempt=attempt + 1, reason=fault, outwardMM=length, minMM=round(margin, 2)
        )
        move("backoff", T)
        new = measure("reobserve")
        guard(b, a, new)
        if (
            new.step <= z.step
            or new.travel > -17
            or new.travel >= z.travel - 2
            or abs(new.gap - z.gap) >= 3
        ):
            raise AttemptFailed("outward displacement or grip not confirmed", "unseen")
        z = new
        retries += 1
    raise RuntimeError("retry budget exhausted")
