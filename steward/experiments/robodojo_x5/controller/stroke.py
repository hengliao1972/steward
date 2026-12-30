"""One continuous axial stroke. Only a measured shortfall can start a retry."""

import numpy as np

from .clearance import swept
from .device import check
from .insertion import StrokeBlocked
from .motion import preview
from .parameters import move_limits
from .relations import unit
from .servo import guard
from .spatial_state import hand


def withdraw(b, a, engine, move, reading, distance, *, phase="reobserve"):
    """Follow the outward axis once and require a new observation of the same grasp."""
    guard(b, a, reading)
    check(0 < distance <= 28, "unsafe withdrawal distance")
    goal = b.tcp[a].copy()
    goal[:3, 3] += distance * unit(engine.track.hook["axis"]) / 1000
    check(min(swept([b.tcp[a], goal], engine.env)) >= 3, "obstructed withdrawal")
    preview(b, a, [("axial-backoff", goal)])
    move("axial-backoff", goal)
    result = engine.read(phase)
    guard(b, a, result)
    check(
        result.step > reading.step
        and result.travel < -14
        and abs(result.travel - reading.travel + distance) < 5
        and abs(result.gap - reading.gap) < 1.5
        and b.spatial["mode"] == "observed",
        "unconfirmed axial withdrawal",
    )
    return result


def insert(
    b,
    a,
    engine,
    reading,
    cmd,
    turn_limit,
    plan,
    move,
    verify,
    event,
    reserve,
    *,
    reference,
    assistance=None,
):
    """Verify the complete route before dispatch. Never operate the gripper."""
    limits = move_limits(cmd)
    maximum = limits["maxLateralErrorMM"]
    binding = b.binding
    start_gap = reading.gap
    attempt = 0

    def confirmed(z):
        guard(b, a, z)
        s = b.spatial
        check(
            b.binding == binding
            and s["identity"]["grasp_id"] == binding[1]
            and s["step"] == b.step
            and s["mode"] == "observed"
            and s["sourceViews"]
            and s["directAgeSteps"] == 0
            and s["sigmaMM"] <= 4
            and abs(z.gap - start_gap) < 1
            and z.cross <= maximum,
            "unconfirmed recovery observation",
        )

    while True:
        guard(b, a, reading)
        check(b.step + reserve + 15 < 800, "return budget reserved")
        check(
            -13 <= reading.travel < 0 and reading.cross <= maximum, "approach outside move limits"
        )
        hook = engine.track.hook
        axis = unit(hook["axis"])
        tip = hook["tip"].copy()
        path = plan(reference, hook, reading.eye)
        verify(path[2:])
        old = b.step
        try:
            shortfall = move(*path[2])
        except StrokeBlocked as exc:
            event("obstructed", attempt=attempt, **exc.report)
            check(
                limits["allowBackoff"] and attempt < limits["maxRetries"],
                "motion stopped: recovery not authorized or exhausted",
            )
            check(
                not b.done
                and b.step > old
                and b.step + reserve + 90 < 800
                and abs(b.gap[a] - start_gap) < 1
                and exc.report["lateralMM"] <= min(2, maximum)
                and exc.report["rotationErrorDeg"] < 1.8,
                "no validated return from obstruction",
            )
            # Validate both the pre-stroke reference and a fresh view before reversing.
            d = tip - hand(b, a).world(reading.eye)
            check(
                -15 <= d @ axis < 5 and np.linalg.norm(np.cross(d, axis)) <= maximum,
                "unsafe withdrawal origin",
            )
            current = engine.read("retry-observe")
            confirmed(current)
            check(
                -15 <= current.travel < 5 and abs(current.travel - d @ axis) < 3.5,
                "uncertain insertion depth",
            )
            if assistance:
                assistance.blocked(engine, limits, exc.report, abs(cmd["depthMM"] - current.travel))
            attempt += 1
            outside = withdraw(
                b, a, engine, move, current, 23 + current.travel, phase="retry-backoff"
            )
            confirmed(outside)
            check(outside.travel <= -18, "insufficient backoff")
            if assistance:
                assistance.backed_off(engine)
            before = b.step
            if limits["allowRotation"] and turn_limit:
                engine.pivot(b.tcp[a], plan, verify, move, min(3, turn_limit))
            if b.step != before:
                outside = engine.read("after-pivot")
                confirmed(outside)
            event("reacquired", attempt=attempt, rotated=b.step != before)
            # Rebuild from the measured pose. The failed goal is never replayed.
            reference = b.tcp[a].copy()
            approach = plan(reference, engine.track.hook, outside.eye)
            verify(approach[1:])
            move(*approach[1])
            reading = engine.read("retry-observe")
            confirmed(reading)
            continue

        check(
            not b.done
            and b.step > old
            and b.binding == binding
            and abs(b.gap[a] - start_gap) < 1.5,
            "changed grasp after stroke",
        )
        d = tip - hand(b, a).world(reading.eye)
        lateral = float(np.linalg.norm(np.cross(d, axis)))
        depth = float(d @ axis)
        check(lateral <= maximum and depth > 0, "stroke endpoint outside limits")
        report = dict(retries=attempt, axisDepthMM=depth, lateralMM=lateral, shortfall=shortfall)
        return path, report
