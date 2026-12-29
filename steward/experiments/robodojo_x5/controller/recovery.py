"""Bounded pre-insertion cleanup for simulated RoboDojo X5 skill failures."""

import numpy as np
from rap.adapters.robodojo import pyrua_planner as planner

from .clearance import rack_environment, swept
from .device import check, dump, kin


class AttemptFailed(RuntimeError):
    def __init__(self, message, mode):
        super().__init__(message)
        self.mode = mode


def paths(b, a, mode, g, hooks, k):
    from .motion import pose, preview

    env = rack_environment(b, hooks)
    here = b.tcp[a].copy()

    def validate(before, after):
        full = before + after
        margin = float(min(swept([here] + [p for _, p in full], env)))
        check(margin >= 3, "insufficient clearance for cleanup")
        cost, _ = preview(b, a, full)
        check(cost + 65 < 800 - b.step, "insufficient cleanup budget")
        return before, after, margin

    if mode == "contact-lost":
        # Jaw no longer in the rim-grasp range. Never drag the object back
        # through the rack. Unload fingers first, then back out along the tool.
        away = here.copy()
        away[:3, 3] -= 0.060 * here[:3, 0]
        check(away[2, 3] >= here[2, 3] + 0.012, "no upward extraction")
        return validate([], [("extract", away)])
    _, down, high = g["points"]
    top = pose(high, g["yaw"])
    place = pose(down + np.array([0, 0, 6]), g["yaw"])
    after = [("lift-empty", top)]
    if mode == "missed-pick":
        return validate([], after)
    if mode == "lift-uncertain":
        return validate([("lower", place)], after)
    check(mode == "unseen" and k is not None, "unknown cleanup mode")
    # Still gripping a mug outside the rack. Back out along the branch,
    # then set it down at its original table location, never at rack height.
    u = k["axis"] / np.linalg.norm(k["axis"])
    for dist in (0.045, 0.03, 0.02):
        retreat = here.copy()
        retreat[:3, 3] += dist * u
        # Keep the return within the table workspace and back out along the shaft.
        if not np.isfinite(retreat).all():
            continue
        try:
            return validate([("retreat", retreat), ("carry-back", top), ("lower", place)], after)
        except (RuntimeError, planner.PlanningError):
            continue
    raise RuntimeError("no verified return path for held mug")


def recover(b, a, error, g, hooks, k):
    from . import motion

    mode = error.mode
    s = b.state()
    check(
        s["task"] == "hang_mugs_random"
        and s["episode_id"] == b.episode
        and not s["done"]
        and b.step == s["steps"]
        and b.gap["right" if a == "left" else "left"] > 70,
        "invalid recovery state",
    )
    q = b.q[a]
    limits = np.asarray(kin.JOINT_LIMITS)
    check(
        np.isfinite(q).all()
        and (q >= limits[:, 0] - 1e-5).all()
        and (q <= limits[:, 1] + 1e-5).all()
        and not kin.clearance_violations(a, q),
        "unsafe joints",
    )
    if mode in ("unseen", "lift-uncertain"):
        check(1.5 < b.gap[a] < 32, "unexpected grip before return")
    else:
        check(b.gap[a] <= 1.5 or b.gap[a] >= 32, "unknown rim grip")
    before, after, margin = paths(b, a, mode, g, hooks, k)
    log = dict(
        mode=mode,
        reason=str(error),
        step=b.step,
        arm=a,
        gapMM=b.gap[a],
        marginMM=margin,
        stages=[name for name, _ in before] + ["unload"] + [name for name, _ in after] + ["home"],
    )
    path = b.out / ("cleanup-%04d.json" % b.step)
    dump(path, log)
    for i, (name, P) in enumerate(before):
        if i:
            pending = before[i:] + after
            check(
                min(swept([b.tcp[a]] + [t for _, t in pending], rack_environment(b, hooks))) >= 3,
                "return path changed",
            )
            motion.preview(b, a, pending)
        motion.action(b, a, name, P)
        check(1.5 < b.gap[a] < 32, "contact changed on return")
    motion.action(b, a, "unload", grip=1.0)
    check(b.gap[a] > 70, "gripper still obstructed")
    # Opening a constrained hand can move the wrist. Check once more here.
    check(
        min(swept([b.tcp[a]] + [p for _, p in after], rack_environment(b, hooks))) >= 3,
        "exit obstructed",
    )
    motion.preview(b, a, after)
    for name, P in after:
        motion.action(b, a, name, P)
        check(b.gap[a] > 70, "jaw obstructed during extraction")
    motion.action(b, a, "home")
    check(b.gap[a] > 70 and not b.done and b.state()["steps"] == b.step, "return not confirmed")
    log.update(returnedStep=b.step, openMM=b.gap[a])
    dump(path, log)
    return log


def refresh(runtime):
    """Reacquire only unattempted, unambiguous table targets near their original rims."""
    from . import vision

    fresh = vision.mugs(runtime.b)
    matches = {}
    for key, m in runtime.items.items():
        if runtime.status[key] != "table":
            continue
        matches[key] = [
            i
            for i, n in enumerate(fresh)
            if np.linalg.norm(n["center"] - m["center"]) < 25 and abs(n["radius"] - m["radius"]) < 5
        ]
    for key, ids in matches.items():
        if len(ids) == 1 and sum(ids[0] in v for v in matches.values()) == 1:
            runtime.items[key] = fresh[ids[0]]
        else:
            runtime.status[key] = "unknown"
    return [key for key in matches if runtime.status[key] == "table"]
