"""Pre-insertion clearance and terminal feedback for a cup carried by an X5."""

import numpy as np
from rap.adapters.robodojo import pyrua_planner as planner

from .clearance import swept
from .device import check, kin, mm
from .insertion import checked_feedback
from .recovery import AttemptFailed


class AlignmentMiss(RuntimeError):
    """XR finished dispatching the exact trajectory but did not reach tolerance."""

    def __init__(self, report):
        super().__init__("alignment outside tolerance")
        self.report = report


def miss(b, a, reply, step, goal):
    f = checked_feedback(b, a, reply, step)
    actual = b.tcp[a]
    e = float(np.linalg.norm(goal[:3, 3] - actual[:3, 3]) * 1000)
    r = float(kin.rotation_error(goal[:3, :3], actual[:3, :3]))
    check(
        e <= 3
        and r <= 1
        and abs(e - 1000 * f["position_error_m"]) < 0.1
        and abs(r - np.degrees(f["orientation_error_rad"])) < 0.1,
        "alignment feedback mismatch or large error",
    )
    return AlignmentMiss(
        dict(
            request=reply["request_id"],
            positionErrorMM=e,
            rotationErrorDeg=r,
            xrTargetReached=False,
            executedSteps=b.step - step,
        )
    )


def rack_region(b, a, k):
    """Exclude the held object and the moving crossbar, in measured TCP coordinates."""
    if hasattr(b, "rack_points"):
        return b.rack_points
    p = b.cloud("front").reshape(-1, 3)
    p = p[(np.linalg.norm(p - k["tip"], axis=1) < 170) & (p[:, 2] > 75)]
    T = b.tcp[a]
    local = (p - mm(T[:3, 3])) @ T[:3, :3]
    # The far corners of the jaw rail extend beyond the carried-object mask.
    # Use the rail box in wrist_clearance plus 5 mm for surface depth variation.
    rail = np.all((local >= [-95, -95, -12]) & (local <= [-67, 95, 12]), axis=1)
    return p[(np.linalg.norm(local, axis=1) > 115) & ~rail]


def margin(b, a, poses, m, g, k, env):
    """Check the carried cylinder and handle envelope at every joint sample."""
    from .motion import pose, route

    p = rack_region(b, a, k)
    # Include modelled shafts behind occluders. Only used before entering the rack.
    samples, radii = env
    p = np.vstack([samples, p])
    radii = np.r_[radii, np.zeros(len(p) - len(samples))]
    R = pose(g["points"][1], g["yaw"])[:3, :3]
    rim = R.T @ (m["center"] - g["points"][1])
    eye = R.T @ m["eye"]
    handle_radius = min(25.0, max(18.0, float(np.linalg.norm(m["eye"][:2]) - m["radius"] + 9)))
    tool = np.array(b.spec["tcp_frames"][a]["T_eef_tcp"])
    q = b.q[a]
    cost = 0
    worst = np.inf
    for goal in poses:
        qs, _ = route(b, a, q, goal)
        cost += len(qs) + 3
        for q in qs:
            P = kin.fk(a, q) @ tool
            rel = (p - mm(P[:3, 3])) @ P[:3, :3] - rim
            cyl = np.maximum(
                np.linalg.norm(rel[:, 1:], axis=1) - m["radius"],
                np.maximum(-rel[:, 0], rel[:, 0] - m["center"][2]),
            )
            loop = np.linalg.norm(rel - eye, axis=1) - handle_radius
            worst = min(worst, float(np.min(np.minimum(cyl, loop) - radii)))
    return worst, cost


def staging(b, a, m, g, k, goal, env):
    direct, cost = margin(b, a, [goal], m, g, k, env)
    info = dict(step=b.step, directMM=direct, offsetMM=0, screenedMM=direct)
    if direct >= 3:
        return goal, info
    u = k["axis"] / np.linalg.norm(k["axis"])
    for dist in (25.0, 35.0, 18.0, 45.0):
        outside = goal.copy()
        outside[:3, 3] += u * (dist / 1000)
        try:
            if min(swept([b.tcp[a], outside], env)) < 3:
                continue
            clearance, cost = margin(b, a, [outside], m, g, k, env)
        except (planner.PlanningError, RuntimeError):
            continue
        if clearance >= 6 and b.step + cost + 130 < 800:
            info.update(offsetMM=dist, screenedMM=clearance)
            return outside, info
    raise AttemptFailed("no clear outer alignment with carried cup", "lift-uncertain")


def decide(report, before, after, measurement):
    # An XR miss never becomes an arrived receipt. Only an observed cup outside
    # the tip can start a fresh visual plan. Never repeat the old command.
    stable = 1.5 < after < 32 and abs(before - after) < 1.5
    visible = (
        measurement["mode"] == "observed"
        and measurement["directAgeSteps"] == 0
        and measurement["sigmaMM"] <= 4
        and measurement["outside_mm"] >= 20
        and measurement["lateral_mm"] <= 35
    )
    return "replan" if stable and visible else "return"
