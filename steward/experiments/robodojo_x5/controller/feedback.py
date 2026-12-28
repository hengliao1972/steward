"""Only for held loads in the private X5 simulation."""

import math

import numpy as np

from .device import check, kin
from .features3d import fit_plane, remove_shaft
from .insertion import checked_feedback
from .relations import unit
from .spatial_state import angle, hand


def partial_tip(b, a, r, old, initial, gap, goal):
    f = checked_feedback(b, a, r, old)
    w = (goal[:3, 3] - initial[:3, 3]) * 1000
    delta = (b.tcp[a][:3, 3] - initial[:3, 3]) * 1000
    progress = float(delta @ unit(w))
    sideways = float(np.linalg.norm(np.cross(delta, unit(w))))
    err = float(np.linalg.norm(delta - w))
    rot = float(kin.rotation_error(goal[:3, :3], b.tcp[a][:3, :3]))
    check(
        6 <= np.linalg.norm(w) <= 18
        and 3 <= progress < np.linalg.norm(w)
        and sideways <= 2
        and err <= 8
        and rot < 2
        and abs(err - 1000 * f["position_error_m"]) < 0.1
        and abs(rot - np.degrees(f["orientation_error_rad"])) < 0.1
        and 1.5 < b.gap[a] < 32
        and abs(gap - b.gap[a]) < 1,
        "unexpected motion at final approach",
    )
    return dict(
        step=b.step,
        request=r["request_id"],
        xrTargetReached=False,
        advanceMM=progress,
        positionErrorMM=err,
        rotationErrorDeg=rot,
        lateralMM=sideways,
        gapChangeMM=b.gap[a] - gap,
    )


def qualify(s, step):
    # Use an additional angle allowance on stale normals and a two-sigma position allowance.
    check(
        s["step"] == step
        and s["mode"] == "observed"
        and s["directAgeSteps"] == 0
        and s["sourceViews"]
        and s["sigmaMM"] <= 2.5
        and s["lateral_mm"] <= 2
        and 3 <= s["outside_mm"] <= 12
        and s["normalAgeSteps"] is not None
        and s["normalAgeSteps"] <= 48,
        "insufficient new visual evidence after shortfall",
    )
    theta = s["axisAngleDeg"] + (15 if s["normalAgeSteps"] > 12 else 8)
    check(theta < 60, "uncertain aperture tilt")
    # Conservative shaft radius used by X5 collision screening.
    residual = s["openingMM"] / 2 - (
        max(6, s["shaftRadiusMM"]) + s["lateral_mm"] + 2 * s["sigmaMM"]
    ) / math.cos(math.radians(theta))
    check(residual > 0.5, "low estimated aperture margin after shortfall")
    return float(residual)


def plane_evidence(engine, phase):
    """Fit the normal at the accepted center, separately from the source of that center."""
    b, t = engine.b, engine.track
    if (
        t.mode != "observed"
        or t.direct != b.step
        or t.sigma > 4
        or phase
        not in (
            "entry",
            "observer",
            "observer-return",
            "centered",
            "after-pivot",
            "retry-observe",
            "retry-backoff",
        )
    ):
        return {}
    H = hand(b, engine.a)
    center = H.world(t.x[:3])
    estimates = []
    for v in (engine.a, engine.other, "front"):
        cloud = b.cloud(v).reshape(-1, 3)
        p = cloud[np.max(abs(cloud - center), axis=1) < 65]
        q = (remove_shaft(p, t.hook) - H.xyz) @ H.R
        n = fit_plane(q, t.x[:3], engine.h)
        if n is not None and angle(n, t.x[3:6]) <= 20:
            estimates.append((v, n if n @ t.x[3:6] > 0 else -n))
    prev = getattr(engine, "planes", None)
    engine.planes = (b.step, t.x[:3].copy(), b.gap[engine.a], estimates)
    accepted = []
    for v, n in estimates:
        multiple = any(other != v and angle(n, m) <= 6 for other, m in estimates)
        repeated = (
            prev
            and 0 < b.step - prev[0] <= 16
            and np.linalg.norm(prev[1] - t.x[:3]) <= 4
            and abs(prev[2] - b.gap[engine.a]) < 1
            and any(other == v and angle(n, m) <= 4 for other, m in prev[3])
        )
        if multiple or repeated:
            accepted.append((v, n, "multi-view" if multiple else "temporal"))
    info = dict(candidates=[v for v, n in estimates], confirmed=[])
    if not accepted or any(angle(a[1], c[1]) > 8 for a in accepted for c in accepted):
        return info
    n = unit(np.mean([a[1] for a in accepted], axis=0))
    if t.normal_step == b.step and angle(n, t.x[3:6]) > 8:
        return info
    if t.normal_step != b.step:
        t._apply([3, 4, 5], n, 0.12)
        t.x[3:6] = unit(t.x[3:6])
        t.normal_step = b.step
    info.update(confirmed=[v for v, _, _ in accepted], basis=accepted[0][2], measuredTCP=n.tolist())
    return info
