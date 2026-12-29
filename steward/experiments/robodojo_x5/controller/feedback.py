"""Only for held loads in the private X5 simulation."""

import math

import numpy as np

from .device import check, kin
from .features3d import fit_plane, remove_shaft
from .insertion import checked_feedback
from .monitor import Limits
from .relations import unit
from .spatial_state import angle, hand
from .vision import handle_cloud


class TipStall(RuntimeError):
    """The last approach made negligible progress. No feed is authorized."""

    def __init__(self, report):
        super().__init__("stalled before tip")
        self.report = report


def partial_tip(b, a, r, old, initial, gap, goal, *, outer=False):
    f = checked_feedback(b, a, r, old)
    w = (goal[:3, 3] - initial[:3, 3]) * 1000
    delta = (b.tcp[a][:3, 3] - initial[:3, 3]) * 1000
    progress = float(delta @ unit(w))
    sideways = float(np.linalg.norm(np.cross(delta, unit(w))))
    err = float(np.linalg.norm(delta - w))
    rot = float(kin.rotation_error(goal[:3, :3], b.tcp[a][:3, :3]))
    check(
        6 <= np.linalg.norm(w) <= 18
        and sideways <= 2
        and rot < 2
        and abs(err - 1000 * f["position_error_m"]) < 0.1
        and abs(rot - np.degrees(f["orientation_error_rad"])) < 0.1
        and 1.5 < b.gap[a] < 32
        and abs(gap - b.gap[a]) < 1,
        "unexpected motion at final approach",
    )
    report = dict(
        step=b.step,
        request=r["request_id"],
        xrTargetReached=False,
        advanceMM=progress,
        positionErrorMM=err,
        rotationErrorDeg=rot,
        lateralMM=sideways,
        gapChangeMM=b.gap[a] - gap,
    )

    stalled_below = Limits().min_progress_ratio * np.linalg.norm(w)
    if (
        getattr(b, "track_grasp", False)
        and -1.5 <= progress < stalled_below
        and (outer or progress < 3)
        and err <= 16
    ):
        raise TipStall(dict(report, fromStep=old, plannedMM=float(np.linalg.norm(w)), outer=outer))
    check(not outer, "outer approach did not reach target")
    check(3 <= progress < np.linalg.norm(w) and err <= 8, "unexpected motion at final approach")
    return report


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


def handle_plane(points, pose, mug):
    """Fit the visible face of the loop, without using the rim normal as a fit constraint."""
    local = points - pose.rim
    z, reach, side = (local @ pose.basis).T
    r = mug["radius"]
    keep = (
        (abs(side) < 14)
        & (z > 0)
        & (z < mug["center"][2])
        & (reach > r + 6)
        & (reach < r + pose.width + 14)
    )
    q = np.unique(np.round(local[keep]), axis=0)
    if len(q) < 60:
        return None
    span = (q - (pose.aperture - pose.rim)) @ pose.basis[:, 0]
    if min((span < -12).sum(), (span > 12).sum()) < 10:
        return None
    _, spread, directions = np.linalg.svd(q - q.mean(0), full_matrices=False)
    height, width, thickness = spread / np.sqrt(len(q))
    n = directions[-1]
    if height < 15 or width < 5 or thickness > 1.8 or angle(n, pose.basis[:, 2]) > 6:
        return None
    return n


def observer_plane(engine, phase):
    """Two looks at a held loop may confirm tilt even if the first lacks a lift reference."""
    b, t = engine.b, engine.track
    grasp = getattr(engine, "grasp_pose", None)
    previous = getattr(engine, "face", None)
    engine.face = None
    if (
        not grasp
        or not grasp.last
        or phase
        not in (
            "observer",
            "centered",
            "reobserve",
            "after-pivot",
            "retry-observe",
            "retry-backoff",
        )
    ):
        return None
    pose = grasp.last
    if pose.step != b.step or pose.supplement != engine.other:
        return None
    H = hand(b, engine.a)
    points = handle_cloud(b, engine.a, engine.m, view=engine.other)
    points = (remove_shaft(H.xyz + points @ H.R.T, t.hook) - H.xyz) @ H.R
    n = handle_plane(points, pose, engine.m)
    if n is None:
        return None
    n = n if n @ t.x[3:6] > 0 else -n
    # A second position of the same camera can confirm orientation, never
    # provide another independent vote on the aperture in the current frame.
    witness = (b.tcp[engine.other][:3, 3] - b.tcp[engine.a][:3, 3]) @ H.R
    gap = b.gap[engine.a]
    engine.face = (pose, n, gap, witness)
    if previous is None:
        return None
    old, prior, last_gap, location = previous
    if (
        not grasp.active
        or t.direct != b.step
        or t.normal_step != b.step
        or engine.other not in t.sources
        or not 0 < b.step - old.step <= 14
        or np.linalg.norm(witness - location) < 0.006
        or np.linalg.norm(pose.aperture - old.aperture) > 4
        or abs(pose.width - old.width) > 4
        or abs(gap - last_gap) >= 1
        or angle(prior, n) > 4
        or angle(n, t.x[3:6]) > 6
    ):
        return None
    return (engine.other, n, "observer-baseline")


def plane_evidence(engine, phase):
    """Fit the normal at the accepted center, separately from the source of that center."""
    b, t = engine.b, engine.track
    if phase == "reobserve" and not getattr(engine, "grasp_pose", None):
        return {}
    face = observer_plane(engine, phase)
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
            "reobserve",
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
    if face is not None:
        v, n, _ = face
        if any(angle(n, other) > 8 for _, other in estimates):
            return info
        if v not in info["candidates"]:
            info["candidates"].append(v)
        accepted = [a for a in accepted if a[0] != v] + [face]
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
