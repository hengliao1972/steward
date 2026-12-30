"""Third RGB-D viewpoint for held mugs in the RoboDojo X5 simulator only."""

import numpy as np
from rap.adapters.robodojo import pyrua_planner as planner
from scipy.optimize import least_squares
from scipy.spatial import cKDTree

from .clearance import swept
from .device import check, kin, mm, world
from .motion import action, route


def unit(x):
    return x / np.linalg.norm(x)


def link_points(arm, q, tool):
    path = [f[:3, 3] for f in kin.frames(arm, q)]
    path.append((kin.fk(arm, q) @ tool)[:3, 3])
    return np.vstack([np.linspace(x, y, 12) for x, y in zip(path, path[1:])])


def tool_of(b, a):
    return np.asarray(b.spec["tcp_frames"][a]["T_eef_tcp"])


def joint_margin(q):
    lo, hi = np.asarray(kin.JOINT_LIMITS).T
    return float(np.minimum(np.asarray(q) - lo, hi - np.asarray(q)).min())


def solve_view(cost, seed, iterations):
    """Keep an existing interior solution. Re-solve constrained camera poses."""
    lo, hi = np.asarray(kin.JOINT_LIMITS).T
    reserve = np.deg2rad(1.0)

    def solve(lower, upper, initial):
        # Only the optimizer seed needs projection. Never clamp an action.
        return least_squares(
            cost, np.clip(initial, lower, upper), bounds=(lower, upper), max_nfev=iterations
        ).x

    q = solve(lo, hi, seed)
    if joint_margin(q) >= reserve:
        return q
    return solve(lo + reserve, hi - reserve, q)


def screen_joints(q, qs, view):
    # Home can be exactly at joint zero. Match XR's absolute tolerance on all
    # samples, and keep a stricter reserve at the observing end of the path.
    check(
        joint_margin(q) >= -1e-6 and joint_margin(qs) >= -1e-6,
        "observer joint path outside envelope",
    )
    if view:
        check(joint_margin(qs[-1]) >= np.deg2rad(0.75), "observer IK too close to joint limit")
    else:
        check(joint_margin(q) >= np.deg2rad(0.25), "observer return starts near joint limit")


def check_path(b, arm, q, P, other, env, target, *, view=False):
    tool = tool_of(b, arm)
    qs, _ = route(b, arm, q, P)
    screen_joints(q, qs, view)
    path = [kin.fk(arm, v) @ tool for v in [q, *qs]]
    sign = 1 if arm == "right" else -1
    check(min(sign * T[0, 3] for T in path) > 0.15, "observer crosses center")
    check(min(T[2, 3] - kin.TABLE_Z for T in path) > 0.125, "observer too low")
    active = cKDTree(link_points(other, b.q[other], tool_of(b, other)))
    body = np.vstack([link_points(arm, v, tool) for v in [q, *qs]])
    clearance = float(active.query(body)[0].min())
    check(
        clearance > 0.22 and np.linalg.norm(body - target, axis=1).min() > 0.225,
        "observer proximity",
    )
    check(min(swept(path, env)) > 30, "observer rack clearance")
    return qs[-1], len(qs), clearance


def sightline(camera, target, env):
    """Minimum modelled rack clearance in mm, excluding the final 12 mm at the feature."""
    samples, radii = env
    c = np.asarray(mm(camera))
    ray = np.asarray(mm(target)) - c
    length = np.linalg.norm(ray)
    if length <= 12:
        return -np.inf
    ray /= length
    along = (samples - c) @ ray
    distance = np.linalg.norm(samples - c - along[:, None] * ray, axis=1) - radii
    return float(np.min(distance[(along > 0) & (along < length - 12)], initial=200.0))


def camera_plan(b, held, k, normal, env, focus=None, *, carried=None, radial=None):
    arm = "left" if held == "right" else "right"
    tool = tool_of(b, arm)
    camera = b.spec["camera_calibration"][f"camera.{arm}_wrist"]
    mount = np.asarray(camera["mount"]["T_parent_camera"])
    K = np.asarray(camera["K"])
    tip = world(k["tip"])
    u = unit(k["axis"])
    center = tip - 0.023 * u if focus is None else world(focus)
    pts = np.array([center, tip, tip - 0.045 * u])
    sign = 1 if arm == "right" else -1
    start = b.tcp[arm]
    q0 = b.q[arm]
    # Before approach, aim at the future aperture but avoid the current carried object.
    protected = center if carried is None else world(carried)
    anchor = start[:3, 3] if carried is None else np.array([sign * 0.54, -0.36, center[2] + 0.14])
    face = unit(normal)
    if face @ (start[:3, 3] - center) < 0:
        face = -face

    def pose(q):
        return kin.fk(arm, q) @ tool

    def cost(q):
        T = pose(q)
        C = T @ mount
        ray = unit(center - C[:3, 3])
        return np.r_[
            5 * (ray - C[:3, 2]),
            0.65 * (ray + aim),
            1.8 * (T[:3, 3] - anchor),
            0.06 * (q - q0),
            3 * (T[2, 3] - max(1.02, center[2] + 0.09)),
            20 * max(0, 0.17 - sign * T[0, 3]),
        ]

    options = []
    from scipy.spatial.transform import Rotation

    starts = ([0] * 6, [0.5 * sign, 0.55, 0.5, 0, 0.55, 0], [sign, 0.6, 0.65, 0, -0.4, 0])
    # Different IK seeds can all converge on the same obstructed head-on view.
    tilts = [(y, starts[0]) for y in (-14, 14, -26, 26)]
    if radial is not None:
        tilts.extend([(0, s) for s in starts])
    for idx, (yaw, offset) in enumerate([(0, s) for s in starts] + tilts):
        aim = Rotation.from_euler("z", yaw, degrees=True).apply(face)
        if idx >= 7:
            aim = unit(aim + 0.40 * unit(radial))
        q = solve_view(cost, q0 + offset, 55)
        P = pose(q)
        try:
            end, n, margin = check_path(b, arm, q0, P, held, env, protected, view=True)
            _, back, _ = check_path(b, arm, end, start, held, env, protected)
        except (planner.PlanningError, RuntimeError):
            continue
        C = pose(end) @ mount
        p = (pts - C[:3, 3]) @ C[:3, :3]
        if min(p[:, 2]) < 0.2:
            continue
        uv = (p @ K.T)[:, :2] / p[:, 2:]
        if np.min(np.minimum(uv, [640, 480] - uv)) < 65:
            continue
        angle = float(np.degrees(np.arccos(np.clip(abs(face @ unit(center - C[:3, 3])), 0, 1))))
        aperture = sightline(C[:3, 3], center, env)
        tip_clear = sightline(C[:3, 3], tip, env)
        penalty = 6 * max(0, 12 - aperture) + 4 * max(0, 2 - tip_clear)
        # A face-on view can be blocked by the body of the carried mug.
        # Prefer looking at the hole from the handle side and resolve its edges.
        side = 0.0 if radial is None else float(unit(radial) @ unit(C[:3, 3] - center))
        span = float(K[0, 0] * 0.024 * abs(face @ unit(center - C[:3, 3])) / p[0, 2])
        if radial is not None:
            penalty += 70 * max(0, 0.22 - side) + 1.5 * max(0, 24 - span)
        options.append(
            (
                angle + 0.25 * (n + back) + penalty,
                P,
                dict(
                    steps=n + back,
                    viewAngle=round(angle, 1),
                    radialCos=round(side, 3),
                    aperturePX=round(span, 2),
                    sightlineMM=round(aperture, 2),
                    tipSightlineMM=round(tip_clear, 2),
                    minLinkMM=round(margin * 1000, 1),
                    projection=uv.round(1).tolist(),
                    plannedMarginDeg=round(float(np.degrees(joint_margin(end))), 4),
                ),
            )
        )
    if not options:
        return None
    return min(options, key=lambda x: x[0])[1:]


def raised_view(b, held, hook, env, focus, basis, half_span):
    """Look over a rack occluding either rail from an already parked wrist."""
    arm = "left" if held == "right" else "right"
    sign = 1 if arm == "left" else -1
    start = b.tcp[arm]
    camera = b.spec["camera_calibration"][f"camera.{arm}_wrist"]
    mount = np.asarray(camera["mount"]["T_parent_camera"])
    K = np.asarray(camera["K"])
    targets = np.array(
        [world(focus + u * basis[:, 0]) for u in (-half_span, 0, half_span)] + [world(hook["tip"])]
    )
    initial = (start @ mount)[:3, 3]
    if min(sightline(initial, p, env) for p in targets[:3]) >= 2:
        return None
    options = []
    for dx in (0.06, 0.12, 0.15):
        for dy in (-0.08, -0.04, 0, 0.04, 0.08):
            for dz in (0.08, 0.13, 0.155, 0.18):
                P = start.copy()
                P[:3, 3] += [sign * dx, dy, dz]
                C = P @ mount
                eye = C[:3, 3]
                ray = unit(eye - targets[1])
                side = ray @ basis[:, 1]
                tilt = abs(ray @ basis[:, 2])
                if side < 0 or tilt < 0.8:
                    continue
                # Both the planned view and the optional vertical baseline
                # must see the loop and tip inside the calibrated image.
                q = np.vstack(
                    [
                        (targets - eye - offset) @ C[:3, :3]
                        for offset in (np.zeros(3), [0, 0, 0.012])
                    ]
                )
                if min(q[:, 2]) < 0.2:
                    continue
                uv = (q @ K.T)[:, :2] / q[:, 2:]
                if np.min(np.minimum(uv, [640, 480] - uv)) < 60:
                    continue
                margins = [sightline(eye, target, env) for target in targets]
                clearance = min(margins[:3])
                if clearance < 2 or margins[3] < 2:
                    continue
                options.append((clearance + 30 * side, P, margins, uv))
    for _, P, margins, uv in sorted(options, key=lambda x: -x[0]):
        try:
            end, n, margin = check_path(b, arm, b.q[arm], P, held, env, targets[1], view=True)
            _, back, _ = check_path(b, arm, end, start, held, env, targets[1])
        except (RuntimeError, planner.PlanningError):
            continue
        return P, dict(
            steps=n + back,
            railClearanceMM=np.round(margins[:3], 2).tolist(),
            tipSightlineMM=round(margins[3], 2),
            minLinkMM=round(margin * 1000, 2),
            projection=uv[:4].round(1).tolist(),
            reposition=True,
        )
    return None


def check_hold(b, a, active, gap, *, gap_limit=1.8):
    """Keep grasp and pose diagnostics distinct at observer waypoints."""
    check(not b.done, "terminal episode during observation")
    now = b.gap[a]
    check(1.5 < now < 32, f"grip lost during observation: gap {gap:.2f} -> {now:.2f} mm")
    check(
        abs(now - gap) < gap_limit,
        f"grip changed during observation: gap {gap:.2f} -> {now:.2f} mm",
    )
    shift = 1000 * np.linalg.norm(active[:3, 3] - b.tcp[a][:3, 3])
    check(shift < 3, f"holding arm translated {shift:.3f} mm during observation")
    turn = kin.rotation_error(active[:3, :3], b.tcp[a][:3, :3])
    check(turn < 2, f"holding arm rotated {turn:.3f} deg during observation")


def watch(b, a, k, normal, env, event, inspect, focus=None, *, radial=None, prepared=None):
    arm = "left" if a == "right" else "right"
    home = b.tcp[arm].copy()
    active = b.tcp[a].copy()
    gap = b.gap[a]
    check(b.gap[arm] > 70 and 1.5 < gap < 32 and not b.done, "invalid arm state for observation")

    plan = prepared or camera_plan(b, a, k, normal, env, focus, radial=radial)
    if not plan or b.step + plan[1]["steps"] + 95 >= 800:
        event("observer-stationary", arm=arm)
        return None
    P, detail = plan
    event("observer-plan", arm=arm, **detail)
    action(b, arm, "observe-loop", P)
    check_hold(b, a, active, gap)
    check_path(
        b,
        arm,
        b.q[arm],
        home,
        a,
        env,
        world(focus) if focus is not None else world(k["tip"]) - 0.023 * unit(k["axis"]),
    )
    event(
        "observer-frame",
        arm=arm,
        actualMarginDeg=round(float(np.degrees(joint_margin(b.q[arm]))), 4),
    )

    def finish():
        if b.done:
            return
        start = b.tcp[a].copy()
        check_path(
            b,
            arm,
            b.q[arm],
            home,
            a,
            env,
            world(focus) if focus is not None else world(k["tip"]) - 0.023 * unit(k["axis"]),
        )
        action(b, arm, "observer-return", home)
        check(
            b.gap[arm] > 70 and np.linalg.norm(b.tcp[arm][:3, 3] - home[:3, 3]) < 0.002,
            "observer did not return",
        )
        check(
            np.linalg.norm(start[:3, 3] - b.tcp[a][:3, 3]) < 0.003
            and kin.rotation_error(start[:3, :3], b.tcp[a][:3, :3]) < 2,
            "active arm moved during return",
        )
        event("observer-home", arm=arm)

    # A failed explicit inspection must not dispatch another movement while unwinding.
    keep = prepared is not None
    try:
        keep = inspect(arm)
        if keep:
            event("observer-hold", arm=arm)
            return finish
    finally:
        if not keep:
            finish()
            check_hold(b, a, active, gap)


def check_cooperation(b, a, P):
    """Check moving links against the actual parked arm before *each* active move."""
    arm = "right" if a == "left" else "left"
    check(b.gap[arm] > 70, "observing hand not clear")
    other = cKDTree(link_points(arm, b.q[arm], tool_of(b, arm)))
    tool = tool_of(b, a)
    qs, _ = route(b, a, b.q[a], P)
    links = np.vstack([link_points(a, q, tool) for q in [b.q[a], *qs]])
    margin = float(other.query(links)[0].min())
    check(margin > 0.22, "active trajectory approaches observing arm")
    return 1000 * margin


def screened_sequence(b, a, poses, env):
    """Screen a sequence without mutating the live joint or tool state."""
    from copy import copy

    x = copy(b)
    x.q = dict(b.q)
    x.tcp = dict(b.tcp)
    margin = float("inf")
    cost = 0
    check(min(swept([x.tcp[a], *poses], env)) >= 3, "rack clearance on cooperative route")
    for P in poses:
        margin = min(margin, check_cooperation(x, a, P))
        qs, _ = route(x, a, x.q[a], P)
        cost += len(qs) + 3
        x.q[a] = qs[-1]
        x.tcp[a] = P
    return x, cost, margin


def staging_plan(b, a, k, eye, normal, entry, remaining, env, *, radial=None):
    candidate = staging_candidate(b, a, k, eye, normal, entry, remaining, env, radial=radial)
    if candidate is None:
        return None
    plan, required = candidate
    return plan if b.step + required < 800 else None


def staging_candidate(b, a, k, eye, normal, entry, remaining, env, *, radial=None):
    """Quote the screened observer plan and its cost including return reserve."""

    from copy import copy

    from .device import mm
    from .spatial_state import hand

    other = "left" if a == "right" else "right"
    home = b.tcp[other].copy()
    stage = b.tcp[a].copy()
    target = np.asarray(mm(entry[:3, 3])) + entry[:3, :3] @ eye
    # The observer cannot depart with its required clearance once the active wrist is here.
    if (
        np.linalg.norm(home[:3, 3] - entry[:3, 3]) > 0.23
        and np.linalg.norm(home[:3, 3] - world(target)) > 0.24
    ):
        return None
    carried = hand(b, a).world(eye)
    candidate = camera_plan(
        b,
        a,
        k,
        entry[:3, :3] @ normal,
        env,
        target,
        carried=carried,
        radial=entry[:3, :3] @ radial if radial is not None else None,
    )
    if not candidate:
        return None
    P, details = candidate
    x = copy(b)
    x.tcp = dict(b.tcp)
    x.q = dict(b.q)
    x.q[other] = route(b, other, b.q[other], P)[0][-1]
    x.tcp[other] = P
    u = unit(k["axis"])
    try:
        at, c0, m0 = screened_sequence(x, a, [entry], env)
        end, c1, m1 = screened_sequence(at, a, [*remaining, stage], env)
        retreat = entry.copy()
        retreat[:3, 3] += 0.03 * u
        aborted, c2, m2 = screened_sequence(at, a, [retreat, stage], env)
        for after in (end, aborted):
            check_path(after, other, after.q[other], home, a, env, world(carried))
    except (planner.PlanningError, RuntimeError):
        return None
    required = c0 + max(c1, c2) + details["steps"] + 120
    plan = dict(
        pose=P,
        home=home,
        stage=stage,
        protected=world(carried),
        details=dict(details, minCooperativeMM=min(m0, m1, m2)),
    )
    return plan, required


def park_early(b, a, plan, env, event):
    """Keep the camera clear of the full approach until the carrying arm comes back."""
    other = "left" if a == "right" else "right"
    check(b.gap[other] > 70 and 1.5 < b.gap[a] < 32, "invalid grip before early observation")
    event("observer-plan", arm=other, early=True, **plan["details"])
    action(b, other, "observe-loop", plan["pose"])
    check(
        np.linalg.norm(plan["stage"][:3, 3] - b.tcp[a][:3, 3]) < 0.003
        and 1.5 < b.gap[a] < 32
        and b.gap[other] > 70,
        "unstable grip while positioning observer",
    )

    def finish():
        # Return only after the active arm has cleared the observer's home region.
        check_path(b, other, b.q[other], plan["home"], a, env, plan["protected"])
        action(b, other, "observer-return", plan["home"])
        check(
            b.gap[other] > 70 and np.linalg.norm(b.tcp[other][:3, 3] - plan["home"][:3, 3]) < 0.002,
            "early observer return incomplete",
        )
        event("observer-home", arm=other)

    return finish
