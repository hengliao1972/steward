"""X5 simulation only. All translations in mm relative to the table."""

import time

import numpy as np
from rap.adapters.robodojo import pyrua_planner as planner

from . import carry, lift
from .device import check, dump, kin, mm
from .policy import Task, candidates, pose, route
from .recovery import AttemptFailed


def rot(alpha):
    a = np.deg2rad(alpha)
    return np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])


def moves(a, plan):
    pre, contact, lift = plan["points"]
    return [
        ("approach", pose(pre, plan["yaw"])),
        ("descend", pose(contact, plan["yaw"])),
        ("lift", pose(lift, plan["yaw"])),
    ]


def preview(b, a, steps, q=None):
    if q is None:
        q = b.q[a]
    cost = 0
    for name, P in steps:
        qs, detail = route(b, a, q, P)
        if name == "approach":
            check(detail["min_tcp_height_mm"] > 90, "approach too low")
        cost += len(qs) + 3
        q = qs[-1]
    return cost, q


def pick(b, a, m, *, hooks=(), available=()):
    """Try nominal grasps first. Only shorten a vertical lift with an onward path."""
    t = Task(arm=a, target="rim")
    from .spatial_engine import grasp_cost

    lifts = []
    for plan in sorted(candidates(b, t, m), key=lambda p: grasp_cost(b, a, m, p)):
        trajectory = moves(a, plan)
        try:
            cost, q = preview(b, a, trajectory[:2])
        except (RuntimeError, planner.PlanningError):
            continue
        try:
            last, end = preview(b, a, trajectory[2:], q)
            return plan, cost + last + 28, end
        except (RuntimeError, planner.PlanningError):
            lifts.append((plan, cost, q))
    # Descent and initial approach already passed. This changes neither contact
    # point nor orientation, and uses the actual probe pose in the reach check.
    supports = dict(available)
    if not lifts or not supports:
        raise RuntimeError("no reachable rim grasp with this arm")
    for g, cost, q in lifts:
        pre, down, high = g["points"]
        probe = pose(down + [0, 0, 18], g["yaw"])
        try:
            probe_cost, start = preview(b, a, [("probe", probe)], q)
        except (RuntimeError, planner.PlanningError):
            continue
        for dz in (pre[2] - down[2] - 4, 76.0):
            if dz < 75 or dz >= high[2] - down[2]:
                continue
            target = down + np.array([0.0, 0.0, dz])
            try:
                last, end = preview(b, a, [("lift", pose(target, g["yaw"]))], start)
            except (RuntimeError, planner.PlanningError):
                continue
            plan = dict(g, points=[pre, down, target], liftMM=float(dz))
            eligible = []
            for key, hook in supports.items():
                try:
                    _, onward = place(b, a, m, plan, hook, end, hooks)
                except (RuntimeError, planner.PlanningError):
                    continue
                total = cost + probe_cost + last + 28
                if total + onward + 73 < 800 - b.step:
                    eligible.append(key)
            if eligible:
                plan["supports"] = eligible
                return plan, total, end
            # The same grasp with a still lower ceiling has no reach advantage.
            break
    raise RuntimeError("no verified lift with onward reach to a free branch")


def reach_options(b, items, pegs, free, arm, held, grasp):
    """Advisory, computed from the current scene only. Never changes a DS request."""
    reach = {held: dict(arm=arm, hooks=grasp["supports"])}
    if len(grasp["supports"]) < 2:
        return reach
    start = time.monotonic()
    for key, m in items.items():
        if key == held or time.monotonic() - start > 35:
            continue
        # Check the nearest arm first. An omitted alternative is unknown.
        a = min(b.q, key=lambda a: np.linalg.norm(np.array(mm(b.tcp[a][:3, 3])) - m["center"]))
        try:
            g, _, q = pick(b, a, m)
        except (RuntimeError, planner.PlanningError):
            continue
        options = []
        for name, k in free.items():
            if time.monotonic() - start > 35:
                return reach
            try:
                place(b, a, m, g, k, q, list(pegs.values()))
            except (RuntimeError, planner.PlanningError):
                continue
            options.append(name)
        if options:
            reach[key] = dict(arm=a, hooks=options)
    return reach


def insertions(b, a, m, grasp, hook):
    offset = m["center"] + m["eye"] - grasp["points"][1]
    u = hook["axis"]
    from scipy.spatial.transform import Rotation

    h = m["handle_dir"]
    tip = hook["tip"]
    approach = tip[:2] - np.array([-300 if a == "left" else 300, -450])
    approach /= np.linalg.norm(approach)
    options = []
    for tilt in (18, 32, 45, 57, 68):
        # Tip the wrist toward the rack and turn the handle plane normal
        # toward the branch projected into the tilted rim plane.
        L = Rotation.from_rotvec(np.deg2rad(tilt) * np.r_[approach[1], -approach[0], 0]).as_matrix()
        projected = L.T @ u
        if abs(projected[2]) / np.linalg.norm(u) > 0.77:
            continue
        for sign in (1, -1):
            turn = (
                np.degrees(np.arctan2(projected[1], projected[0]) - np.arctan2(h[1], h[0]))
                + 90 * sign
            )
            turn = (turn + 180) % 360 - 180
            R = L @ Rotation.from_euler("z", turn, degrees=True).as_matrix()
            v = R @ offset
            Q = R @ kin.orientation(90, grasp["yaw"], 0)

            def at(xyz):
                P = pose(xyz, 0)
                P[:3, :3] = Q
                return P

            entry = tip + u * 29 - v
            seat = tip - u * 33 - v
            pole = tip - hook["length"] * u
            clear = seat + L[:, 2] * 49
            if min(np.linalg.norm(x[:2] - pole[:2]) for x in (seat, clear)) < 49:
                continue
            # Avoid placing the wrist directly above the shaft.
            across = np.linalg.norm(np.cross(u, v)) / np.linalg.norm(u)
            if across < 34:
                continue
            mid = grasp["points"][2].copy()
            # Never reintroduce an unreachable high waypoint after a shortened lift.
            if "liftMM" not in grasp:
                mid[2] = min(173, max(mid[2], entry[2]))
            path = [
                ("raise", pose(mid, grasp["yaw"])),
                ("align", at(entry)),
                ("thread", at(seat)),
                ("settle", at(seat - [0, 0, 6])),
                ("clear", at(clear)),
                ("withdraw", at(clear + np.r_[66 * u[:2], 0])),
            ]
            options.append(
                (
                    abs(turn) * 0.34
                    + tilt
                    + 0.24 * np.linalg.norm(entry[:2] - mid[:2])
                    + 50 * abs(projected[2]),
                    path,
                )
            )
    return [p for _, p in sorted(options, key=lambda p: p[0])]


def place(b, a, m, grasp, hook, q=None, hooks=None, *, screen=None, preferred=None):
    from .clearance import rack_environment, swept
    from .hang import adjusted, local_frame

    env = rack_environment(b, hooks or [hook])
    eye, _ = local_frame(m, grasp)

    failures = []
    paths = insertions(b, a, m, grasp, hook)
    if preferred is not None:
        # Recheck exactly the entry orientation selected before contact.
        paths = [path for path in paths if np.allclose(path[1][1], preferred, atol=1e-7)]
    for path in paths:
        try:
            P = path[1][1]
            # Model uncertainty from tilt and rim slip, before live wrist feedback.
            for drift in (0, 15, 30):
                shifted = eye + np.array([drift, 0, -0.25 * drift])
                points = [P] + [t for _, t in adjusted(P, hook, shifted)]
                check(min(swept(points, env)) >= 3, "wrist clearance insufficient near rack")
            cost, _ = preview(b, a, path[:2] + adjusted(P, hook, eye), q)
            if screen is not None:
                screen(path, cost + 50)
            return path, cost + 50
        except (RuntimeError, planner.PlanningError) as e:
            failures.append(str(e)[:75])
    raise RuntimeError(
        "unreachable threading path or clearance with current grasp " + str(failures)[:160]
    )


def action(b, a, name, P=None, grip=None):
    old = b.step
    is_thread = name == "thread" and P is not None and grip is None
    approach = name in ("guarded-outer", "guarded-tip")
    if is_thread or approach:
        start, gap = b.tcp[a].copy(), b.gap[a]
    if P is not None:
        route(b, a, b.q[a], P)
        cmd = dict(
            target_pose=planner.pose_list(P),
            mode="plan",
            goal_policy="exact",
            completion="target_reached" if grip is None else "commands_sent",
        )
        if grip is not None:
            cmd["gripper"] = grip
        target = dict(instance_id="arm." + a, capability="move_eef", action=cmd)
    elif name == "home":
        target = dict(instance_id="arm." + a, capability="return_home", action={"duration_s": 1.0})
    else:
        target = dict(
            instance_id="hand.gripper." + a,
            capability="move_joints",
            action=dict(positions=[grip], completion="commands_sent"),
        )
    r = b.send([target])
    b.observe()
    print(name, a, b.step, b.gap[a], flush=True)
    if name in ("raise", "align") and not r.get("ok") and (b.gap[a] <= 1.5 or b.gap[a] >= 32):
        from .insertion import checked_feedback

        checked_feedback(b, a, r, old)
        raise AttemptFailed("rim contact lost or jaw obstructed during " + name, "contact-lost")
    if name == "align" and not r.get("ok"):
        raise carry.miss(b, a, r, old, P)
    if approach and not r.get("ok"):
        from .feedback import partial_tip

        return partial_tip(b, a, r, old, start, gap, P, outer=name == "guarded-outer")
    if is_thread and not r.get("ok"):
        from .insertion import completed_stroke

        return completed_stroke(b, a, r, old, start, gap, P)
    check(r.get("ok") and b.step > old, str(r.get("error", r))[:320])
    if P is not None:
        check(np.linalg.norm(P[:3, 3] - b.tcp[a][:3, 3]) < 0.005, "missed endpoint")
        check(kin.rotation_error(P[:3, :3], b.tcp[a][:3, :3]) < 3, "rotation error")


def visible(b, m, xyz, limit):
    points = b.cloud()
    rgb = np.asarray(b.img["front"], float)
    keep = (np.linalg.norm(points - xyz, axis=2) < limit) & (points[:, :, 2] > 72)
    match = np.linalg.norm(rgb - m["rgb"], axis=2) < 60
    return int((keep & match).sum())


def grasp(b, a, m, g):
    pre, down, high = g["points"]

    def go(name, xyz, grip=None):
        action(b, a, name, pose(xyz, g["yaw"]), grip)

    go("approach", pre)
    action(b, a, "preshape", grip=0.57)
    go("descend", down)
    go("grasp", down, 0.0)
    if b.gap[a] <= 1.5:
        raise AttemptFailed("no contact on close", "missed-pick")
    origin = b.tcp[a][:3, 3].copy()
    frames = [lift.capture(b, a, m, origin)]
    go("probe", down + [0, 0, 18])
    if b.gap[a] <= 1.5:
        raise AttemptFailed("lost on probe", "missed-pick")
    frames.append(lift.capture(b, a, m, origin))
    go("lift", high)
    frames.append(lift.capture(b, a, m, origin))
    center = m["center"] + high - down - [0, 0, 30]
    seen = visible(b, m, center, 64)
    for i in range(3):
        go("hold", high)
    late = visible(b, m, center, 64)
    if not 1.5 < b.gap[a] < 32:
        raise AttemptFailed("grip lost on lift", "contact-lost")
    frames.append(lift.capture(b, a, m, origin))
    passed = lift.follows(frames)
    evidence = {}
    if getattr(b, "steady_lift", False):
        evidence = dict(
            rimDepthMM=round(float(m["center"][2] - down[2]), 2),
            gapDropMM=round(float(frames[1]["gap"] - frames[-1]["gap"]), 3),
        )
    dump(
        b.out / f"lift-{b.step:04}.json",
        dict(arm=a, frames=frames, accepted=passed, diagnosticRGB=[seen, late], **evidence),
    )
    if not passed:
        raise AttemptFailed("cup wall did not follow gripper", "lift-uncertain")
    return dict(gapMM=b.gap[a], matchingPixels=[seen, late], **evidence)
