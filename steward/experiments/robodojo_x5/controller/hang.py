"""Feedback-controlled hook insertion for a previously grasped mug. X5 simulation only."""

import numpy as np

from . import carry, stroke
from .assistance import NeedView
from .device import check, dump, mm, world
from .feedback import TipStall
from .motion import action, pose, preview
from .recovery import AttemptFailed
from .servo import approach
from .spatial_engine import Engine
from .witness import check_cooperation, park_early, screened_sequence, staging_plan


def local_frame(m, g):
    R = pose(g["points"][1], g["yaw"])[:3, :3]
    return R.T @ (m["center"] + m["eye"] - g["points"][1]), R.T @ np.r_[m["handle_dir"], 0]


def adjusted(P, k, eye, standoff=29, depth=23):
    u = k["axis"] / np.linalg.norm(k["axis"])

    def at(xyz):
        T = P.copy()
        T[:3, 3] = world(xyz)
        return T

    align = k["tip"] - P[:3, :3] @ eye
    seat = align - depth * u
    clear = seat - 48 * P[:3, 0]
    return [
        ("center", at(align + standoff * u)),
        ("feed", at(align + 4 * u)),
        ("thread", at(seat)),
        ("clear", at(clear)),
        ("withdraw", at(clear + np.r_[70 * k["axis"][:2], 0])),
    ]


def clearance(T, k, eye):
    actual = mm(T[:3, 3]) + T[:3, :3] @ eye
    u = k["axis"] / np.linalg.norm(k["axis"])
    delta = k["tip"] - actual
    return dict(
        travelMM=round(float(delta @ u), 2),
        crossMM=round(float(np.linalg.norm(np.cross(delta, u))), 2),
    )


def withdrawal(b, a, trajectory, env):
    """Keep insertion fixed and search small wrist rotations only after release."""
    from rap.adapters.robodojo import pyrua_planner as planner
    from scipy.spatial.transform import Rotation

    from .clearance import swept

    check(trajectory[-2][0] == "clear", "missing clearance phase")
    errors = []
    for angle in (0, -5, 5, -9, 9):
        proposal = trajectory.copy()
        T = trajectory[-2][1].copy()
        T[:3, :3] = T[:3, :3] @ Rotation.from_euler("y", angle, degrees=True).as_matrix()
        proposal[-2] = ("clear", T)
        margin = float(min(swept([b.tcp[a]] + [P for _, P in proposal], env)))
        if margin < 2:
            errors.append("insufficient wrist clearance")
            continue
        try:
            preview(b, a, proposal)
        except (planner.PlanningError, RuntimeError) as exc:
            errors.append(str(exc)[:180])
            continue
        return proposal, angle, margin
    raise RuntimeError("no verified insertion and withdrawal path: " + errors[0])


def execute(b, a, m, g, k, path, hooks):
    """Run the original single-receipt hang with its existing cleanup behavior."""
    execution = stages(b, a, m, g, k, path, hooks, separate=False)
    try:
        next(execution)
    except StopIteration as finished:
        return finished.value
    raise RuntimeError("unexpected instruction pause")


def stages(b, a, m, g, k, path, hooks, *, separate=True, assistance=None):
    """Yield only at instruction boundaries. Closing a paused stream never commands motion."""
    from .clearance import rack_environment

    env = rack_environment(b, hooks)

    def verify(trajectory):
        plan, angle, margin = withdrawal(b, a, trajectory, env)
        event("clearance", minMM=round(margin, 2), exitRotationDeg=angle)
        return plan

    prior, h = local_frame(m, g)
    log = []
    stalled = False

    def event(name, **data):
        log.append(dict(phase=name, step=b.step, **data))
        dump(b.out / ("hang-" + str(log[0]["step"]) + ".json"), log)

    def move(name, P):
        if stalled and name in ("approach-tip", "at-tip"):
            check(pivoted, "stalled approach needs a confirmed change of orientation")
        check(1.5 < b.gap[a] < 32, "contact lost before " + name)
        if engine.parked:
            margin = check_cooperation(b, a, P)
            event("cooperative-path", stage=name, minLinkMM=margin)
        if separate and name == "at-tip":
            name = "guarded-tip"
        elif (
            separate and assistance and name == "approach-tip" and getattr(b, "track_grasp", False)
        ):
            name = "guarded-outer"
        recovery = action(b, a, name, P)
        if name != "thread" and not 1.5 < b.gap[a] < 32:
            raise AttemptFailed("grip lost at " + name, "contact-lost")
        check(1.5 < b.gap[a] < 32, "contact lost at " + name)
        return recovery

    engine = Engine(b, a, m, k, prior, h, env, event, confirm_plane=separate)
    early = None
    engine.scan("grasp")
    alignment = dict(standoffMM=29, maxTurnDeg=8)
    if separate:
        alignment = yield dict(phase="observed", readOnly=True)
    move(*path[0])
    entry_pose, screen = carry.staging(b, a, m, g, k, path[1][1], env)
    dump(b.out / f"carry-{b.step:04}.json", screen)
    if 1.5 < b.gap[a] < 32:
        early = staging_plan(
            b,
            a,
            k,
            prior,
            np.cross(h, [1.0, 0.0, 0.0]),
            entry_pose,
            [P for _, P in adjusted(entry_pose, k, prior)],
            env,
            radial=h,
        )
    if not early and np.linalg.norm(entry_pose[:3, 3] - b.tcp[engine.other][:3, 3]) < 0.23:
        # No safe camera placement. Do not enter if there is no verified way back.
        from rap.adapters.robodojo import pyrua_planner as planner

        back = entry_pose.copy()
        back[:3, 3] += 0.03 * k["axis"] / np.linalg.norm(k["axis"])
        try:
            from .clearance import swept

            check(min(swept([entry_pose, back, b.tcp[a]], env)) >= 3, "rack on retreat")
            preview(b, a, [("align", entry_pose), ("retreat", back), ("carry-back", b.tcp[a])])
        except (RuntimeError, planner.PlanningError) as exc:
            raise AttemptFailed("no view or preflight return path", "lift-uncertain") from exc
    if early:
        engine.parked = park_early(b, a, early, env, event)
        engine.surveyed = True
    try:
        contact = b.gap[a]
        report = None
        try:
            move("align", entry_pose)
        except carry.AlignmentMiss as exc:
            report = exc.report
        if report is not None or abs(contact - b.gap[a]) >= 3:
            state = engine.scan("alignment-feedback")
            decision = carry.decide(report, contact, b.gap[a], state)
            event(
                "alignment-feedback",
                xr=report,
                beforeMM=contact,
                afterMM=b.gap[a],
                decision=decision,
                mode=state["mode"],
                outsideMM=state["outside_mm"],
            )
            if decision != "replan":
                raise AttemptFailed("grip or aperture uncertain after alignment", "unseen")
            entry_pose = b.tcp[a].copy()

        if early:
            event("observer-frame", arm=engine.other)
            if engine.track.last != b.step:
                engine.scan("observer")
            event("observer-hold", arm=engine.other)

        def inspect():
            response = yield assistance.prepare(engine)
            reading, outcome = assistance.inspect(engine, response)
            new_alignment = yield outcome
            return reading, new_alignment

        if assistance and assistance.entry(engine):
            entry, alignment = yield from inspect()
        else:
            try:
                entry = engine.read("entry")
            except AttemptFailed as exc:
                if not assistance or exc.mode != "unseen" or b.spatial["mode"] == "observed":
                    raise
                assistance.lost(engine)
                entry, alignment = yield from inspect()
                entry_pose = b.tcp[a].copy()
        ref = entry_pose
        pivoted = False

        def correct(z):
            nonlocal ref, pivoted
            if pivoted:
                return z
            start = b.step
            before = b.spatial["axisAngleDeg"] if stalled else None
            ref = engine.pivot(ref, plan, verify, move, alignment["maxTurnDeg"])
            pivoted = b.step != start
            if stalled and pivoted:
                check(
                    b.spatial["axisAngleDeg"] < before - 1 and b.spatial["graspPose"]["used"],
                    "post-stall pivot not confirmed",
                )
            return engine.read("after-pivot") if pivoted else z

        def plan(P, hook, eye, depth=23):
            return adjusted(P, hook, eye, alignment["standoffMM"], depth)

        while True:
            b.tip_feedback = None
            entry = correct(entry)
            try:
                z, retries = approach(
                    b,
                    a,
                    engine.track.hook,
                    env,
                    engine.read,
                    move,
                    verify,
                    lambda eye: plan(ref, engine.track.hook, eye),
                    event,
                    entry,
                    correct=correct,
                    standoff=alignment["standoffMM"],
                    resurvey=stalled and not pivoted,
                )
            except TipStall as exc:
                if not (separate and assistance) or stalled:
                    raise
                event("approach-stalled", xr=exc.report)
                z = assistance.stalled(engine, exc.report)
                stalled = True
                retries = 0
            if not separate:
                trajectory = plan(ref, engine.track.hook, z.eye)
                verify(trajectory[2:])
                recovery = move(*trajectory[2])
                break

            check(z.travel < 0, "aperture already at or past the tip")
            backoff = assistance and (
                assistance.request is not None or assistance.approach(engine, b.tip_feedback)
            )
            cmd = yield dict(
                phase="awaiting_backoff" if backoff else "aligned",
                **({"assistance": dict(assistance.request)} if backoff else {}),
                retries=retries,
                crossMM=float(z.cross),
                travelMM=float(z.travel),
                partialApproach=b.tip_feedback,
            )
            event("move-request", direction=cmd["direction"], depthMM=cmd["depthMM"])
            if backoff:
                check(
                    cmd["direction"] == "outward" and cmd["depthMM"] == 20,
                    "only requested axial backoff allowed",
                )
            if cmd["direction"] == "inward":
                try:
                    trajectory, report = stroke.insert(
                        b,
                        a,
                        engine,
                        z,
                        cmd,
                        alignment["maxTurnDeg"],
                        lambda P, hook, eye: plan(P, hook, eye, cmd["depthMM"]),
                        move,
                        verify,
                        event,
                        90 if early else 60,
                        reference=ref,
                        assistance=assistance,
                    )
                except NeedView:
                    entry, alignment = yield from inspect()
                    ref = b.tcp[a].copy()
                    pivoted = False
                    continue
                recovery = report["shortfall"]
                break
            entry = stroke.withdraw(b, a, engine, move, z, cmd["depthMM"])
            ref = b.tcp[a].copy()
            pivoted = False
            if stalled and backoff:
                assistance.after_withdrawal(engine)
            if backoff and assistance.request["request"] != "backoff_realign":
                entry, alignment = yield from inspect()
                ref = b.tcp[a].copy()
            else:
                if backoff:
                    assistance.request = None
                alignment = yield dict(phase="observed", backedOff=True, outsideMM=-entry.travel)

        event("thread-complete", gapMM=b.gap[a])
        exit_path = trajectory[3:]
        if recovery is not None:
            event("insertion-shortfall", **recovery)
            # Preserve the planned outward displacement in the measured TCP frame.
            # Never push toward the missed endpoint again.
            delta = b.tcp[a] @ np.linalg.inv(trajectory[2][1])
            exit_path = [(name, delta @ P) for name, P in exit_path]
        trajectory[3:] = verify(exit_path)
        if early:
            screened_sequence(b, a, [P for _, P in trajectory[3:]] + [early["stage"]], env)
        if separate:
            yield dict(phase="through", support="unknown", stroke=report)
        action(b, a, "release", grip=0.52)
        check(b.gap[a] > 30, "gripper did not open")
        event("released", gapMM=b.gap[a])
    except AttemptFailed as exc:
        if separate or not early:
            raise
        # The observer stays out until the carrying arm is back at its staging point.
        if exc.mode != "unseen" or not 1.5 < b.gap[a] < 32:
            raise RuntimeError("grip changed during joint observation") from exc
        retreat = b.tcp[a].copy()
        retreat[:3, 3] += 0.03 * k["axis"] / np.linalg.norm(k["axis"])
        _, cost, _ = screened_sequence(b, a, [retreat, early["stage"]], env)
        check(b.step + cost + 100 < 800, "insufficient coordinated return budget")
        move("retreat", retreat)
        move("carry-back", early["stage"])
        engine.return_observer()
        raise AttemptFailed(str(exc), "lift-uncertain") from exc
    finally:
        if not separate and not early:
            engine.return_observer()
    if separate:
        yield dict(phase="released", jawOpened=True, support="unknown")
        if not early:
            engine.return_observer()
    for name, P in trajectory[3:]:
        if early:
            check_cooperation(b, a, P)
        action(b, a, name, P)
    if early:
        check_cooperation(b, a, early["stage"])
        action(b, a, "clear-observer", early["stage"])
        engine.return_observer()
    action(b, a, "open", grip=1.0)
    action(b, a, "home")
    check(b.gap[a] > 70, "failed to reopen after withdrawal")
    return dict(released=True, recoveries=retries, step=b.step)
