"""Read-only grasp / support search on one X5 observation. No simulator queries."""

import time
from copy import copy

import numpy as np
from rap.adapters.robodojo import pyrua_planner as planner

from . import carry, motion
from .clearance import rack_environment
from .device import check, kin, mm
from .features3d import project
from .hang import adjusted, local_frame
from .policy import Task, candidates, pose
from .spatial_engine import grasp_cost
from .spatial_state import angle
from .witness import sightline

REJECT = (RuntimeError, planner.PlanningError)


def lifts(b, a, m):
    order = sorted(
        candidates(b, Task(arm=a, target="rim"), m), key=lambda g: grasp_cost(b, a, m, g)
    )
    for g in order:
        pre, down, high = g["points"]
        steps = motion.moves(a, g)[:2] + [("probe", pose(down + [0, 0, 18], g["yaw"]))]
        try:
            cost, q = motion.preview(b, a, steps)
        except REJECT:
            continue
        for top in (high, down + [0, 0, 86], down + [0, 0, 76]):
            try:
                last, end = motion.preview(b, a, [("lift", pose(top, g["yaw"]))], q)
            except REJECT:
                continue
            if top is not high:
                g = dict(g, points=[pre, down, top], liftMM=float(top[2] - down[2]))
            yield g, cost + last + 28, end
            break


def assess(b, a, m, g, q, cost, k, pegs, env, points):
    eye, h = local_frame(m, g)
    tool = np.array(b.spec["tcp_frames"][a]["T_eef_tcp"])
    camera = np.array(
        b.spec["camera_calibration"]["camera." + a + "_wrist"]["mount"]["T_parent_camera"]
    )
    sim = copy(b)
    sim.q = b.q.copy()
    sim.tcp = b.tcp.copy()
    # Mask the *observed* wrist once, never the simulated wrist at a future pose.
    sim.rack_points = points
    sim.step = b.step + cost
    metrics = {}

    def screen(path, onward):
        check(sim.step + onward + 73 < 800, "budget")
        raise_cost, raised = motion.preview(b, a, path[:1], q)
        sim.q[a] = raised
        sim.tcp[a] = kin.fk(a, raised) @ tool
        entry, info = carry.staging(sim, a, m, g, k, path[1][1], env)
        if info["offsetMM"]:
            extra, _ = motion.preview(sim, a, [("align", entry)] + adjusted(entry, k, eye))
            onward = max(onward, raise_cost + extra + 50)
            check(sim.step + onward + 73 < 800, "offset budget")
        normal = entry[:3, :3] @ np.cross(h, [1.0, 0.0, 0.0])
        cam = (entry @ camera)[:3, 3]
        center = entry[:3, 3] + entry[:3, :3] @ eye / 1000
        line = sightline(cam, center, env)
        # Predict camera coverage at entry, before any active observer move.
        # Check rack line of sight and whether the cup itself hides the loop.
        views = []
        for v in (a, "front", "left" if a == "right" else "right"):
            c = cam if v == a else b.cam[v].position
            ray = entry[:3, :3].T @ (c - center)
            if ray @ h / np.linalg.norm(ray) < -0.65:
                continue
            if v == a:
                edge = g["projectedBorderPX"]
            else:
                px = project(b, v, mm(center))
                if not px:
                    continue
                edge = px["edgePX"]
            if edge >= 10 and angle(normal, c - center) < 75 and sightline(c, center, env) >= 2:
                views.append(v)
        metrics.update(
            views=views,
            axisDeg=round(angle(normal, k["axis"]), 1),
            viewDeg=round(angle(normal, center - cam), 1),
            edgePX=round(g["projectedBorderPX"]),
            sightMM=round(line, 1),
            carryMM=round(info["screenedMM"], 1),
            offsetMM=int(info["offsetMM"]),
            estimatedSteps=int(cost + onward + 68),
        )

    path, _ = motion.place(b, a, m, g, k, q, list(pegs.values()), screen=screen)
    return path[1][1], metrics


def rank(info, g, m, arm_cost):
    # Lower is better. Weight aperture visibility, obliquity and clearance,
    # not order of discovery. A projection cannot certify future visibility.
    _, h = local_frame(m, g)
    return (
        (0 if info["views"] else 28)
        + info["axisDeg"]
        + max(0, info["viewDeg"] - 55) * 0.65
        + min(50, max(0, 15 - info["edgePX"]) * 0.4)
        + max(0, 0.45 - h[2]) * 50
        + (20 if info["sightMM"] < 0 else 0)
        + max(0, 13 - info["carryMM"]) * 2
        + 0.18 * info["offsetMM"]
        + 0.07 * info["estimatedSteps"]
        + 0.025 * arm_cost
    )


def search(b, key, m, pegs, free, seconds=18):
    start = time.monotonic()
    env = rack_environment(b, list(pegs.values()))
    result = []
    crops = {}
    stats = dict(mug=key, grasps=0, pairs=0, limited=False)

    def distance(a):
        return float(np.linalg.norm(np.array(mm(b.tcp[a][:3, 3])) - m["center"]))

    arms = sorted(b.q, key=distance)
    streams = {a: lifts(b, a, m) for a in arms}
    # Defer a distant arm until the near arm has produced no route.
    far = streams.pop(arms[1]) if distance(arms[1]) - distance(arms[0]) > 200 else None
    for i in range(16):
        for a in list(streams):
            item = next(streams[a], None)
            if item is None:
                del streams[a]
                continue
            g, cost, q = item
            stats["grasps"] += 1
            base = np.array([-300 if a == "left" else 300, -450, 0])

            def priority(name):
                k = free[name]
                return np.linalg.norm(k["tip"] - base) - 0.25 * (base - k["tip"]) @ k["axis"]

            accepted = 0
            for name in sorted(free, key=priority):
                if time.monotonic() - start > seconds:
                    stats["limited"] = True
                    break
                k = free[name]
                if (a, name) not in crops:
                    crops[a, name] = carry.rack_region(b, a, k)
                stats["pairs"] += 1
                try:
                    entry, info = assess(b, a, m, g, q, cost, k, pegs, env, crops[a, name])
                except REJECT:
                    continue
                info.update(mug=key, arm=a, hook=name, yawDeg=g["yaw"], side=g["sign"])
                info["rankCost"] = round(float(rank(info, g, m, distance(a))), 1)
                result.append((info, g, cost, entry))
                accepted += 1
                if accepted >= 2:
                    break
            if stats["limited"]:
                break
        if far is not None and not result and (not streams or i >= 3):
            streams[arms[1]] = far
            far = None
        if stats["limited"] or not streams:
            break
        if (
            stats["grasps"] >= 3
            and any(r[0]["views"] for r in result)
            and len(result) >= 3
            and len({r[0]["hook"] for r in result}) >= 2
        ):
            break
        if stats["grasps"] >= 5 and result:
            break
    stats.update(feasible=len(result), seconds=round(time.monotonic() - start, 2))
    return sorted(result, key=lambda r: r[0]["rankCost"]), stats


def coverage(graph, mug, hook):
    """Maximum number of *other* targets that can use distinct remaining hooks."""
    owner = {}

    def assign(key, seen):
        for branch in sorted(graph[key] - seen):
            if branch in seen:
                continue
            seen.add(branch)
            if branch not in owner or assign(owner[branch], seen):
                owner[branch] = key
                return True
        return False

    return sum(assign(k, {hook}) for k in graph if k != mug)


def options(b, items, pegs, reserved, prefix):
    free = {k: v for k, v in pegs.items() if k not in reserved}
    rows = []
    stats = []
    if not free or b.step + 148 >= 800:
        return {}, stats
    for key, m in items.items():
        found, details = search(b, key, m, pegs, free)
        stats.append(details)
        # Preserve alternatives across arms and hooks before duplicating them.
        unique = {}
        for row in found:
            unique.setdefault((row[0]["arm"], row[0]["hook"]), row)
        choices = list(unique.values())
        for row in found:
            if len(choices) >= 4:
                break
            if not any(row is old for old in choices):
                choices.append(row)
        rows.extend(choices)
    graph = {k: {r[0]["hook"] for r in rows if r[0]["mug"] == k} for k in items}
    for meta, *_ in rows:
        meta["remainingCoverage"] = coverage(graph, meta["mug"], meta["hook"])
    rows.sort(key=lambda r: (-r[0]["remainingCoverage"], r[0]["rankCost"]))
    index = {}
    for meta, g, cost, entry in rows:
        target = f"{meta['mug']}-rim-{prefix}-{len(index) + 1}"
        meta["pickTarget"] = target
        plan = dict(g, selection=meta, entry=entry)
        index[target] = (meta["arm"], meta["mug"], plan, cost)
    return index, stats
