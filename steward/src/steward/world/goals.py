"""Scenario goals checked against the World State (Steward plane only; never sent to robots).

``relative-poses``: an arrangement stated as constraints between entity pairs, independent of where
on the support the arrangement lies or how it is turned. Each constraint says where ``b`` lies in
``a``'s frame (``offset`` [dx, dy] metres, ``yawDeg`` heading difference, default 0; an optional ``offsetZ``
also checks the third body-frame coordinate); with
``upright`` both must lie with their top face up. A constraint may override that attitude gate with
its own ``"posture"``:

* ``"side-mount"`` — ``a`` lies on its side (its local y axis, the side-hole axis, vertical and its
  top face on edge) and ``b`` is a round part lying flat on the up side face, either face up;
* ``"none"`` — no attitude gate;
* ``"both"`` — both top faces up.

A ``"upright": false`` on the constraint waives the goal-level gate for that pair, and
``"ignoreYaw": true`` waives its heading check (a rotationally symmetric part seated on its hub
axis has no meaningful heading). The report counts the satisfied constraints, the
largest group of entities joined by satisfied constraints (all entities: the arrangement is
complete), and lists each constraint's position and heading error, so a caller can see which
neighbourhood is off by how much instead of only that the whole is not yet right.

Interchangeable parts: constraints whose ``b`` entities share one parent ``a`` and one asset id
(pass ``asset_of``) are matched by assignment rather than by fixed identity — a car kit's four
identical wheels may sit at the four corners in any physical arrangement, because the scene gives
an embodied robot no signal that could tell those instances apart. Distinct assets keep the strict
fixed pairing (a wing is not a landing gear). Without ``asset_of`` the report falls back to fixed
pairing, matching the historical behaviour.
"""

from __future__ import annotations

import math
from itertools import permutations

from steward.math3d import pose_compose, pose_inverse, quat_rotate, wrap_angle, yaw_from_quat

# beyond this many interchangeable constraints the factorial assignment search is capped and the
# group falls back to fixed pairing; real kits (4 wheels, 9 tiles) stay far below
_ASSIGNMENT_LIMIT = 8

# same 20 degree upright threshold as the relative-poses goal
_UPRIGHT_COS = math.cos(math.radians(20.0))
_UPRIGHT_SIN = math.sin(math.radians(20.0))


def _axis_up(pose: dict, axis: tuple[float, float, float] = (0.0, 0.0, 1.0)) -> float:
    """World-z component of the pose's local ``axis``."""
    return quat_rotate(pose["q"], list(axis))[2]


def _gated(constraint: dict, pose_a: dict, pose_b: dict, goal_upright: bool) -> bool:
    """Whether the attitude gate disqualifies a pair before distance is considered."""
    posture = constraint.get("posture")
    if posture == "side-mount":
        # A part seated on the side faces of a body laid on its side: the body's local y axis
        # (the side-hole axis) is vertical and its top face is on edge; the round part lies flat
        # on the up side face, either face up (the hub may face the body or the table).
        a_y, a_z = _axis_up(pose_a, (0.0, 1.0, 0.0)), _axis_up(pose_a)
        b_z = _axis_up(pose_b)
        return not (abs(a_y) >= _UPRIGHT_COS and abs(a_z) <= _UPRIGHT_SIN and abs(b_z) >= _UPRIGHT_COS)
    if posture == "none":
        return False
    if posture == "both":
        return not (_axis_up(pose_a) > _UPRIGHT_COS and _axis_up(pose_b) > _UPRIGHT_COS)
    explicit = constraint.get("upright")
    upright = goal_upright if explicit is None else bool(explicit)
    return upright and not (_axis_up(pose_a) > _UPRIGHT_COS and _axis_up(pose_b) > _UPRIGHT_COS)


def _pair_error(pose_a: dict, pose_b: dict, gated: bool, offset: list, yaw_deg: float,
                pos_tol: float, yaw_tol: float, check_yaw: bool = True,
                offset_z: float | None = None) -> dict:
    rel = pose_compose(pose_inverse(pose_a), pose_b)
    dx, dy = offset
    if offset_z is None:
        pos_err = math.hypot(rel["p"][0] - dx, rel["p"][1] - dy)
    else:
        pos_err = math.sqrt((rel["p"][0] - dx) ** 2 + (rel["p"][1] - dy) ** 2
                            + (rel["p"][2] - float(offset_z)) ** 2)
    yaw_err = abs(wrap_angle(yaw_from_quat(rel["q"]) - math.radians(yaw_deg)))
    ok = not gated and pos_err <= pos_tol and (not check_yaw or yaw_err <= yaw_tol)
    return {"satisfied": ok, "positionErrM": round(pos_err, 4),
            "yawErrDeg": round(math.degrees(yaw_err), 2)}


def evaluate(goal: dict, pose_of, asset_of=None) -> dict:
    """Progress towards ``goal``.

    :param goal: the scenario's ``goal`` record.
    :param pose_of: World State root pose (``{p, q}``) of an entity id.
    :param asset_of: optional asset id (``str | None``) of an entity id; enables interchangeable-
        part assignment for same-asset constraints under one parent (see module docstring).
    :returns: ``{kind, satisfied, total, largestGroup, entities, complete, errors}``.
    """
    if goal.get("kind") != "relative-poses":
        raise ValueError(f"unknown goal kind {goal.get('kind')!r}")
    tol = goal.get("tolerance", {})
    pos_tol = float(tol.get("positionM", 0.03))
    yaw_tol = math.radians(float(tol.get("yawDeg", 15.0)))
    entities = list(goal["entities"])
    poses = {eid: pose_of(eid) for eid in entities}
    goal_upright = bool(goal.get("upright"))
    parent = {eid: eid for eid in entities}

    def find(x: str) -> str:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    constraints = goal["constraints"]
    groups: dict[tuple, list[int]] = {}
    for i, c in enumerate(constraints):
        key = (c["a"], (asset_of(c["b"]) if asset_of is not None else None))
        groups.setdefault(key, []).append(i)

    errors: list[dict | None] = [None] * len(constraints)
    satisfied = 0
    for key, idxs in groups.items():
        interchangeable = key[1] is not None and len(idxs) >= 2 and len(idxs) <= _ASSIGNMENT_LIMIT
        if not interchangeable:
            for i in idxs:
                c = constraints[i]
                e = _pair_error(poses[c["a"]], poses[c["b"]],
                                _gated(c, poses[c["a"]], poses[c["b"]], goal_upright),
                                c["offset"], c.get("yawDeg", 0.0), pos_tol, yaw_tol,
                                check_yaw=not c.get("ignoreYaw", False), offset_z=c.get("offsetZ"))
                errors[i] = {"a": c["a"], "b": c["b"], **e}
                if e["satisfied"]:
                    satisfied += 1
                    parent[find(c["a"])] = find(c["b"])
            continue
        best: list[dict] | None = None
        best_score = None
        for perm in permutations(range(len(idxs))):
            es = []
            for j, i in enumerate(idxs):
                c = constraints[i]
                b = constraints[idxs[perm[j]]]["b"]
                es.append(_pair_error(poses[c["a"]], poses[b],
                                      _gated(c, poses[c["a"]], poses[b], goal_upright),
                                      c["offset"], c.get("yawDeg", 0.0), pos_tol, yaw_tol,
                                      check_yaw=not c.get("ignoreYaw", False), offset_z=c.get("offsetZ")))
            score = (sum(e["satisfied"] for e in es), -sum(e["positionErrM"] for e in es))
            if best_score is None or score > best_score:
                best_score = score
                best = es
        for j, i in enumerate(idxs):
            c = constraints[i]
            errors[i] = {"a": c["a"], "b": c["b"], **best[j]}
            if best[j]["satisfied"]:
                satisfied += 1
                parent[find(c["a"])] = find(c["b"])

    groups_count: dict[str, int] = {}
    for eid in entities:
        root = find(eid)
        groups_count[root] = groups_count.get(root, 0) + 1
    largest = max(groups_count.values()) if groups_count else 0
    return {"kind": "relative-poses", "satisfied": satisfied, "total": len(goal["constraints"]),
            "largestGroup": largest, "entities": len(entities),
            # complete: every stated constraint is satisfied. (largestGroup == entities would
            # never hold for a goal made of independent assemblies, like an airplane and a car.)
            "complete": satisfied == len(constraints),
            "errors": errors}
