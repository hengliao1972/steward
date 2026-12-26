"""The toy-assembly goal follows the task's side-lying car rule.

The task text asks for the car body laid on its side, wheels aligned to the side screw holes and
fastened, then flipped to the other side. ``toy_assembly_goal`` used to carry a plain ``upright``
gate, which gated every car pair to unsatisfied as soon as the body lay on its side. The car wheel
constraints now use the ``side-mount`` posture: the body's side-hole axis (local y) is vertical, the
round wheels lie flat on the up side face and their spin carries no heading.
"""

from __future__ import annotations

import math

from steward.authoring.service import toy_assembly_goal
from steward.math3d import quat_from_axis_angle, quat_from_yaw, quat_mul, quat_rotate
from steward.world.goals import evaluate


def _rx(deg: float) -> list[float]:
    return quat_from_axis_angle([1.0, 0.0, 0.0], math.radians(deg))


def _world(body_p, body_q, rel_p, rel_q=(1.0, 0.0, 0.0, 0.0)) -> dict:
    off = quat_rotate(body_q, rel_p)
    return {"p": [body_p[i] + off[i] for i in range(3)], "q": quat_mul(body_q, list(rel_q))}


def _poses(roll_deg: float = 90.0, wheel_rel_q=None, body_rel_q=None) -> dict:
    """Assembled plane + car with the car body rolled onto one side and wheels on its side holes.

    ``wheel_rel_q`` is the wheel's orientation in the body frame (default: flat, hub up, so the
    wheel is upright in the world when the body is laid on its side).
    ``body_rel_q`` overrides the body orientation in the world.
    """
    if wheel_rel_q is None:
        wheel_rel_q = _rx(-roll_deg)  # cancels the body's roll: the wheel lies flat in the world
    body_q = list(body_rel_q) if body_rel_q is not None else _rx(roll_deg)
    bp = [1.0, -0.5, 0.80]
    poses = {"w:car-body": {"p": bp, "q": body_q}}
    # hole centres (x=±0.05, y=±0.048, z=0.01575) + half wheel thickness 0.010 along the hole axis
    for wid, rel in (("w:car-wheel-fl", (0.05, 0.058, 0.01575)),
                     ("w:car-wheel-fr", (0.05, -0.058, 0.01575)),
                     ("w:car-wheel-rl", (-0.05, 0.058, 0.01575)),
                     ("w:car-wheel-rr", (-0.05, -0.058, 0.01575))):
        poses[wid] = _world(bp, body_q, list(rel), wheel_rel_q)
    # plane assembled upright: wing on top, gear below
    fp = [1.0, 1.0, 0.75]
    poses["w:plane-fuselage"] = {"p": fp, "q": [1.0, 0.0, 0.0, 0.0]}
    poses["w:plane-wing"] = {"p": [1.02, 1.0, 0.82], "q": [1.0, 0.0, 0.0, 0.0]}
    poses["w:plane-gear"] = {"p": [1.0, 1.0, 0.72], "q": [1.0, 0.0, 0.0, 0.0]}
    return poses


def _car(rep: dict) -> list[dict]:
    return [e for e in rep["errors"] if e["a"] == "w:car-body"]


def test_side_lying_assembled_car_satisfies_every_car_pair():
    rep = evaluate(toy_assembly_goal(), _poses(90.0).__getitem__)
    assert rep["satisfied"] == 6
    assert all(e["satisfied"] for e in _car(rep))


def test_either_side_can_lie_down_and_wheels_face_either_way():
    # rolled the other way, hubs facing the table (wheel is upside down in the world)
    rep = evaluate(toy_assembly_goal(), _poses(-90.0, wheel_rel_q=_rx(-90.0)).__getitem__)
    assert rep["satisfied"] == 6


def test_a_wheels_spin_about_its_hub_carries_no_heading():
    # a round wheel rotated about its hub axis (world yaw spin added to the flat wheel)
    for deg in (0.0, 90.0, 180.0, 270.0):
        spin = quat_mul(_rx(90.0), quat_from_yaw(math.radians(deg)))
        rep = evaluate(toy_assembly_goal(), _poses(90.0, wheel_rel_q=spin).__getitem__)
        assert rep["satisfied"] == 6, deg


def test_the_old_flat_lay_beside_an_upright_body_no_longer_counts():
    # body upright; wheels flat on the table beside it at the same body-frame offsets
    rep = evaluate(toy_assembly_goal(), _poses(0.0).__getitem__)
    car = _car(rep)
    assert all(e["positionErrM"] <= 0.04 for e in car)  # the offsets match, the posture does not
    assert not any(e["satisfied"] for e in car)
    assert rep["satisfied"] == 2  # only the plane pairs


def test_an_upside_down_or_standing_body_fails_the_side_mount_posture():
    for q in (_rx(180.0), quat_from_axis_angle([0.0, 1.0, 0.0], math.pi / 2)):
        rep = evaluate(toy_assembly_goal(), _poses(body_rel_q=q).__getitem__)
        assert not any(e["satisfied"] for e in _car(rep))


def test_a_wheel_on_edge_or_off_the_hole_fails():
    # wheel tipped upright on its rim (its hub axis horizontal)
    edge = quat_from_axis_angle([0.0, 1.0, 0.0], math.pi / 2)
    rep = evaluate(toy_assembly_goal(), _poses(90.0, wheel_rel_q=edge).__getitem__)
    assert not any(e["satisfied"] for e in _car(rep))
    # one wheel 5 cm off its hole
    poses = _poses(90.0)
    w = poses["w:car-wheel-fl"]
    w["p"] = [w["p"][0], w["p"][1], w["p"][2] + 0.05]
    rep = evaluate(toy_assembly_goal(), poses.__getitem__)
    sat = [e for e in _car(rep) if e["satisfied"]]
    assert len(sat) == 3


def test_plane_pairs_keep_the_upright_gate():
    poses = _poses(90.0)
    poses["w:plane-wing"] = {"p": [1.02, 1.0, 0.82], "q": _rx(180.0)}
    rep = evaluate(toy_assembly_goal(), poses.__getitem__)
    wing = [e for e in rep["errors"] if e["b"] == "w:plane-wing"][0]
    assert wing["satisfied"] is False


def test_loose_wheels_on_the_table_beside_the_side_lying_body_do_not_count():
    # The body is laid on its side; the wheels are still lying loose on the table around it
    # (inside the old xy window only because the third body-frame coordinate was ignored).
    poses = _poses(90.0)
    for wid, xy in (("w:car-wheel-fl", (1.05, -0.60)), ("w:car-wheel-fr", (1.05, -0.66)),
                    ("w:car-wheel-rl", (1.25, -0.60)), ("w:car-wheel-rr", (1.25, -0.66))):
        poses[wid] = {"p": [xy[0], xy[1], 0.75], "q": [1.0, 0.0, 0.0, 0.0]}
    rep = evaluate(toy_assembly_goal(), poses.__getitem__)
    assert not any(e["satisfied"] for e in _car(rep))
