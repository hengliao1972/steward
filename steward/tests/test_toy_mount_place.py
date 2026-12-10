"""Assembly-profile place seats a part on a mate's declared screw holes (car body x wheel).

The screw-board hole semantics (planar hole seat by declared markers) apply to the toy
assembly parts here: the wheel's hub seats on a car-body wheel mount, and a screw seats on
a hub, without any new skill. The toy profile keeps part posture yaw-only, so the seat is
the upright-body planar mount; the tipped-side-mount flow stays with the off profile.
"""

from __future__ import annotations

import math

import pytest

from steward.assembly_profile import enabled as assembly_enabled
from steward.assets.generators import steward_bot
from steward.ego.esim import Esim
from steward.ego.estimator import EgoEstimator
from test_place_align_holes import _esim, _track

pytestmark = pytest.mark.skipif(not assembly_enabled(),
                                reason="the assembly profile's hole-targeted place semantics")


def _car_scene(held: str):
    model = steward_bot().to_dict()
    est = EgoEstimator(robot_model=model)
    est.odometry = {"x": 0.0, "y": 1.0, "yaw": -math.pi / 2, "sigma": {"pos": 0.0, "yaw": 0.0}}
    est.joints = {"lift": 0.85, "reach": 0.1, "wrist_yaw": 0.0, "wrist_roll": 0.0}
    est.tracks["e:table"] = _track("e:table", "table", [0.0, 0.0, 0.375], [0.8, 0.8, 0.75])
    est.tracks["e:body"] = _track("e:body", "car_body", [0.25, 0.1, 0.772], [0.16, 0.10, 0.045])
    est.tracks["e:wheel"] = _track("e:wheel", "car_wheel", [0.35, 0.3, 0.758], [0.05, 0.05, 0.016])
    est.tracks["e:screw"] = _track("e:screw", "toy_screw", [0.20, 0.35, 0.76], [0.048, 0.048, 0.066])
    est.held_id = held
    est.tracks[held].held = True
    return model, est.to_scene()


def test_place_wheel_seats_on_the_named_car_body_mount():
    model, scene = _car_scene("e:wheel")
    receipt = _esim(model).predict(scene, "place", {"on": "e:body", "hole": "wheel_0"})
    assert receipt["feasible"], receipt["issues"]
    assert receipt["plan"].get("mate") is True
    assert any("aligned screw holes on e:body" in i and "hub->wheel_0" in i for i in receipt["issues"])
    # The seat is the mount's declared position in the body frame, not a free-spot guess.
    body = scene.entity("e:body")
    bx, by = body.pose.value["p"][0], body.pose.value["p"][1]
    assert receipt["plan"]["spot"] == pytest.approx([bx + 0.05, by + 0.048], abs=1e-3)


def test_place_wheel_aligns_to_a_mount_from_the_table_support():
    model, scene = _car_scene("e:wheel")
    receipt = _esim(model).predict(scene, "place", {"on": "e:table", "alignTo": "e:body", "hole": "wheel_1"})
    assert receipt["feasible"], receipt["issues"]
    assert any("aligned screw holes on e:body" in i and "hub->wheel_1" in i for i in receipt["issues"])
    body = scene.entity("e:body")
    bx, by = body.pose.value["p"][0], body.pose.value["p"][1]
    assert receipt["plan"]["spot"] == pytest.approx([bx + 0.05, by - 0.048], abs=1e-3)


def test_place_screw_seats_on_the_wheel_hub():
    model, scene = _car_scene("e:screw")
    receipt = _esim(model).predict(scene, "place", {"on": "e:wheel"})
    assert receipt["feasible"], receipt["issues"]
    assert receipt["plan"].get("mate") is True or receipt["plan"].get("alignTo") == "e:wheel"
    wheel = scene.entity("e:wheel")
    wx, wy = wheel.pose.value["p"][0], wheel.pose.value["p"][1]
    assert receipt["plan"]["spot"] == pytest.approx([wx, wy], abs=1e-3)


def test_place_hole_survives_merged_id_churn():
    """Ids the belief merged away resolve before the fit: post-churn names still seat the mount."""
    from steward.ego.estimator import EgoEstimator
    model = steward_bot().to_dict()
    est = EgoEstimator(robot_model=model)
    est.odometry = {"x": 0.0, "y": 1.0, "yaw": -math.pi / 2, "sigma": {"pos": 0.0, "yaw": 0.0}}
    est.joints = {"lift": 0.85, "reach": 0.1, "wrist_yaw": 0.0, "wrist_roll": 0.0}
    est.tracks["e:table"] = _track("e:table", "table", [0.0, 0.0, 0.375], [0.8, 0.8, 0.75])
    est.tracks["e:76"] = _track("e:76", "car_body", [0.25, 0.1, 0.772], [0.16, 0.10, 0.045])
    est.tracks["e:38"] = _track("e:38", "car_wheel", [0.35, 0.3, 0.758], [0.05, 0.05, 0.016])
    est.merged_into["e:3"] = "e:76"
    est.merged_into["e:15"] = "e:38"
    est.held_id = "e:38"
    est.tracks["e:38"].held = True
    # The runtime canonicalises the caller's pre-churn ids before prediction.
    params = {"target": est.canonical_id("e:15"), "on": est.canonical_id("e:3"), "hole": "wheel_0"}
    receipt = _esim(model).predict(est.to_scene(), "place", params)
    assert receipt["feasible"], receipt["issues"]
    assert any("aligned screw holes on e:76" in i and "hub->wheel_0" in i for i in receipt["issues"])
    assert receipt["plan"]["spot"] == pytest.approx([0.30, 0.148], abs=1e-3)


def test_place_hole_on_a_box_support_says_why_it_cannot_mate():
    """A hole-targeted call must never degrade into a silent box placement: the receipt names the
    mismatch instead of seat-and-forget."""
    model, scene = _car_scene("e:wheel")
    scene.entity("e:body").category.value = "box"
    receipt = _esim(model).predict(scene, "place", {"on": "e:body", "hole": "wheel_0"})
    assert not receipt["feasible"]
    assert any("hole target unavailable" in i and "box" in i for i in receipt["issues"])
    # Without the hole target the box placement keeps its ordinary path.
    plain = _esim(model).predict(scene, "place", {"on": "e:body"})
    assert "hole target unavailable" not in str(plain["issues"])


def test_place_wheel_hub_seats_in_the_mate_heading_not_the_carry_heading():
    """A round hub cannot verify a half turn: the catalogue seat keeps the mate's heading, so a
    carried rotation cannot leave the wheel 180 degrees off its mount."""
    from steward.scene.schema import Est
    model, scene = _car_scene("e:wheel")
    wheel = scene.entity("e:wheel")
    wheel.state_vars["orientation"] = Est(value={"graspWorldYawRad": math.pi / 2})
    receipt = _esim(model).predict(scene, "place", {"on": "e:body", "hole": "wheel_0"})
    assert receipt["feasible"], receipt["issues"]
    # The seat's chosen heading is the mate's (0.0), not the carried pi/2.
    assert any("0.000000 world radians" in i for i in receipt["issues"])
    assert not any("1.570796 world radians" in i for i in receipt["issues"])


def test_place_hole_refuses_loudly_when_the_mount_lost_its_holes():
    """A mount whose hole features are gone (re-identified, category drifted) must not free-place
    a hole-targeted call: the receipt refuses and says the interface is missing."""
    model, scene = _car_scene("e:wheel")
    body = scene.entity("e:body")
    body.rigid.links[0].affordances = [a for a in body.rigid.links[0].affordances
                                       if not (isinstance(a.value, dict) and "screw-hole" in a.value)]
    receipt = _esim(model).predict(scene, "place", {"on": "e:body", "hole": "wheel_0"})
    assert not receipt["feasible"]
    assert any("RSI_ALIGN_REQUIRED" in i and "screw holes" in i for i in receipt["issues"])


def test_place_flip_rights_an_upside_down_part_upright():
    """An upside-down part cannot be righted by re-placing: an explicit flip=true plans the
    half-turn release and keeps the hole seat, so the part lands top up."""
    model, scene = _car_scene("e:wheel")
    receipt = _esim(model).predict(scene, "place", {"on": "e:body", "hole": "wheel_0", "flip": True})
    assert receipt["feasible"], receipt["issues"]
    assert abs(abs(receipt["plan"].get("wristRoll") or 0) - math.pi) <= 1e-6
    assert any("aligned screw holes on e:body" in i and "hub->wheel_0" in i for i in receipt["issues"])
    body = scene.entity("e:body")
    assert receipt["plan"]["spot"] == pytest.approx([body.pose.value["p"][0] + 0.05,
                                                     body.pose.value["p"][1] + 0.048], abs=1e-3)


def test_place_still_refuses_roll_through_the_hole_fit():
    """Only the explicit half turn is admitted: a tipped release stays refused, and flip+roll
    together is still refused outright."""
    model, scene = _car_scene("e:wheel")
    esim = _esim(model)
    rolled = esim.predict(scene, "place", {"on": "e:body", "hole": "wheel_0", "roll": math.pi / 2})
    assert not rolled["feasible"]
    assert any("planar hole fitting cannot validate" in i for i in rolled["issues"])
    both = esim.predict(scene, "place",
                        {"on": "e:body", "hole": "wheel_0", "roll": math.pi / 2, "flip": True})
    assert not both["feasible"]
    assert any("flip and roll" in i for i in both["issues"])
