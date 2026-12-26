"""Tipped (side-lying) mount seats: the released orientation keeps its roll in the toy profile.

A car body rolled about +x by wrist roll has its +y wheel mounts facing up. The release FK
restates that orientation on the track; ES emits the full pose quaternion, and the planar
hole fit projects holes through it, so a wheel seats on the true world mount instead of a
yaw-only box's notional position.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from steward.assembly_profile import enabled as assembly_enabled
from steward.assets.generators import steward_bot
from steward.ego.estimator import EgoEstimator
from steward.ego.esim import Esim
from steward.ego.estimator import Track
from steward.math3d import quat_from_axis_angle, quat_from_yaw, quat_mul, tip_roll_from_quat

pytestmark = pytest.mark.skipif(not assembly_enabled(),
                                reason="the assembly profile's hole-targeted place semantics")


def _track(eid, category, pos, size, yaw=0.0):
    return Track(id=eid, category_counts={category: 5.0}, pos=np.array(pos, dtype=float),
                 var=np.full(3, 1e-4), yaw=yaw, yaw_var=1e-3, size=np.array(size, dtype=float),
                 observations=10, first_seen=0.0, last_seen=0.0, existence=1.0)


def _scene(held="e:wheel"):
    from steward.ego.arm import Arm
    model = steward_bot().to_dict()
    est = EgoEstimator(robot_model=model)
    est.odometry = {"x": 0.0, "y": 1.0, "yaw": -math.pi / 2, "sigma": {"pos": 0.0, "yaw": 0.0}}
    est.joints = {"lift": 0.85, "reach": 0.1, "wrist_yaw": 0.0, "wrist_roll": 0.0}
    est.tracks["e:table"] = _track("e:table", "table", [0.0, 0.0, 0.375], [0.8, 0.8, 0.75])
    body = _track("e:body", "car_body", [0.25, 0.1, 0.80], [0.16, 0.07, 0.10])
    body.released_quat = quat_mul(quat_from_yaw(0.0), quat_from_axis_angle([1.0, 0.0, 0.0], math.pi / 2))
    body.released_tip_source = "released_fk"
    est.tracks["e:body"] = body
    est.tracks["e:wheel"] = _track("e:wheel", "car_wheel", [0.35, 0.3, 0.758], [0.05, 0.05, 0.016])
    est.held_id = held
    est.tracks[held].held = True
    esim = Esim(model)
    esim.arm = Arm(esim.arm.geometry)
    return esim, est.to_scene()


def test_side_lying_body_emits_full_pose_with_roll():
    from steward.math3d import tip_roll_from_quat
    _, scene = _scene()
    body = scene.entity("e:body")
    assert tip_roll_from_quat(body.pose.value["q"]) == pytest.approx(math.pi / 2, abs=1e-6)
    # Asset-frame hole (0.05, 0.048, 0.01575) is restated about the box centre: z - 0.07/2.
    # Rolled +90 about x that gives world offset (0.05, +0.01925, +0.048) from the box centre.
    up = [a.value["screw-hole"] for a in body.rigid.links[0].affordances
          if isinstance(a.value, dict) and a.value["screw-hole"]["id"] == "wheel_0"][0]
    assert up["p"] == pytest.approx([0.05, 0.048, 0.01575 - 0.035], abs=1e-6)


def test_place_wheel_on_side_lying_body_seats_the_tipped_mount():
    esim, scene = _scene()
    receipt = esim.predict(scene, "place", {"on": "e:body", "hole": "wheel_0"})
    assert receipt["feasible"], receipt["issues"]
    assert receipt["plan"].get("mate") is True
    assert any("aligned screw holes on e:body" in i and "hub->wheel_0" in i for i in receipt["issues"])
    spot = receipt["plan"]["spot"]
    # body box centre at (0.25, 0.1); rolled wheel_0 mount offset is (0.05, +0.01925)
    assert spot == pytest.approx([0.30, 0.1 + 0.01925], abs=2e-3)


def test_release_fk_quat_restates_roll_from_the_grasp():
    """Gripper rotated +90 about x since grasp -> released_quat carries Rx(+90): holes face up."""
    from steward.math3d import matrix_from_quat, quat_from_matrix, quat_rotate, tip_roll_from_quat
    from steward.ego.estimator import EgoEstimator
    model = steward_bot().to_dict()
    est = EgoEstimator(robot_model=model)
    t = _track("e:body", "car_body", [0.25, 0.1, 0.76], [0.16, 0.10, 0.045])
    t.held = True
    t.held_by = est.held_gripper or "gripper"
    t.grasp_world_yaw = 0.0
    r0 = matrix_from_quat(quat_from_yaw(0.0))
    t.grasp_association = {"gripperRotationAtGrasp": r0.tolist(), "graspWorldYawRad": 0.0}
    est.tracks["e:body"] = t
    est.held_id = "e:body"
    r1 = matrix_from_quat(quat_mul(quat_from_yaw(0.0), quat_from_axis_angle([1.0, 0.0, 0.0], math.pi / 2)))
    body = {"stamp": 10.0, "joints": {"lift": 0.85, "reach": 0.1, "wrist_yaw": 0.0},
            "odometry": {"x": 0.0, "y": 0.0, "yaw": 0.0}}
    est.gripper_rotation = lambda *a, **k: r1
    est.held_position = lambda *a, **k: np.array([0.25, 0.1, 0.86])
    est.release_at("e:body", [0.25, 0.1], body=body, target=None)
    assert t.released_quat is not None
    assert tip_roll_from_quat(t.released_quat) == pytest.approx(math.pi / 2, abs=1e-6)
    n = quat_rotate(t.released_quat, [0.0, 1.0, 0.0])  # wheel_0 mount normal in body frame
    assert n[2] == pytest.approx(1.0, abs=1e-6)


def test_released_orientation_survives_a_track_rename_or_merge():
    """A released side-lying part re-observed under a new id (or merged into an observation
    track) keeps its release orientation and its released category's hole template."""
    from steward.assembly_profile import enabled as assembly_enabled
    from steward.ego.estimator import EgoEstimator
    model = steward_bot().to_dict()
    est = EgoEstimator(robot_model=model)
    est.stamp = 50.0
    q = quat_mul(quat_from_yaw(0.0), quat_from_axis_angle([1.0, 0.0, 0.0], math.pi / 2))
    old = _track("e:old", "bowl", [0.30, 0.10, 0.80], [0.15, 0.05, 0.12])
    old.released_quat = list(q)
    old.released_tip_source = "released_fk"
    old.released_category = "car_body"
    old.placement = {"releasedAt": 49.0, "expectedXYM": [0.30, 0.10], "observation": None}
    est.tracks[old.id] = old
    est._drop(old, "merged: duplicate", into=None)
    fresh = est._new_track({"category": "bowl", "size": [0.15, 0.05, 0.12],
                            "color": None, "screwHoles": None}, np.array([0.31, 0.11, 0.80]), 0.0, 0.01)
    assert fresh is not None
    assert fresh.released_quat is not None
    assert tip_roll_from_quat(fresh.released_quat) == pytest.approx(math.pi / 2, abs=1e-6)
    assert fresh.category == "car_body"
    # the surviving entity exposes car_body holes again, facing up
    ent = est._track_entity(fresh)
    holes = [a.value["screw-hole"] for a in ent.rigid.links[0].affordances
             if isinstance(a.value, dict) and "screw-hole" in a.value]
    assert {h["id"] for h in holes} == {"wheel_0", "wheel_1", "wheel_2", "wheel_3"}


def test_released_roll_follows_the_fused_yaw_when_the_body_is_nudged():
    """After a bump the released body's heading changes: the entity keeps the released roll
    (Rx +90) but takes the current fused yaw instead of the frozen release heading."""
    from steward.ego.estimator import EgoEstimator
    model = steward_bot().to_dict()
    est = EgoEstimator(robot_model=model)
    q = quat_mul(quat_from_yaw(-0.17), quat_from_axis_angle([1.0, 0.0, 0.0], math.pi / 2))
    track = _track("e:body", "car_body", [1.08, -0.36, 0.80], [0.16, 0.067, 0.10], yaw=-0.17)
    track.released_quat = list(q)
    track.released_tip_source = "released_fk"
    track.released_category = "car_body"
    est.tracks[track.id] = track
    ent = est._track_entity(track)
    assert tip_roll_from_quat(ent.pose.value["q"]) == pytest.approx(math.pi / 2, abs=1e-6)
    from steward.math3d import yaw_from_quat, wrap_angle
    assert abs(wrap_angle(yaw_from_quat(ent.pose.value["q"]) - (-0.17))) < 1e-6
    track.yaw = 0.38  # nudged by ~30 deg, fused yaw follows
    ent = est._track_entity(track)
    assert tip_roll_from_quat(ent.pose.value["q"]) == pytest.approx(math.pi / 2, abs=1e-6)
    assert abs(wrap_angle(yaw_from_quat(ent.pose.value["q"]) - 0.38)) < 1e-6
