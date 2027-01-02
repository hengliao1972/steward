"""Exercise the native controller with the official robot port protocols."""

import math
import threading
from types import SimpleNamespace as NS

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from steward.ego.specs.registry import compute_finger_gap_m, resolve_from_identity
from steward.ego.universal_route_a_bridge import HoldStateTracker, UniversalLinkAs6DoFPort
from steward.ego.universal_runtime import NativeEgoRuntime
from steward.math3d import matrix_from_quat, quat_from_matrix


@pytest.mark.parametrize("body,hz,count", [
    ("simplerenv-google-robot", 3, 540),
    ("simplerenv-widowx", 5, 96),
])
def test_robot_profile_and_control_rate(body, hz, count):
    identity = {"robotId": "robot-1", "embodiment": body, "tcpControl": "delta"}
    bundle = resolve_from_identity(identity)
    sim, arm = bundle.simulator, bundle.embodiment
    assert sim.id == arm.id == body.replace("-", "_")
    assert sim.control_freq_hz == hz
    assert sim.primary_camera == arm.primary_camera
    assert sim.wrist_camera is arm.wrist_camera is None
    assert sum(t["episodes"] for t in sim.launch["tasks"].values()) == count
    runtime = object.__new__(NativeEgoRuntime)
    runtime.body, runtime._identity, runtime._graspnet_embodiment = body, identity, None
    planner = runtime._resolve_graspnet_embodiment()
    assert planner.control_dt_s == pytest.approx(1 / hz)
    assert planner.hold_feedback_mode == "port_boolean"
    tracker = HoldStateTracker()
    grip = {"state": "closed", "fingerQpos": [0.5, 0.5]}
    assert tracker.verify(None, grip, planner)[1] == "unverified"
    for holding in (True, False):
        assert tracker.verify(None, dict(grip, holding=holding), planner)[0] is holding
    if hz == 3:
        assert math.isnan(compute_finger_gap_m(grip["fingerQpos"], mode=planner.finger_qpos_mode))


def controller(mode, header):
    runtime = object.__new__(NativeEgoRuntime)
    runtime.body = "simplerenv-google-robot"
    runtime._identity = {"embodiment": runtime.body, "tcpControl": mode}
    runtime._graspnet_embodiment = None
    runtime._stop_event = threading.Event()
    runtime._read_proprio = lambda: header
    sent = []
    runtime.link = NS(command=sent.append)
    return runtime, sent


def test_delta_uses_measured_pose_and_base_rotation_axes():
    R = Rotation.from_euler("y", .4).as_matrix()
    p = [.5, .2, .3]
    runtime, sent = controller("delta", {"tcpInBase": {"p": p, "q": quat_from_matrix(R)}})
    target = runtime._current_tcp_pose()
    np.testing.assert_allclose(target[:3, :3], R, atol=1e-7)
    np.testing.assert_allclose(target[:3, 3], p)
    target[:3, 3] += [.02, 0, -.01]
    target[:3, :3] = Rotation.from_euler("x", .12).as_matrix() @ R
    runtime._send_cmd({"tcp": target.round(5).tolist(), "gripper": "close"})
    action = sent[0]["tcp"]
    assert sent[0]["gripper"] == "close"
    assert (action["action"], action["frame"]) == ("move_tcp_delta", "base")
    np.testing.assert_allclose(action["translation"], [.02, 0, -.01], atol=1e-6)
    np.testing.assert_allclose(action["rotation"], [.12, 0, 0], atol=1e-5)


def test_absolute_and_legacy_tcp_protocols():
    target = np.eye(4)
    target[:3, :3] = Rotation.from_euler("x", .32).as_matrix()
    target[:3, 3] = [.4, .1, .2]
    runtime, sent = controller("absolute", {})
    cmd = {"tcp": target.tolist()}
    runtime._send_cmd(cmd)
    action = sent[0]["tcp"]
    assert (action["action"], action["frame"]) == ("move_tcp", "base")
    np.testing.assert_allclose(action["position"], target[:3, 3])
    np.testing.assert_allclose(matrix_from_quat(action["orientation"]), target[:3, :3])
    runtime._send_cmd({"tcp": action})
    assert sent[1] == sent[0]
    runtime._identity.pop("tcpControl")
    runtime._send_cmd(cmd)
    assert sent[2]["tcp"] == target.tolist()


def test_unusable_target_or_measurement_never_reaches_port():
    runtime, sent = controller("delta", {"tcpInBase": {"p": [0, 0, 0], "q": [1, 0, 0, 0]}})
    for invalid in ([], [[1], []], None, np.full((4, 4), np.nan),
                    np.diag([1, 1, 1, 2]), np.diag([1, 1, -1, 1]), np.diag([2, 1, 1, 1])):
        with pytest.raises(ValueError):
            runtime._send_cmd({"tcp": invalid})
    for header in ({}, {"tcpInBase": {"p": [0, 0, 0], "q": [0, 0, 0, 0]}}):
        runtime._read_proprio = lambda: header
        with pytest.raises(ValueError):
            runtime._send_cmd({"tcp": np.eye(4).tolist()})
    assert not sent


def test_relative_rig_uses_sample_encoders_and_opencv_axes():
    relative = np.eye(4)
    relative[:3, 3] = [.1, .2, .3]
    views = {"head": {"camera_to_reference": np.eye(4).tolist()},
             "side": {"camera_to_reference": relative.tolist()},
             "direct": {"camera_to_base": np.eye(4).tolist()}}
    packet = dict(reference_camera="head", views=views, joint_encoders={"tilt": .1}, stamp=12)
    rt = NS(link=NS(kinematics=lambda: packet))

    def camera_pose(camera, joints, odometry):
        assert camera == "head" and joints == packet["joint_encoders"]
        assert odometry == dict(x=0, y=0, yaw=0)
        return {"q": [1, 0, 0, 0], "p": [1, 2, 3]}

    rt._camera_pose = camera_pose
    result = UniversalLinkAs6DoFPort(rt).kinematics()
    assert result["stamp"] == 12 and result["views"]["direct"] == views["direct"]
    assert "camera_to_base" not in views["head"]
    T = np.asarray(result["views"]["side"]["camera_to_base"])
    np.testing.assert_allclose(T[:3, 3], [1.3, 1.9, 2.8])
    np.testing.assert_allclose(T[:3, :3], [[0, 0, 1], [-1, 0, 0], [0, -1, 0]])
