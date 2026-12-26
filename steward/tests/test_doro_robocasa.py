"""RoboCasa v11 controls on synthetic depth and encoder readings."""

import json
import math
from threading import Event
from types import SimpleNamespace
from uuid import uuid4

import numpy as np
import pytest

from steward import benchmark
from steward.rsi_v11 import ROBOCASA
from steward.rsi_v11.contact import VIEWS, displacement, drawer, panel
from steward.ego import server
from steward.ego.bodies import prepare_body
from steward.ego.rsi_objects import _table
from steward.ego.rsi_runtime import RSIEgoRuntime
from steward.ego.motion_errors import SkillFailed, SkillStopped, TaskCompleted
from steward.ego.runtime import RobotLink
from steward.ego.work_block import BodyControls
from steward.math3d import pose_compose
from steward.net import HttpError
from steward.world import maniskill_control


def controls(embodiment=ROBOCASA, port="absolute"):
    runtime = SimpleNamespace(
        executor=SimpleNamespace(config=SimpleNamespace()), selectable_arms=(), fixed_base=False,
        config=SimpleNamespace(block_max_actions=4), camera_mounts={}, link=SimpleNamespace(),
    )
    return BodyControls(runtime, {"embodiment": embodiment, "tcpControl": port}, [])


def test_contact_requires_one_pandaomron_motion(monkeypatch):
    monkeypatch.delenv("RSI_VERSION", raising=False)
    body = controls()
    assert set(body.runtime.camera_mounts) == set(VIEWS)
    assert body.fields["contact"]["motion"]["enum"] == [
        "upper_button", "base_button", "next_button", "lever_down", "swing_shut",
        "drawer_front", "drawer_right", "drawer_left", "drawer_lower",
    ]
    step = {"action": "contact", "motion": "lever_down"}
    body.validate([step])
    with pytest.raises(ValueError, match="by itself"):
        body.validate([step, {"action": "gripper", "mode": "open"}])
    with pytest.raises(ValueError, match="must be one of"):
        body.validate([dict(step, motion="unknown")])
    for other in [controls("libero-mounted-panda"), controls(port="delta")]:
        with pytest.raises(ValueError, match="Unsupported body action"):
            other.validate([step])
    monkeypatch.setenv("RSI_VERSION", "v10")
    assert "contact" not in controls().fields


def test_snapshot_projects_every_camera_into_the_current_tcp_frame(monkeypatch):
    monkeypatch.setenv("RSI_VERSION", "v11")
    setup = prepare_body(ROBOCASA)
    runtime = RSIEgoRuntime(RobotLink("http://unused.invalid"), setup.model, setup.config, arm=setup.arm)
    runtime.body_controls = BodyControls(runtime, {"embodiment": ROBOCASA, "tcpControl": "absolute"}, [])
    cameras = [*VIEWS, "robot0_eye_in_hand"]
    monkeypatch.setattr(runtime, "_cameras", lambda body: cameras.copy())
    monkeypatch.setattr(runtime, "_fuse_camera_frames", lambda body, frames: frames)
    monkeypatch.setattr(runtime, "_perception_rows", lambda frame: 64)
    downward = [math.sqrt(.5), 0., math.sqrt(.5), 0.]

    def exposure(camera, body):
        mask = np.zeros((64, 64), dtype=np.uint8)
        mask[25:39, 25:39] = 1
        return dict(camera=camera, fovy=60., header=body, mask=mask, labels={},
                    rgb=np.zeros((64, 64, 3), dtype=np.uint8), depth=np.where(mask, .28, .40))

    monkeypatch.setattr(runtime, "_frame_at", exposure)
    estimate = runtime.estimator
    for stamp, yaw, wrist_x in [(1., .1, .47), (2., -1.3, .65)]:
        estimate.odometry = dict(x=3., y=-4., yaw=yaw)
        def map_pose(camera):
            x = .55 if camera in VIEWS else wrist_x
            return pose_compose(estimate.base_pose(), dict(p=[x, -.09, 1.32], q=downward))

        monkeypatch.setattr(estimate, "camera_pose", map_pose)
        runtime._capture(dict(stamp=stamp, odometry=estimate.odometry))
        # A later odometry update must not change coordinates of an earlier exposure.
        estimate.odometry = dict(x=4., y=2., yaw=2.)
        for camera in cameras:
            view = runtime.observe_camera(camera)
            assert view["frame"] == "base"
            target = next(item for item in view["objects"] if item["maskId"] == 1)
            assert target["topXY"] == pytest.approx([.55 if camera in VIEWS else wrist_x, -.09], abs=.001)
            assert target["topM"] == pytest.approx(1.04)


def test_press_uses_the_measured_surface_and_visible_protrusion():
    i, j = np.mgrid[-8:9, -8:9]
    table = np.stack([.63 + i * .01, j * .01, np.full_like(i, .92, dtype=float)], axis=-1)
    wall = np.stack([np.where(i**2 + j**2 <= 2, .714, .73), i * .005, 1.18 + j * .005], axis=-1)
    points = np.vstack([table, wall])
    height, _, raised = _table(points, np.ones(points.shape[:2], bool), True, .92)
    assert height == pytest.approx(.92)
    assert raised.sum() == i.size
    plane, front, _, peaks = panel(points, "upper")
    assert plane == pytest.approx(height, abs=.003)
    assert front > .70
    assert peaks[0][1:] == pytest.approx([.714, 0, 1.18], abs=.006)
    with pytest.raises(SkillFailed, match="Panel not visible"):
        panel(points, "low")


def test_drawer_needs_a_broad_front_and_accounts_for_base_motion():
    y, z = np.mgrid[-.18:.19:.02, .55:.73:.02]
    face = np.stack([np.full_like(y, .71), y, z], axis=-1)
    assert drawer(face) == pytest.approx([.71, .64, 0], abs=.02)
    assert drawer(face[:2]) is None
    assert displacement((1., 2., math.pi / 2), (.9, 2.3, math.pi / 2)) == pytest.approx((.3, .1, 0.))


def test_next_button_does_not_move_without_an_untried_target(monkeypatch):
    monkeypatch.setenv("RSI_VERSION", "v11")
    with pytest.raises(SkillFailed, match="No untried"):
        controls().contact.operate("next_button", {})


@pytest.mark.parametrize("endpoint", ["gripper", "clock"])
@pytest.mark.parametrize("status", [200, 409])
def test_success_during_a_motion_finishes_execute_on_the_last_sample(tmp_path, monkeypatch, endpoint, status):
    monkeypatch.setenv("RSI_VERSION", "v11")
    verdict = tmp_path / "eval.json"
    verdict.write_text('{"success":false}')
    link = maniskill_control._agent_link("http://robot", Event(), task_completed=lambda: benchmark._score(tmp_path)["success"])
    commands = []
    sample = {"stamp": 0., "joints": {}, "tcpAtTarget": False}

    def post(method, url, body, timeout):
        if url.endswith("/command"):
            commands.append(body)
            terminal = endpoint == "gripper" and "gripper" in body
        else:
            terminal = "until" in body and "tcp" in commands[-1]
            if "until" in body:
                sample["stamp"] = body["until"]
        if terminal:
            sample["stamp"] += .05
            verdict.write_text(json.dumps({"success": True, "success_step": 232, "steps": 232}))
            if status == 409:
                raise HttpError(409, "episode over")
        return {"t": sample["stamp"]}

    monkeypatch.setattr(maniskill_control, "call", post)
    monkeypatch.setattr(link, "proprioception", lambda: sample.copy())
    monkeypatch.setattr(link, "release", lambda hold: None)
    setup = prepare_body(ROBOCASA)
    runtime = RSIEgoRuntime(link, setup.model, setup.config, arm=setup.arm)
    monkeypatch.setattr(runtime.executor, "_state", link.proprioception)
    snapshots = []
    monkeypatch.setattr(runtime, "_capture", lambda **kwargs: snapshots.append(kwargs))
    monkeypatch.setattr(server, "JsonServer", lambda routes, **kwargs: routes)
    identity = {"robotId": "w:panda", "embodiment": ROBOCASA, "tcpControl": "absolute"}
    api = server.ego_api(runtime, robot_identity=identity, body_controls=True)
    prefix = "/instance/" + api["GET", "/ego/body"]({}, {})["instance"]
    tcp = {"action": "move_tcp", "frame": "base", "position": [.56, .11, 1.38], "orientation": [0, 1, 0, 0]}
    actions = [{"action": "gripper", "mode": "open"}, tcp, {"action": "gripper", "mode": "close"}]
    job = api["POST", prefix + "/body/execute"]({}, {"requestId": str(uuid4()), "actions": actions})
    result = api["POST", prefix + "/skill/wait"]({}, {"job": job["id"], "timeoutS": 3})
    assert result["state"] == "succeeded", result
    assert result["finished"] == sample["stamp"] > 0
    postcondition = result["postcondition"]
    assert postcondition["taskCompleted"] is True
    assert postcondition["completed"] == (0 if endpoint == "gripper" else 1)
    assert postcondition["actionIndex"] == postcondition["completed"] + 1
    assert postcondition["total"] == 3
    assert postcondition["bodyFeedback"]["stamp"] == result["finished"]
    assert not snapshots
    assert api["POST", prefix + "/skill/stop"]({}, {})["stopped"] is None
    with pytest.raises(HttpError, match="已完成"):
        link.command({"gripper": "close"})
    assert commands == [{"gripper": "open"}] + ([{"tcp": tcp}] if endpoint == "clock" else [])


@pytest.mark.parametrize("status, success", [(409, False), (500, True), (504, False)])
def test_horizon_and_robot_errors_do_not_confirm_a_task(monkeypatch, status, success):
    def fail(*args, **kwargs):
        raise HttpError(status, "episode over")

    monkeypatch.setattr(maniskill_control, "call", fail)
    link = maniskill_control._agent_link("http://robot", Event(), task_completed=lambda: success)
    with pytest.raises(HttpError) as error:
        link.wait_until(.05, "skill/test")
    assert error.value.status == status
    assert not link.episode_completed


@pytest.mark.parametrize("reset", [False, True], ids=["cancelled", "new episode"])
def test_cancellation_or_a_new_episode_blocks_late_success(monkeypatch, reset):
    monkeypatch.setenv("RSI_VERSION", "v11")
    body = controls()
    body.runtime._generation = 1
    body.runtime._skill_generation = lambda: 1
    body.executor._stop = Event()
    monkeypatch.setattr(body, "feedback", lambda: {"stamp": .05})

    def finish_late(job, step):
        if reset:
            body.runtime._generation += 1
        else:
            body.executor._stop.set()
        raise TaskCompleted()

    monkeypatch.setattr(body, "_step", finish_late)
    job = SimpleNamespace()
    with pytest.raises(SkillStopped):
        body.execute(job, [{"action": "gripper", "mode": "open"}])
    assert "taskCompleted" not in job.postcondition
