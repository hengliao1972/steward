"""RSI on fixed-base RoboTwin encoders and synthetic head-camera data."""

import json
from pathlib import Path
import threading
from types import SimpleNamespace

import numpy as np
import pytest

from steward.rsi_v9 import ROBOTWIN
from steward.ego.runtime import CommandStepLink, EgoRuntime, RobotLink
from steward.ego.skills import SkillExecutor
from steward.ego.work_block import BodyControls
from steward.net import HttpError


def _controls():
    joints = {f"{side}_joint{i}": 0.0 for side in ("L", "R", "fl", "fr") for i in range(1, 7)}
    joints.update({f"{side}_joint{i}": 0.04 for side in ("fl", "fr") for i in (7, 8)})
    runtime = SimpleNamespace(executor=None, selectable_arms=("L", "R"), fixed_base=True,
                              config=SimpleNamespace(block_max_actions=4),
                              link=SimpleNamespace(proprioception=lambda: {"stamp": 1, "joints": joints}))
    return BodyControls(runtime, {"embodiment": ROBOTWIN}, [])


def test_previews_follow_both_port_aliases_without_moving_the_robot():
    controls = _controls()
    feedback = controls.feedback()
    assert "navigate" not in controls.fields
    assert feedback["tcpInBase"]["L"]["p"] == pytest.approx([0.456172, 0.300324, 0.942], abs=1e-6)
    assert feedback["tcpInBase"]["R"]["p"] == pytest.approx([0.457194, -0.305233, 0.941], abs=1e-6)
    actions = []
    for side in ("L", "R"):
        joints = dict(feedback["joints"])
        joints[f"{side}_joint1"] = 0.1
        pose = controls._arm_pose({"arm": side}, joints, solve=False)
        assert pose["p"] != feedback["tcpInBase"][side]["p"]
        step = {"action": "move_tcp", "arm": side, "frame": "base", "position": pose["p"], "orientation": pose["q"]}
        actions.append(step)
        command = controls._arm_pose(step, feedback["joints"], solve=True)
        assert set(command) == {f"{side}_joint{i}" for i in range(1, 7)}
        predicted = controls._arm_pose(step, feedback["joints"] | command, solve=False)
        assert np.linalg.norm(np.subtract(predicted["p"], pose["p"])) <= 0.003
        assert abs(np.dot(predicted["q"], pose["q"])) >= 0.9997
    assert controls.preview(actions)["feasible"]
    rejected = controls.preview([actions[0], dict(actions[1], position=[5, 0, 1])])
    assert not rejected["feasible"] and rejected["actionIndex"] == 2
    assert controls.feedback() == feedback


@pytest.mark.parametrize("terminal", ["gripper", "joints"])
@pytest.mark.parametrize("status", [200, 409])
def test_terminal_command_finishes_block_before_target_check_or_followup_motion(monkeypatch, terminal, status):
    controls = _controls()
    sample = controls.runtime.link.proprioception()
    sent = []

    def command(link, cmd):
        sent.append(cmd)
        if terminal in cmd and status == 409:
            raise HttpError(409, "episode ended")

    monkeypatch.setattr(RobotLink, "command", command)
    link = CommandStepLink("http://robot", lambda: terminal in sent[-1])
    monkeypatch.setattr(link, "proprioception", lambda: sample)
    controls.runtime.link = link
    controls.runtime._generation = 1
    controls.runtime._skill_generation = lambda: 1
    controls.executor = SimpleNamespace(_stop=threading.Event(), _wait=lambda _: None,
                                        config=SimpleNamespace(grasp_wait_s=.1))
    target = controls._arm_pose({"arm": "R"}, dict(sample["joints"], R_joint1=.1), solve=False)
    job = SimpleNamespace(log=[])
    controls.execute(job, [
        {"action": "gripper", "arm": "R", "mode": "close"},
        {"action": "move_tcp", "arm": "R", "position": target["p"], "orientation": target["q"], "frame": "base"},
        {"action": "gripper", "arm": "R", "mode": "open"},
    ])
    result = job.postcondition
    assert result["taskCompleted"] is True
    assert result["total"] == 3 and result["actionIndex"] == len(sent) == (1 if terminal == "gripper" else 2)
    assert result["completed"] == len(sent) - 1
    assert result["bodyFeedback"]["joints"]["R_joint1"] == 0
    runtime = EgoRuntime.__new__(EgoRuntime)
    runtime.link = link
    runtime.executor = SkillExecutor(link.command, lambda: pytest.fail("read after completion"), str)
    assert runtime.stop_motion() == {"stopped": None}
    assert runtime.executor._stop.is_set()
    with pytest.raises(HttpError, match="已结束"):
        link.command({"gripper": {"R_link6": "open"}})
    assert len(sent) == result["actionIndex"]


def test_stop_still_holds_the_base_while_the_episode_is_active(monkeypatch):
    sent = []
    monkeypatch.setattr(RobotLink, "command", lambda link, cmd: sent.append(cmd))
    runtime = EgoRuntime.__new__(EgoRuntime)
    runtime.link = CommandStepLink("http://robot", lambda: False)
    runtime.executor = SkillExecutor(runtime.link.command, lambda: {"odometry": {"x": 1, "y": 2, "yaw": 0}}, str)
    assert runtime.stop_motion() == {"stopped": None}
    assert sent == [{"base": [1, 2, 0]}]


@pytest.mark.parametrize("status,success", [(409, False), (500, True)])
def test_command_error_alone_does_not_complete_the_task(monkeypatch, status, success):
    def rejected(link, cmd):
        raise HttpError(status, "refused")

    monkeypatch.setattr(RobotLink, "command", rejected)
    link = CommandStepLink("http://robot", lambda: success)
    with pytest.raises(HttpError, match="refused"):
        link.command({"gripper": {"L_link6": "close"}})
    assert not link.episode_completed


def _head():
    controls = _controls()
    down = {"p": [0, 0, 1], "q": [2 ** -0.5, 0, 2 ** -0.5, 0]}
    runtime = EgoRuntime.__new__(EgoRuntime)
    runtime.body_controls = controls
    runtime.camera_mounts = {}
    runtime._lock = threading.Lock()
    runtime.estimator = SimpleNamespace(camera_pose=lambda odom, name: down,
                                        category_probs=lambda *args: {"bottle": .54, "unknown": .46})
    depth = np.ones((60, 80))
    depth[26:34, 33:47] = 0.91
    rgb = np.full((60, 80, 3), 200, dtype=np.uint8)
    rgb[26:34, 33:47] = [255, 0, 0]
    rgb[8:16, :10] = [0, 0, 255]
    frame = {"camera": "head_camera", "header": {"stamp": 1, "odometry": {}},
             "rgb": rgb, "depth": depth, "fovy": 60}
    frame["mask"] = np.zeros(depth.shape, np.uint16)
    frame["mask"][26:34, 33:47] = 7
    frame["labels"] = {7: {"bottle": .9101}}
    return runtime, frame, down


def test_head_combines_mask_and_geometry_without_repeating_the_bottle(monkeypatch):
    from steward.ego import rsi_objects

    runtime, frame, down = _head()
    projects = []
    original = rsi_objects._cloud

    def project(*args):
        projects.append(1)
        return original(*args)

    monkeypatch.setattr(rsi_objects, "_cloud", project)
    sample = runtime._camera_observation(frame, frame)
    assert sample.pop("jpeg") and len(projects) == 1
    expected = json.loads((Path(__file__).parent / "expected/doro-robotwin-head.json").read_text())
    assert json.dumps(sample, sort_keys=True, allow_nan=False) == json.dumps(expected, sort_keys=True)
    bottle, marking = sample["objects"]
    assert bottle["maskId"] == 7 and bottle["semantic"]["score"] == .9101
    assert marking["maskId"] is None and marking["kind"] == "marking"
    empty = dict(frame, depth=np.zeros_like(frame["depth"]))
    assert runtime._camera_observation(empty, empty, down)["objects"] == []
    wrist = dict(frame, camera="left_camera")
    assert "surfaceZ" not in runtime._camera_observation(wrist, wrist, down)
    runtime.body_controls = BodyControls(runtime.body_controls.runtime, {"embodiment": "cobot-magic"}, [])
    assert "surfaceZ" not in runtime._camera_observation(frame, frame, down)


def test_depth_only_object_survives_a_missed_mask_and_touching_instances_keep_distinct_ids():
    runtime, frame, down = _head()
    frame["depth"][40:48, 12:22] = .92
    frame["mask"][26:34, 40:47] = 3
    frame["labels"][3] = {"mug": .88}
    rows = runtime._camera_objects(frame, frame, down)["objects"]
    left, right = sorted((o for o in rows if o["maskId"]), key=lambda o: o["pixelUV"][0])
    assert (left["maskId"], right["maskId"]) == (7, 3)
    assert (left["semantic"]["category"], right["semantic"]["category"]) == ("bottle", "mug")
    unknown, = [o for o in rows if o["maskId"] is None and o["kind"] == "object"]
    assert unknown["category"] == "unknown" and unknown["topM"] == .08
    assert len({o["id"] for o in rows}) == len(rows)


def test_panda_single_cloud_preserves_highest_surface_and_decimated_mask(monkeypatch):
    from steward.ego.rsi_runtime import RSIEgoRuntime
    from steward.ego import rsi_objects

    base, frame, down = _head()
    runtime = RSIEgoRuntime.__new__(RSIEgoRuntime)
    runtime.estimator = base.estimator
    runtime.body_controls = None
    runtime.camera_mounts = {"agentview": dict(down, p=[.5, 0, 1])}
    frame["camera"] = "agentview"
    frame["depth"][40:46, 31:38] = .96
    frame["mask"][26:34, 32:48] = 7
    frame["mask"][:6, :8] = 9
    frame["labels"][9] = {"chair": .95}
    reduced = dict(frame, mask=frame["mask"][1::2, 1::2], _stride=2)
    result = runtime._camera_objects(reduced, frame, down)
    assert result["frame"] == "base" and result["surfaceZ"] == 0
    assert not {"visible", "surfaceLandmarks", "rgbdInBase"} & result.keys()
    assert not any(o["maskId"] == 9 for o in result["objects"])
    bottle, = [r for r in result["objects"] if r["maskId"] == 7]
    assert bottle["topXY"][0] == pytest.approx(.5, abs=.01)
    assert bottle["centerM"][0] == pytest.approx(.5, abs=.01)
    assert "ends" in bottle and "boxUV" in bottle
    assert any(r["maskId"] is None and r["topM"] == .04 for r in result["objects"])
    monkeypatch.setattr(rsi_objects, "_cloud", lambda *_: pytest.fail("projected snapshot twice"))
    assert runtime._camera_observation(reduced, frame, down)["objects"] == result["objects"]


def test_partial_mask_uses_the_same_depth_component_without_changing_recorded_pixels():
    runtime, frame, down = _head()
    frame["mask"][26:34, 43:47] = 0
    original = frame["mask"].copy()
    obs = runtime._camera_objects(frame, frame, down)
    bottle, = [o for o in obs["objects"] if o["kind"] == "object"]
    assert bottle["centerM"] == [0, 0, .09] and bottle["maskId"] == 7
    np.testing.assert_array_equal(frame["mask"], original)


def test_small_overlapping_mask_does_not_hide_or_join_two_unlabelled_regions():
    runtime, frame, down = _head()
    frame["mask"][:] = 0
    frame["mask"][26:34, 39:41] = 7
    objects = runtime._camera_objects(frame, frame, down)["objects"]
    raised = sorted((o for o in objects if o["kind"] == "object"), key=lambda o: o["pixelUV"][0])
    assert [o["maskId"] for o in raised] == [None, 7, None]
    assert [o["category"] for o in raised] == ["unknown", "bottle", "unknown"]


def test_support_mask_does_not_hide_an_unknown_object_or_marking():
    runtime, frame, down = _head()
    frame["mask"][:] = 1
    frame["labels"] = {1: {"table": .9}}
    items = runtime._camera_objects(frame, frame, down)["objects"]
    assert {i["kind"]: i["maskId"] for i in items} == {"support": 1, "object": None, "marking": None}
    assert all(i["category"] == "unknown" for i in items if i["maskId"] is None)
