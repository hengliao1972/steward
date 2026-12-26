"""Doro v9 on fixed-base RoboTwin encoders and synthetic head-camera data."""

import json
from pathlib import Path
import threading
from types import SimpleNamespace

import numpy as np
import pytest

from steward.doro_v9 import ROBOTWIN
from steward.ego.runtime import EgoRuntime
from steward.ego.work_block import BodyControls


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


def test_only_the_robotwin_head_exposes_calibrated_regions():
    controls = _controls()
    down = {"p": [0, 0, 1], "q": [2 ** -0.5, 0, 2 ** -0.5, 0]}
    runtime = SimpleNamespace(body_controls=controls, _lock=threading.Lock(),
                              estimator=SimpleNamespace(camera_pose=lambda odom, name: down),
                              _visible_segments=lambda *args: [])
    depth = np.ones((60, 80))
    depth[26:34, 33:47] = 0.91
    rgb = np.full((60, 80, 3), 200, dtype=np.uint8)
    rgb[26:34, 33:47] = [255, 0, 0]
    rgb[8:16, :10] = [0, 0, 255]
    frame = {"camera": "head_camera", "header": {"stamp": 1, "odometry": {}},
             "rgb": rgb, "depth": depth, "fovy": 60}
    sample = EgoRuntime._camera_observation(runtime, frame, frame)
    assert sample.pop("jpeg")
    expected = json.loads((Path(__file__).parent / "expected/doro-robotwin-head.json").read_text())
    assert json.dumps(sample, sort_keys=True, allow_nan=False) == json.dumps(expected, sort_keys=True)
    assert controls.measure_head(dict(frame, depth=np.zeros_like(depth)), down) == {}
    wrist = dict(frame, camera="left_camera")
    assert "rgbdInBase" not in EgoRuntime._camera_observation(runtime, wrist, wrist, down)
    runtime.body_controls = BodyControls(controls.runtime, {"embodiment": "cobot-magic"}, [])
    assert "rgbdInBase" not in EgoRuntime._camera_observation(runtime, frame, frame, down)
