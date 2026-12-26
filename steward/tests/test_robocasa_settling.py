"""RoboCasa's verdict and the last physical exposure have different clocks."""

from contextlib import nullcontext
import json
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from steward import benchmark, rsi_v11
from steward.trajectory import annotation, dataset, live
from steward.trajectory.robocasa_settling import motion, with_settling


class EpisodeOver(Exception):
    pass


class Port:
    """A native endpoint with independent rigid bodies and no task metadata."""

    frame_dt = 0
    success_step = None

    def __init__(self, positions, *, record=True):
        self.writes = []
        self.sink = SimpleNamespace(write=self.writes.append)
        self.d = SimpleNamespace(time=0., xpos=np.zeros((2, 3)), xquat=np.array([[1., 0., 0., 0.]] * 2))
        self.env = SimpleNamespace(control_freq=20, step=self.step)
        self.arm_goal = self.base_goal = "moving"
        self.positions = iter(positions)
        self.actions = []
        if record:
            self.recorder = []

    def wait_until(self, until, seconds, wall_timeout):
        if self.success_step is not None:
            self.sink.write(dict(success=True, steps=2, sim_t=self.d.time))
            raise EpisodeOver()
        self.d.time = .1
        if until != "horizon":
            self.success_step = 2
        self.sink.write(dict(success=self.success_step is not None, success_step=self.success_step,
                             steps=2, sim_steps=2, sim_t=.1))
        if until in ("horizon", "beyond"):
            raise EpisodeOver()
        return self.d.time

    def _action(self):
        assert self.arm_goal is self.base_goal is None
        return np.array([0.] * 6 + [1.] + [0.] * 4 + [-1.])

    def step(self, action):
        assert not self.writes
        self.actions.append(action.tolist())
        self.d.time += .05
        self.d.xpos[1, 0] = next(self.positions)
        return self.d.time, None, False, {}

    def _record_step(self, action, *, settling_motion):
        assert self.obs == self.d.time
        self.recorder.append(settling_motion)


@pytest.mark.parametrize("beyond", [False, True])
@pytest.mark.parametrize("record", [False, True])
def test_first_success_waits_once_for_motion_to_finish(beyond, record):
    positions = [0., .04, .09, .09, .09, .09]
    port = with_settling(Port, EpisodeOver)(positions, record=record)
    if beyond:
        with pytest.raises(EpisodeOver):
            port.wait_until("beyond", 0, 30)
    else:
        assert port.wait_until(None, .1, 30) == pytest.approx(.4)
    with pytest.raises(EpisodeOver):
        port.wait_until(None, .05, 30)
    assert len(port.actions) == 6
    if record:
        assert np.asarray(port.recorder)[:, 0] == pytest.approx([0., .04, .05, 0., 0., 0.])
    assert port.writes == [dict(success=True, success_step=2, steps=2, sim_steps=2, sim_t=.1,
                                settling_steps=6, settling_complete=True, recorded_steps=8)]


def test_horizon_does_not_advance_the_simulation():
    port = with_settling(Port, EpisodeOver)([])
    with pytest.raises(EpisodeOver):
        port.wait_until("horizon", 0, 30)
    assert not port.actions and not port.writes[0]["success"]
    assert "settling_steps" not in port.writes[0]


def test_invalid_body_pose_stops_replay_and_keeps_the_native_result_for_diagnosis(tmp_path):
    port = with_settling(Port, EpisodeOver)([.2, np.nan])
    with pytest.raises(ValueError, match="body pose"):
        port.wait_until(None, .1, 30)
    verdict, = port.writes
    assert verdict["success"] and verdict["settling_error"] == "ValueError"
    (tmp_path / "eval.json").write_text(json.dumps(verdict))
    with pytest.raises(benchmark.BenchmarkError, match="settling failed"):
        benchmark._score(tmp_path)


def test_rotation_can_continue_at_a_fixed_position_and_quaternion_sign_is_irrelevant():
    initial = np.array([[1., 0., 0., 0.]] * 2)
    data = SimpleNamespace(xpos=np.zeros((2, 3)), xquat=-initial)
    assert motion(data, data.xpos, initial) == (0., 0.)
    data.xquat[1] = [math.cos(.12), 0., math.sin(.12), 0.]
    assert motion(data, data.xpos, initial) == pytest.approx((0., .24))


def test_stationary_scene_waits_for_delayed_motion():
    port = with_settling(Port, EpisodeOver)([0., 0., 0., .07, .07, .07, .07])
    port.wait_until(None, .1, 30)
    assert port.writes[0]["settling_steps"] == 7


def recorded(positions):
    port = with_settling(Port, EpisodeOver)(positions)
    port.wait_until(None, .1, 30)
    ev = dict(port.writes[0], task="SyntheticTask", split="pretrain", seed=0, control_freq=20,
              lang="Move an object.", layout_id=2, style_id=1, horizon_steps=2, official_comparable=True)
    run = dict(benchmark="robocasa", status="passed", eval=ev, body=rsi_v11.ROBOCASA,
               params=dict(task="SyntheticTask", split="pretrain", seed="0"))
    frames = [dict(step=i, time=i / 20, action=action, success=i >= 2, gripper={})
              for i, action in enumerate([None, *port.actions[:2], *port.actions])]
    for frame, sample in zip(frames[3:], port.recorder, strict=True):
        frame["settling_motion"] = sample
    return run, frames


@pytest.mark.parametrize("moving", [False, True])
def test_archive_separates_neutral_ticks_and_preserves_the_verdict_at_the_time_limit(moving):
    run, frames = recorded(np.arange(1, 41) * .01 if moving else [.02, .04, .06, .06, .06, .06])
    ev = live.evaluation(run, frames)
    assert ev["success_step"] == ev["horizon_steps"] == 2
    assert ev["steps"] == len(frames) - 1 == (42 if moving else 8)
    ep = dict(run, task="SyntheticTask", instruction=ev["lang"], steps=ev["steps"], success=True,
              seed=0, model="test", version="v11", calls=4, split="train", index=0)
    cal = dict(reference_camera="wrist", camera_axes="opencv_x_right_y_down_z_forward",
               views={"wrist": dict(camera_to_reference=np.eye(4).tolist())})
    meta = dataset.build_metadata(ep, ev, ev["lang"], "run", "case", "abc", 1, "date", cal,
                                  dict(cameras=[dict(id="wrist", intrinsics={})]))
    assert meta["evaluator_steps"] == 2 and meta["frames"] == len(frames)
    assert meta["settling_complete"] is not moving
    assert meta["success"] is True
    result = annotation.observed("abc", ep, frames, [], [], [])
    last = result["segments"][-1]
    assert last["label"] == "hold_position" and last["start_step"] == 2 and last["end_step"] == ev["steps"]
    assert not last["command_rows"]


def test_reviewed_action_ends_at_the_verdict_while_execute_covers_settling(monkeypatch):
    _, frames = recorded([.02, .04, .06, .06, .06, .06])
    for i, frame in enumerate(frames):
        frame["gripper"]["holding"] = i < 3
    ep = dict(task="SyntheticTask", instruction="Move an object.", success=True)
    commands = [{"step": 0, "command": {"tcp": {}}}]
    calls = [
        dict(step=1, call="p", tool="Plan", status="completed", arguments={}),
        dict(step=2, call="e", tool="Execute", status="completed", arguments={"planStep": 1},
             feedback=json.dumps(dict(started=0, finished=frames[-1]["time"], state="succeeded"))),
    ]
    skills = [("position", "Position the object", [("lower", "Lower the object", "tcp", 1)])]
    monkeypatch.setattr(annotation, "recipe", lambda *_: ("move", "Move", "object", "target", skills))
    tree = annotation.annotate("abc", ep, frames, commands, calls)
    assert tree["tool_events"][-1]["end_step"] == 8
    actions = [s for s in tree["segments"] if s["level"] == "primitive"]
    assert [(s["label"], s["start_step"], s["end_step"], s["command_rows"]) for s in actions] == [
        ("lower", 0, 2, [0]), ("hold_position", 2, 8, []),
    ]
    assert actions[0]["evidence"]["holding_changes"] == []
    assert actions[1]["evidence"]["holding_changes"] == [{"step": 3, "holding": False}]


@pytest.mark.parametrize("fault", ["flag", "score", "motion", "grip", "early", "missing", "angle", "truncated"])
def test_export_rejects_inconsistent_evidence_after_success(fault):
    run, frames = recorded([.02, .04, .06, .06, .06, .06])
    if fault == "flag":
        frames[2]["settling_motion"] = (0., 0.)
    elif fault == "score":
        frames[1]["success"] = True
    elif fault == "motion":
        frames[-1]["action"][0] = .01
    elif fault == "grip":
        frames[-1]["action"][6] = -1.
    elif fault == "early":
        frames[5]["settling_motion"] = (0., 0.)
    elif fault == "missing":
        del run["eval"]["settling_complete"]
    elif fault == "angle":
        frames[-1]["settling_motion"] = (0., .2)
    elif fault == "truncated":
        frames.pop()
    with pytest.raises(ValueError):
        live.evaluation(run, frames)


def test_live_save_rejects_new_commands_during_settling(tmp_path):
    run, frames = recorded([.02, .04, .06, .06, .06, .06])
    dataset.write(tmp_path / "steps.jsonl", dataset.as_lines(frames))
    dataset.write(tmp_path / "commands.jsonl", dataset.as_lines([dict(step=2, command={"gripper": "close"})]))
    with pytest.raises(ValueError, match="commands after RoboCasa success"):
        live.publish(tmp_path / "archive", tmp_path, tmp_path, run, None)
    assert not (tmp_path / "archive").exists()


@pytest.mark.parametrize("version,task,save,settle", [
    ("v11", "AnyPlacement", True, True), ("v11", "AnyPress", False, True),
    ("v10", "AnyPress", True, False), ("v10", "AnyPlacement", False, False),
])
def test_v11_instruments_every_task_even_without_a_dataset(
        tmp_path, monkeypatch, version, task, save, settle):
    monkeypatch.setenv("RSI_VERSION", version)
    args = SimpleNamespace(controller="rsi", bench_timeout=3, save_trajectory=save, save_failed_trajectory=False)
    spec = dict(body=rsi_v11.ROBOCASA, python="python", port=["{python}", "-u", "robocasa_port.py"])
    run = dict(scenario="bench:robocasa", benchmark="robocasa", params=dict(task=task), renderer="native", mode="agent")

    def adapter(command, root, env, log):
        assert (env.get("STEWARD_ROBOCASA_SETTLE") == "1") is settle
        assert ("STEWARD_CAPTURE_DIR" in env) is save
        assert (Path(command[2]).name == "port.py") is (settle or save)
        return nullcontext(None)

    monkeypatch.setattr(benchmark, "_adapter", adapter)
    monkeypatch.setattr(benchmark, "_connect", lambda *args: "robot")
    monkeypatch.setattr(benchmark, "_drive", lambda *args: {"status": "incomplete"})
    assert benchmark._episode(args, tmp_path, spec, tmp_path, run)["status"] == "incomplete"


def test_recording_and_settling_do_not_leak_between_adapter_launches(tmp_path):
    env = {"STEWARD_CAPTURE_DIR": "previous", "STEWARD_ROBOCASA_SETTLE": "1"}
    command = ["python", "planar_bridge.py", "robocasa_port"]
    _, replay = live.instrument(command, env, "robocasa", None, settle=True)
    _, capture = live.instrument(command, env, "robocasa", tmp_path)
    assert replay == {"STEWARD_ROBOCASA_SETTLE": "1"}
    assert capture == {"STEWARD_CAPTURE_DIR": str(tmp_path)}
