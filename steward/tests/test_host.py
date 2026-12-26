"""Steward host behaviour that depends on the main-thread OpenGL rule."""

from __future__ import annotations

import threading

import pytest

from steward.net import HttpError, call
from steward.phases import PHASES
from steward.world.server import StewardHost


def _pump_while(host: StewardHost, work) -> dict:
    result: dict = {}

    def run() -> None:
        try:
            result["value"] = work()
        except Exception as exc:  # noqa: BLE001 - captured for the assertion
            result["error"] = exc

    thread = threading.Thread(target=run)
    thread.start()
    while thread.is_alive():
        host.pump(0.05)
    return result


def test_episode_load_and_reset_over_wca_run_on_main_thread(kitchen_root, tmp_path):
    host = StewardHost(kitchen_root, scenario="phase0-kitchen", run_dir=tmp_path).start()
    try:
        wca = host.wca.url
        png = _pump_while(host, lambda: call("GET", f"{wca}/wca/render?camera=overview&width=160&height=120"))
        assert png["value"].startswith(b"\x89PNG")
        jpeg = _pump_while(host, lambda: call("GET", f"{wca}/wca/render?camera=overview&width=160&height=120&format=jpeg"))
        assert jpeg["value"].startswith(b"\xff\xd8")
        bad = _pump_while(host, lambda: call("GET", f"{wca}/wca/render?camera=overview&format=gif"))
        assert bad["error"].status == 400
        loaded = _pump_while(host, lambda: call("POST", f"{wca}/wca/episode",
                                                {"action": "load", "scenario": "phase0-kitchen"}))
        assert loaded["value"]["scenario"] == "phase0-kitchen"
        reset = _pump_while(host, lambda: call("POST", f"{wca}/wca/episode", {"action": "reset"}))
        assert reset["value"] == {"reset": True}
        assert call("GET", f"{wca}/wca/status")["t"] < 5.0
    finally:
        host.stop()


@pytest.mark.parametrize("level", PHASES)
def test_phase_switch_updates_the_robot_sensor_interface(kitchen_root, tmp_path, level):
    host = StewardHost(kitchen_root, scenario="phase0-kitchen", run_dir=tmp_path,
                       misnames={"cup": "picture"}).start()
    try:
        result = call("POST", f"{host.wca.url}/wca/phase", {"level": level})
        assert result["level"] == level
        assert {phase["level"] for phase in result["levels"]} == set(PHASES)
        robot = host.robot_servers["w:robot-1"].url
        frame = call("GET", f"{robot}/sensors")
        assert (frame.get("imaging"), frame.get("masks"), "detections" in frame) == {
            "phase0": (None, None, True),
            "phase0-misnamed": (None, None, True),
            "phase1": ("rgbd", True, False),
            "phase1-sam": ("rgbd", False, False),
        }[level]
    finally:
        host.stop()


def test_rejected_misnamed_phase_preserves_the_sensors_and_the_next_episode(kitchen_root, tmp_path):
    host = StewardHost(kitchen_root, scenario="phase0-chores", phase="phase1", run_dir=tmp_path).start()
    try:
        wca = host.wca.url
        robot = host.robot_servers["w:robot-1"].url
        with pytest.raises(HttpError, match="no misnames configured") as rejected:
            call("POST", f"{wca}/wca/phase", {"level": "phase0-misnamed"})
        assert rejected.value.status == 400
        assert call("GET", f"{wca}/wca/phase")["level"] == "phase1"
        sensors = call("GET", f"{robot}/sensors")
        assert sensors["imaging"] == "rgbd" and sensors["masks"]

        loaded = _pump_while(host, lambda: call("POST", f"{wca}/wca/episode",
                                                {"action": "load", "scenario": "phase0-shuttle"}))
        assert loaded["value"]["scenario"] == "phase0-shuttle"
        assert call("GET", f"{wca}/wca/phase")["level"] == "phase1"
        sensors = call("GET", f"{robot}/sensors")
        assert sensors["imaging"] == "rgbd" and sensors["masks"]
    finally:
        host.stop()


def test_ego_runtime_forgets_ego_state_when_the_episode_restarts(kitchen_root, tmp_path):
    from steward.assets.generators import steward_bot
    from steward.ego.runtime import EgoRuntime, RobotLink

    host = StewardHost(kitchen_root, scenario="phase0-kitchen", run_dir=tmp_path)
    runtime = EgoRuntime(RobotLink(host.robot_servers["w:robot-1"].url), steward_bot().to_dict())
    host.sim.step_seconds(1.0)
    runtime._poll_once()
    assert runtime.estimator.tracks
    old = runtime.estimator
    host.sim.reset()
    runtime._poll_once()
    assert runtime.estimator is not old
    assert runtime.estimator.version == 1
    host.stop()


def test_ego_runtime_forgets_ego_state_on_a_reset_before_the_clock_moved(kitchen_root, tmp_path):
    """With the world frozen while idle, a reset can land at the time the episode started; the new
    episode number still makes the robot forget all it believed, ids and roles included."""
    from steward.assets.generators import steward_bot
    from steward.ego.runtime import EgoRuntime, RobotLink

    host = StewardHost(kitchen_root, scenario="phase0-kitchen", run_dir=tmp_path)
    runtime = EgoRuntime(RobotLink(host.robot_servers["w:robot-1"].url), steward_bot().to_dict())
    runtime._poll_once()
    old = runtime.estimator
    assert old.tracks and old.stamp == 0.0
    runtime._roles[next(iter(old.tracks))] = "table"
    host.sim.reset()
    runtime._poll_once()
    assert runtime.estimator is not old and runtime.estimator.version == 1
    assert not runtime._roles
    host.stop()


def test_switch_controller_creates_independent_phase1_session_over_http(kitchen_root, tmp_path):
    from steward.world.chat import ChatConfig

    robot_home, rsi_home = tmp_path / "robot", tmp_path / "rsi"
    for home, profile in [(robot_home, "ego"), (rsi_home, "rsi")]:
        package = home / "profiles" / profile / "package.json"
        package.parent.mkdir(parents=True)
        package.write_text("{}")
    config = ChatConfig(dsh=tmp_path, cwd=tmp_path, env_file=tmp_path / ".env",
                        robot_home=robot_home, rsi_home=rsi_home)
    host = StewardHost(kitchen_root, scenario="phase0-kitchen", phase="phase0", chat=config,
                       run_dir=tmp_path / "run").start()
    retired = []
    host.before_episode_reset = lambda: retired.append(host.chat.controller)
    host.on_episode_loaded = lambda: None

    def select(controller):
        return _pump_while(host, lambda: call("POST", host.wca.url + "/wca/episode",
                           {"action": "load", "scenario": "phase0-kitchen", "controller": controller}))

    try:
        robot = host.chat.agents["robot"]
        robot.session_id = "robot-old-session"
        assert "error" not in select("rsi")
        assert (host.phase, robot.profile, robot.home, robot.session_id) == ("phase1-sam", "rsi", rsi_home, None)
        assert host.sim.perception.mode == "rgbd"
        assert not host.sim.perception.masks
        assert {entry["level"] for entry in host.phase_state()["levels"]} == {"phase1", "phase1-sam"}
        assert "RSI" in robot.brief
        with pytest.raises(HttpError) as mismatch:
            call("POST", host.wca.url + "/console/chat", {"agent": "robot", "controller": "robot-1", "message": "go"})
        assert mismatch.value.status == 409
        assert call("POST", host.wca.url + "/wca/phase", {"level": "phase1"})["level"] == "phase1"
        assert host.sim.perception.masks
        with pytest.raises(HttpError) as conflict:
            call("POST", host.wca.url + "/wca/phase", {"level": "phase0"})
        assert conflict.value.status == 409
        assert select("unknown")["error"].status == 400
        assert host.phase == "phase1"
        robot.session_id = "rsi-old-session"
        assert "error" not in select("robot-1")
        assert (host.phase, robot.profile, robot.home, robot.session_id) == ("phase0", "ego", robot_home, None)
        assert retired == ["robot-1", "rsi"]
    finally:
        host.stop()


def test_console_verdict_belongs_to_the_request_and_original_episode(tmp_path):
    host = StewardHost(tmp_path, scenario="test-size-select", seed=17).start()
    try:
        task = host.scenario["task"].strip()
        instruction = task + " 场景建模时的"
        verdict = host._scenario_verdict(instruction)
        row = verdict()
        assert row["task"] == instruction and row["scenarioTask"] == task
        assert row["initialGoal"] == row["goal"]
        assert (row["seed"], row["sample"], row["status"]) == (17, "turn_end", "incomplete")
        assert [c["id"] for c in row["goal"]["checks"] if c["role"] == "outcome"] == ["medium-on-plate"]
        assert host._scenario_verdict(task)()["scenarioTask"] == task
        changed_request = host._scenario_verdict("Open the hand")
        host.sim.edit_move("w:small", {"on": "w:table", "offset": [0.35, -0.23]})
        row = changed_request()
        assert row["task"] == "Open the hand" and row["scenarioTask"] == task
        assert not row["initialGoal"]["failed"] and row["goal"]["failed"]
        host.sim.reset()
        assert verdict() is None and changed_request() is None
    finally:
        host.stop()
