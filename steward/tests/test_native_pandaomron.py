import time

import mujoco
import numpy as np
import pytest

from steward.authoring.imported_kitchens import PANDAOMRON, SCENARIOS
from steward.cli import _start_ego
from steward.ego.pandaomron import PandaOmronEgoRuntime
from steward.net import HttpError, call
from steward.world.pandaomron_observation import policy_state
from steward.world.server import StewardHost


def test_installed_kitchens_use_native_pandaomron(tmp_path):
    host = StewardHost(tmp_path)
    rid = "w:robot-1"
    try:
        catalog = {row["name"]: row for row in host.authoring.scenario_catalog()}
        for name in SCENARIOS:
            assert catalog[name]["fixedBody"] == PANDAOMRON
            host.load_episode(name)
            assert host.embodiments[rid]["id"] == PANDAOMRON
            robot = host.robot_servers[rid].url
            assert call("GET", f"{robot}/identity")["nativePandaOmron"] is True
            with pytest.raises(HttpError, match="step_pandaomron"):
                call("POST", f"{robot}/command", {"gripper": "open"})
            with pytest.raises(HttpError) as no_policy_port:
                call("POST", f"{robot}/pandaomron/frame", {})
            assert no_policy_port.value.status == 404
            assert host.sim.freeze_idle
            assert len(host.sim.robot_cameras(rid)) == 3
            assert host.sim.goal_progress() is not None
            assert host.sim.world_state()["version"] == 0

        host.set_body("steward-bot")
        with pytest.raises(HttpError, match="PandaOmron"):
            host.load_episode("robocasa365-open-cabinet")
        assert host.scenario["name"] == list(SCENARIOS)[-1]
    finally:
        host.stop()


def test_native_s0_steps_the_simulation_with_one_action(tmp_path):
    host = StewardHost(tmp_path, scenario="robocasa365-store-leftovers-in-bowl", phase="phase0")
    try:
        sim = host.sim
        initial = policy_state(sim.data)
        ticket = (sim.episode, sim.step_count, sim.time)
        with pytest.raises(ValueError, match="12 finite"):
            sim.step_pandaomron([0.0] * 11)
        with pytest.raises(ValueError, match="12 finite"):
            sim.step_pandaomron([float("nan")] + [0.0] * 11)
        with pytest.raises(ValueError, match="step_pandaomron"):
            sim.command("w:robot-1", {"gripper": "open"})
        assert (sim.episode, sim.step_count, sim.time) == ticket
        assert policy_state(sim.data) == initial

        action = np.zeros(12)
        action[7] = 0.5
        action[11] = 1
        observed = sim.step_pandaomron(action)
        assert len(observed) == 14
        mujoco.mj_forward(sim.model, sim.data)
        assert observed == policy_state(sim.data)
        assert sim.episode == ticket[0]
        assert sim.time == pytest.approx(ticket[2] + 0.05)
        assert sim.step_count == ticket[1] + round(0.05 / sim.timestep)
        assert observed[8] > initial[8] + 0.001

        sim.paused = True
        with pytest.raises(RuntimeError, match="resumed"):
            sim.step_pandaomron(action)
        sim.reset()
        assert sim.episode != ticket[0]
        assert sim.step_count == 0
        assert policy_state(sim.data) == initial
    finally:
        host.stop()


def test_native_s0_preserves_generic_ego_observation(tmp_path):
    rid = "w:robot-1"
    host = StewardHost(tmp_path, scenario="robocasa365-store-leftovers-in-bowl", phase="phase0").start()
    runtime = api = None
    try:
        robot = host.robot_servers[rid].url
        runtime, api = _start_ego(robot, 0, tmp_path / "ego", body=PANDAOMRON)
        assert isinstance(runtime, PandaOmronEgoRuntime)
        host.attach_ego_api(rid, api.url)
        assert call("GET", f"{api.url}/ego/identity")["skills"] == ["navigate"]
        for path in ("/ego/explore", "/clock/sleep"):
            with pytest.raises(HttpError) as failure:
                call("POST", api.url + path, {})
            assert failure.value.status == 404
        for method, path in (("GET", "/pandaomron/state"), ("GET", "/pandaomron/navigation"),
                             ("POST", "/pandaomron/frame"), ("POST", "/pandaomron/control")):
            with pytest.raises(HttpError) as failure:
                call(method, robot + path)
            assert failure.value.status == 404
        with pytest.raises(HttpError) as failure:
            call("POST", f"{api.url}/ego/predict", {"skill": "pick"})
        assert failure.value.status == 409

        deadline = time.monotonic() + 5
        while rid not in host.observer.latest_ego and time.monotonic() < deadline:
            time.sleep(0.05)
        state = call("GET", f"{host.wca.url}/console/state")
        assert state["robots"][rid]["ego"], (runtime.last_error, host.observer.latest.get(rid))
        assert state["robots"][rid]["ego"]["objects"]
        assert call("GET", f"{api.url}/ego/query")["objects"]
        scene = call("GET", f"{api.url}/ego/state")
        robot_body = next(entity["body"] for entity in scene["entities"] if entity["role"] == "robot")
        assert robot_body["joints"]
        objects = [entity for entity in scene["entities"] if entity["role"] in {"object", "environment"}]
        assert objects
        assert all(entity["category"]["unc"]["kind"] == "categorical" for entity in objects)
        assert all(len(entity["pose"]["unc"]["cov"]) == 36 for entity in objects)
        call("POST", f"{host.wca.url}/console/view",
             {"camera": state["view"], "width": 320, "height": 240, "fps": 10})
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            frame = call("GET", f"{host.wca.url}/console/frame?view=ego&robot=w%3Arobot-1")
            if frame.startswith(bytes.fromhex("ffd8")):
                break
            time.sleep(0.05)
        else:
            pytest.fail(runtime.view.status())
        start = call("GET", f"{robot}/sensors/proprioception")
        odom = start["odometry"]
        goal = {"x": odom["x"] - 0.45, "y": odom["y"], "yaw": odom["yaw"] + 0.20}
        receipt = call("POST", f"{api.url}/ego/predict", {"skill": "navigate", "params": goal})
        assert receipt["feasible"], receipt["issues"]
        call("POST", f"{api.url}/ego/control", {"action": "acquire", "owner": "navigation-test"})
        with pytest.raises(HttpError, match="controlled by"):
            call("POST", f"{api.url}/skill/run", {"receipt": receipt["id"]})
        job = call("POST", f"{api.url}/skill/run", {"receipt": receipt["id"], "owner": "navigation-test"})
        result = call("POST", f"{api.url}/skill/wait", {"job": job["id"], "timeoutS": 15}, timeout=20)
        assert result["state"] == "succeeded", result
        assert call("GET", f"{api.url}/ego/summary")["currentSkill"] == result
        retrieved = call("GET", f"{api.url}/ego/receipt?id={receipt['id']}")
        assert retrieved["used"]
        end = call("GET", f"{robot}/sensors/proprioception")["odometry"]
        assert end["x"] == pytest.approx(goal["x"], abs=0.03)
        assert end["y"] == pytest.approx(goal["y"], abs=0.03)
        assert end["yaw"] == pytest.approx(goal["yaw"], abs=0.04)
        assert host.sim._pandaomron_drive.gripper.tolist() == [0.0, 0.0]
        since = host.sim.time
        with pytest.raises(HttpError, match="stale") as stale:
            call("POST", f"{robot}/command",
                 {"base": [goal["x"], goal["y"], goal["yaw"]], "episode": start["episode"], "stamp": start["stamp"]})
        assert stale.value.status == 409
        assert host.sim.time == since
    finally:
        if api is not None:
            api.stop()
        if runtime is not None:
            runtime.stop()
        host.stop()
