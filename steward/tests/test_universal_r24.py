"""The CI driver and the native DSH profile share one Universal robot API."""

from pathlib import Path

import pytest

from steward.cli import _start_ego
from steward.ego import lite_execution_policy as policy
from steward.ego.lite_execution import Gap, track
from steward.net import HttpError, call


@pytest.mark.parametrize("legacy", ["direct_macro", "universal_lite", "universal_plus", "typo"])
def test_unknown_engine_is_rejected_before_contacting_the_port(monkeypatch, tmp_path, legacy):
    monkeypatch.setenv("STEWARD_EGO_ENGINE", legacy)
    with pytest.raises(ValueError, match="universal, stock or bridge"):
        _start_ego("unused", 0, tmp_path)


def test_ordinary_robots_and_x5_default_to_universal(monkeypatch):
    from steward.cli import _ego_engine

    monkeypatch.delenv("STEWARD_EGO_ENGINE", raising=False)
    assert _ego_engine("robodojo-arx-x5") == "universal"
    assert _ego_engine("steward-bot") == "universal"
    for name in ("universal", "stock", "bridge"):
        monkeypatch.setenv("STEWARD_EGO_ENGINE", name)
        assert _ego_engine("robodojo-arx-x5") == _ego_engine("steward-bot") == name


def test_public_budget_never_exposes_other_fields(tmp_path):
    from steward.cli import _public_budget

    snapshot = tmp_path / "public-budget.json"
    assert _public_budget(snapshot) == {}
    snapshot.write_text('{"physicsSteps":8,"horizonSteps":10,"remainingSeconds":3,"success":true}')
    assert _public_budget(snapshot) == {"physicsSteps": 8, "horizonSteps": 10, "remainingSeconds": 3}
    snapshot.write_text('{"physicsSteps":true,"horizonSteps":10,"remainingSeconds":3}')
    assert _public_budget(snapshot) == {}


def test_r24_feedback_and_two_independent_interrupts():
    assert not policy.report(20, 0, False, False)
    assert policy.report(21, 0, False, False)
    assert not policy.report(50, 0, True, False)
    assert policy.report(51, 0, True, False)

    def gap(mm, degrees=0, base=False):
        return Gap((mm, 0, 0), degrees, base, False)

    # A 9 cm miss at the approach waypoint must cancel the later close and lift.
    with pytest.raises(InterruptedError, match="Waypoint not reached"):
        track(gap(90), None, remaining=0, final=False)
    track(gap(80), None, 0, False)
    track(gap(90), None, 0, True)
    track(gap(90, base=True), None, 0, False)
    track(gap(90, 40), None, 1, False)
    track(gap(90, 40), gap(81, 30), 1, False)
    track(gap(90, 40), gap(80, 31), 1, False)
    track(gap(80, 40), gap(70, 20), 1, False)
    track(gap(90, 30), gap(80, 20), 1, False)
    track(gap(90, 40, True), gap(80, 30, True), 1, False)
    with pytest.raises(InterruptedError, match="Tracking interrupted"):
        track(gap(90, 40), gap(80, 30), 1, False)


def test_universal_http_acquire_plugins_and_release(tmp_path, monkeypatch):
    from steward.ego import perception_python, plus_bench_hooks
    from test_universal_runtime import _MockRobotPort, _MockSam3Server, _make_test_segmenter

    monkeypatch.delenv("STEWARD_EGO_ENGINE", raising=False)
    monkeypatch.setenv("STEWARD_GRASPNET_MODE", "geometric")
    monkeypatch.setenv("STEWARD_EGO_INSTRUCTION", "pick up the bowl")
    monkeypatch.setenv("STEWARD_WORLD_ICL", "shadow")
    monkeypatch.setenv("STEWARD_WORLD_ICL_ACTIVATION", "always")
    phases = []

    class Worker:
        def __init__(self, source, image):
            self.hooks = list(plus_bench_hooks.NAMES) if source == "complete" else ["on_plan"]

        def call(self, meta, pixels):
            phases.append(meta["phase"])
            return {}

        def close(self):
            pass

    def cell(source, frames: Path, case: Path):
        assert (frames / "f0.npz").is_file()
        assert (frames / "cam_agentview.npz").is_file()
        case.mkdir(parents=True)
        return {}

    monkeypatch.setattr(perception_python, "run_code", cell)
    monkeypatch.setattr(plus_bench_hooks, "resolve_image", lambda: ("test", "python"))
    monkeypatch.setattr(plus_bench_hooks, "PluginProcess", Worker)
    port = _MockRobotPort("libero-mounted-panda", [
        ("agentview", 128, 128, 45.0), ("robot0_eye_in_hand", 128, 128, 75.0),
    ], [], serve_cameras_routes=False)
    sam = _MockSam3Server(port.current_masks_for_rgb)
    url = port.start()
    try:
        segmenter = _make_test_segmenter(sam.start(), extra_vocab={"cup": "cup"})
        runtime, api = _start_ego(url, 0, tmp_path, body=port.body, segmenter=segmenter)
        try:
            assert runtime._task_instruction == "pick up the bowl"
            port.joints.update(dict.fromkeys(runtime.robot._fk_joints, 0.0))
            port.target_joints.update(port.joints)

            def post(route, **body):
                return call("POST", api.url + route, body)

            assert call("GET", api.url + "/ego/world_icl")["mode"] == "shadow"
            assert isinstance(call("GET", api.url + "/ego/world_icl/guidance"), dict)
            caps = post("/ego/control", action="acquire", owner="operator")
            assert caps["owner"] == "operator" and caps["engine"] == "universal"
            assert caps["perceptionPython"] and caps["runtimePlugins"] and caps["requirePlugin"]
            assert caps["explicitWaypoints"]
            from steward.ego.identity import EgoIdentity, EgoTarget
            from steward.world.chat import HarnessChat, robot_brief

            identity = EgoIdentity.read(api.url)
            assert identity.universal
            assert "ego_plugin_install" in robot_brief(identity)
            chat = HarnessChat.__new__(HarnessChat)
            chat._robot_target = EgoTarget(api.url, identity)
            patch = chat._robot_patch()
            assert identity.path_prefix in patch and "timeoutMs: 220000" in patch
            assert "mode: native" in patch and "tool-bash" in patch
            assert caps["contactSkills"] is True
            assert {"pick", "move_arms", "push", "push_to", "shake"} <= set(
                call("GET", api.url + "/ego/body")["skills"])
            assert "motionAPI" in call("GET", api.url + "/ego/summary")
            with pytest.raises(HttpError, match="sam=true"):
                post("/ego/predict", skill="pick", params={})
            assert post("/ego/perception/python", source="result = {}", sam=True)["ok"]
            with pytest.raises(HttpError, match="all three callbacks"):
                post("/ego/predict", skill="move_arms", params={})
            with pytest.raises(HttpError, match="all three callbacks"):
                post("/ego/predict", skill="push", params={"target": "e:1", "direction_xy": [1, 0]})
            plugin = "/ego/estimator/plugin"
            with pytest.raises(HttpError, match="all three functions"):
                post(plugin, action="install", name="guard", source="partial")
            assert post(plugin, action="install", name="guard", source="complete")["active"]
            assert set(phases) == set(plus_bench_hooks.NAMES)
            receipt = post("/ego/predict", skill="move_arms", params={"waypoints": [{"gripper": "open"}]})
            assert receipt["feasible"], receipt
            with pytest.raises(HttpError, match="control"):
                post("/skill/run", receipt=receipt["id"], owner="other")
            assert not post(plugin, action="remove", name="guard")["active"]
            with pytest.raises(HttpError, match="all three callbacks"):
                post("/skill/run", receipt=receipt["id"], owner="operator")
            assert post("/ego/control", action="release", owner="operator")["owner"] is None
            inputs = call("GET", api.url + "/ego/inputs")["inputs"]
            assert not {plugin, "/ego/perception/python"}.intersection(row["path"] for row in inputs)
        finally:
            api.stop()
            runtime.stop()
    finally:
        sam.stop()
        port.stop()
