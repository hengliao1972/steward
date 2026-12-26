"""RSI camera snapshots and robot-specific TCP commands."""

import pytest

from steward.ego.bodies import prepare_body
from steward.ego.rsi_runtime import RSIEgoRuntime
from steward.ego.runtime import RobotLink
from steward.ego.server import ego_api
from steward.ego.skills import Job
from steward.net import call
from steward.world.sim import PerceptionConfig, WorldSim


def _runtime():
    body = prepare_body("steward-bot")
    return RSIEgoRuntime(RobotLink("http://unused.invalid"), body.model, body.config, arm=body.arm)


def test_rsi_exposes_only_the_bound_robot_tcp_mode():
    apis = []
    try:
        for i, mode in enumerate(("planar_absolute", "planar_delta")):
            identity = {"robotId": f"w:robot-{i}", "embodiment": "steward-bot", "tcpControl": mode}
            apis.append(ego_api(_runtime(), robot_identity=identity, body_controls=True).start())
        for i, (api, command) in enumerate(zip(apis, ("move_tcp", "move_tcp_delta"), strict=True)):
            body = call("GET", api.url + "/ego/body")
            assert body["robotId"] == f"w:robot-{i}"
            assert set(body["controls"]) & {"move_tcp", "move_tcp_delta"} == {command}
            assert {"navigate", "gripper", "extend", "set_lift"} <= set(body["controls"])
    finally:
        for api in apis:
            api.stop()


def test_rsi_preserves_a_snapshot_between_actions_and_rejects_overtaken_frames(kitchen_scene, monkeypatch):
    monkeypatch.delenv("STEWARD_SEGMENTER_URL", raising=False)
    sim = WorldSim(kitchen_scene, perception=PerceptionConfig(mode="rgbd", masks=True))
    try:
        rt = _runtime()
        robot = "w:robot-1"
        monkeypatch.setattr(rt.link, "sensors", lambda: sim.sensors(robot))
        frames = {}

        def capture(camera):
            frames[camera] = sim.rgbd_snapshot(robot, camera)
            return frames[camera]

        monkeypatch.setattr(rt.link, "rgbd_snapshot", capture)
        sim.step_seconds(0.1)
        first = sim.sensors(robot)
        rt._poll_once()
        assert set(frames) == {"head_camera", "wide_camera"}
        assert rt.observe()["t"] == first["stamp"]
        sim.step_seconds(0.1)
        rt._poll_once()
        assert rt.estimator.stamp > first["stamp"]
        assert rt.observe()["t"] == first["stamp"]

        monkeypatch.setattr(rt.link, "rgbd_snapshot", frames.__getitem__)
        with pytest.raises(RuntimeError, match="older than the current Ego state"):
            rt._capture(first)
        assert rt._snapshot is None and rt._latest_frame is None
        monkeypatch.setattr(rt.link, "rgbd_snapshot", capture)
        monkeypatch.setattr(rt.link, "renew", lambda hold: None)
        job = Job("block", "work_block", "")
        rt.executor._publish_motion_result(job, "succeeded")
        assert job.state == "succeeded" and not job.log
        assert rt.observe()["t"] == sim.time
    finally:
        sim.stop()
