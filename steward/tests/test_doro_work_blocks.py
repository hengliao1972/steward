"""Ordered Doro controls through the bound Ego routes, real inverse kinematics and MuJoCo servos."""

import math
from threading import Event
from uuid import uuid4

import pytest

from steward.assets.generators import cup
from steward.ego import server
from steward.ego.bodies import prepare_body
from steward.ego.runtime import EgoRuntime
from steward.net import HttpError
from steward.world.sim import WorldSim
from test_agilex import imported_profile  # noqa: F401 - the imported USD arm fixture


def rig(monkeypatch, body, objects=()):
    setup = prepare_body(body)
    model = setup.model
    rid = model["id"]
    sim = WorldSim({"mode": "world", "entities": [model, *objects]})
    commands = []

    class Link:
        def sensors(self):
            return sim.sensors(rid)

        def proprioception(self):
            return sim.proprioception(rid)

        def command(self, cmd):
            commands.append(cmd)
            return sim.command(rid, cmd)

        def wait_until(self, t, hold, **options):
            if t is not None and t > sim.time:
                sim.step_seconds(t - sim.time)
            return sim.time

        def release(self, hold):
            pass

        def arm(self, hold):
            pass

    rt = EgoRuntime(Link(), model, config=setup.config, arm=setup.arm)
    monkeypatch.setattr(server, "JsonServer", lambda routes, **kwargs: routes)
    identity = {"robotId": rid, "embodiment": body}
    if body in ("cobot-magic", "agilex-usd"):
        identity["gripperApertures"] = sim.gripper_apertures(rid)
    if body in ("simplerenv-google-robot", "robocasa-panda-omron"):
        identity["tcpControl"] = "planar_absolute" if body.startswith("robocasa") else "planar_delta"
    routes = server.ego_api(rt, robot_identity=identity, body_controls=True)
    guide = routes["GET", "/ego/body"]({}, {})
    prefix = "/instance/" + guide["instance"]

    def post(path, **data):
        return routes["POST", prefix + path]({}, data)

    def run(actions, **extra):
        result = post("/body/execute", actions=actions, requestId=str(uuid4()), **extra)
        return post("/skill/wait", job=result["id"], timeoutS=10)

    return sim, rt, guide, post, run, commands


def test_cobot_moves_right_tcp_with_an_open_hand(monkeypatch):
    cup_height = 0.10
    target_cup = cup(height=cup_height).to_dict()
    target_cup["id"] = "w:cup"
    target_cup["body"]["root"]["value"] = "fixed"
    target_cup["pose"]["value"]["p"] = [0.560, -0.305, 1.08]
    sim, rt, guide, post, run, commands = rig(monkeypatch, "cobot-magic", [target_cup])
    try:
        assert {"move_tcp", "set_lift", "set_aperture", "gripper"} <= guide["controls"].keys()
        before = rt.body_controls.feedback()
        tcp = before["tcpInBase"]["R"]
        x, y, z = target_cup["pose"]["value"]["p"]
        target = [x, y, z + cup_height + 0.06]
        actions = [{"action": "set_aperture", "arm": "R", "metres": 0.06},
                   {"action": "move_tcp", "arm": "R", "frame": "base", "position": target,
                    "orientation": tcp["q"]}]
        preview = post("/body/preview", actions=actions)
        assert preview["feasible"], preview
        assert not commands
        result = run(actions)
        assert result["state"] == "succeeded", result
        assert "receipt" not in result
        assert result["postcondition"]["completed"] == 2
        after = result["postcondition"]["bodyFeedback"]
        sample = result["postcondition"]["handSamples"][0]
        assert sample["actionIndex"] == 1 and sample["stamp"] <= after["stamp"]
        assert sample["grippers"]["R_link6"]["state"] == "open"
        assert after == rt.body_controls.feedback()
        assert after["tcpInBase"]["R"]["p"] == pytest.approx(target, abs=0.012)
        assert after["grippers"]["R_link6"]["openingM"] == pytest.approx(0.06, abs=0.002)
        assert sim.grasp_point(rt.estimator.robot_model["id"], "R_link6")["p"] == pytest.approx(target, abs=0.012)
        assert after["joints"]["R_joint7"] - after["joints"]["R_joint8"] == pytest.approx(0.06, abs=0.004)
        assert after["grippers"]["R_link6"]["state"] == "open"
        assert all(not any(k.startswith("L_") for k in cmd.get("joints", {})) for cmd in commands)
    finally:
        sim.stop()


def test_empty_grasp_stops_before_the_planned_transport(monkeypatch):
    sim, _, _, _, run, _ = rig(monkeypatch, "steward-bot")
    try:
        result = run([{"action": "gripper", "mode": "close", "expect": "holding"},
                      {"action": "extend", "metres": 0.4}])
        assert result["state"] == "failed"
        post = result["postcondition"]
        assert post["actionIndex"] == post["completed"] == 1
        assert post["handSamples"][0]["grippers"]["gripper"]["holding"] is False
        assert post["bodyFeedback"]["joints"]["reach"] < 0.2
    finally:
        sim.stop()


def test_fine_slides_correct_encoder_error_before_holding(monkeypatch):
    sim, _, guide, post, run, commands = rig(monkeypatch, "steward-bot")
    try:
        tolerance = .0006
        lift = {"action": "set_lift", "metres": .72, "toleranceM": tolerance, "holdS": .4}
        reach = {"action": "extend", "metres": .28, "toleranceM": tolerance}
        for invalid in ({"toleranceM": 0}, {"toleranceM": .1}, {"holdS": -1}):
            with pytest.raises(HttpError, match="Action 1"):
                run([lift | invalid])
        assert guide["controls"]["set_lift"]["toleranceM"]["maximum"] >= tolerance
        assert post("/body/preview", actions=[reach, lift])["feasible"] and not commands
        result = run([reach, lift])
        assert result["state"] == "succeeded", result
        feedback = result["postcondition"]["bodyFeedback"]
        assert feedback["joints"]["reach"] == pytest.approx(.28, abs=tolerance)
        assert feedback["joints"]["lift"] == pytest.approx(.72, abs=tolerance)
        assert feedback["stamp"] >= result["started"] + .4
    finally:
        sim.stop()


def test_steward_rejects_invalid_tail_before_motion_and_deduplicates(monkeypatch):
    sim, rt, guide, post, run, commands = rig(monkeypatch, "steward-bot")
    try:
        assert set(guide["controls"]) == {"gripper", "set_lift", "navigate", "turn_wrist", "extend"}
        first = {"action": "extend", "metres": 0.25}
        for tail in [{"action": "pick", "target": "cup"}, {"action": "set_lift", "metres": 50},
                     {"action": "gripper", "mode": "open", "arm": "R"}]:
            with pytest.raises(HttpError, match="Action 2"):
                run([first, tail])
        assert not commands
        key = str(uuid4())
        job = post("/body/execute", actions=[first], requestId=key)
        result = post("/skill/wait", job=job["id"], timeoutS=10)
        assert result["state"] == "succeeded", result
        feedback = rt.body_controls.feedback()
        assert feedback["joints"]["reach"] == pytest.approx(.25, abs=.01)
        assert guide["feedbackSignals"]["surfaceContact"] == "unavailable"
        assert "head_camera" in guide["feedbackSignals"]["cameraFrames"]
        assert feedback["tcpSource"] == "encoder-fk"
        assert feedback["tcpInBase"]["p"] == pytest.approx(sim.grasp_point(guide["robotId"])["p"], abs=.003)
        assert post("/body/preview", actions=[first])["predictedTcpInBase"]["p"] == pytest.approx(feedback["tcpInBase"]["p"], abs=.01)
        assert post("/body/execute", actions=[first], requestId=key)["id"] == job["id"]
        assert len(commands) == 1
        key = str(uuid4())
        post("/body/cancel", requestId=key)
        with pytest.raises(HttpError, match="cancelled"):
            post("/body/execute", actions=[first], requestId=key)
    finally:
        sim.stop()


def test_failed_ik_reports_completed_prefix_and_skips_remaining_controls(monkeypatch):
    sim, _, _, _, run, commands = rig(monkeypatch, "cobot-magic")
    try:
        action = {"action": "gripper", "arm": "R", "mode": "open"}
        result = run([action, {"action": "move_tcp", "arm": "R", "frame": "base",
                               "position": [5, 3, 2], "orientation": [1, 0, 0, 0]},
                      {"action": "gripper", "arm": "L", "mode": "close"}])
        assert result["state"] == "failed"
        assert result["postcondition"]["completed"] == 1
        assert result["postcondition"]["actionIndex"] == 2
        assert not any("L_link6" in cmd.get("gripper", {}) for cmd in commands)
    finally:
        sim.stop()


@pytest.mark.parametrize(("body", "action"), [
    ("robocasa-panda-omron", "move_tcp"), ("simplerenv-google-robot", "move_tcp_delta"),
])
def test_generated_twin_moves_its_tcp_in_the_advertised_frame(monkeypatch, body, action):
    sim, rt, guide, post, run, commands = rig(monkeypatch, body)
    try:
        assert action in guide["controls"]
        assert ("navigate" in guide["controls"]) == (body == "robocasa-panda-omron")
        initial = rt.body_controls.feedback()["tcpInBase"]
        target = [initial["p"][0], initial["p"][1], initial["p"][2] + 0.04]
        step = {"action": action, "frame": "base"}
        if action == "move_tcp":
            step.update(position=target, orientation=initial["q"])
        else:
            step.update(translation=[0, 0, .04], rotation=[0, 0, 0])
        preview = post("/body/preview", actions=[step])
        assert preview["feasible"] and not commands, preview
        result = run([step])
        assert result["state"] == "succeeded", result
        assert rt.body_controls.feedback()["tcpInBase"]["p"] == pytest.approx(target, abs=.012)
    finally:
        sim.stop()


def test_navigation_preview_is_nonmoving_and_checks_the_next_target(monkeypatch):
    sim, rt, _, post, run, commands = rig(monkeypatch, "steward-bot")
    try:
        actions = [{"action": "navigate", "x": .15, "y": 0}, {"action": "navigate", "x": .30, "y": 0, "yaw": .35}]
        assert post("/body/preview", actions=actions)["feasible"]
        assert not commands
        assert post("/body/preview", actions=[*actions, {"action": "navigate", "x": 1000, "y": 0}])["actionIndex"] == 3
        result = run(actions)
        assert result["state"] == "succeeded", result
        odometry = rt.link.sensors()["odometry"]
        assert odometry["x"] == pytest.approx(.30, abs=.06)
        assert odometry["yaw"] == pytest.approx(.35, abs=.08)
    finally:
        sim.stop()


def test_cancel_during_move_holds_the_encoder_position_before_the_next_action(monkeypatch):
    sim, rt, _, post, _, commands = rig(monkeypatch, "steward-bot")
    command_sent, resume = Event(), Event()
    command = rt.link.command

    def pause_after_send(cmd):
        result = command(cmd)
        if "joints" in cmd and not command_sent.is_set():
            command_sent.set()
            assert resume.wait(5)
        return result

    monkeypatch.setattr(rt.link, "command", pause_after_send)
    try:
        key = str(uuid4())
        job = post("/body/execute", actions=[{"action": "extend", "metres": 0.25},
                                             {"action": "gripper", "mode": "close"}], requestId=key)
        assert command_sent.wait(5)
        assert post("/body/cancel", requestId=key)["stopped"] == job["id"]
        resume.set()
        result = post("/skill/wait", job=job["id"], timeoutS=10)
        assert result["state"] == "stopped"
        assert result["postcondition"]["completed"] == 0
        assert len(commands) == 2
        assert commands[-1] == {"joints": {"reach": result["postcondition"]["bodyFeedback"]["joints"]["reach"]}}
    finally:
        resume.set()
        sim.stop()


def test_agilex_uses_its_usd_lift_limits_and_its_own_hand_modes(monkeypatch, imported_profile):
    monkeypatch.setenv("STEWARD_AGILEX_USD_CONFIG", str(imported_profile))
    sim, _, guide, _, run, commands = rig(monkeypatch, "agilex-usd")
    try:
        assert set(guide["controls"]) == {"navigate", "set_lift", "move_tcp", "gripper"}
        assert guide["controls"]["set_lift"]["metres"]["minimum"] == pytest.approx(-.6)
        assert guide["controls"]["move_tcp"]["arm"]["enum"] == ["L", "R"]
        result = run([{"action": "gripper", "arm": "L", "mode": "open"}])
        assert result["state"] == "succeeded", result
        assert commands == [{"gripper": {"L_link6": "open"}}]
        assert set(result["postcondition"]["bodyFeedback"]["tcpInBase"]) == {"L", "R"}
    finally:
        sim.stop()


def test_shaft_yaw_uses_a_live_measurement_and_stops_before_an_unsafe_close(monkeypatch):
    monkeypatch.setattr(EgoRuntime, "shaft_alignment", True, raising=False)
    sim, rt, guide, post, run, commands = rig(monkeypatch, "steward-bot")
    samples = []

    def shaft():
        samples.append(sim.time)
        return {"stamp": sim.time, "towardWideInBase": [-.25, .95, .18]}

    monkeypatch.setattr(rt, "shaft_at_pinch", shaft, raising=False)
    try:
        assert "alignShaft" in guide["controls"]["turn_wrist"]
        yaw = {"action": "turn_wrist", "axis": "wrist_yaw", "radians": .79, "alignShaft": "wideLeft"}
        close = {"action": "gripper", "mode": "close"}
        with pytest.raises(ValueError, match="requires wrist_yaw"):
            rt.body_controls.validate([dict(yaw, axis="wrist_roll")])
        assert "shaftAlignment" in post("/body/preview", actions=[yaw, close])
        assert not samples and not commands
        result = run([{"action": "gripper", "mode": "open"}, yaw])
        assert result["state"] == "succeeded", result
        record, = result["postcondition"]["shaftAlignments"]
        assert record["stamp"] == samples[0]
        assert record["actionIndex"] == 2 and record["nominalRad"] == .79
        assert record["targetRad"] == pytest.approx(math.atan2(.25, .95))
        assert commands[-1] == {"joints": {"wrist_yaw": record["targetRad"]}}
        count = len(commands)
        result = run([dict(yaw, alignShaft="wideRight"), close])
        assert result["state"] == "failed"
        assert "different approach" in result["message"]
        assert len(commands) == count
        assert run([close])["state"] == "succeeded"
        result = run([yaw])
        assert result["state"] == "failed" and "level" in result["message"]
        assert len(samples) == 2
    finally:
        sim.stop()


def test_missing_hand_sample_reports_completed_close_before_the_next_motion(monkeypatch):
    sim, rt, _, _, run, commands = rig(monkeypatch, "steward-bot")
    read = rt.link.proprioception
    def unavailable_after_close():
        if {"gripper": "close"} in commands:
            raise HttpError(503, "hand link unavailable")
        return read()
    monkeypatch.setattr(rt.link, "proprioception", unavailable_after_close)
    try:
        result = run([{"action": "gripper", "mode": "close"}, {"action": "extend", "metres": .25}])
        assert result["state"] == "failed"
        assert commands == [{"gripper": "close"}]
        assert result["postcondition"]["completed"] == 1
        sample, = result["postcondition"]["handSamples"]
        assert sample == {"actionIndex": 1, "feedbackError": "hand link unavailable"}
    finally:
        sim.stop()


def test_pose_control_exposes_checked_docking_and_paced_joint_motion_in_v9(monkeypatch):
    monkeypatch.setenv("DORO_VERSION", "v9")
    sim, runtime, guide, post, run, commands = rig(monkeypatch, "cobot-magic")
    try:
        assert guide["controls"]["navigate"]["alignment"]["enum"] == ["fine"]
        tcp = runtime.body_controls.feedback()["tcpInBase"]["R"]
        target = [.81, tcp["p"][1], .91]
        move = {"action": "move_tcp", "arm": "R", "frame": "base", "position": target,
                "orientation": [0, 1, 0, 0], "durationS": .7, "holdS": .1}
        with pytest.raises(ValueError, match="durationS"):
            runtime.body_controls.validate([move | {"durationS": 0}])
        actions = [{"action": "navigate", "x": .05, "y": .08, "yaw": 0, "alignment": "fine"}, move]
        assert post("/body/preview", actions=actions)["feasible"]
        assert not commands
        assert run(actions)["state"] == "succeeded"
        assert runtime.body_controls.feedback()["tcpInBase"]["R"]["p"] == pytest.approx(target, abs=.012)
        samples = [sample["joints"]["R_joint2"] for sample in commands if "R_joint2" in sample.get("joints", {})]
        assert len(set(samples)) > 2
    finally:
        sim.stop()
