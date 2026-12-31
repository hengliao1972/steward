"""Console selectors use the CLI partition and never take arbitrary adapter arguments."""

import argparse
import io
import json
import subprocess
import sys
from unittest.mock import Mock

import pytest
from PIL import Image

from steward import benchmark
from steward.net import HttpError
from steward.world import benchmark_console
from steward.world.benchmark_console import BenchmarkConsole


@pytest.fixture
def panel(tmp_path, monkeypatch):
    monkeypatch.setenv("STEWARD_BENCH_ROOT", str(tmp_path))
    folder = tmp_path / "scenarios"
    folder.mkdir()
    spec = """
[scene.{name}]
body = "steward-bot"
python = '{python}'
params = {{task = "example"}}
port = ["{{python}}", "port.py"]
smoke = ["{{python}}", "check.py"]
"""
    (folder / "test.toml").write_text("version = 1\n" + "".join(
        spec.format(name=name, python=sys.executable) for name in ("sample", "reserved", "one", "two", "three")
    ).replace("[scene.reserved]", "[scene.reserved]\nport_only = true") + f"""
[scene.calvin]
body = "calvin-panda"
python = '{sys.executable}'
params = {{job = "default"}}
port = ["{{python}}", "port.py", "--job", "{{job}}"]
env = {{CALVIN_ENV_ROOT = "{{root}}/sources/calvin_env"}}
smoke = ["{{python}}", "check.py"]
""" + "".join(f"""
[scene.{name}]
body = "{name}-panda"
python = '{sys.executable}'
params = {{env = "PickCube", seed = "0"}}
port = ["{{python}}", "port.py", "--env", "{{env}}", "--seed", "{{seed}}"]
smoke = ["{{python}}", "check.py"]
""" for name in ("maniskill2", "maniskill3")))
    (folder / "steward-open.toml").write_text("version = 1\n" + spec.format(name="open-demo", python=sys.executable))
    (tmp_path / "config").mkdir()
    (tmp_path / "config/benchmark-splits.v1.json").write_text(json.dumps({
        "version": 1, "holdout": "reserved", "benchmarks": {
            "sample": {"train": [{"task": "a"}, {"task": "b"}], "validation": [{"task": "c"}],
                       "test": [{"task": "d"}]},
            "calvin": {"train": [{"job": "slide"}], "validation": [{"job": "lift"}], "test": [{"job": "rotate"}]},
            **{name: {"train": [{"env": "PickCube"}], "validation": [{"env": "PickCube", "seed": "7"}],
                      "test": [{"env": "StackCube"}]} for name in ("maniskill2", "maniskill3")},
            "reserved": {"train": [], "validation": [], "test": [{"task": "x"}]},
            "steward": {"train": [{"scenario": "one"}], "validation": [{"scenario": "two"}],
                        "test": [{"scenario": "three"}]},
        }}))
    return BenchmarkConsole(tmp_path)


def request(panel):
    return dict(benchmark="sample", split="train", index=1, mode="smoke", revision=panel.catalog()["revision"])


def test_console_preserves_ids_and_separates_open_worlds(panel):
    groups = panel.catalog()["groups"]
    assert list(groups["reserved"]["splits"]) == ["test"]
    assert groups["reserved"]["portOnly"]
    assert groups["sample"]["splits"]["train"][1] == {"index": 1, "name": "sample", "params": {"task": "b"}}
    worlds = groups["steward"]["splits"]
    assert worlds["validation"][0]["name"] == "two"
    assert worlds["open"] == [{"name": "open-demo", "params": {"task": "example"}}]


@pytest.mark.parametrize("bad", [
    {"benchmark": "reserved"}, {"index": -1}, {"index": True}, {"index": 2},
    {"benchmark": "steward"}, {"revision": "changed"}, {"mode": "serve"}, {"mode": "preview"}, {"root": "/tmp"},
    {"benchmark": "reserved", "split": "test", "index": 0, "mode": "agent"},
])
def test_console_rejects_invalid_or_stale_selections(panel, bad):
    with pytest.raises(HttpError):
        panel.start(request(panel) | bad)
    assert panel.status() == {"status": "idle"}


@pytest.mark.parametrize(("mode", "requested", "expected"), [
    ("agent", "auto", "auto"), ("agent", "t4", "t4"), ("smoke", "auto", "native"),
])
def test_console_passes_policy_instead_of_resolved_world_backend(panel, monkeypatch, mode, requested, expected):
    from steward.render_policy import configure

    catalog = panel.catalog() | {"requiresLinux": False}
    monkeypatch.setattr(panel, "catalog", lambda: catalog)
    monkeypatch.setenv("STEWARD_RENDER_REQUESTED", requested)
    monkeypatch.setenv("STEWARD_BENCH_RENDERER", "t4")
    monkeypatch.setattr(sys, "platform", "linux")

    def launch(args, **kwargs):
        selected = args[args.index("--renderer") + 1]
        assert selected == expected
        env = {"NPU_DEVICE": "2"}
        assert configure("libero", selected, env, panel.root) == ("native" if mode == "smoke" else "t4")
        assert ("STEWARD_RENDER_FALLBACK" in env) == (expected == "auto")
        raise OSError("stop before starting the simulator")

    monkeypatch.setattr(subprocess, "Popen", launch)
    with pytest.raises(HttpError, match="stop before starting"):
        panel.start(request(panel) | {"mode": mode})


def test_console_dispatches_once_and_reports_results(panel, monkeypatch):
    catalog = panel.catalog() | {"requiresLinux": False}
    monkeypatch.setattr(panel, "catalog", lambda: catalog)

    class Child:
        returncode = None

        def poll(self):
            return self.returncode

        def terminate(self):
            self.returncode = 130

        def wait(self, timeout=None):
            return self.returncode

    children = []

    def launch(args, **kwargs):
        assert args[1:3] == ["-m", "steward.cli"]
        assert args[5:] == ["up", "--scenario", "bench:sample", "--split", "train", "--index", "1",
                            "--bench-mode", "smoke", "--api-port", "0"]
        kwargs["stdout"].write(b'Benchmark run: results\n{"scenario":"bench:sample","status":"smoke_passed"}\n')
        children.append(Child())
        return children[-1]

    monkeypatch.setattr(subprocess, "Popen", launch)
    selection = request(panel)
    assert panel.start(selection)["status"] == "running"
    with pytest.raises(HttpError):
        panel.start(selection)
    assert len(children) == 1
    children[0].returncode = 0
    assert panel.status() == selection | {"status": "smoke_passed", "directory": "results"}
    panel.start(selection)
    assert panel.cancel(closing=True)["status"] == "stopped"
    assert children[-1].returncode == 130
    with pytest.raises(HttpError):
        panel.start(selection)


def test_calvin_preview_requires_host_support(panel, monkeypatch):
    monkeypatch.setattr(sys, "platform", "darwin")
    assert not panel.catalog()["groups"]["calvin"].get("preview")
    with pytest.raises(HttpError, match="不支持"):
        panel.start(request(panel) | dict(benchmark="calvin", index=0, mode="preview"))


@pytest.fixture
def calvin(panel, monkeypatch):
    monkeypatch.setattr(sys, "platform", "linux")
    panel._chat = object()
    proc = Mock()
    proc.poll.return_value = None
    proc.terminate.side_effect = lambda: setattr(proc.poll, "return_value", -15)
    launch = Mock(return_value=proc)
    monkeypatch.setattr(subprocess, "Popen", launch)
    monkeypatch.setattr(benchmark, "_connect", lambda *args: "http://127.0.0.1:1234")
    initial = dict(job="lift", cameras=["static", "gripper"], lang="lift the block", steps=0, success=False)
    monkeypatch.setattr(benchmark, "_score", lambda out: initial)
    selection = request(panel) | dict(benchmark="calvin", split="validation", index=0, mode="preview")
    return selection, launch, initial


def test_calvin_preview_uses_split_job_and_only_its_two_cameras(panel, calvin, monkeypatch):
    selection, launch, _ = calvin
    result = panel.start(selection)
    assert result["task"] == "lift" and result["steps"] == 0 and result["instruction"] == "lift the block"
    args, kwargs = launch.call_args
    assert args[0][:4] == [sys.executable, "port.py", "--job", "lift"]
    env = kwargs["env"]
    assert env["CALVIN_ENV_ROOT"] == f"{panel.root}/sources/calvin_env"
    assert (env["CV_CAMERAS"], env["CV_FRAME_DT"], env["CV_IMG"]) == ("static,gripper", "0", "512")
    assert env["STEWARD_BENCH_RENDERER"] == "native"
    camera = Mock(side_effect=lambda name: name.encode())
    monkeypatch.setattr(panel, "_read_camera", camera)
    assert panel.frame("static").data == b"static"
    assert panel.frame("gripper").data == b"gripper"
    for forbidden in ("corner", "ego-top", "static&other=x", "http://example.com"):
        with pytest.raises(HttpError, match="无效"):
            panel.frame(forbidden)
    assert camera.call_count == 2
    with pytest.raises(HttpError, match="运行中"):
        panel.start(selection | {"mode": "agent"})
    assert panel.cancel()["status"] == "stopped"
    launch.return_value.terminate.assert_called_once()
    with pytest.raises(HttpError, match="没有运行"):
        panel.frame("static")


@pytest.mark.parametrize("mismatch", [{"job": "rotate"}, {"cameras": ["static"]}])
def test_calvin_preview_releases_adapter_on_mismatch(panel, calvin, mismatch):
    selection, launch, initial = calvin
    initial.update(mismatch)
    with pytest.raises(HttpError, match="CALVIN"):
        panel.start(selection)
    launch.return_value.terminate.assert_called_once()
    assert panel.status() == {"status": "idle"}


def test_calvin_camera_stops_serving_when_simulator_exits(panel, calvin):
    selection, launch, _ = calvin
    panel.start(selection)
    launch.return_value.poll.return_value = 1
    with pytest.raises(HttpError, match="没有运行"):
        panel.frame("static")
    assert panel.status()["status"] == "error"


@pytest.mark.parametrize(("name", "prefix", "cameras"), [
    ("maniskill2", "MS", ["base_camera", "hand_camera"]),
    ("maniskill3", "MS3", ["base_camera"]),
])
def test_maniskill_previews_cache_only_verified_initial_views(panel, calvin, monkeypatch, name, prefix, cameras):
    selection, launch, initial = calvin
    selection["benchmark"] = name
    initial.update(env="PickCube", seed=7, cameras=cameras)
    root, scenes, _ = benchmark._catalog(argparse.Namespace(bench_root=None, split=True))
    cache = Mock(split_version="v1")
    monkeypatch.setattr(benchmark, "_catalog", lambda args: (root, scenes, cache))
    assert panel.catalog()["groups"][name]["previewCameras"] == cameras
    png = io.BytesIO()
    Image.new("RGB", (512, 512), "teal").save(png, "PNG")
    read = Mock(side_effect=lambda *args, **kwargs: io.BytesIO(png.getvalue()))
    monkeypatch.setattr(benchmark_console, "urlopen", read)
    result = panel.start(selection)
    assert result["task"] == "PickCube" and result["steps"] == 0
    command, kwargs = launch.call_args
    assert command[0][2:6] == ["--env", "PickCube", "--seed", "7"]
    assert kwargs["env"][prefix + "_CAMERAS"] == ",".join(cameras)
    assert kwargs["env"][prefix + "_FRAME_DT"] == "0"
    launch.return_value.terminate.assert_called_once()
    assert [c.args[0].split("=")[-1] for c in read.call_args_list] == cameras
    for camera in cameras:
        assert panel.frame(camera).data == png.getvalue()
    with pytest.raises(HttpError, match="无效"):
        panel.frame("hand_camera" if name == "maniskill3" else "gripper")
    with pytest.raises(HttpError, match="运行中"):
        panel.start(selection | {"mode": "smoke"})
    assert panel.cancel()["status"] == "stopped"
    with pytest.raises(HttpError, match="没有运行"):
        panel.frame("base_camera")
    assert panel.start(selection) == result
    panel.cancel()
    launch.assert_called_once()
    archive = next((root / "previews" / name).glob("*.zip"))
    archive.write_bytes(b"truncated")
    assert panel.start(selection) == result
    panel.cancel()
    assert launch.call_count == 2
    with pytest.raises(HttpError, match="随机种子"):
        panel.start(selection | {"split": "train"})
    assert launch.call_count == 3
    assert len(list(archive.parent.glob("*.zip"))) == 1


def test_native_mask_keeps_visible_bodies_anonymous():
    import numpy as np
    from steward.world.metaworld_phase1 import anonymous_mask

    segmentation = np.array([[[0, 5], [1, 5], [2, 5], [3, 6], [-1, -1]]])
    mask = anonymous_mask(segmentation, np.array([10, 10, 11]), 5, np.random.default_rng(0))
    assert mask.dtype == np.uint8
    assert mask[0, 0] == mask[0, 1] != mask[0, 2]
    assert mask[0, 0] and mask[0, 2] and not mask[0, 3:].any()


@pytest.mark.parametrize("name, body", [("metaworld", "metaworld-sawyer"), ("libero", "libero-mounted-panda-floor")])
@pytest.mark.parametrize("cancel", [True, False])
def test_native_agent_owns_one_preview_until_scored_or_cancelled(panel, monkeypatch, cancel, name, body):
    import threading
    from types import SimpleNamespace

    from steward import benchmark, cli
    from steward.world.chat import ChatConfig

    folder = panel.root
    (folder / "profiles/ego").mkdir(parents=True)
    panel._chat = ChatConfig(folder / "dsh", folder, folder / ".env", robot_home=folder)
    request = dict(benchmark=name, split="train", index=0, mode="preview", revision="same")
    group = dict(splits={"train": [{}]}, preview=True, missing=[], portOnly=False)
    monkeypatch.setattr(benchmark, "console_catalog", lambda: dict(
        groups={name: group}, revision="same", requiresLinux=True))
    with pytest.raises(HttpError):
        panel.start(request | {"mode": "agent"})
    (folder / "dsh").touch()
    child = SimpleNamespace(poll=lambda: None)
    calls = []
    entered = threading.Event()
    finish = threading.Event()

    def preview(selection, entry):
        with panel._lock:
            calls.append("preview")
            panel._process = child
            panel._preview_url = "http://localhost:1"
            panel._state = dict(selection, directory=str(folder), status="running", body=body)
            panel._pending = None
            if name == "libero":
                panel._state["cameras"] = ["agentview"]
                panel._cameras = ("camera-0",)

    def drive(proc, out, api, config, stop, on_chat):
        assert proc is child and config is not panel._chat
        assert api.url == config.ego_api
        on_chat(SimpleNamespace(state=lambda: {"messages": [{"text": "bin"}]}))
        calls.append("agent")
        entered.set()
        assert (stop if cancel else finish).wait(5)
        return {"status": "stopped" if cancel else "incomplete", "sessionId": "one"}

    monkeypatch.setattr(panel, "_preview", preview)
    monkeypatch.setattr(panel, "_read_camera", lambda camera: camera.encode())
    monkeypatch.setattr(panel, "_terminate", lambda proc: calls.append("terminate"))
    monkeypatch.setattr(benchmark, "_drive_agent", drive)
    view = SimpleNamespace(status=lambda: {"settings": None}, configure=lambda settings: None, latest=lambda: None)

    def start_ego(*args, **kw):
        assert kw["body"] == body
        return (SimpleNamespace(view=view, stop=lambda: calls.append("runtime")),
                SimpleNamespace(url="http://localhost:2", stop=lambda: calls.append("api")))

    monkeypatch.setattr(cli, "_start_ego", start_ego)
    prepared = threading.Event()
    original = panel._prepare

    def prepare(*args):
        try:
            original(*args)
        finally:
            prepared.set()

    monkeypatch.setattr(panel, "_prepare", prepare)
    assert panel.start(request)["status"] == "preparing"
    assert prepared.wait(5)
    agent = request | {"mode": "agent"}
    if cancel:
        agent["saveTrajectory"] = False
    panel.start(agent)
    assert entered.wait(5)
    assert panel.status()["chat"]["messages"] == [{"text": "bin"}]
    worker = panel._worker
    with pytest.raises(HttpError):
        panel.start(agent)
    if cancel:
        panel.cancel()
    else:
        finish.set()
    worker.join(timeout=5)
    assert panel.status()["status"] == ("stopped" if cancel else "incomplete")
    assert panel.status()["snapshots"]
    assert panel.status()["chat"]["messages"] == [{"text": "bin"}]
    camera = "top" if name == "metaworld" else "camera-0"
    assert panel.frame(camera).data == camera.encode()
    with pytest.raises(HttpError):
        panel.frame("http://example.com")
    assert json.loads((folder / "result.json").read_text())["sessionId"] == "one"
    assert calls == ["preview", "agent", "api", "runtime", "terminate"]


@pytest.fixture
def interactive(panel, monkeypatch):
    from contextlib import contextmanager
    import threading
    from types import SimpleNamespace

    from steward.world import maniskill_control
    from steward.world.chat import ChatConfig

    monkeypatch.setattr(sys, "platform", "linux")
    home = panel.root
    (home / "profiles/ego").mkdir(parents=True)
    (home / "dsh").touch()
    panel._chat = ChatConfig(home / "dsh", home, home / ".env", robot_home=home, controller="rsi")
    score = dict(env="PickCube", lang="lift", seed=0, steps=0, sim_t=0, success=False, horizon_steps=50)
    proc = Mock()
    proc.poll.return_value = None
    log = []
    ready = threading.Event()
    ready.set()

    @contextmanager
    def adapter(cmd, root, env, path):
        log.append(("start", env))
        score["cameras"] = (env.get("MS3_CAMERAS") or env["MS_CAMERAS"]).split(",")
        try:
            yield proc
        finally:
            log.append(("end", None))

    def call(method, url, body=None, **kwargs):
        assert url.startswith("http://localhost:1111/")
        if method == "GET":
            if "/camera/rgb" in url:
                return f"{url.split('=')[-1]}-{score['steps']}".encode()
            return dict(joints=dict.fromkeys(maniskill_control.AXES, .1),
                        gripper={"fingerQpos": [.03, .02]}, odometry={"yaw": 0.})
        log.append((url.rsplit("/", 1)[1], body))
        if "gripper" in body or "seconds" in body:
            assert ready.wait(4)
            score["steps"] += 1
            score["sim_t"] = score["steps"] * .05
        return {"ok": True}

    monkeypatch.setattr(benchmark, "_adapter", adapter)
    monkeypatch.setattr(benchmark, "_connect", lambda *args: "http://localhost:1111")
    monkeypatch.setattr(benchmark, "_score", lambda out: score.copy())
    monkeypatch.setattr(maniskill_control, "call", call)
    selection = request(panel) | dict(benchmark="maniskill3", index=0, mode="rua")
    try:
        yield SimpleNamespace(selection=selection, log=log, score=score, proc=proc, ready=ready)
    finally:
        ready.set()
        panel.cancel(closing=True)


def _phase(panel, expected):
    import time
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        job = panel.status()
        if job.get("phase") == expected:
            return job
        assert job["status"] == "running", job
        time.sleep(.01)
    pytest.fail(f"expected {expected}, got {panel.status()}")


def _action(job, action, **extra):
    return dict(controlId=job["controlId"], serial=job["serial"], action=action, size="normal") | extra


@pytest.mark.parametrize("name", ["maniskill2", "maniskill3"])
def test_rua_uses_live_port_only_and_rejects_busy_and_stale_clicks(panel, interactive, name):
    sim = interactive
    with pytest.raises(HttpError, match="不支持"):
        panel.start(sim.selection | {"benchmark": "sample"})
    panel.start(sim.selection | {"benchmark": name})
    job = _phase(panel, "ready")
    assert job["arm"]["gap"] == pytest.approx(.05)
    assert job["steps"] == 0 and panel.frame("base_camera").data == b"base_camera-0"
    if name == "maniskill2":
        assert panel.frame("hand_camera").data == b"hand_camera-0"
    else:
        with pytest.raises(HttpError, match="无效"):
            panel.frame("hand_camera")
    for bad in ({"url": "localhost"}, {"action": "tcp"}, {"size": 1}, {"serial": True}, {"controlId": "previous"}):
        with pytest.raises(HttpError):
            panel.control(_action(job, "lift+") | bad)
    sim.ready.clear()
    request = _action(job, "lift+")
    assert panel.control(request)["phase"] == "moving"
    with pytest.raises(HttpError):
        panel.control(_action(panel.status(), "close"))
    sim.ready.set()
    second = _phase(panel, "ready")
    assert second["steps"] == 1 and panel.frame("base_camera").data == b"base_camera-1"
    with pytest.raises(HttpError):
        panel.control(request)
    assert sim.log[1][1]["lift"] == pytest.approx(.13)
    assert sim.log[2][1]["seconds"] == .05
    sim.score["horizon_steps"] = 2
    panel.control(_action(second, "close"))
    finished = _phase(panel, "finished")
    assert finished["steps"] == 2 and sim.log[-1] == ("command", {"gripper": "close"})
    with pytest.raises(HttpError):
        panel.control(_action(finished, "agent"))
    assert panel.cancel()["status"] == "stopped" and sim.log[-1][0] == "end"
    with pytest.raises(HttpError):
        panel.control(request)
    with pytest.raises(HttpError):
        panel.frame("base_camera")


@pytest.fixture
def dialog(interactive, monkeypatch):
    import threading
    from types import SimpleNamespace
    from steward import cli
    from steward.ego.identity import EgoIdentity
    from steward.world import chat

    api = SimpleNamespace(url="http://localhost:2222", stop=Mock())
    runtime = SimpleNamespace(stop=Mock())
    start = Mock(return_value=(runtime, api))
    monkeypatch.setattr(cli, "_start_ego", start)
    monkeypatch.setattr(EgoIdentity, "read", lambda url: "panda")
    started = threading.Event()
    busy = threading.Event()
    messages = []

    def make(config, wca):
        assert config.controller == "robot-1" and config.ego_api == api.url
        messages.clear()

        def send(key, text):
            assert key == "robot"
            messages.append({"role": "user", "text": text})
            started.set()

        return SimpleNamespace(bind_robot=Mock(), send=send, stop=Mock(), stop_turn=lambda key: busy.clear(),
                               turn_status=lambda key: (busy.is_set(), None, "session"),
                               state=lambda: {"messages": messages.copy()})

    factory = Mock(side_effect=make)
    monkeypatch.setattr(chat, "HarnessChat", factory)
    return SimpleNamespace(start=start, factory=factory, started=started, busy=busy, runtime=runtime, api=api)


def _chat_action(job, action, **fields):
    return dict(controlId=job["controlId"], serial=job["serial"], action=action, **fields)


def test_agent_waits_for_operator_and_keeps_the_session_across_turns(panel, interactive, dialog):
    panel.start(interactive.selection | {"mode": "agent"})
    idle = _phase(panel, "chat")
    assert idle["mode"] == "agent" and idle["steps"] == 0
    assert idle["instruction"] == "lift"
    for invalid in ({}, {"message": "   "}, {"message": 0}, {"message": "a", "agent": "world"}):
        with pytest.raises(HttpError) as error:
            panel.control(_chat_action(idle, "send", **invalid))
        assert error.value.status == 400
    dialog.start.assert_not_called()
    dialog.factory.assert_not_called()
    first = _chat_action(idle, "send", message="  先观察桌面  ")
    assert panel.control(first)["phase"] == "agent"
    waiting = _phase(panel, "chat")
    assert waiting["chat"]["messages"] == [{"role": "user", "text": "先观察桌面"}]
    with pytest.raises(HttpError):
        panel.control(first)
    panel.control(_chat_action(waiting, "send", message="再说说它的位置"))
    second = _phase(panel, "chat")
    assert [m["text"] for m in second["chat"]["messages"]] == ["先观察桌面", "再说说它的位置"]
    dialog.start.assert_called_once()
    dialog.factory.assert_called_once()
    panel.control(_chat_action(second, "reset"))
    reset = _phase(panel, "chat")
    assert not reset["chat"] and reset["steps"] == 0
    assert reset["controlId"] == idle["controlId"]
    dialog.runtime.stop.assert_called_once()
    panel.control(_action(reset, "rua"))
    assert _phase(panel, "ready")["mode"] == "rua"


def test_agent_and_rua_take_turns_on_same_port_without_reset(panel, interactive, dialog):
    sim = interactive
    dialog.busy.set()
    panel.start(sim.selection)
    panel.control(_action(_phase(panel, "ready"), "heading-", size="fine"))
    job = _phase(panel, "ready")
    assert sim.log[1][1]["base"] == pytest.approx([0, 0, -.05235988])
    with pytest.raises(HttpError):
        panel.control(_chat_action(job, "send", message="提前发送"))
    idle = panel.control(_action(job, "agent"))
    assert idle["phase"] == "chat" and idle["steps"] == 1
    dialog.start.assert_not_called()
    panel.control(_chat_action(idle, "send", message="靠近红色方块"))
    assert dialog.started.wait(4)
    agent = panel.status()
    assert agent["chat"]["messages"][0]["text"] == "靠近红色方块"
    for invalid in (_action(agent, "reach-"), _chat_action(agent, "reset"),
                    _chat_action(agent, "send", message="不能排队")):
        with pytest.raises(HttpError):
            panel.control(invalid)
    assert panel.control(_chat_action(agent, "stop_turn"))["phase"] == "stopping"
    stopped = _phase(panel, "chat")
    assert stopped["mode"] == "agent" and stopped["chat"]["messages"] and not dialog.busy.is_set()
    dialog.started.clear()
    dialog.busy.set()
    panel.control(_chat_action(stopped, "send", message="继续"))
    assert dialog.started.wait(4)
    assert panel.control(_action(panel.status(), "rua"))["phase"] == "returning"
    manual = _phase(panel, "ready")
    dialog.runtime.stop.assert_called_once()
    assert manual["controlId"] == job["controlId"] and not dialog.busy.is_set()
    assert manual["mode"] == "rua" and manual["steps"] == 1
    panel.control(_action(manual, "wrist_pitch+"))
    assert _phase(panel, "ready")["steps"] == 2
    assert [event for event, _ in sim.log].count("start") == 1


def test_rua_reports_lost_command_and_never_retries(panel, interactive, monkeypatch):
    from steward.world import maniskill_control
    panel.start(interactive.selection)
    job = _phase(panel, "ready")
    move = Mock(side_effect=TimeoutError("connection lost"))
    monkeypatch.setattr(maniskill_control, "_jog", move)
    panel.control(_action(job, "reach+"))
    end = _phase(panel, "ended")
    assert end["status"] == "error" and "connection lost" in end["error"]
    with pytest.raises(HttpError):
        panel.control(_action(end, "reach+"))
    move.assert_called_once()


def test_agent_clusters_camera_depth_locally_without_changing_sensor_values(monkeypatch):
    import threading
    import numpy as np
    from steward.ego.perception import decode_rgbd
    from steward.world import maniskill_control

    link = maniskill_control._agent_link("http://localhost:1111", threading.Event())
    depth = np.full((96, 96), 800, dtype=np.uint16)
    depth[24:72, 24:72] = 500
    rgb = np.zeros((*depth.shape, 3), dtype=np.uint8)
    data = dict(header=json.dumps({"stamp": 1.2}), camera="base_camera", fovy=60., depth=depth, rgb=rgb)
    raw = io.BytesIO()
    np.savez(raw, **data)
    read = Mock(return_value=raw.getvalue())
    monkeypatch.setattr(maniskill_control, "call", read)
    frame = decode_rgbd(link.rgbd("base_camera"))
    read.assert_called_once_with("GET", link.url + "/sensors/rgbd?camera=base_camera", timeout=10.)
    assert frame["header"] == {"stamp": 1.2} and frame["camera"] == "base_camera"
    np.testing.assert_array_equal(frame["rgb"], rgb)
    np.testing.assert_allclose(frame["depth"], depth / 1000.)
    assert frame["mask"].shape == depth.shape and frame["mask"].any()
    assert link.rgbd_snapshot("base_camera") == raw.getvalue()
    masked = io.BytesIO()
    np.savez(masked, **data, mask=frame["mask"])
    read.return_value = masked.getvalue()
    assert link.rgbd() == masked.getvalue()


def test_agent_cannot_move_or_advance_clock_after_manual_takeover(monkeypatch):
    import threading
    from steward.world import maniskill_control

    interrupt = threading.Event()
    link = maniskill_control._agent_link("http://localhost:1111", interrupt)
    send = Mock(return_value={"t": .05})
    monkeypatch.setattr(maniskill_control, "call", send)
    link.command({"gripper": "close"})
    assert link.wait_until(.05) == .05
    assert send.call_args.args[2]["until"] == .05
    interrupt.set()
    with pytest.raises(HttpError):
        link.command({"lift": .2})
    link.release_control()
    interrupt.clear()
    with pytest.raises(HttpError):
        link.arm("input", .1)
    with pytest.raises(HttpError):
        link.wait_until(.1)
    assert send.call_count == 2


def test_rua_stays_available_without_ego_profile_and_cancels_during_startup(panel, interactive, monkeypatch):
    import threading
    panel._chat = None
    assert not panel.catalog()["groups"]["maniskill3"]["nativeAgent"]
    with pytest.raises(HttpError, match="robot-1"):
        panel.start(interactive.selection | {"mode": "agent"})
    panel.start(interactive.selection)
    job = _phase(panel, "ready")
    with pytest.raises(HttpError, match="robot-1"):
        panel.control(_action(job, "agent"))
    panel.cancel()
    entered, stopped = threading.Event(), threading.Event()

    def wait_for_adapter(*args):
        entered.set()
        assert stopped.wait(3)
        raise benchmark.BenchmarkError("stopped during startup")

    monkeypatch.setattr(benchmark, "_connect", wait_for_adapter)
    interactive.proc.terminate.side_effect = stopped.set
    panel.start(interactive.selection)
    assert entered.wait(3)
    assert panel.status()["phase"] == "starting"
    assert panel.cancel()["status"] == "stopped"
    assert stopped.is_set()


def test_agent_on_connection_failure_keeps_the_dialog_and_allows_manual_control(panel, interactive, dialog):
    dialog.factory.side_effect = HttpError(503, "model offline")
    panel.start(interactive.selection | {"mode": "agent"})
    panel.control(_chat_action(_phase(panel, "chat"), "send", message="仔细看"))
    job = _phase(panel, "chat")
    assert job["mode"] == "agent" and "model offline" in job["message"]
    dialog.api.stop.assert_called_once()
    dialog.runtime.stop.assert_called_once()
    panel.control(_action(job, "rua"))
    panel.control(_action(_phase(panel, "ready"), "wrist_roll-"))
    assert _phase(panel, "ready")["steps"] == 1


def test_passive_perception_waits_for_the_skill_clock_instead_of_advancing_the_arm(monkeypatch):
    import threading
    from concurrent.futures import ThreadPoolExecutor
    from steward.world import maniskill_control

    link = maniskill_control._agent_link("http://localhost:1111", threading.Event())
    send = Mock(return_value={"t": .1})
    monkeypatch.setattr(maniskill_control, "call", send)
    assert link.wait_until(.1) == .1
    assert link.wait_until(.05, "perception", pulls=False) == .1
    link.pause(True)
    with pytest.raises(HttpError):
        link.command({"lift": .2})
    with ThreadPoolExecutor(max_workers=1) as pool:
        pending = pool.submit(link.wait_until, .2, "perception", pulls=False)
        link.release_control()
        with pytest.raises(HttpError):
            pending.result(timeout=2)
    send.assert_called_once()


@pytest.mark.parametrize("count", [1, 2, 3, 4])
def test_subprocess_agent_views(panel, monkeypatch, count):
    names = [f"sensor-{i}" for i in range(count)]
    child = Mock()
    child.poll.return_value = None
    url = "http://127.0.0.1:12345"

    def launch(args, **kwargs):
        log = kwargs["stdout"]
        log.write(b'{"robot": "http://other-host:12345"}\n')
        log.write(json.dumps({"robot": url, "body": "test"}).encode() + b"\n")
        log.flush()
        return child

    discover = Mock(side_effect=[TimeoutError(), names, names])
    monkeypatch.setattr(subprocess, "Popen", launch)
    monkeypatch.setattr(benchmark_console.windows_benchmark, "cameras", discover)
    selection = request(panel) | {"mode": "agent"}
    panel.start(selection)
    assert "agentViews" not in panel.status()
    views = panel.status()["agentViews"]
    discover.assert_called_with(url, 2)
    assert list(views.values()) == names
    read = Mock(return_value=b"image")
    monkeypatch.setattr(panel, "_rgb", read)
    with pytest.raises(HttpError):
        panel.frame("sensor-0")
    for key, name in views.items():
        assert panel.frame(key).data == b"image"
        read.assert_called_with(url, name)
    child.poll.return_value = child.returncode = 0
    assert panel.status()["status"] == "passed"
    assert panel.frame(key).data == b"image"
    assert read.call_count == count
    child.poll.return_value = None
    panel.start(selection)
    assert key not in panel.status()["agentViews"]
    with pytest.raises(HttpError):
        panel.frame(key)
    child.poll.return_value = 1
    child.returncode = 1
    assert panel.status()["status"] == "error"


def test_agent_views_before_ego_ready_and_after_stop(panel, monkeypatch):
    out = panel.root / "batches" / "benchmarks" / "run"
    out.mkdir(parents=True)
    child = Mock()
    child.poll.return_value = None
    child.returncode = 130

    def launch(args, **kwargs):
        kwargs["stdout"].write(f"Benchmark run: {out}\n".encode())
        kwargs["stdout"].flush()
        return child

    monkeypatch.setattr(subprocess, "Popen", launch)
    discover = Mock(return_value=["left"])
    monkeypatch.setattr(benchmark_console.windows_benchmark, "cameras", discover)
    panel.start(request(panel) | {"mode": "agent"})
    assert "agentViews" not in panel.status()
    log = out / "run.log"
    log.write_text("robot port up on 127.0.0.1:123")
    assert "agentViews" not in panel.status()
    log.write_text("loading\nrobot port up on 127.0.0.1:12345 task=example\n")
    key, = panel.status()["agentViews"]
    discover.assert_called_once_with("http://127.0.0.1:12345", 2)
    read = Mock(side_effect=[b"last", TimeoutError()])
    monkeypatch.setattr(panel, "_rgb", read)
    assert panel.frame(key).data == b"last"
    with pytest.raises(HttpError):
        panel.frame(key)
    child.terminate.side_effect = lambda: setattr(child.poll, "return_value", 130)
    assert panel.cancel()["status"] == "stopped"
    assert panel.frame(key).data == b"last"


@pytest.mark.parametrize("score, unit", [
    ({"steps": 7, "horizon_steps": 1200}, None),
    ({"take_action_cnt": 7, "step_lim": 1200}, "actions"),
])
def test_console_activity_reads_complete_records_and_keeps_score(panel, monkeypatch, score, unit):
    out = panel.root / "batches" / "benchmarks" / "run"
    out.mkdir(parents=True)
    evaluator = out / "eval.json"
    evaluator.write_text(json.dumps(dict(score, success=False)))
    child = Mock()
    child.poll.return_value = None

    def launch(args, **kwargs):
        assert kwargs["env"]["STEWARD_CONSOLE_PROGRESS"] == "1"
        child.log = kwargs["stdout"]
        child.log.write(f"Benchmark run: {out}\n".encode())
        child.log.flush()
        return child

    monkeypatch.setattr(subprocess, "Popen", launch)
    assert panel.start(request(panel) | {"mode": "agent"})["activity"]["kind"] == "loading"
    child.log.write(b'Benchmark activity: {"kind":"ego"}\nBenchmark activity: {"kind":"tool",')
    child.log.flush()
    status = panel.status()
    assert status["activity"]["kind"] == "ego"
    assert (status["steps"], status["horizon"], status.get("stepUnit")) == (7, 1200, unit)
    evaluator.write_text("{")
    child.log.write(b'"tool":"ego_run_python","since":12}\n')
    child.log.flush()
    status = panel.status()
    assert status["activity"] == {"kind": "tool", "tool": "ego_run_python", "since": 12}
    assert status["steps"] == 7
    child.log.write(b'{"scenario":"bench:sample","status":"incomplete"}\n')
    child.log.flush()
    child.poll.return_value = child.returncode = 0
    final = panel.status()
    assert final["status"] == "incomplete" and "activity" not in final
