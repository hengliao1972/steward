"""Console selectors use the CLI partition and never take arbitrary adapter arguments."""

import json
import subprocess
import sys

import pytest

from steward.net import HttpError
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
    ).replace("[scene.reserved]", "[scene.reserved]\nport_only = true"))
    (folder / "steward-open.toml").write_text("version = 1\n" + spec.format(name="open-demo", python=sys.executable))
    (tmp_path / "config").mkdir()
    (tmp_path / "config/benchmark-splits.v1.json").write_text(json.dumps({
        "version": 1, "holdout": "reserved", "benchmarks": {
            "sample": {"train": [{"task": "a"}, {"task": "b"}], "validation": [{"task": "c"}],
                       "test": [{"task": "d"}]},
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
    {"benchmark": "steward"}, {"revision": "changed"}, {"mode": "serve"}, {"root": "/tmp"},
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
