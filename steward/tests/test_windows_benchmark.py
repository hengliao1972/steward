"""Native Windows adapter behaviour without a GPU, downloaded assets or a model."""

from io import BytesIO
import json
from pathlib import Path
import sys
import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest

from steward import benchmark, benchmark_download as cdn, windows_benchmark as win
from steward.net import HttpError
from steward.world.benchmark_console import BenchmarkConsole


def test_native_preflight_separates_the_venv_from_host_and_linux(monkeypatch, tmp_path):
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    monkeypatch.setenv("DEEPSEEK_API_KEY", "test-key")
    monkeypatch.setattr(win, "find_spec", lambda name: None)
    spec = dict(python=sys.executable, env={"MUJOCO_GL": "osmesa", "PYOPENGL_PLATFORM": "osmesa",
                                           "PYTHONPATH": "{root}/sources/LIBERO-master"},
                port=["{python}", "-u", "bridge.py", "libero_port", "--task-id", "{id}"])
    win.configure("libero", spec)
    assert spec["install"] == "steward benchmark install --benchmark libero"
    assert "PYOPENGL_PLATFORM" not in spec["env"]
    home = win._environment("libero")
    assert home == win._environment("libero-pro") != win._environment("metaworld")
    (home / "Scripts").mkdir(parents=True)
    (home / "Scripts/python.exe").touch()
    # An interrupted installation is not a runnable environment.
    incomplete = dict(python=sys.executable, env={})
    win.configure("libero", incomplete)
    assert "install" in incomplete
    (home / ".ready").touch()
    spec.pop("install")
    win.configure("libero", spec)
    args, env = benchmark._command(tmp_path, spec, {"id": "5"}, "floor", 123, tmp_path, "native")
    assert Path(args[0]) == home / "Scripts/python.exe"
    assert Path(args[2]).name == "windows_adapter.py"
    assert args[3:] == ["libero", "bridge.py", "libero_port", "--task-id", "5",
                        "--port", "123", "--out", str(tmp_path)]
    assert env["MUJOCO_GL"] == "glfw" and env["STEWARD_BODY"] == "floor"
    assert "DEEPSEEK_API_KEY" not in env and "bash" not in args


def test_installer_refuses_unknown_names_and_incomplete_dependencies(monkeypatch, tmp_path):
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    monkeypatch.setattr(sys, "platform", "win32")
    calls = []
    monkeypatch.setattr(win.venv, "create", lambda dest, with_pip: dest.mkdir(parents=True))
    with pytest.raises(ValueError):
        win.install("../bad")
    with pytest.raises(ValueError):
        win.install("robotwin")

    def fail_check(args, check):
        assert check
        calls.append(args)
        if "-c" in args:
            raise win.subprocess.CalledProcessError(1, args)

    monkeypatch.setattr(win.subprocess, "run", fail_check)
    with pytest.raises(win.subprocess.CalledProcessError):
        win.install("aloha")
    assert "pip" in calls[0] and not (win._environment("aloha") / ".ready").exists()


def test_aliases_work_without_windows_symlink_privileges(monkeypatch, tmp_path):
    def denied(*args, **kwargs):
        exc = PermissionError("no developer mode")
        exc.winerror = 1314
        raise exc

    monkeypatch.setattr(Path, "symlink_to", denied)
    directory = tmp_path / "scenes" / "kitchen"
    directory.mkdir(parents=True)
    mesh = directory / "cup.obj"
    mesh.write_bytes(b"mesh")
    link = tmp_path / "scene"
    cdn._link_assets(link, "scenes")
    assert (link / "kitchen/cup.obj").samefile(mesh)
    cdn._materialize(mesh, b"repaired")
    (directory / "cup.png").write_bytes(b"image")
    cdn._link_assets(link, "scenes")
    assert (link / "kitchen/cup.png").read_bytes() == b"image"
    assert (link / "kitchen/cup.obj").samefile(mesh)


def test_cancelled_download_does_not_mark_the_runtime_ready(monkeypatch, tmp_path):
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    cache = cdn.DownloadCache()
    cache.pins = {"groups": {"aloha": ["bundle1", "bundle2"]}}
    stop = threading.Event()
    calls = []

    def unpack(root, digest, cancel):
        assert root == cache.root and cancel is stop
        calls.append(digest)

    monkeypatch.setattr(cdn, "_unpack", unpack)
    with pytest.raises(cdn.DownloadError, match="cancelled"):
        cache.prepare("aloha", stop, lambda count, total: stop.set())
    stop.clear()
    progress = []
    cache.prepare("aloha", stop, lambda count, total: progress.append((count, total)))
    cache.prepare("aloha", stop)
    assert progress == [(1, 2), (2, 2)]
    assert calls.count("bundle1") == calls.count("bundle2") == 2


def test_long_task_file_is_materialized_under_the_same_cache(tmp_path):
    name = "sources/" + "task/" * 55 + "spatial.bddl"
    path = cdn._path(tmp_path.resolve(), name)
    cdn._materialize(path, b"task")
    assert path.read_bytes() == b"task"
    if sys.platform == "win32":
        assert path == cdn._extended(tmp_path.resolve() / name)
    else:
        assert path == tmp_path.resolve() / name
    with pytest.raises(cdn.DownloadError):
        cdn._path(tmp_path, name + "/../escape")


@pytest.mark.parametrize("moving", [True, False])
def test_smoke_checks_motion_and_frames_independently_of_task_success(tmp_path, monkeypatch, moving):
    out = tmp_path / "eval.json"
    out.write_text(json.dumps({"steps": 0, "success": False, "lang": "lift"}))
    packet = BytesIO()
    np.savez(packet, rgb=np.arange(48).reshape(4, 4, 3), depth=np.ones((4, 4)))
    lift = .1

    def respond(req, timeout):
        nonlocal lift
        assert 0 < timeout <= 10
        url = req if isinstance(req, str) else req.full_url
        path = url.removeprefix("http://localhost")
        if path == "/sensors":
            return BytesIO(b'{"cameras":[{"id":"view one"}]}')
        if path == "/sensors/rgbd?camera=view+one":
            return BytesIO(packet.getvalue())
        if path == "/sensors/kinematics":
            return BytesIO(json.dumps({"joint_encoders": {"lift": lift}}).encode())
        if path == "/command":
            goal = json.loads(req.data)["lift"]
            if moving:
                lift = goal
        else:
            assert path == "/clock/wait"
        return BytesIO(b"{}")

    monkeypatch.setattr(win, "urlopen", respond)
    win.smoke("http://localhost", tmp_path, "libero", time.monotonic() + 10)
    result = json.loads((tmp_path / "smoke.json").read_bytes())
    assert result["pass"] is moving and result["frames_ok"]
    assert json.loads(out.read_bytes())["success"] is False


def test_linux_keeps_published_commands_and_renderer(monkeypatch, tmp_path):
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    cache = cdn.DownloadCache()
    spec = dict(env={"MUJOCO_GL": "egl"}, smoke=["bash", "check.sh", "{task}"])
    cache.portable("libero", spec)
    cmd, env = benchmark._command(cache.root, spec, {"task": "cup"}, "arm", 123, tmp_path, "native", smoke=True)
    assert cmd == ["bash", "check.sh", "cup"] and env["MUJOCO_GL"] == "egl"
    assert "install" not in spec and "native" not in spec


def selection(monkeypatch, group, mode="preview"):
    monkeypatch.setattr(benchmark, "console_catalog",
                        lambda: dict(revision="v1", requiresLinux=True, groups={"libero": group}))
    return dict(benchmark="libero", split="train", index=0, revision="v1", mode=mode)


def test_stopping_preparation_does_not_publish_a_late_preview(tmp_path, monkeypatch):
    panel = BenchmarkConsole(tmp_path)
    group = dict(preview=True, splits={"train": [{}]}, missing=[], portOnly=False)
    start = selection(monkeypatch, group)
    entered = threading.Event()

    def prepare(*args):
        entered.set()
        assert panel._stop.wait(5)
        raise cdn.DownloadError("cancelled")

    monkeypatch.setattr(panel, "_preview", prepare)
    try:
        assert panel.start(start)["status"] == "preparing"
        assert entered.wait(5)
        with pytest.raises(HttpError):
            panel.start(start)
        assert panel.cancel()["status"] == "stopped"
        assert panel._pending is panel._process is None
    finally:
        panel.cancel(closing=True)


def test_robocasa_preview_does_not_consume_steps_before_takeover(tmp_path, monkeypatch):
    panel = BenchmarkConsole(tmp_path, chat=object())
    monkeypatch.setattr(panel, "_start_sensors", lambda *args: pytest.fail("unexpected clock advance"))
    state = dict(mode="preview", benchmark="robocasa", cameras=["left"], directory=str(tmp_path))
    panel._publish(object(), "http://localhost:1", state, {"success": False, "steps": 0})
    assert panel._sensors is None and panel._state["steps"] == 0


def test_failed_check_can_be_inspected_after_the_port_stops(tmp_path, monkeypatch):
    panel = BenchmarkConsole(tmp_path)
    selection = dict(benchmark="libero", mode="smoke")

    def fail(*args):
        panel._state = dict(selection, directory=str(tmp_path), status="preparing")
        raise benchmark.BenchmarkError("failed motion check")

    monkeypatch.setattr(panel, "_preview", fail)
    panel._prepare(selection, {})
    assert panel.status()["status"] == "error"
    assert "failed motion check" in panel.status()["error"]
    assert json.loads((tmp_path / "result.json").read_bytes()) == panel.status()


def test_preview_uses_floor_profile_and_advertised_camera_only(tmp_path, monkeypatch):
    panel = BenchmarkConsole(tmp_path)
    entry = dict(params={"suite": "libero_object"})
    group = dict(preview=True, splits={"train": [entry]}, missing=[], portOnly=False)
    start = selection(monkeypatch, group)
    cache = SimpleNamespace(root=tmp_path, prepare=lambda *args: None)
    spec = dict(native="libero", body="default", suite_bodies={"libero_object": "floor"},
                python=sys.executable, port=["{python}", "-u", "bridge.py", "libero_port"])
    monkeypatch.setattr(benchmark, "_catalog", lambda _: (tmp_path, {"libero": spec}, cache))
    child = SimpleNamespace(poll=lambda: None)
    monkeypatch.setattr(benchmark.subprocess, "Popen", lambda *a, **kw: child)
    calls = []
    done = threading.Event()

    def connected(proc, out, port, body, timeout, cancel):
        calls.append(body)
        return "http://localhost:1"

    monkeypatch.setattr(benchmark, "_connect", connected)
    monkeypatch.setattr(benchmark, "_score", lambda _: {"success": False, "instruction": "lift"})
    monkeypatch.setattr(win, "cameras", lambda *_: ["front & side"])
    monkeypatch.setattr(panel, "_terminate", lambda proc: calls.append("stopped"))
    monkeypatch.setattr("steward.world.benchmark_console.urlopen",
                        lambda url, timeout: calls.append(url) or BytesIO(b"image"))
    original = panel._prepare

    def prepare(*args):
        try:
            original(*args)
        finally:
            done.set()

    monkeypatch.setattr(panel, "_prepare", prepare)
    try:
        group["install"] = "install command"
        with pytest.raises(HttpError):
            panel.start(start)
        group.pop("install")
        panel.start(start)
        assert done.wait(5)
        assert panel.status()["instruction"] == "lift"
        assert panel.frame("camera-0").data == b"image"
        with pytest.raises(HttpError):
            panel.frame("camera-1")
        with pytest.raises(HttpError):
            panel.frame("../command")
    finally:
        panel.cancel(closing=True)
    assert calls == ["floor", "http://localhost:1/camera/rgb?camera=front+%26+side", "stopped"]


@pytest.mark.parametrize("has_pinocchio", [True, False])
def test_maniskill3_preserves_camera_data_and_hides_actor_ids(monkeypatch, has_pinocchio):
    from steward.windows_sapien import prepare

    native, tensor = object(), object()
    solver = SimpleNamespace(_setup_cpu=native, _setup_gpu=tensor)
    module = SimpleNamespace(Kinematics=solver, PinocchioModel=object() if has_pinocchio else None)
    monkeypatch.setitem(sys.modules, "mani_skill.agents.controllers.utils.kinematics", module)
    labels = np.array([[0, 1321, 1321], [971, 0, 13]])

    class Texture(np.ndarray):
        def cpu(self):
            return SimpleNamespace(numpy=lambda: np.asarray(self))

    def get_obs(**options):
        assert options["segmentation"]
        return {"segmentation": labels[None, :, :, None].view(Texture)}

    class Port:
        cameras = {"base_camera": (3, 2)}
        u = SimpleNamespace(_sensors={"base_camera": SimpleNamespace(get_obs=get_obs)})

        def sensors(self):
            return {"masks": False}

        def rgbd(self, cam):
            data = BytesIO()
            np.savez(data, camera=cam, depth=labels + 1)
            return data.getvalue()

    monkeypatch.setitem(sys.modules, "maniskill3_port", SimpleNamespace(ManiSkill3Port=Port))
    prepare()
    assert solver._setup_cpu is (native if has_pinocchio else tensor)
    assert Port().sensors()["masks"]
    with np.load(BytesIO(Port().rgbd(None))) as packet:
        mask = packet["mask"]
        assert packet["camera"] == "base_camera" and np.array_equal(packet["depth"], labels + 1)
        assert mask.dtype == np.uint8 and np.array_equal(mask == 0, labels == 0)
        assert mask[0, 1] == mask[0, 2] and np.unique(mask).size == 4
