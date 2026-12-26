"""Renderer choices shared by benchmark and RSI launchers."""

import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from steward.render_policy import configure

ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize(("group", "version", "name"), [
    ("libero", "t2", "npu_tex"), ("libero", "t3", "tex_lit"), ("robotwin", "t3", "t3_pre93"),
    ("robotwin", "tex_lit", "tex_lit"), ("robocasa", "t4", "t4"), ("calvin", "auto", "native"),
])
def test_pinned_version_does_not_enable_fallback(group, version, name):
    env = dict(NPU_DEVICE="0", STEWARD_RENDER_FALLBACK="cpu")
    assert configure(group, version, env, ROOT) == env["STEWARD_BENCH_RENDERER"] == name
    assert "STEWARD_RENDER_FALLBACK" not in env
    if version in ("t2", "t3", "t4"):
        assert env["ASCEND_RT_VISIBLE_DEVICES"] == "0"


@pytest.mark.parametrize(("options", "env", "expected"), [
    ([], None, "auto"),
    ([], "t3", "t3"),
    (["--renderer", "t4"], "t3", "t4"),
])
def test_downloaded_benchmark_uses_prepared_root_and_requested_renderer(tmp_path, monkeypatch, options, env, expected):
    from steward import benchmark
    from steward.cli import main

    prepared = tmp_path / "prepared"
    prepared.mkdir()
    cache = SimpleNamespace(pins={"groups": {}}, prepare=lambda name: prepared)
    monkeypatch.setattr(benchmark, "_catalog", lambda args: (tmp_path, {"libero": {}}, cache))
    monkeypatch.setattr(benchmark, "_missing", lambda root, spec: [])
    run = Mock(return_value=0)
    monkeypatch.setattr(benchmark, "_run_one", run)
    if env is None:
        monkeypatch.delenv("STEWARD_BENCH_RENDERER", raising=False)
    else:
        monkeypatch.setenv("STEWARD_BENCH_RENDERER", env)
    assert main(["--root", str(tmp_path), "up", "--scenario", "bench:libero", "--bench-mode", "serve", *options]) == 0
    run.assert_called_once()
    assert run.call_args.args[1] == prepared
    assert run.call_args.args[-1]["renderer"] == expected


def test_missing_device_warns_only_in_auto(monkeypatch):
    monkeypatch.delenv("NPU_DEVICE", raising=False)
    with pytest.warns(RuntimeWarning, match="NPU_DEVICE"):
        assert configure("libero", "auto", {}, ROOT) == "native"
    with pytest.raises(ValueError, match="NPU_DEVICE"):
        configure("libero", "t4", {}, ROOT)
    with pytest.raises(ValueError, match="instance IDs"):
        configure("steward_bot", "t3", {"NPU_DEVICE": "1"}, ROOT)


def test_auto_robotwin_pins_lavapipe_before_import(tmp_path):
    icd = tmp_path / "lvp.json"
    env = dict(NPU_DEVICE="1", STEWARD_LAVAPIPE_ICD=str(icd))
    icd.write_text('{"ICD":{"library_path":"libvulkan_lvp.so"}}')
    assert configure("robotwin", "auto", env, ROOT) == "t4"
    assert env["VK_DRIVER_FILES"] == env["VK_ICD_FILENAMES"] == str(icd)
    assert env["STEWARD_RENDER_FALLBACK"] == "cpu"


@pytest.mark.skipif(sys.platform != "linux", reason="OSMesa is a Linux backend")
def test_auto_recovers_live_rgbd_once_and_pinned_failure_propagates(monkeypatch, tmp_path):
    marker = tmp_path / "renderer-failure.txt"
    monkeypatch.setenv("STEWARD_RENDER_FAILURE_FILE", str(marker))
    import mujoco

    monkeypatch.syspath_prepend(str(ROOT / "steward/benchmarks/robot_ports"))
    import renderer_factory as rf

    model = mujoco.MjModel.from_xml_string(
        '<mujoco><worldbody><camera name="cam" pos="0 0 1"/><geom type="sphere" size=".2"/></worldbody></mujoco>')
    port = SimpleNamespace(m=model, d=mujoco.MjData(model), cameras={"cam": (64, 64)}, steps=0)
    mujoco.mj_forward(model, port.d)
    env = dict(NPU_DEVICE="0")
    assert configure("libero", "auto", env, ROOT) == "t4"
    for key, value in env.items():
        monkeypatch.setenv(key, value)
    broken = Mock(info={"mode": "t4", "captures": 3})
    broken.render.side_effect = RuntimeError("device lost")
    monkeypatch.setattr(rf, "_accelerated", Mock(return_value=broken))
    port.renderer = rf.load_mujoco_renderer(port, hide_groups=())
    with pytest.warns(RuntimeWarning, match="switching to CPU"):
        rgb, depth = rf.render_step_camera(port, "cam")
    try:
        assert rgb.shape == (64, 64, 3) and rgb.std() > 0
        assert depth[32, 32] == pytest.approx(.8, abs=.01)
        assert rf.effective_renderer(port) == "cpu" and port.renderer.info["t4_captures"] == 3
        np.testing.assert_array_equal(rf.render_step_camera(port, "cam")[1], depth)
        assert marker.read_text().strip() == "RuntimeError"
        broken.close.assert_called_once()
        broken.render.assert_called_once()
    finally:
        port.renderer.close()
    monkeypatch.delenv("STEWARD_RENDER_FALLBACK")
    with pytest.raises(RuntimeError, match="device lost"):
        rf.load_mujoco_renderer(port).render("cam", 64, 64)


def test_world_retries_same_camera_and_restores_depth_mode(tmp_path, monkeypatch):
    from steward.world.rendering import _AutoCamera

    marker = tmp_path / "renderer-failure.txt"
    monkeypatch.setenv("STEWARD_RENDER_FAILURE_FILE", str(marker))
    t4, cpu = Mock(), Mock()
    t4.scene.flags = np.ones(10)
    cpu.scene.flags = np.zeros(10)
    t4.render.side_effect = RuntimeError("worker exited")
    camera = _AutoCamera(t4, lambda: cpu)
    data = object()
    camera.update_scene(data, camera="top")
    camera.enable_depth_rendering()
    with pytest.warns(RuntimeWarning, match="switching to CPU"):
        assert camera.render() is cpu.render.return_value
    cpu.update_scene.assert_called_once_with(data, camera="top")
    cpu.enable_depth_rendering.assert_called_once()
    assert marker.read_text() == "RuntimeError"
    assert cpu.scene.flags.all()
    t4.close.assert_called_once()
    cpu.render.side_effect = RuntimeError("CPU failed")
    with pytest.raises(RuntimeError, match="CPU failed"):
        camera.render()


def test_robotwin_recovers_one_capture_and_marks_the_report(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(ROOT / "steward/benchmarks/robot_ports"))
    import robotwin_port as rt

    marker = tmp_path / "renderer-failure.txt"
    monkeypatch.setenv("STEWARD_RENDER_FAILURE_FILE", str(marker))
    port = object.__new__(rt.RoboTwinPort)
    port.steps = port.n_commands = 0
    port.renderer_mode = "t4"
    port.env, port.camera_ids = object(), ["head"]
    port._cap_key, port.save_frames, port.out = None, False, str(tmp_path)
    camera = port.cams = Mock(captures=3)
    camera.capture.side_effect = RuntimeError("worker exited")
    cpu = Mock(info={"renderer": "native SAPIEN 3"})
    monkeypatch.setattr(rt, "OfficialCameras", Mock(return_value=cpu))
    monkeypatch.delenv("STEWARD_RENDER_FALLBACK", raising=False)
    with pytest.raises(RuntimeError, match="worker exited"):
        port.capture()
    monkeypatch.setenv("STEWARD_RENDER_FALLBACK", "cpu")
    with pytest.warns(RuntimeWarning, match="CPU SAPIEN"):
        assert port.capture() is cpu.capture.return_value
    assert marker.read_text().strip() == "RuntimeError"
    camera.close.assert_called_once()
    assert port.renderer_info["t4_captures"] == 3
    assert port.renderer_mode == "cpu"
    assert port.capture() is cpu.capture.return_value
    cpu.capture.assert_called_once()
