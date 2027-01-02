"""Coverage and per-view acceptance on synthetic records, without a device."""
import importlib.util
from pathlib import Path

import pytest


@pytest.fixture
def gate():
    path = Path(__file__).resolve().parents[1] / "benchmarks/t6_quality.py"
    spec = importlib.util.spec_from_file_location("quality", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_robocasa_reads_both_buffers_in_color_pass(gate, monkeypatch):
    from types import SimpleNamespace as NS
    import sys
    import numpy as np

    scene = NS(flags=[False])
    context = NS(readDepthMap=1)
    model = NS(vis=NS(map=NS(znear=.1, zfar=10.)), stat=NS(extent=2.))
    viewport = NS(width=1, height=2)
    draws = []

    def read(rgb, window, rect, gl):
        assert gl.readDepthMap == 0 and draws == [(rect, scene, gl)]
        rgb[:, 0] = [[1, 2, 3], [4, 5, 6]]
        window[:, 0] = [1., 0.]

    monkeypatch.setitem(sys.modules, "mujoco", NS(
        mjtRndFlag=NS(mjRND_SEGMENT=0), mjtDepthMap=NS(mjDEPTH_ZERONEAR=0),
        mjr_render=lambda *args: draws.append(args), mjr_readPixels=read,
    ))
    rgb, depth = gate.robocasa_rgbd(model, scene, context, viewport)
    assert context.readDepthMap == 1 and rgb[:, 0].tolist() == [[4, 5, 6], [1, 2, 3]]
    np.testing.assert_allclose(depth[:, 0], [.2, 20.], rtol=2e-6)
    scene.flags[0] = True
    with pytest.raises(ValueError, match="color pass"):
        gate.robocasa_rgbd(model, scene, context, viewport)


def sample(suite="libero", condition="clean", seed=1):
    cameras = ["main", "side", "top"]
    layers = [(c, "raw") for c in cameras]
    if suite == "simplerenv":
        layers.append(("main", "rgb"))
    return dict(suite=suite, task="pick", seed=seed, condition=condition, trajectory_id=str(seed),
                variant_id=condition, motion="controller", motion_verified=True, interaction_verified=True,
                pipeline="t6", fallback=False, device_verified=True, captures=20, fused=suite != "maniskill2",
                official=["main"], close=cameras[1:], overlay="main", targets=["cup"],
                views=[dict(state=i, state_id=str(i), camera=c, layer=layer, pair_verified=True,
                            pose_id=c, native_ms=4, t6_ms=2, ssim=.96, mae=1, depth_mm=0,
                            depth_iou=1, invalid_depth=0,
                            instances={"cup": dict(pixels=156, windows=50, mae=1, mask_iou=1, ssim=.95)})
                       for i in range(20) for c, layer in layers])


def test_coverage_requires_all_tasks_and_distinct_valid_traces(gate):
    manifest = {s: ["pick"] for s in gate.SUITES}
    episodes = [sample(s, c, i) for s in manifest for c in gate.CONDITIONS for i in range(5)]
    assert gate.coverage(manifest, episodes)["passed"]
    episodes[-1]["trajectory_id"] = episodes[-2]["trajectory_id"]
    assert gate.coverage(manifest, episodes)["gaps"][0]["distinct"] == 4
    episodes[-1]["variant_id"] = "clean"
    assert not gate.coverage(manifest, episodes)["passed"]
    with pytest.raises(ValueError, match="Repeated seed"):
        gate.coverage(manifest, episodes + [episodes[0]])
    with pytest.raises(ValueError, match="twelve"):
        gate.coverage({"robotwin": ["pick"]}, [])


def test_one_bad_frame_fails_even_with_a_high_mean(gate):
    data = sample("simplerenv")
    data["views"][-1]["instances"]["cup"]["ssim"] = .94
    data["views"][0]["ssim"] = .9
    result = gate.evaluate(data)
    assert not result["passed"] and not result["issues"]
    assert result["whole"]["mean"] > .95 and result["whole"]["below"] == 1
    assert result["target"]["minimum"] == .94 and result["target"]["below"] == 1


def test_hidden_tiny_and_incomplete_overlay(gate):
    data = sample("simplerenv")
    data["views"].pop()
    for i, row in enumerate(data["views"]):
        row["instances"]["cup"].update(windows=0, pixels=i)
    result = gate.evaluate(data)
    assert result["hidden"] == 1 and result["tiny"] == 78
    assert result["target"]["minimum"] is None
    assert result["issues"] == ["missing_view", "target_coverage"]


@pytest.mark.parametrize("change,issue", [
    ({"fallback": True}, "unverified_device"), ({"fused": False}, "missing_fusion"),
    ({"interaction_verified": False}, "unverified_interaction"), ({"motion_verified": False}, "unverified_motion"),
])
def test_unverified_execution(gate, change, issue):
    assert issue in gate.evaluate({**sample(), **change})["issues"]


def test_mismatched_views_are_rejected(gate):
    data = sample()
    data["views"][1].update(state_id="other", pose_id="top", invalid_depth=1, mae=float("nan"))
    assert set(gate.evaluate(data)["issues"]) == {
        "inconsistent_state", "duplicate_close_pose", "invalid_depth", "missing_mae",
    }
