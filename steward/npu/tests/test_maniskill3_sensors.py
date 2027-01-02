"""CPU-only tests for the opt-in ManiSkill RGB-D observation path."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")


@pytest.fixture
def port(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "benchmarks" / "robot_ports"))
    import maniskill3_port as ms

    p = ms.ManiSkill3Port.__new__(ms.ManiSkill3Port)
    p.cameras = {"base": (3, 2)}
    p.renderer_mode = "t4"
    p.show_hidden_visuals = False
    p._ext_renderer = None
    p.calls = []
    p.original = lambda: pytest.fail("unexpected native capture")
    p.params = {}
    p.obs = {"sensor_data": {}}
    for name in ("base", "wrist"):
        p.obs["sensor_data"][name] = {
            "rgb": torch.zeros((1, 2, 3, 3), dtype=torch.uint8),
            "depth": torch.zeros((1, 2, 3, 1), dtype=torch.int16),
        }
        p.params[name] = {"extrinsic_cv": np.eye(4)[None, :3], "intrinsic_cv": np.eye(3)[None]}
    p.u = SimpleNamespace(
        _sensors={n: SimpleNamespace(camera=SimpleNamespace(near=0.02)) for n in p.params},
        gpu_sim_enabled=False, _hidden_objects=[], _get_obs_sensor_data=p.original,
        scene=SimpleNamespace(update_render=lambda **kw: None), get_sensor_params=lambda: p.params,
    )

    def render(views):
        p.calls.append(views)
        return {n: (np.full((2, 3, 3), len(p.calls), np.uint8), np.full((2, 3), 1.2348)) for n in views}

    p._s3_renderer = SimpleNamespace(runtime={}, render_views=render)
    return p


def test_observation_is_batched_and_reused(port):
    port._install_sensor_capture()
    assert set(port.calls[0]) == {"base", "wrist"}
    for _ in range(2):
        rgb, depth = port.image("base")
        assert (rgb == 1).all()
        np.testing.assert_allclose(depth, 1.234)
    assert len(port.calls) == 1
    port.params["wrist"]["extrinsic_cv"][0, 0, 3] = 0.15
    port.obs["sensor_data"] = port.u._get_obs_sensor_data(apply_texture_transforms=True)
    assert port.calls[1]["wrist"]["Twc"][0, 3] == -0.15
    obs = port.obs["sensor_data"]["wrist"]
    assert obs["depth"].shape == (1, 2, 3, 1) and obs["depth"].dtype == torch.int16
    assert obs["rgb"].shape == (1, 2, 3, 3) and obs["rgb"].dtype == torch.uint8
    assert (port.image("base")[0] == 2).all() and len(port.calls) == 2
    port._close_renderer()
    assert port.u._get_obs_sensor_data is port.original


def test_reject_unknown_channel_before_hook(port):
    port.obs["sensor_data"]["wrist"]["seg"] = None
    with pytest.raises(RuntimeError, match="channels"):
        port._install_sensor_capture()
    assert port.u._get_obs_sensor_data is port.original


def test_fail_closed_on_reconfiguration_and_raw_capture(port):
    port._install_sensor_capture()
    with pytest.raises(RuntimeError, match="transformed"):
        port.u._get_obs_sensor_data(False)
    port.u.scene = object()
    with pytest.raises(RuntimeError, match="reconfigured"):
        port.u._get_obs_sensor_data()
    assert len(port.calls) == 1


def test_saturated_position_depth_matches_signed_sensor(port):
    z = np.array([[0., 0.1239, 1.], [32.7675, 32.768, 82.]], dtype=np.float32)
    port._s3_renderer.render_views = lambda views: {
        n: (np.zeros((2, 3, 3), np.uint8), z) for n in views
    }
    port._install_sensor_capture()
    mm = port.obs["sensor_data"]["base"]["depth"][0, ..., 0]
    assert mm.tolist() == [[0, 123, 1000], [32767, -32768, -32768]]


def test_far_plane_follows_sensor_in_t6(port, monkeypatch):
    port.u._sensors["base"].config = SimpleNamespace(shader_pack="minimal", far=10.)
    port.u._sensors["wrist"].camera.far = 100.
    monkeypatch.setenv("STEWARD_RENDER_PIPELINE", "t6")
    port._install_sensor_capture()
    assert port.calls[0]["base"]["far"] == 10.
    assert port.calls[0]["wrist"]["far"] == 100.
    monkeypatch.setenv("STEWARD_RENDER_PIPELINE", "t5")
    assert port._view("base", (3, 2), port.params["base"])["far"] is None


def test_clear_color_follows_each_sensor_shader(port):
    port.u._sensors["base"].config = SimpleNamespace(shader_pack="minimal")
    port.u._sensors["wrist"].config = SimpleNamespace(shader_pack="default")
    port._install_sensor_capture()
    assert port.calls[0]["base"]["black_clear"] is True
    assert port.calls[0]["wrist"]["black_clear"] is False
