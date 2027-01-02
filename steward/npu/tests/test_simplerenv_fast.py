"""Check the per-episode SimplerEnv fast path without a card or a SAPIEN runtime."""

import importlib.util
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock

import numpy as np
import pytest

MODULES = Path(__file__).resolve().parents[2] / "benchmarks" / "simplerenv" / "npu_renderer"


def module(name):
    spec = importlib.util.spec_from_file_location(name, MODULES / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_visual_quaternion_is_not_renormalized():
    pytest.importorskip("transforms3d")
    pmat = module("_geometry").pmat
    pose = NS(p=[0, 0, 0], q=np.array([0.707, 0.707, 0, 0], dtype=np.float32))
    np.testing.assert_allclose(pmat(pose)[2, 2], 0, atol=1e-6)
    transformed = pmat(pose, visual=True) @ [0, 0.8875, 2.83, 1]
    np.testing.assert_allclose(transformed, [0, -2.82888, 0.888086, 1], atol=2e-5)


@pytest.mark.parametrize("target_id", [4, 300])
def test_background_overlay_and_rgbd_cache(target_id):
    cv2 = pytest.importorskip("cv2")
    adapter = module("_rgbd")
    robot = NS(get_links=lambda: [NS(id=2)])
    drawer = NS(name="drawer", get_links=lambda: [NS(id=5)])
    hidden = NS(name="excluded", get_links=lambda: [NS(id=6)])
    cameras = {k: NS(camera=NS(width=3, height=2), texture_names=["Color", "Position", "Segmentation"])
               for k in ("policy", "other")}
    photo = np.arange(36).reshape(3, 4, 3) / 255
    sim = NS(_scene=NS(get_all_articulations=lambda: [robot, drawer, hidden]), _cameras=cameras,
             _obs_mode="image", rgb_overlay_mode="background", rgb_overlay_img=photo,
             rgb_overlay_cameras=["policy"], rgb_always_overlay_objects=["excluded"], agent=NS(robot=robot),
             get_actors=lambda: [NS(name="arena", id=3), NS(name="object", id=target_id)],
             update_render=Mock(), _get_obs_agent=lambda: 7, _get_obs_extra=lambda: 8, get_camera_params=lambda: 9)
    actor = np.array([[0, 2, 3], [target_id, 5, 6]], dtype=np.int32)
    rgb = np.full((2, 3, 3), 150, np.uint8)
    depth = np.ones((2, 3), np.float32)
    renderer = NS(render=Mock(return_value=(rgb, depth, actor)), actor_ids=np.unique(actor))
    fast = adapter.FastRGBD(sim, renderer)
    obs = fast()
    assert (obs["agent"], obs["extra"], obs["camera_param"]) == (7, 8, 9)
    assert renderer.render.call_count == 2
    sim.update_render.assert_called_once()
    policy = obs["image"]["policy"]
    background = cv2.resize(photo, (3, 2)).astype(np.float32)
    expected = np.where(np.isin(actor, [2, target_id, 5])[..., None], rgb / np.float32(255), background)
    np.testing.assert_array_equal(policy["rgb"], (expected * 255).astype(np.uint8))
    np.testing.assert_array_equal(policy["Segmentation"][..., 1], actor)
    np.testing.assert_array_equal(policy["depth"], depth[..., None])
    np.testing.assert_array_equal(obs["image"]["other"]["rgb"], rgb)
    assert policy["Segmentation"].dtype == np.uint32
    policy["rgb"].fill(0)
    policy["depth"].fill(0)
    np.testing.assert_array_equal(fast()["image"]["policy"]["rgb"], (expected * 255).astype(np.uint8))
    assert depth.min() == 1 and rgb.min() == 150
    sim.rgb_overlay_img = photo.copy()
    with pytest.raises(RuntimeError):
        fast()
    sim.rgb_overlay_mode = "debug"
    with pytest.raises(ValueError):
        adapter.FastRGBD(sim, renderer)

def test_shared_planes_are_snapshots_and_require_matching_responses():
    from io import BytesIO

    api = module("_bridge")
    b = api.Bridge.__new__(api.Bridge)
    b.cameras = ("test",)
    b.pending = None
    b.height, b.width = 1, 1
    b.lengths = (3, 4, 2)
    b.worker = NS(stdin=BytesIO(), stdout=BytesIO())

    class Buffer(BytesIO):
        def __len__(self):
            return self.getbuffer().nbytes

    b.buffer = Buffer(bytes([23, 24, 25]) + np.float32(1.5).tobytes() + np.int16(42).tobytes())
    poses = np.zeros((1, 7))

    def respond(index, size=9):
        stream = b.worker.stdout = BytesIO()
        api.send_message(stream, dict(episode=0, index=index, frame_bytes=size, timing={}))
        stream.seek(0)
        return b.receive()

    with pytest.raises(RuntimeError):
        b.receive()
    b.submit(0, 2, poses, {})
    with pytest.raises(RuntimeError):
        b.submit(0, 3, poses, {})
    with pytest.raises(RuntimeError):
        respond(3)
    with pytest.raises(ValueError):
        respond(2, 8)
    frames, _ = respond(2)
    b.buffer.seek(0)
    b.buffer.write(bytes(9))
    rgb, depth, seg = frames[0]
    assert rgb.tolist() == [[[23, 24, 25]]]
    assert depth.item() == 1.5 and seg.item() == 42
    b.submit(0, 3, poses, {})
    assert respond(3)[0][0][1].item() == 0.0
