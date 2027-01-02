"""Concise unit tests for `steward_npu.sim_bridge` (SceneCache, SHM IPC, SceneSnapshot, DeferredPBRShader)."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import threading
from types import SimpleNamespace

import numpy as np
import pytest

from steward_npu.sim_bridge import SceneCache, SceneSnapshot, ShmFrameBuffer, ShmWriterCache


def _make_snapshot() -> SceneSnapshot:
    return SceneSnapshot(
        entities=[{"name": "cube", "tris": 1, "kind": "actor", "sim_id": 0, "vis_types": ["Box"]}],
        V=np.array([[-0.5, -0.5, 0.0], [0.5, -0.5, 0.0], [0.0, 0.5, 0.0]], np.float32),
        F=np.array([[0, 1, 2]], np.int32),
        vobj=np.array([0, 0, 0], np.int32),
        tri_obj=np.array([0], np.int32),
        base=np.array([[0.7, 0.2, 0.2, 1.0]], np.float32),
        uv=np.array([[[0.0, 0.0], [1.0, 0.0], [0.5, 1.0]]], np.float32),
        cn=np.broadcast_to(np.array([[[0.0, 0.0, 1.0]]], np.float32), (1, 3, 3)).copy(),
        tb=np.array([-1], np.int16),
        tr=np.array([-1], np.int16),
        tm=np.array([-1], np.int16),
        tn=np.array([-1], np.int16),
        te=np.array([-1], np.int16),
        rough=np.array([0.4], np.float32),
        metal=np.array([0.1], np.float32),
        spec=np.array([0.5], np.float32),
        emis=np.zeros((1, 3), np.float32),
        lights=[{"type": "RenderDirectionalLightComponent", "color": [1.5, 1.5, 1.5],
                 "direction_world": [0.0, 0.0, -1.0], "position_world": [0.0, 0.0, 0.0]}],
        ambient=[0.2, 0.2, 0.2],
    )


def test_scene_cache_lifecycle_sibling_isolation_and_refresh(tmp_path: Path) -> None:
    snap = _make_snapshot()
    snap.validate()
    cache = SceneCache(tmp_path / "cache")
    K, Twc = np.eye(3, dtype=np.float64), np.eye(4, dtype=np.float64)

    p1, s1, ep1, k1, hit1 = cache.get_or_write(
        snap, task="t1", name="ep0", cam_name="head", width=32, height=24, K=K, cam2world_cv=Twc, include_lit=False,
    )
    assert hit1 is False and not (s1 / "t1" / "lit_extra.npz").is_file()

    # Include lit produces distinct key and writes lit_extra.npz + meta_base.json.
    p2, s2, ep2, k2, hit2 = cache.get_or_write(
        snap, task="t1", name="ep0", cam_name="head", width=32, height=24, K=K, cam2world_cv=Twc, include_lit=True,
    )
    assert hit2 is False and k2 != k1 and (s2 / "t1" / "lit_extra.npz").is_file()

    # Sibling episode reuses static geometry without wiping ep0; refresh_episode materializes isolated worker slot.
    new_pose = np.array([[0.25, -0.1, 0.5, 1.0, 0.0, 0.0, 0.0]], dtype=np.float64)
    ref = cache.refresh_episode(
        k2, task="t1", name="ep_worker1", include_lit=True, poses=new_pose,
        cam_name="head", width=64, height=48, K=K, cam2world_cv=Twc,
    )
    assert ref is not None
    p3, _, ep3, _, hit3 = ref
    assert hit3 is True and (p2 / ep2 / "meta.json").is_file() and (p3 / ep3 / "meta.json").is_file()
    np.testing.assert_allclose(np.load(p3 / ep3 / "ent_pose.npy")[0], new_pose, atol=1e-5)

    # Geometry mutation invalidates fingerprint.
    snap.V[0, 0] += 0.25
    _, _, _, k4, hit4 = cache.get_or_write(
        snap, task="t1", name="ep0", cam_name="head", width=32, height=24, K=K, cam2world_cv=Twc, include_lit=True,
    )
    assert hit4 is False and k4 != k2


def test_shm_frame_buffer_roundtrip_lru_and_bounds() -> None:
    buf = ShmFrameBuffer()
    writer = ShmWriterCache(max_blocks=2)
    extra = [ShmFrameBuffer(), ShmFrameBuffer()]
    try:
        shm_name, layout = buf.ensure_layout({"head": {"H": 16, "W": 24}})
        rgb = np.arange(16 * 24 * 3, dtype=np.uint8).reshape(16, 24, 3)
        dep = np.linspace(0.1, 2.5, 16 * 24, dtype=np.float32).reshape(16, 24)
        writer.write_frame(shm_name, layout["head"][2], layout["head"][3], rgb, dep, 16, 24)
        out = buf.read_frames(layout)
        np.testing.assert_array_equal(out["head"][0], rgb)
        np.testing.assert_array_equal(out["head"][1], dep)

        # LRU eviction bounds open handles and rejects invalid dimensions.
        for b in extra:
            n, _ = b.ensure_layout({"c": {"H": 8, "W": 8}})
            writer.attach(n)
        assert len(writer._blocks) == 2
        with pytest.raises(ValueError):
            buf.ensure_layout({"bad": {"H": 0, "W": 8}})
    finally:
        writer.close()
        buf.close()
        for b in extra:
            b.close()


def test_scene_snapshot_validation_rejects_bad_inputs() -> None:
    snap = _make_snapshot()
    snap.validate()
    bad = _make_snapshot()
    bad.F = np.array([[0, 1, 99]], np.int32)
    with pytest.raises(ValueError, match="out of range"):
        bad.validate()


def test_deferred_pbr_shader_and_3x3_pcf_shadows(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    from steward_npu.sim_bridge import DeferredPBRShader, build_directional_shadow_camera

    snap = _make_snapshot()
    cache = SceneCache(tmp_path / "pbr_cache")
    pairs, scenes, ep_id, _, _ = cache.get_or_write(
        snap, task="pbr", name="ep0", cam_name="head",
        width=16, height=16, K=np.eye(3), cam2world_cv=np.eye(4), include_lit=True,
    )
    shader = DeferredPBRShader(pairs / ep_id / "pack.npz", scenes / "pbr", device="cpu")
    H, W = 16, 16
    poses = np.eye(4, dtype=np.float32)[None]
    Twc = np.eye(4, dtype=np.float32)
    Twc[:3, 1] *= -1.0
    Twc[:3, 2] *= -1.0
    Twc[:3, 3] = [0.0, 0.0, 1.5]
    K = ((20.0, 20.0, 8.0, 8.0),)
    z = torch.full((1, H, W), 1.5, dtype=torch.float32)
    tid = torch.zeros((1, H, W), dtype=torch.int32)

    # Unshadowed shading + float64 depth preservation + zero-hit background handling.
    rgb_lit, dep = shader.shade_batch(z, tid, poses, Twc[None], K, H, W)
    assert rgb_lit.shape == (1, H, W, 3) and int(rgb_lit[..., 0].max()) > 100
    assert float(dep.mean()) == pytest.approx(1.5, abs=1e-5)
    assert torch.allclose(
        DeferredPBRShader.depth_bits_to_float(torch.tensor([0.5, 1.25], dtype=torch.float64)),
        torch.tensor([0.5, 1.25], dtype=torch.float32),
    )
    tid_miss = torch.full((1, H, W), np.iinfo(np.int32).max, dtype=torch.int32)
    rgb0, dep0 = shader.shade_batch(z, tid_miss, poses, Twc[None], K, H, W)
    assert int(rgb0.sum()) == 0 and float(dep0.sum()) == 0.0

    # Directional 3x3 PCF shadow map darkens occluded pixels and matches unshadowed when far/disabled.
    _, _, _, lvp = build_directional_shadow_camera([0.0, 0.0, -1.0], [0.0, 0.0, 0.0], half_extent=2.0, shadow_size=32)
    sm_far = torch.full((32, 32), 1e6, dtype=torch.float32)
    sm_occ = torch.full((32, 32), 99.0, dtype=torch.float32)
    rgb_far, _ = shader.shade_batch(z, tid, poses, Twc[None], K, H, W, shadow_map=sm_far, light_vp=lvp)
    rgb_occ, _ = shader.shade_batch(z, tid, poses, Twc[None], K, H, W, shadow_map=sm_occ, light_vp=lvp, shadow_bias=0.004)
    assert torch.equal(rgb_lit, rgb_far)
    assert float(rgb_occ.float().mean()) < float(rgb_lit.float().mean()) - 10.0


def test_two_spots_modulate_after_clamping_without_affecting_depth(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    from steward_npu.sim_bridge import DeferredPBRShader

    snap = _make_snapshot()
    snap.ambient = [0., 0., 0.]
    snap.metal[:] = snap.spec[:] = 0.
    snap.base[:] = 1.
    snap.tb[:] = 0
    snap.textures = [(np.full((4, 4, 3), 128, np.uint8), None, False, 1)]
    light = dict(type="Spot", color=[.75 * np.pi, .25 * np.pi, 0.], position_world=[0., 0., 1.],
                 direction_world=[0., 0., -1.], exponent=10, cutoff_deg=10, ambient=[0., 0., 0.],
                 mujoco_attenuation=[1., 0., 0.])
    snap.lights = [light, light.copy()]
    pairs, scenes, ep, _, _ = SceneCache(tmp_path).get_or_write(
        snap, task="mj", name="spots", cam_name="front", width=3, height=1,
        K=np.eye(3), cam2world_cv=np.eye(4), include_lit=True)
    shader = DeferredPBRShader(pairs / ep / "pack.npz", scenes / "mj", "cpu", mujoco_modulate=True)
    assert shader.lights_tensor.shape == (16, 24)
    assert shader.feature_flags == 97
    resident = DeferredPBRShader(None, snap, "cpu", mujoco_modulate=True)
    assert resident.feature_flags == shader.feature_flags
    for attr in ("V", "F", "mat_f", "tri_meta", "lights_tensor", "buf4", "mip_meta"):
        assert torch.equal(getattr(resident, attr), getattr(shader, attr)), attr
    cam = np.diag([1., -1., -1., 1.])
    cam[2, 3] = 1
    z = torch.ones((1, 1, 3))
    rgb, depth = shader.shade_batch(z, torch.zeros_like(z, dtype=torch.int32), np.eye(4)[None],
                                    cam[None], ((4., 4., 1.5, .5),), 1, 3)
    assert rgb.tolist() == [[[[0, 0, 0], [128, 64, 0], [0, 0, 0]]]]
    assert torch.equal(depth, z)
    assert shader.ascendc_batches == 0


def test_gouraud_clamps_before_interpolation_and_uses_light_specular(tmp_path: Path):
    torch = pytest.importorskip("torch")
    from steward_npu.sim_bridge import DeferredPBRShader

    snap = _make_snapshot()
    snap.base[:] = 1
    snap.ambient = [0., 0., 0.]
    snap.rough[:] = 0.
    snap.cn[0, :2] *= -1  # only the third corner sees the directional light
    snap.lights[0].update(color=[2., 0., 0.], mujoco_specular=[0., 1., 0.])
    pairs, scenes, ep, _, _ = SceneCache(tmp_path).get_or_write(
        snap, task="mj", name="gl", cam_name="front", width=1, height=1,
        K=np.eye(3), cam2world_cv=np.eye(4), include_lit=True)
    shader = DeferredPBRShader(pairs / ep / "pack.npz", scenes / "mj", "cpu", mujoco_gouraud=True)
    assert shader.feature_flags == 224
    cam = np.diag([1., -1., -1., 1.])
    cam[2, 3] = 1
    z = torch.ones((1, 1, 1))
    args = z, torch.zeros_like(z, dtype=torch.int32), np.eye(4)[None], cam[None], ((1., 1., .5, .5),), 1, 1
    rgb, depth = shader.shade_batch(*args)
    assert rgb.tolist() == [[[[128, 64, 0]]]]
    assert torch.equal(z, depth)
    shader.mat_f[:, 18] = 1.
    assert shader.shade_batch(*args)[0][0, 0, 0, 1] < 5
    with pytest.raises(ValueError, match="shadow"):
        shader.shade_batch(*args, shadow_map=z)
    shader.close()


def test_gouraud_keeps_constant_texture_coordinates_at_a_snapped_edge(tmp_path: Path):
    torch = pytest.importorskip("torch")
    from steward_npu.sim_bridge import DeferredPBRShader

    snap = _make_snapshot()
    # At unit focal length the long edge rounds to the pixel center on the GL8 grid.
    # Unsnapped weights there are (-0.02, 0.51, 0.51).
    snap.V[:] = [[0., -.051, 0.], [.5, -.001, 0.], [-.5, -.001, 0.]]
    snap.uv[:] = [.5, .5]
    snap.base[:] = 1.
    snap.ambient = [1., 1., 1.]
    snap.lights = []
    snap.tb[:] = 0
    atlas = np.full((8, 256, 3), 224, np.uint8)
    atlas[:, 127:129] = 32
    snap.textures = [(atlas, None, False, 1)]
    pairs, scenes, ep, _, _ = SceneCache(tmp_path).get_or_write(
        snap, task="mj", name="edge", cam_name="front", width=1, height=1,
        K=np.eye(3), cam2world_cv=np.eye(4), include_lit=True)
    shader = DeferredPBRShader(pairs / ep / "pack.npz", scenes / "mj", "cpu", mujoco_gouraud=True)
    try:
        cam = np.diag([1., -1., -1., 1.])
        cam[2, 3] = 1
        z = torch.ones((1, 1, 1))
        rgb, depth = shader.shade_batch(z, torch.zeros_like(z, dtype=torch.int32), np.eye(4)[None],
                                        cam[None], ((1., 1., .5, .5),), 1, 1)
        assert rgb.tolist() == [[[[32, 32, 32]]]]
        assert torch.equal(depth, z)
    finally:
        shader.close()


def test_gouraud_filters_odd_textures_at_lower_mip_levels(tmp_path: Path):
    pytest.importorskip("torch")
    from steward_npu.sim_bridge import DeferredPBRShader

    snap = _make_snapshot()
    snap.lights = []
    snap.tb[:] = 0
    snap.textures = [(np.full((255, 255, 3), 128, np.uint8), None, False, 12)]
    pairs, scenes, ep, _, _ = SceneCache(tmp_path).get_or_write(
        snap, task="mj", name="odd", cam_name="front", width=1, height=1,
        K=np.eye(3), cam2world_cv=np.eye(4), include_lit=True)
    shader = DeferredPBRShader(pairs / ep / "pack.npz", scenes / "mj", "cpu", mujoco_gouraud=True)
    assert shader.max_levels == 8
    assert shader.mip_meta[:, 0].tolist() == [255, 127, 63, 31, 15, 7, 3, 1]
    shader.close()


def test_sapien_renderer_serializes_concurrent_render_views(monkeypatch) -> None:
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "benchmarks" / "robot_ports"))
    import sapien3_renderer as renderer_module

    first_read = threading.Event()
    second_progress = threading.Event()
    renderer = renderer_module.Sapien3Renderer.__new__(renderer_module.Sapien3Renderer)
    renderer.mode = "tex_lit"
    renderer._owner_pid = os.getpid()
    renderer._proc = object()
    renderer._resident = True
    renderer.runtime = {"using_ascendc": True, "shadows_active": False}
    renderer._request_timeout = 5
    renderer._scene_key = "scene"
    renderer._load_req = {}
    renderer._private_ep_dir = None
    renderer.shadows = False
    renderer.shadow_size = 0
    renderer.shadow_bias = 0
    renderer.shadow_strength = 0
    renderer.shadow_half_extent = 0
    renderer.export = SimpleNamespace(poses=lambda: np.zeros((0, 7)))
    lock = threading.RLock()
    second_thread = None
    rgb = np.zeros((2, 3, 3), np.uint8)
    depth = np.zeros((2, 3), np.float32)

    class ObservedLock:
        def __enter__(self):
            if threading.current_thread() is second_thread:
                second_progress.set()
            lock.acquire()

        def __exit__(self, *_exc):
            lock.release()

    renderer._render_lock = ObservedLock()

    def read_with_overlap(_layout):
        if threading.current_thread() is not second_thread:
            first_read.set()
            assert second_progress.wait(5)
        return {"cam": (rgb.copy(), depth.copy())}

    renderer._shm = SimpleNamespace(
        ensure_layout=lambda _views: ("mock_segment", {"cam": (2, 3, 0, 64)}),
        read_frames=read_with_overlap,
        close=lambda: None,
    )

    def request(_proc, msg, _timeout):
        val = msg["views"]["cam"]["marker"]
        rgb.fill(val)
        depth.fill(val)
        if val == 2:
            second_progress.set()
        return {"ok": True, "using_ascendc": val == 1, "shadows_active": val == 2}

    def render(marker):
        nonlocal second_thread
        if marker == 2:
            second_thread = threading.current_thread()
        return renderer.render_views({"cam": {"H": 2, "W": 3, "marker": marker}})["cam"]

    monkeypatch.setattr(renderer_module, "_request", request)
    try:
        with ThreadPoolExecutor(max_workers=2) as pool:
            first = pool.submit(render, 1)
            assert first_read.wait(5)
            second = pool.submit(render, 2)
            for val, fut in enumerate((first, second), 1):
                got_rgb, got_dep = fut.result(timeout=5)
                np.testing.assert_array_equal(got_rgb, np.full((2, 3, 3), val))
                np.testing.assert_array_equal(got_dep, np.full((2, 3), val))
            assert renderer.runtime == {
                "using_ascendc": False, "shadows_active": True, "ascendc_captures": 1, "other_captures": 1,
            }
    finally:
        renderer.close()
