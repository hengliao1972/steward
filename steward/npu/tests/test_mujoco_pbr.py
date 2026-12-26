"""CPU reference tests for fixed MuJoCo lights and the fused shader's packed input."""

import json
import math
import unittest
from types import SimpleNamespace

import numpy as np
import pytest

from steward_npu.renderer_tex.mujoco_pbr import _lights, _textures

torch = pytest.importorskip("torch")
from steward_npu.sim_bridge.pbr_shader import _mujoco_falloff, _pack_mujoco_light


def test_cube_faces_and_2d_textures_share_the_export_image_table():
    groups = [list(range(6)), [6], list(range(7, 13)), [13] * 6]
    tex = dict(tri_mode=np.array([2, 1, 2, 2, 0]), tri_tex=np.array([0, 1, 2, 3, -1], np.int16),
               tri_dir=np.tile(np.array([0., 0., -1.]), (5, 3, 1)), tri_uv=np.zeros((5, 3, 2)),
               tex_meta=json.dumps({"textures": [{"slots": g} for g in groups]}))
    tex.update({f"tex_{i}": i for i in range(14)})

    _, slots, images = _textures(tex)

    np.testing.assert_array_equal(slots, [0, 1, 2, 3, -1])
    assert [image[0] for image in images] == [5, 6, 12, 13]


def _spot(**overrides):
    return dict(name="ceiling", active=True, directional=False, type="spot", bodyid=0, mode=0,
                dir_local=[0, 0, -2], pos_local=[0, 0, 2], cutoff_deg=45, exponent=10,
                attenuation=[1, 0, 0], diffuse=[.8, .8, .8], ambient=[.1, .05, 0]) | overrides


def _convert(*lights):
    return _lights({"headlight": {"active": True, "diffuse": [.4] * 3, "ambient": [.1] * 3}, "lights": lights})


def _pack(**overrides):
    lights, _, _ = _convert(_spot(**overrides))
    row = np.zeros(24, np.float32)
    _pack_mujoco_light(row, lights[1])
    return torch.from_numpy(row)


def test_layers_blend_only_visible_pixels_and_restore_materials_on_failure(tmp_path):
    from steward_npu.renderer_tex.mujoco_layers import MujocoLayers

    geo, tex = tmp_path / "pack.npz", tmp_path / "texpack.npz"
    np.savez(geo, tri_geom=[0, 1, 2, 3])
    np.savez(tex, tri_rgba=np.array([[1, 1, 1, a] for a in [.25, 1, 1, 1]], np.float32),
             tri_n=np.tile([0., 0., 1.], (4, 3, 1)), reflector=[1, 0, .5, 0., 0., 0., 0., 0., 1.])
    shader = SimpleNamespace(dev="cpu", num_tris=4, mat_f=torch.ones(4, 24),
                             V=torch.tensor([[0., 0., z] for z in [1., 0., -1., 1.]]),
                             F=torch.arange(4)[:, None].expand(-1, 3), vobj=torch.zeros(4, dtype=torch.long))
    layers = MujocoLayers(shader, geo, tex)
    camera = np.eye(4)
    camera[2, 3] = 2
    rgb = torch.full((1, 4, 3), 100, dtype=torch.uint8)
    args = rgb, torch.tensor([[0, 1, 2, -1]]), np.eye(4)[None], camera

    def draw(eye, drop, mirror):
        assert eye[2, 3] == (-2 if mirror else 2)
        assert drop.tolist() == [True, mirror, mirror, False]
        assert shader.mat_f[0, 0] == (.5 if mirror else 1.)
        assert shader.mat_f[0, 20] == 1.
        return torch.full_like(rgb, 40)

    assert layers.compose(*args, draw)[0, :, 0].tolist() == [55, 140, 100, 100]
    assert torch.all(shader.mat_f == 1)

    def fail(eye, drop, mirror):
        if mirror:
            raise RuntimeError("reflection failed")
        return draw(eye, drop, mirror)

    with pytest.raises(RuntimeError, match="reflection failed"):
        layers.compose(*args, fail)
    assert torch.all(shader.mat_f == 1)


class SpotTests(unittest.TestCase):
    def test_two_spots_keep_local_ambient_out_of_the_headlight(self):
        lights, ambient, head = _convert(_spot(), _spot(), _spot(active=False))
        self.assertTrue(head)
        self.assertEqual([l["type"] for l in lights], ["Directional", "Spot", "Spot"])
        self.assertEqual(ambient, [.1] * 3)
        row = _pack()
        np.testing.assert_allclose(row[8:11], [0, 0, -1])
        np.testing.assert_allclose(row[16:19], [.1, .05, 0])
        self.assertEqual(row[3], 2)
        self.assertEqual(row[7], 10)
        self.assertAlmostEqual(row[11].item(), math.sqrt(.5))
        ld = torch.tensor([[0., 0., 1.], [0., 0., -1.]])
        local = sum(_mujoco_falloff(_pack(), ld, torch.ones(2, 1)) * row[16:19] for _ in range(2))
        np.testing.assert_allclose(local, [[.2, .1, 0], [0, 0, 0]])

    def test_cone_includes_cutoff_and_excludes_the_reverse_direction(self):
        c = math.sqrt(.5)
        ld = torch.tensor([[0., 0., 1.], [.6, 0, .8], [c, 0, c], [.8, 0, .6], [0, 0, -1]])
        d = torch.ones(5, 1)
        np.testing.assert_allclose(_mujoco_falloff(_pack(), ld, d).flatten(),
                                   [1, .8**10, c**10, 0, 0], rtol=1e-6)
        np.testing.assert_allclose(_mujoco_falloff(_pack(exponent=0), ld, d).flatten(), [1, 1, 1, 0, 0])
        np.testing.assert_allclose(_mujoco_falloff(_pack(cutoff_deg=180), ld, d), 1)

    def test_rotated_cone_and_quadratic_attenuation(self):
        ld = torch.tensor([[-1., 0, 0], [0, 0, 1.], [-1., 0, 0]])
        d = torch.tensor([[1.], [1.], [2.]])
        row = _pack(dir_local=[1, 0, 0], attenuation=[1, 2, 3])
        np.testing.assert_allclose(_mujoco_falloff(row, ld, d).flatten(), [1/6, 0, 1/17])
        point = _pack(type="point", attenuation=[1, 2, 3])
        np.testing.assert_allclose(_mujoco_falloff(point, ld, d).flatten(), [1/6, 1/6, 1/17])

    def test_unsupported_and_invalid_lights_fail_before_launch(self):
        for change in (dict(mode=1), dict(bodyid=1), dict(type="image"), dict(dir_local=[0]*3),
                       dict(attenuation=[0]*3), dict(attenuation=[-1, 0, 0]), dict(cutoff_deg=100),
                       dict(exponent=129), dict(exponent=float("nan"))):
            with self.subTest(change=change), self.assertRaises(ValueError):
                _pack(**change)


def test_shadow_depth_uses_pixel_centers_and_does_not_occlude_outside_frustum():
    from steward_npu.renderer_tex.mujoco_shadows import visible

    depths = torch.tensor([[1., 1., 2., 2., 3., 3.]])
    shadow = torch.ones(6, 6)
    shadow[3, 3] = 2.
    shadow[3, 4] = 0.
    lit = visible(depths, np.eye(4), (1., 1., 3., .5), np.eye(4), 1., shadow, 1.)
    assert lit.tolist() == [[True, True, False, True, True, True]]


def test_shadow_light_isolation_and_restoration_after_draw_failure():
    from steward_npu.renderer_tex.mujoco_shadows import ShadowPasses

    shader = SimpleNamespace(dev="cpu", lights_tensor=torch.ones(3, 24), ambient4=torch.ones(4),
                             mat_f=torch.ones(1, 24), num_tris=1)
    lamp = _spot(castshadow=True, directional=True, ambient=[.25] * 3)
    settings = dict(quality=dict(shadowsize=8), stat=dict(extent=1.), headlight=dict(active=True),
                    lights=[lamp, lamp], map=dict(shadowclip=1.))
    effect = ShadowPasses(shader, settings)
    effect.maps = [torch.ones(8, 8) * 100, torch.ones(8, 8)]
    image = SimpleNamespace(depth_raw_bits=torch.ones(1, 1).view(torch.int32),
                            triangle_raw=torch.zeros(1, 1))
    seen = []

    def draw():
        seen.append(shader.lights_tensor[:, 0].tolist())
        return torch.ones(1, 1, 3) * (10 * len(seen))

    args = (image, np.eye(4), (1., 1., .5, .5))
    rgb = effect.apply(*args, draw, [])
    assert seen == [[1., 0., 0.], [0., 1., 0.], [0., 0., 1.]]
    assert rgb.tolist() == [[[30, 30, 30]]]

    def interrupted():
        raise RuntimeError("draw failed")

    with pytest.raises(RuntimeError, match="draw failed"):
        effect.apply(*args, interrupted, [])
    for tensor in (shader.lights_tensor, shader.ambient4, shader.mat_f):
        assert torch.all(tensor == 1)


def test_shadow_cache_tracks_pose_changes_and_owns_each_light_map(monkeypatch):
    import sys
    from steward_npu.renderer_tex.mujoco_shadows import ShadowPasses

    monkeypatch.setitem(sys.modules, "proxy2real_render.scene",
                        SimpleNamespace(CameraView=lambda *a, **kw: kw, Frame=lambda *args: args))
    lamp = _spot(castshadow=True)
    settings = dict(quality=dict(shadowsize=8), stat=dict(extent=1.), headlight=dict(active=False),
                    lights=[lamp, lamp], map=dict(shadowscale=1., znear=.01))
    effect = ShadowPasses(SimpleNamespace(dev="cpu"), settings)
    buf = torch.zeros(8, 8)

    def render_shadow(frame):
        buf.add_(1)
        return SimpleNamespace(depth_raw_bits=buf.view(torch.int32))

    renderer = SimpleNamespace(prepare_views=lambda frame: frame, render_shadow=render_shadow)
    poses = np.eye(4)[None]
    effect.update(renderer, poses)
    effect.update(renderer, poses)
    assert [d[0, 0].item() for d in effect.maps] == [1, 2]
    poses[0, 0, 3] += .01
    effect.update(renderer, poses)
    assert [d[0, 0].item() for d in effect.maps] == [3, 4]
