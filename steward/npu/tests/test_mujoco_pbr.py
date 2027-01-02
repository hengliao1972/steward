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

    def masked(eye, drop, mirror, needed):
        assert needed.tolist() == [[not mirror, mirror, False, False]]
        return draw(eye, drop, mirror).masked_fill(~needed[..., None], 0)

    assert torch.equal(layers.compose(*args, draw), layers.compose(*args, masked, mask_layers=True))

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
                    lights=[lamp, lamp], map=dict(shadowclip=1., znear=.01))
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


def test_repeated_faces_require_identical_winding_and_geom():
    from steward_npu.renderer_tex.mujoco_shadows import _face_counts

    vertices = np.array([[0, 1, 2], [0, 2, 1], [0, 1, 2], [0, 1, 2]])
    np.testing.assert_array_equal(_face_counts(vertices, np.array([3, 3, 3, 4])), [2, 1, 2, 1])


def test_directional_frustum_starts_at_light_and_bias_only_covers_nearby_depth():
    from steward_npu.renderer_tex.mujoco_shadows import shadow_camera, visible

    settings = dict(stat=dict(extent=2.), map=dict(znear=.01, shadowclip=1.))
    matrix, _, near = shadow_camera(_spot(directional=True), settings, 64)
    assert near == pytest.approx(100.02)
    assert np.isfinite(matrix).all()
    surface = torch.ones(8, 8)
    depths = torch.tensor([[.9, 1.002, 1.1]])
    rays = (1., 1., 1.5, .5)
    mask = visible(depths, np.eye(4), rays, np.eye(4), 1., surface, 1., near=.95, bias=.005)
    assert mask.tolist() == [[True, True, False]]


def test_directional_shadow_clips_occluders_and_receivers_without_room_bias(monkeypatch):
    import sys
    from steward_npu.renderer_tex.mujoco_shadows import ShadowPasses

    monkeypatch.setitem(sys.modules, "proxy2real_render.scene",
                        SimpleNamespace(CameraView=lambda *a, **kw: kw, Frame=lambda *args: args))
    lamp = _spot(castshadow=True, directional=True)
    settings = dict(quality=dict(shadowsize=8), stat=dict(extent=2.), headlight=dict(active=False),
                    lights=[lamp], map=dict(shadowclip=1., znear=.01))
    shader = SimpleNamespace(dev="cpu", lights_tensor=torch.ones(1, 24), ambient4=torch.ones(4),
                             mat_f=torch.ones(1, 24), num_tris=1)
    effect = ShadowPasses(shader, settings)

    def shadow(frame):
        assert frame[2][0]["near"] == pytest.approx(100.02)
        return SimpleNamespace(depth_raw_bits=torch.full((8, 8), 99.).view(torch.int32))

    renderer = SimpleNamespace(prepare_views=lambda frame: frame, render_shadow=shadow)
    effect.update(renderer, np.eye(4)[None])
    image = SimpleNamespace(depth_raw_bits=torch.tensor([[100., 100.03]]).view(torch.int32),
                            triangle_raw=torch.zeros((1, 2), dtype=torch.int32))
    view = effect.casters[0][2]
    rgb = effect.apply(image, view, (500., 500., 1., .5), lambda: torch.full((1, 2, 3), 10), [])
    assert rgb.tolist() == [[[20, 20, 20], [10, 10, 10]]]


def test_room_counts_affect_only_the_additive_pass(tmp_path):
    from steward_npu.renderer_tex.mujoco_shadows import ShadowPasses

    shader = SimpleNamespace(dev="cpu", lights_tensor=torch.ones(2, 24), ambient4=torch.ones(4),
                             mat_f=torch.ones(3, 24), num_tris=3)
    lamp = _spot(castshadow=True, directional=True)
    settings = dict(quality=dict(shadowsize=64), stat=dict(extent=1.), headlight=dict(active=True),
                    lights=[lamp], map=dict(shadowclip=1., znear=.001))
    pack = tmp_path / "faces.npz"
    np.savez(pack, F=[[0, 1, 2], [0, 1, 2], [0, 1, 3]], tri_geom=[0, 0, 0])
    effect = ShadowPasses(shader, settings, room_geometry=pack)
    effect.maps = [torch.zeros(64, 64)]
    image = SimpleNamespace(depth_raw_bits=torch.ones(1, 2).view(torch.int32),
                            triangle_raw=torch.tensor([[0, 2]]))
    rgb = effect.apply(image, np.eye(4), (1., 1., 1., .5), lambda: torch.full((1, 2, 3), 10), [])
    assert rgb.tolist() == [[[30, 30, 30], [20, 20, 20]]]


def _room_triangles(material, alpha):
    from steward_npu.renderer_tex.mujoco_shadows import _RoomDraws

    n = len(material)
    vertices = np.tile(np.eye(3), (n, 1))
    vertices[3, 1] = -2e-10
    pack = dict(V=vertices, F=np.arange(3 * n).reshape(n, 3),
                tri_geom=np.arange(n), tri_obj=np.arange(n))
    if n > 2:
        pack["F"][2] = pack["F"][2, ::-1]
    return _RoomDraws(pack, np.array(material), np.array(alpha, np.float32))


def test_room_light_counts_track_pose_material_and_winding():
    draws = _room_triangles([8, 8, 8, 9, -1, -1], [1.] * 6)
    poses = np.tile(np.eye(4), (6, 1, 1))
    poses[1, 1, 3] = -0.
    light, opacity = draws.weights(poses)
    np.testing.assert_array_equal(light, [2, 2, 1, 1, 1, 1])
    np.testing.assert_array_equal(opacity, np.ones(6))
    poses[:, 0, 3] += .5
    assert draws.weights(poses) is None
    poses[1, 0, 3] += .001
    np.testing.assert_array_equal(draws.weights(poses)[0], np.ones(6))
    poses[1] = poses[0]
    np.testing.assert_array_equal(draws.weights(poses)[0], light)


def test_room_shells_blend_both_sides_without_multiplying_light():
    draws = _room_triangles([2, 2, 3], [.1, .1, .5])
    light, opacity = draws.weights(np.tile(np.eye(4), (3, 1, 1)))
    np.testing.assert_array_equal(light, np.ones(3))
    np.testing.assert_allclose(opacity, [1 - .9 ** 4, 1 - .9 ** 4, .75], atol=1e-6)


def test_room_blend_changes_only_foreground_opacity():
    from steward_npu.renderer_tex.mujoco_layers import MujocoLayers

    layer = SimpleNamespace(alpha=torch.tensor([.5, 1.]), reflector=None, shader=SimpleNamespace(num_tris=2))
    rgb = torch.full((1, 3, 3), 100, dtype=torch.uint8)
    triangle = torch.tensor([[0, 1, -1]])
    masks = []

    def draw(camera, drop, reflected):
        masks.append(drop.tolist())
        return torch.zeros_like(rgb)

    args = (layer, rgb, triangle, None, None, draw)
    weighted = MujocoLayers.compose(*args, opacity_override=torch.tensor([.75, 1.]))
    regular = MujocoLayers.compose(*args)
    assert weighted[0, :, 0].tolist() == [75, 100, 100]
    assert regular[0, :, 0].tolist() == [50, 100, 100]
    assert masks == [[True, False]] * 2


def test_coplanar_cube_triangles_share_a_projection_without_changing_other_faces():
    from steward_npu.renderer_tex.mujoco_gl import _bake_cross_faces

    a, b, c, d = [[x, y, .25] for x, y in [(-1, -1), (-1, 1), (1, 1), (1, -1)]]
    cross = [a, b, c]
    directions = np.array([cross, [a, c, d], cross, cross, [a, b, [0, 0, .25]], [a, a, a]])
    groups = [{"slots": [0]*6}, {"slots": list(range(6))}]
    tex = dict(tri_dir=directions.copy(), tri_mode=np.full(6, 2), tri_tex=np.array([0, 0, -1, 1, 0, 0]),
               tri_uv=np.zeros((6, 3, 2)), tex_0=np.arange(16).reshape(4, 4),
               tex_meta=json.dumps(dict(textures=groups, n_images=6)))
    _bake_cross_faces(tex, resolution=16)
    np.testing.assert_array_equal(tex["tri_mode"], [1, 1, 2, 2, 2, 2])
    np.testing.assert_array_equal(tex["tri_tex"], [2, 2, -1, 1, 0, 0])
    np.testing.assert_array_equal(tex["tri_dir"], directions)
    np.testing.assert_array_equal(tex["tri_uv"][0, [0, 2]], tex["tri_uv"][1, :2])
    assert json.loads(str(tex["tex_meta"]))["n_images"] == 7
    assert tex["tex_6"].shape == (16, 16)
    _bake_cross_faces(tex, resolution=16)
    assert "tex_7" not in tex


def test_cube_plane_samples_the_dominant_face_per_pixel():
    from steward_npu.renderer_tex.mujoco_gl import _cube_plane

    pixels = np.arange(16).reshape(4, 4)
    result = _cube_plane(pixels, 2, [0, 1], [-1.5]*2, [3.]*2, (0., 0., .75), 3)
    np.testing.assert_array_equal(result[1], [11, 10, 8])
    np.testing.assert_array_equal(result[:, 1], [2, 10, 14])


def test_shell_opacity_matches_two_blends_and_leaves_source_unchanged():
    from steward_npu.renderer_tex.mujoco_pbr import _shell_opacity

    alpha = torch.tensor([0., .5, .75, .8, 1.])
    before = alpha.clone()
    blended = torch.lerp(torch.lerp(torch.ones_like(alpha), torch.zeros_like(alpha), alpha),
                         torch.zeros_like(alpha), alpha)
    torch.testing.assert_close(1. - _shell_opacity(alpha), blended)
    torch.testing.assert_close(alpha, before)


def test_room_msaa_keeps_directional_clip_plane_and_footprint():
    from steward_npu.renderer_tex.mujoco_shadows import shadow_camera

    settings = dict(stat=dict(extent=2.), map=dict(znear=.01, shadowclip=1.))
    light = _spot(directional=True)
    before, f0, z0 = shadow_camera(light, settings, 64)
    after, f1, z1 = shadow_camera(light, settings, 64, room_msaa4=True)
    assert f1 > f0
    assert f1 / (z1 - .02) == pytest.approx(f0 / (z0 - .02))
    np.testing.assert_allclose(before[:3, 3] + z0 * before[:3, 2],
                               after[:3, 3] + z1 * after[:3, 2], atol=1e-6)


def test_shadow_batch_projects_each_sample_from_its_own_principal_point():
    from steward_npu.renderer_tex.mujoco_shadows import visible

    z = torch.ones(4, 3, 5)
    rays = tuple((1., 1., 2.5 + a, 1.5 + b) for a, b in ((.125, -.375), (-.375, -.125),
                                                         (.375, .125), (-.125, .375)))
    shadow = torch.ones(10, 10)
    shadow[::2, 1::2] = .2
    args = (np.eye(4), 1., shadow, 1.)
    actual = visible(z, np.eye(4), rays, *args)
    expected = torch.stack([visible(d, np.eye(4), r, *args) for d, r in zip(z, rays, strict=True)])
    assert torch.equal(actual, expected)
    assert not torch.equal(expected[0], expected[1])


def test_room_glass_fill_only_affects_clear_panes_facing_the_exterior():
    from steward_npu.renderer_tex.mujoco_layers import MujocoLayers

    layer = SimpleNamespace(alpha=torch.tensor([.1, .5]), reflector=None, shader=SimpleNamespace(num_tris=2))
    rgb = torch.full((1, 4, 3), 100, dtype=torch.uint8)
    ids = torch.tensor([[0, 0, 1, -1]])

    def draw(camera, drop, reflected):
        return torch.zeros_like(rgb), torch.tensor([[True, False, True, True]])

    out = MujocoLayers.compose(layer, rgb, ids, None, None, draw, room_msaa4=True)
    assert out[0, :, 0].tolist() == [21, 10, 50, 100]


def test_adaptive_room_reuses_center_except_for_translucent_coverage():
    from dataclasses import dataclass
    from steward_npu.renderer_tex.worker import _mesa_views, _room_views

    @dataclass(frozen=True)
    class View:
        intrinsics: tuple = (110., 140., 13., 11.)

    view = View()
    alpha = torch.tensor([.1, .5, 1.])
    ids = torch.full((20, 20), -1)
    ids[0] = 3
    for material in (None, alpha):
        taps = _room_views(view, ids, material)
        assert len(taps) == 3 and taps[0] is view
        np.testing.assert_allclose(np.mean([v.intrinsics for v in taps], axis=0), view.intrinsics)
    ids[1, 0] = 1
    assert len(_room_views(view, ids, alpha)) == 3
    ids[1, :7] = 1
    assert _room_views(view, ids, alpha) == _mesa_views(view)
    ids[1] = 0
    assert len(_room_views(view, ids, alpha)) == 3
    ids[2:6] = 0
    assert _room_views(view, ids, alpha) == _mesa_views(view)


def test_shifted_samples_keep_separate_transparency_masks():
    from steward_npu.renderer_tex.mujoco_layers import MujocoLayers

    layer = SimpleNamespace(shader=SimpleNamespace(num_tris=2), alpha=torch.tensor([.2, 1.]), reflector=None)
    ids = torch.tensor([[[0, 1, -1]], [[1, 0, 2147483647]]])
    rgb = torch.full((*ids.shape, 3), 30, dtype=torch.uint8)

    def draw(camera, drop, mirror, needed):
        assert torch.equal(needed, ids == 0)
        return torch.full_like(rgb, 180).masked_fill(~needed[..., None], 0)

    result = MujocoLayers.compose(layer, rgb, ids, None, None, draw, mask_layers=True)
    assert result[..., 0].tolist() == [[[150, 30, 30]], [[30, 150, 30]]]


def test_sample_jitter_reuses_only_unchanged_transforms():
    import sys
    from unittest.mock import patch
    from steward_npu.renderer_tex.paths import t2_source_dir

    with patch.object(sys, "path", [str(t2_source_dir()), *sys.path]), patch.dict(sys.modules, torch_npu=SimpleNamespace()):
        from proxy2real_render.pipeline import Renderer
        from proxy2real_render.scene import CameraView, Frame

    scene = SimpleNamespace(device="cpu", scene={}, near=.01, _calibrations={}, _geometry_only=True,
                            reuse_vertices=True, _transform_inputs=(None, None, None))
    scene._calibrate = Renderer._calibrate.__get__(scene)
    poses, eye = np.eye(4)[None], np.eye(4)

    def sample(dx):
        view = CameraView("sample", (10., 10., 2. + dx, 2.), eye, 4, 4)
        return Renderer._prepare_views(scene, Frame(0, poses, (view,)))

    first, second = sample(0.), sample(.25)
    assert first.poses is second.poses and first.world_from_camera is second.world_from_camera
    assert first.vertex_key == second.vertex_key and not torch.equal(first.rays, second.rays)
    eye[0, 3] = 1.
    third = sample(.25)
    assert third.poses is second.poses and third.world_from_camera is not second.world_from_camera
    assert third.vertex_key != second.vertex_key
    poses[0, 1, 3] = 2.
    fourth = sample(.25)
    assert fourth.poses is not third.poses and fourth.world_from_camera is third.world_from_camera
    assert fourth.vertex_key != third.vertex_key
    scene.reuse_vertices = False
    last = sample(.25)
    assert last.vertex_key is None and last.poses is not fourth.poses


def test_room_background_shades_union_of_translucent_samples():
    from steward_npu.renderer_tex.mujoco_layers import MujocoLayers

    layer = SimpleNamespace(shader=SimpleNamespace(num_tris=2), alpha=torch.tensor([.3, 1.]), reflector=None)
    ids = torch.tensor([[[0, 1, 1, 9]], [[1, 0, 1, 9]], [[1, 1, 1, 9]]])
    rgb = torch.full((*ids.shape, 3), 30, dtype=torch.uint8)

    def draw(camera, drop, mirror, mask=None):
        background = torch.full((1, 1, 4, 3), 180, dtype=torch.uint8)
        if mask is not None:
            assert mask.tolist() == [[[True, True, False, False]]]
            background[~mask] = 0
        return background, torch.zeros((1, 1, 4), dtype=torch.bool)

    args = layer, rgb, ids, None, None, draw
    original = MujocoLayers.compose(*args, room_msaa4=True)
    masked = MujocoLayers.compose(*args, room_msaa4=True, mask_background=True)
    assert torch.equal(original, masked)
