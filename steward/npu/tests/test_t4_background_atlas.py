"""MuJoCo T4 background compatibility and texture packing on CPU."""

import numpy as np
import pytest

from steward_npu.renderer_tex.background import clear_depth, paint_sky


@pytest.mark.parametrize("near,far,expected", [
    (0.024372969, 1218.6483, 1217.0201416015625),
    (0.13736488, 686.8244, 686.6431884765625),
])
def test_clear_depth_matches_mujoco_331_osmesa(near, far, expected):
    assert clear_depth(near, far) == expected
    with pytest.raises(ValueError):
        clear_depth(far, near)


def test_skybox_axes_and_visibility():
    cube = np.zeros((6, 3, 3, 3), np.uint8)
    cube[..., 0] = np.arange(1, 7)[:, None, None]
    cube[..., 1] = np.arange(3)[None, None, :] * 100
    cube[..., 2] = np.arange(3)[None, :, None] * 100
    misses = np.array([[False, True]], dtype=bool)
    for axis, face in zip(np.vstack([np.eye(3), -np.eye(3)]), (1, 6, 3, 2, 5, 4)):
        camera = np.eye(4)
        camera[:3, 2] = axis
        rgb = np.zeros((1, 2, 3), np.uint8)
        paint_sky(rgb, misses, cube, (1., 1., 1.5, .5), camera)
        np.testing.assert_array_equal(rgb[0], [[0, 0, 0], [face, 100, 100]])
    rgb = np.zeros((1, 2, 3), np.uint8)
    camera = np.eye(4)
    camera[:3, :3] = [[0, 0, 1], [-1, 0, 0], [0, -1, 0]]
    paint_sky(rgb, ~misses, cube, (3, 3, 1.5, .5), camera)
    np.testing.assert_array_equal(rgb[0, 0], [1, 150, 100])
    paint_sky(rgb, misses, cube, (3, 3, 1.5, .5), camera)
    paint_sky(rgb, ~misses, cube, (3, 3, 1.5, .5), camera)
    np.testing.assert_array_equal(rgb[0], [[1, 150, 100], [1, 100, 100]])


@pytest.mark.parametrize("area", [False, True])
def test_streamed_atlas_matches_reference_levels_and_padding(area):
    torch = pytest.importorskip("torch")
    from steward_npu.sim_bridge.pbr_shader import _texture_atlas, _srgb_to_linear

    shapes = [(3, 7), (4, 6, 2), (2, 2, 3), (1, 5, 4)]
    imgs = {f"tex_{i}": np.arange(np.prod(s), dtype=np.uint8).reshape(s) for i, s in enumerate(shapes)}
    meta = [dict(shape=s, srgb=i % 2 == 0) for i, s in enumerate(shapes)]
    del meta[0]["shape"]
    atlas, offsets, heights, widths = _texture_atlas(imgs, meta, torch.device("cpu"), area)
    expected = []
    count = 0
    for i, img in enumerate(imgs.values()):
        x = torch.from_numpy(img).reshape(*img.shape[:2], -1).float() / 255
        x = x[..., [j % x.shape[-1] for j in range(3)]]
        if i % 2 == 0:
            x = _srgb_to_linear(x)
        for level in range(12):
            h, w = x.shape[:2]
            assert (offsets[i][level], heights[i][level], widths[i][level]) == (count, h, w)
            expected.append(x.reshape(-1, 3))
            count += h * w
            if max(h, w) == 1 or (not area and (h % 2 or w % 2)):
                break
            x = torch.nn.functional.interpolate(x.permute(2, 0, 1)[None], mode="area",
                                                 size=(max(1, h // 2), max(1, w // 2)))[0].permute(1, 2, 0)
    torch.testing.assert_close(atlas[:, :3], torch.cat(expected), rtol=0, atol=0)
    assert atlas.is_contiguous() and not atlas[:, 3].count_nonzero()
    with pytest.raises(ValueError, match="dimensions"):
        _texture_atlas(imgs, [dict(shape=(5, 5))], torch.device("cpu"), area)
