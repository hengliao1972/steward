"""Synthetic checks for X5 floor geometry and the studio window."""
from types import SimpleNamespace

import numpy as np
import pytest


def test_ground_top_preserves_usd_transform_and_uvs():
    pytest.importorskip("cv2")
    pytest.importorskip("pxr")
    from physx_light import ground_top

    ground = dict(geometry="cube", axis="Z", thickness=.1, default_pos=[0., 0., 0.])
    maps = np.zeros((2, 2, 8), dtype=np.uint8)
    mesh = ground_top(ground, maps)
    assert mesh.finish == "Fineline" and mesh.texture is maps
    np.testing.assert_allclose(mesh.vertices[:, 2], .0475)
    np.testing.assert_allclose(np.ptp(mesh.vertices[:, :2], axis=0), [7., 7.])
    corners = mesh.vertices[mesh.faces]
    np.testing.assert_allclose(mesh.uv, corners[..., :2] / 7 + .5, atol=1e-12)
    a, b, c = corners.transpose(1, 0, 2)
    assert np.all(np.cross(b - a, c - a)[:, 2] > 0)
    with pytest.raises(ValueError, match="Z-up"):
        ground_top(dict(ground, axis="Y"), maps)


def test_fineline_requires_the_tile_maps(tmp_path):
    pytest.importorskip("cv2")
    from fineline import fineline_maps

    with pytest.raises(ValueError, match="Missing Fineline texture"):
        fineline_maps(tmp_path)


def test_window_jambs_block_the_direct_ground_reflection():
    torch = pytest.importorskip("torch")
    pytest.importorskip("cv2")
    from fineline import ground_lighting, rear_aperture

    def part(finish, low, high):
        return SimpleNamespace(finish=finish, vertices=np.array([low, high], dtype=float))

    window = rear_aperture(dict(
        panel=part("WoodWall", [-2, 3, 0], [2, 3, 2]),
        left=part("WhitePlastic", [-2, 2.9, 0], [-1, 3.1, 2]),
        right=part("WhitePlastic", [1, 2.9, 0], [2, 3.1, 2]),
        sill=part("WhitePlastic", [-2, 2.9, 0], [2, 3.1, .1]),
    ))
    assert window == pytest.approx((3., -1., 1.))
    xyz = torch.tensor([[-1.5, 0., 0.], [0., 0., 0.], [1.5, 0., 0.]])
    normal = torch.tensor([0., 0., 1.])
    view = torch.tensor([0., -.8, .6])
    key = torch.tensor([0., .8, .6])
    grain = torch.ones(3, 8)
    grain[:, 6] = .2
    _, spec = ground_lighting(xyz, key.expand_as(xyz), normal, view, grain, window, key)
    assert spec[1].item() > max(spec[0].item(), spec[2].item())
    _, cpu = ground_lighting(xyz.numpy(), key.numpy(), normal.numpy(), view.numpy(), grain.numpy(), window, key.numpy())
    np.testing.assert_allclose(cpu, spec.numpy(), rtol=1e-5)
