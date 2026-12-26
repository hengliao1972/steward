from types import SimpleNamespace
import numpy as np
import pytest

torch = pytest.importorskip("torch")
from npu_normals import _smooth, _unit, LinkNormals


def normals(triangles):
    # Every corner has a distinct storage index, as in the imported X5 meshes.
    triangles = np.asarray(triangles, dtype=float)
    a, b, c = triangles.transpose(1, 0, 2)
    flat = _unit(np.cross(b-a, c-a))
    return _smooth(triangles.reshape(-1, 3), np.arange(3*len(flat)).reshape(-1, 3), flat), flat


def test_welded_smooth_pair():
    n, f = normals([[[0, 0, 0], [1, 0, 0], [0, 1, 0]], [[0, 1, 0], [1, 0, 0], [1, 1, .1]]])
    np.testing.assert_allclose(n[0, 1], n[1, 1])
    np.testing.assert_allclose(n[0, 2], n[1, 0])
    np.testing.assert_allclose(n[0, 0], f[0])
    assert not np.allclose(n[0, 1], f[0])


def test_crease():
    n, f = normals([[[0, 0, 0], [1, 0, 0], [0, 1, 0]], [[0, 1, 0], [1, 0, 0], [1, 1, 1]]])
    np.testing.assert_allclose(n, np.repeat(f[:, None], 3, axis=1))


def test_nonmanifold():
    n, f = normals([[[0, 0, 0], [1, 0, 0], [0, 1, 0]], [[0, 1, 0], [1, 0, 0], [1, 1, .1]], [[0, 1, 0], [1, 0, 0], [1, 1, .2]]])
    np.testing.assert_allclose(n, np.repeat(f[:, None], 3, axis=1))


def test_interpolation():
    obj = SimpleNamespace(offsets=torch.tensor([1, 0], dtype=torch.int32), rows=torch.zeros(2, 18))
    obj.rows[1] = torch.tensor([0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 1, 0, -1, 0, 1, -1])
    flat = torch.tensor([[[0., 0., 1.], [0., 0., -1.]]])
    p = torch.tensor([[[.25, .25, 0.], [.25, .25, 0.]]])
    result = LinkNormals.sample(obj, torch.tensor([[0, 1]], dtype=torch.int32), p, flat)
    torch.testing.assert_close(result[0, 0], torch.tensor([1., 1., 2.])/np.sqrt(6.))
    assert torch.equal(result[0, 1], flat[0, 1])


def test_authored_corner_normals_take_priority():
    pytest.importorskip("pxr")
    from pxr import Usd, UsdGeom
    from npu_normals import _corners

    stage = Usd.Stage.CreateInMemory()
    root = stage.DefinePrim("/Robot", "Xform")
    part = UsdGeom.Mesh.Define(stage, "/Robot/link1/visuals/link1/node_STL_BINARY_/mesh")
    UsdGeom.Xformable(part).AddScaleOp().Set((2., 1., 1.))
    part.SetNormalsInterpolation("faceVarying")
    part.CreateNormalsAttr([(1., 0., 1.), (0., 1., 1.), (0., 0., 1.)])
    vertices = np.array([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]])
    result = _corners(root, "link1", vertices, np.array([[0, 1, 2]]), np.array([[0., 0., 1.]]))
    np.testing.assert_allclose(result[0, 0], _unit(np.array([.5, 0., 1.])))
    np.testing.assert_allclose(result[0, 1], _unit(np.array([0., 1., 1.])))
    np.testing.assert_allclose(result[0, 2], [0., 0., 1.])
