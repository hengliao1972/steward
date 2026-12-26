"""CPU checks of the T2 garment inputs without a visible accelerator."""
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("pxr")
pytest.importorskip("cv2")

import npu_garment as garment
from npu_normals import LinkNormals
from npu_surface import StudioShader, _attributes
from port import Rig


def cloth():
    # Two triangles split at the UV seam, with separate copies of each seam vertex.
    points = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 1, 0], [1, 0, 0], [1, 1, 0]], np.float32)
    uv = points[:, :2].reshape(2, 3, 2).copy()
    uv[1] += .25
    return garment.GarmentMesh(points, np.arange(6, dtype=np.int32).reshape(2, 3), (1, 1, 1), uv,
                                np.zeros((2, 2, 3), np.uint8), roughness_map=np.ones((2, 2), np.uint8))


def test_layout_material_and_indexed_uvs_follow_the_usd_face_order(tmp_path, monkeypatch):
    from PIL import Image
    from pxr import Sdf, Usd, UsdGeom

    stage = Usd.Stage.CreateInMemory()
    mesh = UsdGeom.Mesh.Define(stage, "/World/mesh")
    mesh.CreatePointsAttr([(0., 0., 0.), (1., 0., 0.), (0., 1., 0.)])
    mesh.CreateFaceVertexCountsAttr([3])
    mesh.CreateFaceVertexIndicesAttr([2, 0, 1])
    mesh.AddTranslateOp().Set((0., 0., .5))
    uv = UsdGeom.PrimvarsAPI(mesh).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, "faceVarying")
    uv.Set([(0., 0.), (1., 0.), (0., 1.)])
    uv.SetIndices([2, 0, 1])
    monkeypatch.setattr(garment, "stage_for", lambda path: stage)
    Image.new("RGB", (3, 2), (4, 12, 180)).save(tmp_path / "blue.png")
    Image.new("L", (3, 2), 100).save(tmp_path / "rough.png")
    (tmp_path / "blue.usda").write_text("""#usda 1.0
def Shader "surface" {
    uniform token info:id = "UsdPreviewSurface"
    color3f inputs:diffuseColor.connect = </color.outputs:rgb>
    float inputs:roughness.connect = </rough.outputs:r>
}
def Shader "color" {
    asset inputs:file = @./blue.png@
    float2 inputs:st.connect = </uv.outputs:result>
}
def Shader "rough" {
    asset inputs:file = @./rough.png@
    float2 inputs:st.connect = </uv.outputs:result>
}
def Shader "uv" {
    float2 inputs:scale = (2, 4)
    float2 inputs:translation = (0.25, 0)
}
""", encoding="utf8")
    record = dict(category_idx=4, default_pos=[0., 1., 0.], default_ori=[1., 0., 0., 0.],
                  scale=[2., 2., 2.], visual={"visual_usd_path": "$Robodojo_ASSETS/blue.usda"})
    result = garment.load_garment(tmp_path, {"Garment": {"Top_Long": [record]}})
    np.testing.assert_array_equal(result.vertices, [[0., 1., 1.], [2., 1., 1.], [0., 3., 1.]])
    np.testing.assert_array_equal(result.faces, [[2, 0, 1]])
    np.testing.assert_allclose(result.uv, [[[.25, 4.], [.25, 0.], [2.25, 0.]]])
    np.testing.assert_array_equal(result.texture[0, 0], [4, 12, 180])
    np.testing.assert_array_equal(result.roughness_map, np.full((2, 3), 100))


def test_deformation_keeps_uv_seams_and_updates_shared_normals(monkeypatch):
    monkeypatch.setattr("physx_stack.stage_for", lambda path: None)
    mesh = cloth()
    normals = LinkNormals({"target": mesh, "table": mesh}, Path(), "cpu")
    attrs = torch.from_numpy(np.vstack([_attributes(mesh)] * 2))
    shader = SimpleNamespace(attrs=attrs, link_normals=normals)
    old = attrs.clone()
    mesh.vertices[5, 2] = .5
    StudioShader.update_garment(shader, mesh)
    assert torch.equal(attrs[2:], old[2:]) and not torch.equal(attrs[:2], old[:2])
    planes = attrs[:2, 3:9].reshape(2, 2, 3).numpy()
    uv = np.einsum("ijk,ilk->ilj", planes, mesh.vertices[mesh.faces]) + attrs[:2, None, 9:].numpy()
    np.testing.assert_allclose(uv, mesh.uv, atol=1.e-6)
    flat = attrs[:2, :3]
    points = torch.from_numpy(mesh.vertices[[1, 4]])
    smooth = normals.sample(torch.tensor([0, 1], dtype=torch.int32), points, flat)
    torch.testing.assert_close(smooth[0], smooth[1])
    assert not torch.allclose(smooth, flat)
    mesh.vertices[5] = mesh.vertices[4]
    StudioShader.update_garment(shader, mesh)
    assert torch.isfinite(attrs).all() and torch.isfinite(normals.rows).all()


def test_culling_refresh_includes_static_triangles_without_replacing_their_vertices():
    mesh = cloth()
    mesh.vertices[:, 2] += 2
    vertices = torch.zeros(9, 3)
    vertices[6:, 0] = 10.
    scene = dict(V=vertices, Fg=torch.arange(9).reshape(-1, 3), cc=torch.zeros(1, 3), cr=torch.zeros(1))
    garment._replace_vertices(scene, mesh, 4)
    torch.testing.assert_close(vertices[:6], torch.from_numpy(mesh.vertices))
    torch.testing.assert_close(vertices[6:, 0], torch.full((3,), 10.))
    torch.testing.assert_close(scene["cc"][0], torch.tensor([5., .5, 1.]))
    assert scene["cr"][0] == (vertices - scene["cc"]).norm(dim=1).max()


def test_garment_uses_home_order_and_per_capture_optics(monkeypatch):
    # The lightweight T2 layout module supplies the same face chunk size as the renderer.
    t2 = Path(__file__).resolve().parents[3] / "npu/ascendsim/common/npu_ascriptor_t2/src_tree/src"
    monkeypatch.syspath_prepend(str(t2))
    rig = Rig("robodojo-arx-x5")
    mesh = cloth()
    identity = dict(default_pos=[0., 0., 0.], default_ori=[1., 0., 0., 0.], scale=[1., 1., 1.])
    layout = dict(Table=identity, Geometry=dict(camera_stand=[identity]))
    monkeypatch.setattr(garment, "load_garment", lambda assets, layout: mesh)
    monkeypatch.setattr(garment, "stage_for", lambda path: SimpleNamespace(GetDefaultPrim=lambda: None))
    monkeypatch.setattr(garment, "robot", lambda stage: ([], {"camera": mesh, "link7": mesh}))
    monkeypatch.setattr(garment, "add_housings", lambda root, visuals: None)
    monkeypatch.setattr(garment, "stand_path", lambda assets, stand: None)
    monkeypatch.setattr(garment, "stand_meshes", lambda path, scale: {})
    scene = dict(V=torch.zeros(6, 3), Fg=torch.arange(6).reshape(-1, 3), cc=torch.zeros(1, 3), cr=torch.zeros(1))
    backend = SimpleNamespace(renderer=SimpleNamespace(scene=scene), previous=np.eye(4),
                              shader=SimpleNamespace(update_garment=lambda mesh: None),
                              render=lambda frames, camera, spec: (camera, spec["K"]),
                              evidence=lambda: {}, close=lambda: setattr(backend, "renderer", None))
    monkeypatch.setattr(garment, "NpuView", lambda *args: backend)
    view = garment.GarmentView(Path(), layout, rig, "cpu")
    home = rig.profile["arms"][0]["home"]
    q = dict(home, L_joint1=home["L_joint1"] + .3)
    initial, lens = view.render("cam_left_wrist")
    view.update(mesh.vertices + .1, dict(reversed(list(q.items()))))
    assert backend.previous is None
    moved, _ = view.render("cam_left_wrist")
    assert not np.allclose(initial, moved)
    view.update(mesh.vertices, list(q.values()))
    np.testing.assert_allclose(view.frames["L_link7"], rig.fk("L_link7", q))
    k = lens.copy()
    k[0, 0] += 5
    override, custom = view.render("cam_left_wrist", K=k, world_from_optical=np.eye(4))
    np.testing.assert_array_equal(override, np.eye(4))
    np.testing.assert_array_equal(custom, k)
    default, original = view.render("cam_left_wrist")
    np.testing.assert_allclose(default, moved)
    np.testing.assert_array_equal(original, lens)
    with pytest.raises(ValueError, match="joint"):
        view.update(mesh.vertices, np.zeros(14))
    with pytest.raises(ValueError, match="joint"):
        view.update(mesh.vertices, {"L_joint1": 0.})
    with pytest.raises(ValueError, match="vertices"):
        view.update(np.full_like(mesh.vertices, np.nan), home)
    with pytest.raises(ValueError, match="pinhole"):
        view.render("cam_head", K=np.eye(4))
    with pytest.raises(ValueError, match="world-from-optical"):
        view.render("cam_head", world_from_optical=np.eye(3))
    assert view.evidence()["garment_updates"] == 2
    view.close()
    with pytest.raises(RuntimeError, match="closed"):
        view.update(mesh.vertices, home)
