"""SAPIEN mesh and compositing tests without a live simulator or NPU."""

import json
from pathlib import Path
import struct
from types import SimpleNamespace

import numpy as np
import pytest


@pytest.fixture
def renderer(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "benchmarks" / "robot_ports"))
    import sapien3_renderer

    return sapien3_renderer


def test_minimal_clip_clears_rgb_and_depth_per_camera(renderer):
    views = {"close": dict(black_clear=True, far=10.), "main": dict(black_clear=True, far=100.),
             "ambient": dict(far=10.), "legacy": dict(black_clear=True)}
    frames = {k: (np.full((1, 3, 3), 80, np.uint8), np.array([[9.9, 10., 41.]])) for k in views}
    result = renderer._clip_minimal_frames(frames, views)
    assert result["close"][0][0, :, 0].tolist() == [80, 0, 0]
    assert result["close"][1].tolist() == [[9.9, 0., 0.]]
    for k in ("main", "ambient", "legacy"):
        assert (result[k][0] == 80).all()
        assert result[k][1].tolist() == [[9.9, 10., 41.]]


def part(alpha=1.0, textured=False):
    material = SimpleNamespace(
        base_color=[0.3, 0.4, 0.5, alpha],
        base_color_texture=object() if textured else None,
    )
    return (np.eye(3), np.array([[0, 1, 2]]), np.arange(6).reshape(1, 3, 2),
            np.eye(3)[None], material)


@pytest.mark.parametrize("ext", [".glb", ".gltf"])
def test_double_sided_primitive_keeps_uv_and_flips_normals(renderer, tmp_path, ext):
    path = tmp_path / ("mesh" + ext)
    doc = dict(
        meshes=[dict(primitives=[dict(attributes={"POSITION": 0}, indices=1, material=0)])],
        accessors=[dict(count=4), dict(count=3)], materials=[dict(doubleSided=True)],
    )

    def save():
        data = json.dumps(doc).encode()
        if ext == ".glb":
            data += b" " * (-len(data) % 4)
            data = struct.pack("<4sIII4s", b"glTF", 2, len(data) + 20, len(data), b"JSON") + data
        path.write_bytes(data)

    save()
    p = part()
    v, f, uv, cn, mt = renderer._double_sided_parts(path, [p])[0]
    assert v is p[0] and mt is p[4]
    np.testing.assert_array_equal(f, [[0, 1, 2], [2, 1, 0]])
    np.testing.assert_array_equal(uv[1], p[2][0, ::-1])
    np.testing.assert_array_equal(cn[1], -p[3][0, ::-1])
    baked = renderer._double_sided_parts(path, [p], faceforward=True)[0]
    np.testing.assert_array_equal(baked[3][1], p[3][0, ::-1])
    doc["meshes"][0]["primitives"].append(dict(attributes={"POSITION": 1}))
    save()
    assert len(renderer._double_sided_parts(path, [p])[0][1]) == 1


def test_rejects_truncated_glb(renderer, tmp_path):
    path = tmp_path / "mesh.glb"
    path.write_bytes(b"glTF")
    with pytest.raises(ValueError, match="Truncated"):
        renderer._double_sided_parts(path, [part()])


def test_material_groups_keep_textured_and_opaque_geometry(renderer):
    parts = [(part(0.41), True), (part(0.11, textured=True), True), (part(0), False), (part(), False)]
    assert renderer._material_groups(parts, False)[1.0] is parts
    groups = renderer._material_groups(parts, True)
    assert set(groups) == {104 / 255, 1.0}
    assert groups[104 / 255][0][0] is parts[0][0]
    assert len(groups[1.0]) == 2
    assert groups[1.0][0][0] is parts[1][0] and groups[1.0][1][0] is parts[3][0]


def test_blend_preserves_background_and_opaque_depth(renderer):
    torch = pytest.importorskip("torch")
    spans = renderer._opacity_spans([dict(tris=1, opacity=0.5), dict(tris=1, opacity=1)])
    assert spans == [(0, 0, 1, 0.5)]
    alpha, active = renderer._visible_layers(torch.tensor([[[0, 1, 2**31-1]], [[1, 1, 1]]]), spans)
    assert active == [0]
    table = alpha[0]
    rgb = torch.tensor([[[[255, 0, 0], [12, 34, 56], [45, 67, 89]]]], dtype=torch.uint8)
    z = torch.tensor([[[0.75, 1.25, 0.0]]])
    out, depth = renderer._blend_front((rgb, z), torch.zeros_like(rgb), table)
    assert out.tolist() == [[[[186, 0, 0], [12, 34, 56], [45, 67, 89]]]]
    torch.testing.assert_close(depth, torch.tensor([[[0.375, 1.25, 0.0]]]))
    rgb2, geometric = renderer._blend_front((rgb, z), torch.zeros_like(rgb), table, opacity_depth=False)
    torch.testing.assert_close(geometric, z)
    torch.testing.assert_close(rgb2, out)


def test_index_preserves_face_order_corner_bits_and_winding(renderer):
    points = np.array([[0., 1., 2.], [-0., 1., 2.], [3., 4., 5.]], np.float64)
    v = np.tile(points, (22000, 1))
    f = np.arange(len(v)).reshape(-1, 3)[:, ::-1]
    unique, remapped = renderer._index_positions(v, f)
    assert len(unique) == 6
    np.testing.assert_array_equal(unique[remapped].view(np.uint32), v[f].astype('f').view(np.uint32))


def test_pane_requires_matching_double_sided_caps_in_draw_order(renderer):
    lower = np.array([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]])
    upper = lower + [0., 0., 0.03]
    wall = np.array([lower[0], lower[1], upper[0]])
    pane = np.stack([lower, lower[::-1], wall, upper, upper[::-1]])
    for mesh in (pane, pane[::-1], pane[:, :, [2, 1, 0]]):
        np.testing.assert_array_equal(renderer._later_cap(mesh), [3, 4])
    for mesh in (pane[[0, 1, 3, 4]], pane[[0, 1, 2, 3, 3]], pane[[0, 3, 2, 1, 4]], pane * [1, 1, 0]):
        assert renderer._later_cap(mesh) is None
    pane[3:, :, 0] += 1
    assert renderer._later_cap(pane) is None


def test_pane_changes_only_linear_light_and_misses_receive_ambient(renderer):
    torch = pytest.importorskip("torch")
    ids = torch.tensor([[[0, 1, 2**31 - 1]]], dtype=torch.int32)
    rgb = torch.full((1, 1, 3, 3), 255, dtype=torch.uint8)
    rgb = renderer._background(rgb, ids, torch.tensor([18, 99, 186], dtype=torch.uint8))
    z = torch.tensor([[[2., 2., 0.]]])
    alpha = torch.tensor([[[.5, .5, 1.]]])
    out, depth = renderer._blend_front((rgb, z), torch.zeros_like(rgb), alpha, pane=ids == 0)
    assert out.tolist() == [[[[224] * 3, [186] * 3, [18, 99, 186]]]]
    torch.testing.assert_close(depth, torch.tensor([[[1., 1., 0.]]]))


def test_compact_layer_remaps_hits_and_skips_occluded_cameras(renderer):
    torch = pytest.importorskip("torch")
    miss = 2**31 - 1
    def images(z, ids):
        return [SimpleNamespace(depth_raw_bits=torch.tensor([depth]), triangle_raw=torch.tensor([tri]))
                for depth, tri in zip(z, ids, strict=True)]
    opaque = images([[1, 8, 0], [4, 6, 2]], [[1, 9, miss], [3, 4, 5]])
    glass = images([[4, 8, 4], [5, 6, 0]], [[0, 0, 1], [0, 0, miss]])
    engine = SimpleNamespace(prepare_views=lambda f: f, render=lambda *a, **kw: opaque,
                             render_subset=lambda *a: (glass, torch.tensor([7, 8])))
    episode = SimpleNamespace(opacity_spans=[(1, 7, 9, .25)], captures=3, compact=True,
                              layer_alpha=torch.tensor([.25, .25]))
    def frame(step, poses, views):
        return SimpleNamespace(step=step, poses=poses, views=views)
    poses = np.ones((2, 4, 4))
    z, ids, alpha, active = renderer._layer_visibility(engine, frame(1, poses, [0, 1]), episode, frame)
    assert active == [0]
    assert ids.tolist() == [[[1, 7, 8]], [[3, 4, 5]], [[miss, 9, miss]]]
    assert z[0].tolist() == [[1, 8, 4]]
    assert alpha[0].tolist() == [[1., .25, .25]]
    assert (poses == 1).all()



def test_generated_axes_use_last_incident_face_and_ignore_singular_uv():
    from steward_npu.sim_bridge.normal_frame import generated_axes

    v = np.array([[0., 0, 0], [1., 0, 0], [0., 1, 0], [-1., 0, 0]])
    f = np.array([[0, 1, 2], [0, 2, 3], [0, 1, 3]])
    uv = np.array([[[0., 0], [1, 0], [0, 1]]] * 3)
    uv[-1] = 0
    normal = np.broadcast_to([0., 0, 1], (3, 3, 3))
    ids, axes = generated_axes(v, f, uv, normal)
    np.testing.assert_array_equal(ids, [0, 1])
    np.testing.assert_allclose(axes[0, 0], [[0, 1, 0], [-1, 0, 0]])
    np.testing.assert_allclose(axes[0, 1], [[1, 0, 0], [0, 1, 0]])


def test_decal_coverage_keeps_uv_normals_and_winding(renderer, tmp_path):
    from PIL import Image

    image = np.full((2, 2, 4), 255, np.uint8)
    image[1, 1, 3] = 0
    path = tmp_path / "cutout.png"
    Image.fromarray(image).save(path)
    mt = SimpleNamespace(base_color_texture=SimpleNamespace(filename=str(path)))
    v = np.array([[0., 0, 0], [1., 0, 0], [1., 1, 0], [0., 1, 0]])
    f = np.array([[0, 2, 1], [0, 3, 2]])
    cn = np.broadcast_to([0., 0, -1], (2, 3, 3))
    xyz, idx, uv, n, _ = renderer._cutout_quad((v, f, v[f, :2], cn, mt))
    np.testing.assert_allclose(xyz[idx, :2], uv, atol=1e-8)
    assert np.all(n[..., 2] == -1)
    a, b, c = xyz[idx].transpose(1, 0, 2)
    area = np.cross(b - a, c - a)[:, 2] / 2
    assert (area < 0).all() and area.sum() == pytest.approx(-.75)


def test_dominant_mesh_requires_all_views_outside_and_restores_original_ids(monkeypatch):
    from steward_npu.renderer_tex.paths import t2_source_dir

    monkeypatch.syspath_prepend(str(t2_source_dir()))
    from proxy2real_render.loaders.sapien_cull import reduce_mesh

    v = np.array([[0., 0, 2], [0., .1, 2], [.1, 0, 2]] * 3)
    owners = np.repeat(np.arange(3), 3)
    counts = [1, 250000, 1]
    f = np.repeat(np.arange(9).reshape(3, 3), counts, axis=0)
    mesh, _, kept, _ = reduce_mesh(v, f, owners, counts)
    np.testing.assert_array_equal(kept, [[0, 1, 2], [3, 4, 5]])
    poses = np.repeat(np.eye(4)[None], 3, axis=0)
    view = SimpleNamespace(width=320, height=240, intrinsics=(200, 200, 160, 120), world_from_camera=np.eye(4))
    other = SimpleNamespace(**vars(view))
    other.world_from_camera = np.eye(4)
    other.world_from_camera[0, 3] = 10
    assert mesh.outside(poses, [other])
    assert not mesh.outside(poses, [other, view])
    poses[1, 0, 3] = 10
    assert not mesh.outside(poses, [other])
    f[0, 0] = 3
    assert reduce_mesh(v, f, owners, counts) is None
    torch = pytest.importorskip("torch")
    assert mesh.restore(torch.tensor([0, 1, 2**31 - 1])).tolist() == [0, 250001, 2**31 - 1]




def test_textured_overlay_requires_matching_position_winding_and_normal(renderer):
    vertices = np.eye(3)
    f = np.array([[0, 1, 2], [2, 0, 1], [2, 1, 0]])
    tb = np.array([-1, 5, -1])
    uv = np.zeros((3, 3, 2))
    uv[1] = vertices[f[1], :2]
    cn = np.broadcast_to([0., 0, 1], (3, 3, 3)).copy()
    cn[0] *= -1
    assert renderer._prefer_textured_faces(vertices, f, tb, uv, cn) == 0
    cn[0] *= -1
    assert renderer._prefer_textured_faces(vertices, f, tb, uv, cn) == 1
    assert tb.tolist() == [5, 5, -1]
    np.testing.assert_array_equal(uv[0], vertices[:, :2])


def test_decal_requires_coplanar_backing_and_preserves_alpha_holes():
    from PIL import Image
    from steward_npu.sim_bridge.sapien_planes import _decal_sheet

    square = np.array([[[0, 0], [1, 0], [0, 1]], [[1, 0], [1, 1], [0, 1]]], dtype=float)
    uv = np.tile(square, (2, 1, 1))
    xyz = np.pad(uv, ((0, 0), (0, 0), (0, 1)))
    normal = np.zeros_like(xyz)
    normal[:, :, 2] = 1
    base = np.zeros((4, 3))
    tb = np.array([0, 0, -1, -1])
    rgba = Image.new("RGBA", (2, 2), "red")
    rgba.putpixel((0, 0), (255, 255, 255, 0))
    args = xyz, normal, uv, base, tb, np.array([0, 1]), rgba, 1
    xyz[:2, :, 2] = .01
    assert _decal_sheet(*args) is None
    assert list(tb) == [0, 0, -1, -1]
    xyz[:, :, 2] = 0
    texture = _decal_sheet(*args)
    assert (tb == 1).all() and np.array_equal(uv[:2], uv[2:])
    assert list(texture[2, 2]) == [0, 0, 0] and list(texture[3, 3]) == [233, 0, 0]


def test_window_depth_and_contact_preserve_occlusion():
    import torch
    from steward_npu.sim_bridge.sapien_planes import _window_depth, resolve_contacts

    np.testing.assert_allclose(_window_depth(np.array([.01, 10.]), .01, 10.), [0., 1.], atol=1e-6)
    view = SimpleNamespace(world_from_camera=np.eye(4), near=.01, far=10.,
                           intrinsics=(1, 1, 0, 0), width=3, height=3)
    frame = SimpleNamespace(poses=np.stack([np.eye(4)] * 2), views=[view])
    tri = np.array([[[0, 0, 1], [0, 3, 1], [3, 0, 1]], [[3, 0, 1], [0, 3, 1], [3, 3, 1]]], float)
    contacts = ([(0, np.array([0, 1]), tri)], [(1, np.array([2, 3]), tri)])
    ids = torch.tensor([[[0, 0, 1], [9, 1, 1], [1, 1, 1]]], dtype=torch.int32)
    visible = torch.ones_like(ids, dtype=torch.bool)
    visible[0, 0, 1] = False
    before = ids.clone()
    frame.poses[1, 2, 3] = .001
    resolve_contacts(contacts, frame, [0], ids, visible)
    assert torch.equal(before, ids)
    frame.poses[1, 2, 3] = 0
    cache = {}
    resolve_contacts(contacts, frame, [0], ids, visible, cache=cache)
    assert ids[0, 0, 0] == 2 and ids[0, 2, 2] == 3
    assert ids[0, 0, 1] == 0 and ids[0, 1, 0] == 9
    visible[0, 0, 1] = True
    ids[0, 2, 2] = 7
    resolve_contacts(contacts, frame, [0], ids, visible, cache=cache)
    assert len(cache) == 1 and ids[0, 0, 1] == 2 and ids[0, 2, 2] == 7
    view.near = .02
    resolve_contacts(contacts, frame, [0], ids, visible, cache=cache)
    view.world_from_camera[0, 3] += .1
    resolve_contacts(contacts, frame, [0], ids, visible, cache=cache)
    frame.poses[1, 0, 3] += .1
    resolve_contacts(contacts, frame, [0], ids, visible, cache=cache)
    assert len(cache) == 4


def test_partial_coverage_is_local_to_matching_uv_and_winding():
    from steward_npu.sim_bridge.sapien_planes import _overlap_images

    tri = np.array([[0., 0., 1.], [1., 0., 1.], [0., 1., 1.]])
    rgb = np.full((2, 2, 3), 255, np.uint8)
    for mode in ("match", "reversed", "different_uv", "different_normal", "alpha_file"):
        xyz = np.stack([tri, np.roll(tri, 1, axis=0)])
        if mode == "reversed":
            xyz[1] = xyz[1, ::-1]
        uv = xyz[..., :2].copy()
        normal = np.zeros_like(xyz)
        normal[..., 2] = 1
        if mode == "different_uv":
            uv[1] += .5
        if mode == "different_normal":
            normal[1] *= -1
        slots = np.zeros(2, np.int32)
        images = [dict(file="a.png" if mode == "alpha_file" else "a.jpg", mips=1)]
        extra = {}
        _overlap_images(xyz, slots, uv, np.array([[0.] * 3, [1.] * 3]), normal,
                        images, {"tex_0": rgb}, extra)
        assert (rgb == 255).all()
        if mode == "match":
            assert list(slots) == [1, 0] and (extra["tex_1"] == 233).all()
        else:
            assert list(slots) == [0, 0] and not extra


def test_transparent_culling_keeps_runs_visible_to_any_camera():
    from steward_npu.sim_bridge.sapien_planes import transparent_bounds, visible_runs

    v = np.array([[0., 0., 1.], [1., 0., 1.], [0., 1., 1.]])
    spans = [(0, 0, 1, .4), (1, 1, 2, .8)]
    bounds = transparent_bounds({"V": v, "F": np.array([[0, 1, 2]] * 2)}, spans)
    camera = SimpleNamespace(world_from_camera=np.eye(4), near=.1, width=32, height=32,
                             intrinsics=(16., 16., 16., 16.))
    frame = SimpleNamespace(poses=np.stack([np.eye(4)] * 2), views=[camera])
    frame.poses[1, 0, 3] = 5
    assert visible_runs(bounds, spans, frame) == spans[:1]
    frame.views.append(SimpleNamespace(**vars(camera)))
    frame.views[1].world_from_camera = frame.poses[1].copy()
    assert visible_runs(bounds, spans, frame) == spans
    frame.poses[:, 2, 3] = -2
    assert not visible_runs(bounds, spans, frame)


def test_oblique_contact_depth_plane_reproduces_projected_vertex_depths():
    from steward_npu.sim_bridge.sapien_planes import _oblique_depth, _weights

    view = SimpleNamespace(near=.1, far=100.)
    xy = np.array([[[0., 0.], [0., 3.], [3., 0.]]])
    z = np.array([[.4, .6, .55]])
    coeff = _oblique_depth(_weights(xy), z, view)
    ndc = (xy[0] - .5) @ coeff[0, :2] + coeff[0, 2]
    np.testing.assert_allclose(ndc, (1. - view.near / z[0]) / (1. - view.near / view.far), atol=2e-7)


def test_shader_ties_keep_raster_identifiers_and_foreground():
    import torch
    from steward_npu.sim_bridge.sapien_planes import shading_faces

    tri = np.array([[-1., -1., 1.], [-1., 2., 1.], [2., -1., 1.]])
    front, back = np.array([11]), np.array([3])
    decal = ("decal", 0, (front, tri[None]), (back, tri[None]))
    poses = np.eye(4)[None]
    view = SimpleNamespace(world_from_camera=np.eye(4), width=4, height=4, near=.01, far=10.,
                           intrinsics=(1., 1., 1., 1.))
    ids = torch.full((1, 4, 4), 3, dtype=torch.int32)
    ids[0, 0, 1] = 20
    original = ids.clone()
    result = shading_faces([decal], poses, poses, [view], ids)
    assert torch.equal(original, ids)
    assert result[0, 0, 0] == 11 and result[0, 0, 1] == 20 and result[0, 3, 3] == 3
    view.near = 1.
    assert torch.equal(shading_faces([decal], poses, poses, [view], ids), result)
    view.near = 1.01
    assert torch.equal(shading_faces([decal], poses, poses, [view], ids), ids)


def test_cyclic_duplicate_uses_view_incidence_only_for_matched_faces():
    import torch
    from steward_npu.sim_bridge.sapien_planes import shading_faces

    cameras = np.stack([np.eye(4), np.eye(4)])
    cameras[1, 0, 3] = 4.
    rim = ("rim", 0, np.array([[2, 5]]), np.array([[0., 0., 1.]]), np.array([[0., 0., -1.]]))
    ids = torch.tensor([2, 5, 3, -1, 2147483647], dtype=torch.int32).repeat(2, 1)
    out = shading_faces([rim], np.eye(4)[None], cameras, (), ids)
    assert out[:, :2].tolist() == [[5, 5], [2, 2]]
    assert torch.equal(out[:, 2:], ids[:, 2:])
    assert ids[:, :2].tolist() == [[2, 5], [2, 5]]


@pytest.mark.parametrize("compressed", [False, True])
def test_material_archive_is_private_and_checks_corruption(tmp_path, compressed):
    from zipfile import BadZipFile
    from steward_npu.sim_bridge.sapien_materials_io import load_materials

    path = tmp_path / "template.npz"
    uv = np.arange(96, dtype=np.float32).reshape(16, 6, order="F")
    save = np.savez_compressed if compressed else np.savez
    save(path, uv=uv, tex_0=uv[:2], unused=uv)
    data = load_materials(path)
    assert set(data) == {"tex_0", "uv"}
    np.testing.assert_array_equal(data["uv"], uv)
    data["uv"][:] = -1
    with np.load(path) as cache:
        np.testing.assert_array_equal(cache["uv"], uv)
    if not compressed:
        raw = bytearray(path.read_bytes())
        raw[raw.index(uv.tobytes(order="F"))] ^= 1
        damaged = tmp_path / "damaged.npz"
        damaged.write_bytes(raw)
        with pytest.raises(BadZipFile):
            load_materials(damaged)


def test_clipping_preserves_source_draws_and_intersection_depth():
    from steward_npu.sim_bridge.sapien_planes import _clip_near, _source_draw, planar_rows

    model = np.diag([2., 2., 2., 1.])
    original = np.array([[0., 0., .25], [0., 1., 1.], [0., 2., 1.]])
    ids, xyz, matrices = planar_rows(original * 2, np.array([[0, 1, 2]]), model, 7)[0]
    fields = dict(plane_ids=ids, plane_xyz=xyz, plane_models=matrices)
    vertices, transform = _source_draw(ids, xyz * 2, fields)[2]
    np.testing.assert_array_equal(vertices[0], original)
    np.testing.assert_array_equal(transform, model)
    assert _source_draw(ids + 1, xyz, fields)[2] is None
    keys, fan = _clip_near(ids, vertices, np.float32(.5))
    np.testing.assert_array_equal(keys, [7, 7])
    assert fan.shape == (2, 3, 3) and fan[..., 2].min() == .5
    assert _clip_near(ids, vertices, np.float32(2.))[1].shape == (0, 3, 3)


def test_staged_materials_preserve_schema_and_private_uv():
    from concurrent.futures import ThreadPoolExecutor
    from steward_npu.sim_bridge.sapien_materials_io import stage_rows

    values = np.arange(72, dtype=np.float32).reshape(3, 24)
    fields = dict(zip(("base", "uv", "cn", "rough", "metal", "spec", "emis"),
                      np.split(values, (3, 9, 18, 19, 20, 21), axis=1)))
    with ThreadPoolExecutor(max_workers=1) as pool:
        source = {k: pool.submit(dict, fields) for k in ("template.npz", "lit_extra.npz")}
        result, blocks = pool.submit(stage_rows, source, pool).result()
        for task in blocks:
            task.result()
    np.testing.assert_array_equal(values, result)
    result[:, 3:9] = 0
    assert np.all(fields["uv"] > 0)


def test_draw_space_pitch_and_homogeneous_window_clipping():
    from steward_npu.sim_bridge.sapien_planes import _draw_depth, _pitch_view, _window_faces

    eye = np.diag([1., -1., -1., 1.]).astype(np.float32)
    np.testing.assert_array_equal(_pitch_view(eye), eye)
    eye[0, 1] = .01
    assert _pitch_view(eye) is None
    view = SimpleNamespace(width=4, height=4)
    clip = np.array([[[-2., -1., .5, 1.], [-2., 1., .5, 1.], [1., 1., .5, 1.]]], np.float32)
    ids, xy, z = _window_faces(clip, view)
    assert len(ids) == 1 and not ids.any()
    assert xy.min() == 0 and xy.max() == 4 and np.all(z == .5)
    x = np.arange(4, dtype=np.float32)
    depth, labels = _draw_depth(clip, view, x, x[:, None], 6)
    assert depth[3, 0] == .5 and depth[0, 3] == 1. and labels[3, 0] == 6
    assert _draw_depth(clip[:, ::-1], view, x, x[:, None]) is None
    clip[..., 0] = -2
    assert _window_faces(clip, view) is None


def test_shader_variants_preserve_front_ids_and_unrelated_occluders():
    import torch
    from steward_npu.sim_bridge.sapien_planes import shading_faces

    view = SimpleNamespace(near=.1, far=10., width=3, height=3, intrinsics=(1.5, 1.5, 1.5, 1.5),
                           world_from_camera=np.diag([1., -1., -1., 1.]))
    tri = np.array([[[-1., 1., -1.], [-1., -1., -1.], [1., 1., -1.]]], np.float32)
    group = lambda k: (np.array([k]), tri, (tri, np.eye(4, dtype=np.float32)))
    decal = ("decal", 0, group(3), group(2), 10)
    ids = torch.tensor([[2, 3, 5, 9, -1, -1, 5, -1, -1]], dtype=torch.int32)
    raw = np.array([[0, 0, 0, 1, 0, 0, 0]], np.float32)
    result = shading_faces([decal], np.eye(4)[None], None, [view], ids, raw)
    assert result[0, :4].tolist() == [10, 10, 5, 9]
    assert ids[0, :4].tolist() == [2, 3, 5, 9]


def test_consecutive_transmission_cameras_use_views(renderer):
    assert renderer._camera_index([1]) == slice(1, 2)
    assert renderer._camera_index([0, 1, 2]) == slice(0, 3)
    assert renderer._camera_index([0, 2]) == [0, 2]
    assert renderer._camera_index([]) == []


def test_wrist_affine_inverse_uses_matching_pose_only():
    from steward_npu.sim_bridge.sapien_planes import _draw_view

    # Unit ROS quaternion gives the CV basis (z, -x, -y) expressed by rows.
    camera = np.array([[0., 0., 1., .125], [-1., 0., 0., -.25], [0., -1., 0., 1.], [0., 0., 0., 1.]])
    view = SimpleNamespace(world_from_camera=camera)
    assert _draw_view(view) is None
    view.q_ros = np.array([1, 0, 0, 0], np.float32)
    np.testing.assert_array_equal(_draw_view(view), np.linalg.inv(camera))
    view.q_ros = np.array([0, 1, 0, 0], np.float32)
    assert _draw_view(view) is None


def test_mixed_clipping_keeps_source_ids_and_skips_back_faces():
    from steward_npu.sim_bridge.sapien_planes import _draw_depth, _window_faces

    view = SimpleNamespace(width=8, height=8)
    face = np.array([[-1., -1., .5, 1.], [-1., 1., .5, 1.], [1., 1., .5, 1.]], np.float32)
    clip = np.stack((face[::-1], face, face, face))
    clip[2, 0, 2] = -.5
    clip[3, :, 2] = 2
    ids, _, depth = _window_faces(clip, view)
    assert set(ids) == {0, 1, 2} and depth.min() == 0 and depth.max() == .5
    x = np.arange(8, dtype=np.float32)
    z, label = _draw_depth(clip, view, x, x[:, None], 10)
    assert label[1, 0] == 11 and z[1, 0] == .5
    assert label[6, 0] == 12 and 0 < z[6, 0] < .5


def test_minimal_shader_clears_only_missed_pixels(renderer):
    torch = pytest.importorskip("torch")
    rgb = torch.full((1, 1, 2, 3), 147, dtype=torch.uint8)
    ids = torch.tensor([[[0, np.iinfo(np.int32).max]]], dtype=torch.int32)
    result = renderer._background(rgb, ids, 0)
    assert result.tolist() == [[[[147, 147, 147], [0, 0, 0]]]]
