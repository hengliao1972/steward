"""Depth-only MuJoCo sites, exercised without a device or a renderer subprocess."""

import mujoco
import numpy as np
import pytest

from steward_npu.renderer_tex import scene_export
from steward_npu.renderer_tex.codes import segmentation_tables
from steward_npu.renderer_tex.mujoco_sites import merge_sites, site_transforms


XML = """
<mujoco>
  <worldbody>
    <body>
      <freejoint/>
      <geom type="box" size=".1 .1 .1"/>
      <site type="sphere" size=".01" pos=".2 0 0" rgba="1 0 0 -.5"/>
      <site type="cylinder" size=".005 10" group="1" rgba="0 1 0 -.3"/>
      <site type="sphere" size=".01" rgba="1 1 1 0"/>
      <site type="sphere" size=".01" rgba="1 1 1 1"/>
      <site type="sphere" size=".01" group="5" rgba="1 1 1 -1"/>
    </body>
  </worldbody>
</mujoco>
"""


def test_sites_follow_groups_and_cache_without_changing_color_geometry(tmp_path):
    model = mujoco.MjModel.from_xml_string(XML)
    option = mujoco.MjvOption()
    colors = model.site_rgba.copy()

    def export():
        return scene_export.export_model(model, option, tmp_path, gouraud=True)

    original = export()
    assert original.depth_sites == (0, 1)
    again = export()
    assert again.from_cache and again.depth_sites == original.depth_sites
    np.testing.assert_array_equal(colors, model.site_rgba)
    with np.load(original.directory / "depth_sites.npz") as pack:
        assert set(pack["tri_geom"]) == {-1, -2}
        table = segmentation_tables(pack["tri_geom"])
        assert set(map(tuple, table)) == {(0, 6), (1, 6), (-1, -1)}
        cylinder = pack["V"][pack["vobj"] == 1]
        assert len(np.unique(cylinder[:, 2])) > model.vis.quality.numstacks + 1
        assert np.all(pack["vobj"][pack["F"]] == -1 - pack["tri_geom"][:, None])
    model.vis.quality.numslices += 4
    assert export().key != original.key
    option.sitegroup[1] = 0
    assert export().depth_sites == (0,)
    model.site_rgba[0, 3] = 0
    hidden = export()
    assert not hidden.depth_sites and not (hidden.directory / "depth_sites.npz").exists()
    with np.load(original.pack) as a, np.load(hidden.pack) as b:
        assert set(a["tri_geom"]) == {0, -4}
        for name in ("V", "F", "tri_geom"):
            np.testing.assert_array_equal(a[name], b[name])


@pytest.mark.parametrize("deferred", [False, True])
def test_t2_and_ggx_keep_existing_visibility(tmp_path, deferred):
    model = mujoco.MjModel.from_xml_string(XML)
    export = scene_export.export_model(model, mujoco.MjvOption(), tmp_path, deferred=deferred)
    assert not export.depth_sites
    with np.load(export.pack) as pack:
        assert set(pack["tri_geom"]) == {0, -4}


def test_site_transforms_use_current_pose_in_export_order():
    model = mujoco.MjModel.from_xml_string(XML)
    data = mujoco.MjData(model)
    data.qpos[:3] = [1., 2., 3.]
    data.qpos[3:7] = [0., 0., 0., 1.]
    mujoco.mj_forward(model, data)
    poses = site_transforms(data, (1, 0))
    np.testing.assert_allclose(poses[:, :3, 3], [[1., 2., 3.], [.8, 2., 3.]])
    np.testing.assert_allclose(poses[1, :3, :3], np.diag([-1., -1., 1.]))


def test_depth_and_segmentation_change_together_only_on_visible_sites():
    torch = pytest.importorskip("torch")
    z = torch.tensor([[1., 1., 1., 1., 99., 99.]])
    ids = torch.tensor([[[4, 5]] * 4 + [[-1, -1]] * 2])
    site_z = torch.tensor([[.5, 2., 1., .1, 99.5, 101.]])
    sites = torch.tensor([[[7, 6]] * 3 + [[-1, -1]] + [[3, 6]] * 2])
    result, labels = merge_sites(z, ids, site_z, sites, 100.)
    assert result.tolist() == [[.5, 1., 1., 1., 99.5, 99.]]
    assert labels.tolist() == [[[7, 6], [4, 5], [4, 5], [4, 5], [3, 6], [-1, -1]]]


def test_site_pass_requires_worker_confirmation(monkeypatch):
    from steward_npu.renderer_tex.tex_renderer import _require_t4

    monkeypatch.setenv("STEWARD_MUJOCO_SHADING", "gouraud")
    reply = dict(using_ascendc=True, mujoco_modulate=True, timing=dict(shading="gouraud", coverage="gl8"))
    with pytest.raises(RuntimeError, match="depth site"):
        _require_t4(reply, depth_sites=True)
    reply["timing"]["depth_site_pass"] = True
    _require_t4(reply, depth_sites=True)


def test_depth_pass_accepts_serialized_poses_and_rejects_wrong_count(monkeypatch):
    import sys
    from types import SimpleNamespace

    from steward_npu.renderer_tex import protocol
    from steward_npu.renderer_tex.mujoco_sites import DepthSitePass

    torch = pytest.importorskip("torch")
    monkeypatch.setitem(sys.modules, "proxy2real_render.scene", SimpleNamespace(
        Frame=lambda _, poses, views: poses))
    batch = DepthSitePass.__new__(DepthSitePass)
    batch.count = 1
    batch.codes = torch.tensor([[7, 6], [-1, -1]])
    image = SimpleNamespace(triangle_raw=torch.tensor([[0, 1]]),
                            depth_raw_bits=torch.tensor([[.25, 0.]]).view(torch.int32))
    batch.raster = SimpleNamespace(prepare_views=lambda poses: poses, render=lambda poses, skip_color: [image])
    depth = torch.ones((1, 2))
    ids = torch.tensor([[[3, 5], [0, 5]]])
    z, seg = batch.apply(None, protocol.plain(np.eye(4)[None]), depth, ids, 5.)
    assert z.tolist() == [[.25, 1.]]
    assert seg.tolist() == [[[7, 6], [0, 5]]]
    with pytest.raises(ValueError, match="pose count"):
        batch.apply(None, [], depth, ids, 5.)


def test_visible_cylinder_uses_same_slice_count_for_geometry_and_color(tmp_path):
    model = mujoco.MjModel.from_xml_string("""
        <mujoco><worldbody><geom type="cylinder" size=".12 .2"/></worldbody></mujoco>
    """)
    opt = mujoco.MjvOption()
    for slices in (28, 36):
        model.vis.quality.numslices = slices
        for settings, count in [({}, 20), (dict(deferred=True), 20), (dict(gouraud=True), slices)]:
            scene = scene_export.export_model(model, opt, tmp_path, **settings)
            with np.load(scene.pack) as geo, np.load(scene.texpack) as tex:
                assert len(geo["F"]) == len(tex["tri_n"]) == count * 4
                np.testing.assert_allclose(np.linalg.norm(tex["tri_n"], axis=2), 1., atol=1e-6)
