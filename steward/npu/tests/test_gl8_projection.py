"""MuJoCo GL8 projection, cache separation and device status checks."""

import hashlib
import json
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from steward_npu.renderer_tex.paths import t2_source_dir


def test_export_sources_match_the_packaged_projection(monkeypatch):
    monkeypatch.syspath_prepend(str(t2_source_dir()))
    from proxy2real_render.ascrip_kernels.stage03_clip_project import coverage

    package = t2_source_dir() / "proxy2real_render"
    project = package / "custom_op/project"
    record = json.loads((project / "ascriptor_export.json").read_text())
    for name in ("export_ascendc.py", "stage03_clip_project/dsl.py", "stage03_clip_project/coverage.py",
                 "stage03_clip_project/viewport.inc"):
        data = (package / "ascrip_kernels" / name).read_bytes().replace(b"\r\n", b"\n")
        assert hashlib.sha256(data).hexdigest() == record["source_sha256"][name]
    header = (project / "op_kernel" / coverage.HEADER).read_text()
    assert coverage._plane() in "\n".join(line.strip() for line in header.splitlines())
    assert "coverage_status = -1;" in header
    assert "// WRITE_PROJECTED" not in header
    with pytest.raises(ValueError, match="layout"):
        coverage.lower_projection(header)


def test_gl8_scene_cache_and_worker_confirmation(monkeypatch, tmp_path):
    import mujoco
    from steward_npu.renderer_tex import tex_renderer as tr

    model = mujoco.MjModel.from_xml_string("""
        <mujoco><worldbody><geom type="box" size=".1 .1 .1"/>
        <site type="cylinder" size=".005 10" rgba="1 0 0 -.5"/></worldbody></mujoco>
    """)
    option = mujoco.MjvOption()
    monkeypatch.setenv("STEWARD_NPU_TEX_CACHE", str(tmp_path))
    monkeypatch.setenv("STEWARD_MUJOCO_SHADING", "gouraud")
    monkeypatch.setenv("STEWARD_MUJOCO_COVERAGE", "legacy")
    monkeypatch.setattr(tr, "_models", {})
    legacy = tr._scene_for(model, option, t4=True)
    monkeypatch.delenv("STEWARD_MUJOCO_COVERAGE")
    aligned = tr._scene_for(model, option, t4=True)
    assert aligned.key != legacy.key
    with np.load(aligned.directory / "depth_sites.npz") as pack:
        assert len(np.unique(pack["V"][:, 2])) == model.vis.quality.numstacks + 1
    reply = dict(using_ascendc=True, mujoco_modulate=True, timing=dict(shading="gouraud"))
    with pytest.raises(RuntimeError, match="GL8"):
        tr._require_t4(reply)
    reply["timing"]["coverage"] = "gl8"
    tr._require_t4(reply)
    monkeypatch.setenv("STEWARD_MUJOCO_COVERAGE", "gl8")
    monkeypatch.setenv("STEWARD_MUJOCO_SHADING", "ggx")
    with pytest.raises(ValueError, match="Gouraud"):
        tr._scene_for(model, option, t4=True)
    monkeypatch.setenv("STEWARD_MUJOCO_COVERAGE", "unknown")
    with pytest.raises(ValueError, match="COVERAGE"):
        tr._scene_for(model, option, t4=True)
    assert tr._scene_for(model, option, t4=False).key != aligned.key


def test_gl8_status_checks_every_group_and_view(monkeypatch):
    torch = pytest.importorskip("torch")
    monkeypatch.syspath_prepend(str(t2_source_dir()))
    from proxy2real_render.custom_op.batch import DeviceBatchFrame, ProjectionOverflow, projection_groups

    assert projection_groups(16, False) == 1
    assert projection_groups(16, True) == 6
    group = torch.ones((2, 3), dtype=torch.int32)
    batch = SimpleNamespace(_descriptors=True, _ops=(), gl8=True, _projection_status=group,
                            summary=torch.zeros(2, 1, 8, dtype=torch.int32))
    assert len(DeviceBatchFrame.launch(batch)) == 2
    group[1, 2] = -1
    with pytest.raises(ProjectionOverflow):
        DeviceBatchFrame.launch(batch)
    group[1, 2] = 0
    with pytest.raises(RuntimeError, match="unconfirmed"):
        DeviceBatchFrame.launch(batch)
    batch.gl8 = False
    assert len(DeviceBatchFrame.launch(batch)) == 2


@pytest.mark.skipif(not os.getenv("STEWARD_GL8_TEST_VENDOR"), reason="requires a dedicated NPU and GL8 vendor")
def test_projection_overflow_keeps_the_last_face(monkeypatch, tmp_path):
    """The closest face comes after the original 2048-slot group would have filled."""
    monkeypatch.syspath_prepend(str(t2_source_dir()))
    from proxy2real_render.pipeline import Renderer
    from proxy2real_render.scene import CameraView, Frame

    vendor = Path(os.environ["STEWARD_GL8_TEST_VENDOR"])

    def render(name, count, v):
        path = tmp_path / f"{name}.npz"
        np.savez(path, V=np.vstack([2 * v, v]), F=np.array([[0, 1, 2]] * (count - 1) + [[3, 4, 5]]),
                 vobj=np.zeros(6, np.int32), ent_cls=[0], near=.02)
        episode = SimpleNamespace(benchmark="steward", geometry=path, poses=np.zeros((1, 1, 7)))
        renderer = Renderer(episode, vendor, geometry_only=True, gl8=True)
        try:
            camera = CameraView("probe", (1., 1., 0., 0.), np.eye(4), 32, 32)
            inputs = renderer.prepare_views(Frame(0, np.eye(4)[None], (camera,)))
            for _ in range(2):
                image = renderer.render(inputs, skip_color=True)[0]
                tri = image.triangle_raw.cpu().numpy()
                depth = image.depth_raw_bits.int().cpu().numpy().view("f")
                mask = tri != 2147483647
                assert mask.any() and (tri[mask] == count - 1).all()
                np.testing.assert_allclose(depth[mask], 1, atol=1e-5)
            return mask, renderer.projection_retries
        finally:
            renderer.close()

    wide = np.array([[-10., 10., 1.], [16., -10., 1.], [42., 22., 1.]])
    one, normal = render("single", 1, wide)
    many, retried = render("overflow", 1024, wide)
    assert normal == 0 and retried == 1
    np.testing.assert_array_equal(one, many)

    # At x=15.5 the left edge includes the pixel. A shift past half a grid unit excludes it.
    for delta, hit in [(.001, True), (.003, False)]:
        edge = np.array([[15.5 + delta, 0., 1.], [15.5 + delta, 32., 1.], [30., 16., 1.]])
        mask, retries = render(f"edge-{delta}", 1, edge)
        assert retries == 0 and bool(mask[15, 15]) == hit
