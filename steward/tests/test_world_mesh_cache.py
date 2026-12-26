"""A changed scan must be visible to the next scene built in the same process."""

import os
from pathlib import Path
import shutil

from PIL import Image
import pytest

from steward import benchmark_download
from steward.assets import generators, open_meshes, world_files
from steward.scene.mjcf import build_mjcf
from steward.scene.schema import SceneState


@pytest.fixture
def visual(tmp_path, monkeypatch):
    root = tmp_path / "bench"
    monkeypatch.setenv("STEWARD_BENCH_ROOT", str(root))
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    return root / benchmark_download.WORLD / "assets/visual"


def _obj(path, x="0.25"):
    path.parent.mkdir(exist_ok=True, parents=True)
    path.write_text(f"v 0 0 0\nv 1 1 1\nv {x} 0.50 0.50\nf 1 2 3\n")


def test_only_the_known_packet_mesh_can_relocate_from_the_source_tree(tmp_path):
    prefix = "/mnt/sfs_steward/steward-benchmarks/"
    rack = "sources/steward/src/steward/assets/lab_rack/"
    packet = rack + "packet.obj"
    assert world_files._asset_path(tmp_path, prefix + packet) == str(tmp_path / packet)
    other = prefix + rack + "other.obj"
    assert world_files._asset_path(tmp_path, other) == other


def test_same_name_size_and_mtime_still_refresh_the_fitted_scan(visual, monkeypatch):
    source = visual / "polyhaven/wooden_table_02/wooden_table_02.obj"
    _obj(source)
    stamp = source.stat()

    def table(width=1.0):
        return Path(open_meshes.table_mesh(width, 1.0, 1.0)["ref"])

    old = table()
    with monkeypatch.context() as ctx:
        ctx.setattr(open_meshes, "write_mesh", lambda *args: pytest.fail("unexpected refit"))
        assert table() == old
    _obj(source, "0.75")
    os.utime(source, ns=(stamp.st_atime_ns, stamp.st_mtime_ns))
    updated = table()
    assert b"v 0.750000" in updated.read_bytes()
    assert b"v 0.250000" in old.read_bytes()
    assert table(1.0001).read_bytes() != updated.read_bytes()
    source.unlink()
    with pytest.raises(FileNotFoundError):
        table()


def test_uniform_scaling_tracks_the_scan_and_current_installation(visual, tmp_path, monkeypatch):
    relative = "gso/cereal_bowl/cereal_bowl.obj"
    _obj(visual / relative)

    def bowl():
        return open_meshes.bowl_mesh(0.5, 0.2, [1, 1, 1, 1])

    first = bowl()
    other = tmp_path / "other"
    next_source = other / benchmark_download.WORLD / "assets/visual" / relative
    _obj(next_source)
    monkeypatch.setenv("STEWARD_BENCH_ROOT", str(other))
    second = bowl()
    assert first["ref"] != second["ref"]
    assert Path(second["textureFile"]).parent == next_source.parent
    _obj(next_source, "0.75")
    assert b"v 0.750000" in Path(bowl()["ref"]).read_bytes()


def test_legacy_plate_height_is_recomputed_after_replacement(visual):
    source = visual / "gso/fitted/salad_plate-legacy.obj"
    _obj(source)
    plate = {"ref": str(source), "when": "textured"}
    assert open_meshes.fitted_plate(plate, 1.0) == plate
    source.write_text("v 0 0 0\nv 1 1 2\n")
    assert open_meshes.fitted_plate(plate, 1.0)["scale"] == [1.0, 1.0, 0.5]


def test_texture_only_update_changes_the_next_build_without_refitting(visual):
    folder = visual / "gso/salad_plate"
    shutil.copytree(world_files._VISUAL / "gso/salad_plate", folder)
    plate = generators.plate()
    scene = SceneState(mode="world", entities=[plate])
    before = build_mjcf(scene, appearance="textured")
    texture = folder / "salad_plate.png"
    Image.new("RGB", (16, 16), (4, 8, 12)).save(texture)
    after = build_mjcf(scene, appearance="textured")
    assert texture.read_bytes() in after.assets.values()
    assert texture.read_bytes() not in before.assets.values()
    assert after.compile().nmesh == 1


def test_scanned_drawer_uses_part_bytes_whole_extent_and_pose(visual):
    folder = visual / "polyhaven/nightstand"
    for name in ("nightstand.obj", "nightstand-drawer.obj", "nightstand-shell.obj"):
        _obj(folder / name)

    def parts(yaw=0.0):
        geoms = open_meshes.scanned_drawer("nightstand", (1, 1, 1), yaw, (0, 0, 0))
        return tuple(Path(part["ref"]).read_bytes() for part in geoms)

    shell, drawer = parts()
    _obj(folder / "nightstand-drawer.obj", "0.75")
    assert parts()[0] == shell and parts()[1] != drawer
    assert parts(0.5)[1] != parts()[1]
    _obj(folder / "nightstand-shell.obj", "0.65")
    assert b"v 0.650000" in parts()[0]
    _obj(folder / "nightstand.obj", "2.00")
    shell, drawer = parts()
    assert b"v 0.325000" in shell and b"v 0.375000" in drawer


def test_split_drawer_tracks_scan_and_joint_origin(visual):
    source = visual / "polyhaven/sample/sample.obj"
    source.parent.mkdir(parents=True)
    source.write_text("v 0 0 0\nv 0 0 1\nv 0 1 0\nv 1 0 0\nv 1 0 1\nv 1 1 0\nf 1 2 3\nf 4 5 6\n")

    def parts(x):
        geoms = open_meshes.split_drawer_front("sample", (1, 1, 1), 0.0, (0, 1, 0, 1), (x, 0, 0))
        return tuple(Path(part["ref"]).read_bytes() for part in geoms)

    shell, front = parts(0)
    assert parts(0.1)[1] != front
    source.write_text(source.read_text().replace(" 1 0\n", " 0.75 0\n", 1))
    assert parts(0)[0] != shell
