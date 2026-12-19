"""Exercise the published iTHOR layout without installing MolmoSpaces or MuJoCo."""

import gzip
import json
import sys
from types import SimpleNamespace
from zipfile import ZipFile

import pytest

from steward import benchmark_download as cdn, windows_molmo as molmo


CACHE = "assets/molmospaces/cache/"


def test_ithor_escapes_only_resource_names_in_verified_archives(monkeypatch, tmp_path):
    name = CACHE + "scenes/ithor/v1/FloorPlan201_physics/Structural/FP201:Base13_33ed0f34/DarkWood2.png"
    chunk = tmp_path / "chunk.zip"
    with ZipFile(chunk, "w") as archive:
        archive.writestr(name, b"pixels")
        archive.writestr(CACHE + "scene.xml", b'<mesh name="FP201:Base13" file="FP201:Base13/mesh.obj"/>')
        archive.writestr(CACHE + "mesh.obj", b"mtllib FP201:Base13.mtl\n")
        archive.writestr(CACHE + "records.json", b'["FP201:Base13", "FP201:Base13/mesh.obj"]')
        archive.writestr(CACHE + "mjthor_resources_combined_meta.json.gz", gzip.compress(b'["FP201:Base13"]'))
    monkeypatch.setattr(cdn, "_fetch", lambda *args, **kwargs: chunk)
    monkeypatch.setattr(sys, "platform", "win32")
    cdn._unpack(tmp_path.resolve(), "fixture")
    assert (tmp_path / name.replace(":", "%3A")).read_bytes() == b"pixels"
    folder = tmp_path / CACHE
    assert (folder / "scene.xml").read_bytes() == b'<mesh name="FP201:Base13" file="FP201%3ABase13/mesh.obj"/>'
    assert (folder / "mesh.obj").read_bytes() == b"mtllib FP201%3ABase13.mtl\n"
    assert json.loads((folder / "records.json").read_bytes()) == ["FP201:Base13", "FP201%3ABase13/mesh.obj"]
    assert gzip.decompress((folder / "mjthor_resources_combined_meta.json.gz").read_bytes()) == b'["FP201%3ABase13"]'
    for unsafe in (CACHE + "foo:stream", CACHE + "../FP201:Base13", "other/FP201:Base13"):
        with pytest.raises(cdn.DownloadError):
            cdn._path(tmp_path, molmo.portable_path(unsafe))


def test_offline_assets_activate_only_complete_versions_and_resolve_long_meshes(tmp_path, monkeypatch):
    class Manager:
        def install_packages(self, *, skip_linking=False):
            return skip_linking

    cache, assets = tmp_path / "cache", tmp_path / "active"
    (cache / "objects/thor/v1").mkdir(parents=True)
    folder = assets / "objects/thor"
    folder.mkdir(parents=True)
    manifest = "versions.json"
    (cache / manifest).write_text(json.dumps({"objects": {"thor": ["v1"]}}))
    scene = assets / "scenes/test.xml"
    mesh = "folder/" * 38 + "table.obj"
    cdn._materialize(cdn._extended(scene.parent / mesh), b"table")
    spec = SimpleNamespace(meshes=[SimpleNamespace(file=mesh)], textures=[], assets={})
    mj = SimpleNamespace(from_file=lambda name: spec)
    monkeypatch.setitem(sys.modules, "mujoco", SimpleNamespace(MjSpec=mj))
    monkeypatch.setitem(sys.modules, "benchmark_download", cdn)
    monkeypatch.setitem(sys.modules, "molmospaces_resources.constants", SimpleNamespace(LOCAL_MANIFEST_NAME=manifest))
    monkeypatch.setitem(sys.modules, "molmospaces_resources.manager", SimpleNamespace(ResourceManager=Manager))
    monkeypatch.setenv("MLSPACES_CACHE_DIR", str(cache))
    monkeypatch.setenv("MLSPACES_ASSETS_DIR", str(assets))
    monkeypatch.setenv("MLSPACES_CACHE_LOCK", "True")
    with pytest.raises(FileNotFoundError, match="index"):
        molmo.prepare()
    assert not (assets / manifest).exists()
    for filename in ("material-database.json", "material_to_textures.json"):
        (folder / filename).write_text("{}")
    molmo.prepare()
    assert json.loads((assets / manifest).read_bytes()) == {"objects": {"thor": "v1"}}
    assert Manager().install_packages()
    assert mj.from_file(scene).assets == {mesh: b"table"}
