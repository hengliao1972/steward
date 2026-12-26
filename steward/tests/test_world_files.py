"""Mounted World assets stay read-only and authored scenarios keep precedence."""

from hashlib import sha256
import json
from pathlib import Path
import shutil

import pytest

from steward import benchmark_download as catalog
from steward.assets import open_meshes, world_files
from steward.authoring.service import AuthoringService, BUILTIN_SCENARIOS


STANDALONE = {"open-cookware-stow", "open-fruit-sort", "open-table-declutter"}


@pytest.fixture
def mount(tmp_path, monkeypatch):
    root = tmp_path / "bench"
    monkeypatch.setenv("STEWARD_BENCH_ROOT", str(root))
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    monkeypatch.setattr(catalog, "_open", lambda *a, **kw: pytest.fail("unexpected download"))
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    return root / catalog.WORLD


def test_generated_meshes_use_mounted_sources_and_local_cache(mount, tmp_path, monkeypatch):
    source = mount / "assets/visual/gso/salad_plate"
    shutil.copytree(world_files._VISUAL / "gso/salad_plate", source)
    before = sorted(mount.rglob("*"))
    plate = open_meshes.plate_mesh(0.12, 0.02, [1, 1, 1, 1])
    assert Path(plate["textureFile"]).parent == source
    wall = open_meshes.surface_mesh((2.0, 1.0, 0.1), {}, "wall")
    for mesh in (plate, wall):
        path = Path(mesh["ref"])
        assert catalog._extended(path).is_relative_to(catalog._extended(tmp_path / "cache"))
        assert path.stat().st_size > 0
    assert sorted(mount.rglob("*")) == before
    monkeypatch.setenv("XDG_CACHE_HOME", str(mount / "cache"))
    with pytest.raises(ValueError, match="XDG_CACHE_HOME"):
        open_meshes.plate_mesh(0.10, 0.02, [1, 1, 1, 1])
    assert sorted(mount.rglob("*")) == before


def test_publication_skips_only_paired_worlds_in_the_legacy_catalog(mount, tmp_path):
    from build_benchmark_downloads import world_names

    base = tmp_path / "steward.toml"
    extra = tmp_path / "steward-open.toml"
    paired = {name + "-open" for name in BUILTIN_SCENARIOS}
    base.write_text("".join(f"[scene.{name}]\n" for name in BUILTIN_SCENARIOS))
    extra.write_text("".join(f"[scene.{name}]\n" for name in sorted(paired | STANDALONE)))
    published = set(json.loads(catalog.PINS.read_bytes())["worlds"])
    assert published == set(BUILTIN_SCENARIOS) | STANDALONE == set(world_names(base, extra))
    assert len(published) == 37
    assert all(catalog.retired_world(name) for name in paired)
    assert not any(catalog.retired_world(name) for name in published | {"private-open", "open-fruit-sort-open"})


def test_console_and_gallery_include_only_standalone_open_worlds(mount, tmp_path):
    from render_world_gallery import installed_names
    from preview_worlds import build_world

    root = tmp_path / "local"
    service = AuthoringService(root)
    records = mount / "data/scenarios"
    records.mkdir(parents=True)
    scenes = mount / "data/scenes"
    scenes.mkdir()
    for name in STANDALONE | {"private-open", "puzzle-cat-open"}:
        (records / f"{name}.json").write_text(json.dumps(
            {"name": name, "scene": "example", "task": "mounted", "robots": []}))
    (scenes / "example.json").write_text('{"entities": []}')
    assert STANDALONE == world_files.mounted_variants()
    listed = {row["name"] for row in service.scenario_catalog()}
    assert STANDALONE <= listed and not {"private-open", "puzzle-cat-open"} & listed
    assert service.load_scenario("open-fruit-sort")["task"] == "mounted"
    (root / "scenarios/open-fruit-sort.json").write_text('{"scene": "copy", "task": "authored", "robots":[]}')
    (root / "scenes/copy.json").write_text('{"entities": []}')
    assert service.load_scenario("open-fruit-sort")["task"] == "authored"
    stale = root / "scenarios/puzzle-cat-open.json"
    stale.write_text('{"name": "puzzle-cat-open", "scene": "puzzle-cat-open-v3", "task": "old", "robots": []}')
    names = installed_names(root)
    assert len(names) == len(set(names)) == 41
    assert names == installed_names(mount / "data")
    assert STANDALONE <= set(names) and not {"private-open", "puzzle-cat-open"} & set(names)
    for data in [root, mount / "data"]:
        with pytest.raises(ValueError, match="No installed scenario"):
            build_world("puzzle-cat-open", data)
    assert stale.exists() and (records / stale.name).exists()
    (root / "scenarios/private-open.json").write_text('{"scene": "copy", "task": "mine", "robots":[]}')
    assert "private-open" in installed_names(root)


def test_unmounted_gallery_includes_public_worlds_without_fetching(mount, tmp_path, monkeypatch):
    from render_world_gallery import installed_names
    from steward.authoring.imported_kitchens import SCENARIOS

    monkeypatch.delenv("STEWARD_BENCH_ROOT")
    monkeypatch.setattr(catalog, "MOUNT", tmp_path / "absent")
    root = tmp_path / "empty"
    published = set(json.loads(catalog.PINS.read_bytes())["worlds"])
    names = installed_names(root)
    assert set(names) == published | set(SCENARIOS)
    assert len(names) == len(set(names))
    (root / "scenarios").mkdir(parents=True)
    (root / "scenarios/puzzle-cat-open.json").write_text("{}")
    assert installed_names(root) == names


def test_retiring_paired_worlds_reuses_archives_without_exposing_old_snapshots(mount, tmp_path, monkeypatch):
    monkeypatch.delenv("STEWARD_BENCH_ROOT")
    monkeypatch.setattr(catalog, "MOUNT", tmp_path / "absent")
    previous = tmp_path / "cache/steward/benchmarks/cb6505404a5b7a0f"
    stale = previous / "world-data/current/puzzle-cat-open"
    stale.parent.mkdir(parents=True)
    stale.write_text("stale")
    cache = catalog.DownloadCache()
    assert cache.root == previous
    with pytest.raises(catalog.DownloadError, match="no published World"):
        cache.world("puzzle-cat-open")
    assert stale.read_text() == "stale"
    pins = cache.pins
    pins["groups"]["libero"] = []
    monkeypatch.setattr(catalog, "PINS", tmp_path / "other.json")
    catalog.PINS.write_text(json.dumps(pins))
    assert catalog.DownloadCache().root != previous


@pytest.mark.parametrize("mounted", [True, False])
def test_legacy_open_catalog_does_not_offer_retired_benchmarks(mount, tmp_path, monkeypatch, capsys, mounted):
    from steward.cli import main
    from steward.world_download import sync_world

    name = "puzzle-cat-open"
    path = "scenarios/steward-open.toml"
    data = ("version = 1\n" + "".join(
        f'[scene.{key}]\nbody="example"\npython="py"\nport=["dummy"]\nsmoke=["dummy"]\n'
        for key in sorted(STANDALONE | {name}))).encode()
    if mounted:
        manifest = catalog.installation() / path
        manifest.parent.mkdir(parents=True)
        manifest.write_bytes(data)
    else:
        monkeypatch.delenv("STEWARD_BENCH_ROOT")
        monkeypatch.setattr(catalog, "MOUNT", tmp_path / "absent")
        pins = json.loads(catalog.PINS.read_bytes())
        digest = sha256(data).hexdigest()
        pins["catalog"] = {path: digest}
        monkeypatch.setattr(catalog, "PINS", tmp_path / "pins.json")
        catalog.PINS.write_text(json.dumps(pins))
        cache = catalog.DownloadCache()
        manifest = cache.root / path
        manifest.parent.mkdir(parents=True)
        manifest.write_bytes(data)
    assert main(["benchmark", "list"]) == 0
    assert {json.loads(line)["scenario"] for line in capsys.readouterr().out.splitlines()} == {
        "bench:" + key for key in STANDALONE}
    assert main(["--root", str(tmp_path / "local"), "up", "--scenario", "bench:" + name]) == 2
    assert "unknown external scenario" in capsys.readouterr().err
    assert catalog.published_world(name) is None
    with pytest.raises(catalog.DownloadError, match="no published World"):
        catalog.DownloadCache().prepare(name)
    with pytest.raises(catalog.DownloadError, match="no published World"):
        sync_world(tmp_path / "mirror", name)
    assert manifest.read_bytes() == data


def test_only_geometry_files_relocate_under_the_installation(mount):
    old = "/home/steward-benchmarks/sources/steward/assets/visual/dish.obj"
    texture = "/mnt/sfs_steward/steward-benchmarks/sources/steward/assets/open-objects/dish.png"
    geom = {"kind": "mesh", "ref": old, "textureFile": texture}
    keep = {"kind": "mesh", "ref": "/home/steward-benchmarks/other/dish.obj"}
    link = {"geometry": {"visual": [geom, keep], "collision": [geom]}}
    scene = {"note": old, "entities": [{"body": {"links": [link]}}]}
    mount.mkdir(parents=True)
    path = mount / "sample.json"
    path.write_text(json.dumps(scene))
    relocated = world_files.read_world_scene(path)
    geometry = relocated["entities"][0]["body"]["links"][0]["geometry"]
    assert geometry["visual"][0] == geometry["collision"][0] == {
        "kind": "mesh", "ref": str(mount / "assets/visual/dish.obj"),
        "textureFile": str(mount / "assets/open-objects/dish.png")}
    assert geometry["visual"][1] == keep and relocated["note"] == old
    assert json.loads(path.read_bytes()) == scene
    geom["ref"] = old.replace("dish.obj", "../secret.obj")
    path.write_text(json.dumps(scene))
    with pytest.raises(catalog.DownloadError):
        world_files.read_world_scene(path)


def test_gallery_never_bootstraps_missing_scenarios_on_the_mount(mount):
    from preview_worlds import build_world

    with pytest.raises(ValueError, match="No installed scenario"):
        build_world("phase0-kitchen", mount / "data")
    assert not mount.exists()
