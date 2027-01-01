"""Exercise cold, offline and damaged caches through the normal Steward CLI."""

import gzip
from hashlib import sha256
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import zipfile

import pytest

from steward import benchmark_download as cdn
from steward.cli import main


@pytest.fixture
def published(tmp_path, monkeypatch):
    monkeypatch.delenv("STEWARD_BENCH_ROOT", raising=False)
    monkeypatch.setattr(cdn, "MOUNT", tmp_path / "unmounted")
    monkeypatch.setattr(cdn, "PINS", tmp_path / "pins.json")
    urls, requests = {}, []

    def snapshot(data):
        digest = sha256(data).hexdigest()
        urls[f"downloads/{digest}.gz"] = gzip.compress(data)
        return digest

    def bundle(name):
        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, "w") as archive:
            archive.writestr(f"sources/steward/data/scenarios/{name}.json", json.dumps({"scene": name}))
            archive.writestr(f"sources/steward/data/scenes/{name}.json",
                             '{"mesh":"/home/steward-benchmarks/sources/steward/assets/box.obj"}')
            archive.writestr("sources/steward/assets/box.obj", "mesh")
            archive.writestr("adapters/steward/episode.py", """
import os, json, pathlib, sys
scene = pathlib.Path("sources/steward/data/scenes", sys.argv[1] + ".json")
assert pathlib.Path(json.loads(scene.read_text())["mesh"]).read_text() == "mesh"
pathlib.Path(os.environ["OUT"], "smoke.json").write_text('{"pass":true}')
""")
        digest = sha256(buffer.getvalue()).hexdigest()
        urls[f"downloads/{digest}.zip"] = buffer.getvalue()
        return digest

    names = ("cat", "dog", "wall", "open-cat")
    catalog = "version = 1\n" + "".join(f"""
[scene.{name}]
body = "test"
python = "envs/steward/bin/python"
requires = ["adapters/steward/episode.py"]
port = ["dummy"]
smoke = ["{{python}}", "adapters/steward/episode.py", "{name}"]
env = {{ PYTHONPATH = "unused" }}
""" for name in (*names[:3], "unseen"))
    splits = {"version": 1, "holdout": "unseen", "benchmarks": {
        "unseen": {"train": [], "validation": [], "test": [{}]},
        "steward": {s: [{"scenario": n}] for s, n in zip(("train", "validation", "test"), names)},
    }}
    pins = {"catalog": {"scenarios/bench.toml": snapshot(catalog.encode())},
            "split": snapshot(json.dumps(splits).encode()), "groups": {"unseen": []},
            "worlds": {name: bundle(name) for name in names}}
    cdn.PINS.write_text(json.dumps(pins))

    def fetch(url, timeout):
        assert url.startswith(cdn.BASE)
        key = url.removeprefix(cdn.BASE)
        requests.append(key)
        return io.BytesIO(urls[key])

    monkeypatch.setattr(cdn, "_open", fetch)
    with TemporaryDirectory() as cache:
        monkeypatch.setenv("XDG_CACHE_HOME", cache)
        yield urls, requests, pins


def test_versioned_downloads_share_assets_and_pin_results_to_the_selected_split(published, tmp_path, capsys):
    urls, requests, pins = published
    cdn.PINS.write_bytes((json.dumps(pins, indent=2) + "\n").encode())
    previous = cdn.DownloadCache().root
    old = pins["split"]
    data = json.loads(gzip.decompress(urls[f"downloads/{old}.gz"]))
    data.update(version=2, holdouts=[data.pop("holdout")], archived=[], port_only=[])
    group = data["benchmarks"]["steward"]
    group["train"], group["validation"] = group["validation"], group["train"]
    raw = json.dumps(data).encode()
    current = sha256(raw).hexdigest()
    pins.update(split=current, splitV1=old)
    cdn.PINS.write_bytes((json.dumps(pins, indent=2) + "\n").encode())
    assert cdn.DownloadCache().root == previous
    args = ["--root", str(tmp_path), "up", "--scenario", "bench:steward", "--split", "train"]
    assert main([*args, "--split-version", "v1"]) == 0
    urls[f"downloads/{current}.gz"] = gzip.compress(b"corrupted")
    assert main(args) == 2
    assert "SHA-256 mismatch" in capsys.readouterr().err
    urls[f"downloads/{current}.gz"] = gzip.compress(raw)
    assert main(args) == 0
    results = [json.loads(path.read_bytes()) for path in tmp_path.rglob("result.json")]
    assert sorted((r["splitVersion"], r["scenario"], r["manifestSha256"]) for r in results) == [
        ("v1", "bench:cat", old), ("v2", "bench:dog", current)]
    urls.clear()
    assert main([*args, "--split-version", "v1"]) == 0
    assert main([*args, "--split-version", "v2"]) == 0
    assert requests.count(f"downloads/{old}.gz") == 1
    assert requests.count(f"downloads/{current}.gz") == 2
    # A v1-only pin set must never read the unverified v2 file in this shared cache.
    pins["split"] = pins.pop("splitV1")
    cdn.PINS.write_bytes((json.dumps(pins, indent=2) + "\n").encode())
    capsys.readouterr()
    assert main(["benchmark", "list", "--split", "train"]) == 0
    assert json.loads(capsys.readouterr().out)["scenario"] == "bench:cat"
    assert main(["benchmark", "list", "--split", "train", "--split-version", "v2"]) == 2


def test_split_fetches_only_selected_world_and_repairs_offline(published, tmp_path):
    urls, requests, pins = published
    assert main(["benchmark", "list", "--split", "validation"]) == 0
    assert len(requests) == 2 and all(path.endswith(".gz") for path in requests)
    args = ["--root", str(tmp_path), "up", "--scenario", "bench:steward", "--split", "validation", "--index", "0"]
    assert main(args) == 0
    assert requests[2:] == ["downloads/" + pins["worlds"]["dog"] + ".zip"]
    mesh = cdn.DownloadCache().root / "sources/steward/assets/box.obj"
    mesh.write_bytes(b"stale")
    urls.clear()
    assert main(args) == 0
    assert mesh.read_text() == "mesh" and len(requests) == 3


def test_corrupt_bundle_never_runs_and_can_be_retried(published, tmp_path, capsys):
    urls, requests, pins = published
    key = "downloads/" + pins["worlds"]["cat"] + ".zip"
    valid = urls[key]
    urls[key] = b"truncated"
    args = ["--root", str(tmp_path), "up", "--scenario", "bench:cat"]
    assert main(args) == 2
    assert "SHA-256 mismatch" in capsys.readouterr().err
    assert not (cdn.DownloadCache().root / key).exists()
    assert not list(tmp_path.rglob("result.json"))
    urls[key] = valid
    assert main(args) == 0
    assert requests.count(key) == 2


def test_standalone_open_world_resolves_assets_and_local_copy_wins(published, tmp_path):
    from steward.authoring.service import AuthoringService

    service = AuthoringService(tmp_path / "data")
    assert Path(service.load_scenario("open-cat")["sceneState"]["mesh"]).is_file()
    (service.root / "scenes/local.json").write_text('{"local":true}')
    (service.root / "scenarios/open-cat.json").write_text('{"scene":"local"}')
    assert service.load_scenario("open-cat")["sceneState"] == {"local": True}


@pytest.mark.parametrize("name", ["../escape", "/absolute", "x/../../escape", "D:/escape", r"..\escape"])
def test_paths_cannot_leave_cache(tmp_path, name):
    with pytest.raises(cdn.DownloadError):
        cdn._path(tmp_path, name)


def test_local_catalog_never_contacts_cdn(published, tmp_path, monkeypatch):
    monkeypatch.setenv("STEWARD_BENCH_ROOT", str(tmp_path))
    assert main(["benchmark", "list"]) == 2
    assert not published[1]


def test_mount_wins_without_configuration(published):
    urls, requests, pins = published
    directory = cdn.MOUNT / "scenarios"
    directory.mkdir(parents=True)
    digest = pins["catalog"]["scenarios/bench.toml"]
    (directory / "bench.toml").write_bytes(gzip.decompress(urls[f"downloads/{digest}.gz"]))
    assert main(["benchmark", "list"]) == 0
    assert not requests


def test_interrupted_package_retries_without_partial_install(published, monkeypatch):
    urls, requests, pins = published
    fetch = cdn._open
    key = "downloads/" + pins["worlds"]["dog"] + ".zip"
    cache = cdn.DownloadCache()

    class Interrupted(io.BytesIO):
        def read(self, size):
            if self.tell():
                raise ConnectionResetError()
            return super().read(10)

    def first_interrupted(url, timeout):
        assert not (cache.root / key).exists()
        if not requests:
            requests.append(key)
            return Interrupted(urls[key])
        return fetch(url, timeout)

    monkeypatch.setattr(cdn, "_open", first_interrupted)
    monkeypatch.setattr(cdn.time, "sleep", lambda _: None)
    cache.prepare("dog")
    assert requests == [key, key]
    assert list((cache.root / "downloads").iterdir()) == [cache.root / key]


def test_sapien_uses_local_runtime_before_downloading_assets(published, monkeypatch):
    cache = cdn.DownloadCache()
    cache.pins["groups"]["robotwin"] = ["missing"]
    spec = {"requires": ["envs/robotwin/lib/python3.10/site-packages/sapien", "sources/RoboTwin"],
            "env": {"LD_PRELOAD": "/server/lib.so", "PYTHONPATH": "{root}/sources/RoboTwin:/server"}}
    cache.portable("robotwin", spec)
    assert spec["requires"] == ["sources/RoboTwin"]
    assert spec["env"] == {"PYTHONPATH": "{root}/sources/RoboTwin"}
    monkeypatch.setattr(cdn, "find_spec", lambda _: None)
    with pytest.raises(cdn.DownloadError, match="SAPIEN"):
        cache.prepare("robotwin")
    assert not published[1]


def test_maniskill_interpreters_are_independent_and_checked_before_download(published, monkeypatch, tmp_path):
    cache = cdn.DownloadCache()
    monkeypatch.setattr(cdn, "find_spec", lambda _: None)
    for version in (2, 3):
        name = f"maniskill{version}"
        python = tmp_path / name / "bin/python"
        python.parent.mkdir(parents=True)
        python.touch(mode=0o755)
        monkeypatch.setenv(f"STEWARD_MANISKILL{version}_PYTHON", str(python))
        cache.pins["groups"][name] = []
    for name in ("maniskill2", "maniskill3"):
        spec = {}
        cache.portable(name, spec)
        assert spec["python"] == str(tmp_path / name / "bin/python")
        cache.prepare(name)
    monkeypatch.setenv("STEWARD_MANISKILL3_PYTHON", str(tmp_path / "absent"))
    fresh = cdn.DownloadCache()
    fresh.pins["groups"]["maniskill3"] = ["missing"]
    with pytest.raises(cdn.DownloadError, match="STEWARD_MANISKILL3_PYTHON"):
        fresh.prepare("maniskill3")
    monkeypatch.setenv("STEWARD_MANISKILL3_PYTHON", "bin/python")
    with pytest.raises(cdn.DownloadError, match="absolute"):
        fresh.portable("maniskill3", {})
    monkeypatch.delenv("STEWARD_MANISKILL3_PYTHON")
    with pytest.raises(cdn.DownloadError, match="SAPIEN.*STEWARD_MANISKILL3_PYTHON"):
        fresh.prepare("maniskill3")
    assert not published[1]


def test_native_catalog_does_not_install_kitchens(tmp_path, monkeypatch):
    from steward.authoring.imported_kitchens import SCENARIOS
    from steward.authoring.service import AuthoringService

    monkeypatch.delenv("STEWARD_BENCH_ROOT", raising=False)
    monkeypatch.setattr(cdn, "MOUNT", tmp_path / "absent")
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    monkeypatch.setattr(cdn, "_open", lambda *a, **kw: pytest.fail("unexpected download"))
    catalog = {row["name"]: row for row in AuthoringService(tmp_path / "data").scenario_catalog()}
    assert set(cdn.bundle_scenes("robocasa365")) == set(SCENARIOS)
    assert all(catalog[name]["task"] for name in SCENARIOS)
    assert not (tmp_path / "cache" / "steward").exists()


def test_native_bundle_mount_download_and_reuse(published, tmp_path, monkeypatch):
    urls, requests, pins = published
    data = io.BytesIO()
    scenes = {}
    base = "sources/steward/assets/kitchens/"
    with zipfile.ZipFile(data, "w") as archive:
        for name in ("coffee", "cabinet"):
            archive.writestr(base + name + "/manifest.json", name)
            scenes[name] = {"manifest": sha256(name.encode()).hexdigest()}
        archive.writestr(base + "resources/mesh", "shared")
    digest = sha256(data.getvalue()).hexdigest()
    key = f"downloads/{digest}.zip"
    urls[key] = data.getvalue()
    pins["bundles"] = {"kitchens": {"archive": digest, "scenes": scenes}}
    cdn.PINS.write_text(json.dumps(pins))

    monkeypatch.setenv("STEWARD_BENCH_ROOT", str(tmp_path))
    with pytest.raises(cdn.DownloadError, match="missing or outdated"):
        cdn.bundle_directory("kitchens", "coffee")
    local = tmp_path / base / "coffee"
    local.mkdir(parents=True)
    (local / "manifest.json").write_text("coffee")
    assert cdn.bundle_directory("kitchens", "coffee") == local
    assert not requests

    monkeypatch.delenv("STEWARD_BENCH_ROOT")
    for name in scenes:
        folder = cdn.bundle_directory("kitchens", name)
        assert (folder / "manifest.json").read_text() == name
        assert (folder.parent / "resources/mesh").read_text() == "shared"
    assert requests == [key]


def test_up_native_root_reaches_child_processes_and_restores_env(monkeypatch, tmp_path):
    from steward import cli

    monkeypatch.setenv("STEWARD_BENCH_ROOT", "previous")
    monkeypatch.setattr(cli, "cmd_up", lambda args: cdn.installation())
    assert main(["up", "--scenario", "robocasa365-open-cabinet", "--bench-root", str(tmp_path)]) == tmp_path
    assert cdn.installation() == Path("previous")


def test_v22_reuses_cache_and_keeps_v21_pinned(published):
    urls, requests, pins = published
    pins.update(splitV1=pins["split"], splitV2=sha256(b"v2").hexdigest(),
                split=sha256(cdn.PACKAGED_SPLIT.read_bytes().replace(b"\r\n", b"\n")).hexdigest())
    cdn.PINS.write_text(json.dumps(pins))
    previous = cdn.DownloadCache()
    previous.catalog("test")
    old = previous.root / cdn.SPLIT_PATHS["v2.1"]
    target = previous.root / cdn.SPLIT_PATHS["v2.2"]
    current = cdn.PACKAGED_SPLIT.with_name(target.name).read_bytes().replace(b"\r\n", b"\n")
    pins["splitV22"] = sha256(current).hexdigest()
    cdn.PINS.write_text(json.dumps(pins))
    cache = cdn.DownloadCache()
    assert cache.root == previous.root
    urls.clear()
    requests.clear()
    for version in (None, "v2.1", "v2.2"):
        cache.catalog("test", version)
        assert cache.split_version == (version or "v2.2")
        assert target.read_bytes() == current and sha256(old.read_bytes()).hexdigest() == pins["split"]
        if version is None:
            target.write_bytes(b"corrupt")
            cache.catalog("test")
    assert not requests
    old.unlink()
    target.unlink()
    (cache.root / cdn.SPLIT_PATHS["v2"]).write_bytes(b"v2")
    assert cdn.split_manifest(cache.root, None) == ("v2.2", current)
    assert cdn.split_manifest(cache.root, "v2.1")[0] == "v2.1"
    assert cdn.split_manifest(cache.root, "v2") == ("v2", b"v2")


def test_v21_reuses_installed_assets_and_repairs_only_the_pinned_split(published):
    urls, requests, pins = published
    cdn.PINS.write_bytes((json.dumps(pins, indent=2) + "\n").encode())
    previous = cdn.DownloadCache().root
    old, current = pins["split"], sha256(b"v2").hexdigest()
    digest = sha256(cdn.PACKAGED_SPLIT.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    pins.update(splitV1=old, splitV2=current, split=digest)
    cdn.PINS.write_text(json.dumps(pins))
    urls[f"downloads/{current}.gz"] = gzip.compress(b"v2")
    cache = cdn.DownloadCache()
    assert cache.root == previous
    cache.catalog("test")
    assert cache.split_version == "v2.1"
    target = previous / cdn.SPLIT_PATHS["v2.1"]
    assert sha256(target.read_bytes()).hexdigest() == digest
    assert f"downloads/{current}.gz" not in requests
    cache.catalog("test", "v2")
    cache.catalog("test", "v1")
    assert (previous / cdn.SPLIT_PATHS["v2"]).read_bytes() == b"v2"
    target.write_bytes(b"corrupt")
    urls.clear()
    cache.catalog("test")
    assert sha256(target.read_bytes()).hexdigest() == digest
