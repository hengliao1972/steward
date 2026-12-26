"""Cold, warm, offline and concurrent-publication behavior for live SFS Worlds."""

import hashlib
import io
import json
from pathlib import Path
from types import SimpleNamespace
from urllib.error import HTTPError, URLError
from urllib.parse import unquote
from urllib.request import Request

import pytest

from steward import benchmark_download as cdn
from steward.authoring.service import AuthoringService

NAME = "test-size-select"
RECORD = f"sources/steward/data/scenarios/{NAME}.json"
SCENE = f"sources/steward/data/scenes/{NAME}-v9.json"
OBJ = "sources/steward/assets/visual/gso/fitted/salad_plate-0.240-0.240-0.031.obj"
TEX = "sources/steward/data/imports/bowl/pattern.png"
PORT = "adapters/steward/episode.py"


def _data(obj):
    return json.dumps(obj).encode()


def _record(text="current"):
    return _data({"name": NAME, "task": text, "scene": NAME + "-v9", "robots": [], "goal": {"kind": text}})


def _scene(obj=OBJ):
    return _data({"entities": [{"id": "w:plate", "body": {"links": [{"geometry": {"visual": [
        {"kind": "mesh", "ref": "/home/steward-benchmarks/" + obj,
         "textureFile": "/mnt/sfs_steward/steward-benchmarks/" + TEX}]}}]}}]})


def _mesh(scene):
    return json.loads(scene.read_bytes())["entities"][0]["body"]["links"][0]["geometry"]["visual"][0]


@pytest.fixture
def public(tmp_path, monkeypatch):
    files = {RECORD: _record(), SCENE: _scene(), OBJ: b"scan", TEX: b"pixels", PORT: b"pinned adapter"}
    pins = {"worlds": {NAME: "old-zip"}, "groups": {},
            "worldRuntime": {PORT: hashlib.sha256(files[PORT]).hexdigest()}}
    monkeypatch.setattr(cdn, "PINS", tmp_path / "pins.json")
    cdn.PINS.write_bytes(_data(pins))
    monkeypatch.setattr(cdn, "MOUNT", tmp_path / "absent")
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    monkeypatch.delenv("STEWARD_BENCH_ROOT", raising=False)
    monkeypatch.setattr(cdn.time, "sleep", lambda _: None)
    requests = []

    def fetch(req, timeout):
        method, url = (req.get_method(), req.full_url) if isinstance(req, Request) else ("GET", req)
        assert url.startswith(cdn.BASE)
        key = unquote(url.removeprefix(cdn.BASE))
        requests.append((method, key))
        payload = files[key]
        if isinstance(payload, Exception):
            raise payload
        if callable(payload):
            payload = payload()
        response = io.BytesIO(payload if method == "GET" else b"")
        response.headers = {"ETag": hashlib.sha256(payload).hexdigest(), "Content-Length": str(len(payload))}
        return response

    monkeypatch.setattr(cdn, "_open", fetch)
    return SimpleNamespace(files=files, requests=requests, cache=cdn.DownloadCache())


def test_same_name_tracks_new_goals_and_replaces_only_changed_resources(public):
    old = public.cache.prepare(NAME)
    assert (old / PORT).read_bytes() == public.files[PORT]
    assert (old / RECORD).read_bytes() == _record()
    mesh = _mesh(old / SCENE)
    plate = Path(mesh["ref"])
    assert plate.parts[-4:] == Path(OBJ).parts[-4:]
    assert plate.read_bytes() == b"scan" and Path(mesh["textureFile"]).read_bytes() == b"pixels"
    public.requests.clear()
    public.files[RECORD] = _record("updated")
    public.files[OBJ] = b"next"
    new = public.cache.prepare(NAME)
    assert new != old and (old / RECORD).read_bytes() == _record()
    assert plate.read_bytes() == b"scan"
    assert Path(_mesh(new / SCENE)["ref"]).read_bytes() == b"next"
    assert (new / RECORD).read_bytes() == _record("updated")
    assert ("GET", OBJ) in public.requests and ("GET", TEX) not in public.requests
    assert ("HEAD", TEX) in public.requests and ("GET", PORT) not in public.requests
    assert ("GET", "downloads/old-zip.zip") not in public.requests


def test_public_goal_and_instruction_reach_authoring_together(public, tmp_path):
    author = AuthoringService(tmp_path / "custom", use_published=True)
    scenario = author.load_scenario(NAME)
    assert scenario["task"] == "current" and scenario["goal"] == {"kind": "current"}
    public.files[RECORD] = _record("next")
    updated = author.load_scenario(NAME)
    assert updated["task"] == "next" and updated["goal"] == {"kind": "next"}


def test_corrupt_local_asset_is_repaired_even_when_remote_tag_is_unchanged(public):
    _, scene = public.cache.world(NAME)
    path = Path(_mesh(scene)["textureFile"])
    path.write_bytes(b"broken")
    public.cache.world(NAME)
    assert path.read_bytes() == b"pixels"
    assert public.requests.count(("GET", TEX)) == 2


def test_metadata_change_during_refresh_keeps_last_complete_offline_copy(public):
    original = public.cache.world(NAME)
    public.files[RECORD] = lambda: _record(str(public.requests.count(("GET", RECORD))))
    with pytest.raises(cdn.DownloadError, match="changed while loading"):
        public.cache.world(NAME)
    public.files[RECORD] = URLError("disconnected")
    with pytest.warns(UserWarning, match="verified cached World"):
        assert public.cache.world(NAME) == original
    Path(_mesh(original[1])["ref"]).write_bytes(b"bad")
    with pytest.raises(cdn.DownloadError, match="invalid cached resource"):
        public.cache.world(NAME)


def test_missing_asset_never_falls_back_to_a_mixed_or_old_pair(public):
    original = public.cache.world(NAME)
    public.files[RECORD] = _record("new")
    public.files[TEX] = HTTPError(TEX, 404, "missing texture", {}, None)
    with pytest.raises(cdn.DownloadError, match="missing texture"):
        public.cache.world(NAME)
    assert original[0].read_bytes() == _record()


@pytest.mark.parametrize("ref", ["adapters/steward/episode.py", "sources/steward/data/imports/../config.toml",
                                  "sources/steward/data/imports/a/../a.obj", "sources/steward/src/steward/fake.obj"])
def test_scene_references_cannot_select_code_or_other_files(public, ref):
    public.files[SCENE] = _scene(ref)
    with pytest.raises(cdn.DownloadError, match="unexpected World resource"):
        public.cache.world(NAME)
    assert public.requests == [("GET", RECORD), ("GET", SCENE)]


def test_current_data_cannot_replace_pinned_executable(public):
    public.files[PORT] = b"changed on server"
    with pytest.raises(cdn.DownloadError, match="SHA-256 mismatch"):
        public.cache.prepare(NAME)


def test_record_cannot_redirect_the_scene_outside_the_catalog(public):
    public.files[RECORD] = _data({"name": NAME, "scene": "../escape", "robots": [], "task": "text"})
    with pytest.raises(cdn.DownloadError, match="invalid SFS scenario"):
        public.cache.world(NAME)
    assert public.requests == [("GET", RECORD)]


def test_new_scene_revision_replaces_neither_previous_files_nor_other_worlds(public):
    _, first = public.cache.world(NAME)
    record = json.loads(public.files[RECORD])
    record["scene"] = NAME + "-v10"
    public.files[RECORD] = _data(record)
    next_scene = SCENE.replace("-v9.", "-v10.")
    public.files[next_scene] = _scene("sources/steward/src/steward/assets/lab_rack/packet.obj")
    public.files["sources/steward/src/steward/assets/lab_rack/packet.obj"] = b"packet"
    latest, scene = public.cache.world(NAME)
    assert first.name.endswith("-v9.json") and Path(_mesh(first)["ref"]).read_bytes() == b"scan"
    assert scene.name.endswith("-v10.json") and Path(_mesh(scene)["ref"]).read_bytes() == b"packet"
    assert json.loads(latest.read_bytes()) == record


def test_mounted_benchmark_uses_installed_python_code_and_utf8_for_sfs_tasks(tmp_path):
    from steward import benchmark

    catalog = tmp_path / "scenarios"
    catalog.mkdir()
    (catalog / "steward.toml").write_text(f'''
version = 1
[scene.{NAME}]
body = "steward-bot"
python = "python"
port = ["{{python}}", "-u", "{PORT}"]
smoke = ["{{python}}", "{PORT}", "--smoke"]
requires = ["{RECORD}", "{SCENE}"]
env = {{ PYTHONPATH = "{{root}}/sources/steward/src" }}
''', encoding="utf-8")
    root, specs, cache = benchmark._catalog(SimpleNamespace(bench_root=tmp_path, split=None))
    assert cache is None
    spec = specs[NAME]
    _, env = benchmark._command(root, spec, {}, spec["body"], 0, tmp_path, "native", smoke=True)
    assert env["STEWARD_BENCH_ROOT"] == str(root)
    assert env["PYTHONUTF8"] == "1"
    assert env["PYTHONPATH"].startswith(str(Path(benchmark.__file__).resolve().parents[1]))
    assert spec["requires"] == [RECORD]
