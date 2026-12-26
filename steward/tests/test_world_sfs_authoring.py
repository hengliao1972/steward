"""Check official scene, instruction and scoring selection without a network or real SFS."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from steward import benchmark_download as downloads, cli
from steward.authoring import service
from steward.authoring.service import AuthoringError, AuthoringService, BUILTIN_SCENARIOS, ROBOT_TESTS


@pytest.fixture
def installation(tmp_path, monkeypatch):
    monkeypatch.delenv("STEWARD_BENCH_ROOT", raising=False)
    monkeypatch.setattr(downloads, "MOUNT", tmp_path / "missing")
    monkeypatch.setattr(downloads, "_open", lambda *a, **kw: pytest.fail("unexpected download"))
    return tmp_path / "bench"


def _write(root, name, task, *, state=None, **fields):
    record = {"name": name, "scene": name, "task": task, "robots": []} | fields
    scenario = root / "scenarios" / f"{name}.json"
    scene = root / "scenes" / (record["scene"] + ".json")
    for path, value in [(scenario, record), (scene, state or {"entities": [], "source": task})]:
        path.parent.mkdir(exist_ok=True, parents=True)
        path.write_text(json.dumps(value), encoding="utf-8")
    return scenario, scene


@pytest.mark.parametrize("name", ["test-size-select", "open-fruit-sort", "phase0-kitchen"])
def test_installation_replaces_stale_builtin_as_one_unit(tmp_path, installation, monkeypatch, name):
    local = tmp_path / "local"
    stale = _write(local, name, "old", goal={"kind": "old"})
    originals = [p.read_bytes() for p in stale]
    monkeypatch.setenv("STEWARD_BENCH_ROOT", str(installation))
    data = installation / downloads.WORLD / "data"
    author = AuthoringService(local)
    for revision in [1, ROBOT_TESTS["test-size-select"].revision]:
        task = f"SFS-{revision}"
        goal = {"kind": "explicit", "version": revision}
        pair = _write(data, name, task, scene=f"snapshot-{revision}", goal=goal, testRevision=revision)
        before = [p.read_bytes() for p in pair]
        author.ensure_scenario(name)
        result = author.load_scenario(name)
        assert result["task"] == result["sceneState"]["source"] == task
        assert result["goal"] == goal
        assert next(row for row in author.scenario_catalog() if row["name"] == name)["task"] == task
        assert [p.read_bytes() for p in pair] == before
        assert [p.read_bytes() for p in stale] == originals


def test_published_instructions_can_change_without_losing_household_checks(tmp_path, installation, monkeypatch):
    name = "cobot-kitchen"
    items = BUILTIN_SCENARIOS["cobot-kitchen"]["spec"]()["entities"]
    state = {"entities": [{"id": item["id"], "asset": {"id": item["asset"]}, "body": {"links": []}}
                          for item in items]}
    data = installation / downloads.WORLD / "data"
    monkeypatch.setenv("STEWARD_BENCH_ROOT", str(installation))
    author = AuthoringService(tmp_path / "local")
    task = "将三只花纹碗按大小叠放，桌上的杯子留在原处。"
    for fields, expected in [({"task": task}, True), ({"task": ""}, False), ({"task": task, "goal": None}, False)]:
        record, _ = _write(data, name, scene="updated-layout", robots=["w:cobot-1"], state=state, **fields)
        before = record.read_bytes()
        loaded = author.load_scenario(name)
        assert loaded["task"] == fields["task"]
        assert bool(loaded.get("goal")) == expected
        assert record.read_bytes() == before


def test_cli_loads_only_the_selected_world_and_reads_current_metadata(tmp_path, installation, monkeypatch):
    name = "test-size-select"
    local = tmp_path / "local"
    _write(local, name, "stale")
    _write(local, "puzzle-cat-open", "stale")
    pair = _write(installation, name, "public", goal={"kind": "official"})
    loaded = []

    def resolve(selected):
        loaded.append(selected)
        return pair

    monkeypatch.setattr(service, "published_world", resolve)
    monkeypatch.setattr(cli, "_chat_config", lambda _: None)
    args = SimpleNamespace(root=local, scenario=None, speed=1, seed=0, wca_port=0, phase=None, freeze_idle=False)
    host = cli._host(args, tmp_path / "run", start=False)
    try:
        host.authoring.scenario_catalog()
        assert not loaded
        result = host.scenario_for(name)
        assert result["goal"] == {"kind": "official"}
        assert next(row for row in host.authoring.scenario_catalog() if row["name"] == name)["task"] == "public"
        assert loaded == [name]
    finally:
        host.stop()


def test_private_scene_and_explicit_local_alias_remain_local(tmp_path, installation, monkeypatch):
    local = tmp_path / "local"
    monkeypatch.setenv("STEWARD_BENCH_ROOT", str(installation))
    author = AuthoringService(local, use_published=True)
    for name in ["test-size-select", "open-fruit-sort", "my-own-open"]:
        _write(installation / downloads.WORLD / "data", name, "official")
        _write(local, name, "local", scene="personal-copy", goal={"kind": "personal"})
        author.ensure_scenario(name)
        assert author.load_scenario(name)["task"] == "local"
        assert author.load_scenario(name)["goal"] == {"kind": "personal"}


def test_unavailable_scene_does_not_mix_installed_and_stale_files(tmp_path, installation, monkeypatch):
    local = tmp_path / "local"
    name = "phase0-chores"
    _write(local, name, "stale")
    data = installation / downloads.WORLD / "data"
    _, scene = _write(data, name, "official")
    scene.unlink()
    monkeypatch.setenv("STEWARD_BENCH_ROOT", str(installation))
    with pytest.raises(AuthoringError, match="published World"):
        AuthoringService(local).load_scenario(name)
    for path in [data, installation]:
        with pytest.raises(AuthoringError, match="writable data root"):
            AuthoringService(path)
    assert not (data / "assets").exists()
    assert not (installation / "assets").exists()


def test_generation_remains_offline_unless_a_publication_is_requested(tmp_path, installation, monkeypatch):
    name = "test-size-select"
    local = tmp_path / "local"
    revision = ROBOT_TESTS[name].revision
    _write(local, name, "old", scene=f"{name}-v{revision}", testRevision=revision)
    assert AuthoringService(local).load_scenario(name)["task"] == ROBOT_TESTS[name].task
    monkeypatch.setenv("STEWARD_BENCH_ROOT", str(installation))
    with pytest.raises(AuthoringError, match="published World"):
        AuthoringService(local, use_published=True).load_scenario(name)


def test_gallery_reads_mounted_version_instead_of_expired_local_builtin(tmp_path, installation, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import preview_worlds

    monkeypatch.setenv("STEWARD_BENCH_ROOT", str(installation))
    name = "phase0-kitchen"
    _write(installation / downloads.WORLD / "data", name, "mounted")
    _write(tmp_path / "local", name, "stale")

    def check_scene(state, **kwargs):
        assert state["source"] == "mounted"
        raise StopIteration

    monkeypatch.setattr(preview_worlds, "WorldSim", check_scene)
    with pytest.raises(StopIteration):
        preview_worlds.build_world(name, tmp_path / "local")
