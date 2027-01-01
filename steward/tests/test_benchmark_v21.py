"""Exercise the published v2.1 and v2.2 selectors without downloading assets or calling a policy."""

from collections import Counter
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from steward import benchmark, benchmark_download as cdn
from steward.cli import main


@pytest.fixture
def published_scenes(tmp_path):
    raw = cdn.PACKAGED_SPLIT.read_bytes().replace(b"\r\n", b"\n")
    path = tmp_path / cdn.SPLIT_PATHS["v2.1"]
    path.parent.mkdir()
    path.write_bytes(raw)
    manifest = json.loads(raw)
    scenes = {name: {} for name in manifest["archived"]}
    for group, partitions in manifest["benchmarks"].items():
        for split in partitions.values():
            for entry in split:
                name = entry.get("scenario", group)
                keys = set(entry) - {"scenario"}
                if "task_name" in entry:
                    keys = {"suite", "task-id", "init"}
                params = scenes.get(name, {}).get("params", {}) | {k: "example" for k in keys}
                if name.startswith("libero"):
                    params["init"] = "0"
                scenes[name] = dict(body="test", params=params, port_only=name in manifest["port_only"])
    return scenes


def test_v22_changes_only_the_observation_protocol(tmp_path, published_scenes):
    version, raw = cdn.split_manifest(tmp_path, None)
    pins = json.loads(cdn.PINS.read_bytes())
    assert version == "v2.2" and raw == cdn.packaged_split(pins["splitV22"], version)
    assert not (tmp_path / cdn.SPLIT_PATHS[version]).exists()
    data = json.loads(raw)
    protocol = data.pop("observation_protocol")
    assert protocol["task_manifest_sha256"] == pins["split"]
    assert protocol["profiles"].keys() == data["benchmarks"].keys()
    assert data["version"] == "2.2"
    data["version"] = "2.1"
    test = data["libero_test"]["protocol"]
    assert test.pop("image_resolution_overrides")[0]["image_resolution"] == [128, 128]
    assert test["image_resolution"] == [640, 480]
    test["image_resolution"] = [128, 128]
    assert data == json.loads(cdn.packaged_split(pins["split"]))
    rows = benchmark._select(tmp_path, published_scenes, None, None)
    assert Counter(row["split"] for row in rows) == {"train": 407, "validation": 102, "test": 3545}
    assert all(row["manifestSha256"] == pins["splitV22"] for row in rows)
    sizes = {"robotwin": (640, 480), "robocasa": (640, 480), "metaworld": (480, 480),
             "steward": (2560, 1920), "simplerenv": (640, 512), "libero": (640, 480)}
    for row in rows:
        if row["benchmark"] in sizes:
            camera = row["observation"]["cameras"][0]
            assert (camera["width"], camera["height"]) == sizes[row["benchmark"]]


def test_v22_noise_exceptions_use_global_indices_in_both_views(tmp_path, published_scenes, monkeypatch):
    monkeypatch.setenv("LB_IMG", "256")
    rows = benchmark._select(tmp_path, published_scenes, "test", "libero", "v2.2")
    plus = benchmark._select(tmp_path, published_scenes, "test", "libero-plus")
    noise = [i for i, row in enumerate(rows) if row["perturbation"] == "Sensor Noise"]
    assert noise == [i for start in (193, 243, 293, 343) for i in range(start, start + 7)]
    assert len(rows) == 350 and len(plus) == 200
    for row in rows + plus:
        small = row["liberoIndex"] in noise
        env = {"LB_IMG": "512"}
        benchmark._select_camera_size(env, row)
        assert env["LB_IMG"] == ("128" if small else "640x480")
        sizes = [(c["width"], c["height"]) for c in row["observation"]["cameras"]]
        assert sizes == ([(128, 128)] if small else [(640, 480)]) * 2
    old = benchmark._select(tmp_path, published_scenes, "test", "libero", "v2.1")[0]
    env = {}
    benchmark._select_camera_size(env, old)
    assert env["LB_IMG"] == "256"
    monkeypatch.delenv("LB_IMG")
    env = {}
    benchmark._select_camera_size(env, old)
    assert env["LB_IMG"] == "128"


def test_v22_console_checks_camera_size_and_task_identity(tmp_path, published_scenes, monkeypatch):
    for name in ("libero-plus", "libero-pro"):
        published_scenes[name]["native"] = name
    cache = SimpleNamespace(split_version="v2.2", pins={"groups": {}})
    monkeypatch.setattr(benchmark, "_catalog", lambda args: (tmp_path, published_scenes, cache))
    catalog = benchmark.console_catalog()
    pins = json.loads(cdn.PINS.read_bytes())
    assert catalog["revision"] == pins["splitV22"] and catalog["taxonomyRevision"] == pins["split"]
    plus = catalog["groups"]["libero-plus"]["splits"]["test"]
    for index, size in ((42, [640, 480]), (43, [128, 128])):
        entry = plus[index]
        assert entry["liberoIndex"] == index + 150
        score = dict(task=entry["taskName"], suite=entry["params"]["suite"],
                     task_id=entry["params"]["task-id"], init=0)
        benchmark.check_libero_test(entry, score | {"camera_size": size})
        for bad in (score, score | {"camera_size": [256, 256]}):
            with pytest.raises(benchmark.BenchmarkError, match="camera_size"):
                benchmark.check_libero_test(entry, bad)


def test_v22_cli_lists_the_same_camera_settings_as_the_port(tmp_path, published_scenes, monkeypatch, capsys):
    monkeypatch.setattr(benchmark, "_catalog", lambda args: (tmp_path, published_scenes, None))
    monkeypatch.setattr(benchmark, "_missing", lambda root, spec: [])
    for group, key, value in (("metaworld", "MW_IMG", "480"), ("robocasa", "RC_CAMERA_SIZE", "640x480"),
                              ("robotwin", "RT_CAMERA_TYPE", "Large_D435"), ("libero", "LB_IMG", "640x480")):
        monkeypatch.setenv(key, "old")
        assert main(["benchmark", "list", "--split", "validation", "--split-version", "v2.2",
                     "--benchmark", group]) == 0
        row = json.loads(capsys.readouterr().out.splitlines()[0])
        env = {key: "old"}
        benchmark._select_camera_size(env, row)
        assert row["splitVersion"] == "v2.2" and env[key] == value


def test_v22_corrupt_install_never_downgrades_but_v21_remains_selectable(tmp_path, published_scenes):
    path = tmp_path / cdn.SPLIT_PATHS["v2.2"]
    path.write_bytes(b"{}")
    with pytest.raises(cdn.DownloadError, match="installed v2.2"):
        cdn.split_manifest(tmp_path, None)
    assert cdn.split_manifest(tmp_path, "v2.1")[0] == "v2.1"


def test_v21_protocol_and_source_distribution():
    data = json.loads(cdn.PACKAGED_SPLIT.read_bytes())
    protocol = data["libero_test"]["protocol"]
    assert (protocol["init_state_index"], protocol["episodes_per_task"]) == (0, 1)
    assert (protocol["max_steps"], protocol["control_freq_hz"], protocol["wall_timeout_s"]) == (600, 20, 720)
    assert protocol["image_resolution"] == [128, 128]
    assert data["metadata"]["libero"]["recommended_seeds"]["test_inits"] == "0"
    tasks = data["benchmarks"]["libero"]["test"]
    pro = Counter(row["suite"] for row in tasks[:150])
    assert len(pro) == 15 and set(pro.values()) == {10}
    assert {row["scenario"] for row in tasks[:150]} == {"libero-pro"}
    assert {row["scenario"] for row in tasks[150:]} == {"libero-plus"}


def test_v21_test_order_disjoint_views_and_fixed_initial_states(tmp_path, published_scenes):
    def select(group, split="test"):
        return benchmark._select(tmp_path, published_scenes, split, group, "v2.1")

    rows = select("libero")
    assert len(rows) == 350
    assert [r["index"] for r in rows] == list(range(350))
    assert all(r["holdout"] and r["splitVersion"] == "v2.1" for r in rows)
    assert all(r["params"]["init"] == "0" and r["fixed"] == ["init", "suite", "task-id"] for r in rows)
    pro, plus = select("libero-pro"), select("libero-plus")
    assert [r["liberoIndex"] for r in pro + plus] == list(range(350))
    assert len(pro) == 150 and len(plus) == 200
    assert plus[0]["index"] == 0 and plus[0]["params"]["task-id"] == "2"
    assert plus[0]["taskName"].endswith("_table_12")
    assert Counter(r["perturbation"] for r in pro) == {"lan": 40, "object": 40, "swap": 30, "task": 40}
    assert sorted(Counter(r["perturbation"] for r in plus).values()) == [28] * 3 + [29] * 4
    assert sorted(Counter(r["params"]["suite"] for r in plus).values()) == [50] * 4
    assert len({(r["scenario"], r["params"]["suite"], r["taskName"]) for r in rows}) == 350
    assert len(select("libero", "train")) == 104 and len(select("libero", "validation")) == 26
    assert len(select(None, "train")) == 407 and len(select(None, "validation")) == 102
    test = select(None)
    assert len(test) == 3545 and len([r for r in test if "liberoIndex" in r]) == 350
    assert [r for r in test if "liberoIndex" in r] == pro + plus
    with pytest.raises(benchmark.BenchmarkError, match="test-only"):
        select("libero-plus", "train")


def test_v21_cannot_select_another_initial_state_or_wrong_adapter_task(tmp_path, monkeypatch, published_scenes):
    cache = SimpleNamespace(split_version="v2.1", pins={"groups": {}}, prepare=lambda name: None)
    monkeypatch.setattr(benchmark, "_catalog", lambda args: (tmp_path, published_scenes, cache))
    monkeypatch.setattr(benchmark, "_missing", lambda root, spec: [])
    calls = []
    monkeypatch.setattr(benchmark, "_run_one", lambda *args: calls.append(args[-1]) or 0)
    args = ["--root", str(tmp_path), "up", "--scenario", "bench:libero",
            "--split-version", "v2.1", "--split", "test", "--index", "150"]
    assert main([*args, "--bench-set", "init=1"]) == 2
    assert not calls
    assert main(args) == 0
    row, = calls
    assert (row["scenario"], row["index"], row["sourceIndex"]) == ("bench:libero-plus", 150, 0)
    score = dict(task=row["taskName"], suite="libero_spatial", task_id=2, init=0)
    benchmark.check_libero_test(row, score)
    for key, bad in (("suite", "libero_10"), ("task", "renumbered"), ("init", 1), ("task_id", 7)):
        with pytest.raises(benchmark.BenchmarkError, match="task mismatch"):
            benchmark.check_libero_test(row, score | {key: bad})


def test_damaged_v21_never_silently_reverts_to_v2(tmp_path, published_scenes):
    (tmp_path / cdn.SPLIT_PATHS["v2.1"]).write_bytes(b"{}")
    (tmp_path / cdn.SPLIT_PATHS["v2"]).write_bytes(b"{}")
    with pytest.raises(cdn.DownloadError, match="SHA-256 mismatch"):
        benchmark._select(tmp_path, published_scenes, "test", "libero")


def test_v21_camera_mounts_follow_the_arena_without_overriding_custom_bodies(tmp_path, published_scenes):
    rows = benchmark._select(tmp_path, published_scenes, "test", "libero")
    panda = "libero-mounted-panda"
    suites = {r["params"]["suite"] for r in rows}
    spec = dict(body=panda, suite_bodies={s: panda + "-floor" for s in suites if s.startswith("libero_object")})
    bodies = [benchmark.episode_body(tmp_path, spec, row) for row in rows]
    assert Counter(bodies) == {panda: 198, panda + "-floor": 90, panda + "-living-room": 52, panda + "-study": 10}
    assert bodies[0] == bodies[300] == panda + "-living-room"
    assert bodies[5] == bodies[317] == panda + "-study"
    assert benchmark.episode_body(tmp_path, {"body": "custom"}, rows[0]) == "custom"
    assert benchmark.episode_body(tmp_path, spec, {"params": rows[0]["params"]}) == panda


@pytest.mark.parametrize("room", ["living-room", "study"])
def test_room_profile_is_available_on_an_older_mount(tmp_path, room):
    body = "libero-mounted-panda-" + room
    spec = {"python": "python", "port": ["{python}"], "env": {"STEWARD_PROFILE_PATH": "{root}/{body}.yaml"}}
    _, env = benchmark._command(tmp_path, spec, {}, body, 1234, tmp_path, "native")
    profile = json.loads(Path(env["STEWARD_PROFILE_PATH"]).read_bytes())
    assert profile["id"] == body
    assert any(c["model"] == "agentview" for c in profile["cameras"])
    mounted = tmp_path / (body + ".yaml")
    mounted.write_text(json.dumps(profile), encoding="utf-8")
    _, env = benchmark._command(tmp_path, spec, {}, body, 1234, tmp_path, "native")
    assert Path(env["STEWARD_PROFILE_PATH"]) == mounted


@pytest.mark.parametrize("name", ["libero-pro", "libero-plus"])
def test_libero_uses_shared_python_only_if_standard_entry_is_missing(tmp_path, name):
    scenes = tmp_path / "scenarios"
    scenes.mkdir()
    entry = f"envs/{name}/bin/python"
    common = "envs/libero/bin/python"
    args = SimpleNamespace(bench_root=tmp_path, split=None)

    def choose(path):
        (scenes / "libero.toml").write_text(f"""version = 1
[scene.{name}]
body = "libero-mounted-panda"
python = "{path}"
port = ["port"]
smoke = ["smoke"]
""", encoding="utf-8")
        return benchmark._catalog(args)[1][name]["python"]

    assert choose(entry) == entry
    (tmp_path / common).parent.mkdir(parents=True)
    (tmp_path / common).touch()
    assert choose(entry) == common
    assert choose("custom/bin/python") == "custom/bin/python"
    (tmp_path / entry).parent.mkdir(parents=True)
    (tmp_path / entry).touch()
    assert choose(entry) == entry


def test_base_suite_uses_installed_task_order_for_cli_and_console(tmp_path):
    spec = {"body": "libero-mounted-panda"}
    params = {"suite": "libero_90", "task-id": "1"}
    path = tmp_path / "sources/LIBERO-master/libero/libero/benchmark/libero_suite_task_map.py"
    path.parent.mkdir(parents=True)
    path.write_text('libero_task_map = {"libero_90": ["KITCHEN_SCENE1", "STUDY_SCENE2"]}', encoding="utf-8")
    for selector in ({"name": "libero"}, {"scenario": "bench:libero"}):
        entry = dict(selector, params=params)
        assert benchmark.episode_body(tmp_path, spec, entry) == "libero-mounted-panda-study"
    assert benchmark.episode_body(tmp_path, spec, dict(name="libero-plus", params=params)) == spec["body"]
    path.write_text("libero_task_map = build_tasks()", encoding="utf-8")
    with pytest.raises(benchmark.BenchmarkError, match="camera mount"):
        benchmark.episode_body(tmp_path, spec, entry)
