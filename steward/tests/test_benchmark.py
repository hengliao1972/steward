"""Exercise the external scene catalog and real CLI routing without a simulator or model."""

import json
import os
from pathlib import Path
import shutil
import sys
from types import SimpleNamespace

import pytest

from steward import benchmark
from steward.cli import main


@pytest.fixture
def catalog(tmp_path, monkeypatch):
    monkeypatch.setenv("STEWARD_BENCH_ROOT", str(tmp_path))
    directory = tmp_path / "scenarios"
    directory.mkdir()
    manifest = directory / "custom.toml"
    manifest.write_text(f"""version = 1
[scene.custom]
body = "example"
python = '{sys.executable}'
params = {{ task = "move", seed = "0" }}
port = ["{{python}}", "port.py", "--task", "{{task}}"]
smoke = ["{{python}}", "smoke.py", "{{seed}}"]
""", encoding="utf-8")
    return manifest


@pytest.fixture
def partitions(catalog):
    template = catalog.read_text(encoding="utf-8").splitlines(keepends=True)
    catalog.write_text("".join(template) + "".join(template[1:]).replace("scene.custom", "scene.secret"),
                       encoding="utf-8")
    path = catalog.parent.parent / "config/benchmark-splits.v1.json"
    path.parent.mkdir()
    path.write_text(json.dumps({"version": 1, "holdout": "secret", "benchmarks": {
        "custom": {"train": [{"task": "stack"}, {"task": "lift"}],
                   "validation": [{"task": "push"}], "test": [{"task": "turn"}]},
        "secret": {"train": [], "validation": [], "test": [{"task": "hide"}]},
    }}), encoding="utf-8")
    return path


@pytest.fixture
def v2(partitions):
    path = partitions.with_name("benchmark-splits.v2.json")
    data = json.loads(partitions.read_bytes())
    data.update(version=2, holdouts=[data.pop("holdout"), "other"], archived=["old"], port_only=["port"])
    groups = data["benchmarks"]
    groups["libero"] = {"train": [{"task": "pick"}], "validation": [{"task": "place"}], "test": []}
    groups["old"] = {"train": [], "validation": [], "test": []}
    groups["other"] = {"train": [], "validation": [], "test": [{"task": "hold"}]}
    groups["port"] = {"train": [], "validation": [], "test": [{"task": "inspect"}]}
    groups["custom"]["train"].reverse()
    catalog = path.parents[1] / "scenarios/custom.toml"
    scene = catalog.read_text().split("[scene.secret]")[1]
    with catalog.open("a") as file:
        for name in ("libero", "old", "other", "port"):
            file.write(f"[scene.{name}]" + scene)
        file.write("port_only = true\n")
    path.write_text(json.dumps(data))
    return path


def test_mounted_default_uses_v2_and_validates_roles_before_listing(v2, capsys):
    assert main(["benchmark", "list", "--split", "test"]) == 0
    rows = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert {r["benchmark"] for r in rows if r["holdout"]} == {"secret", "other"}
    assert {r["benchmark"] for r in rows} == {"custom", "secret", "other", "port"}
    assert all(r["splitVersion"] == "v2" for r in rows)
    catalog = benchmark.console_catalog()
    assert catalog["revision"] == rows[0]["manifestSha256"]
    assert "old" not in catalog["groups"]
    assert catalog["groups"]["port"]["portOnly"]
    assert set(catalog["groups"]["libero"]["splits"]) == {"train", "validation"}
    assert catalog["groups"]["custom"]["splits"]["train"][0]["params"]["task"] == "lift"
    assert main(["up", "--split", "train", "--scenario", "bench:other"]) == 2
    assert main(["up", "--split", "test", "--scenario", "bench:old"]) == 2
    assert main(["up", "--split", "test", "--scenario", "bench:port", "--bench-mode", "agent"]) == 2


@pytest.mark.parametrize("change", [
    lambda s: s.update(version=1),
    lambda s: s.update(holdouts=["secret", "old"]),
    lambda s: s.update(archived=["unknown"]),
    lambda s: s.update(holdouts=["other", "secret", "secret"]),
    lambda s: s.update(port_only=[]),
    lambda s: s["benchmarks"]["secret"]["validation"].append({"task": "leak"}),
    lambda s: s["benchmarks"]["old"]["test"].append({"task": "archived"}),
    lambda s: s["benchmarks"]["port"]["train"].append({"task": "learn"}),
    lambda s: s["benchmarks"]["other"]["test"].clear(),
    lambda s: s["benchmarks"]["custom"]["test"].clear(),
    lambda s: s["benchmarks"]["libero"]["validation"].append({"task": "pick"}),
])
def test_invalid_v2_never_falls_back_to_installed_v1(v2, change):
    data = json.loads(v2.read_bytes())
    change(data)
    v2.write_text(json.dumps(data))
    assert main(["benchmark", "list", "--split", "train", "--benchmark", "custom"]) == 2


def test_agent_batch_omits_only_the_v2_port_collection(v2, tmp_path, monkeypatch):
    original = benchmark._catalog

    def catalog(args):
        root, scenes, _ = original(args)
        return root, scenes, SimpleNamespace(split_version="v2", pins={"groups": {}}, prepare=lambda name: None)

    calls = []

    def record(args, root, spec, out, result):
        calls.append(result["benchmark"])
        return 0

    monkeypatch.setattr(benchmark, "_catalog", catalog)
    monkeypatch.setattr(benchmark, "_run_one", record)
    args = ["--root", str(tmp_path), "up", "--split", "test", "--all", "--bench-mode"]
    assert main([*args, "agent"]) == 0
    assert calls == ["custom", "secret", "other"]
    calls.clear()
    assert main([*args, "smoke"]) == 0
    assert calls == ["custom", "secret", "other", "port"]


def test_version_is_explicit_and_requires_a_split(partitions, capsys):
    assert main(["benchmark", "list", "--split-version", "v1"]) == 2
    assert main(["benchmark", "list", "--split-version", "v2", "--split", "test"]) == 2
    assert main(["benchmark", "list", "--split-version", "v1", "--split", "test", "--benchmark", "secret"]) == 0
    assert json.loads(capsys.readouterr().out)["splitVersion"] == "v1"


def test_partition_selects_only_assigned_tasks_and_protects_holdout(partitions, capsys):
    assert main(["benchmark", "list", "--split", "train"]) == 0
    rows = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert [(r["index"], r["params"]["task"]) for r in rows] == [(0, "stack"), (1, "lift")]
    assert main(["benchmark", "list", "--split", "test", "--benchmark", "secret"]) == 0
    assert json.loads(capsys.readouterr().out)["holdout"]
    assert main(["up", "--scenario", "bench:secret", "--split", "validation"]) == 2
    assert main(["up", "--scenario", "bench:custom", "--split", "train", "--index", "2"]) == 2
    assert main(["up", "--scenario", "bench:custom", "--split", "train", "--bench-set", "task=turn"]) == 2
    assert "cannot override" in capsys.readouterr().err


@pytest.mark.parametrize("group", ["secret", "custom"])
def test_invalid_partition_rejected_even_when_listing_another_split(partitions, group):
    data = json.loads(partitions.read_text())
    data["benchmarks"][group]["train"].append({"task": "turn"})
    partitions.write_text(json.dumps(data))
    assert main(["benchmark", "list", "--split", "validation"]) == 2


@pytest.mark.skipif(os.name != "posix", reason="Split runs use POSIX adapters")
def test_run_split_writes_one_result_per_scene_and_summary(partitions, tmp_path):
    (tmp_path / "smoke.py").write_text(
        'import os, pathlib\npathlib.Path(os.environ["OUT"], "smoke.json").write_text(\'{"pass":true}\')\n')
    assert main(["--root", str(tmp_path), "up", "--split", "train", "--all"]) == 0
    summary = next(tmp_path.glob("batches/benchmarks/train-*/summary.json"))
    assert json.loads(summary.read_text())["total"] == 2
    results = [json.loads(f.read_text()) for f in summary.parent.glob("*/result.json")]
    assert sorted(r["params"]["task"] for r in results) == ["lift", "stack"]
    assert all(r["manifestSha256"] == json.loads(summary.read_text())["manifestSha256"] for r in results)


def test_all_example_scenarios_can_be_listed_without_installing_the_simulators(catalog, capsys):
    source = Path(__file__).parents[1] / "config/examples/benchmark-scenes.toml"
    shutil.copyfile(source, catalog)
    assert main(["benchmark", "list"]) == 0
    rows = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert len(rows) == 13
    assert [r["scenario"] for r in rows if r["portOnly"]] == ["bench:aloha"]
    assert all(r["missing"] for r in rows)
    assert main(["up", "--scenario", "bench:aloha", "--bench-mode", "agent"]) == 2
    assert main(["up", "--scenario", "bench:libero"]) == 2


def test_catalog_rejects_duplicate_names_and_malformed_manifests(catalog):
    shutil.copyfile(catalog, catalog.with_name("other.toml"))
    assert main(["benchmark", "list"]) == 2
    original = catalog.read_text(encoding="utf-8").replace("scene.custom", "scene.other_name")
    catalog.write_text(original.replace("version = 1", "version = true"), encoding="utf-8")
    assert main(["benchmark", "list"]) == 2
    catalog.write_text(original, encoding="utf-8")
    assert main(["benchmark", "list"]) == 0


def test_unexpected_robot_identity_stops_startup(tmp_path, monkeypatch):
    from io import BytesIO

    (tmp_path / "run.log").write_text("robot port up on 127.0.0.1:1234 ready\n", encoding="utf-8")
    monkeypatch.setattr(benchmark, "urlopen", lambda *a, **kw: BytesIO(b'{"embodiment":"other"}'))
    with pytest.raises(benchmark.BenchmarkError, match="did not identify"):
        benchmark._connect(SimpleNamespace(poll=lambda: None), tmp_path, 1234, "example", 2)


@pytest.mark.parametrize("overrides", [["seed=-1"], ["seed=1", "seed=2"], ["task=../other"], ["out=x"]])
def test_invalid_selectors_never_start_an_adapter(catalog, overrides):
    args = [arg for pair in overrides for arg in ("--bench-set", pair)]
    assert main(["up", "--scenario", "bench:custom", *args]) == 2


def test_default_world_keeps_the_selected_controller(monkeypatch):
    from steward import cli

    calls = []

    def run_world(args):
        calls.append((args.scenario, args.controller, args.rsi_max_model_calls))
        return 0

    monkeypatch.setattr(cli, "cmd_up", run_world)
    assert main(["up"]) == 0
    assert main(["up", "--controller", "rsi", "--rsi-max-model-calls", "4"]) == 0
    assert calls == [("phase0-chores", "robot-1", None), ("phase0-chores", "rsi", 4)]


def test_world_options_do_not_silently_switch_to_external_mode(catalog):
    with pytest.raises(SystemExit) as exc:
        main(["up", "--scenario", "phase0-kitchen", "--bench-mode", "smoke"])
    assert exc.value.code == 2
    assert main(["up", "--scenario", "bench:custom", "--phase", "phase0"]) == 2


def test_score_needs_a_boolean_from_the_evaluator(tmp_path):
    path = tmp_path / "eval.json"
    path.write_text('{"success": "false"}', encoding="utf-8")
    with pytest.raises(benchmark.BenchmarkError):
        benchmark._score(tmp_path)
    path.write_text('{"success": false}', encoding="utf-8")
    assert benchmark._score(tmp_path)["success"] is False


@pytest.mark.skipif(os.name != "posix", reason="External adapters own a POSIX process group")
def test_external_smoke_runs_once_in_a_clean_directory_and_requires_its_own_evidence(catalog, tmp_path, monkeypatch):
    monkeypatch.setenv("EXAMPLE_SECRET_KEY", "private")
    script = tmp_path / "smoke.py"
    script.write_text("""import json, os, sys
from pathlib import Path
assert sys.argv[1] == "12" and "EXAMPLE_SECRET_KEY" not in os.environ
Path(os.environ["OUT"], "smoke.json").write_text(json.dumps({"pass": True}))
""", encoding="utf-8")
    args = ["--root", str(tmp_path), "up", "--scenario", "bench:custom", "--bench-set", "seed=12"]
    assert main(args) == 0
    script.write_text("", encoding="utf-8")
    assert main(args) == 1
    script.write_text("import time; time.sleep(20)", encoding="utf-8")
    assert main([*args, "--bench-timeout", "1"]) == 1
    files = list(tmp_path.glob("batches/benchmarks/*/result.json"))
    assert len(files) == 3
    assert sorted(json.loads(f.read_text())["status"] for f in files) == ["error", "error", "smoke_passed"]


@pytest.mark.parametrize("success", [False, True])
def test_agent_dispatches_only_the_instruction_and_scores_after_teardown(tmp_path, monkeypatch, success):
    from steward import cli
    from steward.world import chat

    events = []
    config = SimpleNamespace(robot_home=tmp_path)
    (tmp_path / "profiles/ego").mkdir(parents=True)
    monkeypatch.setattr(cli, "_chat_config", lambda args: config)
    monkeypatch.setattr(cli, "_segmenter", lambda *args: None)
    api = SimpleNamespace(url="http://127.0.0.1:9999", stop=lambda: events.append("api"))
    runtime = SimpleNamespace(stop=lambda: events.append("runtime"))
    monkeypatch.setattr(cli, "_start_ego", lambda *a, **kw: (runtime, api))
    evaluator = tmp_path / "eval.json"
    evaluator.write_text('{"lang":"move","success":false}', encoding="utf-8")

    def finish():
        events.append("chat")
        evaluator.write_text(json.dumps({"success": success}), encoding="utf-8")

    driver = SimpleNamespace(send=lambda key, value: events.append((key, value)),
                             turn_status=lambda key: (False, None, "session"), stop=finish)
    monkeypatch.setattr(chat, "HarnessChat", lambda *args: driver)
    args = SimpleNamespace(api_port=0, bind_wait=1, segmentation_config="", root=tmp_path)
    result = benchmark._drive(args, SimpleNamespace(poll=lambda: None), tmp_path, "robot", "example", "agent")
    assert result["status"] == ("passed" if success else "incomplete")
    assert events == [("robot", "move"), "chat", "api", "runtime"]


@pytest.mark.parametrize("platform", ["linux", "win32"])
def test_rsi_benchmark_defaults_to_the_configured_sam3_service(tmp_path, monkeypatch, platform):
    from steward import cli

    seen = []

    def start_ego(url, port, out, wait, segmenter, **options):
        seen.append((segmenter.config.service, options["body_controls"]))
        return SimpleNamespace(stop=lambda: None), SimpleNamespace(url="local", stop=lambda: None)

    monkeypatch.setattr(benchmark, "sys", SimpleNamespace(platform=platform))
    monkeypatch.setattr(cli, "_start_ego", start_ego)
    monkeypatch.setattr(benchmark, "_drive_agent", lambda *args, **options: None)
    args = SimpleNamespace(api_port=0, bind_wait=1, segmentation_config=None, root=tmp_path, controller="rsi")
    benchmark._drive(args, None, tmp_path, "robot", "libero-mounted-panda", "agent")
    assert seen == [("sam3", True)]


def test_robocasa_rsi_uses_synchronized_rgbd_and_kitchen_prompts(tmp_path, monkeypatch):
    from steward import cli, rsi_v11
    from steward.ego.motion_errors import TaskCompleted
    from steward.world import maniskill_control

    monkeypatch.setenv("RSI_VERSION", "v11")
    monkeypatch.setattr(maniskill_control, "call", lambda *args, **kwargs: {"t": .05})
    links = []

    def start_ego(url, port, out, wait, segmenter, **options):
        assert options["action_cameras"] and options["body_controls"]
        assert segmenter.config.vocabulary["drawer"] == "drawer"
        assert len(segmenter.config.vocabulary) == 12
        link = options["robot_link"]
        links.append(link)
        score = tmp_path / "eval.json"
        score.write_text('{"success":false}')
        assert link.wait_until(.05, "skill/test") == .05
        score.write_text('{"success":true}')
        with pytest.raises(TaskCompleted):
            link.wait_until(.10, "skill/test")
        return SimpleNamespace(stop=lambda: None), SimpleNamespace(url="local", stop=lambda: None)

    monkeypatch.setattr(cli, "_start_ego", start_ego)
    monkeypatch.setattr(benchmark, "_drive_agent", lambda *args, **options: None)
    args = SimpleNamespace(api_port=0, bind_wait=1, segmentation_config=None, root=tmp_path, controller="rsi")
    benchmark._drive(args, None, tmp_path, "robot", rsi_v11.ROBOCASA, "agent")
    assert len(links) == 1 and links[0].closed


@pytest.mark.parametrize("file_version,override,active", [
    (None, None, True), ("v9", None, False), ("v9", "v11", True), ("v11", "v9", False),
])
def test_robotwin_checks_its_own_score_on_synchronous_commands(tmp_path, monkeypatch, file_version, override, active):
    from steward import cli
    from steward.rsi_v9 import ROBOTWIN
    from steward.ego import runtime
    from steward.ego.motion_errors import TaskCompleted

    monkeypatch.delenv("RSI_VERSION", raising=False)
    if override:
        monkeypatch.setenv("RSI_VERSION", override)
    config = SimpleNamespace(env_file=tmp_path / ".env")
    if file_version:
        config.env_file.write_text(f"RSI_VERSION={file_version}\n")
    monkeypatch.setattr(cli, "_chat_config", lambda args: config)
    monkeypatch.setattr(cli, "_segmenter", lambda *args: None)
    monkeypatch.setattr(benchmark, "_drive_agent", lambda *args, **kwargs: None)
    commands = []

    def command(method, url, cmd, *, timeout):
        assert timeout == runtime.robot_command_timeout_s()
        assert method == "POST" and url == "http://robot/command"
        commands.append(cmd)
        (tmp_path / "eval.json").write_text(json.dumps({"success": len(commands) == 2}))

    def start_ego(*args, **options):
        assert options["body_controls"] and not options.get("action_cameras")
        assert ("robot_link" in options) is active
        if active:
            link = options["robot_link"]
            link.command({"gripper": {"R_link6": "close"}})
            with pytest.raises(TaskCompleted):
                link.command({"joints": {"R_joint1": .1}})
            assert len(commands) == 2
        return SimpleNamespace(stop=lambda: None), SimpleNamespace(url="local", stop=lambda: None)

    monkeypatch.setattr(runtime, "call", command)
    monkeypatch.setattr(cli, "_start_ego", start_ego)
    args = SimpleNamespace(api_port=0, bind_wait=1, segmentation_config=None, root=tmp_path, controller="rsi")
    benchmark._drive(args, None, tmp_path, "http://robot", ROBOTWIN, "agent")


def test_ephemeral_robot_port_uses_the_local_bound_address(tmp_path, monkeypatch):
    from io import BytesIO

    (tmp_path / "run.log").write_text(
        "robot port up on 127.0.0.1:0\nrobot port up on other:4321\nrobot port up on 127.0.0.1:23456 ready\n"
    )
    monkeypatch.setattr(benchmark, "urlopen", lambda *a, **kw: BytesIO(b'{"embodiment":"example"}'))
    assert benchmark._connect(SimpleNamespace(poll=lambda: None), tmp_path, 0, "example", 2) == "http://127.0.0.1:23456"


def test_console_activity_prioritizes_background_motion_and_only_reports_changes(capsys):
    chat = SimpleNamespace(robot_activity=lambda: {"kind": "llm", "since": 5.0})
    runtime = SimpleNamespace(lite=SimpleNamespace(current=None), current_job=None)
    report = benchmark._console_activity(runtime)
    report(chat)
    report(chat)
    runtime.lite.current = dict(id="lite-job-1", skill="move_arms", state="running")
    report(chat)
    runtime.lite.current["state"] = "succeeded"
    runtime.current_job = SimpleNamespace(id="job-1", skill="navigate", state="running")
    report(chat)
    runtime.current_job.state = "failed"
    report(chat)
    rows = [json.loads(line.removeprefix(benchmark.ACTIVITY_PREFIX)) for line in capsys.readouterr().out.splitlines()]
    assert [row["kind"] for row in rows] == ["llm", "skill", "skill", "llm"]
    assert [row["skill"] for row in rows[1:3]] == ["move_arms", "navigate"]
