"""RSI entry points, policy archives and cross-generation profile selection."""

import json
from pathlib import Path

import pytest


@pytest.fixture
def commands(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "rsi/src"))
    from steward_rsi import __main__, policy

    def capture(args):
        return args

    for name in ("cmd_review", "cmd_round"):
        monkeypatch.setattr(__main__, name, capture)
    for name in ("review_experience", "run_round", "run_comparison"):
        monkeypatch.setattr(policy, name, capture)
    return __main__.main


def test_batch_and_policy_commands_select_the_intended_inputs(commands, tmp_path):
    assert commands(["round", "--dry-run"]).dry_run
    assert commands(["review", str(tmp_path)]).score == tmp_path
    assert commands(["review", "a.json", "b.json"]).episodes == [Path("a.json"), Path("b.json")]
    assert commands(["round", "--scenario", "scene"]).seeds == [17]
    assert commands(["--config", "a.toml", "doro-round"]).scenario == "test-size-select"
    assert commands(["doro-round", "--scenario", "other"]).scenario == "other"
    assert commands(["doro-review", "a.json"]).episodes == [Path("a.json")]
    for name in ("compare", "doro-compare"):
        assert commands([name, "--baseline-steward", "old", "--experience", "a", "--model", "m"]).cmd == "compare"
    for args in (["round", "--scenario", "a", "--dry-run"], ["round", "--policy", "a"],
                 ["review", "a.json", "--runs", "runs"]):
        with pytest.raises(SystemExit) as exc:
            commands(args)
        assert exc.value.code == 2


def test_legacy_launch_and_environment_resolve_to_native_rsi(tmp_path, monkeypatch):
    from steward import cli
    from steward.world.chat import robot_settings
    from steward.rsi_v11 import ROBOTWIN, builtin_version

    monkeypatch.setattr(cli, "cmd_up", lambda args: args)
    args = cli.main(["up", "--controller", "doro-bot", "--doro-max-model-calls=31"])
    assert args.controller == "rsi" and args.rsi_max_model_calls == 31
    assert cli.main(["up", "--rsi-mode", "native"]).controller == "rsi"
    assert cli.main(["up", "--rsi-mode", "ptc"]).controller == "robot-1"
    assert cli.main(["up", "--controller", "rsi", "--rsi-mode", "ptc"]).controller == "robot-1"
    with pytest.raises(SystemExit):
        cli.main(["up", "--controller", "robot-1", "--rsi-mode", "native"])
    config = tmp_path / ".env"
    config.write_text("RSI_VERSION=v11\n")
    monkeypatch.delenv("RSI_VERSION", raising=False)
    monkeypatch.setenv("DORO_VERSION", "v9")
    assert builtin_version(ROBOTWIN, robot_settings(config)) == "v9"
    monkeypatch.setenv("RSI_VERSION", "v11")
    assert builtin_version(ROBOTWIN, robot_settings(config)) == "v11"


def test_archived_experience_stays_readable_without_copying_it(tmp_path):
    from steward.rsi import experience_options, publish_experience

    old = tmp_path / "doro-bot"
    home = tmp_path / "rsi"
    (old / "profiles/doro").mkdir(parents=True)
    (old / "profiles/doro/package.json").write_text("{}")
    previous = old / "doro-experience/v1.txt"
    previous.parent.mkdir()
    previous.write_text("original")
    assert experience_options(home)["default"].path == previous
    with pytest.raises(FileExistsError):
        publish_experience(home, 0, "conflict")
    current = publish_experience(home, 1, "new")
    assert current.path == home / "rsi-experience/v2.txt"
    assert experience_options(home)["default"] == current
    assert previous.read_text() == "original"


def test_frozen_profile_comparison_accepts_an_old_terminal_decision(commands):
    from steward_rsi.evaluation import episode_outcome

    old = json.loads((Path(__file__).parent / "expected/doro-episode.json").read_text())
    assert episode_outcome(old) == old["doroOutcome"]
    assert episode_outcome({"rsiOutcome": old["doroOutcome"]}) == episode_outcome(old)
