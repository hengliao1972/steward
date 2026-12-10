"""Compare a baseline Doro policy with one verifier revision on matching seeds."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

from .config import ConfigError, Secret, provider_config
from .providers import make
from .doro_evaluation import goal_groups, trajectory_metrics


def register_doro_round(subparsers) -> None:
    """Add a Phase 1 prompt comparison independent of the toy assembly experiment."""
    parser = subparsers.add_parser("doro-round", help="evaluate, revise and replay a Doro policy")
    parser.add_argument("--scenario", default="test-size-select")
    parser.add_argument("--seeds", type=int, nargs="+", default=[17])
    parser.add_argument("--policy", type=Path, help="starting policy; defaults to the shipped Doro brief")
    parser.add_argument("--experience", type=Path, help="initial cross-task experience from the verifier")
    parser.add_argument("--harness", type=Path, help="installed Doro DSH home")
    parser.add_argument("--output", type=Path, help="parent directory for unique round directories")
    parser.add_argument("--timeout-s", type=float, default=900, help="wall-clock budget per episode")
    parser.set_defaults(fn=run_round)
    review = subparsers.add_parser("doro-review", help="derive candidate Experience from archived World verdicts and Memory")
    review.add_argument("episodes", type=Path, nargs="+", help="console verdict or scored batch episode JSON")
    source = review.add_mutually_exclusive_group()
    source.add_argument("--experience", type=Path, help="previous Experience to revise")
    source.add_argument("--publish-home", type=Path, help="revise and publish the shared Experience in this Doro home")
    review.add_argument("--harness", type=Path, help="Doro home for candidate iterations (default: var/dsh/doro-bot)")
    review.add_argument("--output", type=Path, help="parent of the new candidate directory")
    review.set_defaults(fn=review_experience)
    compare = subparsers.add_parser("doro-compare", help="compare frozen Harness and Experience versions on matched tasks")
    compare.add_argument("--baseline-steward", type=Path, required=True, help="separate baseline steward/ installation")
    compare.add_argument("--candidate-steward", type=Path, help="candidate steward/ installation, defaults to current")
    compare.add_argument("--experience", type=Path, required=True, help="Verifier-authored candidate lessons")
    compare.add_argument("--baseline-experience", type=Path, help="original lessons, defaults to empty")
    compare.add_argument("--policy", type=Path, help="one fixed policy for all four groups")
    compare.add_argument("--model", required=True, help="one Doro model for all episodes")
    compare.add_argument("--scenarios", nargs="+", default=["test-size-select", "test-protected-glass", "report-blue-bowl"])
    compare.add_argument("--seeds", type=int, nargs="+", default=[17])
    compare.add_argument("--max-model-calls", type=int, default=100)
    compare.add_argument("--timeout-s", type=float, default=900)
    compare.add_argument("--output", type=Path)
    compare.set_defaults(fn=run_comparison)


def _save(path: Path, document: dict) -> None:
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(document, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def _verifier_evidence(row: dict) -> dict:
    """Read the agent's decisions and tool feedback alongside the independent World checks."""
    outcome = row["doroOutcome"]
    with Path(outcome["memoryFile"]).open(encoding="utf-8") as stream:
        trajectory = [entry for line in stream if (entry := json.loads(line))["type"] in ("decision", "feedback")]
    for entry in trajectory:
        if entry["type"] == "feedback" and entry.get("status") == "completed":
            for block in entry["content"]:
                if block.get("type") == "text" and '"fromMemory"' in block["text"]:
                    value = json.loads(block["text"])
                    if "fromMemory" in value:
                        del value["fromMemory"]  # The source step appears separately in this trajectory.
                        block["text"] = json.dumps(value, ensure_ascii=False)
    return {"task": row["task"], "scenarioTask": row.get("scenarioTask", row["task"]),
            "initialGoal": row.get("initialGoal"), "sample": row.get("sample", "after_settling"),
            "seed": row.get("seed"), "status": row["status"], "goal": row["goal"],
            "checksByRole": goal_groups(row["goal"]), "progress": trajectory_metrics(trajectory),
            "exit": outcome["reason"], "trajectory": trajectory}


def _episode(directory, policy, home, scenario, seed, timeout, *, environment=None, prepare_world=None):
    from steward.batch import _copy_harness

    directory.mkdir()
    if prepare_world is not None:
        prepare_world(directory / "world")
    local_home = directory / "harness"
    _copy_harness(home, local_home, "doro")
    report = directory / "episode.json"
    command = [sys.executable, "-m", "steward.cli", "--root", str(directory / "world"), "up",
               "--controller", "doro-bot", "--doro-harness", str(local_home), "--doro-policy", str(policy),
               "--doro-experience", str(policy.with_suffix(".experience.txt")),
               "--scenario", scenario, "--seed", str(seed), "--phase", "phase1",
               "--wca-port", "0", "--robot-port", "0", "--api-port", "0", "--world-harness", "",
               "--no-pause-on-perception-fault", "--batch-report", str(report), "--turn-budget-s", str(timeout)]
    env = os.environ.copy() | (environment or {})
    bypass = ",".join(filter(None, (env.get("no_proxy") or env.get("NO_PROXY"), "localhost", "127.0.0.1")))
    env.update(NO_PROXY=bypass, no_proxy=bypass)
    with (directory / "run.log").open("wb") as log:
        proc = subprocess.Popen(command, env=env, stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
        try:
            proc.wait(timeout=timeout)
        except (subprocess.TimeoutExpired, KeyboardInterrupt) as exc:
            (directory / "stop").touch()
            try:
                proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
            if isinstance(exc, KeyboardInterrupt):
                raise
            return {"seed": seed, "status": "timeout", "directory": directory.name}
    if proc.returncode or not report.is_file():
        return {"seed": seed, "status": "error", "error": "episode process failed; see run.log",
                "directory": directory.name}
    record = json.loads(report.read_text(encoding="utf-8"))
    return {"seed": seed, "directory": directory.name, **record}


def _verifier(steward_dir):
    from steward.doro import DEEPSEEK_MODELS, DEFAULT_MODEL, GEMINI_MODELS, api_key_env
    from steward.world.chat import load_env_file

    env = load_env_file(steward_dir / ".env") | os.environ
    model = env.get("DORO_MODEL") or DEFAULT_MODEL
    key_env = api_key_env(model, env)
    key = env.get(key_env)
    if not key:
        raise ConfigError(f"set {key_env} in the server environment or steward/.env")
    protocol = "openai"
    if model in DEEPSEEK_MODELS:
        protocol = "claude"
        base = (env.get("DEEPSEEK_BASE_URL") or "https://api.deepseek.com/anthropic").rstrip("/").removesuffix("/v1")
    elif model in GEMINI_MODELS:
        # The text-only verifier uses Google's Chat Completions compatibility endpoint.
        base = (env.get("DORO_GEMINI_BASE_URL") or "https://generativelanguage.googleapis.com/v1beta").rstrip("/") + "/openai"
    else:
        base = env.get("DORO_OPENAI_BASE_URL") or "https://api.openai.com/v1"
    advisor = make(provider_config({protocol: {"model": model, "base_url": base, "api_key_env": key_env, "effort": ""}}, protocol),
                   Secret(key))
    return model, advisor


def review_experience(args):
    """Keep the prior experience and emit a separate candidate derived from scored episodes."""
    from steward.cli import STEWARD_DIR
    from steward.doro import experience_options, publish_experience, register_candidate, task_outcome

    home = args.publish_home or args.harness or STEWARD_DIR / "var/dsh/doro-bot"
    options = experience_options(home)
    previous_publication = max((src.revision or 0 for src in options.values()), default=0)
    prior_path = args.experience or options["default"].path
    prior = prior_path.read_text(encoding="utf-8") if prior_path else ""
    episodes = []
    for path in args.episodes:
        row = json.loads(path.read_text(encoding="utf-8"))
        if row.get("controller") != "doro-bot" or not row.get("goal") or row.get("status") not in ("passed", "incomplete", "violated"):
            raise ConfigError(f"{path}: expected a scored Doro episode")
        outcome = row.get("doroOutcome") or {}
        try:
            matched = bool(outcome.get("memoryFile")) and task_outcome(Path(outcome["memoryFile"])) == outcome
        except (ValueError, OSError) as error:
            raise ConfigError(f"{path}: cannot read terminal Memory: {error}") from error
        if not matched:
            raise ConfigError(f"{path}: terminal decision does not match Memory")
        episodes.append(_verifier_evidence(row))
    model, advisor = _verifier(STEWARD_DIR)
    reply = advisor.complete("Revise the reusable Experience in the input. Return just the revised plain text. "
                             "Compare each decision and its feedback to independent World outcomes and constraints. "
                             "World scores scenarioTask. Credit a request in task only for effects its checks cover. "
                             "Use initialGoal when available to distinguish prior state from effects of this turn. "
                             "Record the applicable conditions, observable signal and adjustment. A failed episode "
                             "can justify avoiding an ineffective probe. Include successful procedures only if "
                             "independently confirmed. Omit task IDs, coordinates and simulator-only information.",
                             json.dumps({"experience": prior, "episodes": episodes}, ensure_ascii=False))
    if not reply.text.strip():
        raise ConfigError("Verifier returned empty experience")
    root = Path(tempfile.mkdtemp(prefix=time.strftime("experience-%Y%m%d-%H%M%S-"), dir=_output_parent(args.output, STEWARD_DIR)))
    candidate = root / "candidate.experience.txt"
    candidate.write_text(reply.text.strip() + "\n", encoding="utf-8")
    info = {"model": model, "verdicts": [str(p.resolve()) for p in args.episodes],
            "previousSha256": hashlib.sha256(prior.encode()).hexdigest(),
            "candidateSha256": hashlib.sha256(candidate.read_bytes()).hexdigest()}
    _save(root / "review.json", info)
    if args.publish_home:
        try:
            published = publish_experience(home, previous_publication, candidate.read_text(encoding="utf-8"))
        except FileExistsError as error:
            raise ConfigError(f"another Verifier published a revision; candidate saved at {candidate}. Review again against the new version") from error
        selected = published.path
    else:
        selected = register_candidate(home, candidate)
    _save(root / "review.json", info | {"consoleExperience": str(selected.resolve())})
    print(selected if args.publish_home else candidate, flush=True)
    return 0


def run_round(args: argparse.Namespace) -> int:
    """Keep both policies, the independent World verdicts, and the complete comparison on disk."""
    from steward.cli import STEWARD_DIR
    from steward.doro import experience_options, read_policy, register_candidate

    if not math.isfinite(args.timeout_s) or args.timeout_s <= 0 or len(set(args.seeds)) != len(args.seeds):
        raise ConfigError("supply unique seeds and a positive finite timeout")
    model, advisor = _verifier(STEWARD_DIR)
    home = (args.harness or STEWARD_DIR / "var/dsh/doro-bot").resolve()
    if not (home / "profiles/doro/package.json").is_file():
        raise ConfigError(f"Doro profile missing in {home}; run setup-dsh-profiles")
    try:
        policy = read_policy(args.policy)
        experience = (args.experience.read_text(encoding="utf-8") if args.experience
                      else experience_options(home)["default"].text())
    except (ValueError, OSError) as error:
        raise ConfigError(str(error)) from error
    parent = _output_parent(args.output, STEWARD_DIR)
    root = Path(tempfile.mkdtemp(dir=parent, prefix=time.strftime("%Y%m%d-%H%M%S-")))
    summary = root / "comparison.json"
    print(summary, flush=True)
    data = {"controller": "doro-bot", "model": model, "phase": "phase1", "scenario": args.scenario,
            "seeds": args.seeds, "versions": {}, "status": "running"}
    try:
        for version in ("v0", "v1"):
            path = root / f"{version}.txt"
            path.write_text(policy + "\n", encoding="utf-8")
            experience_path = path.with_suffix(".experience.txt")
            experience_path.write_text(experience, encoding="utf-8")
            rows = []
            data["versions"][version] = {"policy": path.name, "experience": experience_path.name,
                                         "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                                         "experienceSha256": hashlib.sha256(experience_path.read_bytes()).hexdigest(),
                                         "episodes": rows}
            _save(summary, data)
            for seed in args.seeds:
                row = _episode(root / f"{version}-seed{seed}", path, home, args.scenario, seed, args.timeout_s)
                rows.append(row)
                _save(summary, data)
                if row["status"] not in ("passed", "incomplete", "violated"):
                    raise ConfigError(f"{version}, seed {seed}: {row['status']}; see {summary}")
            if version == "v0":
                evidence = [_verifier_evidence(row) for row in rows]
                reply = advisor.complete(
                    "Compare each task trajectory with its independent World verdict. Return one JSON object "
                    "with two strings: policy (general decision guidance for Plan, Explore, Reflect, Observe, "
                    "Execute and Exit) and experience (reusable lessons with conditions for applying them). "
                    "For grasping, placement or a new operation, describe the conditions, ordered body controls "
                    "and observed success or failure signals supported by the trajectory. "
                    "Distinguish command arrival, observed goal effects and missing signals. Treat repeated "
                    "unobservable probes as evidence to change measurement. Failed trajectories can support "
                    "conditional negative lessons; describe a successful method only when independently confirmed. "
                    "Separate completion and continuous constraints. Omit episode-specific IDs, coordinates and hidden ground truth.",
                    json.dumps({"policy": policy, "experience": experience, "episodes": evidence}, ensure_ascii=False))
                try:
                    revision = json.loads(reply.text)
                except json.JSONDecodeError as error:
                    raise ConfigError("verifier did not return a JSON policy and experience pair") from error
                if not isinstance(revision, dict) or not all(isinstance(revision.get(key), str)
                        and revision[key].strip() for key in ("policy", "experience")):
                    raise ConfigError("verifier must return nonempty policy and experience strings")
                policy, experience = revision["policy"].strip(), revision["experience"].strip()
        before = data["versions"]["v0"]["episodes"]
        after = data["versions"]["v1"]["episodes"]
        data["pairedResults"] = [
            {"seed": a["seed"], "before": a["status"], "after": b["status"],
             "changeInSatisfiedChecks": b["goal"]["satisfied"] - a["goal"]["satisfied"]}
            for a, b in zip(before, after, strict=True)
        ]
        data["consoleExperience"] = str(register_candidate(home, root / "v1.experience.txt").resolve())
        data["status"] = "complete"
        return 0
    except BaseException as exc:
        data["status"] = "interrupted" if isinstance(exc, KeyboardInterrupt) else "error"
        data["error"] = str(exc)
        raise
    finally:
        _save(summary, data)


def _harness_digest(checkout, bundle):
    """Identify the Python controller, installed Doro tools and profile configuration used in a comparison."""
    digest = hashlib.sha256()
    profile = checkout / "var/dsh/doro-bot/profiles/doro"
    for label, root, files in (
        ("controller", checkout / "src", (checkout / "src/steward").rglob("*.py")),
        ("tools", bundle, (p for p in bundle.iterdir() if p.suffix in {".js", ".json", ".yml"})),
        ("profile", profile, (p for p in profile.iterdir() if p.suffix in {".json", ".yaml", ".yml"})),
    ):
        for file in sorted(files):
            digest.update((label + "/" + file.relative_to(root).as_posix()).encode() + b"\0")
            digest.update(hashlib.sha256(file.read_bytes()).digest())
    return digest.hexdigest()


def run_comparison(args):
    """Cross two frozen Steward installations with two experience files on matched tasks."""
    from steward.cli import STEWARD_DIR
    from steward.doro import read_policy
    from .doro_evaluation import REPORT_TASK, prepare_report_task, score_report

    if (len(set(args.seeds)) != len(args.seeds) or len(set(args.scenarios)) != len(args.scenarios)
            or not math.isfinite(args.timeout_s) or args.timeout_s <= 0 or args.max_model_calls < 1):
        raise ConfigError("supply unique tasks and seeds, a positive timeout and a positive model budget")
    old, new = args.baseline_steward.resolve(), (args.candidate_steward or STEWARD_DIR).resolve()
    if old == new:
        raise ConfigError("use separate frozen baseline and candidate installations")
    for checkout in (old, new):
        if not (checkout / "src/steward/cli.py").is_file() or not (checkout / "var/dsh/doro-bot/profiles/doro/package.json").is_file():
            raise ConfigError(f"expected Steward source and an installed Doro profile in {checkout}")
    bundles = [checkout / "var/dsh/doro-bot/profiles/doro/node_modules/@steward/dsh-bundle-doro" for checkout in (old, new)]
    if bundles[0].resolve() == bundles[1].resolve():
        raise ConfigError("the two profiles resolve the same Doro bundle; freeze separate installations")
    harnesses = {checkout: (bundle, _harness_digest(checkout, bundle)) for checkout, bundle in zip((old, new), bundles, strict=True)}
    root = Path(tempfile.mkdtemp(prefix="ablation-", dir=_output_parent(args.output, STEWARD_DIR)))
    path = root / "comparison.json"
    data = {"model": args.model, "maxModelCalls": args.max_model_calls, "seeds": args.seeds,
            "scenarios": args.scenarios, "status": "running", "groups": {}}
    policy = read_policy(args.policy)
    original = args.baseline_experience.read_text(encoding="utf-8") if args.baseline_experience else ""
    learned = args.experience.read_text(encoding="utf-8")
    print(path, flush=True)
    try:
        for group, checkout, lessons in (("original", old, original), ("harness", new, original),
                                         ("experience", old, learned), ("combined", new, learned)):
            policy_file = root / (group + ".txt")
            policy_file.write_text(policy, encoding="utf-8")
            policy_file.with_suffix(".experience.txt").write_text(lessons, encoding="utf-8")
            records = []
            bundle, expected_digest = harnesses[checkout]
            data["groups"][group] = {"steward": str(checkout), "harnessSha256": expected_digest,
                                     "policySha256": hashlib.sha256(policy.encode()).hexdigest(),
                                     "experienceSha256": hashlib.sha256(lessons.encode()).hexdigest(), "episodes": records}
            for scenario in args.scenarios:
                if not scenario or not all(c.isalnum() or c in "_-" for c in scenario):
                    raise ConfigError(f"invalid scenario name {scenario!r}")
                for seed in args.seeds:
                    directory = root / f"{group}-{scenario}-{seed}"
                    env = {"PYTHONPATH": str(checkout / "src"), "DORO_MODEL": args.model,
                           "DORO_MAX_MODEL_CALLS": str(args.max_model_calls)}
                    row = _episode(directory, policy_file, checkout / "var/dsh/doro-bot", scenario, seed,
                                   args.timeout_s, environment=env,
                                   prepare_world=prepare_report_task if scenario == REPORT_TASK else None)
                    if scenario == REPORT_TASK:
                        score_report(row, directory / "world")
                        _save(directory / "scored-episode.json", row)
                    if _harness_digest(checkout, bundle) != expected_digest:
                        raise ConfigError(f"Harness files changed during the comparison: {checkout}")
                    report = evaluation_record(row, scenario, directory / "world")
                    records.append(report)
                    _save(path, data)
                    if row["status"] not in ("passed", "incomplete", "violated"):
                        raise ConfigError(f"{group}/{scenario}/{seed}: {row['status']}; see {directory}")
        data["status"] = "complete"
    except BaseException as error:
        data.update(status="interrupted" if isinstance(error, KeyboardInterrupt) else "error", error=str(error))
        raise
    finally:
        _save(path, data)
    return 0


def evaluation_record(row, scenario, world):
    """Summarize independent goals and the strongest effect recorded in this task's Memory."""
    record = {k: row[k] for k in ("directory", "seed", "status", "error", "reportErrorM") if k in row}
    record["scenario"] = scenario
    if row.get("doroOutcome"):
        outcome = row["doroOutcome"]
        with Path(outcome["memoryFile"]).open(encoding="utf-8") as stream:
            record.update(trajectory_metrics([json.loads(line) for line in stream]))
        definition = json.loads((world / "scenarios" / (scenario + ".json")).read_text(encoding="utf-8"))["goal"]
        record.update(modelCalls=outcome["modelCalls"], exit=outcome["reason"],
                      checksByRole=goal_groups(row["goal"], definition))
    return record


def _output_parent(output, steward_dir):
    parent = (output or steward_dir / "var/doro-rounds").resolve()
    parent.mkdir(parents=True, exist_ok=True)
    return parent
