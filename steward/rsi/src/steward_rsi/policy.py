"""Compare a baseline RSI policy with one verifier revision on matching seeds."""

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
from .evaluation import episode_outcome, cross_body_verdict, feedback_json, goal_groups, toy_efficiency, toy_evidence, trajectory_metrics


EXPERIENCE_SCOPE = (
    "Each new episode starts from a fresh scene. Keep completed steps and object poses in episode Memory. "
    "Write each transferable lesson as observable preconditions, action, verification and recovery. "
    "Label an untested recovery as a hypothesis and name the observation that would test it. "
    "Compare attempted methods by the intended object, support, and post-release evidence at a later exposure. "
    "For repeated failures, name one changed condition and its distinguishing measurement. "
    "For assembly, report each kit's pose checks separately and require independent fastening evidence for each screw. "
    "Use assemblySnapshots when present. If poseGoal.largestPossibleGroup is smaller than poseGoal.entities, "
    "the pose checks cannot connect all entities. Keep that scoring limitation out of operating instructions. "
    "A hole axisZ near +1 means the opening faces up. Two upward wheel openings "
    "on the same side indicate a successful side roll, even if upright template checks fail. Keep the orientation lesson "
    "separate from seating, alignment and authorizedConnection. Describe the visible cues in the experience. "
    "Check bodyTiltDeg, bodyTouchesTable and attachedPartsTouchingTable after release. A fully connected toy "
    "can still rest upside down. Keep attachment, orientation and wheel or landing-gear support distinct. "
    "When assemblyEfficiency is present, compare net connected and aligned holes per 100 model calls on matching tasks. "
    "In executionContinuations, proposed counts readyPlan offers after Execute and withMotion counts those "
    "acknowledged later with at least one completed action. A motion can still fail. Identify avoidable calls after a new "
    "exposure in work, missed recovery opportunities and visual signals that distinguish them. Never treat a "
    "pressReview as a World event. Only recommend operations available in the observed tool schema. "
    "Write reusable operating instructions in the language of the prior experience. Leave out version labels, "
    "episode summaries, step numbers and verifier field names. The controller sees only its tools and sensors."
)


CROSS_BODY_SCOPE = (
    "Maximize the lowest World pass rate across bodies. Preserve every previously passed seed. "
    "Acceptance requires all matched trials to pass within the same call budget. Produce one shared "
    "policy and experience. Condition control choices on observed capabilities and measurements only. "
    "Compare failures at planning, execution, release and reobservation across bodies. Distinguish "
    "successful final states from requested intermediate actions. Never infer an action from a final score. "
)


def round_options(parser):
    """A scenario selects a matched policy comparison within the round command."""
    parser.add_argument("--scenario", help="evaluate, revise and replay a policy in this scenario")
    parser.add_argument("--seeds", type=int, nargs="+")
    parser.add_argument("--bodies", nargs="+", help="compare one shared v9 candidate on two or more bodies")
    parser.add_argument("--max-model-calls", type=int, help="per-episode RSI model call budget (default 100)")
    parser.add_argument("--policy", type=Path, help="starting policy; defaults to the shipped RSI brief")
    parser.add_argument("--experience", type=Path, help="initial cross-task experience from the verifier")
    parser.add_argument("--harness", type=Path, help="installed RSI DSH home")
    parser.add_argument("--output", type=Path, help="parent directory for unique round directories")
    parser.add_argument("--timeout-s", type=float, help="wall-clock budget per episode")


def review_options(review):
    """Accept either a score directory or recorded episode verdicts."""

    review.add_argument("episodes", type=Path, nargs="+", help="one score directory or one or more episode JSON files")
    source = review.add_mutually_exclusive_group()
    source.add_argument("--experience", type=Path, help="previous Experience to revise")
    source.add_argument("--publish-home", type=Path, help="revise and publish the shared Experience in this RSI home")
    review.add_argument("--harness", type=Path, help="RSI home for candidate iterations (default: var/dsh/rsi)")
    review.add_argument("--output", type=Path, help="parent of the new candidate directory")


def register_comparison(subparsers):
    """Compare the two installations without modifying either profile."""
    compare = subparsers.add_parser("compare", help="compare frozen Harness and Experience versions on matched tasks")
    compare.add_argument("--baseline-steward", type=Path, required=True, help="separate baseline steward/ installation")
    compare.add_argument("--candidate-steward", type=Path, help="candidate steward/ installation, defaults to current")
    compare.add_argument("--experience", type=Path, required=True, help="Verifier-authored candidate lessons")
    compare.add_argument("--baseline-experience", type=Path, help="original lessons, defaults to empty")
    compare.add_argument("--policy", type=Path, help="one fixed policy for all four groups")
    compare.add_argument("--model", required=True, help="one RSI model for all episodes")
    compare.add_argument("--scenarios", nargs="+", default=["test-size-select", "test-protected-glass", "report-blue-bowl"])
    compare.add_argument("--seeds", type=int, nargs="+", default=[17])
    compare.add_argument("--max-model-calls", type=int, help="per-task RSI model call budget (default 100)")
    compare.add_argument("--timeout-s", type=float, default=900)
    compare.add_argument("--output", type=Path)
    compare.set_defaults(fn=run_comparison)


def _save(path: Path, document: dict) -> None:
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(document, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def _toy_feedback(value):
    """Keep each decision's result, checks and face measurements without repeating scene inventories."""
    for field in ("currentSkill", "dropped", "timing", "phaseTiming", "log", "scope", "perception",
                  "observationAccounting", "predictedTcpInBase"):
        value.pop(field, None)
    if "objects" in value and ("camera" in value or "views" in value):
        objects = value.pop("objects")
        value["visibleCategories"] = [o["category"] for o in objects]
        value["measuredFaces"] = [{k: obj[k] for k in ("id", "regionIndex", "sizeM", "clipped", "rimPair")
                                   if k in obj} for obj in objects if obj.get("rimPair")]
    elif "objects" in value:
        value["observedTracks"] = {o["id"]: [o.get("category"), o.get("on")] for o in value.pop("objects")
                                   if o.get("observedAt") == value.get("cameraSnapshot", {}).get("t") and "id" in o}
    if "visible" in value:
        value["visibleCategories"] = [o.get("category") for o in value.pop("visible")]
    if "surfaceLandmarks" in value:
        regions = value.pop("surfaceLandmarks").get("regions", [])
        value["measuredFaces"] = [{key: region[key] for key in ("regionIndex", "spanM", "clipped", "rimPair")
                                  if key in region} for region in regions if region.get("rimPair")]


def _verifier_evidence(row: dict, directory: Path | None = None) -> dict:
    """Read the agent's decisions and tool feedback alongside the independent World checks."""
    outcome = episode_outcome(row)
    with Path(outcome["memoryFile"]).open(encoding="utf-8") as stream:
        trajectory = []
        capabilities = None
        for line in stream:
            entry = json.loads(line)
            if entry["type"] == "task":
                capabilities = entry.get("capabilities")
            elif entry["type"] in ("decision", "feedback"):
                trajectory.append(entry)
    progress = trajectory_metrics(trajectory)
    toy = row.get("scenario") == "toy-assembly"
    assembly = toy_evidence(directory) if toy and directory else None
    efficiency = toy_efficiency(assembly, outcome.get("modelCalls"))
    if efficiency:
        progress["assemblyEfficiency"] = efficiency
    for entry in trajectory:
        if entry["type"] == "feedback" and entry.get("status") == "completed":
            for block in entry["content"]:
                if block.get("type") == "text" and (toy or '"fromMemory"' in block["text"]):
                    value = feedback_json(block["text"])
                    if value is None:
                        block["text"] = json.dumps({"feedbackUnavailable": "Only a truncated preview was retained."})
                        continue
                    value.pop("fromMemory", None)  # The source step appears separately in this trajectory.
                    if toy:
                        _toy_feedback(value)
                    block["text"] = json.dumps(value, ensure_ascii=False, separators=(",", ":"))
    return {"task": row["task"], "scenarioTask": row.get("scenarioTask", row["task"]),
            "initialGoal": row.get("initialGoal"), "sample": row.get("sample", "after_settling"),
            "seed": row.get("seed"), "status": row["status"], "goal": row["goal"],
            "checksByRole": goal_groups(row["goal"]), "progress": progress,
            **({"assemblySnapshots": assembly} if toy else {}),
            **({"capabilities": capabilities} if capabilities else {}),
            **({"modelCalls": outcome["modelCalls"]} if "modelCalls" in outcome else {}),
            **({"body": row["body"]} if "body" in row else {}),
            "exit": outcome["reason"], "trajectory": trajectory}


def _cross_body_evidence(entry):
    """Retain each requested operation, control sequence and measured result without repeating images or inventories."""
    attempts = []
    by_call = {}
    for event in entry["trajectory"]:
        if event["type"] == "decision":
            for block in event["content"]:
                if block.get("type") != "tool-call":
                    continue
                attempt = {"step": event["step"], "tool": block["name"]}
                attempts.append(attempt)
                by_call[block.get("id")] = attempt
                try:
                    args = json.loads(block["arguments"])
                except (KeyError, TypeError, ValueError):
                    attempt["invalidArguments"] = True
                    continue
                if isinstance(args, dict):
                    attempt.update({k: args[k] for k in ("planStep", "transfer", "printGrid", "verify", "prepareNext") if k in args})
                    if isinstance(args.get("actions"), list):
                        attempt["actions"] = [a.get("action") for a in args["actions"] if isinstance(a, dict)]
            continue
        attempt = by_call.get(event.get("call"))
        if attempt is None:
            continue
        text = next((b["text"] for b in event["content"] if b["type"] == "text"), "")
        if event.get("status") != "completed":
            attempt["error"] = text[:240]
            continue
        value = feedback_json(text)
        if not value or "feedbackUnavailable" in value:
            attempt["unavailable"] = True
            continue
        result = {k: value[k] for k in ("feasible", "actionIndex", "reason", "state", "message", "nextDecision",
                  "evidence", "placement", "continuation", "rimRiseM", "lidAtParkingArea", "emptyBoxAtParkingArea",
                  "previewIssue", "progress") if k in value}
        if value.get("board"):
            result["board"] = {k: value["board"].get(k) for k in ("aligned", "visible", "required")}
        if value.get("postcondition"):
            result["completed"] = value["postcondition"].get("completed")
            result["hands"] = [{k: g.get("holding") for k, g in sample.get("grippers", {}).items()}
                               for sample in value["postcondition"].get("handSamples", [])]
        if value.get("actions"):
            result["actions"] = [a["action"] for a in value["actions"]]
        if value.get("readyPlan"):
            result["readyPlan"] = value["readyPlan"].get("step")
        attempt["feedback"] = result
    return entry | {"trajectory": attempts}


def _episode(directory, policy, home, scenario, seed, timeout, *, environment=None, prepare_world=None, body=None, limit=None):
    from steward.batch import _copy_harness

    directory.mkdir()
    if prepare_world is not None:
        prepare_world(directory / "world")
    local_home = directory / "harness"
    legacy = not (home / "profiles/rsi/package.json").is_file() and (home / "profiles/doro/package.json").is_file()
    _copy_harness(home, local_home, "doro" if legacy else "rsi")
    report = directory / "episode.json"
    command = [sys.executable, "-m", "steward.cli", "--root", str(directory / "world"), "up",
               "--controller", "rsi", "--rsi-harness", str(local_home), "--rsi-policy", str(policy),
               "--rsi-experience", str(policy.with_suffix(".experience.txt")),
               "--scenario", scenario, "--seed", str(seed),
               "--wca-port", "0", "--robot-port", "0", "--api-port", "0", "--world-harness", "",
               "--no-pause-on-perception-fault", "--batch-report", str(report), "--turn-budget-s", str(timeout)]
    if body is not None:
        command.extend(["--body", body])
    if limit is not None:
        command.extend(["--rsi-max-model-calls", str(limit)])
    env = os.environ.copy() | (environment or {})
    if legacy:
        command[command.index("--controller") + 1] = "doro-bot"
        command = [arg.replace("--rsi-", "--doro-", 1) if arg.startswith("--rsi-") else arg for arg in command]
        env.update({"DORO_" + key[4:]: value for key, value in env.items() if key.startswith("RSI_")})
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
    from steward.rsi import DEEPSEEK_MODELS, DEFAULT_MODEL, GEMINI_MODELS, api_key_env
    from steward.world.chat import robot_settings

    env = robot_settings(steward_dir / ".env")
    model = env.get("RSI_MODEL") or DEFAULT_MODEL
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
        base = (env.get("RSI_GEMINI_BASE_URL") or "https://generativelanguage.googleapis.com/v1beta").rstrip("/") + "/openai"
    else:
        base = env.get("RSI_OPENAI_BASE_URL") or "https://api.openai.com/v1"
    advisor = make(provider_config({protocol: {"model": model, "base_url": base, "api_key_env": key_env, "effort": ""}}, protocol),
                   Secret(key))
    return model, advisor


def review_experience(args):
    """Keep the prior experience and emit a separate candidate derived from scored episodes."""
    from steward.cli import STEWARD_DIR
    from steward.rsi import experience_options, publish_experience, register_candidate, task_outcome

    home = args.publish_home or args.harness or STEWARD_DIR / "var/dsh/rsi"
    options = experience_options(home)
    previous_publication = max((src.revision or 0 for src in options.values()), default=0)
    prior_path = args.experience or options["default"].path
    prior = prior_path.read_text(encoding="utf-8") if prior_path else ""
    episodes = []
    for path in args.episodes:
        row = json.loads(path.read_text(encoding="utf-8"))
        if row.get("controller") not in ("rsi", "doro-bot") or not row.get("goal") or row.get("status") not in ("passed", "incomplete", "violated"):
            raise ConfigError(f"{path}: expected a scored RSI episode")
        outcome = episode_outcome(row)
        try:
            matched = bool(outcome.get("memoryFile")) and task_outcome(Path(outcome["memoryFile"])) == outcome
        except (ValueError, OSError) as error:
            raise ConfigError(f"{path}: cannot read terminal Memory: {error}") from error
        if not matched:
            raise ConfigError(f"{path}: terminal decision does not match Memory")
        episodes.append(_verifier_evidence(row, path.parent))
    model, advisor = _verifier(STEWARD_DIR)
    reply = advisor.complete("Revise the reusable Experience in the input. Return just the revised plain text. "
                             "Compare each decision and its feedback to independent World outcomes and constraints. "
                             "World scores scenarioTask. Credit a request in task only for effects its checks cover. "
                             "Use initialGoal when available to distinguish prior state from effects of this turn. "
                             "Record the applicable conditions, observable signal and adjustment. A failed episode "
                             "can justify avoiding an ineffective probe. Include successful procedures only if "
                             "independently confirmed. Omit task IDs, coordinates and simulator-only information. " + EXPERIENCE_SCOPE,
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
    from steward.rsi import DEFAULT_MAX_MODEL_CALLS, experience_options, read_policy, register_candidate
    from steward.phases import RSI_DEFAULT_PHASE

    bodies = getattr(args, "bodies", None)
    limit = getattr(args, "max_model_calls", None)
    if bodies is not None:
        if len(bodies) < 2 or len(set(bodies)) != len(bodies):
            raise ConfigError("supply two or more distinct bodies")
        if limit is None:
            limit = DEFAULT_MAX_MODEL_CALLS
    if limit is not None and limit < 1:
        raise ConfigError("supply a positive model budget")
    if not math.isfinite(args.timeout_s) or args.timeout_s <= 0 or len(set(args.seeds)) != len(args.seeds):
        raise ConfigError("supply unique seeds and a positive finite timeout")
    model, advisor = _verifier(STEWARD_DIR)
    home = (args.harness or STEWARD_DIR / "var/dsh/rsi").resolve()
    if not (home / "profiles/rsi/package.json").is_file():
        raise ConfigError(f"RSI profile missing in {home}; run setup-dsh-profiles")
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
    data = {"controller": "rsi", "model": model, "phase": RSI_DEFAULT_PHASE, "scenario": args.scenario,
            "seeds": args.seeds, "versions": {}, "status": "running"}
    if bodies:
        data.update(bodies=bodies, harnessVersion="v9", objective="maximize_minimum_pass_rate")
    if limit is not None:
        data["maxModelCalls"] = limit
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
            for index, body in enumerate(bodies or [None]):
                options = {"limit": limit} if limit is not None else {}
                prefix = version
                if bodies:
                    prefix += f"-body{index}"
                    options.update(body=body, environment={"RSI_VERSION": "v9", "RSI_MODEL": model})
                for seed in args.seeds:
                    row = _episode(root / f"{prefix}-seed{seed}", path, home, args.scenario, seed, args.timeout_s, **options)
                    if bodies:
                        row["body"] = body
                    rows.append(row)
                    _save(summary, data)
                    if row["status"] not in ("passed", "incomplete", "violated"):
                        raise ConfigError(f"{prefix}, seed {seed}: {row['status']}; see {summary}")
                    if bodies:
                        with Path(episode_outcome(row)["memoryFile"]).open(encoding="utf-8") as stream:
                            header = json.loads(stream.readline())
                        if (header.get("capabilities", {}).get("embodiment") != body
                                or header.get("version") != "v9" or header.get("maxModelCalls") != limit):
                            raise ConfigError(f"unexpected RSI body, version or budget in {prefix}, seed {seed}")
            if version == "v0":
                evidence = [_verifier_evidence(row) for row in rows]
                if bodies:
                    evidence = [_cross_body_evidence(entry) for entry in evidence]
                reply = advisor.complete(
                    (CROSS_BODY_SCOPE if bodies else "") +
                    "Compare each task trajectory with its independent World verdict. Return one JSON object "
                    "with two strings: policy (general decision guidance for Plan, Explore, Reflect, Observe, "
                    "Execute and Exit) and experience (reusable lessons with conditions for applying them). "
                    "For grasping, placement or a new operation, describe the conditions, ordered body controls "
                    "and observed success or failure signals supported by the trajectory. "
                    "Distinguish command arrival, observed goal effects and missing signals. Treat repeated "
                    "unobservable probes as evidence to change measurement. Failed trajectories can support "
                    "conditional negative lessons; describe a successful method only when independently confirmed. "
                    "Separate completion and continuous constraints. Omit episode-specific IDs, coordinates and hidden ground truth. " + EXPERIENCE_SCOPE,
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
            {"seed": a["seed"], **({"body": a["body"]} if bodies else {}), "before": a["status"], "after": b["status"],
             "changeInSatisfiedChecks": b["goal"]["satisfied"] - a["goal"]["satisfied"]}
            for a, b in zip(before, after, strict=True)
        ]
        if bodies:
            data["crossBody"] = cross_body_verdict(before, after, bodies, args.seeds, limit)
        if not bodies or data["crossBody"]["accepted"]:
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
    """Identify the Python controller, installed RSI tools and profile configuration used in a comparison."""
    digest = hashlib.sha256()
    profile = bundle.parents[2]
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
    from steward.rsi import DEFAULT_MAX_MODEL_CALLS, read_policy
    from .evaluation import REPORT_TASK, prepare_report_task, score_report

    limit = DEFAULT_MAX_MODEL_CALLS if args.max_model_calls is None else args.max_model_calls
    if (len(set(args.seeds)) != len(args.seeds) or len(set(args.scenarios)) != len(args.scenarios)
            or not math.isfinite(args.timeout_s) or args.timeout_s <= 0 or limit < 1):
        raise ConfigError("supply unique tasks and seeds, a positive timeout and a positive model budget")
    old, new = args.baseline_steward.resolve(), (args.candidate_steward or STEWARD_DIR).resolve()
    if old == new:
        raise ConfigError("use separate frozen baseline and candidate installations")
    bundles = []
    for checkout in (old, new):
        directory = checkout / "var/dsh"
        profile = directory / "rsi/profiles/rsi"
        if not (profile / "package.json").is_file():
            profile = directory / "doro-bot/profiles/doro"
        bundle = profile / "node_modules/@steward" / f"dsh-bundle-{profile.name}"
        if not (checkout / "src/steward/cli.py").is_file() or not (profile / "package.json").is_file() or not bundle.is_dir():
            raise ConfigError(f"expected Steward source and an installed native profile in {checkout}")
        bundles.append(bundle)
    if bundles[0].resolve() == bundles[1].resolve():
        raise ConfigError("the two profiles resolve the same RSI bundle; freeze separate installations")
    harnesses = {checkout: (bundle, _harness_digest(checkout, bundle)) for checkout, bundle in zip((old, new), bundles, strict=True)}
    root = Path(tempfile.mkdtemp(prefix="ablation-", dir=_output_parent(args.output, STEWARD_DIR)))
    path = root / "comparison.json"
    data = {"model": args.model, "maxModelCalls": limit, "seeds": args.seeds,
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
                    env = {"PYTHONPATH": str(checkout / "src"), "RSI_MODEL": args.model,
                           "RSI_MAX_MODEL_CALLS": str(limit)}
                    row = _episode(directory, policy_file, bundle.parents[4], scenario, seed,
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
    if episode_outcome(row):
        outcome = episode_outcome(row)
        with Path(outcome["memoryFile"]).open(encoding="utf-8") as stream:
            record.update(trajectory_metrics([json.loads(line) for line in stream]))
        definition = json.loads((world / "scenarios" / (scenario + ".json")).read_text(encoding="utf-8"))["goal"]
        record.update(modelCalls=outcome["modelCalls"], exit=outcome["reason"],
                      checksByRole=goal_groups(row["goal"], definition))
    return record


def _output_parent(output, steward_dir):
    parent = (output or steward_dir / "var/rsi-rounds").resolve()
    parent.mkdir(parents=True, exist_ok=True)
    return parent
