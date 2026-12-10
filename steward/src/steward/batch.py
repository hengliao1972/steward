"""Run one isolated Steward episode per scenario in the selected dataset splits."""

from __future__ import annotations

import argparse
from collections import deque
from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time

from steward.world.chat import _terminate


SPLITS = ("train", "validation", "test")
STEWARD_DIR = Path(__file__).resolve().parents[2]
MANIFEST = STEWARD_DIR / "docs" / "robot-test-scenarios" / "scene-splits.v1.json"
STOP_GRACE_S = 25.0


def register_batch(subparsers) -> None:
    """Register the dataset runner with the Steward CLI's shared data root."""
    parser = subparsers.add_parser("batch", help="run dataset scenarios with bounded process concurrency")
    parser.add_argument("--workers", type=int, default=2, help="maximum concurrent scenes (default: 2)")
    parser.add_argument("--manifest", type=Path, help="version 1 scene split JSON (default: bundled manifest)")
    parser.add_argument("--splits", choices=SPLITS, nargs="+", default=("train", "test"),
                        help="dataset splits to run (default: train test)")
    parser.add_argument("--seed", type=int, default=17, help="World seed for each episode (default: 17)")
    parser.add_argument("--timeout-s", type=float, default=900.0, help="wall seconds per scene (default: 900)")
    parser.add_argument("--robot-harness", type=Path, default=STEWARD_DIR / "var" / "dsh" / "robot-1",
                        help="DSH home supplying the Ego profile and starting capability library")
    parser.add_argument("--dry-run", action="store_true", help="print the selected scenes without starting workers")
    parser.set_defaults(fn=cmd_batch)


def load_splits(path: Path = MANIFEST, *, require_complete: bool = True) -> dict[str, list[str]]:
    """Read unique built-in scene IDs from a version 1 manifest, optionally requiring every built-in."""
    from steward.authoring.service import BUILTIN_SCENARIOS

    data = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(data, dict) or data.get("version") != 1:
        raise ValueError("expected a version 1 scene split manifest")
    splits = {}
    used = set()
    for name in SPLITS:
        if not require_complete and name not in data:
            continue
        scenes = data.get(name)
        if not isinstance(scenes, list) or (require_complete and not scenes):
            raise ValueError(f"split {name!r} must be an array of scene IDs")
        for scene in scenes:
            if not isinstance(scene, str) or scene not in BUILTIN_SCENARIOS:
                raise ValueError(f"unknown built-in scene in {name}: {scene!r}")
            if scene in used:
                raise ValueError(f"duplicate scene ID: {scene}")
            used.add(scene)
        splits[name] = scenes
    if require_complete:
        missing = set(BUILTIN_SCENARIOS) - used
        if missing:
            raise ValueError(f"scenes missing from the manifest: {', '.join(sorted(missing))}")
    return splits


def _write_json(path: Path, value: dict) -> None:
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def _copy_harness(source: Path, home: Path, profile_name: str = "ego") -> None:
    """Create a fresh profile sharing installed modules but no sessions or workspace."""
    profile = source / "profiles" / profile_name
    destination = home / "profiles" / profile_name
    shutil.copytree(profile, destination, ignore=shutil.ignore_patterns("node_modules", ".plugin-manager"))
    modules = profile / "node_modules"
    if modules.is_dir():
        modules = modules.resolve()
        link = destination / "node_modules"
        if os.name == "nt":
            from _winapi import CreateJunction

            CreateJunction(str(modules), str(link))
        else:
            link.symlink_to(modules, target_is_directory=True)
    capabilities = source / "steward-capabilities"
    if profile_name == "ego" and capabilities.is_dir():
        shutil.copytree(capabilities, home / capabilities.name)


@dataclass(frozen=True)
class SceneJob:
    """One manifest member and its private output directory."""

    split: str
    scene: str
    directory: Path


@dataclass
class _Worker:
    job: SceneJob
    process: subprocess.Popen
    deadline: float
    stop_reason: str | None = None

    def request_stop(self, reason: str) -> None:
        (self.job.directory / "stop").touch()
        self.stop_reason = reason
        self.deadline = time.monotonic() + STOP_GRACE_S

    def force_stop(self) -> None:
        if self.process.poll() is not None:
            return
        try:
            _terminate(self.process)
            self.process.wait(timeout=3)
        except subprocess.TimeoutExpired:
            self.process.kill()
            self.process.wait()


def _worker_command(job: SceneJob, args: argparse.Namespace) -> list[str]:
    home = job.directory / "dsh"
    _copy_harness(args.robot_harness, home)
    return [sys.executable, "-m", "steward.cli", "--root", str(job.directory / "data"), "up",
            "--scenario", job.scene, "--seed", str(args.seed), "--wca-port", "0", "--robot-port", "0",
            "--api-port", "0", "--world-harness", "", "--robot-harness", str(home),
            "--no-pause-on-perception-fault", "--batch-report", str(job.directory / "episode.json")]


def _record(job: SceneJob, outcome: dict) -> dict:
    result = {"split": job.split, "scenario": job.scene, "directory": str(job.directory)} | outcome
    _write_json(job.directory / "result.json", result)
    print(json.dumps({"scenario": job.scene, "status": result["status"]}), flush=True)
    return result


def _collect(worker: _Worker) -> dict:
    try:
        outcome = json.loads((worker.job.directory / "episode.json").read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        outcome = {"status": "error", "error": f"no usable episode report ({exc}); see run.log"}
    code = worker.process.returncode
    if code and outcome["status"] != "error":
        outcome.update(status="error", error="worker exited during the episode or cleanup; see run.log")
    if worker.stop_reason:
        outcome["status"] = worker.stop_reason
    return _record(worker.job, outcome | {"exitCode": code})


def _run_jobs(jobs: list[SceneJob], args: argparse.Namespace, stopped: threading.Event) -> list[dict]:
    pending = deque(jobs)
    active: list[_Worker] = []
    results = {}
    try:
        while pending or active:
            while pending and len(active) < args.workers and not stopped.is_set():
                job = pending.popleft()
                try:
                    with (job.directory / "run.log").open("wb") as log:
                        process = subprocess.Popen(
                            _worker_command(job, args), stdin=subprocess.DEVNULL, stdout=log,
                            stderr=subprocess.STDOUT, env=os.environ | {"PYTHONIOENCODING": "utf-8"},
                            start_new_session=True,
                            creationflags=subprocess.CREATE_NEW_PROCESS_GROUP if os.name == "nt" else 0,
                        )
                    active.append(_Worker(job, process, time.monotonic() + args.timeout_s))
                except OSError as exc:
                    results[job] = _record(job, {"status": "error", "error": str(exc)})
            if stopped.is_set():
                while pending:
                    job = pending.popleft()
                    results[job] = _record(job, {"status": "not-run"})
            for worker in active[:]:
                if worker.process.poll() is not None:
                    results[worker.job] = _collect(worker)
                    active.remove(worker)
                elif worker.stop_reason is None and stopped.is_set():
                    worker.request_stop("cancelled")
                elif time.monotonic() >= worker.deadline:
                    if worker.stop_reason is None:
                        worker.request_stop("timeout")
                    else:
                        worker.force_stop()
            if active:
                time.sleep(0.1)
    finally:
        for worker in active:
            worker.force_stop()
    return [results[job] for job in jobs]


def cmd_batch(args: argparse.Namespace) -> int:
    """Run the requested splits and write a summary even when individual episodes fail."""
    if args.workers < 1 or args.timeout_s <= 0 or not math.isfinite(args.timeout_s):
        raise SystemExit("steward batch: --workers and --timeout-s must be positive and finite")
    path = args.manifest or MANIFEST
    try:
        path = path.resolve()
        manifest = load_splits(path, require_complete=args.manifest is None)
        splits = {}
        for split in dict.fromkeys(args.splits):
            if not manifest.get(split):
                raise ValueError(f"split {split!r} contains no scenes; use --splits to select a populated split")
            splits[split] = manifest[split]
    except (OSError, ValueError) as exc:
        raise SystemExit(f"steward batch: could not load {path}: {exc}") from None
    plan = {"manifest": str(path), "workers": args.workers, "seed": args.seed, "timeoutS": args.timeout_s,
            "splits": splits}
    if args.dry_run:
        print(json.dumps(plan, indent=2))
        return 0

    args.robot_harness = args.robot_harness.resolve()
    if not (args.robot_harness / "profiles" / "ego" / "package.json").is_file():
        raise SystemExit(f"steward batch: Ego profile missing in {args.robot_harness}; set up the Ego Harness first")
    runs = Path(args.root).resolve() / "batches"
    runs.mkdir(parents=True, exist_ok=True)
    directory = Path(tempfile.mkdtemp(prefix=time.strftime("%Y%m%d-%H%M%S-"), dir=runs))
    baseline = directory / "harness"
    try:
        _copy_harness(args.robot_harness, baseline)
    except OSError as exc:
        raise SystemExit(f"steward batch: could not prepare the Ego profile in {baseline}: {exc}") from None
    args.robot_harness = baseline
    jobs = [SceneJob(split, scene, directory / scene) for split, scenes in splits.items() for scene in scenes]
    for job in jobs:
        job.directory.mkdir()
    summary = directory / "summary.json"
    print(json.dumps({"summary": str(summary), "scenes": len(jobs), "workers": args.workers}), flush=True)

    stopped = threading.Event()
    handlers = {sig: signal.signal(sig, lambda *_: stopped.set()) for sig in (signal.SIGINT, signal.SIGTERM)}
    try:
        results = _run_jobs(jobs, args, stopped)
    finally:
        for sig, handler in handlers.items():
            signal.signal(sig, handler)
    _write_json(summary, plan | {"results": results})
    if stopped.is_set():
        return 130
    return int(any(row["status"] in ("error", "timeout") for row in results))


def score_episode(host, pump, report: Path) -> None:
    """Dispatch the original task, then record the World checks once its turn and settling end."""
    from steward.net import HttpError

    task = host.scenario["task"].strip()
    stop = report.with_name("stop")
    doro = getattr(host.chat, "controller", None) == "doro-bot"
    if doro and not host.scenario.get("goal"):
        _write_json(report, {"status": "error", "error": "Doro evaluation requires a scored scenario",
                             "controller": "doro-bot", "phase": host.phase, "transcript": [],
                             "goal": None, "simTimeS": host.sim.time})
        return
    if doro and task and host.primary_ego is not None:
        # Phase 1 needs the main thread to serve RGB-D while the first observation is assembled.
        rid = host.primary_ego.identity.robot_id
        while rid not in host.observer.latest and not stop.exists():
            pump(0.05)
    stopping = stop.exists()
    outcome = {"status": "stopped" if stopping else "no-task"}
    if task and not stopping:
        try:
            host.chat.assign("robot", task)
        except HttpError as exc:
            outcome = {"status": "error", "error": str(exc)}
        else:
            busy, error, session = host.chat.turn_status("robot")
            while busy and not stop.exists():
                pump(0.05)
                busy, error, session = host.chat.turn_status("robot")
            if busy:
                host.chat.stop_turn("robot")
            outcome = {"status": "stopped" if stop.exists() else "unscored", "sessionId": session}
            if error:
                outcome.update(status="error", error=error)
            if not stop.exists() and not error:
                settle_s = (host.scenario.get("goal") or {}).get("settleS", 0.0)
                settle_at = host.sim.time + settle_s
                while host.sim.time < settle_at and not stop.exists():
                    pump(0.05)
    goal = host.goal_progress()
    if outcome["status"] == "unscored" and goal is not None:
        outcome["status"] = "passed" if goal["complete"] else ("violated" if goal.get("failed") else "incomplete")
    if doro:
        outcome.update(controller="doro-bot", task=task, phase=host.phase, transcript=host.chat.robot_transcript())
        if task and not stopping and "sessionId" in outcome:
            outcome["doroOutcome"] = host.chat.agents["robot"].doro_outcome
    _write_json(report, outcome | {"goal": goal, "simTimeS": host.sim.time})
