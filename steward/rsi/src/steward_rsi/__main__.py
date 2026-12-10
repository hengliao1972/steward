"""Command line: ``python -m steward_rsi {check,run,score,review,save-start,round,gate,export-sft,proxy}``."""

from __future__ import annotations

import argparse
import json
import os
import re
import socket
import subprocess
import sys
import time
from pathlib import Path

from . import providers
from .bench_runner import dry_run_benchmark_text, execute_benchmark, plan_benchmark
from .bench_score import find_benchmark_runs, score_benchmark_runs
from .config import Config, ConfigError, load, resolve_api_key, resolve_controller_key
from .distill import export_sft
from .gate import compare_rounds, git_diff_text, verify_diff
from .openai_bridge import (CONTROLLER_KEY_ENV, PROXY_PLACEHOLDER_KEY, BridgeConfig, OpenAIBridgeServer,
                            harness_model_patch, probe_openai_endpoint, serve_forever)
from .review import review
from .runner import RoundExistsError, dry_run_text, execute, plan
from .scene import load_goal, load_spec
from .score import find_runs, score_runs
from .start_state import save_start


def _cfg(args) -> Config:
    return load(args.config)


def _advisor(cfg: Config) -> providers.Provider:
    key, _ = resolve_api_key(cfg.advisor)
    return providers.make(cfg.advisor, key)


# ------------------------------------------------------------------ check
def controller_checks(cfg: Config, environ=None, *, offline: bool = True) -> list[tuple[str, str, str]]:
    """Checks for the controller model (the robot's Harness). No value of any key is returned."""
    environ = os.environ if environ is None else environ
    out = []
    if cfg.controller.provider == "openai_compat":
        key, origin = resolve_controller_key(cfg.controller, environ)
        model_desc = cfg.controller.model or "<passthrough>"
        out.append(("OK", "controller", f"openai_compat {cfg.controller.base_url} model={model_desc} (key={origin})"))
        if not offline:
            ok, detail = probe_openai_endpoint(cfg.controller.base_url, key.reveal(), timeout_s=10.0)
            out.append(("OK" if ok else "FAIL", "controller endpoint", detail))
        return out

    env_file = cfg.steward_dir / ".env"
    in_file = False
    if env_file.is_file():
        for line in env_file.read_text(encoding="utf-8").splitlines():
            key, _, value = line.strip().removeprefix("export ").partition("=")
            if key.strip() == "DEEPSEEK_API_KEY" and value.strip().strip("'\""):
                in_file = True
    if in_file:
        out.append(("OK", "controller key", "DEEPSEEK_API_KEY is set in steward/.env"))
    elif environ.get("DEEPSEEK_API_KEY"):
        out.append(("WARN", "controller key", "DEEPSEEK_API_KEY is only in this shell's environment; "
                    "steward up passes it on, but steward/.env is the documented place"))
    else:
        out.append(("FAIL", "controller key", "no DEEPSEEK_API_KEY in steward/.env or the environment"))
    profile = cfg.run.robot_harness_template / "profiles" / "ego"
    if not profile.is_dir():
        out.append(("FAIL", "controller profile", f"{profile} is missing; run steward/scripts/setup-dsh-profiles.sh"))
    else:
        patch = profile / "cordis.patch.yml"
        model = None
        if patch.is_file():
            match = re.search(r"id:\s*agent-default-model\s*\n(?:\s+.*\n)*?\s+model:\s*['\"]?([\w.\-/]+)",
                              patch.read_text(encoding="utf-8"))
            model = match.group(1) if match else None
        detail = (f"model {model} set in {patch}" if model else
                  "no agent-default-model override in the profile; the Harness default applies "
                  "(deepseek-official / deepseek-flash in the shipped templates)")
        out.append(("OK", "controller profile", f"{profile}; {detail}"))
    return out


def parse_npu_smi_health(output: str) -> dict[int, str]:
    """Parse the top hardware-health table of ``npu-smi info`` (ignoring the bottom process table)."""
    health: dict[int, str] = {}
    for line in output.splitlines():
        if "Process id" in line:
            break
        m = re.match(r"^\|\s*(\d+)\s+\S+\s*\|\s*(OK|Warning|Alarm|Critical|Unknown)\b", line)
        if m:
            health[int(m.group(1))] = m.group(2)
    return health


def npu_device_checks(devices: list[int]) -> list[tuple[str, str, str]]:
    """Inspect ``npu-smi info`` when available and flag any configured card reporting Alarm health."""
    try:
        proc = subprocess.run(["npu-smi", "info"], capture_output=True, text=True, timeout=15, check=False)
    except (OSError, subprocess.SubprocessError):
        return [("WARN", "npu devices", "npu-smi not found on PATH; skipping hardware health probe")]
    if proc.returncode != 0:
        return [("WARN", "npu devices", f"npu-smi exited {proc.returncode}")]
    health = parse_npu_smi_health(proc.stdout)
    if not health:
        return [("WARN", "npu devices", "could not parse npu-smi health table")]
    bad = [f"{d}({health.get(d, 'missing')})" for d in devices if health.get(d) != "OK"]
    if bad:
        return [("FAIL", "npu devices", f"configured NPU card(s) unhealthy/missing: {', '.join(bad)}; "
                 f"detected OK cards: {sorted(k for k, v in health.items() if v == 'OK')}")]
    return [("OK", "npu devices", f"all configured NPU cards report OK: {devices}")]


def _port_free(port: int) -> bool:
    with socket.socket() as sock:
        try:
            sock.bind(("127.0.0.1", port))
            return True
        except OSError:
            return False


def cmd_check(args) -> int:
    rows: list[tuple[str, str, str]] = []
    try:
        cfg = _cfg(args)
    except ConfigError as error:
        print(f"FAIL config: {error}")
        return 1
    rows.append(("OK", "config", f"{cfg.path} (advisor={cfg.advisor.name}, controller={cfg.controller.provider}, "
                                  f"backend={cfg.machine.backend}, task_backend={cfg.task.backend}, "
                                  f"task={cfg.task.name}, devices={cfg.machine.devices})"))
    if cfg.machine.backend == "npu":
        rows += npu_device_checks(cfg.machine.devices)
    if cfg.task.backend == "toy_assembly":
        service = cfg.repo_root / "steward" / "src" / "steward" / "authoring" / "service.py"
        rows.append(("OK" if service.is_file() else "FAIL", "repository", str(cfg.repo_root)))
        try:
            goal, source = load_goal(cfg.repo_root)
            rows.append(("OK", "scene goal", f"{len(goal['constraints'])} constraints from {source}"))
            spec, source = load_spec(cfg.repo_root)
            rows.append(("OK", "scene definition", f"{len(spec['entities'])} entities from {source}"))
        except (LookupError, ValueError, SyntaxError) as error:
            rows.append(("FAIL", "scene goal", str(error)))
        rows.append(("OK" if cfg.task.task_file.is_file() else "FAIL", "task file", str(cfg.task.task_file)))
        if cfg.task.start_state_dir:
            missing = [s for s in cfg.task.seeds if not (cfg.task.start_state_dir / f"{s}.json").is_file()]
            rows.append(("WARN" if missing else "OK", "start state",
                         f"{cfg.task.start_state_dir}" + (f"; no file for seeds {missing} (they start from scratch)"
                                                           if missing else "")))
        module = "steward_npu" if cfg.machine.backend == "npu" else "steward.cli"
        if Path(cfg.machine.python).exists() or "/" not in cfg.machine.python:
            probe = subprocess.run([cfg.machine.python, "-c", f"import importlib.util,sys; "
                                    f"sys.exit(0 if importlib.util.find_spec('{module.split('.')[0]}') else 3)"],
                                   capture_output=True, text=True, cwd=cfg.steward_dir, timeout=120)
            rows.append(("OK" if probe.returncode == 0 else "FAIL", "simulation python",
                         f"{cfg.machine.python} finds {module}" if probe.returncode == 0
                         else f"{cfg.machine.python} cannot import {module}: {probe.stderr.strip()[-300:]}"))
        else:
            rows.append(("FAIL", "simulation python", f"{cfg.machine.python} does not exist"))
    else:
        rows.append(("OK", "benchmark jobs", f"{len(cfg.task.jobs)} job(s), "
                     f"{sum(len(j.seeds) for j in cfg.task.jobs)} total episodes, renderer={cfg.task.renderer}"))
    perception = cfg.steward_dir / "config" / "perception-services.toml"
    rows.append(("OK" if perception.is_file() else "WARN", "perception config",
                 f"{perception} (run `steward services` to test reachability)"))
    rows += controller_checks(cfg, offline=args.offline)
    slots = len(cfg.machine.devices) * cfg.machine.episodes_per_device
    busy = [cfg.machine.base_port + 10 * s + k for s in range(slots) for k in range(3)
            if not _port_free(cfg.machine.base_port + 10 * s + k)]
    rows.append(("WARN" if busy else "OK", "ports", f"busy: {busy}" if busy else
                 f"{slots} slots from {cfg.machine.base_port} are free"))
    try:
        key, origin = resolve_api_key(cfg.advisor)
        rows.append(("OK", "advisor key", f"{cfg.advisor.name} key read from {origin}"))
    except ConfigError as error:
        rows.append(("FAIL", "advisor key", str(error)))
        key = None
    if key is not None and not args.offline:
        try:
            t0 = time.time()
            reply = providers.make(cfg.advisor, key).complete("Reply with the single word OK.", "ping")
            rows.append(("OK", "advisor request", f"{cfg.advisor.name} {reply.model} answered "
                         f"{reply.text.strip()[:40]!r} in {time.time() - t0:.1f}s"))
        except providers.ProviderError as error:
            rows.append(("FAIL", "advisor request", str(error)))
    for status, name, detail in rows:
        print(f"{status:4} {name}: {detail}")
    return 1 if any(r[0] == "FAIL" for r in rows) else 0


# ------------------------------------------------------------------ run / score / review
def _round_dir(cfg: Config, name: str | None) -> Path:
    return cfg.output_dir / (name or time.strftime("round-%Y%m%d-%H%M%S"))


def _run_round_episodes(cfg: Config, round_dir: Path, *, dry_run: bool) -> bool:
    """Execute or dry-run a round for either ``toy_assembly`` or ``benchmark`` backend. Returns True if dry-run."""
    if cfg.task.backend == "benchmark":
        plans = plan_benchmark(cfg, round_dir)
        if dry_run:
            sys.stdout.write(dry_run_benchmark_text(cfg, plans))
            return True
        execute_benchmark(cfg, plans, round_dir)
        return False

    plans = plan(cfg, round_dir)
    if dry_run:
        sys.stdout.write(dry_run_text(cfg, plans))
        return True
    bridges: list[OpenAIBridgeServer] = []
    try:
        if cfg.controller.provider == "openai_compat":
            key, _ = resolve_controller_key(cfg.controller)
            for ep in plans:
                trace = (ep.dir / "trace.jsonl") if cfg.controller.record_traces else None
                bridge = OpenAIBridgeServer(BridgeConfig(
                    upstream_base_url=cfg.controller.base_url,
                    model=cfg.controller.model,
                    api_key=key.reveal(),
                    reasoning_effort=cfg.controller.reasoning_effort,
                    timeout_s=cfg.controller.timeout_s,
                    trace_path=trace,
                )).start()
                bridges.append(bridge)
                ep.harness_patch = harness_model_patch(bridge.base_url, cfg.controller.model,
                                                       api_key_env=CONTROLLER_KEY_ENV)
                ep.env_set[CONTROLLER_KEY_ENV] = PROXY_PLACEHOLDER_KEY
        execute(cfg, plans, round_dir)
    finally:
        for bridge in bridges:
            bridge.stop()
    return False


def cmd_run(args) -> int:
    cfg = _cfg(args)
    round_dir = _round_dir(cfg, args.name)
    if _run_round_episodes(cfg, round_dir, dry_run=args.dry_run):
        return 0
    print(f"round directory: {round_dir}")
    return 0


def _score(cfg: Config, dirs: list[Path], out_dir: Path) -> dict:
    if cfg.task.backend == "benchmark":
        _, summary = score_benchmark_runs(dirs, out_dir)
        print((out_dir / "funnel.md").read_text())
        return summary
    goal, _ = load_goal(cfg.repo_root)
    spec, _ = load_spec(cfg.repo_root)
    results, summary = score_runs(dirs, goal, spec, cfg.task.name, cfg.task.threshold_mm, cfg.task.strict_mm,
                                  cfg.task.kit_body, out_dir)
    print((out_dir / "funnel.md").read_text())
    return summary


def cmd_score(args) -> int:
    cfg = _cfg(args)
    dirs = [Path(d) for d in args.runs]
    out = Path(args.out) if args.out else (dirs[0] if len(dirs) == 1 else Path.cwd()) / "score"
    _score(cfg, dirs, out)
    print(f"wrote {out / 'score.json'} and {out / 'funnel.md'}")
    return 0


def _review(cfg: Config, score_dir: Path, run_paths: list[Path]) -> Path:
    found = find_benchmark_runs(run_paths) if cfg.task.backend == "benchmark" else find_runs(run_paths)
    run_dirs = {p.name: p for p in found}
    task_text = cfg.task.task_file.read_text(encoding="utf-8") if cfg.task.task_file.is_file() else (
        f"Benchmark suite: {cfg.task.name} ({len(cfg.task.jobs)} job groups)"
    )
    advice = review(score_dir / "score.json", run_dirs, _advisor(cfg), task_text, cfg.language, score_dir)
    print(advice.read_text())
    return advice


def cmd_review(args) -> int:
    cfg = _cfg(args)
    score_dir = Path(args.score)
    runs = [Path(r) for r in args.runs] if args.runs else [score_dir.parent]
    advice = _review(cfg, score_dir, runs)
    print(f"wrote {advice}")
    return 0


def cmd_save_start(args) -> int:
    seeds = [int(s) for s in args.seeds.split(",")] if args.seeds else None
    if seeds is None:
        seeds = _cfg(args).task.seeds
    written, warnings, source = save_start(Path(args.run), Path(args.out), seeds, args.at, args.with_robot)
    for w in warnings:
        print(f"WARN {w}")
    print(f"exported {source} to {', '.join(str(p) for p in written)}")
    print(f"use: STEWARD_START_STATE_DIR={Path(args.out).resolve()} (or [task].start_state_dir in rsi.toml)")
    return 0


def cmd_round(args) -> int:
    cfg = _cfg(args)
    round_dir = _round_dir(cfg, args.name)
    if _run_round_episodes(cfg, round_dir, dry_run=args.dry_run):
        return 0
    _score(cfg, [round_dir], round_dir / "score")
    if args.no_review:
        return 0
    _review(cfg, round_dir / "score", [round_dir])
    return 0


def cmd_gate(args) -> int:
    cfg = None
    if args.config and Path(args.config).is_file():
        cfg = load(args.config)
    gate_cfg = cfg.gate if cfg is not None else None
    protected = gate_cfg.protected_paths if gate_cfg is not None else None

    violations = []
    if args.patch:
        diff_txt = Path(args.patch).read_text(encoding="utf-8")
        violations = verify_diff(diff_txt, protected) if protected is not None else verify_diff(diff_txt)
    elif args.diff_base:
        repo = Path(args.repo) if args.repo else (cfg.repo_root if cfg is not None else Path.cwd())
        diff_txt = git_diff_text(repo, args.diff_base, args.diff_head)
        violations = verify_diff(diff_txt, protected) if protected is not None else verify_diff(diff_txt)

    if not args.baseline or not args.candidate:
        if violations:
            for v in violations:
                print(f"FAIL {v.rule} {v.path}:{v.line} — {v.detail}")
            return 1
        print("OK diff verifier: 0 violations")
        return 0

    base_p = Path(args.baseline)
    cand_p = Path(args.candidate)
    if base_p.is_dir():
        base_p = base_p / "score" / "score.json" if (base_p / "score" / "score.json").is_file() else base_p / "score.json"
    if cand_p.is_dir():
        cand_p = cand_p / "score" / "score.json" if (cand_p / "score" / "score.json").is_file() else cand_p / "score.json"
    report = compare_rounds(base_p, cand_p, gate_cfg=gate_cfg, violations=violations)
    md = report.markdown()
    print(md)
    if args.out:
        out = Path(args.out)
        out.mkdir(parents=True, exist_ok=True)
        (out / "gate.json").write_text(json.dumps(report.to_dict(), indent=1) + "\n", encoding="utf-8")
        (out / "gate.md").write_text(md, encoding="utf-8")
    return 0 if report.accepted else 1


def cmd_export_sft(args) -> int:
    excluded = {int(s) for s in args.exclude_seeds.split(",") if s.strip()} if args.exclude_seeds else set()
    if not excluded and args.config and Path(args.config).is_file():
        excluded = set(load(args.config).gate.holdout_seeds)
    manifest = export_sft(
        [Path(r) for r in args.rounds],
        Path(args.out),
        exclude_seeds=excluded,
        require_official_comparable=args.official_only,
    )
    print(json.dumps(manifest, indent=1))
    return 0


def cmd_proxy(args) -> int:
    base_url = args.upstream
    model = args.model or ""
    api_key = os.environ.get(args.api_key_env, "") if args.api_key_env else ""
    effort = args.effort or ""
    if not base_url:
        cfg = _cfg(args)
        if cfg.controller.provider != "openai_compat":
            raise ConfigError('[controller].provider must be "openai_compat" or pass --upstream URL')
        base_url = cfg.controller.base_url
        model = model or cfg.controller.model
        key, _ = resolve_controller_key(cfg.controller)
        api_key = key.reveal()
        effort = effort or cfg.controller.reasoning_effort
    bcfg = BridgeConfig(
        upstream_base_url=base_url,
        model=model,
        api_key=api_key,
        reasoning_effort=effort,
        trace_path=Path(args.trace) if args.trace else None,
    )
    if args.print_patch:
        print(harness_model_patch(f"http://{args.host}:{args.port}/v1", model, api_key_env=CONTROLLER_KEY_ENV),
              end="", flush=True)
    serve_forever(bcfg, host=args.host, port=args.port)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m steward_rsi", description=__doc__)
    parser.add_argument("--config", default=os.environ.get("STEWARD_RSI_CONFIG", "rsi.toml"),
                        help="configuration file (default: ./rsi.toml or $STEWARD_RSI_CONFIG)")
    sub = parser.add_subparsers(dest="cmd", required=True)
    from .doro import register_doro_round
    register_doro_round(sub)
    p = sub.add_parser("check", help="validate configuration, keys and the advisor connection")
    p.add_argument("--offline", action="store_true", help="do not send the advisor test request")
    p.set_defaults(fn=cmd_check)
    for name, fn, text in (("run", cmd_run, "start a batch of whole episodes"),
                           ("round", cmd_round, "run, score and review in one go")):
        p = sub.add_parser(name, help=text)
        p.add_argument("--name", help="round directory name under [paths].output_dir")
        p.add_argument("--dry-run", action="store_true", help="print commands and environment; start nothing")
        if name == "round":
            p.add_argument("--no-review", action="store_true", help="stop after scoring")
        p.set_defaults(fn=fn)
    p = sub.add_parser("score", help="score episode directories and write the funnel")
    p.add_argument("runs", nargs="+", help="a round directory or episode directories")
    p.add_argument("--out", help="output directory (default: <run>/score)")
    p.set_defaults(fn=cmd_score)
    p = sub.add_parser("review", help="send the funnel and question sheet to the advisor")
    p.add_argument("score", help="directory holding score.json and funnel.md")
    p.add_argument("--runs", nargs="*", help="episode or round directories (default: parent of the score dir)")
    p.set_defaults(fn=cmd_review)
    p = sub.add_parser("save-start", help="export an intermediate state for STEWARD_START_STATE_DIR")
    p.add_argument("run", help="episode directory")
    p.add_argument("--out", required=True, help="directory to write <seed>.json into")
    p.add_argument("--at", type=float, help="seconds after the task was sent (default: final state)")
    p.add_argument("--seeds", help="comma-separated seeds (default: [task].seeds)")
    p.add_argument("--with-robot", action="store_true", help="also export robot base pose and joint values")
    p.set_defaults(fn=cmd_save_start)
    p = sub.add_parser("gate", help="run anti-cheat diff verifier and/or paired A/B round acceptance gate")
    p.add_argument("--baseline", help="baseline round dir or score.json")
    p.add_argument("--candidate", help="candidate round dir or score.json")
    p.add_argument("--patch", help="unified diff file to verify against anti-cheat & protected-path rules")
    p.add_argument("--diff-base", help="git base revision for diff verification (e.g. origin/main)")
    p.add_argument("--diff-head", default="HEAD", help="git head revision (default: HEAD)")
    p.add_argument("--repo", help="git repository root for --diff-base")
    p.add_argument("--out", help="optional directory to write gate.json and gate.md")
    p.set_defaults(fn=cmd_gate)
    p = sub.add_parser("export-sft", help="export verified passing teacher traces to OpenAI SFT JSONL")
    p.add_argument("rounds", nargs="+", help="scored round directories containing score.json and trace.jsonl")
    p.add_argument("--out", required=True, help="output SFT JSONL path")
    p.add_argument("--exclude-seeds", help="comma-separated holdout seeds to exclude")
    p.add_argument("--official-only", action="store_true", help="keep only official_comparable=true episodes")
    p.set_defaults(fn=cmd_export_sft)
    p = sub.add_parser("proxy", help="run the standalone recording proxy for an OpenAI-compatible endpoint")
    p.add_argument("--upstream", help="OpenAI-compatible base URL (default: [controller].base_url)")
    p.add_argument("--model", help="model name override (default: [controller].model)")
    p.add_argument("--api-key-env", default="", help="environment variable holding optional upstream API key")
    p.add_argument("--effort", default="", help="optional reasoning_effort override")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=18742)
    p.add_argument("--trace", help="optional trace.jsonl output path (incremental rows)")
    p.add_argument("--print-patch", action="store_true",
                   help="print the Harness cordis.patch.yml rows that point at this proxy, then serve")
    p.set_defaults(fn=cmd_proxy)
    args = parser.parse_args(argv)
    try:
        return args.fn(args)
    except (ConfigError, providers.ProviderError, RoundExistsError, FileNotFoundError, LookupError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
