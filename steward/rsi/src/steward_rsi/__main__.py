"""Universal RSI. Rehearse experience, evolve policies and inspect independent verification."""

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
from .bench_driver import DriverConfig, dry_run_plan as dry_run_driver_plan, resolve_repo_root, run_episode as run_bench_driver
from .bench_runner import (_CAPABILITY_NOTE, build_world_icl_guidance_payload, dry_run_benchmark_text,
                           execute_benchmark, library_exclude_sources, lint_world_icl_load, plan_benchmark)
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
from .world_icl import (
    PlaybookStore,
    WorkflowLibraryStore,
    default_library_path,
    default_playbook_path,
    extract_bddl_s1_cards,
    extract_s1_cards,
    infer_scopes,
    lint_library,
    lint_playbook,
    load_published_wicl_pair,
    run_world_rehearsal,
)
from .world_icl.linter import task_denylist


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
    if cfg.world_icl.enabled:
        pb_path = cfg.world_icl.playbook_path or default_playbook_path(cfg.output_dir)
        pb, lib = load_published_wicl_pair(cfg, include_library=(cfg.world_icl.stage == "b"))
        task_re = task_denylist(cfg.task.jobs)
        viols = lint_playbook(
            pb,
            global_token_budget=cfg.world_icl.global_token_budget,
            scoped_token_budget=cfg.world_icl.scoped_token_budget,
            task_re=task_re,
        )
        lib_viols = []
        lib_detail = ""
        if cfg.world_icl.stage == "b" and lib is not None:
            lib_path = cfg.world_icl.library_path or default_library_path(cfg.output_dir)
            lib_viols = lint_library(lib, task_re=task_re)
            lib_detail = f", library={lib.version_tag} ({len(lib.cards)} cards, {len(lib_viols)} lint issues) at {lib_path}"
        total_viols = len(viols) + len(lib_viols)
        status = "FAIL" if (total_viols and cfg.world_icl.strict_lint) else ("WARN" if total_viols else "OK")
        detail = (
            f"stage={cfg.world_icl.stage} anchor_mode={cfg.world_icl.anchor_mode} "
            f"mode={cfg.world_icl.mode} ego_ledger={cfg.world_icl.ego_ledger_mode} "
            f"playbook={pb.version_tag} ({len(pb.active_entries())} active/probation, {len(viols)} lint issues) at {pb_path}"
            f"{lib_detail}"
        )
        if cfg.controller.provider != "openai_compat":
            if status == "OK":
                status = "WARN"
            detail += '; playbook prompt injection requires [controller].provider = "openai_compat" (inner ego ledger only)'
        rows.append((status, "world_icl", detail))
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
            overlay, w_ver, w_ids = "", None, ()
            guidance_payload: dict | None = None
            if cfg.world_icl.enabled and cfg.world_icl.activation != "off":
                pb, lib = load_published_wicl_pair(cfg, include_library=(cfg.world_icl.stage == "b"))
                scopes = infer_scopes(embodiment="steward-bot", capabilities=cfg.task.name, extra_scopes=cfg.world_icl.scopes)
                lint_world_icl_load(cfg, pb, lib)
                guidance_payload = build_world_icl_guidance_payload(
                    cfg, scopes, pb, library=lib, instruction=cfg.task.name,
                )
                if cfg.world_icl.activation in ("on_demand", "auto"):
                    overlay, w_ver, w_ids = _CAPABILITY_NOTE, pb.version, ()
                else:
                    pb_overlay, pb_ids = pb.render_context(
                        scopes,
                        global_token_budget=cfg.world_icl.global_token_budget,
                        scoped_token_budget=cfg.world_icl.scoped_token_budget,
                    )
                    parts = [pb_overlay] if pb_overlay else []
                    ids = list(pb_ids)
                    if lib is not None and lib.cards:
                        lib_overlay, lib_ids = lib.render_context(
                            cfg.task.name,
                            scopes,
                            top_k=cfg.world_icl.library_top_k,
                            token_budget=cfg.world_icl.library_token_budget,
                            exclude_sources=library_exclude_sources(cfg),
                            min_match_score=cfg.world_icl.library_min_match_score,
                        )
                        if lib_overlay:
                            parts.append(lib_overlay)
                            ids.extend(lib_ids)
                    overlay = "\n\n".join(parts)
                    w_ver, w_ids = pb.version, tuple(ids)
            for ep in plans:
                trace = (ep.dir / "trace.jsonl") if cfg.controller.record_traces else None
                bridge = OpenAIBridgeServer(BridgeConfig(
                    upstream_base_url=cfg.controller.base_url,
                    model=cfg.controller.model,
                    api_key=key.reveal(),
                    reasoning_effort=cfg.controller.reasoning_effort,
                    timeout_s=cfg.controller.timeout_s,
                    trace_path=trace,
                    system_overlay=overlay,
                    world_icl_version=w_ver,
                    world_icl_ids=w_ids,
                )).start()
                bridges.append(bridge)
                ep.harness_patch = harness_model_patch(bridge.base_url, cfg.controller.model,
                                                       api_key_env=CONTROLLER_KEY_ENV)
                ep.env_set[CONTROLLER_KEY_ENV] = PROXY_PLACEHOLDER_KEY
                if guidance_payload is not None:
                    ep.world_icl_guidance = guidance_payload
                if overlay:
                    ep.world_icl_overlay = overlay
                    ep.world_icl_version = w_ver
                    ep.world_icl_ids = list(w_ids)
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
    if not args.no_review:
        _review(cfg, round_dir / "score", [round_dir])
    if cfg.world_icl.enabled and cfg.world_icl.mode == "full" and not args.no_review and not args.no_rehearse:
        provider = _advisor(cfg)
        rep = run_world_rehearsal(cfg, round_dir, round_dir / "wicl_rehearsal", provider=provider)
        print(rep.markdown())
    return 0


def cmd_bench_driver(args) -> int:
    port_env: dict[str, str] = {}
    for item in args.port_env or ():
        if "=" not in item:
            raise ConfigError(f"--port-env must be KEY=VALUE, got {item!r}")
        k, v = item.split("=", 1)
        if not k.strip():
            raise ConfigError("--port-env requires a nonempty name")
        port_env[k.strip()] = v
    if args.renderer:
        port_env["STEWARD_BENCH_RENDERER"] = args.renderer
    try:
        dcfg = DriverConfig(
            bench=args.bench,
            task=args.task,
            seed=args.seed,
            out_dir=Path(args.out).resolve(),
            port=args.port,
            repo_root=resolve_repo_root(args.repo_root),
            port_python=args.port_python or "",
            steward_python=args.steward_python or "",
            dsh_bin=args.dsh_bin or "",
            dsh_template=Path(args.dsh_template).resolve() if args.dsh_template else None,
            seg_config=Path(args.seg_config).resolve() if args.seg_config else None,
            ego_engine=args.ego_engine,
            body_override=args.body or "",
            instruction=args.instruction or "",
            port_cmd_template=args.port_cmd or "",
            extra_port_args=list(args.extra_port_arg or ()),
            port_env=port_env,
            wall_s=args.wall_s,
            startup_timeout_s=args.startup_timeout_s,
            stop_on_success=not args.no_stop_on_success,
            model_patch=Path(args.model_patch).resolve() if args.model_patch else None,
        )
        if args.dry_run:
            print(json.dumps(dry_run_driver_plan(dcfg), indent=2))
            return 0
        return run_bench_driver(dcfg)
    except (ValueError, OSError, KeyError) as exc:
        raise ConfigError(str(exc)) from exc


def cmd_rehearse(args) -> int:
    cfg = _cfg(args)
    pb_path = Path(args.playbook) if args.playbook else (
        cfg.world_icl.playbook_path or default_playbook_path(cfg.output_dir)
    )
    lib_path = Path(args.library) if args.library else (
        cfg.world_icl.library_path or default_library_path(cfg.output_dir)
    )
    if args.init_playbook:
        store = PlaybookStore(pb_path, bootstrap_foundation=True)
        pb = store.load()
        viols = lint_playbook(
            pb,
            global_token_budget=cfg.world_icl.global_token_budget,
            scoped_token_budget=cfg.world_icl.scoped_token_budget,
            task_re=task_denylist(cfg.task.jobs),
        )
        print(f"playbook {pb.version_tag} at {pb_path} ({len(pb.entries)} entries, {len(viols)} lint violations)")
        if viols:
            for v in viols:
                print(f"FAIL {v.entry_id} {v.rule}: {v.detail}")
            return 1
        return 0
    extra_excluded = (
        {int(s) for s in args.exclude_seeds.split(",") if s.strip()}
        if getattr(args, "exclude_seeds", None)
        else set()
    )
    if args.extract_s1:
        sources = [Path(p) for p in args.extract_s1]
        missing = [str(s) for s in sources if not s.exists()]
        if missing:
            raise ConfigError(f"--extract-s1 source path(s) not found: {', '.join(missing)}")
        task_re = task_denylist(cfg.task.jobs)
        cards, rejected = extract_s1_cards(
            sources,
            exclude_seeds=set(cfg.gate.holdout_seeds) | extra_excluded,
            strict_lint=cfg.world_icl.strict_lint,
            task_re=task_re,
        )
        lib_store = WorkflowLibraryStore(lib_path, bootstrap_foundation=cfg.world_icl.bootstrap_foundation)
        base_lib = lib_store.load()
        cand_lib = base_lib.clone()
        for card in cards:
            cand_lib.upsert(card)
        lib_viols = lint_library(cand_lib, task_re=task_re)
        if lib_viols and cfg.world_icl.strict_lint:
            shown = "; ".join(f"{v.entry_id} {v.rule}: {v.detail}" for v in lib_viols[:4])
            raise ConfigError(f"--extract-s1 failed library lint with strict_lint = true: {shown}")
        quarantined = sum(1 for r in rejected if r.get("quarantined"))
        merged = lib_store.commit(
            base_lib,
            cand_lib,
            summary={
                "event": "s1_replay_extract",
                "sources": [str(s) for s in sources],
                "extracted": len(cards),
                "quarantined": quarantined,
                "rejected": len(rejected),
            },
        )
        print(
            f"library {merged.version_tag} at {lib_path} "
            f"(extracted={len(cards)}, quarantined={quarantined}, rejected={len(rejected)}, total_cards={len(merged.cards)})"
        )
        if not args.baseline:
            return 0
    if not args.baseline:
        raise ConfigError("baseline round directory is required unless --init-playbook or --extract-s1 is set")
    baseline = Path(args.baseline)
    out_dir = Path(args.out) if args.out else ((baseline.parent if baseline.is_file() else baseline) / "wicl_rehearsal")
    score_path = Path(args.score_json) if getattr(args, "score_json", None) else None
    provider = None if args.offline else _advisor(cfg)
    report = run_world_rehearsal(
        cfg,
        baseline,
        out_dir,
        score_path=score_path,
        playbook_path=pb_path,
        library_path=lib_path,
        stage=args.stage,
        anchor_mode=args.anchor_mode,
        anchor_policy=args.anchor_policy,
        provider=provider,
        max_tries=args.max_tries,
        max_episodes=args.max_episodes,
        max_anchors=args.max_anchors,
        exclude_seeds=extra_excluded or None,
    )
    print(report.markdown())
    return 0


def cmd_extract_bddl_s1(args) -> int:
    cfg = load(args.config) if (args.config and Path(args.config).is_file()) else None
    bddl_sources = [Path(p) for p in (args.sources or ())]
    if not bddl_sources:
        raise ConfigError("extract-bddl-s1 requires at least one BDDL file or directory")
    missing = [str(s) for s in bddl_sources if not s.exists()]
    if missing:
        raise ConfigError(f"BDDL source path(s) not found: {', '.join(missing)}")
    demo_sources = [Path(p) for p in (args.demo_json or ())]
    missing_demo = [str(s) for s in demo_sources if not s.exists()]
    if missing_demo:
        raise ConfigError(f"--demo-json path(s) not found: {', '.join(missing_demo)}")
    split_manifest = Path(args.split_manifest) if args.split_manifest else None
    if split_manifest is not None and not split_manifest.is_file():
        raise ConfigError(f"--split-manifest file not found: {split_manifest}")

    cfg_holdouts = set(cfg.gate.holdout_seeds) if cfg is not None else set()
    cli_excluded = (
        {int(s) for s in args.exclude_seeds.split(",") if s.strip()}
        if args.exclude_seeds
        else set()
    )
    excluded = cfg_holdouts | cli_excluded
    allowed_inits = (
        {int(s) for s in args.allowed_inits.split(",") if s.strip()}
        if args.allowed_inits
        else None
    )
    embodiments = (
        [t.strip().lower() for t in args.embodiment.split(",") if t.strip()]
        if getattr(args, "embodiment", None)
        else None
    )
    task_re = task_denylist(cfg.task.jobs) if cfg is not None else None
    strict_lint = cfg.world_icl.strict_lint if cfg is not None else True

    cards, rejected = extract_bddl_s1_cards(
        bddl_sources,
        track=args.track,
        demo_json_sources=demo_sources,
        split_manifest=split_manifest,
        allowed_inits=allowed_inits,
        exclude_seeds=excluded,
        embodiment_tags=embodiments,
        strict_lint=strict_lint,
        task_re=task_re,
    )
    lib_path = (
        Path(args.library)
        if args.library
        else (
            cfg.world_icl.library_path or default_library_path(cfg.output_dir)
            if cfg is not None
            else Path("wicl_library.json")
        )
    )
    bootstrap = (not args.no_bootstrap_foundation) and (cfg.world_icl.bootstrap_foundation if cfg is not None else False)
    lib_store = WorkflowLibraryStore(lib_path, bootstrap_foundation=bootstrap)
    base_lib = lib_store.load()
    cand_lib = base_lib.clone()
    for card in cards:
        cand_lib.upsert(card)
    lib_viols = lint_library(cand_lib, task_re=task_re)
    if lib_viols and strict_lint:
        shown = "; ".join(f"{v.entry_id} {v.rule}: {v.detail}" for v in lib_viols[:4])
        raise ConfigError(f"extract-bddl-s1 failed library lint with strict_lint = true: {shown}")
    quarantined = sum(1 for r in rejected if r.get("quarantined"))
    merged = lib_store.commit(
        base_lib,
        cand_lib,
        summary={
            "event": f"s1_bddl_track_{args.track}",
            "track": args.track,
            "sources": [str(s) for s in bddl_sources],
            "extracted": len(cards),
            "quarantined": quarantined,
            "rejected": len(rejected),
        },
    )
    print(
        f"library {merged.version_tag} at {lib_path} "
        f"(track={args.track}, extracted={len(cards)}, quarantined={quarantined}, "
        f"rejected={len(rejected)}, total_cards={len(merged.cards)})"
    )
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
        strip_world_icl=args.strip_world_icl,
    )
    print(json.dumps(manifest, indent=1))
    return 0


def cmd_proxy(args) -> int:
    cfg = None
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
    overlay_parts: list[str] = []
    w_ver = None
    w_ids_list: list[str] = []
    extra = [s.strip() for s in (args.scopes or "").split(",") if s.strip()]
    scopes = infer_scopes(extra_scopes=extra)
    if args.playbook:
        pb = PlaybookStore(Path(args.playbook), bootstrap_foundation=True).load()
        pb_overlay, pb_ids = pb.render_context(scopes)
        if pb_overlay:
            overlay_parts.append(pb_overlay)
            w_ids_list.extend(pb_ids)
        w_ver = pb.version
    if args.library:
        lib = WorkflowLibraryStore(Path(args.library), bootstrap_foundation=True).load()
        lib_overlay, lib_ids = lib.render_context(
            args.instruction or "",
            scopes,
            min_match_score=cfg.world_icl.library_min_match_score if cfg is not None else 1.50,
        )
        if lib_overlay:
            overlay_parts.append(lib_overlay)
            w_ids_list.extend(lib_ids)
        if w_ver is None:
            w_ver = lib.version
    overlay = "\n\n".join(overlay_parts)
    w_ids = tuple(w_ids_list)
    bcfg = BridgeConfig(
        upstream_base_url=base_url,
        model=model,
        api_key=api_key,
        reasoning_effort=effort,
        trace_path=Path(args.trace) if args.trace else None,
        system_overlay=overlay,
        world_icl_version=w_ver,
        world_icl_ids=w_ids,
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
    from . import evolution, policy
    evolution.register(sub)
    policy.register_comparison(sub)
    p = sub.add_parser("check", help="validate configuration, keys and the advisor connection")
    p.add_argument("--offline", action="store_true", help="do not send the advisor test request")
    p.set_defaults(fn=cmd_check)
    for name, fn, text in (("run", cmd_run, "start a batch of whole episodes"),
                           ("round", cmd_round, "run, score and review in one go")):
        p = sub.add_parser(name, help=text)
        p.add_argument("--name", help="round directory name under [paths].output_dir")
        p.add_argument("--dry-run", action="store_true", help="print commands and environment; start nothing")
        if name == "round":
            policy.round_options(p.add_argument_group("matched policy comparison"))
            p.add_argument("--no-review", action="store_true", help="stop after scoring")
            p.add_argument("--no-rehearse", action="store_true", help="skip World-ICL rehearsal even if mode=full")
        p.set_defaults(fn=fn)
    p = sub.add_parser("score", help="score episode directories and write the funnel")
    p.add_argument("runs", nargs="+", help="a round directory or episode directories")
    p.add_argument("--out", help="output directory (default: <run>/score)")
    p.set_defaults(fn=cmd_score)
    p = sub.add_parser("review", help="send the funnel and question sheet to the advisor")
    policy.review_options(p)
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
    p.add_argument("--strip-world-icl", action="store_true",
                   help="strip injected [WORLD-ICL OPERATING PLAYBOOK] blocks from messages[0] for standalone SFT")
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
    p.add_argument("--playbook", help="optional World-ICL playbook JSON to inject statically into system prompt")
    p.add_argument("--library", help="optional Stage B World-ICL workflow library JSON to inject statically")
    p.add_argument("--instruction", default="", help="optional task instruction hint for Stage B card retrieval")
    p.add_argument("--scopes", default="", help="comma-separated extra World-ICL scopes (e.g. EMBODIMENT:mobile,SKILL:articulated)")
    p.set_defaults(fn=cmd_proxy)
    for alias in ("rehearse", "world-icl"):
        p = sub.add_parser(alias, help="run transactional World-ICL rehearsal or initialize foundation playbook")
        p.add_argument("baseline", nargs="?", help="scored baseline round directory")
        p.add_argument("--score-json", "--score", dest="score_json",
                       help="optional path to score.json (or score directory) if not under <baseline>/score.json or <baseline>/score/score.json")
        p.add_argument("--out", help="rehearsal output directory (default: <baseline>/wicl_rehearsal)")
        p.add_argument("--playbook", help="playbook JSON path override")
        p.add_argument("--library", help="Stage B workflow library JSON path override")
        p.add_argument("--stage", choices=("a", "b"), help="override [world_icl].stage (a or b)")
        p.add_argument("--anchor-mode", choices=("zero_demo", "s1_replay", "auto"), help="override [world_icl].anchor_mode")
        p.add_argument("--extract-s1", action="append", default=[],
                       help="extract & lint Stage B S1 workflow cards from replay/run dir(s) into the library")
        p.add_argument("--max-tries", type=int, help="override [world_icl].max_rehearsal_tries")
        p.add_argument("--max-episodes", type=int, help="override [world_icl].max_rehearsal_episodes")
        p.add_argument("--max-anchors", type=int, help="override [world_icl].max_rehearsal_anchors")
        p.add_argument("--exclude-seeds", help="comma-separated holdout seeds to strictly quarantine during rehearsal")
        p.add_argument("--anchor-policy", choices=("stratified", "all_passing"),
                       help="override [world_icl].anchor_policy (stratified or all_passing)")
        p.add_argument("--offline", action="store_true", help="use deterministic fallback reflector without advisor API")
        p.add_argument("--init-playbook", action="store_true", help="bootstrap & lint the foundation playbook, then exit")
        p.set_defaults(fn=cmd_rehearse)
    p = sub.add_parser(
        "extract-bddl-s1",
        help="extract lint-verified World-ICL workflow cards from BDDL files and demo summaries",
    )
    p.add_argument("sources", nargs="+", help="BDDL file(s) or directory(ies) containing *.bddl")
    p.add_argument("--track", choices=("a", "b"), default="b",
                   help="Track b (cross-task train->val+test skill cards) or Track a (within-task init cards)")
    p.add_argument("--demo-json", action="append", default=[],
                   help="optional pre-extracted JSON demo summary file(s) or directory(ies)")
    p.add_argument("--split-manifest", help="optional benchmark-splits manifest JSON (Track b train filter)")
    p.add_argument("--allowed-inits", help="comma-separated allowed init indices (default: 0 for track a)")
    p.add_argument("--exclude-seeds", help="comma-separated holdout seeds/inits to quarantine")
    p.add_argument("--embodiment", help="comma-separated embodiment tags for extracted cards (default: tabletop)")
    p.add_argument("--library", help="output Stage B workflow library JSON path")
    p.add_argument("--no-bootstrap-foundation", action="store_true",
                   help="do not seed the generic zero-demo foundation cards into a new library")
    p.set_defaults(fn=cmd_extract_bddl_s1)
    p = sub.add_parser("bench-driver", help="run one benchmark episode (robot port -> steward ego -> isolated dsh)")
    p.add_argument("--bench", required=True, help="declarative port adapter name (e.g. metaworld, aloha, robocasa, robotwin)")
    p.add_argument("--task", required=True, help="benchmark task/env/suite identifier")
    p.add_argument("--seed", type=int, required=True, help="episode seed/variant/key")
    p.add_argument("--out", required=True, help="episode output directory")
    p.add_argument("--port", type=int, required=True, help="robot port TCP port (ego API uses port+1)")
    p.add_argument("--repo-root", help="Steward repository root (auto-detected if omitted)")
    p.add_argument("--port-python", help="Python interpreter for the benchmark simulator port")
    p.add_argument("--steward-python", help="Python >=3.11 interpreter for steward.cli ego")
    p.add_argument("--dsh-bin", help="path to dsh binary (auto-detected if omitted)")
    p.add_argument("--dsh-template", help="robot Harness template dir (default: steward/var/dsh/robot-1)")
    p.add_argument("--seg-config", help="segmentation config TOML path")
    p.add_argument("--ego-engine", choices=("universal", "stock", "bridge"), default=os.environ.get("STEWARD_EGO_ENGINE", "universal"),
                   help="STEWARD_EGO_ENGINE for the ego process; an explicit value beats the inherited "
                        "environment (default: $STEWARD_EGO_ENGINE or universal)")
    p.add_argument("--body", help="explicit body profile override (default: port /identity embodiment)")
    p.add_argument("--instruction", help="explicit instruction override (default: eval.json lang/instruction)")
    p.add_argument("--port-cmd", help="custom shell command template overriding built-in PORT_SPECS")
    p.add_argument("--extra-port-arg", action="append", default=[], help="extra argument appended to port CLI")
    p.add_argument("--renderer", choices=("auto", "native", "cpu", "t2", "t3", "t4", "t5", "t6"))
    p.add_argument("--port-env", action="append", default=[], help="KEY=VALUE environment override for the port process")
    p.add_argument("--model-patch", help="optional Harness model patch YAML (default: $STEWARD_RSI_MODEL_PATCH)")
    p.add_argument("--wall-s", type=float, default=1800.0,
                   help="agent wall-clock limit in seconds after startup (default: 1800, matching wall_minutes=30)")
    p.add_argument("--startup-timeout-s", type=float, default=240.0, help="startup wait timeout in seconds")
    p.add_argument("--no-stop-on-success", action="store_true", help="keep waiting for dsh exit after eval.json success=true")
    p.add_argument("--dry-run", action="store_true", help="print resolved launch commands as JSON without running")
    p.set_defaults(fn=cmd_bench_driver)
    values = list(sys.argv[1:] if argv is None else argv)
    # Preserve the previous command names and their default scene in deployed scripts.
    start = 0
    while start < len(values) and (values[start] == "--config" or values[start].startswith("--config=")):
        start += 2 if values[start] == "--config" else 1
    if start < len(values) and values[start] in ("doro-round", "doro-review", "doro-compare"):
        values[start] = values[start].removeprefix("doro-")
        if values[start] == "round":
            values[start + 1:start + 1] = ["--scenario", "test-size-select"]
    args = parser.parse_args(values)
    if args.cmd == "round":
        if args.scenario is not None:
            if args.dry_run or args.name or args.no_review or args.no_rehearse:
                parser.error("batch round options cannot be combined with --scenario")
            args.seeds = args.seeds or [17]
            if args.timeout_s is None:
                args.timeout_s = 900
            args.fn = policy.run_round
        elif any(getattr(args, option) is not None for option in (
            "seeds", "bodies", "max_model_calls", "policy", "experience", "harness", "output", "timeout_s"
        )):
            parser.error("policy comparisons require --scenario")
    elif args.cmd == "review":
        if len(args.episodes) == 1 and args.episodes[0].is_dir():
            if args.experience or args.publish_home or args.harness or args.output:
                parser.error("experience options require episode files")
            args.score = args.episodes[0]
        else:
            if args.runs is not None or any(path.is_dir() for path in args.episodes):
                parser.error("use one score directory with --runs or supply only episode files")
            args.fn = policy.review_experience
    try:
        return args.fn(args)
    except KeyboardInterrupt:
        print("interrupted: skipped scoring/review/rehearsal for the unfinished round", file=sys.stderr)
        return 130
    except (ConfigError, providers.ProviderError, RoundExistsError, FileNotFoundError, LookupError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
