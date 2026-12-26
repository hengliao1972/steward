"""Generic multi-card GPU/NPU batch runner for external benchmark ports and harnesses.

Used when ``[task].backend = "benchmark"``. Each ``[[benchmark.jobs]]`` entry expands over its
``seeds`` and runs in an isolated episode directory with its own card assignment, port base,
renderer selector (``STEWARD_BENCH_RENDERER``), and process group.

When ``[controller].provider = "openai_compat"``, the runner starts a per-episode recording
proxy (:class:`~steward_rsi.openai_bridge.OpenAIBridgeServer`) in front of ``[controller].base_url``
and records ``trace.jsonl`` for SFT export. The job command receives:

- ``STEWARD_RSI_BRIDGE_URL`` / ``OPENAI_BASE_URL``: the proxy's OpenAI base URL (ends in ``/v1``);
- ``OPENAI_MODEL``: ``[controller].model``;
- ``STEWARD_RSI_MODEL_PATCH``: a Harness ``cordis.patch.yml`` file selecting the proxy as the
  default model (pass it to ``dsh --patch`` or copy it into the Harness home);
- ``STEWARD_RSI_CONTROLLER_KEY`` / ``OPENAI_API_KEY``: a placeholder; the proxy holds the real key.
"""

from __future__ import annotations

import concurrent.futures
import dataclasses
import json
import os
import shlex
import signal
import subprocess
import threading
import time
from pathlib import Path

from .config import Config, ConfigError, resolve_controller_key
from .openai_bridge import (CONTROLLER_KEY_ENV, PROXY_PLACEHOLDER_KEY, BridgeConfig, OpenAIBridgeServer,
                            harness_model_patch)
from .runner import PORT_STRIDE, check_round_dir, device_env, masked_env, stop_group
from .world_icl.library import WorkflowLibrary, WorkflowLibraryStore, extract_relation_operators
from .world_icl.linter import lint_library, lint_playbook, task_denylist
from .world_icl.schema import (
    SCOPE_GLOBAL,
    WICL_METHOD,
    Playbook,
    default_library_path,
    default_playbook_path,
    episode_scopes,
)
from .world_icl.store import PlaybookStore, load_published_wicl_pair

WORLD_ICL_ENV = "STEWARD_WORLD_ICL"
WORLD_ICL_CONTEXT_ENV = "STEWARD_WORLD_ICL_CONTEXT"
WORLD_ICL_ACTIVATION_ENV = "STEWARD_WORLD_ICL_ACTIVATION"
WORLD_ICL_GUIDANCE_ENV = "STEWARD_WORLD_ICL_GUIDANCE"
WORLD_ICL_ACTIVE_PARAMS_ENV = "STEWARD_WORLD_ICL_ACTIVE_PARAMS"
CONTROLLER_BASE_URL_ENV = "STEWARD_RSI_CONTROLLER_BASE_URL"

_CAPABILITY_NOTE = (
    "[WORLD-ICL CAPABILITY]\n"
    "Optional self-activatable World-ICL endpoints: "
    "GET /ego/world_icl/guidance?q=<intent> (pull advisory experience/workflows if needed) and "
    "POST /ego/world_icl {\"mode\":\"shadow\"|\"block\"|\"off\"} (toggle physical ledger). "
    "Ignore whenever unnecessary.\n"
    "[/WORLD-ICL CAPABILITY]"
)


def library_exclude_sources(cfg: Config) -> tuple[str, ...]:
    """``zero_demo`` runs never see cards extracted from S1 replays."""
    return ("s1_replay",) if cfg.world_icl.anchor_mode == "zero_demo" else ()


def lint_world_icl_load(cfg: Config, playbook: Playbook | None, library: WorkflowLibrary | None) -> list[str]:
    """Lint the Playbook/Library about to be injected; raise when ``strict_lint`` forbids starting."""
    task_re = task_denylist(cfg.task.jobs)
    problems: list[str] = []
    if playbook is not None:
        problems += [f"playbook {v.entry_id} {v.rule}: {v.detail}" for v in lint_playbook(
            playbook,
            global_token_budget=cfg.world_icl.global_token_budget,
            scoped_token_budget=cfg.world_icl.scoped_token_budget,
            task_re=task_re,
        )]
    if library is not None:
        problems += [f"library {v.entry_id} {v.rule}: {v.detail}" for v in lint_library(library, task_re=task_re)]
    if problems and cfg.world_icl.strict_lint:
        shown = "; ".join(problems[:6]) + (f"; ... (+{len(problems) - 6})" if len(problems) > 6 else "")
        raise ConfigError(f"World-ICL lint failed with strict_lint = true, refusing to start: {shown}")
    return problems


@dataclasses.dataclass
class BenchmarkEpisodePlan:
    index: int
    slot: int
    device: int
    benchmark: str
    task: str
    seed: int
    renderer: str
    dir: Path
    port: int
    env_set: dict[str, str]
    command: str

    def to_dict(self) -> dict:
        d = dataclasses.asdict(self)
        d["env_set"] = masked_env(self.env_set)
        return json.loads(json.dumps(d, default=str))


def _slug(text: str) -> str:
    return "".join(ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in text).strip("_") or "task"


def plan_benchmark(cfg: Config, round_dir: Path) -> list[BenchmarkEpisodePlan]:
    """Expand ``[[benchmark.jobs]]`` into per-episode execution plans across configured devices."""
    m = cfg.machine
    slots = len(m.devices) * m.episodes_per_device
    plans: list[BenchmarkEpisodePlan] = []
    index = 0
    for job in cfg.task.jobs:
        for seed in job.seeds:
            slot = index % slots
            device = m.devices[slot // m.episodes_per_device]
            port = m.base_port + PORT_STRIDE * slot
            ep_name = f"ep{index:03d}-{_slug(job.benchmark)}-{_slug(job.task)}-s{seed}"
            ep_dir = round_dir / ep_name
            env = {
                "PYTHONUNBUFFERED": "1",
                "PYTHONDONTWRITEBYTECODE": "1",
                "OMP_NUM_THREADS": "4",
                "OPENBLAS_NUM_THREADS": "4",
                "MKL_NUM_THREADS": "4",
                "STEWARD_BENCH_RENDERER": job.renderer,
                "STEWARD_RSI_BENCHMARK": job.benchmark,
                "STEWARD_RSI_TASK": job.task,
                "STEWARD_RSI_SEED": str(seed),
                "STEWARD_RSI_OUT": str(ep_dir),
                "STEWARD_RSI_PORT": str(port),
                "STEWARD_RECEIPT_LOG_DIR": str(ep_dir / "receipts"),
                **device_env(cfg, device),
                **m.env,
                **job.env,
            }
            if cfg.controller.provider == "openai_compat" and cfg.controller.model:
                env["OPENAI_MODEL"] = cfg.controller.model
            # Always explicit, so a disabled (R0) round is immune to inherited STEWARD_WORLD_ICL*.
            env[WORLD_ICL_ENV] = cfg.world_icl.ledger_env(cfg.world_icl.enabled)
            env[WORLD_ICL_ACTIVATION_ENV] = cfg.world_icl.activation_env(cfg.world_icl.enabled)
            if m.segmentation_configs:
                env["STEWARD_SEGMENTATION_CONFIG"] = m.segmentation_configs[m.devices.index(device)]
            fmt = {
                "benchmark": job.benchmark,
                "task": job.task,
                "seed": seed,
                "device": device,
                "port": port,
                "out": str(ep_dir),
                "renderer": env["STEWARD_BENCH_RENDERER"],
                "python": m.python,
                "repo_root": str(cfg.repo_root),
            }
            cmd = job.command.format(**fmt)
            plans.append(BenchmarkEpisodePlan(
                index=index, slot=slot, device=device, benchmark=job.benchmark, task=job.task,
                seed=seed, renderer=env["STEWARD_BENCH_RENDERER"], dir=ep_dir, port=port, env_set=env, command=cmd,
            ))
            index += 1
    return plans


def dry_run_benchmark_text(cfg: Config, plans: list[BenchmarkEpisodePlan]) -> str:
    m = cfg.machine
    lines = [
        f"task_backend=benchmark machine={m.backend} devices={m.devices} "
        f"episodes_per_device={m.episodes_per_device} wall_minutes={m.wall_minutes} "
        f"episodes={len(plans)} controller={cfg.controller.provider}",
        f"cwd: {cfg.repo_root}",
    ]
    if cfg.controller.provider == "openai_compat":
        lines.append(f"controller_upstream: {cfg.controller.base_url} model={cfg.controller.model or '<passthrough>'}")
    for p in plans:
        lines += [
            "",
            f"[{p.index}] {p.dir.name}  benchmark={p.benchmark} task={p.task} seed={p.seed} "
            f"device={p.device} port={p.port} renderer={p.renderer}",
            "  env: " + " ".join(f"{k}={shlex.quote(v)}" for k, v in sorted(masked_env(p.env_set).items())),
            f"  cmd: {p.command}",
        ]
    return "\n".join(lines) + "\n"


def _episode_instruction(p: BenchmarkEpisodePlan) -> str:
    explicit = (p.env_set.get("STEWARD_RSI_INSTRUCTION") or "").strip()
    if explicit:
        return explicit
    return p.task


def build_world_icl_guidance_payload(
    cfg: Config,
    scopes: list[str] | tuple[str, ...],
    playbook: Playbook | None,
    library: WorkflowLibrary | None = None,
    *,
    instruction: str = "",
) -> dict:
    rules: list[dict] = []
    if playbook is not None:
        selected = [SCOPE_GLOBAL, *(s for s in scopes if s != SCOPE_GLOBAL)]
        for entry in playbook.active_entries(selected):
            rules.append({
                "id": entry.id,
                "kind": entry.kind,
                "scope": entry.scope,
                "when": entry.when,
                "do": entry.do,
                "check": entry.check,
            })
    cards: list[dict] = []
    active_params: dict[str, float] = {}
    operators: list[str] = []
    top_card_id: str | None = None
    if library is not None and library.cards:
        top_k = max(1, int(cfg.world_icl.library_top_k))
        retrieved = library.select_eligible_cards(
            instruction,
            scopes,
            top_k=top_k,
            exclude_sources=library_exclude_sources(cfg),
            selective=True,
            compact_only=bool(cfg.world_icl.compact_card_only),
            min_match_score=float(cfg.world_icl.library_min_match_score),
        )
        for card in retrieved:
            c_params = card.active_param_values()
            cards.append({
                "card_id": card.card_id,
                "action_verbs": list(card.action_verbs),
                "object_roles": list(card.object_roles),
                "operators": list(card.operators),
                "embodiment_tags": list(card.embodiment_tags),
                "stages": [st.to_dict() for st in card.stages],
                "lessons": list(card.lessons),
                "params": c_params,
                "source": card.source,
            })
            if top_card_id is None:
                top_card_id = card.card_id
                active_params.update(c_params)
                operators = list(card.operators)
            else:
                for k, v in c_params.items():
                    active_params.setdefault(k, v)
    if not operators and instruction:
        operators = sorted(extract_relation_operators(instruction))
    return {
        "method": WICL_METHOD,
        "advisory": True,
        "playbookVersion": playbook.version if playbook is not None else None,
        "playbookVersionTag": playbook.version_tag if playbook is not None else None,
        "libraryVersion": library.version if library is not None else None,
        "libraryVersionTag": library.version_tag if library is not None else None,
        "topCardId": top_card_id,
        "active_params": active_params,
        "operators": operators,
        "rules": rules,
        "cards": cards,
    }


def _build_world_icl_guidance_payload(
    cfg: Config,
    p: BenchmarkEpisodePlan,
    playbook: Playbook | None,
    library: WorkflowLibrary | None = None,
) -> dict:
    instruction = _episode_instruction(p)
    scopes = episode_scopes(p.benchmark, instruction, extra_scopes=cfg.world_icl.scopes)
    return build_world_icl_guidance_payload(cfg, scopes, playbook, library=library, instruction=instruction)


def _resolve_world_icl_overlay(
    cfg: Config,
    p: BenchmarkEpisodePlan,
    playbook: Playbook | None,
    library: WorkflowLibrary | None = None,
    *,
    force_always: bool = False,
) -> tuple[str, int | None, tuple[str, ...]]:
    if (playbook is None and library is None) or (not force_always and cfg.world_icl.activation == "off"):
        return "", None, ()
    if not force_always and cfg.world_icl.activation in ("on_demand", "auto"):
        ver = playbook.version if playbook is not None else (library.version if library is not None else None)
        return _CAPABILITY_NOTE, ver, ()
    # Scopes come from (benchmark, task/instruction, body) identifiers only, never from the shell command.
    instruction = _episode_instruction(p)
    scopes = episode_scopes(p.benchmark, instruction, extra_scopes=cfg.world_icl.scopes)
    if (
        cfg.world_icl.stage == "b"
        and cfg.world_icl.compact_card_only
        and library is not None
        and library.cards
    ):
        compact_overlay, compact_ids = library.render_context(
            instruction,
            scopes,
            top_k=1,
            token_budget=min(cfg.world_icl.library_token_budget, 350),
            exclude_sources=library_exclude_sources(cfg),
            min_match_score=cfg.world_icl.library_min_match_score,
            compact=True,
            compact_only=True,
        )
        if compact_overlay:
            return compact_overlay, library.version, tuple(compact_ids)
    parts: list[str] = []
    ids: list[str] = []
    version: int | None = None
    if playbook is not None:
        pb_overlay, pb_ids = playbook.render_context(
            scopes,
            global_token_budget=cfg.world_icl.global_token_budget,
            scoped_token_budget=cfg.world_icl.scoped_token_budget,
        )
        if pb_overlay:
            parts.append(pb_overlay)
            ids.extend(pb_ids)
        version = playbook.version
    if library is not None and library.cards:
        lib_overlay, lib_ids = library.render_context(
            instruction,
            scopes,
            top_k=cfg.world_icl.library_top_k,
            token_budget=cfg.world_icl.library_token_budget,
            exclude_sources=library_exclude_sources(cfg),
            min_match_score=cfg.world_icl.library_min_match_score,
        )
        if lib_overlay:
            parts.append(lib_overlay)
            ids.extend(lib_ids)
        if version is None:
            version = library.version
    return "\n\n".join(parts), version, tuple(ids)


def prepare_world_icl(cfg: Config, p: BenchmarkEpisodePlan, env: dict[str, str],
                      playbook: Playbook | None, library: WorkflowLibrary | None,
                      force_always: bool = False) -> tuple[str, int | None, tuple[str, ...]]:
    """Prepare the controller overlay and matching Ego guidance for a single episode."""
    overlay, w_ver, w_ids = _resolve_world_icl_overlay(
        cfg, p, playbook, library=library, force_always=force_always,
    )
    world_icl_active = (playbook is not None or library is not None) and (
        force_always or cfg.world_icl.activation != "off"
    )
    # Explicit on every episode: "0" when World-ICL is off, and no stale context/guidance path is inherited.
    env[WORLD_ICL_ENV] = cfg.world_icl.ledger_env(world_icl_active)
    env[WORLD_ICL_ACTIVATION_ENV] = "always" if (force_always and world_icl_active) else cfg.world_icl.activation_env(world_icl_active)
    env.pop(WORLD_ICL_CONTEXT_ENV, None)
    env.pop(WORLD_ICL_GUIDANCE_ENV, None)
    env.pop(WORLD_ICL_ACTIVE_PARAMS_ENV, None)
    if world_icl_active:
        guidance_path = p.dir / "wicl_guidance.json"
        guidance_payload = _build_world_icl_guidance_payload(cfg, p, playbook, library=library)
        guidance_path.write_text(json.dumps(guidance_payload, indent=1) + "\n", encoding="utf-8")
        env[WORLD_ICL_GUIDANCE_ENV] = str(guidance_path)
        if guidance_payload.get("active_params") or guidance_payload.get("operators"):
            env[WORLD_ICL_ACTIVE_PARAMS_ENV] = json.dumps(
                {
                    "method": WICL_METHOD,
                    "card_id": guidance_payload.get("topCardId"),
                    "params": guidance_payload.get("active_params") or {},
                    "operators": guidance_payload.get("operators") or [],
                },
                sort_keys=True,
                separators=(",", ":"),
            )
    if overlay:
        overlay_path = p.dir / "wicl_context.md"
        overlay_path.write_text(overlay + "\n", encoding="utf-8")
        env[WORLD_ICL_CONTEXT_ENV] = str(overlay_path)
    return overlay, w_ver, w_ids


def _run_one(cfg: Config, p: BenchmarkEpisodePlan, stop_event: threading.Event,
             pids_file: Path, pids_lock: threading.Lock,
             playbook: Playbook | None = None,
             library: WorkflowLibrary | None = None,
             force_always: bool = False) -> dict:
    t0 = time.monotonic()
    p.dir.mkdir(parents=True, exist_ok=True)
    (p.dir / "logs").mkdir(exist_ok=True)
    (p.dir / "receipts").mkdir(exist_ok=True)
    log_path = p.dir / "logs" / "runner.log"
    env = dict(os.environ)
    env.update(p.env_set)

    overlay, w_ver, w_ids = prepare_world_icl(cfg, p, env, playbook, library, force_always)

    end_reason = "completed"
    rc = -1
    proc: subprocess.Popen | None = None
    bridge: OpenAIBridgeServer | None = None
    deadline = t0 + cfg.machine.wall_minutes * 60.0
    try:
        if cfg.controller.provider == "openai_compat":
            key, _ = resolve_controller_key(cfg.controller)
            trace_path = (p.dir / "trace.jsonl") if cfg.controller.record_traces else None
            real_key = key.reveal()
            bridge = OpenAIBridgeServer(BridgeConfig(
                upstream_base_url=cfg.controller.base_url,
                model=cfg.controller.model,
                api_key=real_key,
                reasoning_effort=cfg.controller.reasoning_effort,
                timeout_s=cfg.controller.timeout_s,
                trace_path=trace_path,
                system_overlay=overlay,
                world_icl_version=w_ver,
                world_icl_ids=w_ids,
            )).start()
            patch_path = p.dir / "controller_patch.yml"
            patch_path.write_text(harness_model_patch(bridge.base_url, cfg.controller.model,
                                                      api_key_env=CONTROLLER_KEY_ENV), encoding="utf-8")
            env.update({
                "STEWARD_RSI_BRIDGE_URL": bridge.base_url,
                "OPENAI_BASE_URL": bridge.base_url,
                "STEWARD_RSI_MODEL_PATCH": str(patch_path),
                CONTROLLER_KEY_ENV: PROXY_PLACEHOLDER_KEY,
                "OPENAI_API_KEY": PROXY_PLACEHOLDER_KEY,
                # VlmGrounder talks to the real upstream (never through the overlay-injecting proxy).
                CONTROLLER_BASE_URL_ENV: cfg.controller.base_url,
            })
            if real_key and not (env.get("STEWARD_VLM_API_KEY") or "").strip():
                env["STEWARD_VLM_API_KEY"] = real_key
        with log_path.open("w", encoding="utf-8") as logf:
            proc = subprocess.Popen(
                ["bash", "-c", p.command],
                cwd=cfg.repo_root,
                env=env,
                stdout=logf,
                stderr=subprocess.STDOUT,
                stdin=subprocess.DEVNULL,
                start_new_session=True,
            )
            with pids_lock:
                with pids_file.open("a", encoding="utf-8") as pf:
                    pf.write(json.dumps({"episode": p.dir.name, "pid": proc.pid, "pgid": proc.pid}) + "\n")
            while True:
                rc = proc.poll()
                if rc is not None:
                    if rc != 0:
                        end_reason = f"exit_{rc}"
                    break
                if stop_event.is_set():
                    end_reason = "interrupted"
                    stop_group(proc)
                    break
                if time.monotonic() >= deadline:
                    end_reason = "wall_limit"
                    stop_group(proc)
                    break
                time.sleep(0.25)
    finally:
        if proc is not None and proc.poll() is None:
            stop_group(proc)
        if bridge is not None:
            bridge.stop()

    wall_s = round(time.monotonic() - t0, 2)
    record = {
        "run": p.dir.name,
        "benchmark": p.benchmark,
        "task": p.task,
        "seed": p.seed,
        "device": p.device,
        "port": p.port,
        "renderer": p.renderer,
        "returncode": rc,
        "endReason": end_reason,
        "wallS": wall_s,
        "hasTrace": (p.dir / "trace.jsonl").is_file(),
        "worldIcl": env[WORLD_ICL_ACTIVATION_ENV] != "off",
        "worldIclActivation": env[WORLD_ICL_ACTIVATION_ENV],
        "egoLedger": env[WORLD_ICL_ENV],
    }
    if w_ver is not None:
        record["worldIclVersion"] = w_ver
        record["worldIclIds"] = list(w_ids)
    (p.dir / "episode.json").write_text(json.dumps(record, indent=1) + "\n", encoding="utf-8")
    return record


def execute_benchmark(cfg: Config, plans: list[BenchmarkEpisodePlan], round_dir: Path, *,
                      playbook_override: Playbook | None = None,
                      library_override: WorkflowLibrary | None = None) -> list[dict]:
    """Run all planned benchmark episodes respecting per-device concurrency and wall limits."""
    check_round_dir(round_dir)
    force_always = (playbook_override is not None or library_override is not None) and not cfg.world_icl.enabled
    active_playbook = playbook_override
    active_library = library_override
    if cfg.world_icl.enabled and (active_playbook is None or (cfg.world_icl.stage == "b" and active_library is None)):
        pub_pb, pub_lib = load_published_wicl_pair(cfg, include_library=(cfg.world_icl.stage == "b"))
        if active_playbook is None:
            active_playbook = pub_pb
        if active_library is None and cfg.world_icl.stage == "b":
            active_library = pub_lib
    lint_world_icl_load(cfg, active_playbook, active_library)
    round_dir.mkdir(parents=True, exist_ok=True)
    (round_dir / "plan.json").write_text(
        json.dumps([p.to_dict() for p in plans], indent=1) + "\n", encoding="utf-8"
    )
    pids_file = round_dir / "pids.jsonl"
    pids_lock = threading.Lock()
    stop_event = threading.Event()
    slots = len(cfg.machine.devices) * cfg.machine.episodes_per_device
    slot_queues: dict[int, list[BenchmarkEpisodePlan]] = {s: [] for s in range(slots)}
    for p in plans:
        slot_queues[p.slot].append(p)

    old_int = signal.getsignal(signal.SIGINT)
    old_term = signal.getsignal(signal.SIGTERM)

    def _on_signal(_signum, _frame):
        stop_event.set()

    signal.signal(signal.SIGINT, _on_signal)
    signal.signal(signal.SIGTERM, _on_signal)
    results: list[dict] = []
    try:
        def _worker(slot_plans: list[BenchmarkEpisodePlan]) -> list[dict]:
            out = []
            for ep in slot_plans:
                if stop_event.is_set():
                    break
                out.append(_run_one(
                    cfg, ep, stop_event, pids_file, pids_lock,
                    playbook=active_playbook, library=active_library, force_always=force_always,
                ))
            return out

        with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, slots)) as pool:
            futs = [pool.submit(_worker, q) for q in slot_queues.values() if q]
            for fut in concurrent.futures.as_completed(futs):
                results.extend(fut.result())
    finally:
        signal.signal(signal.SIGINT, old_int)
        signal.signal(signal.SIGTERM, old_term)

    results.sort(key=lambda r: r["run"])
    if stop_event.is_set():
        # Every episode is stopped and recorded; do not let callers score/review/rehearse a cut round.
        raise KeyboardInterrupt("benchmark round interrupted")
    return results
