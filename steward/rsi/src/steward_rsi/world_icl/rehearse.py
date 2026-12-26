"""Transactional S2 World Rehearsal (Cache-Copy-Verify-Merge) for ``steward_rsi``.

Strictly excludes ``gate.holdout_seeds``, selects failing Dev episodes from a scored round,
clones an isolated candidate playbook ``C = copy(M)``, runs targeted rehearsal tries in the
real world via the configured runner, and merges ``C -> M`` **only if** the candidate flips
failure -> official pass with zero regressions on paired passing anchors.
"""

from __future__ import annotations

import dataclasses
import json
import os
import time
from pathlib import Path
from typing import Any, Callable

from ..bench_score import score_benchmark_runs
from ..config import BUNDLED_LIBRARY, BenchmarkJobConfig, Config, ConfigError
from ..providers import Provider
from .diagnosis import EpisodeDiagnosis, RoundDiagnosis, analyze_round, resolve_score_json
from .library import (
    WorkflowCard,
    WorkflowLibrary,
    WorkflowLibraryStore,
    classify_operator_family,
    embodiment_tags_from_scopes,
    update_card_lifecycle,
)
from .linter import lint_library, lint_playbook, task_denylist
from .reflect import (
    ProposalBatch,
    edit_budget_for_round,
    propose_revisions,
    synthesize_zero_demo_card_updates,
)
from .schema import (
    REHEARSAL_FORMAT,
    SCOPE_GLOBAL,
    WICL_METHOD,
    Playbook,
    PlaybookEntry,
    default_library_path,
    default_playbook_path,
    read_wicl_manifest,
    update_wicl_manifest_sections,
    wicl_version_tag,
)
from .store import PairedOutcome, PlaybookStore, load_published_wicl_pair, update_lifecycle

# Optional benchmarks every GLOBAL commit must be anchored on (config-driven via [world_icl].mandatory_anchor_benchmarks).
MANDATORY_ANCHOR_BENCHMARKS: tuple[str, ...] = ()
DEFAULT_MAX_ANCHORS = 6
MIN_FLIPS = 2
_CARD_ONLY_FAILURE_MODES = frozenset({
    "wrong_peer_picked",
    "grasp_missed",
    "drawer_pull_stall",
    "wrong_referent",
    "edge_mask_only",
    "release_outside_support",
    "enclosure_closed",
    "empty_grasp_or_drop",
    "horizon_or_stall",
    "incomplete_execution",
    "vlm_or_observe_timeout",
    "transport_timeout",
    "ptc_sandbox_error",
    "zero_steps",
    "false_acceptance_finish",
    "articulation_no_progress",
    "repeated_identical_failure",
})

# Callable(cfg_subset, candidate_playbook, try_dir) -> scored_results_list[dict]
RehearsalExecutor = Callable[[Config, Playbook, Path], list[dict[str, Any]]]


@dataclasses.dataclass
class RehearsalTryReport:
    try_index: int
    proposals: ProposalBatch
    rehearsed_keys: list[list[Any]]
    flipped_to_pass: int
    anchor_regressions: int
    committed: bool
    kept_postconditions_only: bool
    reason: str
    lifecycle: dict[str, list[str]]

    def to_dict(self) -> dict[str, Any]:
        return {
            "tryIndex": self.try_index,
            "proposals": self.proposals.to_dict(),
            "rehearsedKeys": self.rehearsed_keys,
            "flippedToPass": self.flipped_to_pass,
            "anchorRegressions": self.anchor_regressions,
            "committed": self.committed,
            "keptPostconditionsOnly": self.kept_postconditions_only,
            "reason": self.reason,
            "lifecycle": self.lifecycle,
        }


@dataclasses.dataclass
class RehearsalReport:
    baseline_round: str
    playbook_path: str
    initial_version: int
    final_version: int
    committed_any: bool
    excluded_holdout_seeds: list[int]
    diagnosis: RoundDiagnosis
    tries: list[RehearsalTryReport]
    stage: str = "a"
    anchor_mode: str = "zero_demo"
    anchor_policy: str = "stratified"
    library_path: str = ""
    initial_library_version: int | None = None
    final_library_version: int | None = None

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "method": WICL_METHOD,
            "format": REHEARSAL_FORMAT,
            "baselineRound": self.baseline_round,
            "playbookPath": self.playbook_path,
            "initialVersion": self.initial_version,
            "finalVersion": self.final_version,
            "initialVersionTag": wicl_version_tag(self.initial_version),
            "finalVersionTag": wicl_version_tag(self.final_version),
            "committedAny": self.committed_any,
            "excludedHoldoutSeeds": list(self.excluded_holdout_seeds),
            "stage": self.stage,
            "anchorMode": self.anchor_mode,
            "anchorPolicy": self.anchor_policy,
            "diagnosis": self.diagnosis.to_dict(),
            "tries": [t.to_dict() for t in self.tries],
        }
        if self.library_path:
            out["libraryPath"] = self.library_path
            out["initialLibraryVersion"] = self.initial_library_version
            out["finalLibraryVersion"] = self.final_library_version
            if self.initial_library_version is not None:
                out["initialLibraryVersionTag"] = wicl_version_tag(self.initial_library_version)
            if self.final_library_version is not None:
                out["finalLibraryVersionTag"] = wicl_version_tag(self.final_library_version)
        return out

    def markdown(self) -> str:
        lines = [
            "# WICL Transactional Rehearsal Report",
            "",
            f"- Method: `{WICL_METHOD}`",
            f"- Baseline round: `{self.baseline_round}`",
            f"- Stage / Anchor: `stage={self.stage}` / `anchor_mode={self.anchor_mode}`",
            f"- Playbook: `{self.playbook_path}` (`{wicl_version_tag(self.initial_version)}` -> `{wicl_version_tag(self.final_version)}`)",
        ]
        if self.library_path:
            init_lt = wicl_version_tag(self.initial_library_version) if self.initial_library_version is not None else "none"
            final_lt = wicl_version_tag(self.final_library_version) if self.final_library_version is not None else "none"
            lines.append(
                f"- Workflow Library: `{self.library_path}` "
                f"(`{init_lt}` -> `{final_lt}`)"
            )
        lines += [
            f"- Dev episodes analyzed: `{self.diagnosis.valid_dev}` "
            f"(passed `{self.diagnosis.passed_dev}`, failed `{self.diagnosis.failed_dev}`, "
            f"excluded holdout `{self.diagnosis.excluded_holdout}`)",
            f"- Committed revision: **`{'YES' if self.committed_any else 'NO'}`**",
            "",
        ]
        if self.diagnosis.failure_counts:
            lines += ["## Failure Mode Clusters", "", "| Mode | Count |", "|---|---:|"]
            for mode, count in sorted(self.diagnosis.failure_counts.items(), key=lambda kv: (-kv[1], kv[0])):
                lines.append(f"| `{mode}` | {count} |")
            lines.append("")
        lines += ["## Rehearsal Tries", ""]
        for t in self.tries:
            lines.append(
                f"- **Try {t.try_index}**: proposals=`{len(t.proposals.accepted)}` ({t.proposals.source}), "
                f"flipped=`+{t.flipped_to_pass}`, regressions=`-{t.anchor_regressions}`, "
                f"committed=`{t.committed}` — {t.reason}"
            )
        return "\n".join(lines) + "\n"


def _job_for_episode(jobs: list[BenchmarkJobConfig], ep: EpisodeDiagnosis) -> BenchmarkJobConfig | None:
    """Exact ``(benchmark, task)`` match, else a port alias of the same task (``robotwin2`` -> ``robotwin``)."""
    for job in jobs:
        if job.benchmark == ep.benchmark and job.task == ep.task:
            return job
    aliases = [j for j in jobs if j.task == ep.task and (
        ep.benchmark.startswith(j.benchmark) or j.benchmark.startswith(ep.benchmark))]
    return aliases[0] if len(aliases) == 1 else None


def _subset_config_for_episodes(cfg: Config, selected: list[EpisodeDiagnosis],
                                anchor_mode: str | None = None) -> Config:
    """Build a shallow Config copy whose jobs/seeds cover only ``selected`` Dev episodes,
    with ``world_icl.enabled = True`` forced on so rehearsal always injects the candidate playbook."""
    active_wicl = dataclasses.replace(
        cfg.world_icl,
        enabled=True,
        activation="always",
        anchor_mode=anchor_mode or cfg.world_icl.anchor_mode,
    )
    if cfg.task.backend != "benchmark":
        seeds = sorted({e.seed for e in selected})
        new_task = dataclasses.replace(cfg.task, seeds=seeds)
        return dataclasses.replace(cfg, task=new_task, world_icl=active_wicl)

    wanted: dict[int, list[int]] = {}
    unmatched: list[str] = []
    for ep in selected:
        job = _job_for_episode(cfg.task.jobs, ep)
        if job is None:
            unmatched.append(f"{ep.benchmark}/{ep.task}")
            continue
        seeds = wanted.setdefault(id(job), [])
        if ep.seed not in seeds:
            seeds.append(ep.seed)
    if unmatched:
        raise ValueError(f"no matching [[benchmark.jobs]] for selected episodes: {', '.join(sorted(set(unmatched)))}")

    new_jobs: list[BenchmarkJobConfig] = []
    for job in cfg.task.jobs:
        seeds = wanted.get(id(job))
        if seeds:
            new_jobs.append(dataclasses.replace(job, seeds=sorted(seeds)))

    if not new_jobs:
        raise ValueError("no matching [[benchmark.jobs]] found for selected failing episodes")
    new_task = dataclasses.replace(cfg.task, jobs=new_jobs)
    return dataclasses.replace(cfg, task=new_task, world_icl=active_wicl)


def _default_rehearsal_executor(
    cfg_subset: Config,
    candidate: Playbook,
    try_dir: Path,
    candidate_library: WorkflowLibrary | None = None,
) -> list[dict[str, Any]]:
    if cfg_subset.task.backend == "benchmark":
        from ..bench_runner import execute_benchmark, plan_benchmark

        plans = plan_benchmark(cfg_subset, try_dir)
        execute_benchmark(
            cfg_subset, plans, try_dir,
            playbook_override=candidate,
            library_override=candidate_library,
        )
        results, _ = score_benchmark_runs([try_dir], try_dir / "score")
        return results

    if cfg_subset.task.backend == "toy_assembly":
        from ..config import resolve_controller_key
        from ..openai_bridge import (
            CONTROLLER_KEY_ENV,
            PROXY_PLACEHOLDER_KEY,
            BridgeConfig,
            OpenAIBridgeServer,
            harness_model_patch,
        )
        from ..runner import execute, plan
        from ..scene import load_goal, load_spec
        from ..score import score_runs
        from .schema import infer_scopes

        plans = plan(cfg_subset, try_dir)
        bridges: list[OpenAIBridgeServer] = []
        try:
            if cfg_subset.controller.provider == "openai_compat":
                key, _ = resolve_controller_key(cfg_subset.controller)
                scopes = infer_scopes(
                    embodiment="steward-bot",
                    capabilities=cfg_subset.task.name,
                    extra_scopes=cfg_subset.world_icl.scopes,
                )
                pb_overlay, pb_ids = candidate.render_context(
                    scopes,
                    global_token_budget=cfg_subset.world_icl.global_token_budget,
                    scoped_token_budget=cfg_subset.world_icl.scoped_token_budget,
                )
                parts = [pb_overlay] if pb_overlay else []
                ids = list(pb_ids)
                if candidate_library is not None and candidate_library.cards:
                    lib_overlay, lib_ids = candidate_library.render_context(
                        cfg_subset.task.name,
                        scopes,
                        top_k=cfg_subset.world_icl.library_top_k,
                        token_budget=cfg_subset.world_icl.library_token_budget,
                        exclude_sources=("s1_replay",) if cfg_subset.world_icl.anchor_mode == "zero_demo" else (),
                        min_match_score=cfg_subset.world_icl.library_min_match_score,
                    )
                    if lib_overlay:
                        parts.append(lib_overlay)
                        ids.extend(lib_ids)
                overlay = "\n\n".join(parts)
                for ep in plans:
                    trace = (ep.dir / "trace.jsonl") if cfg_subset.controller.record_traces else None
                    bridge = OpenAIBridgeServer(BridgeConfig(
                        upstream_base_url=cfg_subset.controller.base_url,
                        model=cfg_subset.controller.model,
                        api_key=key.reveal(),
                        reasoning_effort=cfg_subset.controller.reasoning_effort,
                        timeout_s=cfg_subset.controller.timeout_s,
                        trace_path=trace,
                        system_overlay=overlay,
                        world_icl_version=candidate.version,
                        world_icl_ids=tuple(ids),
                    )).start()
                    bridges.append(bridge)
                    ep.harness_patch = harness_model_patch(
                        bridge.base_url, cfg_subset.controller.model, api_key_env=CONTROLLER_KEY_ENV
                    )
                    ep.env_set[CONTROLLER_KEY_ENV] = PROXY_PLACEHOLDER_KEY
                    ep.world_icl_overlay = overlay
                    ep.world_icl_version = candidate.version
                    ep.world_icl_ids = list(ids)
            execute(cfg_subset, plans, try_dir)
        finally:
            for bridge in bridges:
                bridge.stop()
        goal, _ = load_goal(cfg_subset.repo_root)
        spec, _ = load_spec(cfg_subset.repo_root)
        results, _ = score_runs(
            [try_dir], goal, spec, cfg_subset.task.name,
            cfg_subset.task.threshold_mm, cfg_subset.task.strict_mm,
            cfg_subset.task.kit_body, try_dir / "score",
        )
        return results

    raise ValueError(f"unsupported task backend for rehearsal: {cfg_subset.task.backend!r}")


def _episode_key(ep: dict[str, Any]) -> tuple[str, str, int, str]:
    bench = str(ep.get("benchmark") or "toy_assembly")
    task = str(ep.get("task") or ep.get("kit") or "default")
    raw_seed = ep.get("seed")
    seed = int(raw_seed) if isinstance(raw_seed, int) and not isinstance(raw_seed, bool) else (
        int(raw_seed) if isinstance(raw_seed, str) and raw_seed.strip().lstrip("-").isdigit() else -1
    )
    renderer = str(ep.get("renderer") or "native")
    return (bench, task, seed, renderer)


def _episode_pass(ep: dict[str, Any]) -> bool:
    if not ep.get("valid", True):
        return False
    if "success" in ep:
        return bool(ep["success"])
    return bool(ep.get("complete"))


def _bench_priority(
    failing_benches: list[str],
    mandatory_benchmarks: tuple[str, ...] = MANDATORY_ANCHOR_BENCHMARKS,
) -> Callable[[str], tuple[int, int, str]]:
    def _key(bench: str) -> tuple[int, int, str]:
        if bench in mandatory_benchmarks:
            return (0, mandatory_benchmarks.index(bench), bench)
        if bench in failing_benches:
            return (1, failing_benches.index(bench), bench)
        return (2, 0, bench)
    return _key


def select_anchors(
    diagnosis: RoundDiagnosis,
    *,
    required_benchmarks: set[str] | None = None,
    failing: list[EpisodeDiagnosis] | None = None,
    max_anchors: int | None = DEFAULT_MAX_ANCHORS,
    anchor_policy: str = "stratified",
    include_mandatory: bool = True,
    mandatory_benchmarks: tuple[str, ...] | None = None,
) -> list[EpisodeDiagnosis]:
    """Stratified or complete passing regression anchors.

    When ``anchor_policy == "all_passing"`` (or ``max_anchors is None``), returns every passing Dev
    episode in deterministic key order so release rehearsals enforce zero regressions across all
    baseline passes. Otherwise selects one anchor for every required benchmark (plus any configured
    mandatory anchor benchmarks when ``include_mandatory=True``, i.e. GLOBAL edits) that has a
    passing Dev episode, then round-robins up to ``max_anchors``.
    """
    if anchor_policy == "all_passing" or max_anchors is None:
        return sorted(diagnosis.passing_episodes, key=lambda e: e.key)
    eff_mandatory = tuple(MANDATORY_ANCHOR_BENCHMARKS if mandatory_benchmarks is None else mandatory_benchmarks)
    passing = sorted(diagnosis.passing_episodes, key=lambda e: (e.benchmark, e.task, e.seed, e.run))
    by_bench: dict[str, list[EpisodeDiagnosis]] = {}
    for ep in passing:
        by_bench.setdefault(ep.benchmark, []).append(ep)
    failing_benches: list[str] = []
    for ep in failing or ():
        if ep.benchmark not in failing_benches:
            failing_benches.append(ep.benchmark)
    order = sorted(by_bench, key=_bench_priority(failing_benches, eff_mandatory))
    required = set(required_benchmarks if required_benchmarks is not None else by_bench)
    if include_mandatory:
        required |= set(eff_mandatory)
    picked: list[EpisodeDiagnosis] = []
    cursor = {b: 0 for b in by_bench}
    for bench in order:
        if bench in required and by_bench[bench]:
            picked.append(by_bench[bench][0])
            cursor[bench] = 1
    fill_order = order if include_mandatory else [b for b in order if b in required]
    while len(picked) < max(0, max_anchors):
        progressed = False
        for bench in fill_order:
            if len(picked) >= max_anchors:
                break
            idx = cursor[bench]
            if idx < len(by_bench[bench]):
                picked.append(by_bench[bench][idx])
                cursor[bench] = idx + 1
                progressed = True
        if not progressed:
            break
    return picked


def touched_benchmarks(
    diagnosis: RoundDiagnosis,
    entries: list[PlaybookEntry],
    cards: list[WorkflowCard] | None = None,
    *,
    exclude_sources: tuple[str, ...] = (),
) -> set[str]:
    """Benchmarks whose episodes would render any of ``entries`` / ``cards`` into their overlay."""
    eps = [e for e in diagnosis.episodes if e.valid]
    touched: set[str] = set()
    for entry in entries:
        if entry.scope == SCOPE_GLOBAL:
            touched |= {e.benchmark for e in eps}
        else:
            touched |= {e.benchmark for e in eps if entry.scope in e.scopes}
    for card in cards or ():
        probe = WorkflowLibrary(cards=[card])
        card_embs = set(card.embodiment_tags)
        for ep in eps:
            ep_embs = embodiment_tags_from_scopes(ep.scopes)
            if card_embs and ep_embs and not (card_embs & ep_embs):
                continue
            if probe.retrieve_cards(ep.instruction_text, ep.scopes, top_k=1, exclude_sources=exclude_sources):
                touched.add(ep.benchmark)
    return touched


def episode_operator_family(ep: EpisodeDiagnosis) -> str:
    """Classify one episode into a general skill/operator family for diverse S2 selection."""
    return classify_operator_family(ep.instruction_text, ep.scopes)


def select_rehearsal_targets(
    diagnosis: RoundDiagnosis,
    *,
    max_failing: int = 6,
    max_anchors: int | None = DEFAULT_MAX_ANCHORS,
    anchor_policy: str = "stratified",
) -> tuple[list[EpisodeDiagnosis], list[EpisodeDiagnosis]]:
    """Select failing Dev episodes (round-robin across operator/skill families & failure modes) plus anchors."""
    failing = list(diagnosis.failing_episodes)
    # Primary diversity axis: distinct failing operator/skill families (e.g. open_enclosure+close,
    # multi_object, vertical_rank, compartment_region, inside, on_top_of).
    # Secondary diversity axis: failure modes within and across families.
    by_family_mode: dict[str, dict[str, list[EpisodeDiagnosis]]] = {}
    for ep in failing:
        fam = episode_operator_family(ep)
        by_family_mode.setdefault(fam, {}).setdefault(ep.failure_mode, []).append(ep)

    family_queues: dict[str, list[EpisodeDiagnosis]] = {}
    for fam, mode_map in by_family_mode.items():
        ordered_modes = sorted(mode_map, key=lambda m: (-len(mode_map[m]), m))
        interleaved: list[EpisodeDiagnosis] = []
        while ordered_modes:
            next_modes: list[str] = []
            for mode in ordered_modes:
                bucket = mode_map[mode]
                if bucket:
                    interleaved.append(bucket.pop(0))
                if bucket:
                    next_modes.append(mode)
            ordered_modes = next_modes
        family_queues[fam] = interleaved

    picked_fail: list[EpisodeDiagnosis] = []
    seen_modes: set[str] = set()
    ordered_families = sorted(family_queues, key=lambda f: (-len(family_queues[f]), f))
    while len(picked_fail) < max_failing and ordered_families:
        next_families: list[str] = []
        for fam in ordered_families:
            if len(picked_fail) >= max_failing:
                break
            queue = family_queues[fam]
            if queue:
                # Prefer an episode with a not-yet-covered failure mode when available in this family.
                pick_idx = 0
                for idx, cand_ep in enumerate(queue):
                    if cand_ep.failure_mode not in seen_modes:
                        pick_idx = idx
                        break
                chosen_ep = queue.pop(pick_idx)
                picked_fail.append(chosen_ep)
                seen_modes.add(chosen_ep.failure_mode)
            if queue:
                next_families.append(fam)
        ordered_families = next_families

    anchors = select_anchors(
        diagnosis, failing=picked_fail, max_anchors=max_anchors, anchor_policy=anchor_policy,
    )
    return picked_fail, anchors


def _synthetic_try_diagnosis(
    try_dir: Path,
    baseline_map: dict[tuple[str, str, int, str], EpisodeDiagnosis],
    cand_rows: dict[tuple[str, str, int, str], list[dict[str, Any]]],
) -> RoundDiagnosis:
    """Build a try-level diagnosis from executor rows when ``score.json`` was not emitted."""
    eps: list[EpisodeDiagnosis] = []
    fcounts: dict[str, int] = {}
    for key, base_ep in baseline_map.items():
        rows = cand_rows.get(key) or []
        c_ok = bool(rows) and all(_episode_pass(r) for r in rows)
        row0 = rows[0] if rows else {}
        mode = "success" if c_ok else str(row0.get("failure_mode") or row0.get("failureMode") or base_ep.failure_mode)
        if not c_ok:
            fcounts[mode] = fcounts.get(mode, 0) + 1
        eps.append(dataclasses.replace(base_ep, success=c_ok, failure_mode=mode))
    return RoundDiagnosis(
        round_dir=str(try_dir),
        total_episodes=len(eps),
        excluded_holdout=0,
        valid_dev=len(eps),
        passed_dev=sum(1 for e in eps if e.success),
        failed_dev=sum(1 for e in eps if not e.success),
        episodes=eps,
        groups=[],
        failure_counts=fcounts,
    )


def _is_protected_seed_library(path: Path, output_dir: Path) -> bool:
    """True if ``path`` points to a bundled/read-only profile library outside ``output_dir``."""
    resolved = path.resolve()
    if resolved == BUNDLED_LIBRARY.resolve():
        return True
    out_resolved = Path(output_dir).resolve()
    if resolved.is_relative_to(out_resolved):
        return False
    if "profiles" in resolved.parts:
        return True
    if resolved.is_file() and not os.access(resolved, os.W_OK):
        return True
    return False


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


def _publish_atomic_revision(
    *,
    store: PlaybookStore,
    base_playbook: Playbook,
    cand_playbook: Playbook | None,
    playbook_summary: dict[str, Any] | None,
    lib_store: WorkflowLibraryStore | None,
    base_library: WorkflowLibrary | None,
    cand_library: WorkflowLibrary | None,
    library_summary: dict[str, Any] | None,
    strict_lint: bool,
    global_token_budget: int,
    scoped_token_budget: int,
    task_re: Any = None,
    seed_library_path: Path | None = None,
) -> tuple[Playbook, WorkflowLibrary | None, list[Any], list[Any]]:
    """Publish verified playbook/library updates via immutable revision files + one atomic manifest switch.

    Stages immutable revision artifacts first; only after all validation and immutable writes succeed
    does it atomically switch the single manifest pointer and update convenience live files, rolling
    back cleanly on any error.
    """
    pb_viols: list[Any] = []
    lib_viols: list[Any] = []
    merged_pb = base_playbook
    merged_lib = base_library

    if cand_playbook is not None:
        pb_viols = lint_playbook(
            cand_playbook,
            global_token_budget=global_token_budget,
            scoped_token_budget=scoped_token_budget,
            previous=base_playbook,
            task_re=task_re,
        )
        if strict_lint and pb_viols:
            return base_playbook, base_library, pb_viols, lib_viols
        merged_pb = cand_playbook.clone()
        merged_pb.version = int(base_playbook.version) + 1
        merged_pb.history.append({
            "ts": round(time.time(), 3),
            "method": WICL_METHOD,
            "from_version": int(base_playbook.version),
            "to_version": merged_pb.version,
            "from_version_tag": wicl_version_tag(base_playbook.version),
            "to_version_tag": merged_pb.version_tag,
            **(playbook_summary or {}),
        })

    if lib_store is not None and base_library is not None and cand_library is not None:
        lib_viols = lint_library(cand_library, task_re=task_re)
        if strict_lint and lib_viols:
            return base_playbook, base_library, pb_viols, lib_viols
        merged_lib = cand_library.clone()
        merged_lib.version = int(base_library.version) + 1
        merged_lib.history.append({
            "ts": round(time.time(), 3),
            "method": WICL_METHOD,
            "from_version": int(base_library.version),
            "to_version": merged_lib.version,
            "from_version_tag": wicl_version_tag(base_library.version),
            "to_version_tag": merged_lib.version_tag,
            **(library_summary or {}),
        })

    manifest_path = store.manifest_path
    separate_lib_manifest = (
        lib_store is not None
        and lib_store.manifest_path.resolve() != manifest_path.resolve()
    )

    # Snapshot previous live files & manifests BEFORE touching anything so rollback is exact.
    prev_manifest = manifest_path.read_text(encoding="utf-8") if manifest_path.is_file() else None
    prev_lib_manifest = (
        lib_store.manifest_path.read_text(encoding="utf-8")
        if (separate_lib_manifest and lib_store is not None and lib_store.manifest_path.is_file())
        else None
    )
    prev_pb_bytes = store.path.read_text(encoding="utf-8") if store.path.is_file() else None
    prev_pb_md = store.markdown_path.read_text(encoding="utf-8") if store.markdown_path.is_file() else None
    prev_lib_bytes = (
        lib_store.path.read_text(encoding="utf-8")
        if (lib_store is not None and lib_store.path.is_file())
        else None
    )
    prev_lib_md = (
        lib_store.markdown_path.read_text(encoding="utf-8")
        if (lib_store is not None and lib_store.path.is_file() and lib_store.markdown_path.is_file())
        else None
    )

    # Step 0: If no paired baseline `publication` pointer exists yet (e.g. bare live v1 JSON files
    # without wicl_manifest.json), anchor an immutable baseline (v1, v1) snapshot + manifest FIRST
    # before writing ANY v2 artifact or modifying ANY live JSON file.
    existing_manifest = read_wicl_manifest(manifest_path) or {}
    existing_pub = existing_manifest.get("publication") if isinstance(existing_manifest.get("publication"), dict) else None
    has_baseline_pub = bool(
        existing_pub
        and existing_pub.get("playbookPath")
        and Path(existing_pub["playbookPath"]).resolve() == store.path.resolve()
        and existing_pub.get("playbookSnapshot")
        and Path(existing_pub["playbookSnapshot"]).is_file()
        and (
            lib_store is None
            or base_library is None
            or (
                existing_pub.get("libraryPath")
                and Path(existing_pub["libraryPath"]).resolve() == lib_store.path.resolve()
                and existing_pub.get("librarySnapshot")
                and Path(existing_pub["librarySnapshot"]).is_file()
            )
        )
    )
    if not has_baseline_pub:
        base_pb_snap = store.snapshot_path(base_playbook.version)
        if not base_pb_snap.is_file():
            base_pb_text = (
                prev_pb_bytes
                if prev_pb_bytes is not None
                else (json.dumps(base_playbook.to_dict(), indent=2, ensure_ascii=False) + "\n")
            )
            _atomic_write_text(base_pb_snap, base_pb_text)
        base_sections: dict[str, dict[str, Any]] = {
            "playbook": {
                "version": base_playbook.version,
                "versionTag": base_playbook.version_tag,
                "format": base_playbook.format,
                "path": str(store.path),
                "markdown": str(store.markdown_path),
                "snapshot": str(base_pb_snap),
                "active": sum(1 for e in base_playbook.entries if e.status == "active"),
                "probation": sum(1 for e in base_playbook.entries if e.status == "probation"),
                "retired": sum(1 for e in base_playbook.entries if e.status == "retired"),
            }
        }
        base_pub: dict[str, Any] = {
            "revisionId": f"rev-p{base_playbook.version}-l{base_library.version if base_library is not None else 0}",
            "publishedAt": round(time.time(), 3),
            "playbookVersion": base_playbook.version,
            "playbookSnapshot": str(base_pb_snap),
            "playbookPath": str(store.path.resolve()),
        }
        if lib_store is not None and base_library is not None:
            base_lib_snap = lib_store.snapshot_path(base_library.version)
            if not base_lib_snap.is_file():
                base_lib_text = (
                    prev_lib_bytes
                    if prev_lib_bytes is not None
                    else (json.dumps(base_library.to_dict(), indent=2, ensure_ascii=False) + "\n")
                )
                _atomic_write_text(base_lib_snap, base_lib_text)
            base_sections["library"] = {
                "version": base_library.version,
                "versionTag": base_library.version_tag,
                "format": base_library.format,
                "path": str(lib_store.path),
                "markdown": str(lib_store.markdown_path),
                "snapshot": str(base_lib_snap),
                "cards": len(base_library.cards),
                "active": sum(1 for c in base_library.cards if c.status == "active"),
                "probation": sum(1 for c in base_library.cards if c.status == "probation"),
                "retired": sum(1 for c in base_library.cards if c.status == "retired"),
            }
            base_pub["libraryVersion"] = base_library.version
            base_pub["librarySnapshot"] = str(base_lib_snap)
            base_pub["libraryPath"] = str(lib_store.path.resolve())
            if seed_library_path is not None:
                base_pub["seedLibraryPath"] = str(seed_library_path.resolve())
        update_wicl_manifest_sections(manifest_path, base_sections, publication=base_pub)
        if separate_lib_manifest and lib_store is not None and "library" in base_sections:
            update_wicl_manifest_sections(lib_store.manifest_path, {"library": base_sections["library"]}, publication=base_pub)

    # Step 1: Stage immutable v2 revision snapshots FIRST (manifests still point to coherent baseline v1).
    pb_text: str | None = None
    pb_md: str | None = None
    pb_snap: Path | None = None
    lib_text: str | None = None
    lib_md: str | None = None
    lib_snap: Path | None = None

    manifest_sections: dict[str, dict[str, Any]] = {}
    pub_record: dict[str, Any] = {
        "revisionId": f"rev-p{merged_pb.version}-l{merged_lib.version if merged_lib is not None else 0}",
        "publishedAt": round(time.time(), 3),
    }

    pb_snap_path = store.snapshot_path(merged_pb.version)
    pb_text = json.dumps(merged_pb.to_dict(), indent=2, ensure_ascii=False) + "\n"
    pb_md = merged_pb.render_markdown()
    if cand_playbook is not None or not pb_snap_path.is_file():
        _atomic_write_text(pb_snap_path, pb_text)
    pb_snap = pb_snap_path
    manifest_sections["playbook"] = {
        "version": merged_pb.version,
        "versionTag": merged_pb.version_tag,
        "format": merged_pb.format,
        "path": str(store.path),
        "markdown": str(store.markdown_path),
        "snapshot": str(pb_snap),
        "active": sum(1 for e in merged_pb.entries if e.status == "active"),
        "probation": sum(1 for e in merged_pb.entries if e.status == "probation"),
        "retired": sum(1 for e in merged_pb.entries if e.status == "retired"),
    }
    pub_record["playbookVersion"] = merged_pb.version
    pub_record["playbookSnapshot"] = str(pb_snap)
    pub_record["playbookPath"] = str(store.path.resolve())

    if lib_store is not None and merged_lib is not None:
        lib_snap_path = lib_store.snapshot_path(merged_lib.version)
        lib_text = json.dumps(merged_lib.to_dict(), indent=2, ensure_ascii=False) + "\n"
        lib_md = merged_lib.render_markdown()
        if cand_library is not None or not lib_snap_path.is_file():
            _atomic_write_text(lib_snap_path, lib_text)
        lib_snap = lib_snap_path
        manifest_sections["library"] = {
            "version": merged_lib.version,
            "versionTag": merged_lib.version_tag,
            "format": merged_lib.format,
            "path": str(lib_store.path),
            "markdown": str(lib_store.markdown_path),
            "snapshot": str(lib_snap),
            "cards": len(merged_lib.cards),
            "active": sum(1 for c in merged_lib.cards if c.status == "active"),
            "probation": sum(1 for c in merged_lib.cards if c.status == "probation"),
            "retired": sum(1 for c in merged_lib.cards if c.status == "retired"),
        }
        pub_record["libraryVersion"] = merged_lib.version
        pub_record["librarySnapshot"] = str(lib_snap)
        pub_record["libraryPath"] = str(lib_store.path.resolve())
        if seed_library_path is not None:
            pub_record["seedLibraryPath"] = str(seed_library_path.resolve())

    try:
        # Step 2: Update live convenience files while manifest STILL points to baseline v1 immutable snapshots.
        #         Manifest-first readers continue observing coherent (v1, v1) throughout every write here.
        if cand_playbook is not None and pb_text is not None and pb_md is not None:
            _atomic_write_text(store.path, pb_text)
            _atomic_write_text(store.markdown_path, pb_md)
        if lib_store is not None and cand_library is not None and lib_text is not None and lib_md is not None:
            _atomic_write_text(lib_store.path, lib_text)
            _atomic_write_text(lib_store.markdown_path, lib_md)
        # Step 3: Atomically switch the canonical manifest pointer LAST to (v2, v2) in ONE os.replace.
        update_wicl_manifest_sections(manifest_path, manifest_sections, publication=pub_record)
        # Step 4: If library lives in a separate directory, sync its local manifest pointer so direct
        #         WorkflowLibraryStore(lib_path).load() also observes v2 after publication.
        if separate_lib_manifest and lib_store is not None and "library" in manifest_sections:
            update_wicl_manifest_sections(lib_store.manifest_path, {"library": manifest_sections["library"]}, publication=pub_record)
    except BaseException:
        try:
            # Restore convenience files first while the baseline manifest shields readers, then restore manifests.
            if cand_playbook is not None:
                if prev_pb_bytes is not None:
                    _atomic_write_text(store.path, prev_pb_bytes)
                else:
                    store.path.unlink(missing_ok=True)
                if prev_pb_md is not None:
                    _atomic_write_text(store.markdown_path, prev_pb_md)
                else:
                    store.markdown_path.unlink(missing_ok=True)
            if lib_store is not None and cand_library is not None:
                if prev_lib_bytes is not None:
                    _atomic_write_text(lib_store.path, prev_lib_bytes)
                else:
                    lib_store.path.unlink(missing_ok=True)
                if prev_lib_md is not None:
                    _atomic_write_text(lib_store.markdown_path, prev_lib_md)
                else:
                    lib_store.markdown_path.unlink(missing_ok=True)
            if prev_manifest is not None:
                _atomic_write_text(manifest_path, prev_manifest)
            else:
                manifest_path.unlink(missing_ok=True)
            if separate_lib_manifest and lib_store is not None:
                if prev_lib_manifest is not None:
                    _atomic_write_text(lib_store.manifest_path, prev_lib_manifest)
                else:
                    lib_store.manifest_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise

    return merged_pb, merged_lib, pb_viols, lib_viols


def run_world_rehearsal(
    cfg: Config,
    baseline_round_dir: Path,
    out_dir: Path,
    *,
    score_path: Path | None = None,
    playbook_path: Path | None = None,
    library_path: Path | None = None,
    stage: str | None = None,
    anchor_mode: str | None = None,
    anchor_policy: str | None = None,
    provider: Provider | None = None,
    executor: RehearsalExecutor | None = None,
    max_tries: int | None = None,
    max_episodes: int | None = None,
    max_anchors: int | None = None,
    min_flips: int | None = None,
    card_only: bool | None = None,
    exclude_seeds: set[int] | tuple[int, ...] | list[int] | None = None,
) -> RehearsalReport:
    """Execute transactional S2 World Rehearsal over failing Dev seeds of ``baseline_round_dir``."""
    wcfg = cfg.world_icl
    eff_stage = (stage or wcfg.stage or "a").strip().lower()
    eff_anchor = (anchor_mode or wcfg.anchor_mode or "zero_demo").strip().lower()
    eff_anchor_policy = (anchor_policy or getattr(wcfg, "anchor_policy", "stratified") or "stratified").strip().lower()
    if eff_anchor_policy not in ("stratified", "all_passing"):
        raise ValueError(f"anchor_policy must be 'stratified' or 'all_passing', got {eff_anchor_policy!r}")
    eff_max_anchors = (
        int(max_anchors)
        if max_anchors is not None
        else int(getattr(wcfg, "max_rehearsal_anchors", DEFAULT_MAX_ANCHORS))
    )
    pb_path = Path(playbook_path or wcfg.playbook_path or default_playbook_path(cfg.output_dir))
    store = PlaybookStore(pb_path, bootstrap_foundation=wcfg.bootstrap_foundation)
    lib_store: WorkflowLibraryStore | None = None
    library: WorkflowLibrary | None = None
    lib_path_str = ""
    seed_lib_origin: Path | None = None
    initial_lib_ver: int | None = None

    if eff_stage == "b":
        seed_lib_path = Path(library_path or wcfg.library_path or default_library_path(cfg.output_dir))
        playbook, library = load_published_wicl_pair(
            cfg, playbook_path=pb_path, library_path=seed_lib_path, include_library=True,
        )
        if _is_protected_seed_library(seed_lib_path, cfg.output_dir):
            # Never overwrite a read-only/bundled seed profile in place; publish beside store.path (one manifest).
            seed_lib_origin = seed_lib_path
            pub_lib_path = pb_path.parent / "wicl_library.json"
            lib_store = WorkflowLibraryStore(pub_lib_path, bootstrap_foundation=False)
            lib_path_str = str(pub_lib_path)
        else:
            lib_store = WorkflowLibraryStore(seed_lib_path, bootstrap_foundation=wcfg.bootstrap_foundation)
            lib_path_str = str(seed_lib_path)
        initial_lib_ver = library.version if library is not None else None
    else:
        playbook, _ = load_published_wicl_pair(cfg, playbook_path=pb_path, include_library=False)
    initial_version = playbook.version

    valid_ids = set(playbook.by_id().keys())
    if library is not None:
        valid_ids.update(library.by_id().keys())

    holdout = set(cfg.gate.holdout_seeds) | {int(s) for s in (exclude_seeds or ())}
    resolved_score = resolve_score_json(baseline_round_dir, score_path)
    diagnosis = analyze_round(
        baseline_round_dir,
        score_path=resolved_score,
        exclude_seeds=holdout,
        valid_playbook_ids=valid_ids,
    )

    eff_max_tries = max(1, int(max_tries if max_tries is not None else wcfg.max_rehearsal_tries))
    eff_max_eps = max(1, int(max_episodes if max_episodes is not None else wcfg.max_rehearsal_episodes))
    failing, _ = select_rehearsal_targets(
        diagnosis, max_failing=eff_max_eps, max_anchors=eff_max_anchors, anchor_policy=eff_anchor_policy,
    )
    task_re = task_denylist(cfg.task.jobs)
    exclude_sources = ("s1_replay",) if eff_anchor == "zero_demo" else ()

    if card_only is not None:
        eff_card_only = bool(card_only) and eff_stage == "b" and library is not None
    else:
        card_only_modes_only = (
            bool(diagnosis.failing_episodes)
            and set(diagnosis.failure_counts).issubset(_CARD_ONLY_FAILURE_MODES)
            and bool(getattr(wcfg, "compact_card_only", False))
            and any(c.source == "s1_replay" for c in (library.cards if library is not None else ()))
        )
        eff_card_only = bool(
            eff_stage == "b"
            and library is not None
            and (
                getattr(wcfg, "card_only_rehearsal", False)
                or eff_anchor in ("s1_replay", "auto")
                or card_only_modes_only
            )
        )

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tries: list[RehearsalTryReport] = []
    committed_any = False

    passing_controls = list(diagnosis.passing_episodes)
    if not failing or not passing_controls:
        report = RehearsalReport(
            baseline_round=str(baseline_round_dir),
            playbook_path=str(pb_path),
            initial_version=initial_version,
            final_version=playbook.version,
            committed_any=False,
            excluded_holdout_seeds=sorted(holdout),
            diagnosis=diagnosis,
            tries=[],
            stage=eff_stage,
            anchor_mode=eff_anchor,
            anchor_policy=eff_anchor_policy,
            library_path=lib_path_str,
            initial_library_version=initial_lib_ver,
            final_library_version=(library.version if library is not None else None),
        )
        (out_dir / "wicl_rehearsal_report.json").write_text(json.dumps(report.to_dict(), indent=2) + "\n", encoding="utf-8")
        (out_dir / "wicl_rehearsal_report.md").write_text(report.markdown(), encoding="utf-8")
        return report

    rejected_prior: list[str] = []
    current_diagnosis = diagnosis

    for try_idx in range(1, eff_max_tries + 1):
        try_dir = out_dir / f"try_{try_idx:02d}"
        candidate, cand_path = store.clone_candidate(playbook, try_dir, label="candidate")

        if eff_card_only:
            proposals = ProposalBatch(accepted=[], rejected=[], source="card_only", edit_budget=0)
        else:
            proposals = propose_revisions(
                current_diagnosis,
                candidate,
                provider=provider,
                round_index=try_idx - 1,
                strict_lint=wcfg.strict_lint,
                global_token_budget=wcfg.global_token_budget,
                scoped_token_budget=wcfg.scoped_token_budget,
                rejected_prior=rejected_prior,
                task_re=task_re,
            )

        cand_lib: WorkflowLibrary | None = None
        revised_cards: list[WorkflowCard] = []
        revised_card_ids: list[str] = []
        revised_card_sigs: list[str] = []
        if eff_stage == "b" and library is not None:
            cand_lib = library.clone()
            # zero_demo never revises (or is shown) cards that came from S1 replays; s1_replay/auto expose them.
            eligible = [c for c in cand_lib.cards if c.source not in exclude_sources]
            failing_families = {episode_operator_family(ep) for ep in current_diagnosis.failing_episodes}
            round_budget = edit_budget_for_round(try_idx - 1)
            has_intent_scoped = any(bool(c.intent_terms) for c in eligible if c.status != "retired")
            if eff_card_only and has_intent_scoped:
                card_budget = max(round_budget, min(eff_max_eps, len(current_diagnosis.failing_episodes)))
            elif eff_card_only:
                card_budget = min(max(2, len(failing_families)), round_budget)
            else:
                card_budget = round_budget
            card_updates = synthesize_zero_demo_card_updates(
                current_diagnosis,
                eligible,
                iteration=try_idx,
                task_re=task_re,
                max_updates=card_budget,
                rejected_prior=rejected_prior,
                allow_stage_edits=eff_card_only,
                skip_incomplete=False,
                out_signatures=revised_card_sigs,
            )
            ranked_modes = sorted(current_diagnosis.failure_counts.items(), key=lambda kv: (-kv[1], kv[0]))
            dom_mode = ranked_modes[0][0] if ranked_modes else "incomplete_execution"
            for idx_u, (revised_card, applied_params) in enumerate(card_updates):
                cand_lib.upsert(revised_card)
                revised_cards.append(revised_card)
                revised_card_ids.append(revised_card.card_id)
                if idx_u >= len(revised_card_sigs):
                    edit_kind = "params" if applied_params else "hint"
                    revised_card_sigs.append(f"card:{revised_card.card_id}:{dom_mode}:{edit_kind}")
            (try_dir / "wicl_candidate_library.json").write_text(
                json.dumps(cand_lib.to_dict(), indent=2, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )

        if not proposals.accepted and not revised_card_ids:
            tries.append(RehearsalTryReport(
                try_index=try_idx,
                proposals=proposals,
                rehearsed_keys=[list(ep.key) for ep in failing],
                flipped_to_pass=0,
                anchor_regressions=0,
                committed=False,
                kept_postconditions_only=False,
                reason="no lint-valid candidate proposals generated",
                lifecycle={"promoted": [], "retired": []},
            ))
            break

        for entry in proposals.accepted:
            candidate.upsert(entry)
        cand_path.write_text(json.dumps(candidate.to_dict(), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

        has_global_edit = any(e.scope == SCOPE_GLOBAL for e in proposals.accepted)
        eff_mandatory = tuple(getattr(wcfg, "mandatory_anchor_benchmarks", ()) or MANDATORY_ANCHOR_BENCHMARKS)
        # Skill/card-scoped edits touch only their matching benchmarks (no global mandatory anchors).
        touched = touched_benchmarks(
            diagnosis, list(proposals.accepted), revised_cards,
            exclude_sources=exclude_sources,
        )
        if not touched and failing:
            touched = {ep.benchmark for ep in failing}
        anchors = select_anchors(
            diagnosis,
            required_benchmarks=touched,
            failing=failing,
            max_anchors=eff_max_anchors,
            anchor_policy=eff_anchor_policy,
            include_mandatory=has_global_edit,
            mandatory_benchmarks=eff_mandatory,
        )
        selected = failing + anchors
        # Safety double-check: never allow any holdout seed into rehearsal targets.
        if any(ep.seed in holdout for ep in selected):
            raise ConfigError("holdout seed leaked into rehearsal selection")
        baseline_map = {ep.key: ep for ep in selected}
        cfg_subset = _subset_config_for_episodes(cfg, selected, anchor_mode=eff_anchor) if executor is None else cfg

        if executor is not None:
            rehearsal_results = executor(cfg_subset, candidate, try_dir)
        else:
            rehearsal_results = _default_rehearsal_executor(
                cfg_subset, candidate, try_dir, candidate_library=cand_lib,
            )
        # Duplicate keys (e.g. a job listed twice) are aggregated conservatively: all must pass.
        cand_rows: dict[tuple[str, str, int, str], list[dict[str, Any]]] = {}
        for r in rehearsal_results:
            cand_rows.setdefault(_episode_key(r), []).append(r)

        # Analyze candidate rehearsal traces for citation-tracked attribution & try-to-try diagnosis.
        cand_valid_ids = set(candidate.by_id().keys())
        if cand_lib is not None:
            cand_valid_ids.update(cand_lib.by_id().keys())
        cand_cited: dict[tuple[str, str, int, str], list[str]] = {}
        cand_diag: RoundDiagnosis | None = None
        if (try_dir / "score" / "score.json").is_file() or (try_dir / "score.json").is_file():
            try:
                cand_diag = analyze_round(
                    try_dir,
                    exclude_seeds=holdout,
                    valid_playbook_ids=cand_valid_ids,
                )
                cand_cited = {e.key: e.cited_ids for e in cand_diag.episodes}
            except FileNotFoundError:
                pass
        if cand_diag is None:
            cand_diag = _synthetic_try_diagnosis(try_dir, baseline_map, cand_rows)

        flipped = 0
        regressions = 0
        anchored_benches: set[str] = set()
        paired_outcomes: list[PairedOutcome] = []
        for key, base_ep in baseline_map.items():
            rows = cand_rows.get(key) or []
            c_ok = bool(rows) and all(_episode_pass(r) for r in rows)
            if c_ok and base_ep.official_comparable:
                # A flip on a native-comparable baseline must itself be officially comparable.
                c_ok = all(r.get("officialComparable", True) is not False for r in rows)
            b_ok = base_ep.success
            if (not b_ok) and c_ok:
                flipped += 1
            elif b_ok and (not c_ok):
                regressions += 1
            elif b_ok and c_ok:
                anchored_benches.add(base_ep.benchmark)
            cand_row = rows[0] if rows else None
            cited = tuple(cand_cited.get(key) or (cand_row.get("citedIds") if cand_row else ()) or ())
            paired_outcomes.append(PairedOutcome(key=key, baseline_pass=b_ok, candidate_pass=c_ok, cited_ids=cited))
        passing_benches = {ep.benchmark for ep in diagnosis.passing_episodes}
        required_anchor_benches = set(touched & passing_benches)
        if has_global_edit:
            required_anchor_benches |= set(eff_mandatory) | passing_benches
        elif not required_anchor_benches and passing_benches:
            required_anchor_benches = set(passing_benches)
        missing_anchor = sorted(required_anchor_benches - anchored_benches)

        if min_flips is not None:
            eff_min_flips = max(1, int(min_flips))
        elif getattr(wcfg, "min_rehearsal_flips", 0) > 0:
            eff_min_flips = int(wcfg.min_rehearsal_flips)
        elif not has_global_edit:
            eff_min_flips = 1
        else:
            eff_min_flips = MIN_FLIPS
        required_flips = min(eff_min_flips, len(failing))

        committed = False
        kept_post = False
        lifecycle = {"promoted": [], "retired": []}
        gate_ok = (
            bool(anchors)
            and len(anchored_benches) > 0
            and flipped >= max(1, required_flips)
            and regressions == 0
            and not missing_anchor
        )

        if gate_ok:
            if eff_card_only and not proposals.accepted and lib_store is not None and library is not None and cand_lib is not None:
                card_lc = update_card_lifecycle(cand_lib, paired_outcomes)
                for rcid in revised_card_ids:
                    rc = cand_lib.by_id().get(rcid)
                    if rc is not None:
                        if rc.status == "probation":
                            rc.status = "active"
                            if rcid not in card_lc["promoted"]:
                                card_lc["promoted"].append(rcid)
                        if rc.helpful == 0:
                            rc.helpful += flipped
                _, pub_lib, _, lib_viols = _publish_atomic_revision(
                    store=store,
                    base_playbook=playbook,
                    cand_playbook=None,
                    playbook_summary=None,
                    lib_store=lib_store,
                    base_library=library,
                    cand_library=cand_lib,
                    library_summary={
                        "event": "world_rehearsal_card_commit",
                        "try": try_idx,
                        "anchorMode": eff_anchor,
                        "flipped": flipped,
                        "regressions": regressions,
                        "anchorBenchmarks": sorted(anchored_benches),
                        "revisedCardId": revised_card_ids[0] if revised_card_ids else None,
                        "revisedCardIds": list(revised_card_ids),
                        "cardLifecycle": card_lc,
                    },
                    strict_lint=wcfg.strict_lint,
                    global_token_budget=wcfg.global_token_budget,
                    scoped_token_budget=wcfg.scoped_token_budget,
                    task_re=task_re,
                    seed_library_path=seed_lib_origin,
                )
                if lib_viols and wcfg.strict_lint:
                    reason = (
                        f"rehearsal passed (+{flipped}) but commit blocked by {len(lib_viols)} "
                        f"library lint violation(s); library left unchanged"
                    )
                else:
                    library = pub_lib
                    lifecycle = card_lc
                    committed = True
                    committed_any = True
                    reason = (
                        f"verified flip (+{flipped} dev pass, 0 regressions on anchors "
                        f"{sorted(anchored_benches)}); committed library {library.version_tag}"
                    )
            else:
                lifecycle = update_lifecycle(candidate, paired_outcomes)
                card_lc = {"promoted": [], "retired": []}
                stage_b_active = eff_stage == "b" and lib_store is not None and library is not None and cand_lib is not None
                if stage_b_active:
                    card_lc = update_card_lifecycle(cand_lib, paired_outcomes)
                pub_pb, pub_lib, pb_viols, lib_viols = _publish_atomic_revision(
                    store=store,
                    base_playbook=playbook,
                    cand_playbook=candidate,
                    playbook_summary={
                        "event": "world_rehearsal_commit",
                        "try": try_idx,
                        "flipped": flipped,
                        "regressions": regressions,
                        "anchorBenchmarks": sorted(anchored_benches),
                        "addedIds": [e.id for e in proposals.accepted],
                        "lifecycle": lifecycle,
                    },
                    lib_store=(lib_store if stage_b_active else None),
                    base_library=(library if stage_b_active else None),
                    cand_library=(cand_lib if stage_b_active else None),
                    library_summary=(
                        {
                            "event": "world_rehearsal_commit",
                            "try": try_idx,
                            "anchorMode": eff_anchor,
                            "flipped": flipped,
                            "regressions": regressions,
                            "revisedCardId": revised_card_ids[0] if revised_card_ids else None,
                            "revisedCardIds": list(revised_card_ids),
                            "cardLifecycle": card_lc,
                            "playbookVersion": int(playbook.version) + 1,
                        }
                        if stage_b_active
                        else None
                    ),
                    strict_lint=wcfg.strict_lint,
                    global_token_budget=wcfg.global_token_budget,
                    scoped_token_budget=wcfg.scoped_token_budget,
                    task_re=task_re,
                    seed_library_path=seed_lib_origin,
                )
                if lib_viols and wcfg.strict_lint:
                    reason = (
                        f"rehearsal passed (+{flipped}) but commit blocked by {len(lib_viols)} "
                        f"library lint violation(s); playbook and library left unchanged"
                    )
                elif pb_viols and wcfg.strict_lint:
                    reason = f"rehearsal passed (+{flipped}) but commit blocked by {len(pb_viols)} lint violation(s)"
                else:
                    playbook = pub_pb
                    if stage_b_active and pub_lib is not None:
                        library = pub_lib
                        lifecycle["promoted"] = list(lifecycle["promoted"]) + list(card_lc["promoted"])
                        lifecycle["retired"] = list(lifecycle["retired"]) + list(card_lc["retired"])
                    committed = True
                    committed_any = True
                    reason = (
                        f"verified flip (+{flipped} dev pass, 0 regressions on anchors "
                        f"{sorted(anchored_benches)}); committed v{playbook.version}"
                    )
                    if eff_stage == "b" and library is not None:
                        reason += f", library v{library.version}"
        else:
            # Discarded candidate. In card-only mode never emit GLOBAL postcondition rows.
            post_entries = [] if eff_card_only else [e for e in proposals.accepted if e.kind == "postcondition"]
            false_accept = current_diagnosis.failure_counts.get("false_acceptance_finish", 0) > 0
            if (
                post_entries
                and bool(anchors)
                and len(anchored_benches) > 0
                and regressions == 0
                and false_accept
                and not missing_anchor
                and flipped >= 1
            ):
                post_cand = playbook.clone()
                for pe in post_entries:
                    post_cand.upsert(pe)
                merged, viols = store.commit_candidate(
                    playbook,
                    post_cand,
                    summary={
                        "event": "keep_postcondition_only",
                        "try": try_idx,
                        "flipped": flipped,
                        "addedIds": [e.id for e in post_entries],
                    },
                    strict_lint=wcfg.strict_lint,
                    global_token_budget=wcfg.global_token_budget,
                    scoped_token_budget=wcfg.scoped_token_budget,
                    task_re=task_re,
                    seed_library_path=seed_lib_origin,
                )
                if not viols or not wcfg.strict_lint:
                    playbook = merged
                    kept_post = True
                    committed_any = True
            elif post_entries:
                staged_path = out_dir / "staged_postconditions.json"
                staged: list[dict[str, Any]] = []
                if staged_path.is_file():
                    try:
                        loaded = json.loads(staged_path.read_text(encoding="utf-8"))
                        staged = loaded if isinstance(loaded, list) else []
                    except (OSError, ValueError):
                        staged = []
                staged.append({
                    "try": try_idx,
                    "flipped": flipped,
                    "regressions": regressions,
                    "entries": [e.to_dict() for e in post_entries],
                })
                staged_path.write_text(json.dumps(staged, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
            for e in proposals.accepted:
                rejected_prior.append(f"{e.id}:{e.scope}:{e.kind}:{e.when[:40]}")
                for ev in e.evidence:
                    if ev.startswith("diag:"):
                        mode_tag = ev.split(":", 1)[1].split("(", 1)[0]
                        rejected_prior.append(f"{mode_tag}:{e.scope}:{e.kind}")
            rejected_prior.extend(revised_card_sigs)
            # True try-to-try diagnosis: feed the candidate's own still-failing episodes into next try!
            if cand_diag is not None and cand_diag.failing_episodes:
                current_diagnosis = cand_diag
            why = []
            if flipped < max(1, required_flips):
                why.append(f"needs >= {max(1, required_flips)} flips")
            if regressions:
                why.append("anchor regression")
            if missing_anchor:
                why.append(f"no passing anchor result for {missing_anchor}")
            reason = (
                f"discarded candidate (flipped=+{flipped}, anchor_regressions=-{regressions}"
                + (f"; {', '.join(why)}" if why else "") + ")"
                + ("; retained verified postcondition guard" if kept_post else "")
            )

        tries.append(RehearsalTryReport(
            try_index=try_idx,
            proposals=proposals,
            rehearsed_keys=[list(ep.key) for ep in selected],
            flipped_to_pass=flipped,
            anchor_regressions=regressions,
            committed=committed,
            kept_postconditions_only=kept_post,
            reason=reason,
            lifecycle=lifecycle,
        ))
        if committed:
            break

    report = RehearsalReport(
        baseline_round=str(baseline_round_dir),
        playbook_path=str(pb_path),
        initial_version=initial_version,
        final_version=playbook.version,
        committed_any=committed_any,
        excluded_holdout_seeds=sorted(holdout),
        diagnosis=diagnosis,
        tries=tries,
        stage=eff_stage,
        anchor_mode=eff_anchor,
        anchor_policy=eff_anchor_policy,
        library_path=lib_path_str,
        initial_library_version=initial_lib_ver,
        final_library_version=(library.version if library is not None else None),
    )
    (out_dir / "wicl_rehearsal_report.json").write_text(json.dumps(report.to_dict(), indent=2) + "\n", encoding="utf-8")
    (out_dir / "wicl_rehearsal_report.md").write_text(report.markdown(), encoding="utf-8")
    return report
