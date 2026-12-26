"""Generic scorer and funnel builder for external benchmark rounds (``eval.json``)."""

from __future__ import annotations

import collections
import json
from pathlib import Path


def find_benchmark_runs(paths: list[Path]) -> list[Path]:
    """Accept either round directories or direct episode directories containing ``eval.json`` or ``episode.json``."""
    found: list[Path] = []
    for path in paths:
        if not path.is_dir():
            continue
        if (path / "eval.json").is_file() or (path / "episode.json").is_file():
            found.append(path)
            continue
        for child in sorted(path.iterdir()):
            if child.is_dir() and ((child / "eval.json").is_file() or (child / "episode.json").is_file()):
                found.append(child)
    return found


def _read_json(path: Path) -> dict:
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def _official_success(ev: dict) -> bool:
    """The port's own ``success`` is authoritative; ``success_ever`` is only a fallback."""
    if "success" in ev:
        return bool(ev["success"])
    return bool(ev.get("success_ever"))


INFRA_END_REASONS = frozenset({
    "cancelled",
    "port_startup_failed", "ego_startup_failed", "driver_error",
    "port_crash", "ego_crash", "dsh_crash", "worker_error", "missing_report",
})
_CANCEL_OR_INFRA_REASONS = INFRA_END_REASONS | {"interrupted", "exit_130", "exit_143"}


def _is_infra(ev: dict, ep: dict | None = None) -> bool:
    """The driver marks crashes/startup failures/cancellations so an init ``eval.json`` is never scored."""
    if bool(ev.get("infra_error")):
        return True
    if str(ev.get("endReason") or "") in _CANCEL_OR_INFRA_REASONS:
        return True
    if ep is not None and str(ep.get("endReason") or "") in _CANCEL_OR_INFRA_REASONS:
        return True
    return False


def _infer_stage(ev: dict, ep: dict) -> str:
    if _is_infra(ev, ep):
        ev_end = str(ev.get("endReason") or "")
        ep_end = str(ep.get("endReason") or "")
        tag = ev_end if (ev.get("infra_error") or ev_end in _CANCEL_OR_INFRA_REASONS) else ep_end
        return f"infra_{tag or 'error'}"[:80]
    if not ev or not ("success" in ev or "success_ever" in ev):
        return "infra_missing_eval"
    if _official_success(ev):
        return "success"
    if ep.get("endReason") == "wall_limit":
        return str(ep["endReason"])
    if str(ev.get("endReason") or "") == "timeout":
        return "timeout"
    reason = str(ev.get("failure_reason") or ev.get("error") or ev.get("reason") or "").strip()
    if reason:
        return reason[:80]
    steps = int(ev.get("steps", ev.get("take_action_cnt", 0)) or 0)
    horizon = ev.get("horizon_steps", ev.get("step_lim"))
    if steps == 0:
        return "zero_steps"
    if horizon and steps >= int(horizon):
        return "horizon_reached"
    return "incomplete"


def score_benchmark_episode(run_dir: Path) -> dict:
    ev = _read_json(run_dir / "eval.json")
    ep = _read_json(run_dir / "episode.json")
    infra = _is_infra(ev, ep)
    valid = bool(ev) and ("success" in ev or "success_ever" in ev) and not infra
    success = _official_success(ev) if valid else False
    steps = int(ev.get("steps", ev.get("take_action_cnt", 0)) or 0) if ev else 0
    horizon = ev.get("horizon_steps", ev.get("step_lim"))
    # Pair runs by configured job name even when the port reports an alias such as "robotwin2".
    benchmark = str(ep.get("benchmark") or ev.get("benchmark") or "unknown")
    task = str(ep.get("task") or ev.get("task") or ev.get("suite") or ev.get("env") or "default")
    seed_raw = ep.get("seed", ev.get("seed", ev.get("init", ev.get("episode", ev.get("variant", 0)))))
    try:
        seed = int(seed_raw)
    except (TypeError, ValueError):
        seed = 0
    stage = _infer_stage(ev, ep)
    actual = ev.get("renderer") or ep.get("renderer") or "native"
    runtime = ev.get("renderer_runtime") or {}
    if isinstance(actual, dict):
        runtime = actual
        actual = actual.get("renderer", "unknown")
        if actual == "native SAPIEN 3":
            actual = "native"
    renderer = str(actual)
    if runtime.get("fallback"):
        renderer = "mixed" if runtime.get("t4_captures") else "cpu"
    ep_end = str(ep.get("endReason") or "")
    ev_end = str(ev.get("endReason") or "")
    if ep_end in ("", "completed") and (ev_end == "timeout" or (infra and ev_end)):
        end_reason = ev_end
    else:
        end_reason = ep_end or ev_end or stage
    return {
        "run": run_dir.name,
        "valid": valid,
        "benchmark": benchmark,
        "task": task,
        "seed": seed,
        "renderer": renderer,
        # A record without the field is comparable only when it used the native renderer.
        "officialComparable": not runtime.get("fallback") and bool(ev.get("official_comparable", renderer == "native")),
        "successEver": bool(ev.get("success_ever")) if "success_ever" in ev else None,
        "lang": str(ev.get("lang") or ev.get("instruction") or ""),
        "steps": steps,
        "horizonSteps": int(horizon) if horizon is not None else None,
        "wallS": ep.get("wallS"),
        "endReason": end_reason,
        "stage": stage,
        "success": success,
        "complete": success,
        "completeStrict": success,
        "hasTrace": (run_dir / "trace.jsonl").is_file(),
    }


def benchmark_funnel(results: list[dict]) -> dict:
    valid = [r for r in results if r["valid"]]
    infra = len(results) - len(valid)
    n_valid = len(valid)
    n_success = sum(1 for r in valid if r["success"])
    n_moved = sum(1 for r in valid if r["steps"] > 0)
    stages = collections.Counter(r["stage"] for r in results)
    by_bench: dict[str, dict] = {}
    for r in results:
        key = f"{r['benchmark']}/{r['task']}"
        grp = by_bench.setdefault(key, {"benchmark": r["benchmark"], "task": r["task"],
                                        "total": 0, "valid": 0, "success": 0, "moved": 0})
        grp["total"] += 1
        if r["valid"]:
            grp["valid"] += 1
            grp["success"] += int(r["success"])
            grp["moved"] += int(r["steps"] > 0)
    for grp in by_bench.values():
        grp["rate"] = round(grp["success"] / grp["valid"], 4) if grp["valid"] else 0.0

    fail_stages = [(k, v) for k, v in stages.items() if k != "success"]
    worst_stage = max(fail_stages, key=lambda kv: kv[1])[0] if fail_stages else "none"
    return {
        "backend": "benchmark",
        "episodes": len(results),
        "valid": n_valid,
        "infraFailures": infra,
        "moved": n_moved,
        "success": n_success,
        "complete": n_success,
        "successRate": round(n_success / n_valid, 4) if n_valid else 0.0,
        "successRateAll": round(n_success / len(results), 4) if results else 0.0,
        "movedRate": round(n_moved / n_valid, 4) if n_valid else 0.0,
        "failureStages": dict(stages),
        "worstStage": worst_stage,
        "byBenchmark": by_bench,
    }


def benchmark_markdown(results: list[dict], summary: dict) -> str:
    n_valid = summary["valid"]
    rate = f"{100.0 * summary['successRate']:.1f}%" if n_valid else "n/a"
    total = summary["episodes"]
    all_rate = f"{100.0 * summary['successRateAll']:.1f}%" if total else "n/a"
    lines = [
        "# Benchmark Funnel",
        "",
        f"Episodes: {summary['episodes']} total, {n_valid} valid, {summary['infraFailures']} infra failures.",
        f"Moved (>0 steps): {summary['moved']}/{n_valid}.",
        f"Success among valid episodes: **{summary['success']}/{n_valid} ({rate})**. "
        f"Success among all episodes: **{summary['success']}/{total} ({all_rate})**.",
        f"Dominant failure stage: `{summary['worstStage']}`.",
        "",
        "## By benchmark / task",
        "",
        "| Benchmark | Task | Valid | Moved | Success | Rate |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for grp in sorted(summary["byBenchmark"].values(), key=lambda g: (g["benchmark"], g["task"])):
        r_pct = f"{100.0 * grp['rate']:.1f}%" if grp["valid"] else "n/a"
        lines.append(f"| {grp['benchmark']} | {grp['task']} | {grp['valid']}/{grp['total']} | "
                     f"{grp['moved']} | {grp['success']} | {r_pct} |")
    lines += [
        "",
        "## Failure stages",
        "",
        "| Stage | Count |",
        "|---|---:|",
    ]
    for stage, count in sorted(summary["failureStages"].items(), key=lambda kv: (-kv[1], kv[0])):
        lines.append(f"| `{stage}` | {count} |")
    lines += [
        "",
        "## Episodes",
        "",
        "| Run | Benchmark | Task | Seed | Renderer | Steps | Stage | Success |",
        "|---|---|---|---:|---|---:|---|---:|",
    ]
    for r in results:
        lines.append(
            f"| {r['run']} | {r['benchmark']} | {r['task']} | {r['seed']} | {r['renderer']} | "
            f"{r['steps']} | `{r['stage']}` | {'yes' if r['success'] else 'no'} |"
        )
    return "\n".join(lines) + "\n"


def score_benchmark_runs(paths: list[Path], out_dir: Path | None = None) -> tuple[list[dict], dict]:
    runs = find_benchmark_runs(paths)
    results = [score_benchmark_episode(r) for r in runs]
    summary = benchmark_funnel(results)
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "score.json").write_text(
            json.dumps({"summary": summary, "episodes": results}, indent=1) + "\n", encoding="utf-8"
        )
        (out_dir / "funnel.md").write_text(benchmark_markdown(results, summary), encoding="utf-8")
    return results, summary
