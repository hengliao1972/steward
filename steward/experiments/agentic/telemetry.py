"""Read-only Bridge monitor. Run python -B telemetry.py next to runs/.

Output: {"ts": unix_seconds, "counts": {state: count}, "runs": [episode, ...]}.
actions counts logged samples. commands counts before_command samples only and
is a lower bound if a command completed without a subsequent measurement.
npu_frames counts batches after precheck, npu_views counts their camera views.
Only state=finished is scoreable.
"""

from collections import Counter
import hashlib
import json
import math
import os
from pathlib import Path
import re
import time

GROUPS = ("robotwin", "libero", "robocasa")
END = {"success", "agent_done", "horizon_done", "timeout"}
INVALID = {
    "cancelled",
    "startup_error",
    "runtime_error",
    "driver_error",
    "port_startup_failed",
    "ego_startup_failed",
    "port_crash",
    "ego_crash",
    "dsh_crash",
    "worker_error",
    "missing_report",
    "interrupted",
}
HOOKS = ("on_estimate", "on_plan", "on_motion", "errors")


def integer(*values):
    return next((v for v in values if type(v) is int and 0 <= v < 2**63), None)


def number(v):
    if type(v) in (float, int) and 0 <= v < 1e12 and math.isfinite(v):
        return v
    return None


def flag(v):
    return v if type(v) is bool else None


def obj(v):
    return v if isinstance(v, dict) else {}


def safe_file(p):
    return not p.is_symlink() and not p.parent.is_symlink() and p.is_file()


def read(p, issues):
    try:
        if safe_file(p):
            item = json.loads(p.read_bytes())
            if isinstance(item, dict):
                return item
            issues.add(p.name)
    except (OSError, ValueError, RecursionError):
        issues.add(p.name)
    return {}


def events(p, issues):
    """Ignore incomplete writes and bound a scan to the current log size."""
    try:
        if not safe_file(p):
            return
        with p.open("rb") as fh:
            end = os.fstat(fh.fileno()).st_size
            while fh.tell() < end:
                line = fh.readline(end - fh.tell())
                if not line.endswith(b"\n"):
                    issues.add(p.name)
                    break
                try:
                    item = json.loads(line)
                except (ValueError, RecursionError):
                    issues.add(p.name)
                    continue
                if isinstance(item, dict):
                    yield item
                else:
                    issues.add(p.name)
    except OSError:
        issues.add(p.name)


def alive(pid, marker):
    """Linux process state. Reject zombies and PIDs reused after the marker."""
    if not pid or not Path("/proc/uptime").is_file():
        return None
    try:
        fields = Path(f"/proc/{pid}/stat").read_text(errors="replace").rsplit(")", 1)[1].split()
    except FileNotFoundError:
        return False
    except (OSError, IndexError):
        return None
    try:
        if fields[0] in ("Z", "X", "x"):
            return False
        started = int(fields[19]) / os.sysconf("SC_CLK_TCK")
        uptime = float(Path("/proc/uptime").read_text().split()[0])
        return time.time() - uptime + started <= marker.stat().st_mtime + 1
    except (OSError, ValueError, IndexError, AttributeError):
        return None


def child_alive(p):
    try:
        if safe_file(p):
            return alive(integer(int(p.read_bytes()[:24])), p)
    except (OSError, ValueError):
        pass
    return None


def reference_id(component, name):
    return hashlib.sha256(f"{component}:{name}".encode()).hexdigest()


def injected_references(d):
    """Record module-qualified identifiers, never program source or returned data."""
    issues = set()
    refs = set()
    for event in events(d / "shared.jsonl", issues):
        component = event.get("component")
        names = event.get("references")
        if (
            component not in ("helpers.py", "guards.py")
            or not re.fullmatch("[0-9a-f]{64}", str(event.get("sha256", "")))
            or not isinstance(names, list)
        ):
            continue
        refs.update(
            reference_id(component, name)
            for name in names
            if isinstance(name, str) and re.fullmatch(r"rsi_[A-Za-z0-9_]{1,36}", name)
        )
    return [] if issues else sorted(refs)


def episode(d, now):
    issues = set()

    def get(name):
        return read(d / (name + ".json"), issues)

    def rows(name):
        return events(d / (name + ".jsonl"), issues)

    run, start, service = get("run"), get("start"), get("service-start")
    result, terminal = get("result"), get("terminal")
    ev, progress = get("port/eval"), get("steps")
    driver = alive(integer(run.get("pid")), d / "run.json")
    actor, port = child_alive(d / "actor.pid"), child_alive(d / "port.pid")
    group = run.get("group", result.get("group"))
    raw = result.get("reason") or terminal.get("reason")
    reason = raw if isinstance(raw, str) and raw in END | INVALID else ("other" if raw else None)
    score = flag(ev.get("success"))
    recorded = flag(result.get("official_success"))
    infra = flag(result.get("infra_error"))
    error = None
    if result:
        if infra or reason in INVALID or result.get("error") or ev.get("infra_error"):
            error = reason if reason in INVALID else "infra_error"
        elif score is None or recorded is None or infra is None or reason not in END:
            error = "incomplete_report"
        elif score != recorded or score != flag(result.get("success")):
            error = "score_mismatch"
        state = "invalid" if error else "finished"
    elif driver is False:
        state, error = "interrupted", "driver_exited_without_result"
        reason = reason or "interrupted"
    elif terminal:
        state = "finalizing"
    elif driver is None:
        state = "unknown" if run else "initializing"
    else:
        state = "running" if start else "precheck"

    ts = number(start.get("start"))
    stop = number(terminal.get("wall"))
    if not stop and (driver is False or result):
        times = []
        for name in (
            "run.json",
            "start.json",
            "steps.json",
            "actor.jsonl",
            "cells.jsonl",
            "actions.jsonl",
            "port/eval.json",
        ):
            try:
                if safe_file(d / name):
                    times.append((d / name).stat().st_mtime)
            except OSError:
                issues.add(name)
        stop = min(now, max(times, default=now))
    seconds = number(result.get("seconds"))
    if seconds is None:
        seconds = round(max(0, (stop or now) - ts), 1) if ts else 0
    tools = actor_errors = cells = cells_ok = sams = actions = commands = jobs = 0
    failed_jobs = plans = rejected = 0
    for a in rows("actor"):
        tools += a.get("type") == "tool_call"
        actor_errors += a.get("type") == "error"
    for c in rows("cells"):
        cells += 1
        cells_ok += c.get("ok") is True
        sams += c.get("ok") is True and c.get("sam") is True
    for a in rows("actions"):
        actions += 1
        commands += obj(a.get("execution")).get("stage") == "before_command"
    for j in rows("jobs"):
        jobs += 1
        failed_jobs += obj(j.get("job")).get("state") == "failed"
    for p in rows("plans"):
        plans += 1
        rejected += obj(p.get("receipt")).get("feasible") is False
    hooks = Counter()
    for h in rows("hooks"):
        if h.get("event") == "runtime_fault":
            hooks["errors"] += 1
        elif h.get("event") == "runtime":
            phase = obj(h.get("decision")).get("phase")
            if phase in ("on_plan", "on_motion"):
                hooks["on_estimate"] += 1
                hooks[phase] += 1
    totals = obj(result.get("hooks"))
    pre = integer(service.get("npu_precheck"))
    nf = views = 0
    for batch in rows("npu_frames"):
        nf += 1
        if ts and pre is not None and nf > pre:
            views += integer(batch.get("batch"), 0)
    frames = integer(result.get("npu_frames")) if ts else 0
    if frames is None and pre is not None:
        frames = max(nf - pre, 0)
    return dict(
        tag=d.name,
        g=group if group in GROUPS else None,
        index=integer(run.get("index"), result.get("index")),
        card=integer(run.get("npu"), result.get("device")),
        state=state,
        reason=reason,
        error=error,
        invalid=state in ("invalid", "interrupted"),
        infra_error=infra,
        official_success=score,
        success=flag(result.get("success")),
        injected_references=injected_references(d),
        alive=driver,
        actor_alive=actor,
        port_alive=port,
        seconds=seconds,
        steps=integer(ev.get("steps"), ev.get("take_action_cnt"), result.get("steps"), progress.get("steps")),
        limit=integer(
            ev.get("horizon_steps"), ev.get("step_lim"), result.get("limit"), progress.get("limit")
        ),
        tools=integer(result.get("tools"), tools),
        actor_errors=actor_errors,
        cells=integer(result.get("cells"), cells),
        cells_ok=cells_ok,
        sam_cells=integer(result.get("sam_cells"), sams),
        location_results=integer(result.get("location_results"),sum(1 for _ in rows("locations"))),
        locate_calls=integer(result.get("locate_calls")),
        plans=plans,
        rejected=rejected,
        jobs=integer(result.get("jobs"), jobs),
        failed_jobs=failed_jobs,
        actions=actions,
        commands=commands,
        hooks={k: integer(totals.get(k), hooks[k]) for k in HOOKS},
        npu_frames=frames,
        npu_views=views,
        npu_precheck=pre,
        npu_total=nf,
        read_issues=sorted(issues),
    )


def snapshot(root):
    now = time.time()
    base = root / "runs"
    runs = []
    if base.is_dir() and not base.is_symlink():
        for d in sorted(base.iterdir()):
            if d.is_dir() and not d.is_symlink() and re.fullmatch("[a-zA-Z0-9_-]+", d.name):
                runs.append(episode(d, now))
    return dict(ts=round(now, 3), counts=dict(Counter(r["state"] for r in runs)), runs=runs)


if __name__ == "__main__":
    print(json.dumps(snapshot(Path(__file__).resolve().parent), allow_nan=False, separators=(",", ":")))
