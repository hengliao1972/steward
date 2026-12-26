"""Entry point inside the disposable network-isolated Lite runtime.

Only the broker client and perception/motion stack live here. The scheduler,
actor, trial selection, scoring, and all service credentials stay on the host.
"""

from __future__ import annotations

if __name__ == "__main__":
    import research_trace

    research_trace.start()

import ast
from contextlib import ExitStack
import hashlib
import json
import os
from pathlib import Path
import tempfile
import time

from research_proxy import Proxy

WORK = Path("/work")
LINKS = Path("/links")
INPUT = Path("/input")
OUT = Path("/out")
RETURN = Path("/return")
_STATE_MAX = 100_000


def _clock():
    data = json.loads((INPUT / "clock.json").read_bytes())
    # Only public trialClock fields, never arbitrary host metadata.
    clock = {key: data[key] for key in ("remainingSeconds", "physicsSteps", "horizonSteps")}
    if any(type(v) is not int or v < 0 for v in clock.values()):
        raise ValueError("Invalid trial clock")
    return clock


def _publish(state, previous=None):
    raw = json.dumps(state, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode()
    if len(raw) > _STATE_MAX:
        raise ValueError("Oversized research state")
    if raw == previous:
        return previous
    with tempfile.NamedTemporaryFile(dir=OUT, prefix=".state-", delete=False) as tmp:
        tmp.write(raw)
    path = Path(tmp.name)
    try:
        path.chmod(0o644)
        path.replace(OUT / "state.json")
    finally:
        path.unlink(missing_ok=True)
    return raw


def _shared(runtime, revision, request, component):
    """Mirror Bridge.with_shared without importing Bridge's simulator dependencies."""
    source, module = request.get("source"), revision / component
    if not isinstance(source, str) or not module.is_file() or runtime.out_dir.name == "probe":
        return request
    library = module.read_text(encoding="utf8")
    names = {f.name for f in ast.parse(library).body if isinstance(f, ast.FunctionDef)}
    try:
        calls = {
            node.func.id
            for node in ast.walk(ast.parse(source))
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in names
        }
    except (SyntaxError, ValueError):
        return request
    if not calls:
        return request
    code = library.rstrip() + "\n" + source
    entry = dict(
        wall=time.time(),
        component=component,
        references=sorted(calls),
        sha256=hashlib.sha256(code.encode()).hexdigest(),
    )
    with (runtime.out_dir / "shared.jsonl").open("a", encoding="utf8") as f:
        f.write(json.dumps(entry, ensure_ascii=False, allow_nan=False) + "\n")
    return dict(request, source=code)


def _bind(runtime):
    # Never import trial.py, port96, actors or any evaluator into the container.
    import lite_policy
    from core96 import DEFAULT_SOURCE, MeasuredRules, NAME

    revision = Path(os.environ["RSI_REV"])
    if not revision.is_absolute():
        raise ValueError("Require a pinned absolute revision")
    control = runtime.control()
    if control.get("engine") != "universal_lite" or runtime.legacy_skills:
        raise RuntimeError("Expected slim Universal Lite")
    if bool(control.get("pointSegmentation")) != bool(os.getenv("STEWARD_POINT_SAM_PORT")):
        raise RuntimeError("Point service configuration mismatch")
    run, manage = runtime.cells.run, runtime.hooks.manage
    runtime.cells.run = lambda req: run(_shared(runtime, revision, req, "helpers.py"))
    runtime.hooks.manage = lambda req: manage(_shared(runtime, revision, req, "guards.py"))
    frozen = WORK / "baseline_core.py"
    reference = frozen.read_text(encoding="utf8") if frozen.is_file() else DEFAULT_SOURCE
    runtime.core_rules = MeasuredRules(reference, (revision / NAME).read_text(encoding="utf8"))
    guidance = (revision / "guidance.txt").read_text(encoding="utf8")
    runtime.omit_recent_programs = "recent" in lite_policy.split_guidance(guidance)[0]
    runtime.trial_clock = _clock
    return runtime.core_rules


def _segmenter(port):
    from steward.ego.segmenter import Segmenter

    service = OUT / "services.toml"
    service.write_text(
        f"""[services.sam3]
title = "SAM 3 local NPU"
kind = "segmentation"
urls = ["http://127.0.0.1:{port}"]
docs = "http://127.0.0.1:{port}/"
health = "/api/health"
timeout_s = 120
[services.sam3.endpoints]
segment = "POST /api/segment"
""",
        encoding="utf8",
    )
    return Segmenter.from_files(WORK / "config/segmentation.toml", service)


def _runtime(robot, sam):
    # Same direct Universal Lite branch as steward.cli._start_ego, without the
    # CLI's scene authoring, world and benchmark imports.
    from steward.ego.universal_lite import UniversalLiteRuntime
    from steward.ego.universal_runtime import DirectRobotLink

    body = os.environ["RESEARCH_BODY"]
    link = DirectRobotLink(f"http://127.0.0.1:{robot}")
    identity = link.require_body(body)
    return (
        UniversalLiteRuntime(link, body=body, identity=identity, out_dir=OUT, segmenter=_segmenter(sam)),
        identity,
    )


def _serve(trace, state):
    # Install both sandbox bindings before any module caches run_code or PluginProcess.
    from research_cells import install_client

    install_client(str(LINKS / "cells"))
    from steward.ego.server import ego_api

    with ExitStack() as stack:

        def relay(listen, target, kind):
            proxy = Proxy(listen, target, kind).start()
            stack.callback(proxy.close)
            return proxy.port

        if os.environ.get("STEWARD_POINT_SAM_PORT"):
            os.environ["STEWARD_POINT_SAM_PORT"] = str(relay(0, LINKS / "point", "point"))
        robot = relay(0, LINKS / "robot", "robot")
        sam = relay(0, LINKS / "sam", "sam")
        runtime, identity = _runtime(robot, sam)
        stack.callback(runtime.stop)
        runtime.start()
        native = _bind(runtime)
        api = ego_api(runtime, port=0, robot_identity=identity).start()
        stack.callback(api.stop)
        relay(RETURN / "ego", api.port, "ego")
        stack.callback(runtime._stop_event.set)
        state["ready"] = True
        previous = None
        while not (INPUT / "stop").exists():
            # status() holds the plugin lock during callbacks. A snapshot of the
            # Counter avoids blocking the stop signal behind a running plugin.
            state.update(
                busy=bool(runtime.binding.busy()),
                hooks=dict(runtime.hooks.stats),
                native=native.summary(),
                source_hits=trace.hits(),
            )
            previous = _publish(state, previous)
            time.sleep(0.08)
        runtime._stop_event.set()
        (OUT / "terminal.json").write_text('{"reason":"stop"}', encoding="utf8")
    # Capture effects through shutdown, including the last motion callback.
    state.update(
        ready=False,
        busy=False,
        hooks=runtime.hooks.status()["stats"],
        native=native.summary(),
        source_hits=trace.hits(),
    )


def main(trace):
    state = dict(ready=False, busy=False, hooks={}, native={}, error=None, source_hits={})
    try:
        _publish(state)
        if (INPUT / "stop").exists():
            return 0
        if os.getenv("STEWARD_LITE_LEGACY_SKILLS") == "1":
            raise ValueError("Legacy skills are disabled")
        os.environ["STEWARD_EGO_ENGINE"] = "universal_lite"
        os.environ["STEWARD_SOURCE"] = str(WORK)
        os.environ.pop("STEWARD_SAM_LOCAL_URL", None)
        _serve(trace, state)
        if hasattr(trace, "coverage"):
            state["source_lines"] = trace.coverage()
        _publish(state)
        return 0
    except Exception as exc:
        # An invalid/oversized telemetry field must not prevent a bounded error state.
        state.update(ready=False, busy=False, error=f"{type(exc).__name__}: {str(exc)[:500]}")
        try:
            _publish(state)
        except (ValueError, TypeError):
            _publish(dict(state, hooks={}, native={}, source_hits={}))
        return 1


if __name__ == "__main__":
    raise SystemExit(main(research_trace))
