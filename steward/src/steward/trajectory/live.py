"""Collect one agent run and publish it only after simulator and dataset validation."""

from __future__ import annotations

import json
import re
import shutil
import tempfile
import uuid
from bisect import bisect_right
from pathlib import Path

import numpy as np

from . import dataset
from .annotation import annotate, feedback, observed, require


def check_dependencies():
    for name in ("ffmpeg", "ffprobe"):
        if not shutil.which(name):
            raise ValueError(f"--save-trajectory requires {name} on PATH")


def instrument(command, env, name, directory):
    """Keep the catalog's interpreter, adapter, environment and selectors."""
    args = command.copy()
    i = 2 if args[1:2] == ["-u"] else 1
    script = Path(args[i]).name if len(args) > i else ""
    valid = (
        name == "libero"
        and (script == "libero_port.py" or (script == "planar_bridge.py" and args[i + 1 : i + 2] == ["libero_port"]))
    ) or (name == "robocasa" and script == "robocasa_port.py")
    require(valid, "--save-trajectory requires the standard LIBERO or RoboCasa Python port")
    args.insert(i, str(Path(__file__).with_name("port.py")))
    return args, env | {"STEWARD_CAPTURE_DIR": str(directory)}


def clean(value):
    """Keep tool data only. Strip local endpoints and reject credentials and private paths."""
    text = json.dumps(value, ensure_ascii=False, allow_nan=False)
    text = re.sub(r"http://(?:127\.0\.0\.1|localhost):[0-9]+", "local-ego", text)
    require(
        not re.search(
            r"(?i)(?:authorization:|bearer\s+|api[_-]?key|sk-[0-9a-z_-]{12,}|/root/|/mnt/|reasoning_content)", text
        ),
        "sensitive tool content, skipping trajectory",
    )
    return json.loads(text)


def doro_calls(memory, instruction):
    log = dataset.rows(memory)
    replies = {r["call"]: r for r in log if r["type"] == "feedback"}
    task = next((r for r in log if r["type"] == "task"), None)
    require(task is not None, "missing Doro task record")
    user_input = next((row["message"] for row in log if row["type"] == "input"), [])
    require(
        any(instruction in part["text"] for part in user_input if part["type"] == "text"),
        "Doro instruction differs from the evaluated task",
    )
    calls = []
    for decision in log:
        if decision["type"] != "decision":
            continue
        for part in decision["content"]:
            if part["type"] != "tool-call":
                continue
            result = replies.get(part["id"], {})
            calls.append(
                {
                    "step": decision["step"],
                    "call": part["id"],
                    "tool": part["name"],
                    "arguments": json.loads(part["arguments"]),
                    "status": result.get("status", "unanswered"),
                    "feedback": "\n".join(x["text"] for x in result.get("content", []) if x["type"] == "text"),
                }
            )
    return calls, task["version"], sum(r["type"] == "model_call" for r in log)


class Capture:
    """Per-turn event buffer. The CLI reads it only once the turn is idle."""

    def __init__(self):
        self.events = []
        self.chat = None

    def attach(self, chat):
        self.chat = chat
        chat.benchmark_tools = self.events

    def decisions(self, frames, instruction):
        calls = []
        timings = {}
        replies = {}
        for stamp, event in self.events:
            key = event["callId"]
            if event["type"] == "tool_call":
                timings[key] = [stamp, None]
                calls.append(
                    {"step": len(calls) + 1, "call": key, "tool": event["tool"], "arguments": event.get("input")}
                )
            else:
                replies[key] = event
                if key in timings:
                    timings[key][1] = stamp
        for c in calls:
            reply = replies.get(c["call"], {})
            c.update(status=reply.get("status", "unanswered"), feedback=str(reply.get("result", "")))
        version = model = count = None
        controller = self.chat.controller
        if controller == "doro-bot":
            agent = self.chat.agents["robot"]
            calls, version, count = doro_calls(agent.doro_task.memory, instruction)
            model = (agent.doro_outcome or {}).get("model") or self.chat._doro_default_model()
        require(calls, "no tool calls were captured for this episode")
        require(len({c["call"] for c in calls}) == len(calls), "duplicate tool call ID")
        stamps = [s["monotonic_ns"] for s in frames]
        require(stamps == sorted(stamps), "unordered frame timestamps")
        clock = np.array([s["time"] for s in frames])
        events = []
        for i, c in enumerate(calls):
            timing = timings.get(c["call"])
            if timing:
                start, end = timing
                a = max(0, bisect_right(stamps, start) - 1)
                b = max(0, bisect_right(stamps, end) - 1) if end is not None else len(frames) - 1
                method = "tool_stream"
            else:
                a = b = events[-1]["end_step"] if events else 0
                method = "between_executions"
            if controller == "doro-bot":
                fb = feedback(c)
                times = [fb.get("started"), fb.get("finished")] if c["tool"] == "Execute" else [fb.get("t")] * 2
                if all(type(t) in (float, int) for t in times):
                    indices = [int(np.argmin(abs(clock - t))) for t in times]
                    if np.allclose(clock[indices], times, atol=1e-4, rtol=0):
                        a, b = indices
                        method = "simulation_clock" if c["tool"] == "Execute" else "observation_clock"
            events.append({"row": i, "start_step": a, "end_step": b, "timing": method})
        return clean(calls), events, {"controller": controller, "model": model, "version": version, "calls": count}


def load_frames(path, dtype, shape):
    require(path.stat().st_size == np.prod(shape) * np.dtype(dtype).itemsize, f"incomplete {path.name}")
    return np.memmap(path, dtype=dtype, mode="r", shape=shape)


def publish(root, out, raw, run, capture):
    """Validate a scored episode, then register it under the exclusive dataset lock."""
    ev = run["eval"]
    require(
        isinstance(ev["success"], bool)
        and run["status"] == ("passed" if ev["success"] else "incomplete")
        and ev["official_comparable"] is True
        and ev["steps"] > 0,
        "invalid official result",
    )
    frames = dataset.rows(raw / "steps.jsonl")
    commands = dataset.rows(raw / "commands.jsonl")
    require(
        [f["step"] for f in frames] == list(range(ev["steps"] + 1)) and frames[0]["action"] is None,
        "incomplete control trajectory",
    )
    require(commands, "missing control commands")
    require(ev["success_step"] == (ev["steps"] if ev["success"] else None), "success step differs from the verdict")
    sensors = dataset.read(raw / "sensors.json")
    calls, events, agent = capture.decisions(frames, ev["lang"])
    name = run["benchmark"]
    params = run["params"]
    task = ev["task"]
    if name == "libero":
        require(params["suite"] == ev["suite"], "wrong LIBERO suite")
    else:
        require(params["task"] == task and params["split"] == ev["split"], "wrong RoboCasa scene")
    ep = dict(
        benchmark=name,
        split=run["split"],
        index=run["index"],
        params=params,
        task=task,
        instruction=ev["lang"],
        success=ev["success"],
        steps=ev["steps"],
        seed=int(params.get("seed", params.get("init"))),
        **agent,
    )
    uid = uuid.uuid4().hex[:16]
    meta = dataset.build_metadata(
        ep,
        ev,
        ev["lang"],
        out.parent.name,
        out.name,
        uid,
        0,
        dataset.save_minute(),
        dataset.read(raw / "calibration.json"),
        sensors,
    )
    meta.update(controller=agent["controller"], capture="live", manifest_sha256=run["manifestSha256"])
    camera = sensors["cameras"][0]["intrinsics"]
    dims = (len(frames), len(meta["cameras"]), camera["height"], camera["width"])
    depth = load_frames(raw / "depth.bin", np.uint16, dims)
    rgb = load_frames(raw / "rgb.bin", np.uint8, (*dims, 3))
    arrays = dataset.add_state(
        {
            "action": np.array([s["action"] for s in frames[1:]], dtype=float),
            "time_s": np.array([s["time"] for s in frames]),
            "tcp_xyz_wxyz": np.array([s["tcp"]["p"] + s["tcp"]["q"] for s in frames]),
            "success": np.array([s["success"] for s in frames]),
            "depth_mm": depth,
        },
        out,
        frames,
        commands,
    )
    tree = None
    if ep["success"] and agent["controller"] == "doro-bot" and any(c["tool"] == "Execute" for c in calls):
        try:
            tree = annotate(uid, ep, frames, commands, calls)
        except ValueError:
            # An unmatched recipe or non-lockstep clock cannot certify the specific task labels.
            tree = None
    if tree is None:
        tree = observed(uid, ep, frames, commands, calls, events)
    meta["annotation_method"] = tree.get("method", "reviewed_recipe")
    root.mkdir(parents=True, exist_ok=True, mode=0o700)
    with tempfile.TemporaryDirectory(prefix=".stage-", dir=root) as temp:
        stage = Path(temp)
        dataset.write(stage / "annotations.json", dataset.emit(tree))
        dataset.write(stage / "tool_calls.jsonl", dataset.as_lines(calls))
        np.savez_compressed(stage / "trajectory.npz", **arrays)
        dataset.encode(rgb, meta, stage)
        with dataset.locked(root):
            records = dataset.scan(root)
            manifest = root / "manifest.jsonl"
            if manifest.exists() or records:
                require(
                    manifest.is_file()
                    and not manifest.is_symlink()
                    and dataset.rows(manifest) == dataset.index(root, records),
                    "dataset index mismatch, check with python -m steward.trajectory.dataset verify",
                )
            require(
                not any(dataset.key(m) == dataset.key(meta) or m["episode_id"] == uid for m in records),
                "episode already registered",
            )
            meta["ordinal"] = max((m["ordinal"] for m in records), default=0) + 1
            dataset.write(stage / "metadata.json", dataset.emit(meta))
            dataset.verify_episode(stage, meta)
            row = dataset.entry(meta)
            target = root / row["path"]
            require(
                not (root / row["dataset"]).is_symlink() and not target.parent.is_symlink(),
                "refusing symlinked dataset or task",
            )
            target.parent.mkdir(parents=True, exist_ok=True)
            require(not target.exists() and not target.is_symlink(), "episode directory already exists")
            updated = dataset.as_lines(dataset.index(root, [*records, meta]))
            stage.rename(target)
            try:
                dataset.write(manifest, updated)
            except OSError:
                target.rename(stage)
                raise
    return {
        "status": "saved",
        "path": str(target),
        "episode_id": uid,
        "ordinal": meta["ordinal"],
        "annotation_method": meta["annotation_method"],
    }
