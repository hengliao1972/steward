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

from . import LIBERO_FAMILY, dataset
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
    module = name.replace("-", "_") + "_port"
    if name == "steward":
        valid = script == "episode.py"
    else:
        valid = script == module + ".py" or (script == "planar_bridge.py" and args[i + 1 : i + 2] == [module])
    require(valid, f"--save-trajectory requires the standard {name} Python port")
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


def evaluation(run, frames):
    """Map native evaluator counters to the recorded control intervals."""
    ev, params, name = run["eval"], run["params"], run["benchmark"]
    n = len(frames) - 1
    count = ev.get("take_action_cnt") if name == "robotwin" else ev.get("steps")
    official = ev.get("scored") if name == "steward" else ev.get("official_comparable")
    require(
        isinstance(ev.get("success"), bool)
        and run["status"] == ("passed" if ev["success"] else "incomplete")
        and official is True
        and type(count) is int
        and count > 0
        and (name != "simplerenv" or ev.get("final") is True),
        "invalid official result",
    )
    require(
        n > 0
        and (name == "steward" or n == count)
        and [f["step"] for f in frames] == list(range(n + 1))
        and frames[0]["action"] is None,
        "incomplete control trajectory",
    )
    success_step = n if ev["success"] else None
    if name in ("steward", "simplerenv", "robotwin"):
        # SimplerEnv's intermediate success_now can change before its final verdict.
        for f in frames:
            f["success"] = f["step"] == success_step
    else:
        require(ev["success_step"] == success_step, "success step differs from the verdict")
    if name in LIBERO_FAMILY:
        require(params["suite"] == ev["suite"], "wrong LIBERO suite")
    elif name == "robocasa":
        require(params["task"] == ev["task"] and params["split"] == ev["split"], "wrong RoboCasa scene")
    elif name == "steward":
        require(run["scenario"] == "bench:" + ev["scenario"], "wrong Steward scenario")
    for k in ("task", "seed", "variant", "job", "track", "env", "key", "idx", "episode"):
        field = "episode_idx" if name == "molmospaces" and k == "episode" else k
        if k in params and field in ev:
            require(str(params[k]) == str(ev[field]), f"wrong {name} selector: {k}")
    times = np.diff([s["time"] for s in frames])
    require(np.all(np.isfinite(times) & (times > 0)), "invalid time axis")
    rate = ev.get("control_freq") or ev.get("control_hz") or round(1 / float(times.mean()), 6)
    return dict(
        ev,
        task=ev.get("task") or ev.get("env_name") or ev.get("scenario"),
        lang=ev.get("lang") or ev.get("instruction"),
        body=ev.get("body") or run["body"],
        steps=n,
        success_step=success_step,
        control_freq=rate,
        horizon_steps=ev.get("horizon_steps", ev.get("step_lim", ev.get("max_steps"))),
    )


def actions(frames, meta):
    vectors = [s["action"] for s in frames[1:]]
    if isinstance(vectors[0], dict):
        channels = {k: len(v) for k, v in vectors[0].items()}
        require(all({k: len(v) for k, v in row.items()} == channels for row in vectors), "action channels changed")
        meta["action_channels"] = channels
        vectors = [[x for k in channels for x in row[k]] for row in vectors]
    matrix = np.asarray(vectors, dtype=float)
    require(matrix.ndim == 2 and matrix.shape[1] > 0 and np.isfinite(matrix).all(), "invalid control actions")
    meta["action_dim"] = matrix.shape[1]
    return matrix


def pose(tcp):
    if "rotation" in tcp:
        from scipy.spatial.transform import Rotation

        q = np.roll(Rotation.from_matrix(tcp["rotation"]).as_quat(), 1).tolist()
    else:
        q = tcp["q"]
    return tcp["p"] + q


def camera_data(raw, meta, arrays):
    """Keep the shared depth tensor for uniform rigs and separate lossless arrays otherwise."""
    rgb, depth = {}, {}
    for i, camera in enumerate(meta["cameras"]):
        intr = meta["calibration"]["intrinsics"][camera]
        dims = (meta["frames"], intr["height"], intr["width"])
        rgb[camera] = load_frames(raw / f"rgb-{i}.bin", np.uint8, (*dims, 3))
        depth[camera] = load_frames(raw / f"depth-{i}.bin", np.uint16, dims)
    if len({d.shape for d in depth.values()}) == 1:
        arrays["depth_mm"] = np.stack(list(depth.values()), axis=1)
    else:
        meta["depth_keys"] = {cam: f"depth_mm_{i}" for i, cam in enumerate(depth)}
        arrays.update({meta["depth_keys"][cam]: view for cam, view in depth.items()})
    return rgb


def publish(root, out, raw, run, capture):
    """Validate a scored episode, then register it under the exclusive dataset lock."""
    frames = dataset.rows(raw / "steps.jsonl")
    ev = evaluation(run, frames)
    commands = dataset.rows(raw / "commands.jsonl")
    require(commands, "missing control commands")
    sensors = dataset.read(raw / "sensors.json")
    require(sensors["cameras"], "missing cameras")
    if run["mode"] == "serve":
        calls, events = [], []
        agent = {"controller": "port", "version": None, "model": None, "calls": 0}
    else:
        calls, events, agent = capture.decisions(frames, ev["lang"])
    name, params = run["benchmark"], run["params"]
    seed = params.get("seed", params.get("init", ev.get("seed")))
    ep = dict(
        benchmark=name,
        split=run["split"],
        index=run["index"],
        params=params,
        task=ev["task"],
        instruction=ev["lang"],
        success=ev["success"],
        steps=ev["steps"],
        seed=int(seed) if seed is not None else None,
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
    meta.update(
        controller=agent["controller"],
        capture="live",
        manifest_sha256=run["manifestSha256"],
        split_version=run["splitVersion"],
        scenario=run["scenario"],
        params=params,
    )
    if name in ("steward", "robotwin"):
        meta["timing"] = "variable"
        meta["action_source"] = "sampled_actuator_ctrl" if name == "steward" else "take_action"
        meta["evaluator_steps"] = run["eval"].get("steps", run["eval"].get("take_action_cnt"))
    arrays = dataset.add_state({}, out, frames, commands)
    if all(s.get("tcp") for s in frames):
        arrays["tcp_xyz_wxyz"] = np.array([pose(s["tcp"]) for s in frames])
    meta["state_columns"] = sorted(set(arrays) - {"state0", "joint_names", "command_step", "command_json"})
    meta["initial_state_source"] = "state0.npy" if "state0" in arrays else "joints[0]"
    arrays.update(
        action=actions(frames, meta),
        time_s=np.array([s["time"] for s in frames]),
        success=np.array([s["success"] for s in frames]),
    )
    rgb = camera_data(raw, meta, arrays)
    tree = None
    if (
        name in ("libero", "robocasa")
        and ep["success"]
        and agent["controller"] == "doro-bot"
        and any(c["tool"] == "Execute" for c in calls)
    ):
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
