"""Collect one agent run and publish the recorded actions, observations and native verdict."""

from __future__ import annotations

import json
import shutil
import tempfile
import uuid
from bisect import bisect_right
from pathlib import Path

import numpy as np

from . import LIBERO_FAMILY, browser, conversation, dataset
from .annotation import annotate, feedback, observed, require
from .conversation import clean
from .port import VIDEO_FPS


def check_dependencies():
    if not shutil.which("ffmpeg"):
        raise ValueError("--save-trajectory requires ffmpeg on PATH")


def instrument(command, env, name, directory, *, settle=False):
    """Wrap the catalog's own port. Settling also applies to v11 without recording."""
    args = command.copy()
    i = 2 if args[1:2] == ["-u"] else 1
    script = Path(args[i]).name if len(args) > i else ""
    module = name.replace("-", "_") + "_port"
    if name == "steward":
        valid = script == "episode.py"
    else:
        valid = script == module + ".py" or (script == "planar_bridge.py" and args[i + 1 : i + 2] == [module])
    feature = "fixture settling" if settle else "--save-trajectory"
    require(valid, f"{feature} requires the standard {name} Python port")
    args.insert(i, str(Path(__file__).with_name("port.py")))
    env = {k: v for k, v in env.items() if k not in ("STEWARD_CAPTURE_DIR", "STEWARD_ROBOCASA_SETTLE")}
    if directory is not None:
        env["STEWARD_CAPTURE_DIR"] = str(directory)
    if settle:
        require(name == "robocasa", "fixture settling requires the RoboCasa port")
        env["STEWARD_ROBOCASA_SETTLE"] = "1"
    return args, env


def rsi_calls(log, instruction):
    replies = {r["call"]: r for r in log if r["type"] == "feedback"}
    task = next((r for r in log if r["type"] == "task"), None)
    require(task is not None, "missing RSI task record")
    user_input = next((row["message"] for row in log if row["type"] == "input"), [])
    require(
        any(conversation.matches_instruction(instruction, part["text"]) for part in user_input if part["type"] == "text"),
        "RSI instruction differs from the evaluated task",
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
                    "feedback": conversation.tool_text(result.get("content", [])),
                }
            )
    return calls, task["version"], sum(r["type"] == "model_call" for r in log)


class Capture:
    """Per-turn event buffer. The CLI reads it only once the turn is idle."""

    def __init__(self, directory=None):
        self.directory = directory
        if directory is not None:
            directory.mkdir(mode=0o700)
        self.events = []
        self.chat = None
        self.rsi = None

    def save_observation(self, sample, frame, full):
        """Return an opaque exposure id to RSI. Only tool-linked captures are published."""
        from .observations import capture_frame
        return capture_frame(self.directory, sample, frame, full)

    def attach(self, chat):
        self.chat = chat
        chat.benchmark_tools = self.events
        chat.trajectory_directory = self.directory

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
        if controller == "rsi":
            agent = self.chat.agents["robot"]
            memory = agent.rsi_task.memory
            log = dataset.rows(memory)
            calls, version, count = rsi_calls(log, instruction)
            self.rsi = (memory.parent.parent, log)
            model = (agent.rsi_outcome or {}).get("model") or self.chat._rsi_default_model()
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
            if controller == "rsi" and "sim_time" not in frames[0]:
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


def settling_arrays(frames):
    """Keep one marker per exposure and one motion sample per post-verdict interval."""
    return {
        "settling": np.array(["settling_motion" in frame for frame in frames]),
        "settling_motion": np.asarray([f["settling_motion"] for f in frames if "settling_motion" in f]),
    }


def evaluation(run, frames, out=None):
    """Map native evaluator counters to the recorded control intervals."""
    ev, params, name = run["eval"], run["params"], run["benchmark"]
    n = len(frames) - 1
    count = ev.get("take_action_cnt") if name == "robotwin" else ev.get("steps")
    settling = name == "robocasa" and any(k in ev for k in dataset.SETTLING_FIELDS)
    official = ev.get("scored") if name == "steward" else ev.get("official_comparable")
    # The training port scores demonstration seeds separately from leaderboard episodes.
    demo_train = (
        name == "robotwin" and official is False and run.get("split") == "train"
        and run.get("splitVersion") == "v2" and run.get("mode") == "agent"
        and ev.get("benchmark") == "robotwin2" and ev.get("task_config") == "demo_clean"
        and ev.get("episode", {}).get("procedure") == "demonstration"
        and ev["episode"].get("seed") == ev.get("seed") and type(ev.get("seed")) is int
        and ev.get("task") == params["task"] and str(ev.get("key")) == str(params["key"])
        and ev.get("embodiment") == run["body"] == "robotwin-aloha-agilex"
        and type(count) is int and count <= ev["step_lim"] and frames
        and frames[-1]["success"] == ev["success"]
    )
    require(
        isinstance(ev.get("success"), bool)
        and "settling_error" not in ev
        and run["status"] == ("passed" if ev["success"] else "incomplete")
        and (official is True or demo_train)
        and type(count) is int
        and count > 0
        and (name != "simplerenv" or ev.get("final") is True),
        "invalid official result",
    )
    require(
        n > 0
        and (name == "steward" or n == (ev.get("recorded_steps") if settling else count))
        and [f["step"] for f in frames] == list(range(n + 1))
        and frames[0]["action"] is None,
        "incomplete control trajectory",
    )
    success_step = (count if settling else n) if ev["success"] else None
    if settling:
        dataset.verify_settling(name, ev, n, count, {
            "action": np.asarray([f["action"] for f in frames[1:]]),
            "success": np.asarray([f["success"] for f in frames]),
            **settling_arrays(frames),
        })
    elif any("settling_motion" in f for f in frames):
        raise ValueError("missing native verdict for fixture settling")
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
    if not np.all(np.isfinite(times) & (times > 0)):
        reset = _clock_reset(out, run, frames) if out is not None else None
        require(reset is not None, "invalid time axis")
        ev = dict(ev, simulator_instability=reset)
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
    stamps = arrays["time_s"]
    timeline = raw / "video.jsonl"
    if timeline.exists():
        samples = dataset.rows(timeline)
        require(samples, "empty video clock")
        if stamps[-1] - samples[-1] > 1e-8:
            samples.append(stamps[-1])
        arrays["video_time_s"] = np.asarray(samples)
        meta.update(video_frames=len(samples), video_fps=VIDEO_FPS)
        dataset.verify_video_clock(meta, arrays)
    else:
        require(np.all(np.diff(stamps) <= 0.1 + 1e-8),
                "camera rate below 10 Hz, implement subscribe_video_steps in the benchmark port")
    rgb, depth = {}, {}
    for i, camera in enumerate(meta["cameras"]):
        intr = meta["calibration"]["intrinsics"][camera]
        dims = (meta["frames"], intr["height"], intr["width"])
        shape = (meta.get("video_frames", meta["frames"]), *dims[1:], 3)
        rgb[camera] = load_frames(raw / f"rgb-{i}.bin", np.uint8, shape)
        depth[camera] = load_frames(raw / f"depth-{i}.bin", np.uint16, dims)
    if len({d.shape for d in depth.values()}) == 1:
        arrays["depth_mm"] = np.stack(list(depth.values()), axis=1)
    else:
        meta["depth_keys"] = {cam: f"depth_mm_{i}" for i, cam in enumerate(depth)}
        arrays.update({meta["depth_keys"][cam]: view for cam, view in depth.items()})
    return rgb


def _clock_reset(out, run, frames):
    """Keep the original MuJoCo clock when a native instability restarts it during a dated LIBERO run."""
    if run["benchmark"] != "libero" or not run.get("collectionDate"):
        return None
    resets = [f["step"] for prev, f in zip(frames, frames[1:]) if f["time"] <= prev["time"]]
    if not resets:
        return None
    warning = next((line for line in (out / "run.log").read_text().splitlines()
                    if line.startswith("WARNING:") and "simulation is unstable" in line), None)
    if not warning:
        return None
    for f in frames:
        f["sim_time"] = f["time"]
        f["time"] = f["step"] / run["eval"]["control_freq"]
    return {"warning": warning, "reset_steps": resets}


def publish(root, out, raw, run, capture):
    """Stage the scored episode, then register it without rescanning previously saved episodes."""
    frames = dataset.rows(raw / "steps.jsonl")
    ev = evaluation(run, frames, out)
    commands = dataset.rows(raw / "commands.jsonl")
    require(commands, "missing control commands")
    if "settling_steps" in ev:
        require(all(c["step"] < ev["success_step"] for c in commands), "commands after RoboCasa success")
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
        split_version=run["splitVersion"],
        scenario=run["scenario"],
        params=params,
    )
    if "collectionDate" in run:
        meta["collection_date"] = run["collectionDate"]
    if name in ("steward", "robotwin"):
        meta["timing"] = "variable"
        meta["action_source"] = "sampled_actuator_ctrl" if name == "steward" else "take_action"
        meta["evaluator_steps"] = run["eval"].get("steps", run["eval"].get("take_action_cnt"))
    if name == "robotwin":
        meta.update({k: ev[k] for k in ("official_comparable", "episode", "renderer", "task_config") if k in ev})
    arrays = dataset.add_state({}, out, frames, commands)
    if "sim_time" in frames[0]:
        meta.update(training_eligible=False, simulator_instability=ev["simulator_instability"], time_source="control_step")
        arrays["sim_time_s"] = np.array([s["sim_time"] for s in frames])
    if all(s.get("tcp") for s in frames):
        arrays["tcp_xyz_wxyz"] = np.array([pose(s["tcp"]) for s in frames])
    meta["state_columns"] = sorted(set(arrays) - {"state0", "joint_names", "command_step", "command_json"})
    if "settling_steps" in meta:
        arrays.update(settling_arrays(frames))
        meta["state_columns"].append("settling")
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
        and agent["controller"] == "rsi"
        and agent["version"] != "v10"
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
        sample = conversation.build(*capture.rsi, meta) if agent["controller"] == "rsi" else None
        np.savez_compressed(stage / "trajectory.npz", **arrays)
        if sample and capture.directory is not None:
            from .observation_dataset import publish_observations
            publish_observations(capture.directory, stage, meta, calls, tree["tool_events"], capture.rsi[1], sample)
        dataset.encode(rgb, meta, stage)
        with dataset.locked(root):
            manifest = root / "manifest.jsonl"
            require(not manifest.is_symlink(), "refusing symlinked dataset index")
            records = dataset.rows(manifest) if manifest.exists() else []
            meta["ordinal"] = records[-1]["ordinal"] + 1 if records else 1
            row = dataset.entry(meta)
            same_dataset = sum(r["dataset"] == row["dataset"] for r in records)
            row["shard"] = f"{row['dataset']}-{same_dataset // dataset.SHARD_SIZE:05d}"
            require(
                not any(r["episode_id"] == uid or (
                    r["batch"] == row["batch"] and r["source_run"] == row["source_run"]
                    and (r["dataset"] == row["dataset"] if "collection_date" in meta
                         else r["dataset"].endswith("_" + meta["split"]))
                ) for r in records),
                "episode already registered",
            )
            dataset.write(stage / "metadata.json", dataset.emit(meta))
            target = root / row["path"]
            require(
                not (root / row["dataset"]).is_symlink() and not target.parent.is_symlink(),
                "refusing symlinked dataset or task",
            )
            target.parent.mkdir(parents=True, exist_ok=True)
            require(not target.exists() and not target.is_symlink(), "episode directory already exists")
            updated = dataset.as_lines([*records, row])
            with dataset.publish_conversation(stage, target.parent.parent, meta, calls, sample):
                stage.rename(target)
                try:
                    dataset.write(manifest, updated)
                except OSError:
                    target.rename(stage)
                    raise
    browser.after_save(root, row, run)
    return {
        "status": "saved",
        "path": str(target),
        "episode_id": uid,
        "ordinal": meta["ordinal"],
        "annotation_method": meta["annotation_method"],
    }
