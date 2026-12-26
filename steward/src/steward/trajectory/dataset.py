"""Incremental, local-only import and validation of Steward daily trajectory bundles."""

import argparse
import fcntl
import hashlib
import json
import os
import re
import subprocess
import tempfile
import uuid
from collections import Counter
from contextlib import contextmanager, nullcontext
from datetime import datetime, timedelta, timezone
from fractions import Fraction
from pathlib import Path

import numpy as np

from . import LIBERO_FAMILY, conversation, deepseek, default_root
from .annotation import align_tools, annotate, observed, require
from .robocasa_settling import MAX_SECONDS, STABLE_FRAMES, stable

ROOT = default_root()
VERSION = "steward.trajectory/3"
SAVE_ZONE = timezone(timedelta(hours=8))
GROUP_SALT = "steward.trajectory/1"
SHARD_SIZE = 100
SOURCES = [
    "case.json",
    "episode.json",
    "eval.json",
    "calibration.json",
    "sensors.json",
    "state0.npy",
    "steps.jsonl",
    "commands.jsonl",
    "decisions.jsonl",
    "replay.npz",
]
SPLITS = ("train", "validation", "test")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def rows(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def emit(data, pretty=True):
    return json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2 if pretty else None) + "\n"


def as_lines(records):
    return "".join(emit(r, False) for r in records)


def write(path, text):
    fd, tmp = tempfile.mkstemp(prefix=".tmp-", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(text)
        os.replace(tmp, path)
    finally:
        Path(tmp).unlink(missing_ok=True)


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def safe(value):
    require(
        isinstance(value, str) and re.fullmatch("[a-zA-Z0-9][a-zA-Z0-9_-]{0,200}", value),
        f"Invalid name for directory or file: {value!r}",
    )
    return value


@contextmanager
def locked(root):
    root.mkdir(parents=True, exist_ok=True)
    fd = os.open(root, os.O_RDONLY | os.O_DIRECTORY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        yield
    finally:
        os.close(fd)


def source(src, split, only):
    archive = read(src / "manifest.json")
    expected = {item["path"]: item["sha256"] for item in archive["files"]}
    dirs = sorted(d for d in (src / "trajectories" / split).iterdir() if d.is_dir() and (not only or d.name in only))
    require(dirs and (not only or set(only) == {d.name for d in dirs}), "no matching source runs")
    for d in dirs:
        for name in SOURCES:
            p = d / name
            require(
                p.resolve().is_relative_to(src) and p.is_file() and expected.get(str(p.relative_to(src))) == sha(p),
                f"missing or changed source {p}",
            )
        ep = read(d / "episode.json")
        require(ep["split"] == split, "bad split")
        safe(ep["benchmark"])
        yield d, ep, archive["folder"]


def metadata(d, ep, batch, uid, ordinal, saved_at):
    ev, case = read(d / "eval.json"), read(d / "case.json")
    require(
        ep["task"] == ev["task"] == case["taskName"]
        and ev["success"] == ep["success"]
        and ev["success_step"] == ep["successStep"]
        and ev["steps"] == ep["steps"]
        and case["params"] == ep["params"]
        and case["split"] == ep["split"]
        and ev["lang"] == ep["instruction"]
        and ev["official_comparable"],
        "inconsistent episode metadata",
    )
    return build_metadata(
        ep,
        ev,
        case["description"],
        batch,
        d.name,
        uid,
        ordinal,
        saved_at,
        read(d / "calibration.json"),
        read(d / "sensors.json"),
    )


def build_metadata(ep, ev, description, batch, run, uid, ordinal, saved_at, cal, sensors):
    """Use evaluator task identity and preserve native scene parameters."""
    intrinsics = {c["id"]: c["intrinsics"] for c in sensors["cameras"]}
    require(
        intrinsics
        and len(intrinsics) == len(sensors["cameras"])
        and set(cal["views"]) == set(intrinsics)
        and cal["reference_camera"] in intrinsics,
        "missing camera calibration",
    )
    cameras = list(map(safe, intrinsics))
    m = {
        k: ep[k]
        for k in (
            "benchmark",
            "split",
            "index",
            "task",
            "instruction",
            "model",
            "version",
            "calls",
            "success",
            "steps",
            "seed",
        )
    }
    m.update(
        episode_id=uid,
        ordinal=ordinal,
        saved_at=saved_at,
        batch=batch,
        source_run=run,
        description=description,
        task_id=ev.get("task_id", ep["task"]),
        robot=ev["body"],
        success_step=ev["success_step"],
        horizon_steps=ev["horizon_steps"],
        control_freq=ev["control_freq"],
        frames=ev["steps"] + 1,
        cameras=cameras,
        calibration={
            "reference": cal["reference_camera"],
            "axes": cal["camera_axes"],
            "intrinsics": intrinsics,
            "initial_camera_to_reference": {c: cal["views"][c]["camera_to_reference"] for c in cameras},
        },
    )
    if ep["benchmark"] in LIBERO_FAMILY:
        require(
            int(ep["params"]["task-id"]) == ev["task_id"] and ev["init"] == int(ep["params"]["init"]),
            "LIBERO identity mismatch",
        )
        m.update(suite=ev["suite"], init=ev["init"])
    elif ep["benchmark"] == "robocasa":
        require(int(ep["params"]["seed"]) == ev["seed"] == ep["seed"], "RoboCasa seed mismatch")
        m.update(native_split=ev["split"], layout_id=ev["layout_id"], style_id=ev["style_id"])
        if "settling_steps" in ev:
            m.update(evaluator_steps=ev["success_step"], **{k: ev[k] for k in SETTLING_FIELDS})
    else:
        m["params"] = ep["params"]
    return m


def arrays(d, raw, commands, cameras):
    """Store each numeric channel once. The only RGB channel is the per-view video."""
    with np.load(d / "replay.npz", allow_pickle=False) as z:
        require(list(z["camera"]) == cameras, "camera order mismatch")
        a = {k: z[k] for k in ("action", "time_s", "tcp_xyz_wxyz", "success", "depth_mm")}
    require(
        [s["step"] for s in raw] == list(range(len(raw))) and raw[0]["action"] is None, "invalid control step numbers"
    )
    for k, values in [
        ("action", [s["action"] for s in raw[1:]]),
        ("time_s", [s["time"] for s in raw]),
        ("tcp_xyz_wxyz", [s["tcp"]["p"] + s["tcp"]["q"] for s in raw]),
        ("success", [s["success"] for s in raw]),
    ]:
        require(np.array_equal(a[k], values), f"raw and replay differ for {k}")
    return add_state(a, d, raw, commands)


def add_state(a, d, raw, commands):
    """Keep the same control columns for live episodes and replay archives."""
    names = list(raw[0]["joints"])
    require(all(set(r["joints"]) == set(names) for r in raw), "inconsistent joint schema")
    if (d / "state0.npy").is_file():
        a["state0"] = np.load(d / "state0.npy", allow_pickle=False)
    grips = [r["gripper"] for r in raw]
    a.update(
        joint_names=np.asarray(names),
        joints=np.array([[r["joints"][k] for k in names] for r in raw]),
        command_step=np.array([r["step"] for r in commands], dtype=np.int64),
        command_json=np.array([json.dumps(r["command"], separators=(",", ":")) for r in commands]),
    )
    if any(grips):
        a["gripper_state"] = np.array([g.get("state") or "" for g in grips])
    for key, column in (("holding", "holding"), ("fingerQpos", "finger_qpos"), ("openingM", "opening_m")):
        if all(g.get(key) is not None for g in grips):
            a[column] = np.array([g[key] for g in grips])
    for key in ("grippers", "endpose"):
        if any(r.get(key) for r in raw):
            a[key + "_json"] = np.array([json.dumps(r.get(key), separators=(",", ":")) for r in raw])
    return a


def video_rate(m):
    return Fraction(m.get("video_fps", m["control_freq"])).limit_denominator(1000)


def verify_video_clock(m, arrays):
    """Check the shared camera clock independently of actions and depth."""
    if not any(k in m for k in ("video_fps", "video_frames")) and "video_time_s" not in arrays:
        return
    require("video_time_s" in arrays and "video_fps" in m and "video_frames" in m, "incomplete video clock")
    stamps = arrays["video_time_s"]
    fps = m["video_fps"]
    require(type(fps) in (float, int) and np.isfinite(fps) and fps > 0
            and stamps.shape == (m["video_frames"],) and len(stamps) >= 2
            and np.all(np.isfinite(stamps)) and np.all(np.diff(stamps) > 0)
            and np.allclose(stamps[[0, -1]], arrays["time_s"][[0, -1]], rtol=0, atol=1e-8),
            "invalid video time axis")
    # The final control endpoint may fall before the next scheduled exposure.
    offsets = (stamps - stamps[0]) * fps - np.arange(len(stamps))
    require(np.all(offsets[:-1] >= -1e-6) and np.all(offsets < 1) and offsets[-1] > -1,
            "missed video exposure")


def encode(rgb, m, out):
    """Preserve each camera's own resolution and frame order."""
    for i, cam in enumerate(m["cameras"]):
        video = rgb[cam] if isinstance(rgb, dict) else rgb[:, i]
        n, h, w, k = video.shape
        require((n, k) == (m.get("video_frames", m["frames"]), 3) and video.dtype == np.uint8, "invalid video input")
        subprocess.run(
            [
                "ffmpeg",
                "-nostdin",
                "-v",
                "error",
                "-filter_threads",
                "1",
                "-f",
                "rawvideo",
                "-pix_fmt",
                "rgb24",
                "-s",
                f"{w}x{h}",
                "-framerate",
                str(video_rate(m)),
                "-i",
                "pipe:0",
                # ffmpeg can round an inferred rate even when the input rate is exact.
                "-r",
                str(video_rate(m)),
                "-an",
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p" if h % 2 == w % 2 == 0 else "yuv444p",
                "-threads",
                "2",
                "-g",
                str(max(1, round(video_rate(m)))),
                "-preset",
                "veryfast",
                "-movflags",
                "+faststart",
                "-crf",
                "12",
                str(out / (cam + ".mp4")),
            ],
            input=memoryview(video).cast("B") if video.flags.c_contiguous else video.tobytes(),
            check=True,
        )


def _archive_calls(d):
    calls = rows(d / "decisions.jsonl")
    for call in calls:
        if isinstance(call.get("feedback"), str):
            call["feedback"] = conversation.clean_feedback(call["feedback"])
    return calls


def from_source(d, m, calls):
    raw = rows(d / "steps.jsonl")
    commands = rows(d / "commands.jsonl")
    ep = read(d / "episode.json")
    if m["benchmark"] in ("libero", "robocasa"):
        tree = annotate(m["episode_id"], ep, raw, commands, calls)
    else:
        events, _ = align_tools(calls, raw)
        tree = observed(m["episode_id"], ep, raw, commands, calls, events)
    return arrays(d, raw, commands, m["cameras"]), tree


def save_minute():
    """Record the local minute once, on first import."""
    return datetime.now(SAVE_ZONE).isoformat(timespec="minutes")


def entry(m):
    """Derive the entire relative path from persistent fields, even on reindex."""
    require(m["split"] in SPLITS, "invalid dataset")
    ds = safe(m["benchmark"]) + "_" + m["split"]
    saved = datetime.fromisoformat(m["saved_at"])
    require(
        saved.tzinfo == SAVE_ZONE and saved.isoformat(timespec="minutes") == m["saved_at"],
        "saved_at must be a minute in UTC+08:00",
    )
    uid = m["episode_id"]
    require(re.fullmatch("[0-9a-f]{16}", uid), "invalid episode_id")
    task = m["task"]
    require(isinstance(task, str) and task, "missing task")
    if not re.fullmatch("[a-zA-Z0-9][a-zA-Z0-9_-]{0,200}", task):
        prefix = re.sub("[^a-zA-Z0-9_-]+", "-", task).strip("-_")[:160] or "task"
        task = prefix + "-" + fingerprint(task)[:12]
    leaf = f"{saved:%Y%m%d-%H%M}_{uid}"
    if "collection_date" in m:
        date = datetime.strptime(m["collection_date"], "%Y-%m-%d")
        require(re.fullmatch(r"v[0-9]+", m["version"]), "expected an RSI version for dated collections")
        split = "val" if m["split"] == "validation" else m["split"]
        family = "rsi" if m.get("controller") == "rsi" else "doro"
        ds = f"{date:%m_%d}_{family}{m['version'].upper()}_{safe(m['benchmark'])}_{split}"
        leaf = uid
    path = f"{ds}/{safe(task)}/{leaf}"
    return dict(
        path=path,
        dataset=ds,
        **{
            k: m[k]
            for k in (
                "episode_id",
                "ordinal",
                "saved_at",
                "task",
                "task_id",
                "seed",
                "steps",
                "success",
                "batch",
                "source_run",
            )
        },
    )


def scan(root):
    metas = []
    for ds in root.iterdir():
        if not ds.is_dir() or ds.name.startswith("."):
            continue
        require(ds.name.rsplit("_", 1)[-1] in (*SPLITS, "val") and not ds.is_symlink(), f"unexpected folder {ds}")
        for task in ds.iterdir():
            if task.name.startswith("."):
                continue
            if task.name == "tools.json":
                require(task.is_file() and not task.is_symlink(), f"invalid shared tools file {task}")
                continue
            require(task.is_dir() and not task.is_symlink(), f"unexpected task path {task}")
            for d in task.iterdir():
                if d.name.startswith("."):
                    continue
                require(d.is_dir() and not d.is_symlink(), f"expected an episode directory at {d}")
                m = read(d / "metadata.json")
                require(root / entry(m)["path"] == d, f"unexpected directory name {d}")
                metas.append(m)
    for k in ["ordinal", "episode_id"]:
        require(len({r[k] for r in metas}) == len(metas), "duplicate " + k)
    require(len({key(r) for r in metas}) == len(metas), "duplicate source")
    return sorted(metas, key=lambda x: x["ordinal"])


def key(m):
    """Scope dated runs to a collection while preserving historical archive keys."""
    scope = entry(m)["dataset"] if "collection_date" in m else m["split"]
    return m["batch"], scope, m["source_run"]


def index(root, records):
    counts = Counter()
    result = []
    for m in records:
        row = entry(m)
        ds = row["dataset"]
        row["shard"] = f"{ds}-{counts[ds] // SHARD_SIZE:05d}"
        counts[ds] += 1
        result.append(row)
    return result


SETTLING_FIELDS = ("settling_steps", "settling_complete", "recorded_steps")


def verify_settling(benchmark, ev, n, count, arrays):
    """Verify neutral controls, motion bounds and the first stable interval after official success."""
    size = ev.get("settling_steps")
    freq = ev.get("control_freq")
    require(
        benchmark == "robocasa" and ev.get("success") is True
        and "settling_error" not in ev and type(ev.get("success_step")) is int
        and type(count) is int and 0 < count == ev["success_step"] <= ev["horizon_steps"]
        and type(freq) in (int, float) and np.isfinite(freq) and freq > 0
        and type(size) is int and STABLE_FRAMES <= size <= np.ceil(MAX_SECONDS * freq)
        and type(ev.get("recorded_steps")) is int and n == ev["recorded_steps"] == count + size
        and type(ev.get("settling_complete")) is bool,
        "invalid RoboCasa settling counters",
    )
    for key in ("settling", "success"):
        require(key in arrays and arrays[key].dtype == np.bool_, f"missing or invalid settling column {key}")
    require(np.array_equal(arrays["settling"], np.arange(n + 1) > count)
            and np.array_equal(arrays["success"], np.arange(n + 1) >= count),
            "invalid settling or success flags")
    require("settling_motion" in arrays, "missing settling measurements")
    tail = arrays["settling_motion"]
    require(tail.shape == (size, 2) and tail.dtype.kind == "f" and np.isfinite(tail).all()
            and np.all(tail >= 0) and np.all(tail[:, 1] <= np.pi), "invalid RoboCasa body motion")
    first_stable = next((i for i in range(STABLE_FRAMES, size + 1) if stable(tail[:i], freq)), None)
    require((ev["settling_complete"] and first_stable == size)
            or (not ev["settling_complete"] and first_stable is None and size == np.ceil(MAX_SECONDS * freq)),
            "RoboCasa settling does not match measured motion")
    action = arrays["action"]
    require(action.shape == (n, 12) and action[count - 1, 6] in (-1, 0, 1)
            and np.all(action[count:, :6] == 0) and np.all(action[count:, 7:11] == 0)
            and np.all(action[count:, 11] == -1) and np.all(action[count:, 6] == action[count - 1, 6]),
            "unexpected robot motion during fixture settling")


def verify_episode(d, m, video=True):
    cameras = m["cameras"]
    expected = {"metadata.json", "annotations.json", "tool_calls.jsonl", "trajectory.npz"}
    if (d / "conversation.json").exists():
        expected.add("conversation.json")
    if "observations" in m:
        expected.add("observations")
    expected.update(safe(c) + ".mp4" for c in cameras)
    require(
        {p.name for p in d.iterdir()} == expected and all(
            not p.is_symlink() and (p.is_dir() if p.name == "observations" else p.is_file()) for p in d.iterdir()
        ),
        f"unexpected or missing files {d}",
    )
    n = m["steps"]
    require(m["frames"] == n + 1 and len(set(cameras)) == len(cameras), "invalid sizes")
    settling = any(key in m for key in SETTLING_FIELDS)
    if not settling:
        require(m["success_step"] == (n if m["success"] else None), "success step differs from the verdict")
    with np.load(d / "trajectory.npz", allow_pickle=False) as z:
        action = z["action"]
        width = m.get("action_dim")
        if m["benchmark"] in LIBERO_FAMILY:
            require(width in (None, 7), "action size")
            width = 7
        elif m["benchmark"] == "robocasa" and width is None:
            width = 12
        require(
            action.ndim == 2
            and action.shape[0] == n
            and action.shape[1] > 0
            and width in (None, action.shape[1])
            and np.isfinite(action).all(),
            "action size",
        )
        if "action_channels" in m:
            require(sum(m["action_channels"].values()) == width, "action channels")
        if m.get("initial_state_source") == "state0.npy":
            require("state0" in z, "missing initial state")
        require(z["joints"].shape == (n + 1, len(z["joint_names"])), "invalid trajectory size")
        if "tcp_xyz_wxyz" in z or "state_columns" not in m:
            require(z["tcp_xyz_wxyz"].shape == (n + 1, 7), "invalid TCP size")
        for k in m.get("state_columns", ["holding", "gripper_state", "finger_qpos"]) + ["time_s", "success"]:
            require(k in z and len(z[k]) == n + 1, "incomplete " + k)
        verify_video_clock(m, z)
        times = np.diff(z["time_s"])
        require(np.all(np.isfinite(times) & (times > 0)) and m["control_freq"] > 0, "invalid time axis")
        if m.get("timing") != "variable":
            require(np.allclose(times, 1 / m["control_freq"]), "invalid time axis")
        if settling:
            verify_settling(m["benchmark"], m, n, m.get("evaluator_steps"), z)
        else:
            require("settling" not in z and "settling_motion" not in z and np.flatnonzero(z["success"]).tolist() == ([n] if m["success"] else []),
                    "invalid success flags")
        sizes = {}
        if "depth_keys" not in m:
            depth = z["depth_mm"]
            require(
                depth.ndim == 4 and depth.shape[:2] == (n + 1, len(cameras)) and depth.dtype == np.uint16,
                "invalid depth frames",
            )
        for i, cam in enumerate(cameras):
            view = z[m["depth_keys"][cam]] if "depth_keys" in m else depth[:, i]
            intr = m["calibration"]["intrinsics"][cam]
            sizes[cam] = (intr["height"], intr["width"])
            require(view.shape == (n + 1, *sizes[cam]) and view.dtype == np.uint16, "invalid camera depth")
        command_steps = z["command_step"]
        if settling:
            require(np.all(command_steps < m["evaluator_steps"]), "commands after RoboCasa success")
        require(
            len(command_steps) == len(z["command_json"])
            and np.all(np.diff(command_steps) >= 0)
            and (not len(command_steps) or command_steps[-1] <= n),
            "invalid commands",
        )
    t = read(d / "annotations.json")
    require(t["episode_id"] == m["episode_id"], "wrong annotation")
    nodes = {x["id"]: x for x in t["segments"]}
    levels = ["task", "subtask", "skill", "primitive"]
    covered = []
    for level in levels:
        cursor = 0
        for s in t["segments"]:
            if s["level"] != level:
                continue
            a, b = s["start_step"], s["end_step"]
            require(a == cursor and a < b <= n, "overlap or gap in " + level)
            cursor = b
            if level == "task":
                require(s["id"] == t["root"] and s["success"] == m["success"] and b == n, "invalid root")
            else:
                parent = nodes[s["parent_id"]]
                require(
                    parent["level"] == levels[levels.index(level) - 1]
                    and parent["start_step"] <= a
                    and b <= parent["end_step"]
                    and s["id"] in parent["children"],
                    "invalid parent",
                )
            if level == "primitive":
                for row in s["command_rows"]:
                    require(a <= command_steps[row] < b, "invalid command index")
                    covered.append(row)
        require(cursor == n, "incomplete " + level)
    require(covered + t["terminal_command_rows"] == list(range(len(command_steps))), "command alignment")
    calls = rows(d / "tool_calls.jsonl")
    if "conversation.json" in expected:
        load_conversation(d, m, calls)
    require(len(t["tool_events"]) == len(calls), "wrong number of calls")
    for i, event in enumerate(t["tool_events"]):
        require(event["row"] == i and 0 <= event["start_step"] <= event["end_step"] <= n, "invalid tool event")
    if "observations" in m:
        from .observation_dataset import verify_observations
        verify_observations(d, m, calls, t["tool_events"])
    by_call = {r["call"]: (r, t["tool_events"][i]) for i, r in enumerate(calls)}
    for s in nodes.values():
        if s["level"] == "subtask":
            if t.get("method") == "observed_commands":
                for row in s["tool_rows"]:
                    require(0 <= row < len(calls), "invalid tool row")
                    timing = t["tool_events"][row]
                    require(
                        timing["start_step"] <= s["start_step"] < s["end_step"] <= timing["end_step"],
                        "tool timing differs from the subtask",
                    )
                continue
            plan, _ = by_call[s["plan_call"]]
            call, event = by_call[s["execute_call"]]
            require(
                plan["tool"] == "Plan"
                and call["tool"] == "Execute"
                and event["start_step"] == s["start_step"]
                and event["end_step"] == s["end_step"],
                "bad tool link",
            )
    if video:
        for c in cameras:
            v = json.loads(
                subprocess.check_output(
                    [
                        "ffprobe",
                        "-v",
                        "error",
                        "-threads",
                        "1",
                        "-count_frames",
                        "-select_streams",
                        "v:0",
                        "-show_entries",
                        "stream=nb_read_frames,width,height,r_frame_rate",
                        "-of",
                        "json",
                        str(d / (c + ".mp4")),
                    ]
                )
            )["streams"][0]
            require(
                int(v["nb_read_frames"]) == m.get("video_frames", n + 1)
                and Fraction(v["r_frame_rate"]) == video_rate(m)
                and (v["height"], v["width"]) == sizes[c],
                f"unsynced camera {c}",
            )


def _episode_messages(folder, meta, messages):
    """Attach recorded camera paths for dated collections and RoboTwin training."""
    training = meta.get("benchmark") == "robotwin" and meta.get("split") == "train"
    if "observations" not in meta or not (training or "collection_date" in meta):
        return messages
    root = folder / "observations"
    return conversation.with_camera_images(messages, rows(root / "index.jsonl"), rows(root / "requests.jsonl"))


def _native_images(folder, meta, sample):
    if "observations" not in meta:
        require(all(t["images"] is None for t in sample["targets"]), "unexpected DeepSeek image input")
        return sample
    obs = folder / "observations"
    return deepseek.with_observations(sample, rows(obs / "index.jsonl"), rows(obs / "requests.jsonl"))


def load_conversation(folder, m, calls):
    """Join a model dialogue to its recorded request context for SFT or the viewer."""
    path = folder / "conversation.json"
    tools = folder.parent.parent / "tools.json"
    require(path.is_file() and not path.is_symlink(), f"invalid conversation at {path}")
    text = path.read_text(encoding="utf-8")
    sample = json.loads(text)
    if isinstance(sample, dict) and set(sample) == {"messages", "tools"}:
        frames, attempts = [], []
        if "observations" in m:
            obs = folder / "observations"
            frames, attempts = rows(obs / "index.jsonl"), rows(obs / "requests.jsonl")
        sample = deepseek.restore(text, sample, m, calls, frames, attempts)
        conversation.verify(sample, m, calls)
        return sample
    if isinstance(sample, dict) and sample.get("format") == deepseek.FORMAT:
        conversation.verify(sample, m, calls)
        require(sample == _native_images(folder, m, sample), "DeepSeek image references differ from observations")
        return sample
    require(tools.is_file() and not tools.is_symlink(), f"missing or invalid shared tools at {tools}")
    require(isinstance(sample, dict) and set(sample) == {"messages"}, f"expected only messages at {path}")
    sample["tools"] = read(tools)
    conversation.verify(sample, m, calls)
    messages = sample["messages"]
    if any("images" in msg for msg in messages):
        expected = _episode_messages(folder, m, conversation.text_messages(messages))
        require(messages == expected, f"conversation image references differ from observations at {path}")
    return sample


@contextmanager
def publish_conversation(out, split_dir, m, calls, sample):
    """Publish only model-facing messages and tools for DeepSeek. Preserve legacy catalogs."""
    if sample is None:
        yield False
        return
    conversation.verify(sample, m, calls)
    tools = split_dir / "tools.json"
    new_tools = False
    if sample.get("format") == deepseek.FORMAT:
        payload = _native_images(out, m, sample)
        content = deepseek.dump_training(payload)
    else:
        payload = {"messages": _episode_messages(out, m, sample["messages"])}
        content = emit(payload)
        require(not tools.is_symlink(), f"refusing symlinked tools at {tools}")
        new_tools = not tools.exists()
        if not new_tools:
            require(read(tools) == sample["tools"], f"tool definitions differ from {tools}, use a separate dataset root")
    path = out / "conversation.json"
    added = not path.exists()
    if not added:
        require(read(path) == json.loads(content), f"conversation changed at {path}")
    if new_tools:
        write(tools, emit(sample["tools"]))
    try:
        if added:
            write(path, content)
        yield added
    except BaseException:
        if added:
            path.unlink(missing_ok=True)
        if new_tools:
            tools.unlink()
        raise


def import_conversation(runs, out, m):
    """Keep publication open through the archive episode's final rename."""
    if runs is None:
        return nullcontext(False)
    root = runs / safe(m["source_run"])
    homes = [(root / directory, memory) for directory, memory in
             (("rsi", "rsi-memory"), ("doro-bot", "doro-memory")) if (root / directory).is_dir()]
    require(len(homes) == 1, f"expected one native controller home under {root}")
    home, directory = homes[0]
    memories = list((home / directory).glob("*.jsonl"))
    require(len(memories) == 1, f"expected a single RSI task under {home}")
    sample = conversation.build(home, rows(memories[0]), m)
    return publish_conversation(out, out.parent.parent, m, rows(out / "tool_calls.jsonl"), sample)


def store_episode(d, m, out):
    calls = _archive_calls(d)
    a, tree = from_source(d, m, calls)
    write(out / "metadata.json", emit(m))
    write(out / "annotations.json", emit(tree))
    np.savez_compressed(out / "trajectory.npz", **a)
    write(out / "tool_calls.jsonl", as_lines(calls))
    with np.load(d / "replay.npz", allow_pickle=False) as z:
        encode(z["rgb"], m, out)
    verify_episode(out, m)


def compare_source(d, m, p):
    require(read(p / "metadata.json") == m, "metadata changed")
    calls = _archive_calls(d)
    require(calls == rows(p / "tool_calls.jsonl"), "tool calls changed")
    a, tree = from_source(d, m, calls)
    require(tree == read(p / "annotations.json"), "annotation changed")
    with np.load(p / "trajectory.npz", allow_pickle=False) as data:
        require(
            set(data.files) == set(a) and all(np.array_equal(data[k], v) for k, v in a.items()), "trajectory changed"
        )


def ingest(root, args):
    records = scan(root)
    runs = getattr(args, "rsi_runs", None)
    seen = {key(r): r for r in records}
    ordinal = max((r["ordinal"] for r in records), default=0)
    added = skipped = backfilled = 0
    try:
        for d, ep, batch in source(args.source.resolve(), args.split, args.run):
            old = seen.get((batch, args.split, d.name))
            if old:
                m = metadata(d, ep, batch, old["episode_id"], old["ordinal"], old["saved_at"])
                path = root / entry(old)["path"]
                compare_source(d, m, path)
                verify_episode(path, m, video=False)
                with import_conversation(runs, path, m) as written:
                    if written:
                        backfilled += 1
                    else:
                        skipped += 1
                continue
            m = metadata(d, ep, batch, uuid.uuid4().hex[:16], ordinal + 1, save_minute())
            dst = root / entry(m)["path"]
            dst.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(prefix=".stage-", dir=dst.parent) as tmp:
                stage = Path(tmp)
                store_episode(d, m, stage)
                require(not dst.exists(), f"episode ID collision {dst}")
                with import_conversation(runs, stage, m):
                    stage.rename(dst)
            ordinal += 1
            added += 1
    finally:
        write(root / "manifest.jsonl", as_lines(index(root, scan(root))))
    print("new", added, "unchanged", skipped, "conversations backfilled", backfilled)


def verify(root):
    records = scan(root)
    require(records and rows(root / "manifest.jsonl") == index(root, records), "manifest mismatch")
    for m in records:
        verify_episode(root / entry(m)["path"], m)
    print(
        "Verified",
        len(records),
        "episodes,",
        sum(m["steps"] for m in records),
        "actions,",
        sum(len(m["cameras"]) for m in records),
        "camera videos",
    )


def select(root, args):
    require(0 <= args.fraction <= 1, "invalid fraction")
    records = scan(root)
    for m, row in zip(records, index(root, records)):
        if args.dataset and args.dataset != row["dataset"]:
            continue
        if args.batch and args.batch != row["batch"]:
            continue
        if row["ordinal"] <= args.after:
            continue
        if args.shard and row["shard"] != args.shard:
            continue
        if args.partition:
            if m["split"] != "train":
                continue
            group = fingerprint([m["benchmark"], m.get("suite"), m["task"]])
            held = int(fingerprint([args.salt, group])[:16], 16) < int(args.fraction * 2**64)
            if held != (args.partition == "holdout"):
                continue
        if args.sft or args.multimodal_sft:
            folder = root / row["path"]
            path = folder / "conversation.json"
            if m["split"] != "train" or not m["success"] or not m.get("training_eligible", True) or not path.is_file():
                continue
            sample = load_conversation(folder, m, rows(folder / "tool_calls.jsonl"))
            if sample.get("format") == deepseek.FORMAT:
                for item in deepseek.samples(sample, multimodal=args.multimodal_sft, directory=row["path"] + "/"):
                    print(emit(item, False), end="")
                continue
            if args.multimodal_sft:
                if "observations" not in m:
                    continue
                verify_episode(folder, m, video=False)
                frames = rows(folder / "observations/index.jsonl")
                attempts = rows(folder / "observations/requests.jsonl")
                for item in conversation.multimodal_samples(sample, frames, attempts, row["path"], m["episode_id"]):
                    print(emit(item, False), end="")
                continue
            row = conversation.training_sample(sample)
        print(emit(row, False), end="")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, default=ROOT)
    sub = ap.add_subparsers(dest="cmd", required=True)
    add = sub.add_parser("ingest")
    add.add_argument("--source", type=Path, required=True)
    add.add_argument("--split", choices=SPLITS, default="train")
    add.add_argument("--run", action="append", help="source run id, e.g. libero-2, repeatable")
    add.add_argument(
        "--rsi-runs", "--doro-runs", type=Path, help="original split directory with <run>/rsi for conversation.json"
    )
    sub.add_parser("verify")
    sub.add_parser("index")
    browse = sub.add_parser("browse", help="install or rebuild the offline trajectory browser")
    browse.add_argument("--verdicts", type=Path, help="evaluation records keyed by episode ID or episodes.json")
    browse.add_argument("--out", type=Path, help="also write a relative HTML entry at this path")
    s = sub.add_parser("select")
    format_group = s.add_mutually_exclusive_group()
    format_group.add_argument("--multimodal-sft", action="store_true",
                              help="emit one assistant target per successful train decision with request image paths")
    format_group.add_argument(
        "--sft", action="store_true", help="emit text-only DeepSeek training targets or legacy train conversations"
    )
    s.add_argument("--dataset")
    s.add_argument("--after", type=int, default=0)
    s.add_argument("--shard")
    s.add_argument("--batch")
    s.add_argument("--partition", choices=["fit", "holdout"])
    s.add_argument("--fraction", type=float, default=0.2)
    s.add_argument("--salt", default=GROUP_SALT)
    args = ap.parse_args()
    root = args.root.resolve()
    with locked(root):
        if args.cmd == "ingest":
            ingest(root, args)
        if args.cmd == "verify":
            verify(root)
        if args.cmd == "index":
            write(root / "manifest.jsonl", as_lines(index(root, scan(root))))
        if args.cmd == "browse":
            from . import browser

            print(browser.build(root, verdicts=args.verdicts, output=args.out))
        if args.cmd in ("ingest", "index") and (root / ".browser/catalog.js").is_file():
            from . import browser

            browser.build(root)
        if args.cmd == "select":
            select(root, args)


if __name__ == "__main__":
    main()
