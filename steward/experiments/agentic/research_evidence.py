"""Bounded exports of public training cells. Absolute host paths and raw run trees never cross RPC."""

from __future__ import annotations

import base64
from collections import deque
import hashlib
import io
import json
import math
import os
from pathlib import Path
import re
import stat
import tempfile
import zipfile

from evidence96 import FIELDS, FRAME, public_case
from research_robot import sanitize_robot
from rsi_worker import JOB
from telemetry import END, flag, integer, number, obj

DENIED = "not_public_or_incomplete"
MAX_WIRE = 12 * 1024 * 1024
MAX_CELLS = 2048
# Keep a margin for base64 expansion and the index. Files are never partially copied.
BUDGET = 8 * 1024 * 1024
ASSET = re.compile(r"frames/([1-9][0-9]{0,3})/(f[0-4]\.npz|program\.py|result\.json|view\.png)")
TABLES = ("actions.json", "tool_clocks.json")
MAX_PAYLOAD = len(TABLES) + 6 * (5 + 3)  # up to six selected cells, each with f0..4 and three outputs
SENSITIVE = re.compile(
    r"(?i)(?:api[-_ ]?key|password|authorization|access[-_ ]?token|secret[-_ ]?key|"
    r"private[-_ ]?key|bearer\s+\S+|\bsk-[a-z0-9_-]{12,}|"
    r"simulator[_-]?(?:state|mask)|instance[_-]?mask|ground[_-]?truth|"
    r"\b(?:holdout|verifier_only|validation_cases)\b|[a-z]:[/\\]|/(?:home|root|mnt|etc)/)"
)
PROOF = (
    *FIELDS,
    "group",
    "split",
    "splitVersion",
    "selection",
    "trainSha256",
    "caseSha256",
    "manifestSha256",
    "reason",
    "success",
    "official_success",
    "infra_error",
)


def _tag(tag):
    m = JOB.fullmatch(tag) if isinstance(tag, str) and len(tag) <= 120 else None
    if not m or m[1] or str(int(m[4])) != m[4]:
        raise ValueError(DENIED)
    return m[3], int(m[4])


def _eligible(tag, report):
    if not (
        isinstance(report, dict)
        and _tag(tag) == (report.get("group"), report.get("index"))
        and public_case(report, set())
        and flag(report.get("success")) is not None
        and report["success"] is report.get("official_success")
        and report.get("infra_error") is False
        and isinstance(report.get("reason"), str)
        and report["reason"] in END
        and not report.get("error")
    ):
        raise ValueError(DENIED)


def _safe(path):
    """Reject links, junctions and non-regular filesystem objects at every component."""
    if ".." in path.parts:
        raise ValueError(DENIED)
    for f in (path, *path.parents):
        try:
            st = f.lstat()
        except FileNotFoundError:
            continue
        if (
            stat.S_ISLNK(st.st_mode)
            or getattr(st, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT
        ):
            raise ValueError(DENIED)
        if not stat.S_ISDIR(st.st_mode) and not (f == path and stat.S_ISREG(st.st_mode) and st.st_nlink == 1):
            raise ValueError(DENIED)


def _read(path, cap):
    _safe(path)
    try:
        with path.open("rb") as stream:
            data = stream.read(cap + 1)
            return data if len(data) <= cap else None
    except FileNotFoundError:
        return None


def _json(raw):
    if raw is not None:
        try:
            return json.loads(raw)
        except (ValueError, RecursionError):
            pass
    return None


def _dump(data):
    return json.dumps(data, allow_nan=False, ensure_ascii=False, separators=(",", ":")).encode()


def _sha(raw):
    return hashlib.sha256(raw).hexdigest()


def _records(d, name, notes):
    raw = _read(d / name, 12 * 1024 * 1024)
    if raw is None:
        notes.append(f"{name} missing or over size limit")
        return
    for line in io.BytesIO(raw):
        row = _json(line)
        if not isinstance(row, dict):
            notes.append(f"{name} truncated or malformed")
            break
        yield row


def _kinematics(row):
    """Expose only numeric robot measurements, known gripper states and actuator fields."""

    def clean(v, depth=0):
        if type(v) in (int, float) and -1e12 < v < 1e12 or type(v) is bool:
            return v
        if isinstance(v, str) and v in ("open", "close", "closed", "moving", "unknown"):
            return v
        if depth < 4 and isinstance(v, list) and len(v) <= 64:
            return [clean(x, depth + 1) for x in v]
        if depth < 4 and isinstance(v, dict) and len(v) <= 64:
            return {
                k: clean(x, depth + 1)
                for k, x in v.items()
                if re.fullmatch(r"[a-zA-Z0-9_.-]{1,48}", k) and not SENSITIVE.search(k)
            }
        return None

    allowed = ("base", "tcp", "joints", "gripper", "grippers", "tcp_left", "tcp_right", "odometry", "stamp")
    return {key: clean(row[key]) for key in allowed if key in row}


def _actions(d, notes):
    out, size = deque(), 2
    for seq, record in enumerate(_records(d, "actions.jsonl", notes), 1):
        event = obj(record.get("execution"))
        stage = event.get("stage")
        if stage not in ("before_command", "tracking"):
            continue
        item = dict(
            seq=seq,
            wall=number(record.get("wall")),
            waypoint=integer(event.get("waypoint")),
            stage=stage,
            ticks=integer(record.get("clock_ticks")),
            command=_kinematics(obj(event.get("command"))),
            measured=_kinematics(obj(record.get("measured"))),
        )
        part = _dump(item)
        size += len(part) + 1
        out.append(part)
        while size > 512 * 1024 or len(out) > 1024:
            size -= len(out.popleft()) + 1
    if out and json.loads(out[0])["seq"] > 1:
        notes.append("actions.json contains only the newest bounded samples")
    return b"[" + b",".join(out) + b"]"


def _actor_events(path, notes):
    """DSH's JSON stream includes tool arguments. Never copy the stream to the lab."""
    _safe(path)
    try:
        with path.open("rb") as stream:
            while line := stream.readline(8 * 1024 * 1024):
                if stream.tell() > 128 * 1024 * 1024 or not line.endswith(b"\n") and stream.peek(1):
                    notes.append("actor.jsonl exceeds scan limit; tool history incomplete")
                    break
                row = _json(line)
                if not isinstance(row, dict):
                    notes.append("actor.jsonl malformed; tool history incomplete")
                    break
                if row.get("type") in ("session", "tool_call", "tool_result"):
                    yield row
    except FileNotFoundError:
        notes.append("actor.jsonl missing; tool clocks unavailable")


def _clock(reply):
    """Only accept a clock in the rendered tool envelope, never in a Python result."""
    if "trialClock" not in reply:
        return "absent", None
    raw = obj(reply["trialClock"])
    clock = {}
    for key in ("remainingSeconds", "physicsSteps", "horizonSteps", "clockTicks"):
        if key in raw:
            value = raw[key]
            if integer(value) is None and not (key == "horizonSteps" and value is None):
                return "invalid", None
            clock[key] = value
    return ("recorded", clock) if clock else ("invalid", None)


def _full_replies(d, sid, notes):
    """Recover only public fields cut by DSH --json's 8 KiB string limit."""
    if not isinstance(sid, str) or not re.fullmatch(r"[a-zA-Z0-9_-]{1,128}", sid):
        return {}
    try:
        import zstandard

        root = d / "dsh-home" / "sessions"
        _safe(root)
        paths = []
        for folder in root.iterdir():
            if not folder.is_dir():
                continue
            path = folder / sid / "session.v4.jsonl.zstd"
            _safe(path)
            if path.is_file():
                paths.append(path)
        if len(paths) != 1 or paths[0].stat().st_size > 32 * 1024 * 1024:
            return {}
    except (ImportError, OSError, ValueError):
        notes.append("DSH session unavailable for truncated replies")
        return {}

    results = {}
    try:
        with paths[0].open("rb") as stream:
            decoder = zstandard.ZstdDecompressor(max_window_size=32 * 1024 * 1024)
            with decoder.stream_reader(stream, read_across_frames=True) as raw, io.BufferedReader(raw) as src:
                header = obj(_json(src.readline(65536)))
                if header.get("type") != "session" or header.get("id") != sid or header.get("version") != 4:
                    return {}
                used = 0
                while line := src.readline(8 * 1024 * 1024):
                    used += len(line)
                    if used > 128 * 1024 * 1024 or not line.endswith(b"\n"):
                        notes.append("partial DSH session; some clocks may be unavailable")
                        break
                    event = obj(_json(line))
                    if event.get("type") != "tool/result" or event.get("surfaceOp") != "append":
                        continue
                    msg = obj(obj(event.get("data")).get("message"))
                    key, content = msg.get("toolCallId"), msg.get("content")
                    if (msg.get("role") != "tool" or not isinstance(key, str)
                            or len(key) > 512 or not isinstance(content, list)):
                        continue
                    if key in results:
                        results[key] = None  # ambiguous IDs cannot repair a truncated reply
                        continue
                    results[key] = None
                    text = "".join(b["text"] for b in content if obj(b).get("type") == "text"
                                   and isinstance(b.get("text"), str))
                    reply = _json(text)
                    if isinstance(reply, dict):
                        frame = reply.get("frame_id")
                        # DSH removes an incomplete trailing UTF-8 character.
                        prefix = text.encode()[:8192].decode("utf8", "replace").removesuffix("\ufffd")
                        results[key] = (
                            _sha(prefix.encode()), _clock(reply),
                            frame if isinstance(frame, str) and FRAME.fullmatch(frame) else None,
                        )
                    if len(results) >= 4096:
                        break
    except (OSError, ValueError, zstandard.ZstdError):
        notes.append("unreadable DSH session; some clocks may be unavailable")
    return results


def _tool_name(tool):
    if isinstance(tool, str) and re.fullmatch(r"[a-zA-Z0-9_-]{1,64}", tool) and not SENSITIVE.search(tool):
        return tool
    return None


def _tool_clocks(d, cells, notes):
    # callId is private correlation metadata. Sequence numbers expose call order
    # even for repeated tools, out-of-order completions and calls without a reply.
    pending, rows = {}, []
    sid, full = None, None
    by_frame = {c["frame"]: c for c in cells if "frame" in c}
    for event in _actor_events(d / "actor.jsonl", notes):
        if event["type"] == "session":
            sid, full = event.get("sessionId"), None
            pending.clear()
            continue
        key = event.get("callId")
        if not isinstance(key, str) or not 1 <= len(key) <= 512:
            key = None
        if event["type"] == "tool_call":
            if len(rows) >= 4096:
                notes.append("tool history capped at 4096 calls")
                break
            row = dict(seq=len(rows) + 1, tool=_tool_name(event.get("tool")), wall=number(event.get("wall")),
                       status="pending", clock_status="no_reply", trialClock=None)
            rows.append(row)
            if key is None or key in pending:
                row["clock_status"] = "unpaired"
                previous = pending.get(key)
                if previous:
                    previous["clock_status"] = "unpaired"
                pending[key] = None
            else:
                pending[key] = row
            continue
        row = pending.pop(key, None)
        if row is None:
            if "unpaired tool result" not in notes:
                notes.append("unpaired tool result")
            continue
        status = event.get("status")
        row["status"] = status if status in ("completed", "error", "failed") else "unknown"
        row["reply_wall"] = number(event.get("wall"))
        text = event.get("result")
        row["source"] = "actor"
        if event.get("truncated"):
            if full is None:
                full = _full_replies(d, sid, notes)
            saved = full.get(key)
            if not saved or not isinstance(text, str) or _sha(text.encode(errors="replace")) != saved[0]:
                row["clock_status"] = "truncated"
                continue
            _, (row["clock_status"], row["trialClock"]), frame = saved
            row["source"] = "session"
        else:
            reply = _json(text) if isinstance(text, str) else text
            if not isinstance(reply, dict):
                row["clock_status"] = "non_json"
                continue
            row["clock_status"], row["trialClock"] = _clock(reply)
            frame = reply.get("frame_id")
        if row["tool"] == "ego_run_python" and isinstance(frame, str) and frame in by_frame:
            row["cell"] = by_frame[frame]["n"]
            by_frame[frame]["tool_seq"] = row["seq"]
    return rows


def _table(rows):
    # One row per line so that read(start,limit) works for long episodes.
    return b"[\n" + b",\n".join(map(_dump, rows)) + b"\n]"


def archive_clocks(d, cells):
    """Persist a compact projection before a run is moved off the DSH host."""
    notes = []
    index = [dict(n=i, frame=c.get("frame")) for i, c in enumerate(cells, 1)
             if isinstance(c.get("frame"), str) and FRAME.fullmatch(c["frame"])]
    rows = _tool_clocks(d, index, notes)
    raw = _table(rows)
    path = d / "tool_clocks.json"
    _safe(path)
    with tempfile.NamedTemporaryFile(dir=d, delete=False) as tmp:
        tmp.write(raw)
    os.replace(tmp.name, path)
    return dict(sha256=_sha(raw), calls=len(rows), recorded=sum(r["trialClock"] is not None for r in rows),
                incomplete=bool(notes))


def _clock_export(d, report, cells, notes):
    """Revalidate the portable table, or derive it from the original logs for older runs."""
    info = obj(report.get("tool_clocks"))
    raw = _read(d / "tool_clocks.json", 1536 * 1024) if info else None
    if raw and _sha(raw) == info.get("sha256"):
        rows = _json(raw)
        if isinstance(rows, list) and len(rows) == info.get("calls") and len(rows) <= 4096:
            for i, row in enumerate(rows, 1):
                if not isinstance(row, dict) or set(row) - {
                    "seq", "tool", "wall", "status", "clock_status", "trialClock", "reply_wall", "source", "cell"
                }:
                    break
                state = row.get("clock_status")
                if (integer(row.get("seq")) != i or _tool_name(row.get("tool")) != row.get("tool")
                        or row.get("status") not in ("completed", "error", "failed", "unknown", "pending")
                        or row.get("source") not in (None, "actor", "session")
                        or state not in ("recorded", "absent", "invalid", "non_json", "truncated", "no_reply", "unpaired")
                        or any(number(row.get(k)) != row.get(k) for k in ("wall", "reply_wall"))
                        or (state == "recorded" and _clock(row) != (state, row.get("trialClock")))
                        or (state != "recorded" and row.get("trialClock") is not None)
                        or ("cell" in row and not (0 < (integer(row["cell"]) or 0) <= len(cells)))):
                    break
            else:
                for row in rows:
                    if "cell" in row:
                        cells[row["cell"] - 1]["tool_seq"] = row["seq"]
                if info.get("incomplete"):
                    notes.append("portable tool history incomplete")
                return _table(rows)
    if info:
        notes.append("portable tool history missing or unverified; consulting original logs")
    return _table(_tool_clocks(d, cells, notes))


def _array(archive, name):
    # Decode only the requested array. Never allocate using unchecked .npy shape metadata.
    import numpy as np

    entry = archive.getinfo(name + ".npy")
    if entry.file_size > 12 * 1024 * 1024:
        raise ValueError("oversized input")
    with archive.open(entry) as src:
        fmt = np.lib.format
        version = fmt.read_magic(src)
        if version not in ((1, 0), (2, 0)):
            raise ValueError("unsupported array format")
        header = fmt.read_array_header_1_0 if version == (1, 0) else fmt.read_array_header_2_0
        shape, order, dtype = header(src)
        size = math.prod(shape) * dtype.itemsize
        if (
            len(shape) > 3
            or any(n <= 0 or n > 8192 for n in shape)
            or dtype.kind not in "uifU"
            or dtype.itemsize <= 0
            or size > 12 * 1024 * 1024
            or size + src.tell() != entry.file_size
        ):
            raise ValueError("invalid public array")
        return np.frombuffer(src.read(), dtype=dtype).reshape(shape, order="F" if order else "C")


def _packed(clean, original):
    """Re-encode only allowlisted data, respecting the worker's common JSON spellings."""
    # Explorer sometimes returns str(packet[key])[:N] directly, including spaces.
    for ascii_only in (False, True):
        text = json.dumps(clean, ensure_ascii=ascii_only, allow_nan=False)
        if text == original:
            return text
    return _dump(clean).decode()


def _frame(raw, meta=None, *, estimates=False):
    """Allowlist actual image/calibration arrays. Never load headers or simulator masks."""
    import numpy as np

    with zipfile.ZipFile(io.BytesIO(raw)) as archive:
        keys = archive.namelist()
        if len(keys) > 48 or len(set(keys)) != len(keys):
            raise ValueError("invalid packet")
        x = {k: _array(archive, k) for k in ("rgb", "depth_mm", "K", "T_odom_camera")}
        rgb, depth = x["rgb"], x["depth_mm"]
        if (
            depth.ndim != 2
            or depth.dtype != np.uint16
            or rgb.shape != depth.shape + (3,)
            or rgb.dtype != np.uint8
            or x["K"].shape != (3, 3)
            or x["T_odom_camera"].shape != (4, 4)
            or not all(x[k].dtype.kind in "fiu" and np.isfinite(x[k]).all() for k in ("K", "T_odom_camera"))
        ):
            raise ValueError("invalid RGB-D geometry")
        if "stamp.npy" in keys:
            stamp = _array(archive, "stamp")
            if stamp.ndim or stamp.dtype.kind not in "fiu" or not np.isfinite(stamp):
                raise ValueError("invalid stamp")
            x["stamp"] = stamp
        if "camera.npy" in keys:
            camera = _array(archive, "camera")
            if (
                camera.ndim
                or not re.fullmatch(r"[\w./:-]{1,120}", str(camera))
                or SENSITIVE.search(str(camera))
            ):
                raise ValueError("invalid camera")
            x["camera"] = camera
        # Keep the interface used by Explorer (a scalar JSON string), never an
        # object array, simulator metadata or a pose inferred from another frame.
        status = "missing"
        if "robot_json.npy" in keys:
            try:
                robot = _array(archive, "robot_json")
                if robot.ndim or robot.dtype.kind != "U" or robot.nbytes > 4 * 65536:
                    raise ValueError("invalid robot input")
                clean = sanitize_robot(str(robot))
                x["robot_json"] = np.array(_packed(clean, str(robot)))
                status = "filtered" if clean != json.loads(str(robot)) else "present"
            except (ValueError, EOFError, OSError, TypeError, OverflowError, zipfile.BadZipFile):
                status = "invalid"
        if meta is not None:
            meta["robot_json"] = status
        if estimates and "native_objects_json.npy" in keys:
            from research_robot import sanitize_objects

            try:
                objects = _array(archive, "native_objects_json")
                if objects.ndim or objects.dtype.kind != "U" or objects.nbytes > 1024 * 1024:
                    raise ValueError("invalid object input")
                x["native_objects_json"] = np.array(_packed(sanitize_objects(str(objects)), str(objects)))
                if meta is not None:
                    meta["native_objects_json"] = "filtered"
            except (ValueError, EOFError, OSError, TypeError, OverflowError, zipfile.BadZipFile):
                if meta is not None:
                    meta["native_objects_json"] = "invalid"
        if "sam_mask.npy" in keys:
            mask = _array(archive, "sam_mask")
            if mask.shape != depth.shape or mask.dtype.kind not in "ui":
                raise ValueError("invalid mask")
            x["sam_mask"] = mask
            if "labels_json.npy" in keys:
                packed = _array(archive, "labels_json")
                if packed.ndim or packed.nbytes > 1024 * 1024:
                    raise ValueError("oversized labels")
                labels = json.loads(str(packed))
                if not isinstance(labels, dict) or len(labels) > 1024:
                    raise ValueError("invalid labels")
                clean = {}
                for key, scores in labels.items():
                    if not re.fullmatch(r"\d{1,8}", key):
                        continue
                    clean[key] = {
                        k: v
                        for k, v in obj(scores).items()
                        if re.fullmatch(r"[\w .-]{1,96}", k)
                        and not SENSITIVE.search(k)
                        and number(v) is not None
                        and v <= 1
                    }
                x["labels_json"] = np.array(_packed(clean, str(packed)))
    buf = io.BytesIO()
    np.savez_compressed(buf, **x)
    return buf.getvalue()


def _view(raw):
    from PIL import Image

    buf = io.BytesIO()
    with Image.open(io.BytesIO(raw), formats=["PNG"]) as image:
        if max(image.size) > 960:
            raise ValueError("oversized diagnostic")
        image.convert("RGB").save(buf, format="PNG")
    return buf.getvalue()


def _artifacts(cell, row):
    manifest = obj(_json(_read(cell / "manifest.json", 32768)))
    artifacts = {}
    notes = row["notes"] = []
    image = manifest.get("image")
    if isinstance(image, str) and re.fullmatch(r"sha256:[0-9a-f]{64}", image):
        row["worker_image"] = image
    digests = obj(manifest.get("files"))
    # An observation may reference packets that were lost before the archive
    # was copied. Preserve their slots, including gaps, even if no data survived.
    count = max(1, len(row.get("inputs", [])), *(i + 1 for i in range(5) if f"f{i}.npz" in digests))
    packets = row["packet_files"] = [f"f{i}.npz" for i in range(count)]
    row["packets"] = {}
    for name, rel, expected in (
        ("program.py", "inputs/program.py", manifest.get("program_sha256")),
        *((name, "inputs/data/" + name, digests.get(name)) for name in packets),
        ("result.json", "result.json", None),
        ("view.png", "view.png", None),
    ):
        raw = _read(
            cell / rel,
            16 * 1024 * 1024 if name in packets else 4 * 1024 * 1024 if name == "view.png" else 256 * 1024,
        )
        if raw is None:
            if name != "view.png":
                notes.append(name + " missing or oversized")
            continue
        if (name in packets or name == "program.py") and _sha(raw) != expected:
            notes.append(name + " unverified; missing manifest or mismatched digest")
            continue
        try:
            if name in packets:
                meta = {"input_sha256": expected}
                raw = _frame(raw, meta, estimates=b"native_objects_json" in artifacts.get("program.py", b""))
                row["packets"][name] = meta
                if name == "f0.npz":
                    row["input_sha256"] = expected
            elif name == "view.png":
                raw = _view(raw)
            else:
                if name == "result.json":
                    raw = _dump(json.loads(raw))
                if SENSITIVE.search(raw.decode("utf8")):
                    notes.append(name + " unavailable due to sensitive fields")
                    continue
                if name == "program.py":
                    row["program_sha256"] = expected
        except (
            ValueError,
            OSError,
            KeyError,
            TypeError,
            OverflowError,
            RecursionError,
            EOFError,
            zipfile.BadZipFile,
        ):
            notes.append(name + " unusable")
            continue
        artifacts[name] = raw
    return artifacts


def _failure(cell):
    """Extract the exception, never a traceback or host path."""
    for name in ("commit-error.txt", "error.txt"):
        raw = _read(cell / name, 8192)
        if raw:
            lines = raw.decode("utf8", "replace").strip().splitlines()
            if lines:
                tail = lines[-1].strip()[:360]
                if (
                    re.match(r"^(?:[A-Za-z]{1,32}Error|perception transaction rejected):", tail)
                    and not SENSITIVE.search(tail)
                    and not re.search(r"/[\w.-]+/", tail)
                ):
                    return tail
    return None


def collect_public(root: Path, tag: str, frames: list[int] | None = None) -> dict[str, str]:
    """Encode one public RPC response. Frame numbers are 1-based Python cell ordinals."""
    _tag(tag)
    d = Path(root) / "runs" / tag
    report = _json(_read(d / "result.json", 256 * 1024))
    _eligible(tag, report)
    notes, cells = [], []
    for i, row in enumerate(_records(d, "cells.jsonl", notes), 1):
        if i > MAX_CELLS:
            notes.append("index capped at 2048 cells")
            break
        cell = dict(n=i, ok=flag(row.get("ok")), sam=flag(row.get("sam")), wall=number(row.get("wall")))
        handle = row.get("frame")
        if isinstance(handle, str) and FRAME.fullmatch(handle):
            cell["frame"] = handle
        cells.append(cell)
    if frames is None:
        frames = list(dict.fromkeys((1, (len(cells) + 1) // 2, len(cells)))) if cells else []
    if (
        not isinstance(frames, list)
        or len(frames) > 6
        or any(type(n) is not int or not 1 <= n <= len(cells) for n in frames)
        or len(set(frames)) != len(frames)
    ):
        raise ValueError("Choose up to six distinct 1-based cell numbers from index.json")
    files = {"actions.json": _actions(d, notes), "tool_clocks.json": _clock_export(d, report, cells, notes)}
    used = sum(map(len, files.values()))
    numbers = {x["frame"]: x["n"] for x in cells if "frame" in x}
    for n in frames:
        row = cells[n - 1]
        if "frame" not in row:
            row["notes"] = ["no recorded public frame handle"]
            continue
        cell = d / "perception-python" / row["frame"]
        observation = obj(_json(_read(cell / "observation.json", 32768)))
        if "reused_program_id" in observation:
            row["reuse"] = True
        if not row.get("ok") and (message := _failure(cell)):
            row["exception"] = message
        inputs = observation.get("inputs")
        if isinstance(inputs, list) and len(inputs) <= 5:
            row["inputs"] = [numbers.get(k) if isinstance(k, str) else None for k in inputs]
        for name, data in _artifacts(cell, row).items():
            if used + len(data) > BUDGET:
                row["notes"].append(name + " excluded by byte budget; request this cell alone")
                continue
            files[f"frames/{n}/{name}"] = data
            used += len(data)
    if not cells:
        notes.append("no archived Python cells available")
    index = dict(
        tag=tag,
        report={k: report.get(k) for k in PROOF},
        steps=integer(report.get("steps")),
        limit=integer(report.get("limit")),
        selected=frames,
        cells=cells,
        notes=notes,
        sha256={k: _sha(v) for k, v in files.items()},
    )
    files["index.json"] = _dump(index)
    encoded = {k: base64.b64encode(v).decode("ascii") for k, v in files.items()}
    if len(_dump(encoded)) > MAX_WIRE:
        raise ValueError("Public evidence exceeds RPC budget")
    return encoded


def materialize(root: Path, tag: str, files: dict[str, str]) -> Path:
    """Verify all paths, lengths and digests before writing evidence/<tag> in a workspace."""
    _tag(tag)
    if (
        not isinstance(files, dict)
        or not {"index.json", "actions.json"} <= files.keys()
        or len(files) > MAX_PAYLOAD + 1
        or any(type(v) is not str for v in files.values())
        or sum(map(len, files.values())) > MAX_WIRE
    ):
        raise ValueError("Invalid public evidence bundle")
    payload = {}
    for k, v in files.items():
        if not isinstance(k, str) or (k != "index.json" and k not in TABLES and not ASSET.fullmatch(k)):
            raise ValueError("Unexpected public artifact path")
        payload[k] = base64.b64decode(v, validate=True)
    index = obj(_json(payload.pop("index.json")))
    _eligible(tag, index.get("report"))
    if index.get("tag") != tag or index.get("sha256") != {k: _sha(v) for k, v in payload.items()}:
        raise ValueError("Mismatched public evidence digest")
    payload["index.json"] = base64.b64decode(files["index.json"], validate=True)
    dest = Path(root) / "evidence" / tag
    for k in payload:
        _safe(dest / k)
    for k, data in payload.items():
        path = dest / k
        path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        _safe(path)
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
            tmp.write(data)
        os.replace(tmp.name, path)
    return dest
