"""Publish camera-side captures and RSI's model input log alongside the trajectory."""

import json
import re
import shutil
from collections import defaultdict

import numpy as np
from PIL import Image

from . import conversation, dataset, deepseek
from .annotation import feedback, require
from .observations import VERSION

FILES = {"image": ("images", ".jpg"), "depth": ("depth", ".png"), "segmentation": ("masks", ".npz")}
MEDIA = {"image/jpeg": ".jpg", "image/png": ".png", "image/webp": ".webp"}


def _views(call):
    """Return successful named exposures in the order of the corresponding image blocks."""
    args = call.get("arguments") or {}
    if call["tool"] != "Observe" or args.get("source") != "sensors" or call["status"] != "completed":
        return []
    result = feedback(call)
    if "cameras" in args:
        names, views = args["cameras"], result.get("views")
        require("camera" not in args and isinstance(names, list) and names and all(isinstance(n, str) for n in names)
                and len(names) == len(set(names)) and isinstance(views, list)
                and all(isinstance(v, dict) for v in views) and [v.get("camera") for v in views] == names,
                "wrong camera batch or order")
    elif args.get("camera"):
        require(result.get("camera") == args["camera"], "wrong sensor exposure")
        views = [result]
    else:
        return []
    require(all(type(v.get("t")) in (float, int) for v in views), "missing camera timestamp")
    return views


def _slot(item):
    slot = item.get("slot", 0)
    require(type(slot) is int and slot >= 0, "invalid observation slot")
    return item["call"], slot


def _store_frame(raw, target, row, call, event, token, view):
    camera = dataset.safe(view["camera"])
    uid = f"{row + 1:06d}_{camera}"
    require(re.fullmatch("[0-9a-f]{32}", token), "invalid exposure id")
    source = raw / token
    record = dataset.read(source / "meta.json")
    require(
        record["camera"] == camera and record["observation_time_s"] == view["t"],
        "wrong sensor exposure",
    )
    record.update(
        observation_id=uid,
        tool_call_id=call["call"],
        step=call["step"],
        tool_row=row,
        trajectory_frame=event["start_step"],
        frame_alignment=event["timing"],
        tool="Observe",
        source="sensors",
    )
    record.pop("attachment_id", None)
    record["segmentation"].pop("config_key", None)
    for field, (kind, ext) in FILES.items():
        record[field].pop("sha256", None)
        relative = f"{kind}/{uid}{ext}"
        path = target / relative
        filename = "image" if field == "image" else kind
        shutil.copyfile(source / (filename + ext), path)
        record[field]["path"] = relative
    return record


def _input(raw, target, frame, item, *, attachment=None, variants=None):
    path = frame["image"]["path"]
    source = None
    if "sha256" in item:
        # Legacy temporary captures may address an encoded variant by digest.
        source = item["sha256"]
        require(re.fullmatch("[0-9a-f]{64}", source), "invalid legacy variant")
        name = None
        if attachment != "sha256:" + source:
            require(variants is not None, "missing legacy image mapping")
            name = variants.setdefault(source, f"input-{len(variants) + 1}")
    elif item.get("original"):
        name = None
    else:
        name = item["variant"]
        require(re.fullmatch("input-[0-9]+", name), "invalid request variant")
    if name:
        path = "images/" + name + MEDIA[item["mediaType"]]
        if not (target / path).exists():
            shutil.copyfile(raw / (source or name), target / path)
    return {
        "observation_id": frame["observation_id"],
        "path": path,
        "transport": item.get("transport", "stream"),
    }


def publish_observations(raw, stage, meta, calls, events, log, sample=None):
    """Match each capture to its tool call and image position, even for identical JPEGs."""
    if not (raw / "inputs.jsonl").exists() and not any(_views(c) for c in calls):
        return
    target = stage / "observations"
    target.mkdir()
    for name, _ in FILES.values():
        (target / name).mkdir()
    attempts = conversation.read_attempts(log)
    if sample and sample.get("format") == deepseek.FORMAT:
        deepseek.record_tool_changes(sample, attempts)
    tokens, streams, wire = {}, {}, defaultdict(list)
    for item in dataset.rows(raw / "inputs.jsonl"):
        if item["type"] == "camera":
            key = _slot(item)
            require(key not in tokens, "duplicate camera capture")
            tokens[key] = item["token"]
        elif item["type"] == "stream":
            require(item["request"] not in streams, "duplicate model stream")
            streams[item["request"]] = item
        else:
            require(item["type"] == "serialized", "unknown image log entry")
            wire[item["request"]].append(item["images"])
    numbers = set(range(1, len(attempts) + 1))
    require(wire.keys() <= streams.keys() <= numbers, "incorrect request number")
    require(len(set(tokens.values())) == len(tokens), "reused exposure id")
    ids = {}
    for r in log:
        if r["type"] == "feedback":
            for slot, b in enumerate(b for b in r["content"] if b["type"] == "image"):
                ids[r["call"], slot] = b["attachment"]["attachmentId"]
    frames = {}
    for i, call in enumerate(calls):
        for slot, view in enumerate(_views(call)):
            key = call["call"], slot
            require(key in tokens, "missing observation for " + call["call"])
            frames[key] = _store_frame(raw, target, i, call, events[i], tokens.pop(key), view)
    # A tool can fail after camera capture, before its images are admitted.
    failed = {c["call"] for c in calls if c["tool"] == "Observe" and c["status"] == "error"}
    require(all(key in failed for key, _ in tokens), "capture without camera call")
    require(ids.keys() <= frames.keys(), "unbound image attachment")
    variants = {}
    for row in attempts:
        k = row["request"]
        stream = streams.get(k)
        serial = wire.get(k, [])
        if not stream:
            require(row["status"] == "no_reply" and not serial, "model input trace missing")
            row.update(stage="not_observed", images=[], inputs=[])
            continue
        official = stream["provider"] == "deepseek-official"
        if official and row["status"] == "reply":
            require(serial, "missing DeepSeek serialization trace")
        source = stream["images"]
        slots = [_slot(b) for b in source]
        require(len(slots) == len(set(slots)) and all(key in frames for key in slots), "unbound request image")
        row.update(provider=stream["provider"], model=stream["model"])
        if serial:
            row["stage"] = "serialized"
        elif official:
            row["stage"] = "not_serialized"
        else:
            row["stage"] = "stream"
        # The adapter may retry a file reference inline within a single model attempt.
        versions = []
        for blocks in serial or ([stream["images"]] if not official else [[]]):
            if serial:
                require([b["call"] for b in blocks] == [b["call"] for b in source], "serialized camera order differs")
            versions.append([_input(raw, target, frames[key], original | block, attachment=ids.get(key), variants=variants)
                             for key, original, block in zip(slots, source, blocks)])
        row["inputs"] = versions[-1]
        row["images"] = [b["observation_id"] for b in row["inputs"]]
        if len(versions) > 1:
            row["prior_serializations"] = versions[:-1]
    dataset.write(target / "index.jsonl", dataset.as_lines(frames.values()))
    dataset.write(target / "requests.jsonl", dataset.as_lines(attempts))
    meta["observations"] = {"version": VERSION, "count": len(frames), "requests": len(attempts)}


def _check_masks(path, record):
    with np.load(path, allow_pickle=False) as data:
        require(data["mask_size"].shape == (2,) and data["mask_size"].dtype.kind in "ui", "invalid mask size")
        width, height = map(int, data["mask_size"])
        require(width > 0 and height > 0, "nonpositive mask size")
        image, depth, seg = (record[key] for key in FILES)
        require(list(data["image_size"]) == [image["width"], image["height"]], "JPEG dimensions differ")
        require(depth["unit"] == "mm", "wrong depth unit")
        if seg["backend"] == "sensor":
            require(seg["cache_hit"] is None, "unexpected SAM cache flag")
        elif seg.get("cache_status") == "unrecorded":
            require(
                record.get("metadata_source") == "tool_feedback_and_files"
                and all(seg[k] is None for k in ("cache_hit", "base_cached", "zoom_cached")),
                "recovered cache status conflicts with recorded flags",
            )
        else:
            base, zoom = seg["base_cached"], seg["zoom_cached"]
            require(
                isinstance(base, bool)
                and (zoom is None or isinstance(zoom, bool))
                and seg["cache_hit"] is (base and zoom is not False),
                "inconsistent SAM cache flags",
            )
        stride = depth["height"] // height
        require(
            stride > 0 and depth["height"] // stride == height and depth["width"] // stride == width,
            "bad mask dimensions",
        )
        matrix = np.diag([stride * image["width"] / depth["width"], stride * image["height"] / depth["height"], 1])
        require(
            data["mask_to_image"].shape == (3, 3) and np.allclose(data["mask_to_image"], matrix), "bad mask mapping"
        )
        for kind in ["ego"] if seg["backend"] == "sensor" else ["ego", "sam"]:
            mask = data[kind + "_mask"]
            require(mask.dtype.kind in "ui" and mask.shape == (height, width), "invalid instance mask")
            labels = json.loads(data[kind + "_labels"].item())
            ids = set(np.unique(mask)) - {0}
            require(isinstance(labels, dict), "invalid mask labels")
            if kind == "sam":
                require(ids == {int(k) for k in labels}, "SAM labels differ from mask")
        require(
            len(ids) == seg["instance_count"] and seg["status"] == ("success" if ids else "empty"),
            "incorrect segmentation count",
        )


def verify_observations(folder, meta, calls, events):
    """Check all file references and the temporal order during explicit dataset verification."""
    root = folder / "observations"
    expected = {"index.jsonl", "requests.jsonl", "images", "masks", "depth"}
    require(all(not f.is_symlink() for f in root.rglob("*")), "symlink in observations")
    frames = dataset.rows(root / "index.jsonl")
    attempts = dataset.rows(root / "requests.jsonl")
    require(
        meta["observations"] == {"version": VERSION, "count": len(frames), "requests": len(attempts)}
        and len(attempts) == meta["calls"],
        "observation count or version mismatch",
    )
    selected = [(i, view) for i, c in enumerate(calls) for view in _views(c)]
    require([i for i, _ in selected] == [r["tool_row"] for r in frames], "incomplete or unordered camera captures")
    by_id = {}
    for record, (row, view) in zip(frames, selected, strict=True):
        call, event = calls[row], events[row]
        uid = f"{row + 1:06d}_{dataset.safe(view['camera'])}"
        require(
            record["observation_id"] == uid
            and record["tool"] == "Observe"
            and record["source"] == "sensors"
            and record["camera"] == view["camera"] in meta["cameras"]
            and record["step"] == call["step"]
            and record["tool_call_id"] == call["call"]
            and record["trajectory_frame"] == event["start_step"]
            and record["frame_alignment"] == event["timing"]
            and record["observation_time_s"] == view["t"],
            "observation linked to wrong call",
        )
        by_id[uid] = record
        for field, (kind, ext) in FILES.items():
            item = record[field]
            name = f"{kind}/{uid}{ext}"
            expected.add(name)
            path = root / name
            require(item["path"] == name and ("sha256" not in item or dataset.sha(path) == item["sha256"]), "invalid " + name)
            if field == "segmentation":
                _check_masks(path, record)
            else:
                with Image.open(path) as im:
                    require(
                        im.size == (item["width"], item["height"])
                        and (
                            im.format == "JPEG" if field == "image" else im.format == "PNG" and im.mode in ("I;16", "I")
                        ),
                        "invalid image " + name,
                    )
                    im.verify()
    previous = 0
    targets = []
    variants = set()
    for number, r in enumerate(attempts, 1):
        if "target_message" in r:
            require(r["status"] == "reply", "target without reply")
            targets.append(r["target_message"])
        require(
            r["request"] == number and r["images"] == [x["observation_id"] for x in r["inputs"]],
            "invalid request sequence",
        )
        for inputs in [*r.get("prior_serializations", []), r["inputs"]]:
            for item in inputs:
                obs = by_id.get(item["observation_id"])
                require(obs and obs["step"] <= previous, "unknown or future image")
                digest = item.get("sha256")
                if item["path"] == obs["image"]["path"]:
                    require(digest == obs["image"].get("sha256"), "input hash differs from tool result")
                elif digest is None:
                    variant = item["path"]
                    require(re.fullmatch(r"images/input-[0-9]+\.(jpg|png|webp)", variant), "invalid image variant")
                    if variant not in variants:
                        with Image.open(root / variant) as im:
                            im.verify()
                        variants.add(variant)
                        expected.add(variant)
                else:
                    require(
                        re.fullmatch(r"[0-9a-f]{64}", digest)
                        and item["path"] in {"images/" + digest + ext for ext in MEDIA.values()}
                        and (item["path"] in variants or dataset.sha(root / item["path"]) == digest),
                        "invalid image variant",
                    )
                    variants.add(item["path"])
                    expected.add(item["path"])
        require(r["status"] == ("no_reply" if r["decision_step"] is None else "reply"), "inconsistent reply")
        if r["stage"] in ("not_observed", "not_serialized"):
            require(not r["inputs"] and not r.get("prior_serializations"), "image without recorded model input")
        else:
            require(
                r["stage"] in ("serialized", "stream") and r.get("provider") and r.get("model"), "bad request source"
            )
        if r.get("provider") == "deepseek-official" and r["status"] == "reply":
            require(r["stage"] == "serialized", "missing serialized request")
        step = r["decision_step"]
        if step is not None:
            require(
                step > previous and r["status"] == "reply" and r["stage"] in ("stream", "serialized"),
                "invalid model decision",
            )
            previous = step
    require({c["step"] for c in calls} <= {r["decision_step"] for r in attempts}, "missing model reply")
    if (folder / "conversation.json").exists():
        doc = dataset.read(folder / "conversation.json")
        messages = doc["messages"]
        require(targets == [i for i, m in enumerate(messages) if m["role"] == "assistant"], "invalid reply index")
        calls_by_step = defaultdict(list)
        for call in calls:
            calls_by_step[call["step"]].append(call["call"])
        for row in attempts:
            if "target_message" in row:
                reply = messages[row["target_message"]]
                blocks = reply["content"]
                ids = ([b["id"] for b in blocks if b["type"] == "tool_use"] if isinstance(blocks, list)
                       else [tool["id"] for tool in reply.get("tool_calls", [])])
                require(
                    ids == calls_by_step[row["decision_step"]],
                    "request target differs from tool decision",
                )
    require({f.relative_to(root).as_posix() for f in root.rglob("*")} == expected, "unexpected observation files")
