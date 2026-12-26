"""Exercise the exact tool → camera → model links in a portable RSI episode."""

import base64
import hashlib
import io
import json
import shutil
import subprocess
from fractions import Fraction

import numpy as np
import pytest
from PIL import Image
from steward.trajectory import conversation, dataset, live
from steward.trajectory.observation_dataset import (
    publish_observations,
    verify_observations,
)
from steward.trajectory.observations import capture_frame


def test_demo_seeds_are_train_only():
    ev = {
        "benchmark": "robotwin2",
        "task_config": "demo_clean",
        "episode": {"procedure": "demonstration", "seed": 5},
        "seed": 5,
        "key": 0,
        "task": "lift",
        "embodiment": "robotwin-aloha-agilex",
        "take_action_cnt": 1,
        "step_lim": 2,
        "success": True,
        "official_comparable": False,
    }
    frames = [{"action": None, "step": 0, "time": 0}, {"step": 1, "time": 1, "success": True}]
    run = {
        "benchmark": "robotwin",
        "splitVersion": "v2",
        "split": "train",
        "mode": "agent",
        "body": ev["embodiment"],
        "params": {"task": "lift", "key": "0"},
        "status": "passed",
        "eval": ev,
    }
    assert live.evaluation(run, frames)["official_comparable"] is False
    for change in [
        {"split": "test"},
        {"split": "validation"},
        {"eval": ev | {"key": 1}},
        {"eval": ev | {"episode": {}}},
        {"eval": ev | {"success": False}},
    ]:
        with pytest.raises(ValueError, match="official"):
            live.evaluation(run | change, frames)


@pytest.fixture
def recording(tmp_path):
    raw = tmp_path / "work"
    raw.mkdir()
    stage = tmp_path / "robotwin_train" / "cup" / "episode"
    stage.mkdir(parents=True)
    log, streams, calls, events = [{"type": "input"}], [], [], []
    meta = {
        "benchmark": "robotwin",
        "split": "train",
        "instruction": "Inspect cup",
        "cameras": ["head_camera"],
        "calls": 4,
    }
    out = io.BytesIO()
    Image.new("RGB", (8, 6), "blue").save(out, "JPEG")
    jpeg = out.getvalue()
    digest = hashlib.sha256(jpeg).hexdigest()
    for i in range(1, 5):
        log.append({"type": "model_call", "modelCalls": i})
        refs = [] if i in (1, 4) else ["a"]
        streams.append(
            {
                "type": "stream",
                "provider": "deepseek-official",
                "model": "flash",
                "request": i,
                "images": [{"call": key, "sha256": digest, "mediaType": "image/jpeg"} for key in refs],
            }
        )
        streams.append(
            {"type": "serialized", "request": i, "images": [{"call": key, "transport": "file"} for key in refs]}
        )
        if i == 2:
            continue
        row = len(calls)
        step = row + 1
        key = "abc"[row]
        log.append({"type": "decision", "step": step, "content": [{"type": "tool-call"}]})
        events.append({"row": row, "start_step": 0, "timing": "tool_stream"})
        args = {"source": "state"}
        blocks = []
        if key != "b":
            args = {"source": "sensors", "camera": "head_camera"}
            mask = np.zeros((3, 4), dtype=np.uint8)
            if key == "a":
                mask[0] = 1
            ego = mask.copy()
            ego[1] = 2
            frame = {
                "mask": ego,
                "labels": {2: {}},
                "_stride": 2,
                "_sam": {
                    "mask": mask,
                    "labels": {1: {"bowl": 0.65}} if key == "a" else {},
                    "cache_hit": key == "c",
                    "backend": "sam3",
                    "config_key": digest,
                    "base_cached": key == "c",
                    "zoom_cached": None,
                },
            }
            sample = {"jpeg": base64.b64encode(jpeg).decode(), "camera": "head_camera", "t": 1}
            token = capture_frame(raw, sample, frame, {"depth": np.full((6, 8), 0.621)})
            streams.append({"type": "camera", "call": key, "token": token})
            blocks.append({"type": "image", "attachment": {"attachmentId": "sha256:" + digest}})
        log.append({"type": "feedback", "call": key, "content": blocks})
        calls.append(
            {
                "tool": "Observe",
                "call": key,
                "step": step,
                "arguments": args,
                "feedback": json.dumps({"t": 1, "camera": args.get("camera")}),
                "status": "completed",
            }
        )
    dataset.write(raw / "inputs.jsonl", dataset.as_lines(streams))
    return raw, stage, meta, calls, events, log


@pytest.fixture
def episode(recording):
    raw, stage, meta, calls, events, log = recording
    publish_observations(raw, stage, meta, calls, events, log)
    return stage, meta, calls, events


def test_reused_jpeg_and_distinct_segmentation_stay_paired(episode):
    verify_observations(*episode)
    stage = episode[0]
    root = stage / "observations"
    first, last = dataset.rows(root / "index.jsonl")
    for name in ("index.jsonl", "requests.jsonl"):
        text = (root / name).read_text()
        assert all(key not in text for key in ("attachment_id", "sha256", "config_key"))
    assert (root / first["image"]["path"]).read_bytes() == (root / last["image"]["path"]).read_bytes()
    assert first["observation_id"] == "000001_head_camera" and last["observation_id"] == "000003_head_camera"
    assert last["segmentation"]["status"] == "empty" and last["segmentation"]["cache_hit"]
    assert first["trajectory_frame"] == 0 and first["observation_time_s"] == 1
    with np.load(root / first["segmentation"]["path"], allow_pickle=False) as data:
        assert data["ego_mask"][1, 0] == 2 and data["sam_mask"][1, 0] == 0
        assert json.loads(data["sam_labels"].item())["1"]["bowl"] == 0.65
        assert list(data["mask_to_image"].diagonal()) == [2, 2, 1]
    assert Image.open(root / first["depth"]["path"]).getpixel((1, 1)) == 621
    reqs = dataset.rows(root / "requests.jsonl")
    assert [r["decision_step"] for r in reqs] == [1, None, 2, 3]
    assert [r["images"] for r in reqs] == [[], [first["observation_id"]], [first["observation_id"]], []]


@pytest.mark.parametrize("damage", ["future", "swapped", "symlink", "missing", "changed", "cache", "depth", "unsent"])
def test_invalid_observations_are_not_admitted(episode, damage):
    root = episode[0] / "observations"
    records = dataset.rows(root / "index.jsonl")
    image = root / records[0]["image"]["path"]
    if damage == "future":
        attempts = dataset.rows(root / "requests.jsonl")
        attempts[0].update(images=attempts[1]["images"], inputs=attempts[1]["inputs"])
        dataset.write(root / "requests.jsonl", dataset.as_lines(attempts))
    if damage == "swapped":
        records[0]["segmentation"] = records[1]["segmentation"]
        dataset.write(root / "index.jsonl", dataset.as_lines(records))
    if damage == "symlink":
        image.unlink()
        image.symlink_to(root / records[1]["image"]["path"])
    if damage == "missing":
        (root / records[0]["depth"]["path"]).unlink()
    if damage == "cache":
        records[0]["segmentation"]["cache_hit"] = True
        dataset.write(root / "index.jsonl", dataset.as_lines(records))
    if damage == "depth":
        records[0]["depth"]["unit"] = "m"
        dataset.write(root / "index.jsonl", dataset.as_lines(records))
    if damage == "unsent":
        attempts = dataset.rows(root / "requests.jsonl")
        attempts[1]["stage"] = "not_serialized"
        dataset.write(root / "requests.jsonl", dataset.as_lines(attempts))
    if damage == "changed":
        image.write_bytes(b"corrupted")
    with pytest.raises((ValueError, OSError)):
        verify_observations(*episode)


@pytest.fixture
def recorded_conversation(episode):
    folder, meta, calls, _ = episode
    messages = [{"role": "system", "content": "policy"}, {"role": "user", "content": meta["instruction"]}]
    for call in calls:
        fn = {"name": call["tool"], "arguments": json.dumps(call["arguments"])}
        item = {"id": call["call"], "type": "function", "function": fn}
        messages.append({"role": "assistant", "content": None, "tool_calls": [item]})
        messages.append({"role": "tool", "tool_call_id": call["call"], "content": call["feedback"]})
    sample = {"messages": messages, "tools": [{"type": "function", "function": {"name": "Observe"}}]}
    with dataset.publish_conversation(folder, folder.parent.parent, meta, calls, sample) as added:
        assert added
    return sample


def test_camera_messages_record_the_first_request_even_without_a_reply(episode, recorded_conversation):
    folder, meta, calls, _ = episode
    verify_observations(*episode)
    messages = dataset.load_conversation(folder, meta, calls)["messages"]
    assert conversation.text_messages(messages) == recorded_conversation["messages"]
    assert [i for i, msg in enumerate(messages) if "images" in msg] == [3, 7]
    for i, name, request in [(3, "000001_head_camera", 2), (7, "000003_head_camera", None)]:
        path = f"observations/images/{name}.jpg"
        assert messages[i]["images"] == [{"type": "image", "path": path, "first_request": request}]
        assert (folder / path).is_file()
    with dataset.publish_conversation(folder, folder.parent.parent, meta, calls, recorded_conversation) as added:
        assert not added


@pytest.mark.parametrize("field,wrong", [("first_request", 3), ("path", "observations/images/000003_head_camera.jpg")])
def test_camera_reference_must_match_its_tool_and_request(episode, recorded_conversation, field, wrong):
    folder, meta, calls, _ = episode
    messages = dataset.read(folder / "conversation.json")["messages"]
    messages[3]["images"][0][field] = wrong
    dataset.write(folder / "conversation.json", dataset.emit({"messages": messages}))
    with pytest.raises(ValueError, match="image references"):
        dataset.load_conversation(folder, meta, calls)


def test_first_camera_reference_includes_an_earlier_serialization_of_the_same_request(episode, recorded_conversation):
    obs = episode[0] / "observations"
    attempts = dataset.rows(obs / "requests.jsonl")
    retry = attempts[1]
    retry.update(prior_serializations=[retry["inputs"]], inputs=[], images=[])
    linked = conversation.with_camera_images(
        recorded_conversation["messages"], dataset.rows(obs / "index.jsonl"), attempts
    )
    assert linked[3]["images"][0]["first_request"] == 2


@pytest.mark.parametrize("benchmark,split", [("robotwin", "test"), ("libero", "train")])
def test_camera_references_are_scoped_to_robotwin_train(episode, recorded_conversation, benchmark, split):
    folder, meta, calls, _ = episode
    other = folder.parents[2] / f"{benchmark}_{split}" / "cup" / "episode"
    other.mkdir(parents=True)
    shutil.copytree(folder / "observations", other / "observations")
    meta = meta | {"benchmark": benchmark, "split": split}
    with dataset.publish_conversation(other, other.parent.parent, meta, calls, recorded_conversation):
        assert dataset.load_conversation(other, meta, calls) == recorded_conversation


def test_multimodal_samples_use_only_serialized_history(episode, recorded_conversation):
    stage, meta, calls, _ = episode
    folder = stage / "observations"
    sample = dataset.load_conversation(stage, meta, calls)
    assert conversation.training_sample(sample)["messages"] == recorded_conversation["messages"][:-1]
    items = list(
        conversation.multimodal_samples(
            sample,
            dataset.rows(folder / "index.jsonl"),
            dataset.rows(folder / "requests.jsonl"),
            "train/task/episode",
            "id",
        )
    )
    assert [item["request"] for item in items] == [1, 3, 4]
    assert [item["target_message"] for item in items] == [2, 4, 6]
    assert (
        items[1]["messages"][3]["content"][1]["path"] == "train/task/episode/observations/images/000001_head_camera.jpg"
    )
    assert not items[0]["observations"] and not items[2]["observations"]
    (obs,) = items[1]["observations"]
    assert obs["tool_message"] == 3 and obs["tool_call_id"] == "a"
    assert obs["image"] == obs["jpeg"] == items[1]["messages"][3]["content"][1]["path"]
    assert obs["mask"] == "train/task/episode/observations/masks/000001_head_camera.npz"
    assert obs["depth"] == "train/task/episode/observations/depth/000001_head_camera.png"
    assert items[2]["messages"][3] == recorded_conversation["messages"][3]
    assert all("images" not in m for item in items for m in item["messages"])
    assert all(item["messages"][-1]["role"] == "assistant" for item in items)


@pytest.mark.parametrize(
    ("base_cached", "zoom_cached", "all_cached"),
    [(True, False, False), (False, True, False), (True, None, True), (True, True, True)],
)
def test_sam_mask_is_preserved_before_ego_fills_depth(base_cached, zoom_cached, all_cached):
    from types import SimpleNamespace

    from steward.ego.runtime import EgoRuntime
    from steward.ego.segmenter import Segmentation, SegmenterConfig

    runtime = SimpleNamespace(segmenter=SimpleNamespace(config=SegmenterConfig()))
    pixels = np.array([[0, 1]], dtype=np.uint8)
    base = Segmentation(pixels, {1: {"plate": 0.9}}, cached=base_cached)
    zoomed = Segmentation(pixels, base.labels, zoom_cached=zoom_cached)
    recorded = {"_stride": 1}
    EgoRuntime._capture_segmentation(runtime, recorded, base, zoomed)
    pixels[0, 0] = 2
    assert recorded["_sam"]["mask"].tolist() == [[0, 1]]
    assert recorded["_sam"]["cache_hit"] is all_cached
    assert "config_key" not in recorded["_sam"]
    ordinary = {}
    EgoRuntime._capture_segmentation(runtime, ordinary, base, zoomed)
    assert "_sam" not in ordinary


@pytest.mark.skipif(not shutil.which("ffprobe") or not shutil.which("ffmpeg"), reason="requires FFmpeg")
def test_video_keeps_the_fractional_rate_of_a_variable_step_episode(tmp_path):
    frames = np.zeros((79, 16, 16, 3), dtype=np.uint8)
    meta = {"cameras": ["head_camera"], "frames": len(frames), "control_freq": 1.336532}
    dataset.encode({"head_camera": frames}, meta, tmp_path)
    (stream,) = json.loads(
        subprocess.check_output(
            [
                "ffprobe",
                "-v",
                "error",
                "-count_frames",
                "-show_entries",
                "stream=nb_read_frames,r_frame_rate",
                "-of",
                "json",
                str(tmp_path / "head_camera.mp4"),
            ]
        )
    )["streams"]
    assert int(stream["nb_read_frames"]) == len(frames)
    assert Fraction(stream["r_frame_rate"]) == Fraction(1255, 939)


def test_concurrent_sam_cache_writers_publish_a_complete_mask(tmp_path, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from pathlib import Path
    from threading import Barrier

    from steward.ego.segmenter import _save_segmentation

    path = tmp_path / "ab" / "sample.npz"
    pending = Barrier(2, timeout=10)
    replace = Path.replace

    def commit(src, target):
        if target == path:
            pending.wait()
        return replace(src, target)

    monkeypatch.setattr(Path, "replace", commit)
    with ThreadPoolExecutor(max_workers=2) as pool:
        jobs = [
            pool.submit(_save_segmentation, path, np.array([[i]], dtype=np.uint8), {i: {"bowl": 0.5}}) for i in (1, 2)
        ]
        for job in jobs:
            job.result()
    assert list(path.parent.iterdir()) == [path]
    with np.load(path, allow_pickle=False) as z:
        assert json.loads(z["labels"].item()) == {str(z["mask"].item()): {"bowl": 0.5}}


def test_recovered_metadata_never_implies_a_cache_hit_or_miss(episode):
    root = episode[0] / "observations"
    records = dataset.rows(root / "index.jsonl")
    row = records[0]
    row["metadata_source"] = "tool_feedback_and_files"
    seg = row["segmentation"]
    seg.update(cache_hit=None, base_cached=None, zoom_cached=None, cache_status="unrecorded")
    dataset.write(root / "index.jsonl", dataset.as_lines(records))
    verify_observations(*episode)
    seg["cache_hit"] = False
    dataset.write(root / "index.jsonl", dataset.as_lines(records))
    with pytest.raises(ValueError, match="recovered cache status"):
        verify_observations(*episode)


def test_dated_collection_links_the_original_image_without_new_file_hashes(episode):
    stage, meta, calls, events = episode
    root = stage / "observations"
    records = dataset.rows(root / "index.jsonl")
    verify_observations(stage, meta, calls, events)
    messages = [dict(role="tool", tool_call_id=r["tool_call_id"], content="ok") for r in records]
    dated = dict(meta, benchmark="libero", split="validation", collection_date="2026-12-24")
    linked = dataset._episode_messages(stage, dated, messages)
    assert linked[0]["images"][0] == dict(type="image", path="observations/" + records[0]["image"]["path"], first_request=2)


def test_original_and_resized_request_images_use_paths_without_hashing(tmp_path, monkeypatch):
    from steward.trajectory.observation_dataset import _input

    raw = tmp_path / "raw"
    raw.mkdir()
    target = tmp_path / "observations"
    (target / "images").mkdir(parents=True)
    frame = {"observation_id": "exposure", "image": {"path": "images/exposure.jpg"}}
    monkeypatch.setattr(dataset, "sha", lambda _: pytest.fail("unexpected file digest"))
    result = _input(raw, target, frame, {"original": True, "transport": "file"})
    assert result == {"observation_id": "exposure", "path": "images/exposure.jpg", "transport": "file"}
    (raw / "input-1").write_bytes(b"encoded")
    result = _input(raw, target, frame, {"variant": "input-1", "mediaType": "image/jpeg"})
    assert (target / result["path"]).read_bytes() == b"encoded"
    with pytest.raises(ValueError, match="invalid request variant"):
        _input(raw, target, frame, {"variant": "../raw/input-1", "mediaType": "image/jpeg"})


def test_live_recorder_only_requires_the_encoder(monkeypatch):
    monkeypatch.setattr(shutil, "which", lambda name: name if name == "ffmpeg" else None)
    live.check_dependencies()
    monkeypatch.setattr(shutil, "which", lambda name: None)
    with pytest.raises(ValueError, match="requires ffmpeg"):
        live.check_dependencies()


def test_browser_maps_each_exposure_to_its_own_sam_and_ego_layers(episode):
    from steward.trajectory import browser

    folder = episode[0] / "observations"
    first, last = dataset.rows(folder / "index.jsonl")
    a = browser._layers(folder, first)
    b = browser._layers(folder, last)
    assert a["size"] == [4, 3] and a["transform"] == np.diag([2, 2, 1]).tolist()
    assert a["sam"]["instances"] == [[1, 4, {"bowl": 0.65}]]
    assert b["sam"]["instances"] == []
    assert np.frombuffer(base64.b64decode(a["ego"]["pixels"]), "<u4")[4] == 2
    assert np.frombuffer(base64.b64decode(a["depth"]), "<u2")[0] == 621
    unsafe = first | {"segmentation": {"path": "../wrong.npz"}}
    with pytest.raises(ValueError, match="Invalid local browser path"):
        browser._layers(folder, unsafe)


def _batch_recording(recording):
    """A single tool result has three equal JPEGs. Later input drops the oldest view."""
    raw, _, meta, calls, _, log = recording
    names = ["head_camera", "left_camera", "right_camera"]
    meta["cameras"] = names
    views = [{"camera": name, "t": 1} for name in names]
    calls[0].update(arguments={"source": "sensors", "cameras": names, "includeState": True},
                    feedback=json.dumps({"views": views, "t": 1, "state": {"bodyFeedback": {"stamp": 1}}}))
    trace = dataset.rows(raw / "inputs.jsonl")
    first = next(r for r in trace if r["type"] == "camera" and r["call"] == "a")
    for slot, name in enumerate(names[1:], 1):
        token = str(slot) * 32
        shutil.copytree(raw / first["token"], raw / token)
        path = raw / token / "meta.json"
        dataset.write(path, dataset.emit(dataset.read(path) | {"camera": name}))
        trace.append(first | {"slot": slot, "token": token})
    next(r for r in log if r["type"] == "feedback" and r["call"] == "a")["content"] *= len(names)
    for r in trace:
        if r["type"] == "camera" or r["request"] == 1:
            continue
        indices = [1, 2] if r["request"] == 3 else [0, 1, 2]
        if r["type"] == "stream":
            r["images"] = [{"call": "a", "original": True, "slot": slot} for slot in indices]
        else:
            r["images"] = [{"call": "a", "transport": "file"} for _ in indices]
    dataset.write(raw / "inputs.jsonl", dataset.as_lines(trace))


@pytest.mark.parametrize("deepseek_recording", ["batch"], indirect=True)
def test_three_views_share_a_decision_and_keep_their_images_and_masks(deepseek_recording):
    from steward.trajectory import deepseek

    stage, meta, calls, _ = deepseek_recording
    verify_observations(*deepseek_recording)
    doc = dataset.load_conversation(stage, meta, calls)
    assert [v["camera"] for v in doc["messages"][3]["images"]] == meta["cameras"]
    assert [i["slot"] for i in doc["targets"][1]["images"]] == [1, 2]
    saved = dataset.read(stage / "conversation.json")
    assert [b["type"] for b in saved["messages"][3]["content"][0]["content"]] == ["text"] + ["image"] * 3
    row = list(deepseek.samples(doc))[-1]
    assert [o["camera"] for o in row["observations"]] == meta["cameras"]
    assert [b["path"] for b in row["messages"][3]["content"][0]["content"][1:]] == [
        o["image"] for o in row["observations"]]
    for item in row["observations"]:
        assert item["tool_call_id"] == "a"
        for key in ("jpeg", "depth", "mask"):
            assert item["camera"] in item[key] and (stage / item[key]).is_file()
    frames = dataset.rows(stage / "observations/index.jsonl")
    attempts = dataset.rows(stage / "observations/requests.jsonl")
    messages = conversation.with_camera_images(deepseek.function_messages(doc), frames, attempts)
    legacy = list(conversation.multimodal_samples({"messages": messages, "tools": []}, frames, attempts, "ep", "id"))
    assert len(messages[3]["images"]) == 3
    assert [b["type"] for b in legacy[-1]["messages"][3]["content"]] == ["text"] + ["image"] * 3
    assert [o["camera"] for o in legacy[1]["observations"]] == meta["cameras"][1:]


@pytest.mark.parametrize("damage", ["swap", "duplicate", "missing", "unknown"])
def test_camera_batch_rejects_mismatched_slots(recording, damage):
    _batch_recording(recording)
    raw, _, _, calls, _, _ = recording
    trace = dataset.rows(raw / "inputs.jsonl")
    if damage == "swap":
        calls[0]["arguments"]["cameras"].reverse()
    elif damage == "duplicate":
        trace[-1]["slot"] = 1
    elif damage == "missing":
        trace.pop()
    else:
        next(r for r in trace if r["type"] == "stream" and r["images"])["images"][1]["slot"] = 4
    dataset.write(raw / "inputs.jsonl", dataset.as_lines(trace))
    with pytest.raises(ValueError, match="camera|observation|request image"):
        publish_observations(*recording)


@pytest.fixture
def deepseek_recording(recording, request):
    """A provider session with a retry, a menu change, a rejected call and two exposures."""
    import zstandard

    if getattr(request, "param", None) == "batch":
        _batch_recording(recording)
    raw, stage, meta, calls, exposures, capture_log = recording
    home = stage.parents[2] / "home"
    meta.update(model="deepseek-flash", episode_id="abcd", version="v10", success=True)
    session = home / "sessions/project/session-1/session.v4.jsonl.zstd"
    session.parent.mkdir(parents=True)
    tools = [{"name": name, "description": name, "parameters": {"type": "object"}} for name in ("Observe", "Exit")]
    prompt = {"content": [{"type": "text", "text": "Control the robot."}]}
    events = [{"type": "system/message", "data": {"message": prompt}}]
    log = [{"type": "task", "version": "v10", "session": "session-1", "turn": 1},
           {"type": "input", "message": [{"type": "text", "text": meta["instruction"]}]}]
    calls[1]["status"] = "error"
    for n, call in zip((1, 3, 4), calls):
        if n == 3:
            log.append({"type": "model_call", "modelCalls": 2})
        menu = [tools[0] | {"description": "Look again."}] if n == 3 else tools
        header = {"tools": menu, "config": {"provider": "deepseek-official"}}
        events.append({"type": "request/header", "data": {"header": header}})
        key = call["call"]
        parts = [{"type": "tool-call", "id": key, "name": "Observe", "arguments": json.dumps(call["arguments"])}]
        if n == 1:
            parts = [{"type": "text", "text": "First"}, *parts, {"type": "text", "text": "Last"}]
        msg = {"source": {"replayState": {"response": {"kind": "deepseek-messages"}}},
               "content": [{"type": "reasoning", "text": "private-example"}, *parts]}
        events.append({"type": "assistant/message", "data": {"step": call["step"], "message": msg}})
        log.extend([{"type": "model_call", "modelCalls": n},
                    {"type": "decision", "step": call["step"], "content": parts},
                    {"type": "feedback", "status": call["status"], "call": key,
                     "content": [{"type": "text", "text": call["feedback"]}]}])
    session.write_bytes(zstandard.compress(dataset.as_lines(events).encode()))
    sample = conversation.build(home, log, meta)
    publish_observations(raw, stage, meta, calls, exposures, capture_log, sample)
    with dataset.publish_conversation(stage, stage.parent.parent, meta, calls, sample) as added:
        assert added
    return stage, meta, calls, exposures


def test_deepseek_file_preserves_order_and_supplies_request_specific_sft_without_a_shared_catalog(deepseek_recording):
    from steward.trajectory import deepseek

    stage, meta, calls, events = deepseek_recording
    assert not (stage.parent.parent / "tools.json").exists()
    doc = dataset.load_conversation(stage, meta, calls)
    verify_observations(stage, meta, calls, events)
    text = (stage / "conversation.json").read_text()
    saved = json.loads(text)
    assert set(saved) == {"messages", "tools"}
    assert "private-example" not in text and "sha256" not in text
    assert text.count('"input": {"source": "sensors", "camera": "head_camera"}') == 2
    assert saved["messages"][3]["content"][0]["content"][-1] == {
        "type": "image", "path": "observations/images/000001_head_camera.jpg"}
    assert "000003_head_camera.jpg" not in text
    assert doc["format"] == "deepseek-messages-v1" and "private-example" not in json.dumps(doc)
    assert doc["messages"][2] == {"role": "assistant", "content": [
        {"type": "text", "text": "First"},
        {"type": "tool_use", "id": "a", "name": "Observe", "input": calls[0]["arguments"]},
        {"type": "text", "text": "Last"}]}
    first, rejected, last = doc["targets"]
    assert first["arguments_json"]["a"] == '{"source": "sensors", "camera": "head_camera"}'
    assert first["images"] == last["images"] == []
    assert rejected["request"] == 3 and rejected["loss"] == 0 and rejected["skip_reason"] == "tool_error"
    assert deepseek.active_tools(doc, rejected) == [
        {"name": "Observe", "description": "Look again.", "input_schema": {"type": "object"}}]
    assert rejected["images"] == [{"tool_message": 3, "path": doc["messages"][3]["images"][0]["path"]}]
    assert doc["messages"][3]["images"][0]["first_request"] == 2
    assert doc["messages"][5]["content"][0]["is_error"]
    samples = list(deepseek.samples(doc))
    dataset.write(stage / "metadata.json", dataset.emit(meta))
    dataset.write(stage / "tool_calls.jsonl", dataset.as_lines(calls))
    assert list(deepseek.samples(stage / "conversation.json")) == samples
    assert [r["request"] for r in samples] == [1, 4]
    assert samples[1]["messages"][-1] == doc["messages"][last["target_message"]]
    assert samples[1]["messages"][5]["content"][0]["tool_use_id"] == "b"
    assert "images" not in samples[1]["messages"][3] and not samples[1]["observations"]
    # A request can drop an earlier picture. Its exposure stays in the transcript.
    calls[1]["status"] = "completed"
    doc["messages"][5]["content"][0]["is_error"] = False
    rejected["loss"] = 1
    del rejected["skip_reason"]
    conversation.verify(doc, meta, calls)
    row = list(deepseek.samples(doc))[1]
    assert row["tools"] == deepseek.active_tools(doc, rejected)
    assert row["messages"][3]["content"][0]["content"][-1] == {"type": "image", "path": row["observations"][0]["image"]}
    assert (stage / row["observations"][0]["mask"]).is_file()
    assert len(doc["messages"][3]["content"][0]["content"]) == 1


@pytest.mark.parametrize("bad", ["argument", "target", "loss", "image", "tool", "hidden"])
def test_deepseek_reader_rejects_inconsistent_training_targets(deepseek_recording, bad):
    stage, meta, calls, _ = deepseek_recording
    path = stage / "conversation.json"
    sample = dataset.read(path)
    if bad == "argument":
        sample["messages"][2]["content"][1]["input"]["camera"] = "right_camera"
    elif bad in ("target", "tool"):
        log = stage / "observations/requests.jsonl"
        attempts = dataset.rows(log)
        if bad == "target":
            attempts[0]["target_message"] = 1
        else:
            attempts[0]["available_tools"] = ["missing"]
        dataset.write(log, dataset.as_lines(attempts))
    elif bad == "loss":
        sample["targets"] = [{"loss": 1}]
    elif bad == "image":
        sample["messages"][3]["content"][0]["content"][-1]["path"] = "wrong.jpg"
    else:
        sample["messages"][2]["content"].append({"type": "thinking", "thinking": "private-example"})
    dataset.write(path, dataset.emit(sample))
    with pytest.raises(ValueError):
        dataset.load_conversation(stage, meta, calls)


def test_interrupted_final_call_keeps_no_fabricated_reply_or_target(deepseek_recording):
    from steward.trajectory import deepseek

    stage, meta, calls, _ = deepseek_recording
    doc = dataset.load_conversation(stage, meta, calls)
    calls[-1].update(status="unanswered", feedback="")
    doc["targets"][-1].update(loss=0, skip_reason="tool_error")
    with pytest.raises(ValueError, match="unanswered call"):
        conversation.verify(doc, meta, calls)
    doc["messages"].pop()
    conversation.verify(doc, meta, calls)
    assert [r["request"] for r in deepseek.samples(doc)] == [1]
    calls[-1]["feedback"] = "unexpected"
    with pytest.raises(ValueError, match="unanswered call"):
        conversation.verify(doc, meta, calls)


def test_unlisted_tool_requires_a_matching_rejection_and_has_no_loss(deepseek_recording):
    from steward.trajectory import deepseek

    stage, meta, calls, _ = deepseek_recording
    doc = dataset.load_conversation(stage, meta, calls)
    target = doc["targets"][1]
    parts = doc["messages"][target["target_message"]]["content"]
    tool, = [b for b in parts if b["type"] == "tool_use"]
    tool["name"] = "Unsupported"
    with pytest.raises(ValueError, match="differs from tool log"):
        conversation.verify(doc, meta, calls)
    calls[1]["tool"] = "Unsupported"
    conversation.verify(doc, meta, calls)
    assert target["loss"] == 0
    assert [r["request"] for r in deepseek.samples(doc)] == [1, 4]
    calls[1]["status"] = "completed"
    doc["messages"][5]["content"][0]["is_error"] = False
    target["skip_reason"] = "unavailable_tool"
    with pytest.raises(ValueError, match="differs from tool log"):
        conversation.verify(doc, meta, calls)


def test_native_sft_retains_corrections_but_excludes_unavailable_actions_and_evaluation_data(deepseek_recording):
    from steward.trajectory import deepseek

    stage, meta, calls, _ = deepseek_recording
    doc = dataset.load_conversation(stage, meta, calls)
    target = doc["targets"][0]
    target.update(available_tools=["Exit"], loss=0, skip_reason="unavailable_tool")
    conversation.verify(doc, meta, calls)
    row, = deepseek.samples(doc)
    assert row["step"] == 3 and row["messages"][2] == doc["messages"][2]
    assert list(deepseek.samples(doc, multimodal=False))[0]["tools"] == doc["tools"]
    for t in doc["targets"]:
        t.update(loss=0, skip_reason="evaluation")
    doc["split"] = meta["split"] = "validation"
    conversation.verify(doc, meta, calls)
    assert list(deepseek.samples(doc)) == []


def test_native_text_export_requires_no_image_log_and_preserves_a_final_exit_schema(deepseek_recording):
    from steward.trajectory import deepseek

    stage, meta, calls, _ = deepseek_recording
    doc = dataset.load_conversation(stage, meta, calls)
    for target in doc["targets"]:
        target["images"] = None
    final = doc["targets"][-1]
    exit_only = {"name": "Exit", "input_schema": {"properties": {"reason": {"enum": ["model_call_limit"]}}}}
    final.update(available_tools=["Exit"], tool_overrides=[exit_only])
    assert deepseek.active_tools(doc, final) == [exit_only]
    assert not list(deepseek.samples(doc))
    assert len(list(deepseek.samples(doc, multimodal=False))) == 2


def test_recalled_observations_drop_attachment_ids_at_each_level():
    image = {"type": "image", "attachment": {"attachmentId": "sha256:example", "mediaType": "image/jpeg"}}
    memory = {"fromMemory": {"content": [image]}}
    recall = {"fromMemory": {"content": [{"type": "text", "text": json.dumps(memory)}]}}
    cleaned = conversation.tool_text([{"type": "text", "text": json.dumps(recall)}])
    assert "sha256" not in cleaned
    inner = json.loads(json.loads(cleaned)["fromMemory"]["content"][0]["text"])
    assert inner["fromMemory"]["content"] == [{"type": "image", "attachment": {"mediaType": "image/jpeg"}}]


def test_native_arguments_keep_original_whitespace_escapes_and_numeric_spelling(deepseek_recording):
    from steward.trajectory import deepseek

    stage, meta, calls, _ = deepseek_recording
    doc = dataset.load_conversation(stage, meta, calls)
    raw = r' { "source": "senso\u0072s", "camera":"head_camera", "v": 1.00e-3 } '
    doc["messages"][2]["content"][1]["input"] = json.loads(raw)
    doc["targets"][0]["arguments_json"]["a"] = raw
    text = deepseek.dump_training(doc)
    assert text.count(raw) == 1
    restored = deepseek.restore(text, json.loads(text), meta, calls, dataset.rows(stage / "observations/index.jsonl"),
                                dataset.rows(stage / "observations/requests.jsonl"))
    assert restored["targets"][0]["arguments_json"]["a"] == raw
