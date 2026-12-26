"""Build the offline trajectory viewer and update only the newly committed episode on live saves."""

import base64
import gzip
import html
import json
import logging
import os
from pathlib import Path
from urllib.parse import quote

import numpy as np
from PIL import Image

from . import conversation, dataset
from .annotation import require

WEB = Path(__file__).with_name("web")
MARKER = "<!-- steward.trajectory.browser -->"
CATALOG = "window.trajectoryCatalog = "
LOGGER = logging.getLogger(__name__)


def _json(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


def _bytes(array, dtype):
    return base64.b64encode(np.asarray(array, dtype=dtype).tobytes()).decode("ascii")


def _local(base, name):
    path = base / name
    require(path.resolve() == path and path.is_relative_to(base) and not Path(name).is_absolute(),
            f"Invalid local browser path {name}")
    return path


def _layers(folder, frame):
    """Keep native mask coordinates and pixel IDs so the viewer can isolate any instance."""
    with np.load(_local(folder, frame["segmentation"]["path"]), allow_pickle=False) as data:
        layers = {"size": data["mask_size"].tolist(), "transform": data["mask_to_image"].tolist()}
        for key in ("sam", "ego"):
            if key + "_mask" in data:
                mask = data[key + "_mask"]
                labels = json.loads(data[key + "_labels"].item())
                ids, counts = np.unique(mask, return_counts=True)
                layers[key] = {
                    "pixels": _bytes(mask, "<u4"),
                    "instances": [[int(i), int(n), labels.get(str(i))] for i, n in zip(ids, counts) if i],
                }
    with Image.open(_local(folder, frame["depth"]["path"])) as image:
        layers["depth"] = _bytes(image, "<u2")
    return layers


def _state(path):
    with np.load(path, allow_pickle=False) as data:
        keys = ("time_s", "video_time_s", "sim_time_s", "action", "tcp_xyz_wxyz", "gripper_state", "joints",
                "joint_names", "opening_m", "holding", "command_step", "command_json", "endpose_json")
        return {key: data[key].tolist() for key in keys if key in data}


def _verdict(out, uid, success, supplied):
    """Match saved system feedback by episode ID only. A missing return stays missing."""
    path = _local(out, f"verdicts/{uid}.json")
    if supplied is not None:
        require(supplied["eval.json"]["success"] is success, f"Verdict differs for {uid}")
        try:
            clean = conversation.clean(supplied)
        except ValueError:
            LOGGER.warning("Omitting sensitive evaluation fields for %s. Showing saved metadata only.", uid)
            return None
        dataset.write(path, dataset.emit(clean))
    if not path.is_file():
        return None
    record = dataset.read(path)
    require(record["eval.json"]["success"] is success, f"Stored verdict differs for {uid}")
    return record


def _episode(root, out, row, supplied=None):
    folder = _local(root, row["path"])
    meta = dataset.read(_local(folder, "metadata.json"))
    uid = meta["episode_id"]
    require(dataset.entry(meta)["path"] == row["path"] and row["episode_id"] == uid
            and row["dataset"] == folder.parent.parent.name and row["success"] is meta["success"],
            f"Manifest and metadata disagree for {row['path']}")
    calls = dataset.rows(_local(folder, "tool_calls.jsonl"))
    transcript = _local(folder, "conversation.json")
    source = transcript.read_text(encoding="utf-8") if transcript.exists() else None
    document = json.loads(source) if source is not None else {"messages": []}
    compact = set(document) == {"messages", "tools"}
    if compact:
        document = dataset.load_conversation(folder, meta, calls)
    messages = document.pop("messages")
    annotations = dataset.read(_local(folder, "annotations.json"))
    frames, attempts, layers = [], [], {}
    if "observations" in meta:
        obs = _local(folder, "observations")
        frames = dataset.rows(_local(obs, "index.jsonl"))
        attempts = dataset.rows(_local(obs, "requests.jsonl"))
        for frame in frames:
            require(calls[frame["tool_row"]]["call"] == frame["tool_call_id"], "Observation and tool differ")
            layers[frame["observation_id"]] = _layers(obs, frame)
    verdict = _verdict(out, uid, meta["success"], supplied)
    payload = dict(meta=meta, calls=calls, messages=messages, conversation=document, annotations=annotations, frames=frames,
                   attempts=attempts, layers=layers, verdict=verdict, state=_state(_local(folder, "trajectory.npz")))
    if compact:
        payload["transcriptText"] = source
    # The data is loaded as a classic script even on file:// where fetch is unavailable.
    packed = gzip.compress(_json(payload).encode(), compresslevel=2, mtime=0)
    data = base64.b64encode(packed).decode("ascii")
    dataset.write(out / "episodes" / (uid + ".js"), 'document.currentScript.payload="' + data + '";\n')
    fields = ("episode_id", "index", "benchmark", "version", "split", "suite", "task", "instruction",
              "success", "steps", "calls", "ordinal", "training_eligible", "saved_at")
    return {
        **{k: meta.get(k) for k in fields},
        "dataset": row["dataset"], "path": row["path"],
        "images": len(frames) if "observations" in meta else None,
        "sam": sum("sam" in x for x in layers.values()),
        "tools": sorted({c["tool"] for c in calls}),
        "errors": sum(c["status"] == "error" for c in calls),
        "preview": frames[0]["image"]["path"] if frames else None,
    }


def _catalog(out):
    text = _local(out, "catalog.js").read_text(encoding="utf-8")
    require(text.startswith(CATALOG), "Unexpected browser catalog")
    return json.loads(text[len(CATALOG):].strip().removesuffix(";"))


def _publish(out, items):
    for name in ("viewer.js", "viewer.css"):
        asset = _local(out, name)
        content = (WEB / name).read_text(encoding="utf-8")
        if not asset.is_file() or asset.read_text(encoding="utf-8") != content:
            dataset.write(asset, content)
    items.sort(key=lambda item: item["ordinal"])
    dataset.write(out / "catalog.js", CATALOG + _json(items) + ";\n")


def _page(root, target):
    require(not target.is_symlink(), f"Refusing a symlinked browser entry {target}")
    if target.exists():
        with target.open(encoding="utf-8") as source:
            require(MARKER in source.read(150), f"Existing page at {target}")
    relative = quote(Path(os.path.relpath(root, target.parent)).as_posix(), safe="/.") + "/"
    source = (WEB / "index.html").read_text(encoding="utf-8")
    dataset.write(target, source.replace("@root@", html.escape(relative, quote=True)))


def build(root, *, verdicts=None, output=None):
    """Install or rebuild a viewer from the manifest. The caller holds the dataset lock."""
    out = _local(root, ".browser")
    manifest = _local(root, "manifest.jsonl")
    rows = dataset.rows(manifest) if manifest.is_file() else []
    extra = dataset.read(verdicts) if verdicts else {}
    if isinstance(extra, list):
        extra = {item["episode_id"]: {"eval.json": item["verdict"]} for item in extra}
    require(extra.keys() <= {r["episode_id"] for r in rows}, "Unknown episode in verdicts")
    out.mkdir(mode=0o700, exist_ok=True)
    with dataset.locked(out):
        for name in ("episodes", "verdicts", "tools"):
            _local(out, name).mkdir(exist_ok=True)
        items = []
        for row in rows:
            items.append(_episode(root, out, row, extra.get(row["episode_id"])))
        for name in {item["dataset"] for item in items}:
            _tools(root, out, name)
        _publish(out, items)
        _page(root, root / "index.html")
        if output:
            output.parent.mkdir(parents=True, exist_ok=True)
            _page(root, output)
    return root / "index.html"


def _tools(root, out, name):
    tools = _local(root, name + "/tools.json")
    content = dataset.read(tools) if tools.is_file() else []
    dataset.write(out / "tools" / (name + ".js"), "document.currentScript.payload=" + _json(content) + ";\n")


def after_save(root, row, run):
    """Refresh an installed viewer after commit. A view failure cannot roll back or relabel a saved episode."""
    try:
        root = root.resolve()
        out = root / ".browser"
        if not (out / "catalog.js").is_file():
            return
        with dataset.locked(_local(root, ".browser")):
            for sub in ("episodes", "tools", "verdicts"):
                _local(out, sub)
            items = _catalog(out)
            verdict = {"result.json": {"status": run["status"]}, "eval.json": run["eval"]}
            item = _episode(root, out, row, verdict)
            _tools(root, out, row["dataset"])
            items = [r for r in items if r["episode_id"] != row["episode_id"]]
            _publish(out, [*items, item])
    except Exception:
        LOGGER.exception("Episode %s saved. Viewer refresh failed. Rebuild with dataset browse.", row["episode_id"])
