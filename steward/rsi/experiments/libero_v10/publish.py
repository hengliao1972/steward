"""Publish completed native runs from their saved events without invoking a model or simulator."""

import json
import sys
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

from environment import ST
from steward.trajectory import dataset, live


def publish(out, root):
    if (out / "saved.json").exists():
        return
    case = json.loads((out / "case.json").read_text())
    result = json.loads((out / "result.json").read_text())
    score = result["evaluation"]
    run = dict(case, eval=score, status="passed" if score["success"] else "incomplete")
    if result["version"] == "v10" and "collectionDate" not in run:
        created = (out / "case.json").stat().st_mtime
        run["collectionDate"] = datetime.fromtimestamp(created, dataset.SAVE_ZONE).date().isoformat()
    agent = SimpleNamespace(rsi_task=SimpleNamespace(memory=Path(result["memory"])), rsi_outcome=result)
    capture = live.Capture()
    capture.directory = out / "raw/vision"
    capture.events = json.loads((out / "events.json").read_text())
    capture.chat = SimpleNamespace(controller="rsi", agents={"robot": agent})
    saved = live.publish(root, out, out / "raw", run, capture)
    (out / "saved.json").write_text(json.dumps(saved) + "\n")
    print(saved["path"])


if __name__ == "__main__":
    for folder in sys.argv[1:]:
        publish(Path(folder).resolve(), ST.parent / "trajectory_dataset")
