"""Replay the exact snapshots of a spatial run including rejected observations."""

import json
import tempfile
from pathlib import Path

from controller.hang import local_frame
from controller.spatial_engine import Engine

from .archive import attempts, read, saved


def compare(d):
    rows = []
    if not (d / "spatial.jsonl").exists():
        return rows
    receipts = {r["id"]: r for p in d.glob("?" * 32 + ".json") for r in [read(p)["receipt"]]}
    for a, m, g, k, e in attempts(d):
        step = e[0]["step"]
        receipt = max(
            (r for r in receipts.values() if r["skill"] == "hang" and r["version"] <= step),
            key=lambda r: r["version"],
        )
        engine = None
        for prev in map(json.loads, (d / "spatial.jsonl").read_text().splitlines()):
            key = prev["identity"]
            if (
                receipt["params"]["hook"] != key["support_id"]
                or prev["step"] < receipt["version"]
                or receipts[key["grasp_id"]]["version"] >= receipt["version"]
            ):
                continue
            if receipt["params"]["target"] != key["object_id"]:
                continue
            b = saved(d, prev["step"])
            with tempfile.TemporaryDirectory() as tmp:
                b.binding = (key["object_id"], key["grasp_id"], key["support_id"])
                b.out = b.dir = Path(tmp)
                if engine is None:
                    engine = Engine(b, a, m, k, *local_frame(m, g), None, None)
                engine.b = b
                engine.scan(prev["phase"])
                rows.append(
                    dict(oldMode=prev["mode"], oldLateralMM=prev["lateral_mm"], **b.spatial)
                )
            del b.cloud
    return rows
