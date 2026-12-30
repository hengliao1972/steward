"""Replay of the grasp and onward planning at an archived decision point. Sends no actions."""

import json

import numpy as np

from controller.ego import Runtime

from .archive import read, root, saved


def scene(d, step):
    b = saved(d, step)
    runtime = Runtime.__new__(Runtime)
    runtime.b = b
    runtime.holding = None
    runtime.stopped = False
    runtime.receipts = {}
    per = read(d / "perception.json")

    def vectors(name):
        return {key: {k: np.array(x) for k, x in z.items()} for key, z in per[name].items()}

    runtime.items = vectors("mugs")
    runtime.pegs = vectors("hooks")
    runtime.reserved = set()
    runtime.status = {k: "table" for k in runtime.items}
    for file in d.glob("hang-*.json"):
        release = next(
            (x for x in read(file) if x["phase"] == "released" and x["step"] <= step), None
        )
        if release:
            r = next(
                z
                for z in reversed(
                    [json.loads(line) for line in (d / "spatial.jsonl").read_text().splitlines()]
                )
                if z["step"] <= release["step"]
            )
            runtime.reserved.add(r["identity"]["support_id"])
            runtime.status[r["identity"]["object_id"]] = "released"
    return runtime


def probe(step):
    r = scene(root / "spatial-03/layout-00", step)
    result = r.predict("pick", dict(target="mug-2", arm="right"))
    assert result["feasible"], result["issues"]
    return dict(step=step, plan=result["plan"], reserved=sorted(r.reserved))
