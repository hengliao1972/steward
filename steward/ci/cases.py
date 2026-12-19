"""Pinned v2 validation selectors. Index and fixed parameters must agree before dispatch."""

import hashlib
import json

REVISION = "ee05797f17a333e95d53bdb9098a9567e33ee1fd11dd229ebb48395da41d5107"
CASES = {
    "robotwin": {0: "click_bell", 1: "handover_mic", 2: "pick_dual_bottles",
                 3: "place_burger_fries", 6: "place_mouse_pad", 7: "shake_bottle_horizontally"},
    "libero": {1: "libero_10/8", 10: "libero_90/4", 11: "libero_90/41",
               21: "libero_goal/7", 22: "libero_object/7", 24: "libero_spatial/0"},
    "robocasa": {6: "ChooseMeasuringCup", 9: "CloseFridgeDrawer", 11: "CoffeeServeMug",
                 16: "DrainVeggies", 41: "PressChicken", 48: "SlideToasterOvenRack"},
}
# Fixed episode seeds keep the six kitchens distinct across reruns.
KITCHENS = {6: 0, 9: 1, 11: 6, 16: 10, 41: 2, 48: 4}


def selector(group, index):
    task = CASES[group][index]
    if group == "libero":
        suite, task_id = task.split("/")
        return {"suite": suite, "task-id": task_id}
    if group == "robocasa":
        return {"task": task, "split": "pretrain"}
    return {"task": task}


def validate(raw):
    manifest = json.loads(raw)
    if hashlib.sha256(raw).hexdigest() != REVISION or manifest["version"] != 2:
        raise ValueError("Review validation cases for the new benchmark revision")
    for group, cases in CASES.items():
        entries = manifest["benchmarks"][group]["validation"]
        for i in cases:
            if selector(group, i) != entries[i]:
                raise ValueError(f"Changed selector: {group} validation {i}")


def validate_coverage(taxonomy):
    """Use Steward's v2 labels to detect repeated tasks, suites or kitchen areas."""
    if taxonomy["revision"] != REVISION or KITCHENS.keys() != CASES["robocasa"].keys():
        raise ValueError("Expected the reviewed v2 task labels and kitchen seeds")
    if len(set(KITCHENS.values())) != 6:
        raise ValueError("Expected distinct RoboCasa seeds")
    covered = set()
    for group, tasks in CASES.items():
        entries = taxonomy["groups"][group]["validation"]
        selected = [taxonomy["labels"][entries[i][0]] for i in tasks]
        if len(tasks) != 6 or any(row["template"] != f"{group}/{name}"
                                  for row, name in zip(selected, tasks.values())):
            raise ValueError(f"Unexpected labels for {group}")
        kinds = {row["task"] for row in selected}
        if len(kinds) < (5 if group == "robotwin" else 6):
            raise ValueError(f"Repeated task types in {group}")
        if group == "robocasa" and len({row["zone"] for row in selected}) != 6:
            raise ValueError("Expected six different kitchen areas")
        covered.update(kinds)
    if len(covered) < 11 or len({s.split("/")[0] for s in CASES["libero"].values()}) != 5:
        raise ValueError("Expected 11 task types and all five LIBERO suites")


def outcome(group, index, result):
    if (result.get("mode") != "agent" or result.get("scenario") != "bench:" + group
            or result.get("split") != "validation" or result.get("splitVersion") != "v2"
            or result.get("manifestSha256") != REVISION or result.get("index") != index
            or not selector(group, index).items() <= result.get("params", {}).items()):
        raise ValueError("Wrong episode or split")
    if group == "robocasa" and result["params"].get("seed") != str(KITCHENS[index]):
        raise ValueError("Unexpected kitchen seed")
    success = result.get("eval", {}).get("success")
    if success is True and result.get("status") == "passed":
        return 0
    if success is False and result.get("status") == "incomplete":
        return 10
    return 1


if __name__ == "__main__":
    from pathlib import Path
    import sys

    group, index = sys.argv[1], int(sys.argv[2])
    if sys.argv[3] == "validate":
        validate(Path("/home/steward-benchmarks/config/benchmark-splits.v2.json").read_bytes())
        if json.loads(Path("src/steward/benchmark_downloads.json").read_bytes())["split"] != REVISION:
            raise SystemExit(78)
        validate_coverage(json.loads(Path("src/steward/world/scene_taxonomy.json").read_bytes()))
        selector(group, index)
    else:
        files = Path("/tmp/results/batches/benchmarks").glob("validation-*/*/result.json")
        path, = files
        result = json.loads(path.read_bytes())
        code = outcome(group, index, result)
        raise SystemExit(code if int(sys.argv[3]) == int(code != 0) else 1)
